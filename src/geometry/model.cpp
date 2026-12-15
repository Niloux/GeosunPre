#include "geometry/model.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace geosun {
namespace {
constexpr double MaximumShutterRange = 65.535;
}  // namespace

size_t Reconstruction::Registered() const {
  return std::count_if(images.begin(), images.end(), [](const auto& i) { return i.registered; });
}
size_t Reconstruction::Observations() const {
  size_t n = 0;
  for (const auto& p : points)
    n += p.track.size();
  return n;
}
void Reconstruction::Apply(const Similarity& s) {
  for (auto& p : points)
    p.xyz = s.Apply(p.xyz);
  for (auto& image : images)
    if (image.registered) {
      const Eigen::Quaterniond q = image.pose.Rotation() * s.rotation.conjugate();
      const Eigen::Vector3d center = s.Apply(image.pose.Center());
      image.pose.Set(q, -(q * center));
    }
  gauge_baseline *= s.scale;
}
void Reconstruction::RebuildReferences() {
  for (auto& image : images)
    image.points.assign(image.pixels.size(), NoPoint);
  std::vector<uint32_t> seen;
  seen.reserve(64);
  for (uint64_t id = 0; id < points.size(); ++id) {
    seen.clear();
    for (const auto& o : points[id].track) {
      if (o.image >= images.size() || o.feature >= images[o.image].pixels.size() ||
          !images[o.image].registered ||
          std::find(seen.begin(), seen.end(), o.image) != seen.end() ||
          images[o.image].points[o.feature] != NoPoint)
        throw std::runtime_error("Invalid or conflicting reconstruction track");
      seen.push_back(o.image);
      images[o.image].points[o.feature] = id;
    }
  }
}
void Reconstruction::Filter(double threshold, double min_angle, int workers) {
  const double cosine = std::cos(min_angle * Pi / 180);
  std::vector<Eigen::Matrix3d> rotations(images.size());
  std::vector<Eigen::Vector3d> translations(images.size()), centers(images.size());
  for (size_t i = 0; i < images.size(); ++i)
    if (images[i].registered) {
      rotations[i] = images[i].pose.Rotation().toRotationMatrix();
      translations[i] = images[i].pose.Translation();
      centers[i] = images[i].pose.Center();
    }
  const int effective_workers =
      workers > 0 ? workers : std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  auto filter_range = [&](size_t begin, size_t end) {
    std::vector<Observation> track;
    std::vector<Eigen::Vector3d> directions;
    track.reserve(32);
    directions.reserve(32);
    for (size_t idx = begin; idx < end; ++idx) {
      auto& p = points[idx];
      if (p.track.empty())
        continue;
      track.clear();
      directions.clear();
      double error = 0;
      for (const auto& o : p.track) {
        const auto& image = images[o.image];
        const auto xyz = rotations[o.image] * p.xyz + translations[o.image];
        const auto& c = cameras[image.camera];
        const double e = (c.Project(xyz) - image.pixels[o.feature]).norm();
        if (xyz.z() > 1e-4 && xyz.allFinite() && std::isfinite(e) && e <= threshold) {
          track.push_back(o);
          error += e;
          directions.push_back((p.xyz - centers[o.image]).normalized());
        }
      }
      bool parallax = false;
      for (size_t i = 0; i < directions.size() && !parallax; ++i)
        for (size_t j = i + 1; j < directions.size(); ++j)
          if (directions[i].dot(directions[j]) <= cosine) {
            parallax = true;
            break;
          }
      if (track.size() < 2 || !parallax) {
        p.track.clear();
      } else {
        if (track.size() != p.track.size())
          p.track = track;
        p.error = error / p.track.size();
      }
    }
  };
  constexpr size_t kChunk = 1024;
  if (points.size() >= 4096 && effective_workers > 1) {
    const size_t chunks = (points.size() + kChunk - 1) / kChunk;
    ParallelFor(chunks, effective_workers, 1, [&](size_t chunk_id) {
      const size_t begin = chunk_id * kChunk;
      const size_t end = std::min(points.size(), begin + kChunk);
      filter_range(begin, end);
    });
  } else {
    filter_range(0, points.size());
  }
  RebuildReferences();
}
void Reconstruction::FilterSubset(const std::set<uint32_t>& subset_images, double threshold,
                                  double min_angle) {
  if (subset_images.empty())
    return;
  std::vector<uint64_t> pids;
  for (const uint32_t id : subset_images) {
    if (id >= images.size() || !images[id].registered)
      continue;
    for (const uint64_t pid : images[id].points)
      if (pid != NoPoint && pid < points.size())
        pids.push_back(pid);
  }
  if (pids.empty())
    return;
  std::sort(pids.begin(), pids.end());
  pids.erase(std::unique(pids.begin(), pids.end()), pids.end());

  const double cosine = std::cos(min_angle * Pi / 180);
  std::vector<uint8_t> pose_ready(images.size(), 0);
  std::vector<Eigen::Matrix3d> rotations(images.size());
  std::vector<Eigen::Vector3d> translations(images.size()), centers(images.size());
  auto ensure_pose = [&](uint32_t img) {
    if (!pose_ready[img]) {
      rotations[img] = images[img].pose.Rotation().toRotationMatrix();
      translations[img] = images[img].pose.Translation();
      centers[img] = images[img].pose.Center();
      pose_ready[img] = 1;
    }
  };

  std::vector<Observation> track;
  std::vector<Eigen::Vector3d> directions;
  track.reserve(32);
  directions.reserve(32);
  for (const uint64_t pid : pids) {
    auto& p = points[pid];
    if (p.track.empty())
      continue;
    track.clear();
    directions.clear();
    double error = 0;
    for (const auto& o : p.track) {
      ensure_pose(o.image);
      const auto& image = images[o.image];
      const auto xyz = rotations[o.image] * p.xyz + translations[o.image];
      const auto& c = cameras[image.camera];
      const double e = (c.Project(xyz) - image.pixels[o.feature]).norm();
      if (xyz.z() > 1e-4 && xyz.allFinite() && std::isfinite(e) && e <= threshold) {
        track.push_back(o);
        error += e;
        directions.push_back((p.xyz - centers[o.image]).normalized());
      }
    }
    bool parallax = false;
    for (size_t i = 0; i < directions.size() && !parallax; ++i)
      for (size_t j = i + 1; j < directions.size(); ++j)
        if (directions[i].dot(directions[j]) <= cosine) {
          parallax = true;
          break;
        }
    if (track.size() < 2 || !parallax) {
      for (const auto& o : p.track)
        if (images[o.image].points[o.feature] == pid)
          images[o.image].points[o.feature] = NoPoint;
      p.track.clear();
    } else {
      if (track.size() != p.track.size()) {
        for (const auto& o : p.track)
          if (images[o.image].points[o.feature] == pid)
            images[o.image].points[o.feature] = NoPoint;
        p.track = track;
        for (const auto& o : p.track)
          images[o.image].points[o.feature] = pid;
      }
      p.error = error / p.track.size();
    }
  }
}
double Reconstruction::PointError(const ModelPoint& point) const {
  double error = 0;
  for (const auto& o : point.track) {
    const auto& image = images[o.image];
    error += (cameras[image.camera].Project(image.pose.Apply(point.xyz)) - image.pixels[o.feature])
                 .norm();
  }
  return point.track.empty() ? 0 : error / point.track.size();
}
Eigen::Matrix3d Readout(const ShutterMotion& motion, uint32_t image, double s) {
  return RodriguesMatrix(s * motion.rotation[image]);
}
Eigen::Vector3d Exposed(const Reconstruction& model, const ShutterMotion& motion,
                        const Observation& o, const Eigen::Vector3d& point) {
  const auto& image = model.images[o.image];
  const double s = motion.Fraction(model.cameras[image.camera], image.pixels[o.feature]);
  return motion.Apply(o.image, image.camera, s, image.pose.Apply(point));
}
double ShutterError(const Reconstruction& model, const ShutterMotion& motion, const Observation& o,
                    const Eigen::Vector3d& point) {
  const auto v = Exposed(model, motion, o, point);
  if (v.z() <= 0)
    return INFINITY;
  const auto& image = model.images[o.image];
  return (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm();
}
double ShutterPointError(const Reconstruction& model, const ShutterMotion& motion,
                         const ModelPoint& point) {
  double error = 0;
  for (const auto& o : point.track)
    error += ShutterError(model, motion, o, point.xyz);
  return point.track.empty() ? 0 : error / point.track.size();
}
Eigen::Vector2d Rectify(const Camera& camera, const ShutterMotion& motion, uint32_t image,
                        uint32_t lens, const Eigen::Vector2d& pixel, double range) {
  const double s = motion.Fraction(camera, pixel);
  return camera.Project(motion.Reference(image, lens, s, range * camera.Ray(pixel)));
}
Json MotionToJson(const ShutterMotion& motion, const Reconstruction& model) {
  Json images = Json::array();
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered) {
      const auto& w = motion.rotation[i];
      const auto& v = motion.velocity[i];
      images.push_back({{"image_index", i},
                        {"rotation_rad", {w.x(), w.y(), w.z()}},
                        {"velocity_m_s", {v.x(), v.y(), v.z()}}});
    }
  return {{"readout_axis", motion.axis ? "rows" : "columns"},
          {"readout_fraction", "(c - size / 2) / size along the readout axis"},
          {"camera_point", "Exp(s [rotation]x) (v - s readout velocity)"},
          {"frames", "rotation and velocity in the reference camera frame"},
          {"readout_s", motion.readout},
          {"images", images}};
}
ShutterMotion MotionFromJson(const Json& value, size_t count) {
  ShutterMotion motion;
  const auto axis = value.at("readout_axis").get<std::string>();
  if (axis != "rows" && axis != "columns")
    throw std::runtime_error("Unknown rolling-shutter readout axis: " + axis);
  motion.axis = axis == "rows";
  motion.rotation.assign(count, Eigen::Vector3d::Zero());
  motion.velocity.assign(count, Eigen::Vector3d::Zero());
  motion.readout = value.at("readout_s").get<std::array<double, 2>>();
  for (const auto& row : value.at("images")) {
    const auto i = row.at("image_index").get<size_t>();
    if (i >= count)
      throw std::runtime_error("Rolling-shutter motion refers to an unknown image");
    const auto w = row.at("rotation_rad").get<std::array<double, 3>>();
    const auto v = row.at("velocity_m_s").get<std::array<double, 3>>();
    motion.rotation[i] = {w[0], w[1], w[2]};
    motion.velocity[i] = {v[0], v[1], v[2]};
  }
  for (const double t : motion.readout)
    if (!std::isfinite(t) || std::abs(t) > ShutterReadoutBound)
      throw std::runtime_error("Invalid rolling-shutter readout time");
  return motion;
}
Reconstruction OriginalPhotoObservations(const Reconstruction& corrected,
                                         const ShutterMotion& motion, int workers) {
  auto original = corrected;
  std::array<double, 2> max_mono_r{};
  for (size_t c = 0; c < 2; ++c) {
    const auto& p = corrected.cameras[c].params;
    double peak_r = 0;
    for (double t = 0.005; t <= Pi; t += 0.005) {
      const double t2 = t * t;
      const double df = 1 + t2 * (3 * p[4] + t2 * (5 * p[5] + t2 * (7 * p[6] + t2 * 9 * p[7])));
      if (df <= 1e-3)
        break;
      const double r = t * (1 + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7]))));
      if (r <= peak_r)
        break;
      peak_r = r;
    }
    max_mono_r[c] = 0.95 * peak_r;
  }
  ParallelFor(corrected.images.size(), std::max(1, workers), 4, [&](size_t i) {
    const auto& source = corrected.images[i];
    auto& image = original.images[i];
    if (!image.registered)
      return;
    const auto& camera = corrected.cameras[image.camera];
    const double max_r = max_mono_r[image.camera];
    auto clamp_pixel = [&](Eigen::Vector2d& px) {
      if (max_r <= 0)
        return;
      const double nx = (px.x() - camera.params[2]) / camera.params[0];
      const double ny = (px.y() - camera.params[3]) / camera.params[1];
      const double nr = std::hypot(nx, ny);
      if (nr > max_r && nr > 0) {
        const double scale = max_r / nr;
        px = {camera.params[0] * nx * scale + camera.params[2],
              camera.params[1] * ny * scale + camera.params[3]};
      }
    };
    constexpr double MinInvertRangeM = 0.20;
    std::vector<double> known;
    for (uint32_t k = 0; k < image.pixels.size(); ++k)
      if (image.points[k] != NoPoint) {
        const double d = image.pose.Apply(corrected.points[image.points[k]].xyz).norm();
        if (d >= MinInvertRangeM)
          known.push_back(d);
      }
    const double fallback = known.empty() ? MaximumShutterRange : Quantile(known, .5);
    // Invert the rectification: the original pixel is the one that rectifies to the delivered
    // reference pixel at the range of its point.
    for (uint32_t k = 0; k < image.pixels.size(); ++k) {
      const auto& target = source.pixels[k];
      Eigen::Vector2d pixel = target;
      clamp_pixel(pixel);
      for (int iteration = 0; iteration < 8; ++iteration) {
        double range = fallback;
        if (image.points[k] != NoPoint) {
          const double r =
              motion
                  .Apply(uint32_t(i), image.camera, motion.Fraction(camera, pixel),
                         image.pose.Apply(corrected.points[image.points[k]].xyz))
                  .norm();
          if (r >= MinInvertRangeM)
            range = r;
        }
        const Eigen::Vector2d step =
            target - Rectify(camera, motion, uint32_t(i), image.camera, pixel, range);
        pixel += step;
        clamp_pixel(pixel);
        if (step.norm() < 1e-9)
          break;
      }
      image.pixels[k] = pixel;
    }
  });
  for (auto& point : original.points)
    point.error = ShutterPointError(original, motion, point);
  return original;
}
}  // namespace geosun
