#include "sfm/sfm_internal.h"
#include "sfm/global_sfm.h"
#include "sfm/rig.h"
#include "sfm/structure.h"
#include "geometry/solvers.h"
#include "io/cache.h"
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <atomic>
#include <thread>
#include <numeric>
#include <unordered_map>
#include <set>
#include <random>

namespace geosun {
namespace {
// Cached features become the observations of a new model (parallel header+pixel+color read,
// seeking over the 3 MB float descriptors per image).
FeatureColors LoadFeatures(const Scene& scene, const fs::path& work, Reconstruction& m,
                           int workers) {
  const size_t n_images = m.images.size();
  FeatureColors colors(n_images);
  const int load_workers =
      std::clamp(std::max(workers, int(std::thread::hardware_concurrency()) / 2), 1, 16);
  ParallelFor(n_images, load_workers, 8, [&](size_t idx) {
    const uint32_t id = uint32_t(idx);
    auto f = ReadFeaturePixelsAndColors(FeaturePath(work, id));
    if (f.image != id)
      throw std::runtime_error("Feature/image identity differs");
    m.images[id].camera = scene.images[id].camera;
    m.images[id].pixels = std::move(f.pixels);
    m.images[id].points.assign(m.images[id].pixels.size(), NoPoint);
    colors[id] = std::move(f.colors);
  });
  return colors;
}
// Each point takes the colour of its feature in the first image of its track.
void ColorPoints(Reconstruction& m, const FeatureColors& colors) {
  for (uint32_t id = 0; id < m.images.size(); ++id) {
    for (uint32_t k = 0; k < m.images[id].points.size(); ++k)
      if (m.images[id].points[k] != NoPoint) {
        auto& p = m.points[m.images[id].points[k]];
        if (p.track.front().image != id)
          continue;
        p.color = colors[id][k];
      }
  }
}
}  // namespace

void FeatureCompaction::Compact(Reconstruction& model, std::vector<Pair>& pairs, FeatureColors& colors) {
  const size_t n_images = model.images.size();
  original_pixels.resize(n_images);
  original_colors = colors;
  new_to_old.resize(n_images);
  old_to_new.assign(n_images, {});
  std::vector<std::vector<uint8_t>> used(n_images);
  features_before = 0;
  for (size_t img = 0; img < n_images; ++img) {
    const size_t n = model.images[img].pixels.size();
    features_before += n;
    used[img].assign(n, 0);
    for (size_t k = 0; k < model.images[img].points.size() && k < n; ++k)
      if (model.images[img].points[k] != NoPoint)
        used[img][k] = 1;
  }
  for (const auto& pair : pairs)
    for (const auto& match : pair.inliers) {
      used[pair.a][match.a] = 1;
      used[pair.b][match.b] = 1;
    }
  for (const auto& point : model.points)
    for (const auto& obs : point.track)
      used[obs.image][obs.feature] = 1;

  features_after = 0;
  for (size_t img = 0; img < n_images; ++img) {
    auto& im = model.images[img];
    const size_t n = im.pixels.size();
    original_pixels[img] = im.pixels;
    old_to_new[img].assign(n, UINT32_MAX);
    std::vector<Eigen::Vector2d> kept_pixels;
    std::vector<uint64_t> kept_points;
    std::vector<std::array<uint8_t, 3>> kept_colors;
    auto& map_new = new_to_old[img];
    for (size_t k = 0; k < n; ++k) {
      if (!used[img][k])
        continue;
      old_to_new[img][k] = uint32_t(map_new.size());
      map_new.push_back(uint32_t(k));
      kept_pixels.push_back(im.pixels[k]);
      kept_points.push_back(k < im.points.size() ? im.points[k] : NoPoint);
      kept_colors.push_back(colors[img][k]);
    }
    features_after += map_new.size();
    im.pixels = std::move(kept_pixels);
    im.points = std::move(kept_points);
    colors[img] = std::move(kept_colors);
  }

  for (auto& pair : pairs)
    for (auto& match : pair.inliers) {
      match.a = old_to_new[pair.a][match.a];
      match.b = old_to_new[pair.b][match.b];
    }
  for (auto& point : model.points)
    for (auto& obs : point.track)
      obs.feature = old_to_new[obs.image][obs.feature];
}

// Lazily restores an original feature evicted during initial compaction so geometry-guided
// matching can attach observations across the full detected feature set.
uint32_t FeatureCompaction::EnsureFeature(Reconstruction& model, FeatureColors& colors,
                       std::vector<std::vector<uint32_t>>& lookup, uint32_t img,
                       uint32_t old_feat, size_t* restored_count) {
  const uint32_t existing = old_to_new[img][old_feat];
  if (existing != UINT32_MAX)
    return existing;
  const uint32_t new_id = uint32_t(new_to_old[img].size());
  old_to_new[img][old_feat] = new_id;
  new_to_old[img].push_back(old_feat);
  model.images[img].pixels.push_back(original_pixels[img][old_feat]);
  model.images[img].points.push_back(NoPoint);
  colors[img].push_back(original_colors[img][old_feat]);
  if (img < lookup.size())
    lookup[img].push_back(UINT32_MAX);
  if (restored_count)
    ++(*restored_count);
  return new_id;
}

void FeatureCompaction::ExpandInPlace(Reconstruction& model) const {
  for (size_t img = 0; img < model.images.size(); ++img) {
    model.images[img].pixels = original_pixels[img];
    model.images[img].points.assign(original_pixels[img].size(), NoPoint);
  }
  for (auto& point : model.points)
    for (auto& obs : point.track)
      obs.feature = new_to_old[obs.image][obs.feature];
  model.RebuildReferences();
}

Reconstruction FeatureCompaction::ExpandedCopy(const Reconstruction& model) const {
  Reconstruction copy = model;
  ExpandInPlace(copy);
  return copy;
}

Tracks::Tracks(const Reconstruction& model, const std::vector<Pair>& pairs) {
  const size_t n_images = model.images.size();
  std::vector<size_t> offset(n_images + 1, 0);
  for (size_t im = 0; im < n_images; ++im)
    offset[im + 1] = offset[im] + model.images[im].pixels.size();
  const size_t total = offset.back();
  std::vector<uint32_t> feat_img(total);
  for (uint32_t im = 0; im < uint32_t(n_images); ++im)
    std::fill(feat_img.begin() + std::ptrdiff_t(offset[im]),
              feat_img.begin() + std::ptrdiff_t(offset[im + 1]), im);
  std::vector<size_t> parent(total), sizes(total, 1);
  std::iota(parent.begin(), parent.end(), 0);
  // Flat per-root sorted image-id lists (populated only for components with size >= 2).
  std::vector<std::vector<uint32_t>> comp_imgs(total);
  std::vector<uint32_t> merged;
  merged.reserve(64);
  auto root = [&](size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (const auto& pair : pairs) {
    const size_t off_a = offset[pair.a], off_b = offset[pair.b];
    for (const auto& match : pair.inliers) {
      size_t a = root(off_a + match.a), b = root(off_b + match.b);
      if (a == b)
        continue;
      if (sizes[a] < sizes[b])
        std::swap(a, b);
      // Now sizes[a] >= sizes[b].
      if (sizes[a] == 1) {
        const uint32_t img_a = feat_img[a], img_b = feat_img[b];
        if (img_a == img_b)
          continue;
        parent[b] = a;
        sizes[a] = 2;
        comp_imgs[a] = img_a < img_b ? std::vector<uint32_t>{img_a, img_b}
                                     : std::vector<uint32_t>{img_b, img_a};
      } else if (sizes[b] == 1) {
        const uint32_t img_b = feat_img[b];
        auto& vec_a = comp_imgs[a];
        const auto pos = std::lower_bound(vec_a.begin(), vec_a.end(), img_b);
        if (pos != vec_a.end() && *pos == img_b)
          continue;
        vec_a.insert(pos, img_b);
        parent[b] = a;
        ++sizes[a];
      } else {
        auto& vec_a = comp_imgs[a];
        auto& vec_b = comp_imgs[b];
        bool conflict = false;
        for (const uint32_t id : vec_b) {
          if (std::binary_search(vec_a.begin(), vec_a.end(), id)) {
            conflict = true;
            break;
          }
        }
        if (conflict)
          continue;
        merged.clear();
        merged.reserve(vec_a.size() + vec_b.size());
        std::merge(vec_a.begin(), vec_a.end(), vec_b.begin(), vec_b.end(),
                   std::back_inserter(merged));
        parent[b] = a;
        sizes[a] += sizes[b];
        vec_a.swap(merged);
        std::vector<uint32_t>().swap(vec_b);
      }
    }
  }
  lookup.resize(n_images);
  std::vector<uint32_t> root_to_track(total, UINT32_MAX);
  for (uint32_t im = 0; im < uint32_t(n_images); ++im) {
    const size_t n_feat = model.images[im].pixels.size();
    lookup[im].assign(n_feat, UINT32_MAX);
    const size_t base = offset[im];
    for (uint32_t k = 0; k < uint32_t(n_feat); ++k) {
      const size_t r = root(base + k);
      if (sizes[r] < 2)
        continue;
      uint32_t tid = root_to_track[r];
      if (tid == UINT32_MAX) {
        tid = uint32_t(tracks.size());
        root_to_track[r] = tid;
        tracks.emplace_back();
        tracks.back().reserve(sizes[r]);
      }
      lookup[im][k] = tid;
      tracks[tid].push_back({im, k});
    }
  }
}

bool AddPoint(Reconstruction& model, const std::vector<Observation>& observations,
              uint64_t& identity, bool refine, double min_range) {
  auto point_within_range = [&](const std::vector<Observation>& obs, const Eigen::Vector3d& pt) {
    if (obs.size() < 2 || !pt.allFinite())
      return false;
    double max_baseline = 0.0;
    for (size_t i = 0; i < obs.size(); ++i) {
      const Eigen::Vector3d ci = model.images[obs[i].image].pose.Center();
      for (size_t j = i + 1; j < obs.size(); ++j)
        max_baseline = std::max(max_baseline, (ci - model.images[obs[j].image].pose.Center()).norm());
    }
    const double max_dist = std::max(2000.0, 500.0 * max_baseline);
    for (const auto& o : obs) {
      const auto& image = model.images[o.image];
      if (!image.registered)
        return false;
      const Eigen::Vector3d v = image.pose.Apply(pt);
      const double range = v.norm();
      if (v.z() <= 1e-4 || (min_range > 0.0 && range < min_range) || range > max_dist)
        return false;
    }
    return true;
  };
  if (identity != NoPoint && !model.points[identity].track.empty()) {
    auto& point = model.points[identity];
    std::set<uint32_t> seen;
    for (const auto& o : point.track)
      seen.insert(o.image);
    const size_t before = point.track.size();
    const Eigen::Vector3d prev_xyz = point.xyz;
    for (const auto& o : observations) {
      const auto& image = model.images[o.image];
      if (!image.registered || seen.count(o.image) ||
          (image.points[o.feature] != NoPoint && image.points[o.feature] != identity))
        continue;
      const auto v = image.pose.Apply(point.xyz);
      if (v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
          (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm() <= 4.5) {
        point.track.push_back(o);
        model.images[o.image].points[o.feature] = identity;
        seen.insert(o.image);
      }
    }
    if (refine || point.track.size() > before) {
      RefinePoint(model, point.track, point.xyz);
      if (!point_within_range(point.track, point.xyz)) {
        for (size_t k = before; k < point.track.size(); ++k)
          model.images[point.track[k].image].points[point.track[k].feature] = NoPoint;
        point.track.resize(before);
        point.xyz = prev_xyz;
        return false;
      }
    }
    return true;
  }
  std::vector<Observation> track;
  for (const auto& o : observations)
    if (model.images[o.image].registered && (model.images[o.image].points[o.feature] == NoPoint ||
                                             model.images[o.image].points[o.feature] == identity))
      track.push_back(o);
  if (track.size() < 2)
    return false;
  double best = 1;
  size_t first = 0, second = 0;
  std::vector<Eigen::Vector3d> rays, world;
  for (const auto& o : track) {
    const auto& image = model.images[o.image];
    const auto ray = model.cameras[image.camera].Ray(image.pixels[o.feature]);
    rays.push_back(ray);
    world.push_back(image.pose.Rotation().conjugate() * ray);
  }
  for (size_t i = 0; i < track.size(); ++i)
    for (size_t j = i + 1; j < track.size(); ++j) {
      const double cosine = world[i].dot(world[j]);
      if (cosine < best) {
        best = cosine;
        first = i;
        second = j;
      }
    }
  if (best > std::cos(.5 * Pi / 180))
    return false;
  Eigen::Vector3d point;
  if (!Triangulate(model.images[track[first].image].pose, model.images[track[second].image].pose,
                   rays[first], rays[second], point))
    return false;
  std::vector<Observation> good;
  for (const auto& o : track) {
    const auto& im = model.images[o.image];
    const auto v = im.pose.Apply(point);
    if (v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
        (model.cameras[im.camera].Project(v) - im.pixels[o.feature]).norm() <= 6)
      good.push_back(o);
  }
  if (!point_within_range(good, point))
    return false;
  RefinePoint(model, good, point);
  if (!point_within_range(good, point))
    return false;
  if (identity == NoPoint) {
    identity = model.points.size();
    model.points.push_back({point, {127, 127, 127}, 0, good});
  } else {
    model.points[identity].xyz = point;
    model.points[identity].track = std::move(good);
  }
  for (const auto& o : model.points[identity].track)
    model.images[o.image].points[o.feature] = identity;
  return true;
}

namespace {
Json CompleteTracks(Reconstruction& model, const Tracks& graph, std::vector<uint64_t>& identities,
                    double min_range = 0.0) {
  const auto started = Clock::now();
  const size_t before = model.Observations();
  size_t merged = 0;
  for (size_t i = 0; i < graph.tracks.size(); ++i) {
    std::set<uint64_t> existing;
    for (const auto& o : graph.tracks[i])
      if (model.images[o.image].points[o.feature] != NoPoint)
        existing.insert(model.images[o.image].points[o.feature]);
    if (existing.size() == 1)
      identities[i] = *existing.begin();
    else if (existing.size() > 1) {
      std::map<uint32_t, uint32_t> features;
      std::vector<Observation> track;
      bool conflict = false;
      uint64_t winner = *existing.begin();
      for (uint64_t id : existing) {
        if (model.points[id].track.size() > model.points[winner].track.size())
          winner = id;
        for (const auto& o : model.points[id].track) {
          const auto inserted = features.emplace(o.image, o.feature);
          if (!inserted.second && inserted.first->second != o.feature)
            conflict = true;
          if (inserted.second)
            track.push_back(o);
        }
      }
      if (conflict)
        continue;
      Eigen::Vector3d point = model.points[winner].xyz;
      RefinePoint(model, track, point);
      bool valid = true;
      for (const auto& o : track) {
        const auto& image = model.images[o.image];
        const auto v = image.pose.Apply(point);
        valid = valid && v.z() > 1e-4 && (min_range <= 0.0 || v.norm() >= min_range) &&
                (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm() <= 4.5;
      }
      if (!valid)
        continue;
      for (uint64_t id : existing)
        if (id != winner) {
          model.points[id].track.clear();
          ++merged;
        }
      model.points[winner].xyz = point;
      model.points[winner].track = std::move(track);
      for (const auto& o : model.points[winner].track)
        model.images[o.image].points[o.feature] = winner;
      identities[i] = winner;
    }
    AddPoint(model, graph.tracks[i], identities[i], true, min_range);
  }
  const size_t completed = model.Observations();
  model.Filter(6., .5, 0, nullptr, min_range);
  return {{"added_observations", completed - before},
          {"removed_observations", completed - model.Observations()},
          {"merged_points", merged},
          {"seconds", Seconds(started)}};
}
Json CompleteUnassignedTracks(Reconstruction& model, const Tracks& graph, double min_range = 0.0) {
  const auto started = Clock::now();
  constexpr int maximum_rounds = 3;
  const size_t before_points = std::count_if(model.points.begin(), model.points.end(),
                                           [](const auto& p) { return !p.track.empty(); });
  const size_t before_observations = model.Observations();
  // A matching component can contain more than one landmark. Once its primary
  // point is established, observations rejected by that point must still get
  // a chance to form independent tracks. Keep the current cameras fixed.
  for (int round = 0; round < maximum_rounds; ++round) {
    const size_t before = model.Observations();
    for (const auto& track : graph.tracks) {
      std::vector<Observation> unassigned;
      for (const auto& o : track)
        if (model.images[o.image].registered && model.images[o.image].points[o.feature] == NoPoint)
          unassigned.push_back(o);
      if (unassigned.size() < 2)
        continue;
      uint64_t identity = NoPoint;
      AddPoint(model, unassigned, identity, false, min_range);
    }
    model.Filter(6., .5, 0, nullptr, min_range);
    if (model.Observations() == before)
      break;
  }
  const size_t after_points = std::count_if(model.points.begin(), model.points.end(),
                                          [](const auto& p) { return !p.track.empty(); });
  return {{"added_points", after_points - before_points},
          {"added_observations", model.Observations() - before_observations},
          {"cameras_fixed", true}, {"seconds", Seconds(started)}};
}
}  // namespace

size_t Correspondences(const Reconstruction& model, const std::vector<Pair>& pairs,
                       const std::vector<size_t>& neighbors, uint32_t id,
                       std::vector<Eigen::Vector3d>* xyz,
                       std::vector<uint32_t>* features,
                       std::vector<uint64_t>* identities) {
  const auto& im = model.images[id];
  std::vector<uint8_t> supported(im.pixels.size());
  struct Vote {
    size_t count = 0;
    double score = 0;
  };
  std::map<uint32_t, std::map<uint64_t, Vote>> votes;
  for (size_t index : neighbors) {
    const auto& pair = pairs[index];
    const bool first = pair.a == id;
    const auto& other = model.images[first ? pair.b : pair.a];
    if (!other.registered)
      continue;
    for (const auto& match : pair.inliers) {
      const uint32_t feature = first ? match.a : match.b;
      const uint64_t point = other.points[first ? match.b : match.a];
      if (point == NoPoint)
        continue;
      supported[feature] = 1;
      if (xyz) {
        auto& vote = votes[feature][point];
        ++vote.count;
        vote.score += match.score;
      }
    }
  }
  if (!xyz)
    return std::count(supported.begin(), supported.end(), uint8_t(1));
  struct Candidate {
    uint32_t feature;
    uint64_t point;
    Vote vote;
  };
  std::vector<Candidate> candidates;
  for (const auto& [feature, options] : votes) {
    Candidate best{feature, NoPoint, {}};
    for (const auto& [point, vote] : options)
      if (vote.count > best.vote.count ||
          (vote.count == best.vote.count && vote.score > best.vote.score))
        best = {feature, point, vote};
    candidates.push_back(best);
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.vote.count != b.vote.count)
      return a.vote.count > b.vote.count;
    if (a.vote.score != b.vote.score)
      return a.vote.score > b.vote.score;
    return a.feature < b.feature;
  });
  std::set<uint64_t> used;
  for (const auto& candidate : candidates) {
    if (used.insert(candidate.point).second) {
      const auto& p = model.points[candidate.point].xyz;
      xyz->push_back(p);
      features->push_back(candidate.feature);
      identities->push_back(candidate.point);
    }
  }
  return xyz->size();
}

namespace {
bool PredictImageRotation(const Scene& scene, const Reconstruction& model,
                          const std::vector<Pair>& pairs, const std::vector<size_t>& neighbors,
                          uint32_t id, const ImuPriorContext& imu, bool in_nav_frame,
                          Eigen::Matrix3d& R_pred) {
  if (!imu.available)
    return false;
  size_t best_shared = 0, best_inliers = 0;
  uint32_t best_nbr = UINT32_MAX;
  Eigen::Matrix3d best_rel = Eigen::Matrix3d::Identity();
  for (size_t index : neighbors) {
    const auto& pair = pairs[index];
    const bool first = pair.a == id;
    const uint32_t nbr = first ? pair.b : pair.a;
    if (!model.images[nbr].registered)
      continue;
    Eigen::Matrix3d R_rel;
    if (!imu.RelativeRotation(scene, nbr, id, R_rel))
      continue;
    size_t shared = 0;
    for (const auto& m : pair.inliers)
      if (model.images[nbr].points[first ? m.b : m.a] != NoPoint)
        ++shared;
    if (shared == 0)
      continue;
    if (shared > best_shared || (shared == best_shared && pair.inliers.size() > best_inliers) ||
        (shared == best_shared && pair.inliers.size() == best_inliers && nbr < best_nbr)) {
      best_shared = shared;
      best_inliers = pair.inliers.size();
      best_nbr = nbr;
      best_rel = R_rel;
    }
  }
  if (best_nbr != UINT32_MAX) {
    R_pred = best_rel * model.images[best_nbr].pose.Rotation().toRotationMatrix();
    return true;
  }
  const uint32_t cam_id = scene.images[id].camera;
  if (in_nav_frame && imu.verified[cam_id] && imu.source[cam_id] == "navigation") {
    R_pred = imu.boresight[cam_id] * imu.body_rotation[id].conjugate().toRotationMatrix();
    return true;
  }
  return false;
}
}  // namespace

bool SolvePnPKnownRotation(const Camera& cam, const ModelImage& image,
                           const std::vector<Eigen::Vector3d>& xyz,
                           const std::vector<uint32_t>& features, const Eigen::Matrix3d& R_pred,
                           const Eigen::Vector3d* navigation, uint32_t id, Pose& out_pose,
                           size_t* out_inliers, size_t* out_cells) {
  const size_t n = xyz.size();
  if (n < 24)
    return false;
  std::vector<Eigen::Vector3d> pts(n), rays(n), rx(n);
  for (size_t i = 0; i < n; ++i) {
    pts[i] = xyz[i];
    rays[i] = cam.Ray(image.pixels[features[i]]);
    rx[i] = R_pred * pts[i];
  }
  const Eigen::Quaterniond q_pred(R_pred);
  Pose best_pose;
  size_t best_loose = 0;
  double best_loose_cost = INFINITY;
  std::mt19937 rng(id * 2654435761u ^ 0x517cc1b7u);
  std::uniform_int_distribution<size_t> choose(0, n - 1);
  size_t trials = 512;
  for (size_t trial = 0; trial < trials; ++trial) {
    const size_t i = choose(rng);
    size_t j = 0;
    do {
      j = choose(rng);
    } while (j == i);
    if (std::abs(rays[i].dot(rays[j])) > 1. - 1e-8)
      continue;
    Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (size_t k : {i, j}) {
      const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - rays[k] * rays[k].transpose();
      N.noalias() += P;
      rhs.noalias() -= P * rx[k];
    }
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(N);
    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1e-8)
      continue;
    const Eigen::Vector3d t = ldlt.solve(rhs);
    if (!t.allFinite())
      continue;
    if ((rx[i] + t).dot(rays[i]) <= 0 || (rx[j] + t).dot(rays[j]) <= 0)
      continue;
    Pose cand;
    cand.Set(q_pred, t);
    if (navigation && (cand.Center() - *navigation).norm() > NavigationGate)
      continue;
    size_t support = 0;
    double cost = 0;
    for (size_t k = 0; k < n; ++k) {
      const Eigen::Vector3d v = cand.Apply(pts[k]);
      const double err =
          v.z() > 0 ? (cam.Project(v) - image.pixels[features[k]]).squaredNorm() : INFINITY;
      support += err <= 144.;
      cost += std::min(err, 144.);
    }
    if (support > best_loose || (support == best_loose && cost < best_loose_cost)) {
      best_pose = cand;
      best_loose = support;
      best_loose_cost = cost;
    }
    if (best_loose >= 24) {
      const double success = std::pow(double(best_loose) / n, 2);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 512.)));
    }
  }
  if (best_loose < 24)
    return false;
  auto strict_score = [&](const Pose& pose, size_t& support, double& cost, size_t& cell_count) {
    if (navigation && (pose.Center() - *navigation).norm() > NavigationGate)
      return false;
    if (RotationAngleDeg(pose.Rotation().toRotationMatrix() * R_pred.transpose()) > 5.0)
      return false;
    support = 0;
    cost = 0;
    std::set<int> cells;
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d v = pose.Apply(pts[i]);
      const Eigen::Vector2d& px = image.pixels[features[i]];
      const double err = v.z() > 0 ? (cam.Project(v) - px).squaredNorm() : INFINITY;
      if (err <= 36.) {
        ++support;
        cells.insert(cam.CoverageCell(px));
      }
      cost += std::min(err, 36.);
    }
    cell_count = cells.size();
    return true;
  };
  Pose cur = best_pose;
  size_t cur_support = 0, cur_cells = 0;
  double cur_cost = INFINITY;
  strict_score(cur, cur_support, cur_cost, cur_cells);
  for (int round = 0; round < 2; ++round) {
    const double threshold = round == 0 ? 12.0 : 6.0;
    std::vector<Eigen::Vector3d> fit_points;
    std::vector<Eigen::Vector2d> fit_pixels;
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d v = cur.Apply(pts[i]);
      const Eigen::Vector2d& px = image.pixels[features[i]];
      if (v.z() > 0 && (cam.Project(v) - px).norm() <= threshold) {
        fit_points.push_back(pts[i]);
        fit_pixels.push_back(px);
      }
    }
    if (fit_points.size() < 6)
      break;
    Pose cand = cur;
    RefinePose(cam, cand, fit_points, fit_pixels);
    size_t cand_support = 0, cand_cells = 0;
    double cand_cost = INFINITY;
    if (strict_score(cand, cand_support, cand_cost, cand_cells) &&
        (cand_support > cur_support || (cand_support == cur_support && cand_cost < cur_cost))) {
      cur = cand;
      cur_support = cand_support;
      cur_cost = cand_cost;
      cur_cells = cand_cells;
    } else if (round == 1) {
      break;
    }
  }
  if (cur_support < MinimumImageObservations || cur_cells < MinimumImageCells)
    return false;
  out_pose = cur;
  if (out_inliers)
    *out_inliers = cur_support;
  if (out_cells)
    *out_cells = cur_cells;
  return true;
}

// With the model in the navigation frame, pose hypotheses whose centre is beyond the navigation
// gate are rejected: repeated texture can otherwise support a pose shifted along the pattern.
PoseEstimate EstimateImagePose(const Scene& scene, const Reconstruction& model,
                               const std::vector<Pair>& pairs,
                               const std::vector<size_t>& neighbors, uint32_t id,
                               const std::vector<Eigen::Vector3d>& xyz,
                               const std::vector<uint32_t>& features,
                               const Eigen::Vector3d* navigation, const ImuPriorContext& imu,
                               bool in_nav_frame) {
  PoseEstimate result;
  if (xyz.size() < 24)
    return result;
  const auto& image = model.images[id];
  const auto& cam = model.cameras[image.camera];
  Pose selected;
  size_t maximum = 0;
  double best_cost = INFINITY;
  auto score = [&](const Pose& pose) {
    if (navigation && (pose.Center() - *navigation).norm() > NavigationGate)
      return false;
    size_t support = 0;
    double cost = 0;
    for (size_t i = 0; i < xyz.size(); ++i) {
      const auto v = pose.Apply(xyz[i]);
      const double error =
          v.z() > 0 ? (cam.Project(v) - image.pixels[features[i]]).squaredNorm() : INFINITY;
      support += error <= 36;
      cost += std::min(error, 36.);
    }
    if (support > maximum || (support == maximum && cost < best_cost)) {
      selected = pose;
      maximum = support;
      best_cost = cost;
      return true;
    }
    return false;
  };
  // Bearing rays directly serve the minimal P3P solver without perspective blowup;
  // consensus scoring stays in original fisheye image pixels.
  std::vector<Eigen::Vector3d> rays;
  rays.reserve(xyz.size());
  for (size_t i = 0; i < xyz.size(); ++i)
    rays.push_back(cam.Ray(image.pixels[features[i]]));
  std::mt19937 rng(id * 2654435761u ^ 0x9e3779b9u);
  std::uniform_int_distribution<size_t> choose(0, xyz.size() - 1);
  size_t trials = 2000;
  for (size_t trial = 0; trial < trials; ++trial) {
    std::array<size_t, 3> ids;
    for (size_t k = 0; k < ids.size(); ++k) {
      size_t picked;
      do {
        picked = choose(rng);
      } while (std::find(ids.begin(), ids.begin() + k, picked) != ids.begin() + k);
      ids[k] = picked;
    }
    const Eigen::Vector3d ab = xyz[ids[1]] - xyz[ids[0]];
    const Eigen::Vector3d ac = xyz[ids[2]] - xyz[ids[0]];
    if (ab.cross(ac).norm() <= 1e-8 * ab.norm() * ac.norm())
      continue;
    const auto candidates =
        SolveP3P({xyz[ids[0]], xyz[ids[1]], xyz[ids[2]]},
                 {rays[ids[0]], rays[ids[1]], rays[ids[2]]});
    for (const auto& cand : candidates)
      score(cand);
    if (maximum >= 24) {
      const double success = std::pow(double(maximum) / xyz.size(), 3);
      const double needed = success >= 1 ? 32 : std::ceil(std::log(.001) / std::log1p(-success));
      trials = std::min(trials, size_t(std::clamp(needed, 32., 2000.)));
    }
  }
  bool free_ok = false;
  size_t free_cells = 0;
  if (maximum >= 24) {
    for (int round = 0; round < 2; ++round) {
      std::vector<Eigen::Vector3d> fit_points;
      std::vector<Eigen::Vector2d> fit_pixels;
      for (size_t i = 0; i < xyz.size(); ++i) {
        const Eigen::Vector3d& point = xyz[i];
        const auto v = selected.Apply(point);
        const auto& pixel = image.pixels[features[i]];
        if (v.z() > 0 && (cam.Project(v) - pixel).norm() <= 6) {
          fit_points.push_back(point);
          fit_pixels.push_back(pixel);
        }
      }
      Pose pose = selected;
      RefinePose(cam, pose, fit_points, fit_pixels);
      if (!score(pose))
        break;
    }
    std::set<int> cells;
    for (size_t i = 0; i < xyz.size(); ++i) {
      const auto v = selected.Apply(xyz[i]);
      const auto& pixel = image.pixels[features[i]];
      if (v.z() > 0 && (cam.Project(v) - pixel).norm() <= 6)
        cells.insert(cam.CoverageCell(pixel));
    }
    free_cells = cells.size();
    free_ok = maximum >= MinimumImageObservations && free_cells >= MinimumImageCells;
  }
  Eigen::Matrix3d R_pred;
  if (PredictImageRotation(scene, model, pairs, neighbors, id, imu, in_nav_frame, R_pred)) {
    if (!free_ok) {
      Pose known_pose;
      size_t known_inliers = 0, known_cells = 0;
      if (!SolvePnPKnownRotation(cam, image, xyz, features, R_pred, navigation, id, known_pose,
                                 &known_inliers, &known_cells))
        return result;
      result.ok = true;
      result.pose = known_pose;
      result.inliers = known_inliers;
      result.occupied_cells = known_cells;
      result.imu_action = PoseEstimate::ImuAction::Rescued;
      return result;
    }
    const double angle_err =
        RotationAngleDeg(selected.Rotation().toRotationMatrix() * R_pred.transpose());
    if (angle_err > 3.0) {
      Pose known_pose;
      size_t known_inliers = 0, known_cells = 0;
      if (SolvePnPKnownRotation(cam, image, xyz, features, R_pred, navigation, id, known_pose,
                                &known_inliers, &known_cells)) {
        result.ok = true;
        result.pose = known_pose;
        result.inliers = known_inliers;
        result.occupied_cells = known_cells;
        result.imu_action = PoseEstimate::ImuAction::Overruled;
        return result;
      }
      if (angle_err > 8.0) {
        result.imu_action = PoseEstimate::ImuAction::Rejected;
        return result;
      }
    }
  } else if (!free_ok) {
    return result;
  }
  result.ok = true;
  result.pose = selected;
  result.inliers = maximum;
  result.occupied_cells = free_cells;
  return result;
}

Eigen::Vector3d LocalNavigationTarget(const Scene& scene, const Reconstruction& model,
                                      const std::vector<Pair>& pairs,
                                      const std::vector<size_t>& neighbors,
                                      const std::vector<Eigen::Vector3d>& positions, uint32_t id,
                                      Eigen::Vector3d* out_offset) {
  if (out_offset)
    out_offset->setZero();
  if (id >= positions.size() || !positions[id].allFinite())
    return Eigen::Vector3d::Zero();
  constexpr double kMaxSaneDriftM = 5.0;
  std::array<std::vector<double>, 3> axes;
  std::set<uint32_t> used;
  auto push_neighbor = [&](uint32_t v) {
    if (v >= model.images.size() || v >= positions.size() || !model.images[v].registered ||
        !positions[v].allFinite() || !used.insert(v).second)
      return;
    const Eigen::Vector3d dv = model.images[v].pose.Center() - positions[v];
    if (!dv.allFinite() || dv.norm() > kMaxSaneDriftM)
      return;
    for (int k = 0; k < 3; ++k)
      axes[size_t(k)].push_back(dv[k]);
  };
  for (const size_t pidx : neighbors) {
    const auto& pr = pairs[pidx];
    push_neighbor(pr.a == id ? pr.b : pr.a);
  }
  if (axes[0].size() < 2 && id < scene.images.size()) {
    const double t_id = ExposureTime(scene.images[id]);
    for (uint32_t v = 0; v < model.images.size() && v < scene.images.size(); ++v) {
      if (!model.images[v].registered || v >= positions.size() || !positions[v].allFinite())
        continue;
      if ((positions[v] - positions[id]).squaredNorm() <= 144.0 ||
          std::abs(ExposureTime(scene.images[v]) - t_id) <= 12.0)
        push_neighbor(v);
    }
  }
  Eigen::Vector3d offset = Eigen::Vector3d::Zero();
  if (!axes[0].empty()) {
    for (int k = 0; k < 3; ++k)
      offset[k] = Quantile(axes[size_t(k)], 0.5);
  }
  if (out_offset)
    *out_offset = offset;
  return positions[id] + offset;
}

namespace {
bool Register(const Scene& scene, Reconstruction& model, const std::vector<Pair>& pairs,
              const std::vector<size_t>& neighbors, uint32_t id,
              const Eigen::Vector3d* navigation, ImuPriorContext& imu, bool in_nav_frame) {
  std::vector<Eigen::Vector3d> xyz;
  std::vector<uint32_t> features;
  std::vector<uint64_t> identities;
  if (Correspondences(model, pairs, neighbors, id, &xyz, &features, &identities) < 24)
    return false;
  const PoseEstimate est = EstimateImagePose(scene, model, pairs, neighbors, id, xyz, features,
                                             navigation, imu, in_nav_frame);
  if (est.imu_action == PoseEstimate::ImuAction::Rescued)
    ++imu.pnp_rescued;
  else if (est.imu_action == PoseEstimate::ImuAction::Overruled)
    ++imu.pnp_overruled;
  else if (est.imu_action == PoseEstimate::ImuAction::Rejected)
    ++imu.pnp_rejected;
  if (!est.ok)
    return false;
  auto& image = model.images[id];
  const auto& cam = model.cameras[image.camera];
  const Pose& selected = est.pose;
  image.pose = selected;
  image.registered = true;
  for (size_t i = 0; i < xyz.size(); ++i) {
    const auto v = selected.Apply(model.points[identities[i]].xyz);
    if (v.z() > 1e-4 && (cam.Project(v) - image.pixels[features[i]]).norm() <= 6) {
      model.points[identities[i]].track.push_back({id, features[i]});
      image.points[features[i]] = identities[i];
    }
  }
  return true;
}
}  // namespace

std::set<uint64_t> CalibrationTracks(const Scene& scene, const Reconstruction& model,
                                     Json& report) {
  std::set<uint64_t> selected;
  std::vector<size_t> observations(model.images.size());
  std::vector<std::set<int>> cells(model.images.size());
  std::vector<uint32_t> parent(model.images.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](uint32_t id) {
    while (parent[id] != id) {
      parent[id] = parent[parent[id]];
      id = parent[id];
    }
    return id;
  };
  std::array<std::array<size_t, 4>, 2> angles{};
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const auto& point = model.points[id];
    if (point.track.size() < 3 || point.error > 2)
      continue;
    bool parallax = false;
    for (size_t a = 0; a < point.track.size() && !parallax; ++a)
      for (size_t b = a + 1; b < point.track.size(); ++b) {
        const auto ra = (point.xyz - model.images[point.track[a].image].pose.Center()).normalized();
        const auto rb = (point.xyz - model.images[point.track[b].image].pose.Center()).normalized();
        if (ra.dot(rb) <= std::cos(Pi / 180)) {
          parallax = true;
          break;
        }
      }
    if (!parallax)
      continue;
    selected.insert(id);
    for (const auto& o : point.track) {
      parent[root(o.image)] = root(point.track.front().image);
      const auto& im = model.images[o.image];
      const auto& camera = scene.cameras[im.camera];
      const auto& xy = im.pixels[o.feature];
      ++observations[o.image];
      cells[o.image].insert(camera.CoverageCell(xy));
      const double angle = std::acos(std::clamp(camera.Ray(xy).z(), -1., 1.));
      ++angles[im.camera][std::clamp(int(angle * 180 / Pi / 20), 0, 3)];
    }
  }
  std::vector<uint32_t> insufficient;
  bool connected = true;
  Json per_image = Json::array();
  for (uint32_t id = 0; id < model.images.size(); ++id)
    if (model.images[id].registered) {
      per_image.push_back({{"image_index", id},
                           {"observations", observations[id]},
                           {"occupied_cells", cells[id].size()}});
      if (observations[id] < MinimumImageObservations || cells[id].size() < MinimumImageCells)
        insufficient.push_back(id);
      connected = connected && root(id) == root(model.gauge_image);
    }
  report = {{"points", selected.size()},
            {"observations", std::accumulate(observations.begin(), observations.end(), size_t(0))},
            {"minimum_track_length", 3},
            {"minimum_angle_degrees", 1},
            {"maximum_mean_error_px", 2},
            {"minimum_image_observations", 32},
            {"minimum_image_cells", 8},
            {"minimum_supported_angle_bands", 3},
            {"minimum_observations_per_angle_band", 100},
            {"image_graph_connected", connected},
            {"observations_by_angle", angles},
            {"per_image", per_image},
            {"insufficient_images", insufficient}};
  if (!insufficient.empty()) {
    const auto id = insufficient.front();
    throw CalibrationCoverageIncomplete(
        insufficient, "Calibration lacks image coverage: " + scene.images[id].name + " (" +
                          std::to_string(observations[id]) + " observations, " +
                          std::to_string(cells[id].size()) + " cells)");
  }
  if (!connected)
    throw std::runtime_error("Calibration track graph is disconnected");
  for (uint32_t cid = 0; cid < angles.size(); ++cid) {
    const auto& bins = angles[cid];
    const bool used = std::any_of(model.images.begin(), model.images.end(), [&](const auto& image) {
      return image.registered && image.camera == cid;
    });
    if (used && std::count_if(bins.begin(), bins.end(), [](size_t n) { return n >= 100; }) < 3)
      throw std::runtime_error("Calibration needs at least three supported angle bands per lens");
  }
  return selected;
}

Reconstruction Reconstruct(const Scene& scene, const fs::path& work, int workers, Json& report,
                           bool stable_calibration, bool allow_partial, int ba_workers) {
  if (!ba_workers)
    ba_workers = workers;
  const auto started = Clock::now();
  Reconstruction m;
  m.cameras = scene.cameras;
  m.images.resize(scene.images.size());
  double registration_seconds = 0., triangulation_seconds = 0., filter_seconds = 0.;

  std::vector<Eigen::Vector3d> nav;
  auto active_min_range = [&] { return nav.empty() ? 0.0 : MinMetricRangeM; };
  auto filter = [&] {
    const auto phase = Clock::now();
    m.Filter(6., .5, 0, nullptr, active_min_range());
    filter_seconds += Seconds(phase);
  };

  // --- Stage 0: Features, IMU init, Pair verification, Compaction, Soft Stereo Rig discovery ---
  FeatureCompaction compaction;
  auto colors = LoadFeatures(scene, work, m, workers);
  const double cache_read_seconds = Seconds(started);

  const auto catalog = ReadJson(work / "cache/pairs.json");
  std::vector<std::array<uint32_t, 2>> candidates;
  for (const auto& pair : catalog.at("pairs"))
    candidates.push_back(pair.get<std::array<uint32_t, 2>>());

  const auto geometry_started = Clock::now();
  ImuPriorContext imu;
  imu.Initialize(scene);
  const int geometry_workers =
      std::clamp(int(std::thread::hardware_concurrency()), workers, 32);
  auto pairs = VerifyPairs(scene, m, work, candidates, geometry_workers, imu);
  const double geometry_seconds = Seconds(geometry_started);

  const auto graph_started = Clock::now();
  compaction.Compact(m, pairs, colors);
  Log("Compacted features: " + std::to_string(compaction.features_before) + " -> " +
      std::to_string(compaction.features_after));

  const auto positions = NavigationPositions(scene);
  ExposureKinematics kinematics;
  if (!scene.navigation.empty() && !scene.enh.empty())
    kinematics = ReadExposureKinematics(scene);
  std::string rig_mode = "none";
  std::vector<RigFrame> rig_frames = BuildRigFrames(
      scene, kinematics, imu.available && imu.verified[0] && imu.verified[1], rig_mode);
  Log("SfM soft stereo rig: mode=" + rig_mode + ", frames=" + std::to_string(rig_frames.size()));

  // --- Stage 1: Global Rotation Averaging & Clean Pair Filtering ---
  auto rot = SolveGlobalRotations(scene, pairs, imu, rig_frames);
  const Json metric_alias_filter =
      FilterMetricAliasPairs(scene, m, pairs, positions, imu, rig_frames, rot, geometry_workers);
  std::vector<Pair> clean_pairs;
  clean_pairs.reserve(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i)
    if (i < rot.clean_pair_mask.size() && rot.clean_pair_mask[i])
      clean_pairs.push_back(pairs[i]);

  Tracks graph(m, clean_pairs);
  std::vector<uint64_t> points(graph.tracks.size(), NoPoint);
  std::vector<std::vector<size_t>> full_adjacency(m.images.size());
  for (size_t i = 0; i < pairs.size(); ++i)
    if (!pairs[i].inliers.empty()) {
      full_adjacency[pairs[i].a].push_back(i);
      full_adjacency[pairs[i].b].push_back(i);
    }
  const double graph_seconds = Seconds(graph_started);

  // --- Stage 2: Joint Camera + 3D-Point Global Positioning (+ ENH SE(3) alignment) ---
  auto pos = SolveGlobalPositions(scene, m, clean_pairs, graph, positions, imu, rig_frames, rot,
                                  ba_workers);
  for (uint32_t id = 0; id < m.images.size(); ++id) {
    if (id < rot.in_component.size() && rot.in_component[id] && id < pos.valid.size() &&
        pos.valid[id]) {
      const Eigen::Quaterniond q(rot.rotations[id]);
      m.images[id].pose.Set(q.normalized(), -(rot.rotations[id] * pos.centers[id]));
      m.images[id].registered = true;
    }
  }
  if (m.Registered() < 2)
    throw std::runtime_error("Global SfM recovered fewer than 2 connected images");

  // Select two farthest distinct registered images as gauge/scale reference pair.
  auto farthest_registered = [&](uint32_t ref, bool exclude_ref) -> uint32_t {
    uint32_t best_id = ref;
    double best_d2 = -1.0;
    const Eigen::Vector3d cref = m.images[ref].pose.Center();
    for (uint32_t id = 0; id < m.images.size(); ++id) {
      if (!m.images[id].registered || (exclude_ref && id == ref))
        continue;
      const double d2 = (m.images[id].pose.Center() - cref).squaredNorm();
      if (d2 > best_d2) {
        best_d2 = d2;
        best_id = id;
      }
    }
    return best_id;
  };
  const uint32_t seed_ref =
      m.images[rot.root_image].registered ? rot.root_image : farthest_registered(0, false);
  m.gauge_image = farthest_registered(seed_ref, false);
  m.scale_image = farthest_registered(m.gauge_image, true);
  m.gauge_baseline =
      (m.images[m.gauge_image].pose.Center() - m.images[m.scale_image].pose.Center()).norm();

  Json navigation_frame = {{"used", false}};
  std::vector<RelativeRotationPrior> rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
  if (pos.aligned_to_nav) {
    nav = positions;
    imu.RefreshFromNavigationModel(scene, m);
    rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
    if (rig_mode == "none" && imu.available && imu.verified[0] && imu.verified[1] &&
        !kinematics.body_rotation.empty()) {
      rig_frames = BuildRigFrames(scene, kinematics, true, rig_mode);
      Log("SfM soft stereo rig (post-nav refresh): mode=" + rig_mode +
          ", frames=" + std::to_string(rig_frames.size()));
    }
    navigation_frame = {{"used", true},
                        {"method", "global_se3"},
                        {"registered_images", m.Registered()},
                        {"scale", pos.report.value("align_scale", 1.0)},
                        {"median_error_m", pos.report.value("align_median_m", 0.0)}};
  }

  // --- Stage 3: Global Parallel Multi-View Triangulation ---
  const Json tri_report =
      GlobalTriangulateTracks(m, graph, points, geometry_workers, active_min_range());
  triangulation_seconds += tri_report.value("seconds", 0.0);
  filter();

  // Unified SfM BA helper: early soft stereo Rig (1.0 deg / 4 cm / Huber 2.0), drift-free
  // BodyRelativePositionPrior on verified IMU lenses, world RelativePositionPrior on unverified
  // lenses, RelativeRotationPrior, and weak Cauchy global navigation anchor.
  auto ba = [&](const std::string& stage, int iterations, const std::set<uint32_t>& variable = {},
                const std::set<uint64_t>& selected = {}, double function_tolerance = 0.) {
    OptimizationOptions opt;
    opt.workers = ba_workers;
    opt.iterations = iterations;
    opt.function_tolerance = function_tolerance;
    opt.variable_images = variable;
    opt.navigation = nav;
    opt.selected_points = selected;
    opt.relative_rotations = rel_rot_priors;
    opt.rig_config = SoftSfMRigConfig();
    if (rig_frames.size() >= 4)
      opt.frames = rig_frames;
    if (!nav.empty()) {
      opt.body_relative_positions = BuildBodyRelativePositionPriors(scene, m, nav, imu);
      const std::array<bool, 2> skip_verified = {imu.available && imu.verified[0],
                                                 imu.available && imu.verified[1]};
      opt.relative_positions = BuildRelativePositionPriors(scene, m, nav, skip_verified);
    }
    return Optimize(m, scene.cameras, stage, opt);
  };

  auto unregister = [&](const std::vector<uint32_t>& ids) {
    for (uint32_t id : ids)
      m.images[id].registered = false;
    for (auto& point : m.points)
      point.track.erase(
          std::remove_if(point.track.begin(), point.track.end(),
                         [&](const auto& o) { return !m.images[o.image].registered; }),
          point.track.end());
    filter();
  };

  Json optimization = Json::array();
  Json completion = Json::array();
  Json calibration_selection = Json::array();

  // --- Stage 4: Initial Full-Scene BA (fixed intrinsics) ---
  optimization.push_back(ba("fixed", 80, {}, {}, 1e-5));
  filter();
  completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
  auto is_nav_source = [](const std::string& s) {
    return s == "navigation" || s == "navigation_relative";
  };
  if (!nav.empty() && imu.available &&
      (!is_nav_source(imu.source[0]) || !is_nav_source(imu.source[1]))) {
    imu.RefreshFromNavigationModel(scene, m);
    rel_rot_priors = imu.BuildRelativeRotationPriors(scene);
    if (rig_mode == "none" && imu.verified[0] && imu.verified[1] &&
        !kinematics.body_rotation.empty()) {
      rig_frames = BuildRigFrames(scene, kinematics, true, rig_mode);
    }
  }

  // --- Stage 5: Isolated / Starved / Unregistered Frame Rescue (PnP + GuidedRegisterStalled) ---
  size_t pnp_rescued = 0;
  size_t guided_rounds = 0, guided_attempted = 0, guided_registered = 0;
  double guided_rescue_seconds = 0.;
  std::set<uint32_t> recent;

  auto rescue_unregistered = [&]() -> size_t {
    if (m.Registered() >= m.images.size())
      return 0;
    const size_t before_reg = m.Registered();
    const auto rescue_started = Clock::now();
    // Pass A: Pure visual PnP (local-nav gated first, high-confidence ungated fallback for POS jumps).
    for (int pass = 0; pass < 2 && m.Registered() < m.images.size(); ++pass) {
      std::vector<std::pair<size_t, uint32_t>> cands;
      for (uint32_t id = 0; id < m.images.size(); ++id) {
        if (m.images[id].registered)
          continue;
        const size_t cnt = Correspondences(m, pairs, full_adjacency[id], id);
        if (cnt >= 24)
          cands.emplace_back(cnt, id);
      }
      std::sort(cands.rbegin(), cands.rend());
      size_t added_this_pass = 0;
      for (const auto& [cnt, id] : cands) {
        (void)cnt;
        Eigen::Vector3d local_nav;
        const Eigen::Vector3d* nav_ptr = nullptr;
        if (!nav.empty()) {
          local_nav = LocalNavigationTarget(scene, m, pairs, full_adjacency[id], positions, id);
          nav_ptr = &local_nav;
        }
        bool ok = Register(scene, m, pairs, full_adjacency[id], id, nav_ptr, imu, !nav.empty());
        if (!ok && !nav.empty()) {
          std::vector<Eigen::Vector3d> xyz;
          std::vector<uint32_t> feats;
          std::vector<uint64_t> ids;
          if (Correspondences(m, pairs, full_adjacency[id], id, &xyz, &feats, &ids) >= 48) {
            const PoseEstimate est = EstimateImagePose(scene, m, pairs, full_adjacency[id], id, xyz,
                                                       feats, nullptr, imu, true);
            if (est.imu_action == PoseEstimate::ImuAction::Rescued)
              ++imu.pnp_rescued;
            else if (est.imu_action == PoseEstimate::ImuAction::Overruled)
              ++imu.pnp_overruled;
            else if (est.imu_action == PoseEstimate::ImuAction::Rejected)
              ++imu.pnp_rejected;
            if (est.ok && est.inliers >= 48 && est.occupied_cells >= 10) {
              const auto& cam = m.cameras[m.images[id].camera];
              std::vector<double> errs;
              errs.reserve(xyz.size());
              for (size_t k = 0; k < xyz.size(); ++k) {
                const Eigen::Vector3d v = est.pose.Apply(xyz[k]);
                if (v.z() <= 1e-4)
                  continue;
                const double e = (cam.Project(v) - m.images[id].pixels[feats[k]]).norm();
                if (e <= 6.0)
                  errs.push_back(e);
              }
              if (errs.size() >= 48 && Quantile(errs, 0.5) <= 2.0) {
                m.images[id].pose = est.pose;
                m.images[id].registered = true;
                for (size_t k = 0; k < xyz.size(); ++k) {
                  const Eigen::Vector3d v = est.pose.Apply(m.points[ids[k]].xyz);
                  if (v.z() > 1e-4 && (cam.Project(v) - m.images[id].pixels[feats[k]]).norm() <= 6.0) {
                    m.points[ids[k]].track.push_back({id, feats[k]});
                    m.images[id].points[feats[k]] = ids[k];
                  }
                }
                ok = true;
              }
            }
          }
        }
        if (ok) {
          ++pnp_rescued;
          ++added_this_pass;
          std::set<uint32_t> touched;
          for (uint32_t track : graph.lookup[id])
            if (track != UINT32_MAX)
              touched.insert(track);
          for (uint32_t track : touched)
            AddPoint(m, graph.tracks[track], points[track], false, active_min_range());
        }
      }
      if (added_this_pass == 0)
        break;
    }
    registration_seconds += Seconds(rescue_started);

    // Pass B: Descriptor-guided 2D-3D rescue for remaining images (if navigation available).
    for (int gr = 0; !nav.empty() && m.Registered() < m.images.size() && gr < 2; ++gr) {
      const auto gr_started = Clock::now();
      ++guided_rounds;
      const size_t n_rescued = GuidedRegisterStalled(
          work, scene, m, pairs, full_adjacency, positions, imu, compaction, colors, graph, points,
          recent, guided_attempted);
      guided_rescue_seconds += Seconds(gr_started);
      if (n_rescued == 0)
        break;
      guided_registered += n_rescued;
    }
    return m.Registered() > before_reg ? (m.Registered() - before_reg) : 0;
  };

  // Unregister any image whose Global Positioning + triangulation support is starved (< 32 obs or
  // < 8 coverage cells) so visual PnP / guided rescue cleanly re-localizes it against the refined
  // global 3D structure instead of carrying a misplaced pose into CalibrationTracks.
  {
    std::vector<uint32_t> starved;
    for (uint32_t id = 0; id < m.images.size(); ++id) {
      if (!m.images[id].registered || id == m.gauge_image || id == m.scale_image)
        continue;
      const auto& im = m.images[id];
      const auto& cam = scene.cameras[im.camera];
      size_t obs = 0;
      std::set<int> cells;
      for (size_t f = 0; f < im.points.size(); ++f) {
        if (im.points[f] != NoPoint) {
          ++obs;
          cells.insert(cam.CoverageCell(im.pixels[f]));
        }
      }
      if (obs < MinimumImageObservations || cells.size() < MinimumImageCells)
        starved.push_back(id);
    }
    if (!starved.empty()) {
      Log("Re-localizing " + std::to_string(starved.size()) +
          " weakly-supported global-SfM image(s) via visual PnP rescue");
      unregister(starved);
    }
  }

  if (m.Registered() < m.images.size()) {
    if (rescue_unregistered() > 0) {
      completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
      optimization.push_back(ba("fixed", 80, {}, {}, 1e-5));
      filter();
    }

    if (m.Registered() < m.images.size()) {
      std::vector<uint32_t> missing_ids;
      for (uint32_t id = 0; id < m.images.size(); ++id)
        if (!m.images[id].registered)
          missing_ids.push_back(id);
      WriteJson(work / "cache/unregistered.json", Json(missing_ids));
#ifndef GEOSUN_DELIVERY_MODE
      for (uint32_t id : missing_ids)
        Log("Unregistered " + scene.images[id].name + ": " +
            std::to_string(Correspondences(m, pairs, full_adjacency[id], id)) +
            " candidate observations");
      Log("Global SfM incomplete: " + std::to_string(m.Registered()) + "/" +
          std::to_string(m.images.size()));
#endif
      if (!allow_partial)
        throw RegistrationIncomplete(missing_ids);
      Log("Finalize registered subset (" + std::to_string(m.Registered()) + "/" +
          std::to_string(m.images.size()) + ")");
    }
  }

  // --- Stage 6: Initial Radial Calibration, Guided Densification, Final Calibration BA, Seam Audit ---
  // Calibrate focal + radial distortion BEFORE GuidedDensifyTracks and CalibrationTracks (<= 2 px
  // gate) so wide-angle tracks distorted under factory .pro intrinsics are triangulated first and
  // valid frames are not falsely omitted prior to calibration.
  optimization.push_back(ba("radial", 100, {}, {}, 1e-4));
  filter();
  completion.push_back(CompleteTracks(m, graph, points, active_min_range()));

  const Json guided_densify_report = GuidedDensifyTracks(
      work, m, pairs, full_adjacency, compaction, colors, graph, active_min_range());

  Json calibration_completion = Json::array();
  std::set<uint32_t> calibration_rescue_tried;
  auto calibrate = [&](const char* stage, int iterations, bool skip_redundant_fixed = false) {
    bool dropped_any = false;
    for (;;) {
      filter();
      const size_t obs_before = m.Observations();
      auto unassigned = CompleteUnassignedTracks(m, graph, active_min_range());
      const size_t added_obs = unassigned.at("added_observations").get<size_t>();
      calibration_completion.push_back(std::move(unassigned));
      Json support;
      std::set<uint64_t> selected;
      try {
        selected = CalibrationTracks(scene, m, support);
      } catch (const CalibrationCoverageIncomplete& missing) {
        support["used"] = false;
        calibration_selection.push_back(std::move(support));
        std::vector<uint32_t> retryable;
        for (uint32_t id : missing.images) {
          if (id != m.gauge_image && id != m.scale_image && !calibration_rescue_tried.count(id))
            retryable.push_back(id);
        }
        if (!retryable.empty()) {
          for (uint32_t id : retryable)
            calibration_rescue_tried.insert(id);
          Log("Re-localizing " + std::to_string(retryable.size()) +
              " low-coverage calibration image(s) via visual PnP rescue");
          unregister(retryable);
          if (rescue_unregistered() > 0) {
            completion.push_back(CompleteTracks(m, graph, points, active_min_range()));
            optimization.push_back(ba("fixed", 60, {}, {}, 1e-5));
          }
          std::vector<uint32_t> still_missing;
          for (uint32_t id : retryable)
            if (!m.images[id].registered)
              still_missing.push_back(id);
          if (!still_missing.empty()) {
            if (!allow_partial) {
              std::vector<uint32_t> all_missing;
              for (uint32_t id = 0; id < m.images.size(); ++id)
                if (!m.images[id].registered)
                  all_missing.push_back(id);
              WriteJson(work / "cache/unregistered.json", Json(all_missing));
              throw RegistrationIncomplete(all_missing);
            }
#ifndef GEOSUN_DELIVERY_MODE
            for (uint32_t id : still_missing)
              Log("Omit from final calibration: " + scene.images[id].name +
                  " (visual PnP rescue failed)");
#endif
          }
          dropped_any = true;
          continue;
        }
        if (!allow_partial) {
          WriteJson(work / "cache/unregistered.json", Json(missing.images));
          throw RegistrationIncomplete(missing.images);
        }
        for (uint32_t id : missing.images) {
          if (id == m.gauge_image || id == m.scale_image)
            throw std::runtime_error("Calibration cannot retain its reference images: " +
                                     scene.images[id].name);
          Log("Omit from final calibration: " + scene.images[id].name +
              " (insufficient reliable track coverage)");
        }
        dropped_any = true;
        unregister(missing.images);
        continue;
      }
      support["optimization_tracks"] = stable_calibration ? "stable" : "all";
      support["used"] = true;
      calibration_selection.push_back(std::move(support));
      if (skip_redundant_fixed && !stable_calibration && !dropped_any &&
          added_obs <= std::max<size_t>(1, size_t(obs_before * 0.0005)) &&
          !optimization.empty() && optimization.back().at("converged").get<bool>())
        break;
      if (!stable_calibration)
        selected.clear();
      optimization.push_back(ba(stage, iterations, {}, selected));
      break;
    }
  };

  calibrate("principal", 150);
  for (int round = 0; round < 3; ++round) {
    const size_t before = m.Observations();
    filter();
    const size_t removed = before - m.Observations();
    auto completed = CompleteTracks(m, graph, points, active_min_range());
    const size_t total_removed = removed + completed.at("removed_observations").get<size_t>();
    const size_t changed = total_removed + completed.at("added_observations").get<size_t>();
    completed["removed_observations"] = total_removed;
    completion.push_back(std::move(completed));
    if (round == 2 || (changed <= std::max<size_t>(1, size_t(before * .0005)) &&
                       optimization.back().at("converged").get<bool>()))
      break;
    optimization.push_back(ba("fixed", 100));
  }
  calibrate("fixed", 100, true);
  if (stable_calibration)
    optimization.push_back(ba("fixed", 200));
  filter();
  const auto unassigned_completion = CompleteUnassignedTracks(m, graph, active_min_range());

  // Audit ALL verified pairs BEFORE ExpandInPlace while m and pairs share compacted feature IDs.
  const Json visual_seams_audit = AuditVerifiedPairSeams(scene, m, pairs, workers);
  if (!visual_seams_audit.at("passed").get<bool>()) {
    Log("WARNING: SfM finished with " +
        std::to_string(visual_seams_audit.at("severe_seams").get<size_t>()) +
        " unresolved visual seam(s), max gap " +
        std::to_string(visual_seams_audit.at("max_gap_m").get<double>()) + " m");
  }

  const auto color_started = Clock::now();
  ColorPoints(m, colors);
  const double color_seconds = Seconds(color_started);
  compaction.ExpandInPlace(m);

  report = {{"verified_pairs", std::count_if(pairs.begin(), pairs.end(),
                                             [](const auto& p) { return !p.inliers.empty(); })},
            {"clean_pairs", clean_pairs.size()},
            {"tracks", graph.tracks.size()},
            {"compact_features",
             {{"features_before", compaction.features_before},
              {"features_after", compaction.features_after},
              {"kept_fraction",
               compaction.features_before
                   ? double(compaction.features_after) / double(compaction.features_before)
                   : 1.0}}},
            {"seconds", Seconds(started)},
            {"geometry_seconds", geometry_seconds},
            {"geometry_threads", geometry_workers},
            {"timing",
             {{"cache_read_seconds", cache_read_seconds},
              {"track_build_seconds", graph_seconds},
              {"pose_registration_seconds", registration_seconds},
              {"triangulation_seconds", triangulation_seconds},
              {"filter_seconds", filter_seconds},
              {"color_seconds", color_seconds}}},
            {"global_rotation", rot.report},
            {"metric_alias_filter", metric_alias_filter},
            {"global_position", pos.report},
            {"global_triangulation", tri_report},
            {"soft_rig",
             {{"mode", rig_mode},
              {"frames", rig_frames.size()},
              {"rot_sigma_deg", SoftSfMRigConfig().sync_rot_sigma * 180.0 / Pi},
              {"pos_sigma_m", SoftSfMRigConfig().sync_pos_sigma},
              {"huber_scale", SoftSfMRigConfig().sync_huber_scale}}},
            {"completion", completion},
            {"pnp_rescue_registered", pnp_rescued},
            {"guided_rescue",
             {{"rounds", guided_rounds},
              {"attempted_images", guided_attempted},
              {"registered_images", guided_registered},
              {"seconds", guided_rescue_seconds}}},
            {"guided_densify", guided_densify_report},
            {"unassigned_completion", unassigned_completion},
            {"pre_calibration_completion", calibration_completion},
            {"navigation_frame", navigation_frame},
            {"imu_prior",
             {{"available", imu.available},
              {"used", imu.verified[0] || imu.verified[1]},
              {"verified", imu.verified},
              {"source", imu.source},
              {"boresight_median_deg", imu.boresight_median_deg},
              {"relative_rotation_priors", rel_rot_priors.size()},
              {"pairs_checked", imu.pairs_checked},
              {"pairs_rescued", imu.pairs_rescued},
              {"pairs_overruled", imu.pairs_overruled},
              {"pairs_rejected", imu.pairs_rejected},
              {"pnp_rescued", imu.pnp_rescued},
              {"pnp_overruled", imu.pnp_overruled},
              {"pnp_rejected", imu.pnp_rejected}}},
            {"calibration_tracks", stable_calibration ? "stable" : "all"},
            {"calibration_selection", calibration_selection},
            {"visual_seams", visual_seams_audit},
            {"optimization", optimization}};

  if (m.Registered() == m.images.size()) {
    fs::remove(work / "cache/unregistered.json");
  } else {
    Json missing = Json::array();
    for (uint32_t id = 0; id < m.images.size(); ++id)
      if (!m.images[id].registered)
        missing.push_back(id);
    WriteJson(work / "cache/unregistered.json", missing);
  }
  return m;
}
}  // namespace geosun
