#include "alignment/alignment.h"
#include "core/hardware_profile.h"
#include "io/las.h"
#include "sfm/optimization.h"
#include <nanoflann.hpp>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <atomic>
#include <future>
#include <optional>
#include <random>
#include <set>
#include <unordered_map>
namespace geosun {
namespace alignment_detail {
using Points = std::vector<Eigen::Vector3d>;
struct Cloud {
  const Points* points;
  size_t kdtree_get_point_count() const { return points->size(); }
  double kdtree_get_pt(size_t i, size_t axis) const { return (*points)[i][axis]; }
  template <class Box>
  bool kdtree_get_bbox(Box&) const {
    return false;
  }
};
using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, Cloud>, Cloud,
                                                 3, size_t>;
struct Surface {
  Points points, centres, normals;
  std::vector<double> noise;
  std::vector<uint8_t> valid, coherent;
  Cloud cloud{&points};
  std::unique_ptr<Tree> tree;
  double voxel = 0.;
  Surface() = default;
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  void Index();
};
void Surface::Index() {
  tree = std::make_unique<Tree>(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  tree->buildIndex();
}
}  // namespace alignment_detail

struct LasPlaneIndex::Impl {
  LasHeader header;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  std::unique_ptr<alignment_detail::Surface> surface;
};

namespace {
using Tile = std::array<int64_t, 3>;
using alignment_detail::Cloud;
using alignment_detail::Points;
using alignment_detail::Surface;
using alignment_detail::Tree;
struct Regions {
  Eigen::Vector3d origin;
  double size;
  std::vector<Tile> tiles;
  Json report;
};
double Huber(double value, double cutoff) {
  const double a = std::abs(value);
  return a <= cutoff ? .5 * value * value : cutoff * (a - .5 * cutoff);
}
std::unique_ptr<Surface> Surfaces(const Points& points, double voxel, int workers) {
  struct Record {
    Tile key;
    size_t index;
  };
  std::vector<Record> records;
  records.reserve(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    Tile key;
    for (int j = 0; j < 3; ++j)
      key[j] = int64_t(std::floor(points[i][j] / voxel));
    records.push_back({key, i});
  }
  std::stable_sort(records.begin(), records.end(),
                   [](const auto& a, const auto& b) { return a.key < b.key; });
  auto surface = std::make_unique<Surface>();
  surface->voxel = voxel;
  for (size_t i = 0; i < records.size();) {
    size_t end = i + 1;
    Eigen::Vector3d sum = points[records[i].index];
    while (end < records.size() && records[end].key == records[i].key)
      sum += points[records[end++].index];
    surface->points.push_back(sum / double(end - i));
    i = end;
  }
  if (surface->points.size() < 20)
    throw std::runtime_error("Too few spatially distinct LAS points");
  surface->Index();
  const size_t size = surface->points.size();
  surface->centres.resize(size);
  surface->normals.resize(size);
  surface->noise.resize(size);
  surface->valid.resize(size);
  const size_t k = std::min<size_t>(20, size);
  const size_t k_sheet = std::min<size_t>(36, size);
  const double max_radius_sq = std::pow(std::max(.35, voxel * 5), 2);
  constexpr std::array<std::pair<size_t, size_t>, 16> kSheetPairs{{
      {1, 2},   {1, 3},  {2, 4},  {3, 5},  {1, 6},  {2, 7},  {4, 8},  {5, 9},
      {3, 10},  {6, 11}, {2, 9},  {4, 11}, {1, 8},  {5, 12}, {7, 13}, {3, 14},
  }};
  ParallelFor(size, workers, 1024, [&](size_t i) {
    std::array<size_t, 20> ids{};
    std::array<double, 20> squared{};
    surface->tree->knnSearch(surface->points[i].data(), k, ids.data(), squared.data());
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (size_t j = 0; j < k; ++j)
      centre += surface->points[ids[j]];
    centre /= double(k);
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (size_t j = 0; j < k; ++j) {
      const Eigen::Vector3d d = surface->points[ids[j]] - centre;
      covariance += d * d.transpose();
    }
    covariance /= double(k);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solve(covariance);
    if (solve.info() != Eigen::Success)
      throw std::runtime_error("LAS plane eigensolve failed");
    const Eigen::Vector3d values = solve.eigenvalues().cwiseMax(0.);
    surface->centres[i] = centre;
    surface->normals[i] = solve.eigenvectors().col(0);
    surface->noise[i] = std::sqrt(values[0]);
    surface->valid[i] = values[0] / std::max(values.sum(), 1e-12) < .04 &&
                        values[1] > .04 * values[2] && squared[k - 1] <= max_radius_sq &&
                        surface->noise[i] <= .08;
    // Thin two-sided walls (e.g. 10-15 cm interior partitions) make naive k=20 PCA bleed across
    // both faces, especially when one face is sparser. Recover the query point's single local sheet
    // with a slab-vs-shell concentration test that rejects uniform 3D foliage/clutter.
    if ((!surface->valid[i] || surface->noise[i] > .025) && voxel <= .22 && k_sheet >= 16) {
      std::array<size_t, 36> sids{};
      std::array<double, 36> ssq{};
      surface->tree->knnSearch(surface->points[i].data(), k_sheet, sids.data(), ssq.data());
      const Eigen::Vector3d& p = surface->points[i];
      std::array<Eigen::Vector3d, 36> rel{};
      for (size_t j = 0; j < k_sheet; ++j)
        rel[j] = surface->points[sids[j]] - p;
      const double slab = std::clamp(voxel * .45, .018, .030);
      const double shell_hi = std::min(2.6 * slab, .075);
      size_t best_count = 0;
      Eigen::Vector3d best_normal = Eigen::Vector3d::Zero();
      for (const auto& [a, b] : kSheetPairs) {
        if (b >= k_sheet)
          continue;
        Eigen::Vector3d n = rel[a].cross(rel[b]);
        const double norm = n.norm();
        if (norm < 1e-6)
          continue;
        n /= norm;
        size_t n_slab = 0, n_near = 0;
        for (size_t j = 0; j < k_sheet; ++j) {
          const double d = std::abs(rel[j].dot(n));
          if (d <= shell_hi) {
            ++n_near;
            if (d <= slab)
              ++n_slab;
          }
        }
        if (n_slab >= 12 && double(n_slab) >= .72 * double(n_near) && n_slab > best_count) {
          best_count = n_slab;
          best_normal = n;
        }
      }
      if (best_count >= 12) {
        Eigen::Vector3d sc = Eigen::Vector3d::Zero();
        double max_inlier_sq = 0.;
        size_t count = 0;
        for (size_t j = 0; j < k_sheet; ++j) {
          if (std::abs(rel[j].dot(best_normal)) <= slab) {
            sc += surface->points[sids[j]];
            max_inlier_sq = std::max(max_inlier_sq, ssq[j]);
            ++count;
          }
        }
        if (count >= 12 && max_inlier_sq <= max_radius_sq * 1.5) {
          sc /= double(count);
          Eigen::Matrix3d scov = Eigen::Matrix3d::Zero();
          for (size_t j = 0; j < k_sheet; ++j) {
            if (std::abs(rel[j].dot(best_normal)) <= slab) {
              const Eigen::Vector3d d = surface->points[sids[j]] - sc;
              scov += d * d.transpose();
            }
          }
          scov /= double(count);
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> ssolve(scov);
          if (ssolve.info() == Eigen::Success) {
            const Eigen::Vector3d sv = ssolve.eigenvalues().cwiseMax(0.);
            const Eigen::Vector3d sn = ssolve.eigenvectors().col(0);
            const double snoise = std::sqrt(sv[0]);
            if (sv[0] / std::max(sv.sum(), 1e-12) < .025 && sv[1] > .08 * sv[2] &&
                snoise <= .018 && std::abs((p - sc).dot(sn)) <= .018) {
              surface->centres[i] = sc;
              surface->normals[i] = sn;
              surface->noise[i] = snoise;
              surface->valid[i] = true;
            }
          }
        }
      }
    }
  });
  return surface;
}
std::unique_ptr<Surface> CoherentSurfaces(const Points& points, double voxel, int workers) {
  auto fine = Surfaces(points, voxel, workers);
  auto coarse = Surfaces(points, 2 * voxel, workers);
  fine->coherent.resize(fine->points.size());
  ParallelFor(fine->points.size(), workers, 1024, [&](size_t i) {
    size_t id;
    double squared;
    coarse->tree->knnSearch(fine->points[i].data(), 1, &id, &squared);
    fine->coherent[i] =
        fine->valid[i] && coarse->valid[id] && fine->noise[i] <= .025 &&
        coarse->noise[id] <= .025 &&
        std::abs(fine->normals[i].dot(coarse->normals[id])) >= std::cos(15 * Pi / 180) &&
        std::abs((fine->centres[i] - coarse->centres[id]).dot(fine->normals[i])) <= .025;
  });
  return fine;
}
std::vector<AlignmentResidual> Residuals(const Points& points, const Surface& surface,
                                         double maximum) {
  std::vector<AlignmentResidual> result;
  result.reserve(points.size());
  for (const auto& p : points) {
    size_t id;
    double square;
    surface.tree->knnSearch(p.data(), 1, &id, &square);
    const double distance = std::sqrt(square),
                 plane = (p - surface.centres[id]).dot(surface.normals[id]);
    result.push_back({id, distance, plane, distance <= maximum && bool(surface.valid[id])});
  }
  return result;
}
std::optional<Regions> TryPartition(const Points& points) {
  Regions r;
  r.origin = Eigen::Vector3d::Constant(INFINITY);
  double span = 0.;
  for (int j = 0; j < 3; ++j) {
    std::vector<double> values;
    for (const auto& p : points) {
      r.origin[j] = std::min(r.origin[j], p[j]);
      values.push_back(p[j]);
    }
    span = std::max(span, Quantile(values, .98) - Quantile(values, .02));
  }
  if (!(span > 0))
    return std::nullopt;
  const size_t requested = std::clamp<size_t>(points.size() / 100, 8, 256);
  double low = span / 128, high = span * 2;
  size_t best = SIZE_MAX, best_count = 0;
  for (int iteration = 0; iteration < 12; ++iteration) {
    const double size = (low + high) / 2;
    std::vector<Tile> tiles;
    std::set<Tile> unique;
    for (const auto& p : points) {
      Tile tile;
      for (int j = 0; j < 3; ++j)
        tile[j] = int64_t(std::floor((p[j] - r.origin[j]) / size));
      tiles.push_back(tile);
      unique.insert(tile);
    }
    const size_t count = unique.size(),
                 error = count > requested ? count - requested : requested - count;
    if (error < best || (error == best && size < r.size)) {
      best = error;
      r.size = size;
      r.tiles = std::move(tiles);
      best_count = count;
    }
    if (count > requested)
      low = size;
    else
      high = size;
  }
  r.report = {{"method", "occupied regions from robust extent and point count"},
              {"tile_size", r.size},
              {"origin", {r.origin.x(), r.origin.y(), r.origin.z()}},
              {"regions", best_count},
              {"requested_regions", requested},
              {"points", points.size()},
              {"frozen_in_initial_frame", true}};
  return r;
}
Regions Partition(const Points& points) {
  auto r = TryPartition(points);
  if (!r)
    throw std::runtime_error("Registration points have no spatial extent");
  return *r;
}
double AdaptiveLasFineVoxel(const Points& target, const LasHeader& header, double max_fine_m) {
  Surface density;
  density.points = target;
  density.Index();
  std::vector<double> spacing;
  const size_t n_probe = std::min<size_t>(4096, target.size());
  spacing.reserve(n_probe);
  for (size_t i = 0; i < n_probe; ++i) {
    const size_t index = n_probe > 1 ? (i * (target.size() - 1) / (n_probe - 1)) : 0;
    std::array<size_t, 8> ids{};
    std::array<double, 8> squared{};
    density.tree->knnSearch(target[index].data(), std::min<size_t>(8, target.size()), ids.data(),
                            squared.data());
    for (double d : squared)
      if (d > 0) {
        spacing.push_back(std::sqrt(d));
        break;
      }
  }
  if (spacing.empty())
    throw std::runtime_error("LAS samples have no distinct support");
  return std::max(2 * header.scale.maxCoeff(), std::min(2 * Quantile(spacing, .5), max_fine_m));
}
Similarity RefineSimilarity(const Points& source, const Points& target, Similarity transform,
                            const Regions& regions, const std::vector<double>& voxels,
                            const std::vector<double>& distances, int workers, Json& optimization,
                            std::unique_ptr<Surface>& surface, const Points& cam_centers,
                            const Points& nav_targets) {
  const Similarity initial = transform;
  Json log = Json::array();
  int minimum = 8;
  bool any_full_rank = false;
  bool used_nav_reg = false;
  auto info_rank = [](const Eigen::Matrix<double, 7, 7>& info) {
    const Eigen::Matrix<double, 7, 1> norm = info.diagonal().cwiseMax(1e-24).cwiseSqrt();
    const Eigen::Matrix<double, 7, 7> normalized =
        norm.cwiseInverse().asDiagonal() * info * norm.cwiseInverse().asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 7, 7>> eigen(normalized);
    if (eigen.info() != Eigen::Success)
      throw std::runtime_error("Similarity information eigensolve failed");
    const auto values = eigen.eigenvalues();
    int rank = 0;
    for (int j = 0; j < 7; ++j)
      if (values[j] > values[6] * 1e-6)
        ++rank;
    return rank;
  };
  for (size_t scale = 0; scale < voxels.size(); ++scale) {
    surface = Surfaces(target, voxels[scale], workers);
    const double maximum = distances.at(scale);
    for (int iteration = 0; iteration < 12; ++iteration) {
      Points points;
      for (const auto& p : source)
        points.push_back(transform * p);
      const auto residuals = Residuals(points, *surface, maximum);
      std::vector<size_t> keep;
      Eigen::Vector3d pivot = Eigen::Vector3d::Zero();
      std::map<Tile, size_t> counts;
      for (size_t i = 0; i < points.size(); ++i)
        if (residuals[i].supported && std::abs(residuals[i].plane) <= maximum) {
          keep.push_back(i);
          pivot += points[i];
          ++counts[regions.tiles[i]];
        }
      if (keep.size() < 100) {
        log.push_back({{"voxel", voxels[scale]},
                       {"iteration", iteration},
                       {"status", "too_few_surface_matches"},
                       {"matches", keep.size()}});
        break;
      }
      pivot /= double(keep.size());
      const double cutoff = std::max(.015, std::min(.08, maximum / 4));
      Eigen::Matrix<double, 7, 7> information = Eigen::Matrix<double, 7, 7>::Zero();
      Eigen::Matrix<double, 7, 1> rhs = Eigen::Matrix<double, 7, 1>::Zero();
      double old_cost = 0.;
      for (size_t i : keep) {
        const auto& r = residuals[i];
        const auto& normal = surface->normals[r.nearest];
        const Eigen::Vector3d centred = points[i] - pivot;
        Eigen::Matrix<double, 7, 1> row;
        row.head<3>() = centred.cross(normal);
        row.segment<3>(3) = normal;
        row[6] = centred.dot(normal);
        // Floor tile count at 10 so a single-point clutter tile cannot match a 500-point wall tile.
        const double base = 1. / std::max<double>(double(counts.at(regions.tiles[i])), 10.0),
                     weight = base * std::min(1., cutoff / std::max(std::abs(r.plane), 1e-12));
        information += weight * row * row.transpose();
        rhs -= weight * row * r.plane;
        old_cost += base * Huber(r.plane, cutoff);
      }
      int rank = info_rank(information);
      bool iter_nav_reg = false;
      // On degenerate straight corridors/tunnels where planes alone cannot observe longitudinal
      // translation or scale, add a weak Cauchy camera-center anchor toward metric navigation.
      if (rank < 7 && !cam_centers.empty() && cam_centers.size() == nav_targets.size()) {
        constexpr double kNavRegGate = 0.50;
        const double nav_base = 0.04 / double(cam_centers.size());
        for (size_t j = 0; j < cam_centers.size(); ++j) {
          const Eigen::Vector3d cur = transform * cam_centers[j];
          const Eigen::Vector3d err = cur - nav_targets[j];
          const Eigen::Vector3d centred = cur - pivot;
          const double e2 = err.squaredNorm();
          const double w = nav_base / (1.0 + e2 / (kNavRegGate * kNavRegGate));
          Eigen::Matrix<double, 3, 7> J;
          J.leftCols<3>() = -SkewSymmetric(centred);
          J.middleCols<3>(3) = Eigen::Matrix3d::Identity();
          J.col(6) = centred;
          information.noalias() += w * J.transpose() * J;
          rhs.noalias() -= w * J.transpose() * err;
          old_cost += 0.5 * nav_base * kNavRegGate * kNavRegGate *
                      std::log1p(e2 / (kNavRegGate * kNavRegGate));
        }
        rank = info_rank(information);
        iter_nav_reg = true;
      }
      minimum = std::min(minimum, rank);
      if (rank < 7) {
        log.push_back({{"voxel", voxels[scale]},
                       {"iteration", iteration},
                       {"status", "unobservable_similarity"},
                       {"matches", keep.size()},
                       {"rank", rank}});
        break;
      }
      any_full_rank = true;
      Eigen::Matrix<double, 7, 1> delta = information.ldlt().solve(rhs);
      if (!delta.allFinite())
        throw std::runtime_error("Nonfinite similarity step");
      const double limit =
          std::max({1., delta.head<3>().norm() / (5 * Pi / 180),
                    delta.segment<3>(3).norm() / maximum, std::abs(delta[6]) / .03});
      delta /= limit;
      bool accepted = false;
      double new_cost = old_cost;
      Eigen::Matrix<double, 7, 1> step;
      for (int backtrack = 0; backtrack < 8; ++backtrack) {
        step = delta * std::pow(.5, backtrack);
        const double angle = step.head<3>().norm();
        const Eigen::Quaterniond rotation =
            angle > 0 ? Eigen::Quaterniond(Eigen::AngleAxisd(angle, step.head<3>() / angle))
                      : Eigen::Quaterniond::Identity();
        const double s = std::exp(step[6]);
        Similarity increment{s, rotation, pivot + step.segment<3>(3) - s * (rotation * pivot)};
        const auto candidate = increment * transform;
        // Guard against absorbing non-rigid SLAM bow into global metric scale (>5%) or twist (>5 deg).
        const double scale_ratio = candidate.scale / std::max(initial.scale, 1e-12);
        const double rot_delta_deg = candidate.rotation.angularDistance(initial.rotation) * 180.0 / Pi;
        if (scale_ratio < 0.95 || scale_ratio > 1.05 || rot_delta_deg > 5.0)
          continue;
        new_cost = 0.;
        for (size_t i : keep) {
          const auto& r = residuals[i];
          const double residual = ((candidate * source[i]) - surface->centres[r.nearest])
                                      .dot(surface->normals[r.nearest]);
          new_cost += Huber(residual, cutoff) /
                      std::max<double>(double(counts.at(regions.tiles[i])), 10.0);
        }
        if (iter_nav_reg) {
          constexpr double kNavRegGate = 0.50;
          const double nav_base = 0.04 / double(cam_centers.size());
          for (size_t j = 0; j < cam_centers.size(); ++j) {
            const double e2 = (candidate * cam_centers[j] - nav_targets[j]).squaredNorm();
            new_cost += 0.5 * nav_base * kNavRegGate * kNavRegGate *
                        std::log1p(e2 / (kNavRegGate * kNavRegGate));
          }
        }
        if (new_cost <= old_cost) {
          transform = candidate;
          accepted = true;
          if (iter_nav_reg)
            used_nav_reg = true;
          break;
        }
      }
      log.push_back({{"voxel", voxels[scale]},
                     {"iteration", iteration},
                     {"status", accepted ? "updated" : "no_descent"},
                     {"matches", keep.size()},
                     {"rank", rank},
                     {"nav_regularized", iter_nav_reg},
                     {"weighted_cost_before", old_cost},
                     {"weighted_cost_after", new_cost},
                     {"step", std::vector<double>(step.data(), step.data() + 7)}});
      if (!accepted || (step.head<3>().norm() < 1e-5 && step.segment<3>(3).norm() < 1e-4 &&
                        std::abs(step[6]) < 1e-5))
        break;
    }
  }
  const bool any_evaluated = minimum <= 7;
  optimization = {{"iterations", log},
                  {"full_rank_at_all_solved_iterations", any_full_rank},
                  {"minimum_rank", any_evaluated ? Json(minimum) : Json(nullptr)},
                  {"pose_residuals_used_for_refinement", used_nav_reg}};
  return transform;
}

}  // namespace

double FixedCameraPositionSigma(const Reconstruction& model, const ModelPoint& point,
                                const ShutterMotion* motion) {
  // Local uncertainty proxy with camera parameters fixed, not absolute accuracy.
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  for (const auto& o : point.track) {
    const auto& image = model.images[o.image];
    const auto& camera = model.cameras[image.camera];
    const Eigen::Vector3d v_ref = image.pose.Apply(point.xyz);
    Eigen::Matrix<double, 2, 3> j;
    if (motion) {
      const double s = motion->Fraction(camera, image.pixels[o.feature]);
      const Eigen::Vector3d v = motion->Apply(o.image, image.camera, s, v_ref);
      if (v.z() <= 1e-4 || !v.allFinite())
        continue;
      j = camera.ProjectionJacobian(v) * Readout(*motion, o.image, s) *
          image.pose.Rotation().toRotationMatrix();
    } else {
      if (v_ref.z() <= 1e-4 || !v_ref.allFinite())
        continue;
      j = camera.ProjectionJacobian(v_ref) * image.pose.Rotation().toRotationMatrix();
    }
    if (!j.allFinite())
      continue;
    information.noalias() += j.transpose() * j;
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(information);
  if (solver.info() != Eigen::Success)
    return INFINITY;
  const double min_eig = solver.eigenvalues()[0];
  if (!std::isfinite(min_eig))
    return INFINITY;
  return std::max(.5, point.error) / std::sqrt(std::max(min_eig, 1e-18));
}

namespace {
std::vector<double> LasSupportDistances(const Scene& scene, const Reconstruction& model,
                                        const LasHeader& header, double maximum,
                                        const fs::path& las_sample_cache, Json& report) {
  const auto started = Clock::now();
  const Eigen::Vector3d origin = (header.lower + header.upper) / 2;
  Json sampling;
  Surface sample;
  sample.points = SampleLas(scene.las, header, sampling, 1500000, las_sample_cache);
  const double sample_seconds = Seconds(started);
  for (auto& point : sample.points)
    point -= origin;
  sample.Index();
  // Coherent per-track camera drift compensation: in locally bent SLAM/LAS regions (>= 3.5 cm),
  // optically consistent visual points map onto raw unwarped LAS at xyz - drift_local, preventing
  // cleanup from stripping valid bent-wall points before LasDriftWarp runs. Anchor on the closest
  // observing camera's coherent drift cluster so long multi-pass building tracks spanning >15 cm
  // of smooth SLAM bend still resolve to the LiDAR scan pass that observed the surface.
  std::vector<Eigen::Vector3d> img_drift;
  std::vector<Eigen::Vector3d> img_center;
  if (!scene.navigation.empty() && !scene.enh.empty()) {
    try {
      const auto nav = NavigationPositions(scene);
      if (nav.size() == model.images.size()) {
        img_drift.assign(model.images.size(), Eigen::Vector3d::Constant(INFINITY));
        img_center.assign(model.images.size(), Eigen::Vector3d::Zero());
        for (size_t i = 0; i < model.images.size(); ++i)
          if (model.images[i].registered && nav[i].allFinite()) {
            const Eigen::Vector3d c = model.images[i].pose.Center();
            img_center[i] = c;
            img_drift[i] = c - nav[i];
          }
      }
    } catch (const std::runtime_error&) {
    }
  }
  auto track_drift = [&](const ModelPoint& p, Eigen::Vector3d& out_drift) -> bool {
    if (img_drift.empty() || !p.xyz.allFinite())
      return false;
    struct ObsDrift {
      double range_sq = INFINITY;
      uint32_t image = 0;
      Eigen::Vector3d dv = Eigen::Vector3d::Zero();
    };
    std::vector<ObsDrift> obs;
    obs.reserve(p.track.size());
    for (const auto& o : p.track) {
      if (o.image >= img_drift.size() || !img_drift[o.image].allFinite())
        continue;
      const Eigen::Vector3d& dv = img_drift[o.image];
      if (dv.norm() > MaxBentSlamDriftM)
        continue;
      const double rsq = (p.xyz - img_center[o.image]).squaredNorm();
      if (!std::isfinite(rsq))
        continue;
      obs.push_back({rsq, o.image, dv});
    }
    if (obs.size() < 2)
      return false;
    std::sort(obs.begin(), obs.end(), [](const ObsDrift& a, const ObsDrift& b) {
      return a.range_sq != b.range_sq ? a.range_sq < b.range_sq : a.image < b.image;
    });
    constexpr double kClusterRadiusM = 0.25;
    constexpr size_t kMaxClusterObs = 8;
    std::vector<ObsDrift> cluster;
    cluster.reserve(std::min(obs.size(), kMaxClusterObs));
    for (size_t anchor = 0; anchor < obs.size(); ++anchor) {
      const Eigen::Vector3d& d_ref = obs[anchor].dv;
      cluster.clear();
      for (const auto& item : obs) {
        if ((item.dv - d_ref).norm() <= kClusterRadiusM) {
          cluster.push_back(item);
          if (cluster.size() == kMaxClusterObs)
            break;
        }
      }
      if (cluster.size() < 2)
        continue;
      std::array<std::vector<double>, 3> axes;
      for (int k = 0; k < 3; ++k)
        axes[size_t(k)].reserve(cluster.size());
      for (const auto& item : cluster)
        for (int k = 0; k < 3; ++k)
          axes[size_t(k)].push_back(item.dv[k]);
      Eigen::Vector3d med;
      for (int k = 0; k < 3; ++k)
        med[k] = Quantile(axes[size_t(k)], 0.5);
      const double mag = med.norm();
      if (mag >= 0.035 && mag <= MaxBentSlamDriftM) {
        out_drift = med;
        return true;
      }
    }
    return false;
  };
  std::vector<double> distances(model.points.size(), INFINITY);
  std::vector<uint64_t> unresolved;
  std::vector<Eigen::Vector3d> unresolved_drift;
  std::vector<uint8_t> unresolved_has_drift;
  size_t drift_compensated_sample_hits = 0;
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    if (model.points[id].track.empty())
      continue;
    const Eigen::Vector3d local = model.points[id].xyz - origin;
    size_t nearest;
    double squared;
    sample.tree->knnSearch(local.data(), 1, &nearest, &squared);
    distances[id] = std::sqrt(squared);
    Eigen::Vector3d d_loc = Eigen::Vector3d::Zero();
    bool has_d = false;
    if (distances[id] > maximum && track_drift(model.points[id], d_loc)) {
      has_d = true;
      const Eigen::Vector3d shifted = local - d_loc;
      size_t s_near = 0;
      double s_sq = INFINITY;
      sample.tree->knnSearch(shifted.data(), 1, &s_near, &s_sq);
      const double s_dist = std::sqrt(s_sq);
      if (s_dist < distances[id]) {
        distances[id] = s_dist;
        if (s_dist <= maximum)
          ++drift_compensated_sample_hits;
      }
    }
    if (distances[id] > maximum) {
      unresolved.push_back(id);
      unresolved_drift.push_back(d_loc);
      unresolved_has_drift.push_back(has_d ? 1 : 0);
    }
  }
  const size_t rechecked = unresolved.size();
  const double search_seconds = Seconds(started) - sample_seconds;
  // A missing neighbour in the bounded sample is not evidence of missing LAS
  // support. Recheck only those points against every valid record, one chunk
  // at a time, before removing them. No plane assumption is made here.
  if (!unresolved.empty()) {
    sample.tree.reset();
    sample.points.clear();
    std::vector<Eigen::Vector3d> local;
    std::vector<size_t> query_owner;
    local.reserve(unresolved.size() * 2);
    query_owner.reserve(unresolved.size() * 2);
    for (size_t i = 0; i < unresolved.size(); ++i) {
      const Eigen::Vector3d base = model.points[unresolved[i]].xyz - origin;
      local.push_back(base);
      query_owner.push_back(i);
      if (unresolved_has_drift[i]) {
        local.push_back(base - unresolved_drift[i]);
        query_owner.push_back(i);
      }
    }
    std::vector<double> best_dist;
    std::vector<uint8_t> resolved;
    RecheckLasSupportDistances(scene.las, header, origin, local, maximum,
                               std::vector<double>(local.size(), maximum), best_dist, resolved);
    std::vector<uint8_t> owner_resolved(unresolved.size(), 0);
    for (size_t q = 0; q < local.size(); ++q) {
      const size_t i = query_owner[q];
      if (resolved[q]) {
        owner_resolved[i] = 1;
        distances[unresolved[i]] = std::min(distances[unresolved[i]], best_dist[q]);
      }
    }
    std::vector<uint64_t> remaining;
    for (size_t i = 0; i < unresolved.size(); ++i) {
      if (!owner_resolved[i])
        remaining.push_back(unresolved[i]);
    }
    unresolved = std::move(remaining);
  }
  report = {{"sample", sampling},
            {"rechecked_against_full_las", rechecked},
            {"rescued_from_sample_gaps", rechecked - unresolved.size()},
            {"drift_compensated_hits", drift_compensated_sample_hits},
            {"unsupported_after_full_scan", unresolved.size()},
            {"distance_scope",
             "distance to a searched valid LAS record; upper bound on full-cloud nearest distance"},
            {"sample_seconds", sample_seconds},
            {"sample_search_seconds", search_seconds},
            {"recheck_seconds", Seconds(started) - sample_seconds - search_seconds},
            {"seconds", Seconds(started)}};
  return distances;
}
std::vector<PlaneConstraint> BuildPlaneConstraints(
    const Reconstruction& model, const std::vector<uint64_t>& identities,
    const Eigen::Vector3d& origin, const Surface& reliable, const LasHeader& header,
    double max_distance, std::vector<double>* normalized = nullptr,
    Eigen::Matrix3d* directions = nullptr) {
  const double max_sq = max_distance * max_distance;
  std::vector<PlaneConstraint> constraints;
  constraints.reserve(identities.size());
  for (uint64_t id : identities) {
    const auto& p = model.points[id];
    if (p.track.size() < 3 || !p.xyz.allFinite())
      continue;
    const Eigen::Vector3d local = p.xyz - origin;
    size_t nearest = 0;
    double squared = INFINITY;
    const size_t found = reliable.tree->knnSearch(local.data(), 1, &nearest, &squared);
    if (found == 0 || !(squared <= max_sq) || !reliable.coherent[nearest])
      continue;
    const auto& normal = reliable.normals[nearest];
    const double noise_sigma =
        std::max({PlaneBaseSigma, reliable.noise[nearest], header.scale.maxCoeff()});
    const double plane = (local - reliable.centres[nearest]).dot(normal);
    if (normalized)
      normalized->push_back(std::abs(plane) / noise_sigma);
    if (directions)
      *directions += normal * normal.transpose();
    const double track_boost = PlaneTrackBoost(p.track.size());
    constraints.push_back(
        {id, reliable.centres[nearest] + origin, normal, noise_sigma / track_boost});
  }
  return constraints;
}
}  // namespace
Json EvaluateAlignmentAcceptance(const std::vector<AlignmentResidual>& rows,
                                 const std::vector<Tile>& region_tiles,
                                 const AlignmentLimits& limits) {
  if (rows.size() != region_tiles.size())
    throw std::invalid_argument("Alignment residual and tile counts differ");
  std::vector<double> plane, distance;
  std::map<Tile, std::vector<double>> tiles;
  std::set<Tile> las_tiles;
  std::set<Tile> all_tiles(region_tiles.begin(), region_tiles.end());
  size_t las_supported = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    if (!std::isfinite(r.plane) || !std::isfinite(r.distance))
      throw std::runtime_error("Nonfinite registration residuals");
    distance.push_back(r.distance);
    if (r.distance <= limits.p90_m) {
      ++las_supported;
      las_tiles.insert(region_tiles[i]);
    }
    if (r.supported) {
      plane.push_back(std::abs(r.plane));
      tiles[region_tiles[i]].push_back(std::abs(r.plane));
    }
  }
  Json failures = Json::array(), regional = Json::array();
  const double las_fraction = rows.empty() ? 0.0 : double(las_supported) / double(rows.size());
  const double planar_fraction = rows.empty() ? 0.0 : double(plane.size()) / double(rows.size());
  if (plane.size() < 100 || tiles.size() < std::min<size_t>(5, all_tiles.size()))
    failures.push_back("Insufficient stable surface support or spatial coverage");
  if (las_fraction < limits.support_fraction)
    failures.push_back("LAS support fraction below minimum");
  if (plane.empty() || Quantile(plane, .5) > limits.median_m || Quantile(plane, .9) > limits.p90_m)
    failures.push_back("Supported plane error exceeds delivery limits");
  for (const auto& [tile, values] : tiles)
    if (values.size() >= 30) {
      auto stats = Statistics(values);
      stats["tile"] = tile;
      regional.push_back(stats);
      if (Quantile(values, .9) > .5)
        failures.push_back("Regional plane P90 exceeds limit");
    }
  return {{"passed", failures.empty()},
          {"failures", failures},
          {"fit_points", rows.size()},
          {"las_supported_fit_points", las_supported},
          {"las_supported_fit_fraction", las_fraction},
          {"las_supported_fit_tiles", las_tiles.size()},
          {"supported_fit_points", plane.size()},
          {"supported_fit_fraction", planar_fraction},
          {"supported_fit_tiles", tiles.size()},
          {"point_to_plane_m", Statistics(plane)},
          {"nearest_distance", Statistics(distance)},
          {"regions", regional},
          {"limits",
           {{"support_fraction", limits.support_fraction},
            {"median_m", limits.median_m},
            {"p90_m", limits.p90_m}}}};
}
Json PlaneErrors(const Reconstruction& model, const std::vector<PlaneConstraint>& planes,
                 int workers) {
  const int effective_workers = workers > 0 ? workers : ActiveHardwareProfile().AutoWorkers();
  std::vector<uint8_t> valid(planes.size(), 0);
  std::vector<double> raw(planes.size(), 0.0);
  auto eval_plane = [&](size_t i) {
    const auto& plane = planes[i];
    if (!model.points[plane.point].track.empty()) {
      valid[i] = 1;
      raw[i] = std::abs((model.points[plane.point].xyz - plane.center).dot(plane.normal));
    }
  };
  if (planes.size() >= 1024 && effective_workers > 1) {
    ParallelFor(planes.size(), effective_workers, 1024, eval_plane);
  } else {
    for (size_t i = 0; i < planes.size(); ++i)
      eval_plane(i);
  }
  std::vector<double> errors;
  errors.reserve(planes.size());
  for (size_t i = 0; i < planes.size(); ++i)
    if (valid[i])
      errors.push_back(raw[i]);
  return Statistics(errors);
}
Json FailedChecks(const Json& checks) {
  Json failed = Json::array();
  for (const auto& [name, passed] : checks.items())
    if (!passed.get<bool>())
      failed.push_back(name);
  return failed;
}
LasPlaneIndex BuildLasPlaneIndex(const Scene& scene, int workers,
                                 const fs::path& las_sample_cache) {
  auto impl = std::make_shared<LasPlaneIndex::Impl>();
  impl->header = ReadSceneLas(scene);
  impl->origin = (impl->header.lower + impl->header.upper) / 2;
  Json sampling;
  auto target = SampleLas(scene.las, impl->header, sampling, 1500000, las_sample_cache);
  for (auto& p : target)
    p -= impl->origin;
  const double fine = std::clamp(AdaptiveLasFineVoxel(target, impl->header, .10), .025, .10);
  impl->surface = CoherentSurfaces(target, fine, std::max(1, workers));
  return {std::move(impl)};
}
std::vector<PlaneConstraint> LasPlaneConstraintsForPoints(const LasPlaneIndex& index,
                                                          const Reconstruction& model,
                                                          const std::vector<uint64_t>& identities,
                                                          double max_distance) {
  if (!index.impl || !index.impl->surface)
    throw std::invalid_argument("LasPlaneIndex is empty");
  if (!std::isfinite(max_distance) || max_distance <= 0.)
    throw std::invalid_argument("max_distance must be finite and positive");
  for (uint64_t id : identities)
    if (id >= model.points.size())
      throw std::out_of_range("Plane constraint point id out of range");
  return BuildPlaneConstraints(model, identities, index.impl->origin, *index.impl->surface,
                               index.impl->header, max_distance);
}
std::vector<PlaneConstraint> LasPlaneConstraints(const LasPlaneIndex& index,
                                                 const Reconstruction& model, double max_distance,
                                                 double max_error) {
  if (!index.impl || !index.impl->surface)
    throw std::invalid_argument("LasPlaneIndex is empty");
  if (!std::isfinite(max_distance) || max_distance <= 0.)
    throw std::invalid_argument("max_distance must be finite and positive");
  if (std::isnan(max_error) || max_error < 0.)
    throw std::invalid_argument("max_error must be non-negative and non-NaN");
  std::vector<uint64_t> identities;
  identities.reserve(model.points.size());
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const auto& p = model.points[id];
    if (p.track.size() >= 3 && p.error <= max_error)
      identities.push_back(id);
  }
  return LasPlaneConstraintsForPoints(index, model, identities, max_distance);
}
std::vector<PlaneConstraint> LasPlaneConstraints(const Scene& scene, const Reconstruction& model,
                                                 int workers, const fs::path& las_sample_cache,
                                                 double max_distance, double max_error) {
  return LasPlaneConstraints(BuildLasPlaneIndex(scene, workers, las_sample_cache), model,
                             max_distance, max_error);
}
double PointMaxSigmaM(const Reconstruction& model, const ModelPoint& point, double max_sigma_base,
                      double max_relative_sigma) {
  if (!std::isfinite(max_sigma_base) || max_sigma_base < 0.0)
    throw std::invalid_argument("max_sigma_base must be finite and non-negative");
  if (!std::isfinite(max_relative_sigma) || max_relative_sigma < 0.0)
    throw std::invalid_argument("max_relative_sigma must be finite and non-negative");
  if (!point.xyz.allFinite() || point.track.empty() || max_relative_sigma == 0.0)
    return max_sigma_base;
  double min_range_sq = INFINITY;
  for (const auto& o : point.track) {
    if (o.image >= model.images.size() || !model.images[o.image].registered)
      continue;
    const double d2 = (point.xyz - model.images[o.image].pose.Center()).squaredNorm();
    if (std::isfinite(d2) && d2 < min_range_sq)
      min_range_sq = d2;
  }
  if (!std::isfinite(min_range_sq) || min_range_sq <= 0.0)
    return max_sigma_base;
  return std::max(max_sigma_base, max_relative_sigma * std::sqrt(min_range_sq));
}
Json FilterSparseStructure(const Scene& scene, Reconstruction& model,
                           const AlignmentLimits& limits, const fs::path& las_sample_cache,
                           const ShutterMotion* motion) {
  // Camera refinement requires >=3 views; reliable two-view points can still
  // seed 3DGS when parallax, depth precision and LAS support pass.
  constexpr size_t minimum_track_length = 2;
  constexpr double minimum_parallax_degrees = 1.5;
  constexpr double max_relative_sigma = 0.01;
  const auto header = ReadSceneLas(scene);
  const double max_error = std::min(3., limits.p90_px),
               max_sigma = std::max(.5 * limits.median_m, 3 * header.scale.maxCoeff()),
               max_distance = std::max(limits.median_m, 3 * header.scale.maxCoeff());
  size_t before = 0, short_tracks = 0, uncertain = 0, unsupported = 0, retained = 0;
  const double min_range = motion ? MinShutterRangeM : MinMetricRangeM;
  for (const auto& p : model.points)
    before += !p.track.empty();
  model.Filter(max_error, minimum_parallax_degrees, 0, motion, min_range);
  for (auto& point : model.points) {
    if (point.track.empty())
      continue;
    if (point.track.size() < minimum_track_length) {
      point.track.clear();
      ++short_tracks;
      continue;
    }
    const double sigma = FixedCameraPositionSigma(model, point, motion);
    if (sigma > PointMaxSigmaM(model, point, max_sigma, max_relative_sigma)) {
      point.track.clear();
      ++uncertain;
      continue;
    }
  }
  Json support;
  auto support_distances =
      LasSupportDistances(scene, model, header, max_distance, las_sample_cache, support);
  Json support_passes = Json::array({support});
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    auto& point = model.points[id];
    if (point.track.empty())
      continue;
    if (support_distances[id] > max_distance) {
      point.track.clear();
      ++unsupported;
      continue;
    }
    ++retained;
  }
  const size_t initially_retained = retained;
  Json removed_images = Json::array();
  for (;;) {
    model.RebuildReferences();
    bool changed = false;
    for (uint32_t id = 0; id < model.images.size(); ++id) {
      auto& image = model.images[id];
      if (!image.registered)
        continue;
      size_t count = 0;
      std::set<int> cells;
      const auto& camera = model.cameras[image.camera];
      for (size_t feature = 0; feature < image.points.size(); ++feature)
        if (image.points[feature] != NoPoint) {
          ++count;
          cells.insert(camera.CoverageCell(image.pixels[feature]));
        }
      if (count < MinimumImageObservations || cells.size() < MinimumImageCells) {
        image.registered = false;
        changed = true;
        removed_images.push_back({{"image_index", id},
                                  {"name", scene.images[id].name},
                                  {"observations", count},
                                  {"occupied_cells", cells.size()}});
      }
    }
    if (!changed)
      break;
    bool refined_any = false;
    for (auto& point : model.points) {
      const size_t before_track = point.track.size();
      point.track.erase(
          std::remove_if(point.track.begin(), point.track.end(),
                         [&](const auto& o) { return !model.images[o.image].registered; }),
          point.track.end());
      if (point.track.size() < minimum_track_length)
        point.track.clear();
      else if (point.track.size() != before_track) {
        if (motion)
          RefineShutterPoint(model, *motion, point.track, point.xyz);
        else
          RefinePoint(model, point.track, point.xyz);
        refined_any = true;
      }
    }
    model.Filter(max_error, minimum_parallax_degrees, 0, motion, min_range);
    for (auto& point : model.points) {
      if (point.track.empty())
        continue;
      if (point.track.size() < minimum_track_length ||
          FixedCameraPositionSigma(model, point, motion) >
              PointMaxSigmaM(model, point, max_sigma, max_relative_sigma))
        point.track.clear();
    }
    if (refined_any) {
      support_distances =
          LasSupportDistances(scene, model, header, max_distance, las_sample_cache, support);
      support_passes.push_back(support);
      for (uint64_t id = 0; id < model.points.size(); ++id) {
        auto& point = model.points[id];
        if (!point.track.empty() && support_distances[id] > max_distance)
          point.track.clear();
      }
    }
  }
  std::vector<double> distances, uncertainty;
  retained = 0;
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const auto& point = model.points[id];
    if (point.track.empty())
      continue;
    ++retained;
    distances.push_back(support_distances[id]);
    uncertainty.push_back(FixedCameraPositionSigma(model, point, motion));
  }
  model.RebuildReferences();
  if (model.gauge_image >= model.images.size() || !model.images[model.gauge_image].registered ||
      model.scale_image >= model.images.size() || !model.images[model.scale_image].registered ||
      model.gauge_image == model.scale_image) {
    uint32_t first_reg = UINT32_MAX;
    for (uint32_t id = 0; id < model.images.size(); ++id) {
      if (model.images[id].registered) {
        first_reg = id;
        break;
      }
    }
    if (first_reg != UINT32_MAX) {
      const Eigen::Vector3d c0 = model.images[first_reg].pose.Center();
      uint32_t best_scale = first_reg;
      double best_dist = -1.0;
      for (uint32_t id = first_reg + 1; id < model.images.size(); ++id) {
        if (!model.images[id].registered)
          continue;
        const double d = (model.images[id].pose.Center() - c0).norm();
        if (d > best_dist) {
          best_dist = d;
          best_scale = id;
        }
      }
      model.gauge_image = first_reg;
      model.scale_image = best_scale;
      model.gauge_baseline = (best_dist > 1e-6) ? best_dist : 1.0;
    }
  }
  return {{"points_before", before},
          {"points_after", retained},
          {"removed_reprojection_or_parallax",
           before - initially_retained - short_tracks - uncertain - unsupported},
          {"removed_short_tracks", short_tracks},
          {"removed_uncertain_depth", uncertain},
          {"removed_las_unsupported", unsupported},
          {"removed_with_weak_images", initially_retained - retained},
          {"removed_images", removed_images},
          {"nearest_las_m", Statistics(distances)},
          {"las_support_passes", support_passes},
          {"fixed_camera_position_sigma_proxy_m", Statistics(uncertainty)},
          {"limits",
           {{"minimum_track_length", minimum_track_length},
            {"minimum_parallax_degrees", minimum_parallax_degrees},
            {"maximum_reprojection_px", max_error},
            {"maximum_sigma_proxy_m", max_sigma},
            {"maximum_relative_sigma_proxy", max_relative_sigma},
            {"maximum_nearest_las_m", max_distance}}}};
}
namespace {
// Joint refinement of cameras and points with the reliable LAS surfaces. Runs up to three
// re-association passes while LAS P90 keeps dropping significantly, and accepts only when both
// visual reprojection and LAS surface metrics improve without per-image degradation.
void JointRefinement(const Scene& scene, Reconstruction& model,
                     const std::vector<PlaneConstraint>& constraints,
                     const std::vector<Eigen::Vector3d>& navigation,
                     const std::vector<uint64_t>& identities, const Eigen::Vector3d& origin,
                     const Surface& surface, const Surface& reliable, const LasHeader& header,
                     const Regions& regions, const AlignmentLimits& limits,
                     const Json& base_quality, int ba_workers, Json& acceptance, Json& joint) {
  const double before_med = acceptance.at("point_to_plane_m").at("median").get<double>();
  const double before_p90 = acceptance.at("point_to_plane_m").at("p90").get<double>();
  const double before_px = base_quality.at("reprojection_px").at("p90").get<double>();

  auto candidate = model;
  auto round_constraints = constraints;
  Points candidate_points;
  Json solve, proposed;
  double prev_p90 = before_p90;
  int passes = 0;
  for (int pass = 0; pass < 3; ++pass) {
    OptimizationOptions opt;
    opt.workers = ba_workers;
    opt.iterations = pass == 0 ? 100 : 60;
    opt.planes = round_constraints;
    opt.navigation = navigation;
    opt.relative_positions = BuildRelativePositionPriors(scene, candidate, navigation);
    solve = Optimize(candidate, scene.cameras, "fixed", opt);
    ++passes;
    candidate_points.clear();
    candidate_points.reserve(identities.size());
    for (uint64_t id : identities)
      candidate_points.push_back(candidate.points[id].xyz - origin);
    proposed = EvaluateAlignmentAcceptance(Residuals(candidate_points, surface, limits.p90_m),
                                           regions.tiles, limits);
    const auto& p90_v = proposed.at("point_to_plane_m").at("p90");
    const double cur_p90 = p90_v.is_number() ? p90_v.get<double>() : INFINITY;
    if (pass + 1 >= 3 || !std::isfinite(cur_p90) || cur_p90 <= .015 ||
        (prev_p90 - cur_p90) <= .002)
      break;
    prev_p90 = cur_p90;
    round_constraints =
        BuildPlaneConstraints(candidate, identities, origin, reliable, header, limits.p90_m);
    if (round_constraints.size() < 200)
      break;
  }

  const auto quality = ModelQuality(candidate, scene, limits.median_px, limits.p90_px);
  std::vector<double> displacement;
  displacement.reserve(identities.size());
  for (uint64_t id : identities)
    displacement.push_back((candidate.points[id].xyz - model.points[id].xyz).norm());
  auto json_double_or_inf = [](const Json& v) -> double {
    return v.is_number() ? v.get<double>() : INFINITY;
  };
  const double after_px = json_double_or_inf(quality.at("reprojection_px").at("p90"));
  const double scene_p90_floor = std::min(before_px, after_px);
  bool image_stable = true;
  Json unstable_images = Json::array();
  for (size_t i = 0; i < quality.at("images").size(); ++i) {
    if (!model.images[i].registered)
      continue;
    const auto& previous = base_quality.at("images")[i];
    const auto& next = quality.at("images")[i];
    const double a = json_double_or_inf(previous.at("reprojection_px").at("p90"));
    const double b = json_double_or_inf(next.at("reprojection_px").at("p90"));
    const double limit = std::max(a, scene_p90_floor) * 1.1 + .1;
    if (!(b <= limit)) {
      image_stable = false;
      unstable_images.push_back({{"name", next.at("name")},
                                 {"before_p90_px", std::isfinite(a) ? Json(a) : Json(nullptr)},
                                 {"after_p90_px", std::isfinite(b) ? Json(b) : Json(nullptr)},
                                 {"limit_px", std::isfinite(limit) ? Json(limit) : Json(nullptr)}});
    }
  }
  const double after_med = json_double_or_inf(proposed.at("point_to_plane_m").at("median"));
  const double after_p90 = json_double_or_inf(proposed.at("point_to_plane_m").at("p90"));
  const bool improved =
      std::isfinite(after_med) && std::isfinite(after_p90) &&
      ((after_med < before_med && after_p90 <= before_p90 + .005) ||
       (after_p90 < before_p90 * .9 && after_med <= std::max(before_med * 1.25 + .005, .025)));
  const Json checks = {{"visual_acceptance", quality.at("passed")},
                       {"alignment_acceptance", proposed.at("passed")},
                       {"global_reprojection", std::isfinite(after_px) && after_px <= before_px * 1.05 + .05},
                       {"per_image_reprojection", image_stable},
                       {"point_displacement", Quantile(displacement, .9) <= limits.p90_m},
                       {"plane_improvement", improved}};
  const Json failed_checks = FailedChecks(checks);
  const bool accepted = failed_checks.empty();

  joint["used"] = accepted;
  joint["passes"] = passes;
  joint["reason"] =
      accepted ? "accepted" : "candidate did not preserve visual fit or improve LAS fit";
  joint["optimization"] = solve;
  joint["candidate_alignment"] = proposed;
  joint["candidate_quality"] = quality;
  joint["checks"] = checks;
  joint["failed_checks"] = failed_checks;
  joint["unstable_images"] = unstable_images;
  joint["point_displacement_m"] = Statistics(displacement);
  joint["comparison"] = {{"before_reprojection_p90_px", before_px},
                         {"after_reprojection_p90_px", std::isfinite(after_px) ? Json(after_px) : Json(nullptr)},
                         {"reprojection_limit_px", before_px * 1.05 + .05},
                         {"point_displacement_p90_limit_m", limits.p90_m}};
  if (accepted) {
    model = std::move(candidate);
    acceptance = proposed;
  }
}
// Guard against localized misplaced images whose own observed 3D points mostly miss the LAS
// surface (Spirula 5% + 20 cm rule: drop when < 50% of >= 20 in-bounds points land on LAS).
// Rechecks candidate misses against the full LAS stream before dropping so sample gaps never
// trigger false positives.
Json CheckLasSurfaceHitRate(const Scene& scene, Reconstruction& model, const LasHeader& header,
                            const Eigen::Vector3d& origin, const Surface& surface, double fine,
                            const std::vector<Eigen::Vector3d>& navigation) {
  constexpr size_t kMinEvaluated = 20;
  constexpr double kRelTol = 0.05;
  constexpr double kAbsTol = 0.20;
  constexpr double kBoundsPad = 0.50;
  const double min_tol = std::max(kAbsTol, 2.0 * fine);

  const size_t n_points = model.points.size();
  std::vector<uint8_t> in_las_bounds(n_points, 0);
  std::vector<double> sample_dist(n_points, INFINITY);
  for (size_t id_idx = 0; id_idx < n_points; ++id_idx) {
    const uint64_t pid = uint64_t(id_idx);
    const auto& p = model.points[pid];
    if (p.track.empty())
      continue;
    if ((p.xyz - header.lower).minCoeff() < -kBoundsPad ||
        (header.upper - p.xyz).minCoeff() < -kBoundsPad)
      continue;
    in_las_bounds[pid] = 1;
    const Eigen::Vector3d local = p.xyz - origin;
    size_t nearest = 0;
    double squared = INFINITY;
    surface.tree->knnSearch(local.data(), 1, &nearest, &squared);
    sample_dist[pid] = std::sqrt(squared);
  }

  struct ImageHitEval {
    uint32_t id = 0;
    size_t evaluated = 0;
    size_t hits = 0;
    Eigen::Vector3d drift = Eigen::Vector3d::Zero();
    bool has_drift = false;
    std::vector<std::pair<uint64_t, double>> missed;
  };
  std::vector<ImageHitEval> candidates;
  size_t checked_images = 0;
  double min_non_cand_hit_rate = 1.0;
  double min_hit_rate = 1.0;

  for (uint32_t id = 0; id < model.images.size(); ++id) {
    const auto& im = model.images[id];
    if (!im.registered)
      continue;
    const Eigen::Vector3d center = im.pose.Center();
    Eigen::Vector3d drift = Eigen::Vector3d::Zero();
    const bool has_drift = ComputeCoherentImageDrift(scene, model, navigation, id, drift);
    size_t evaluated = 0;
    size_t hits = 0;
    std::vector<std::pair<uint64_t, double>> missed;
    std::unordered_map<uint64_t, double> seen_tol;
    for (uint64_t pid : im.points) {
      if (pid == NoPoint || !in_las_bounds[pid])
        continue;
      if (seen_tol.count(pid))
        continue;
      const double range = (model.points[pid].xyz - center).norm();
      const double tol = std::max(kRelTol * range + kAbsTol, min_tol);
      seen_tol.emplace(pid, tol);
      ++evaluated;
      double dist = sample_dist[pid];
      if (dist > tol && has_drift) {
        const Eigen::Vector3d shifted = model.points[pid].xyz - drift - origin;
        size_t s_near = 0;
        double s_sq = INFINITY;
        surface.tree->knnSearch(shifted.data(), 1, &s_near, &s_sq);
        dist = std::min(dist, std::sqrt(s_sq));
      }
      if (dist <= tol)
        ++hits;
      else
        missed.emplace_back(pid, tol);
    }
    if (evaluated < kMinEvaluated)
      continue;
    ++checked_images;
    const double rate = double(hits) / double(evaluated);
    min_hit_rate = std::min(min_hit_rate, rate);
    if (hits * 2 < evaluated)
      candidates.push_back({id, evaluated, hits, drift, has_drift, std::move(missed)});
    else
      min_non_cand_hit_rate = std::min(min_non_cand_hit_rate, rate);
  }

  std::vector<uint32_t> dropped_ids;
  Json dropped = Json::array();
  if (!candidates.empty()) {
    struct QueryRef {
      size_t cand_idx = 0;
      size_t miss_idx = 0;
    };
    std::vector<Eigen::Vector3d> local;
    std::vector<double> max_tol_for_query;
    std::vector<QueryRef> query_refs;
    double cell_size = min_tol;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      const auto& c = candidates[ci];
      for (size_t mi = 0; mi < c.missed.size(); ++mi) {
        const auto& [pid, tol] = c.missed[mi];
        const double clamped_tol = std::min(tol, 5.0);
        cell_size = std::max(cell_size, clamped_tol);
        const Eigen::Vector3d base = model.points[pid].xyz - origin;
        local.push_back(base);
        max_tol_for_query.push_back(clamped_tol);
        query_refs.push_back({ci, mi});
        if (c.has_drift) {
          local.push_back(base - c.drift);
          max_tol_for_query.push_back(clamped_tol);
          query_refs.push_back({ci, mi});
        }
      }
    }

    std::vector<std::vector<uint8_t>> miss_rescued(candidates.size());
    for (size_t ci = 0; ci < candidates.size(); ++ci)
      miss_rescued[ci].assign(candidates[ci].missed.size(), 0);
    if (!local.empty()) {
      std::vector<double> best_dist;
      std::vector<uint8_t> resolved;
      RecheckLasSupportDistances(scene.las, header, origin, local, cell_size, max_tol_for_query,
                                 best_dist, resolved);
      for (size_t q = 0; q < local.size(); ++q) {
        if (resolved[q])
          miss_rescued[query_refs[q].cand_idx][query_refs[q].miss_idx] = 1;
      }
    }

    min_hit_rate = min_non_cand_hit_rate;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      const auto& c = candidates[ci];
      size_t hits = c.hits;
      for (size_t mi = 0; mi < c.missed.size(); ++mi) {
        if (miss_rescued[ci][mi])
          ++hits;
      }
      const double rate = double(hits) / double(c.evaluated);
      min_hit_rate = std::min(min_hit_rate, rate);
      if (hits * 2 < c.evaluated) {
        model.images[c.id].registered = false;
        dropped_ids.push_back(c.id);
        Log("Drop misplaced image " + scene.images[c.id].name + " (LAS surface hit rate " +
            std::to_string(hits) + "/" + std::to_string(c.evaluated) + ")");
        dropped.push_back({{"image_index", c.id},
                           {"name", scene.images[c.id].name},
                           {"evaluated_points", c.evaluated},
                           {"hits", hits},
                           {"hit_rate", rate}});
      }
    }
    if (!dropped_ids.empty()) {
      for (;;) {
        for (auto& point : model.points) {
          point.track.erase(
              std::remove_if(point.track.begin(), point.track.end(),
                             [&](const auto& o) { return !model.images[o.image].registered; }),
              point.track.end());
          if (point.track.size() < 2)
            point.track.clear();
        }
        model.RebuildReferences();
        bool cascaded = false;
        for (uint32_t id = 0; id < model.images.size(); ++id) {
          auto& im = model.images[id];
          if (!im.registered)
            continue;
          size_t count = 0;
          std::set<int> cells;
          const auto& cam = model.cameras[im.camera];
          for (size_t f = 0; f < im.points.size(); ++f)
            if (im.points[f] != NoPoint) {
              ++count;
              cells.insert(cam.CoverageCell(im.pixels[f]));
            }
          if (count < MinimumImageObservations || cells.size() < MinimumImageCells) {
            im.registered = false;
            cascaded = true;
            Log("Cascade drop under-supported neighbor " + scene.images[id].name +
                " after LAS surface check (" + std::to_string(count) + " obs, " +
                std::to_string(cells.size()) + " cells)");
            dropped.push_back({{"image_index", id},
                               {"name", scene.images[id].name},
                               {"cascaded", true},
                               {"observations", count},
                               {"occupied_cells", cells.size()}});
          }
        }
        if (!cascaded)
          break;
      }
      if (!model.images[model.gauge_image].registered ||
          !model.images[model.scale_image].registered) {
        std::vector<uint32_t> remaining;
        for (uint32_t id = 0; id < model.images.size(); ++id)
          if (model.images[id].registered)
            remaining.push_back(id);
        if (remaining.size() < 2)
          throw std::runtime_error("LAS surface check left fewer than two registered images");
        auto farthest = [&](uint32_t ref) {
          uint32_t best_id = remaining[0];
          double best_d = -1.0;
          for (uint32_t id : remaining) {
            const double d = (model.images[id].pose.Center() - model.images[ref].pose.Center()).norm();
            if (d > best_d) {
              best_d = d;
              best_id = id;
            }
          }
          return best_id;
        };
        const uint32_t a = farthest(remaining[0]);
        const uint32_t b = farthest(a);
        model.gauge_image = a;
        model.scale_image = b;
        model.gauge_baseline =
            (model.images[a].pose.Center() - model.images[b].pose.Center()).norm();
      }
    }
  }

  return {{"tolerance_rel", kRelTol},
          {"tolerance_abs_m", kAbsTol},
          {"min_evaluated_points", kMinEvaluated},
          {"checked_images", checked_images},
          {"min_hit_rate", checked_images ? Json(min_hit_rate) : Json(nullptr)},
          {"full_las_rechecked", !candidates.empty()},
          {"dropped_images", dropped}};
}
}  // namespace
bool ComputeCoherentImageDrift(const Scene& scene, const Reconstruction& model,
                               const std::vector<Eigen::Vector3d>& navigation, uint32_t id,
                               Eigen::Vector3d& out_drift) {
  out_drift.setZero();
  if (id >= model.images.size() || id >= navigation.size() || !model.images[id].registered ||
      !navigation[id].allFinite())
    return false;
  const Eigen::Vector3d drift = model.images[id].pose.Center() - navigation[id];
  const double dmag = drift.norm();
  if (!std::isfinite(dmag) || dmag <= 0.15 || dmag > MaxBentSlamDriftM)
    return false;

  const bool has_scene = scene.images.size() == model.images.size();
  const double t_id = has_scene ? ExposureTime(scene.images[id]) : 0.0;
  bool has_distinct_time = false;
  if (has_scene) {
    for (uint32_t v = 0; v < model.images.size(); ++v) {
      if (v == id || !model.images[v].registered || v >= navigation.size() ||
          !navigation[v].allFinite())
        continue;
      if (std::abs(ExposureTime(scene.images[v]) - t_id) > 1e-3) {
        has_distinct_time = true;
        break;
      }
    }
  }

  struct Neighbor {
    double primary = 0.0;
    double secondary = 0.0;
    uint32_t image = 0;
    Eigen::Vector3d dv = Eigen::Vector3d::Zero();
  };
  std::vector<Neighbor> neighbors;
  for (uint32_t v = 0; v < model.images.size(); ++v) {
    if (v == id || !model.images[v].registered || v >= navigation.size() ||
        !navigation[v].allFinite())
      continue;
    const Eigen::Vector3d dv = model.images[v].pose.Center() - navigation[v];
    if (!dv.allFinite() || dv.norm() > MaxBentSlamDriftM)
      continue;
    const double dist_sq = (navigation[v] - navigation[id]).squaredNorm();
    if (!std::isfinite(dist_sq))
      continue;
    if (has_distinct_time) {
      const double dt = std::abs(ExposureTime(scene.images[v]) - t_id);
      if (std::isfinite(dt) && dt <= 12.0)
        neighbors.push_back({dt, dist_sq, v, dv});
    } else if (dist_sq <= 144.0) {
      neighbors.push_back({dist_sq, 0.0, v, dv});
    }
  }
  if (neighbors.size() < 2)
    return false;
  std::sort(neighbors.begin(), neighbors.end(), [](const Neighbor& a, const Neighbor& b) {
    if (a.primary != b.primary)
      return a.primary < b.primary;
    if (a.secondary != b.secondary)
      return a.secondary < b.secondary;
    return a.image < b.image;
  });
  constexpr size_t kMaxNeighbors = 8;
  const size_t use_n = std::min(neighbors.size(), kMaxNeighbors);
  std::array<std::vector<double>, 3> axes;
  for (int k = 0; k < 3; ++k)
    axes[size_t(k)].reserve(use_n);
  for (size_t i = 0; i < use_n; ++i)
    for (int k = 0; k < 3; ++k)
      axes[size_t(k)].push_back(neighbors[i].dv[k]);
  Eigen::Vector3d nb_med;
  for (int k = 0; k < 3; ++k)
    nb_med[k] = Quantile(axes[size_t(k)], 0.5);
  constexpr double kMaxNeighborDeviationM = 0.30;
  if ((drift - nb_med).norm() > kMaxNeighborDeviationM)
    return false;
  out_drift = drift;
  return true;
}
Json Align(const Scene& scene, Reconstruction& model, int workers, const AlignmentLimits& limits,
           int ba_workers, const fs::path& las_sample_cache) {
  if (!ba_workers)
    ba_workers = workers;
  const auto header = ReadSceneLas(scene);
  Json sampling;
  const Eigen::Vector3d origin = (header.lower + header.upper) / 2;
  auto target = SampleLas(scene.las, header, sampling, 1500000, las_sample_cache);
  for (auto& p : target)
    p -= origin;
  const auto navigation = NavigationPositions(scene);
  Points centers, positions;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered) {
      centers.push_back(model.images[i].pose.Center());
      positions.push_back(navigation[i] - origin);
    }
  const auto initial = RobustSimilarity(centers, positions, .5);
  std::vector<double> nav_errors;
  for (size_t i = 0; i < centers.size(); ++i)
    nav_errors.push_back((initial.Apply(centers[i]) - positions[i]).norm());
  const double fine = AdaptiveLasFineVoxel(target, header, limits.median_m);
  const double coarse = std::max(8 * fine, 2 * Quantile(nav_errors, .9));
  const std::vector<double> voxels{4 * fine, 2 * fine, fine},
      distances{coarse, std::max(4 * fine, coarse / 2), 2 * fine};
  Points source, partition;
  std::vector<uint64_t> identities;
  std::vector<Eigen::Vector3d> aligned_centers(model.images.size(), Eigen::Vector3d::Zero());
  for (size_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      aligned_centers[i] = initial.Apply(model.images[i].pose.Center());
  // Fit and evaluate LAS plane alignment on near/mid-range points with well-constrained depth;
  // distant skyline/tower points (> 20 m or sigma > p90_m) have sparse/non-planar LiDAR support
  // and weak triangulation precision in wide outdoor scenes.
  constexpr double kMaxFitRangeM = 20.0;
  auto collect_source = [&](bool filter_range_and_sigma) {
    source.clear();
    partition.clear();
    identities.clear();
    for (uint64_t id = 0; id < model.points.size(); ++id) {
      const auto& p = model.points[id];
      if (p.track.size() < 4 || p.error > 2)
        continue;
      const auto v = initial.Apply(p.xyz);
      if (!(((v - (header.lower - origin)).array() >= -coarse).all() &&
            (((header.upper - origin) - v).array() >= -coarse).all()))
        continue;
      if (filter_range_and_sigma) {
        double min_range_sq = INFINITY;
        for (const auto& o : p.track)
          if (model.images[o.image].registered)
            min_range_sq = std::min(min_range_sq, (v - aligned_centers[o.image]).squaredNorm());
        if (min_range_sq > kMaxFitRangeM * kMaxFitRangeM)
          continue;
        if (initial.scale * FixedCameraPositionSigma(model, p) > limits.p90_m)
          continue;
      }
      source.push_back(p.xyz);
      partition.push_back(v);
      identities.push_back(id);
    }
  };
  collect_source(true);
  if (source.size() < 100)
    collect_source(false);
  if (source.size() < 100)
    throw std::runtime_error("Insufficient visual points in LAS overlap");
  Log("LAS alignment: " + std::to_string(source.size()) + " visual points, " +
      std::to_string(target.size()) + " samples");
  auto regions = Partition(partition);
  Json optimization;
  std::unique_ptr<Surface> surface;
  auto transform = RefineSimilarity(source, target, initial, regions, voxels, distances, workers,
                                    optimization, surface, centers, positions);
  if (!optimization.at("full_rank_at_all_solved_iterations").get<bool>())
    throw std::runtime_error("LAS geometry cannot constrain all seven similarity parameters");
  Points aligned;
  for (const auto& p : source)
    aligned.push_back(transform.Apply(p));
  auto acceptance = EvaluateAlignmentAcceptance(Residuals(aligned, *surface, limits.p90_m),
                                                regions.tiles, limits);
  if (!acceptance.at("passed").get<bool>())
    throw std::runtime_error(
        "LAS alignment rejected: " + acceptance.at("failures").dump() +
        " (las_support=" +
        std::to_string(acceptance.at("las_supported_fit_fraction").get<double>()) +
        ", las_supported=" +
        std::to_string(acceptance.at("las_supported_fit_points").get<size_t>()) + "/" +
        std::to_string(acceptance.at("fit_points").get<size_t>()) +
        ", planar_support=" +
        std::to_string(acceptance.at("supported_fit_fraction").get<double>()) +
        ", planar_supported=" +
        std::to_string(acceptance.at("supported_fit_points").get<size_t>()) +
        ", plane_m=" + acceptance.at("point_to_plane_m").dump() + ")");
  transform.translation += origin;
  model.Apply(transform);
  auto base_quality = ModelQuality(model, scene, limits.median_px, limits.p90_px);
  if (!base_quality.at("passed").get<bool>())
    throw std::runtime_error("Aligned visual model failed acceptance");
  const auto las_surface_check =
      CheckLasSurfaceHitRate(scene, model, header, origin, *surface, fine, navigation);
  if (!las_surface_check.at("dropped_images").empty()) {
    base_quality = ModelQuality(model, scene, limits.median_px, limits.p90_px);
    if (!base_quality.at("passed").get<bool>())
      throw std::runtime_error("Aligned visual model failed acceptance after LAS surface check");
    Points kept_aligned;
    std::vector<uint64_t> kept_ids;
    std::vector<Tile> kept_tiles;
    kept_aligned.reserve(identities.size());
    kept_ids.reserve(identities.size());
    kept_tiles.reserve(identities.size());
    for (size_t i = 0; i < identities.size(); ++i) {
      if (model.points[identities[i]].track.empty())
        continue;
      kept_aligned.push_back(aligned[i]);
      kept_ids.push_back(identities[i]);
      kept_tiles.push_back(regions.tiles[i]);
    }
    if (kept_ids.empty())
      throw std::runtime_error("LAS alignment lost all fit points after LAS surface check");
    aligned = std::move(kept_aligned);
    identities = std::move(kept_ids);
    regions.tiles = std::move(kept_tiles);
    acceptance = EvaluateAlignmentAcceptance(Residuals(aligned, *surface, limits.p90_m),
                                             regions.tiles, limits);
    if (!acceptance.at("passed").get<bool>())
      throw std::runtime_error("LAS alignment rejected after LAS surface check: " +
                               acceptance.at("failures").dump());
  }
  auto reliable = CoherentSurfaces(target, fine, workers);
  std::vector<double> normalized;
  Eigen::Matrix3d directions = Eigen::Matrix3d::Zero();
  const auto constraints = BuildPlaneConstraints(model, identities, origin, *reliable, header,
                                                 limits.p90_m, &normalized, &directions);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(directions);
  Json joint = {{"used", false},
                {"reliable_correspondences", constraints.size()},
                {"normalized_plane_error", Statistics(normalized)}};
  const bool directional =
      constraints.size() >= 200 && eigen.eigenvalues()[0] > 1e-4 * eigen.eigenvalues()[2];
  if (!directional)
    joint["reason"] = "insufficient reliable surface directions";
  else if (Quantile(normalized, .5) <= 1 && Quantile(normalized, .9) <= 2)
    joint["reason"] = "already within surface noise proxy";
  else
    JointRefinement(scene, model, constraints, navigation, identities, origin, *surface, *reliable,
                    header, regions, limits, base_quality, ba_workers, acceptance, joint);
  for (auto& point : model.points)
    if (!point.track.empty())
      point.error = model.PointError(point);
  nav_errors.clear();
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      nav_errors.push_back((model.images[i].pose.Center() - navigation[i]).norm());
  return {
      {"coordinate_frame", header.converted ? header.metadata.at("frame") : Json("input_las_xyz")},
      {"navigation_frame_assumption", "ENH minus first ENH position; vendor convention unverified"},
      {"navigation_error_m", Statistics(nav_errors)},
      {"transform", transform.ToJson()},
      {"local_origin", {origin.x(), origin.y(), origin.z()}},
      {"sampling", sampling},
      {"regions", regions.report},
      {"similarity_rank", optimization.at("minimum_rank")},
      {"alignment", acceptance},
      {"las_surface_check", las_surface_check},
      {"joint", joint},
      {"quality", ModelQuality(model, scene, limits.median_px, limits.p90_px)}};
}
}  // namespace geosun
