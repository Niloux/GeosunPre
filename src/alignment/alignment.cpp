#include "alignment/alignment.h"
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
namespace {
using Tile = std::array<int64_t, 3>;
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
  void Index();
};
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
void Surface::Index() {
  tree = std::make_unique<Tree>(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
  tree->buildIndex();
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
    if ((!surface->valid[i] || surface->noise[i] > .025) && voxel <= .12 && k_sheet >= 16) {
      std::array<size_t, 36> sids{};
      std::array<double, 36> ssq{};
      surface->tree->knnSearch(surface->points[i].data(), k_sheet, sids.data(), ssq.data());
      const Eigen::Vector3d& p = surface->points[i];
      std::array<Eigen::Vector3d, 36> rel{};
      for (size_t j = 0; j < k_sheet; ++j)
        rel[j] = surface->points[sids[j]] - p;
      const double slab = std::max(.020, voxel * .55);
      const double shell_hi = 3.0 * slab;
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
        if (n_slab >= 10 && double(n_slab) >= .70 * double(n_near) && n_slab > best_count) {
          best_count = n_slab;
          best_normal = n;
        }
      }
      if (best_count >= 10) {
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
        if (count >= 10 && max_inlier_sq <= max_radius_sq * 1.5) {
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
            if (sv[0] / std::max(sv.sum(), 1e-12) < .025 && sv[1] > .05 * sv[2] &&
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
Similarity RefineSimilarity(const Points& source, const Points& target, Similarity transform,
                            const Regions& regions, const std::vector<double>& voxels,
                            const std::vector<double>& distances, int workers, Json& optimization,
                            std::unique_ptr<Surface>& surface) {
  Json log = Json::array();
  int minimum = 8;
  bool solved = false;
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
        const double base = 1. / counts.at(regions.tiles[i]),
                     weight = base * std::min(1., cutoff / std::max(std::abs(r.plane), 1e-12));
        information += weight * row * row.transpose();
        rhs -= weight * row * r.plane;
        old_cost += base * Huber(r.plane, cutoff);
      }
      const Eigen::Matrix<double, 7, 1> norm = information.diagonal().cwiseMax(1e-24).cwiseSqrt();
      const Eigen::Matrix<double, 7, 7> normalized =
          norm.cwiseInverse().asDiagonal() * information * norm.cwiseInverse().asDiagonal();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 7, 7>> eigen(normalized);
      if (eigen.info() != Eigen::Success)
        throw std::runtime_error("Similarity information eigensolve failed");
      const auto values = eigen.eigenvalues();
      int rank = 0;
      for (int j = 0; j < 7; ++j)
        if (values[j] > values[6] * 1e-6)
          ++rank;
      minimum = std::min(minimum, rank);
      solved = true;
      if (rank < 7) {
        log.push_back({{"voxel", voxels[scale]},
                       {"iteration", iteration},
                       {"status", "unobservable_similarity"},
                       {"matches", keep.size()},
                       {"rank", rank}});
        break;
      }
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
        new_cost = 0.;
        for (size_t i : keep) {
          const auto& r = residuals[i];
          const double residual = ((candidate * source[i]) - surface->centres[r.nearest])
                                      .dot(surface->normals[r.nearest]);
          new_cost += Huber(residual, cutoff) / counts.at(regions.tiles[i]);
        }
        if (new_cost <= old_cost) {
          transform = candidate;
          accepted = true;
          break;
        }
      }
      log.push_back({{"voxel", voxels[scale]},
                     {"iteration", iteration},
                     {"status", accepted ? "updated" : "no_descent"},
                     {"matches", keep.size()},
                     {"rank", rank},
                     {"weighted_cost_before", old_cost},
                     {"weighted_cost_after", new_cost},
                     {"step", std::vector<double>(step.data(), step.data() + 7)}});
      if (!accepted || (step.head<3>().norm() < 1e-5 && step.segment<3>(3).norm() < 1e-4 &&
                        std::abs(step[6]) < 1e-5))
        break;
    }
  }
  optimization = {{"iterations", log},
                  {"full_rank_at_all_solved_iterations", solved && minimum == 7},
                  {"minimum_rank", solved ? Json(minimum) : Json(nullptr)},
                  {"pose_residuals_used_for_refinement", false}};
  return transform;
}

}  // namespace

namespace {
double FixedCameraPositionSigma(const Reconstruction& model, const ModelPoint& point) {
  // Local uncertainty proxy with camera parameters fixed, not absolute accuracy.
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  for (const auto& o : point.track) {
    const auto& image = model.images[o.image];
    const Eigen::Matrix<double, 2, 3> j =
        model.cameras[image.camera].ProjectionJacobian(image.pose.Apply(point.xyz)) *
        image.pose.Rotation().toRotationMatrix();
    information.noalias() += j.transpose() * j;
  }
  const auto eigen =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(information).eigenvalues().eval();
  return std::max(.5, point.error) / std::sqrt(std::max(eigen[0], 1e-18));
}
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
  std::vector<double> distances(model.points.size(), INFINITY);
  std::vector<uint64_t> unresolved;
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    if (model.points[id].track.empty())
      continue;
    const Eigen::Vector3d local = model.points[id].xyz - origin;
    size_t nearest;
    double squared;
    sample.tree->knnSearch(local.data(), 1, &nearest, &squared);
    distances[id] = std::sqrt(squared);
    if (distances[id] > maximum)
      unresolved.push_back(id);
  }
  const size_t rechecked = unresolved.size();
  const double search_seconds = Seconds(started) - sample_seconds;
  // A missing neighbour in the bounded sample is not evidence of missing LAS
  // support. Recheck only those points against every valid record, one chunk
  // at a time, before removing them. No plane assumption is made here.
  if (!unresolved.empty()) {
    sample.tree.reset();
    sample.points.clear();
    std::vector<Eigen::Vector3d> local(unresolved.size());
    for (uint32_t i = 0; i < unresolved.size(); ++i)
      local[i] = model.points[unresolved[i]].xyz - origin;
    std::vector<double> best_dist;
    std::vector<uint8_t> resolved;
    RecheckLasSupportDistances(scene.las, header, origin, local, maximum,
                               std::vector<double>(unresolved.size(), maximum), best_dist,
                               resolved);
    std::vector<uint64_t> remaining;
    for (uint32_t i = 0; i < unresolved.size(); ++i) {
      if (resolved[i])
        distances[unresolved[i]] = best_dist[i];
      else
        remaining.push_back(unresolved[i]);
    }
    unresolved = std::move(remaining);
  }
  report = {{"sample", sampling},
            {"rechecked_against_full_las", rechecked},
            {"rescued_from_sample_gaps", rechecked - unresolved.size()},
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
    if (p.track.size() < 3)
      continue;
    const Eigen::Vector3d local = p.xyz - origin;
    size_t nearest = 0;
    double squared = 0.;
    reliable.tree->knnSearch(local.data(), 1, &nearest, &squared);
    if (squared > max_sq || !reliable.coherent[nearest])
      continue;
    const auto& normal = reliable.normals[nearest];
    const double noise_sigma =
        std::max({PlaneBaseSigma, reliable.noise[nearest], header.scale.maxCoeff()});
    const double plane = (local - reliable.centres[nearest]).dot(normal);
    if (normalized)
      normalized->push_back(std::abs(plane) / noise_sigma);
    if (directions)
      *directions += normal * normal.transpose();
    const double track_boost = std::sqrt(std::min<double>(double(p.track.size()), 9.0) / 3.0);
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
Json PlaneErrors(const Reconstruction& model, const std::vector<PlaneConstraint>& planes) {
  std::vector<double> errors;
  for (const auto& plane : planes)
    if (!model.points[plane.point].track.empty())
      errors.push_back(std::abs((model.points[plane.point].xyz - plane.center).dot(plane.normal)));
  return Statistics(errors);
}
Json FailedChecks(const Json& checks) {
  Json failed = Json::array();
  for (const auto& [name, passed] : checks.items())
    if (!passed.get<bool>())
      failed.push_back(name);
  return failed;
}
std::vector<PlaneConstraint> LasPlaneConstraints(const Scene& scene, const Reconstruction& model,
                                                 int workers, const fs::path& las_sample_cache,
                                                 double max_distance, double max_error) {
  const auto header = ReadSceneLas(scene);
  const Eigen::Vector3d origin = (header.lower + header.upper) / 2;
  Json sampling;
  auto target = SampleLas(scene.las, header, sampling, 1500000, las_sample_cache);
  for (auto& p : target)
    p -= origin;
  auto surface = CoherentSurfaces(target, .025, workers);
  std::vector<uint64_t> identities;
  identities.reserve(model.points.size());
  for (uint64_t id = 0; id < model.points.size(); ++id) {
    const auto& p = model.points[id];
    if (p.track.size() >= 3 && p.error <= max_error)
      identities.push_back(id);
  }
  return BuildPlaneConstraints(model, identities, origin, *surface, header, max_distance);
}
Json FilterSparseStructure(const Scene& scene, Reconstruction& model,
                           const AlignmentLimits& limits, const fs::path& las_sample_cache) {
  // Camera refinement requires >=3 views; reliable two-view points can still
  // seed 3DGS when parallax, depth precision and LAS support pass.
  constexpr size_t minimum_track_length = 2;
  constexpr double minimum_parallax_degrees = 1.5;
  const auto header = ReadSceneLas(scene);
  const double max_error = std::min(3., limits.p90_px),
               max_sigma = std::max(.5 * limits.median_m, 3 * header.scale.maxCoeff()),
               max_distance = std::max(limits.median_m, 3 * header.scale.maxCoeff());
  size_t before = 0, short_tracks = 0, uncertain = 0, unsupported = 0, retained = 0;
  for (const auto& p : model.points)
    before += !p.track.empty();
  model.Filter(max_error, minimum_parallax_degrees);
  for (auto& point : model.points) {
    if (point.track.empty())
      continue;
    if (point.track.size() < minimum_track_length) {
      point.track.clear();
      ++short_tracks;
      continue;
    }
    const double sigma = FixedCameraPositionSigma(model, point);
    if (sigma > max_sigma) {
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
        RefinePoint(model, point.track, point.xyz);
        refined_any = true;
      }
    }
    model.Filter(max_error, minimum_parallax_degrees);
    for (auto& point : model.points) {
      if (point.track.empty())
        continue;
      if (point.track.size() < minimum_track_length ||
          FixedCameraPositionSigma(model, point) > max_sigma)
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
    uncertainty.push_back(FixedCameraPositionSigma(model, point));
  }
  model.RebuildReferences();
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
    solve = Optimize(candidate, scene.cameras, "fixed", ba_workers, pass == 0 ? 100 : 60, {},
                     round_constraints, navigation);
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
  const double after_px = quality.at("reprojection_px").at("p90").get<double>();
  const double scene_p90_floor = std::min(before_px, after_px);
  bool image_stable = true;
  Json unstable_images = Json::array();
  for (size_t i = 0; i < quality.at("images").size(); ++i) {
    if (!model.images[i].registered)
      continue;
    const auto& previous = base_quality.at("images")[i];
    const auto& next = quality.at("images")[i];
    const double a = previous.at("reprojection_px").at("p90"),
                 b = next.at("reprojection_px").at("p90");
    const double limit = std::max(a, scene_p90_floor) * 1.1 + .1;
    if (b > limit) {
      image_stable = false;
      unstable_images.push_back({{"name", next.at("name")},
                                 {"before_p90_px", a},
                                 {"after_p90_px", b},
                                 {"limit_px", limit}});
    }
  }
  const double after_med = proposed.at("point_to_plane_m").at("median").get<double>();
  const double after_p90 = proposed.at("point_to_plane_m").at("p90").get<double>();
  const bool improved =
      (after_med < before_med && after_p90 <= before_p90 + .005) ||
      (after_p90 < before_p90 * .9 && after_med <= std::max(before_med * 1.25 + .005, .025));
  const Json checks = {{"visual_acceptance", quality.at("passed")},
                       {"alignment_acceptance", proposed.at("passed")},
                       {"global_reprojection", after_px <= before_px * 1.05 + .05},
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
                         {"after_reprojection_p90_px", after_px},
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
                            const Eigen::Vector3d& origin, const Surface& surface, double fine) {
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
    std::vector<std::pair<uint64_t, double>> missed;
  };
  std::vector<ImageHitEval> candidates;
  size_t checked_images = 0;
  double min_hit_rate = 1.0;

  for (uint32_t id = 0; id < model.images.size(); ++id) {
    const auto& im = model.images[id];
    if (!im.registered)
      continue;
    const Eigen::Vector3d center = im.pose.Center();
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
      if (sample_dist[pid] <= tol)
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
      candidates.push_back({id, evaluated, hits, std::move(missed)});
  }

  std::vector<uint32_t> dropped_ids;
  Json dropped = Json::array();
  if (!candidates.empty()) {
    std::unordered_map<uint64_t, uint32_t> point_to_idx;
    std::vector<uint64_t> unresolved_pids;
    std::vector<double> max_tol_for_point;
    double cell_size = min_tol;
    for (const auto& c : candidates) {
      for (const auto& [pid, tol] : c.missed) {
        const double clamped_tol = std::min(tol, 2.0);
        cell_size = std::max(cell_size, clamped_tol);
        auto [it, inserted] =
            point_to_idx.emplace(pid, uint32_t(unresolved_pids.size()));
        if (inserted) {
          unresolved_pids.push_back(pid);
          max_tol_for_point.push_back(clamped_tol);
        } else {
          max_tol_for_point[it->second] =
              std::max(max_tol_for_point[it->second], clamped_tol);
        }
      }
    }

    if (!unresolved_pids.empty()) {
      std::vector<Eigen::Vector3d> local(unresolved_pids.size());
      for (uint32_t i = 0; i < unresolved_pids.size(); ++i)
        local[i] = model.points[unresolved_pids[i]].xyz - origin;
      std::vector<double> best_dist;
      std::vector<uint8_t> resolved;
      RecheckLasSupportDistances(scene.las, header, origin, local, cell_size, max_tol_for_point,
                                 best_dist, resolved);
      for (uint32_t i = 0; i < unresolved_pids.size(); ++i) {
        if (std::isfinite(best_dist[i])) {
          sample_dist[unresolved_pids[i]] =
              std::min(sample_dist[unresolved_pids[i]], best_dist[i]);
        }
      }
    }

    min_hit_rate = 1.0;
    for (const auto& c : candidates) {
      size_t hits = c.hits;
      for (const auto& [pid, tol] : c.missed) {
        if (sample_dist[pid] <= tol)
          ++hits;
      }
      const double rate = double(hits) / double(c.evaluated);
      min_hit_rate = std::min(min_hit_rate, rate);
      if (hits * 2 < c.evaluated) {
        if (c.id == model.gauge_image || c.id == model.scale_image) {
          throw std::runtime_error("LAS surface check flagged reference image as misplaced: " +
                                   scene.images[c.id].name);
        }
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
      for (auto& point : model.points) {
        point.track.erase(
            std::remove_if(point.track.begin(), point.track.end(),
                           [&](const auto& o) { return !model.images[o.image].registered; }),
            point.track.end());
        if (point.track.size() < 2)
          point.track.clear();
      }
      model.RebuildReferences();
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
  Surface density;
  density.points = target;
  density.Index();
  std::vector<double> spacing;
  for (size_t i = 0; i < std::min<size_t>(4096, target.size()); ++i) {
    const size_t index = i * (target.size() - 1) / (std::min<size_t>(4096, target.size()) - 1);
    std::array<size_t, 8> ids;
    std::array<double, 8> squared;
    density.tree->knnSearch(target[index].data(), 8, ids.data(), squared.data());
    for (double d : squared)
      if (d > 0) {
        spacing.push_back(std::sqrt(d));
        break;
      }
  }
  if (spacing.empty())
    throw std::runtime_error("LAS samples have no distinct support");
  const double fine =
      std::max(2 * header.scale.maxCoeff(), std::min(2 * Quantile(spacing, .5), limits.median_m));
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
                                    optimization, surface);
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
      CheckLasSurfaceHitRate(scene, model, header, origin, *surface, fine);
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
    if (!kept_ids.empty()) {
      aligned = std::move(kept_aligned);
      identities = std::move(kept_ids);
      regions.tiles = std::move(kept_tiles);
      acceptance = EvaluateAlignmentAcceptance(Residuals(aligned, *surface, limits.p90_m),
                                               regions.tiles, limits);
      if (!acceptance.at("passed").get<bool>())
        throw std::runtime_error("LAS alignment rejected after LAS surface check: " +
                                 acceptance.at("failures").dump());
    }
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
