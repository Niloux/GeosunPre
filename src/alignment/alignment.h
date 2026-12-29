#pragma once
#include "geometry/model.h"
#include "io/scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace geosun {
// Maximum locally coherent SLAM drift compensated in alignment / cleanup (matches SfM 5.0 m cap).
inline constexpr double MaxBentSlamDriftM = 5.0;
inline double PlaneTrackBoost(size_t track_size) {
  return std::sqrt(std::clamp<double>(double(track_size), 3.0, 9.0) / 3.0);
}
// Returns true and writes pose.Center() - navigation[id] into out_drift when image id lies on a
// locally coherent bent-SLAM segment (0.15 m < ||drift|| <= MaxBentSlamDriftM, agreeing within
// 30 cm with >= 2 temporal/spatial neighbors). Rejects isolated misplaced outlier poses.
bool ComputeCoherentImageDrift(const Scene& scene, const Reconstruction& model,
                               const std::vector<Eigen::Vector3d>& navigation, uint32_t id,
                               Eigen::Vector3d& out_drift);
struct LasPlaneIndex {
  struct Impl;
  std::shared_ptr<const Impl> impl;
  explicit operator bool() const { return bool(impl); }
};
Json EvaluateAlignmentAcceptance(const std::vector<AlignmentResidual>& rows,
                                 const std::vector<std::array<int64_t, 3>>& tiles,
                                 const AlignmentLimits& limits);
Json Align(const Scene& scene, Reconstruction& model, int workers, const AlignmentLimits& limits,
           int ba_workers = 0, const fs::path& las_sample_cache = {});
LasPlaneIndex BuildLasPlaneIndex(const Scene& scene, int workers,
                                 const fs::path& las_sample_cache = {});
std::vector<PlaneConstraint> LasPlaneConstraintsForPoints(const LasPlaneIndex& index,
                                                          const Reconstruction& model,
                                                          const std::vector<uint64_t>& identities,
                                                          double max_distance = .3);
std::vector<PlaneConstraint> LasPlaneConstraints(const LasPlaneIndex& index,
                                                 const Reconstruction& model,
                                                 double max_distance = .3, double max_error = 2.);
std::vector<PlaneConstraint> LasPlaneConstraints(const Scene& scene, const Reconstruction& model,
                                                 int workers,
                                                 const fs::path& las_sample_cache = {},
                                                 double max_distance = .3,
                                                 double max_error = 2.);
// Absolute point-to-plane distances of the constrained points that still have tracks.
Json PlaneErrors(const Reconstruction& model, const std::vector<PlaneConstraint>& planes,
                 int workers = 0);
// Names of the boolean checks that failed.
Json FailedChecks(const Json& checks);
// Local fixed-camera position uncertainty proxy (meters) from multi-view projection Jacobians.
double FixedCameraPositionSigma(const Reconstruction& model, const ModelPoint& point,
                                const ShutterMotion* motion = nullptr);
// Physically consistent fixed-camera position sigma limit: preserves max_sigma_base in the
// near field and scales linearly with minimum viewing distance (max_relative_sigma * min_range)
// in the mid/far field so distant well-triangulated LAS-backed structures are not pruned by a
// single indoor absolute cap.
double PointMaxSigmaM(const Reconstruction& model, const ModelPoint& point, double max_sigma_base,
                      double max_relative_sigma = 0.01);
Json FilterSparseStructure(const Scene& scene, Reconstruction& model,
                           const AlignmentLimits& limits, const fs::path& las_sample_cache = {},
                           const ShutterMotion* motion = nullptr);
}  // namespace geosun
