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
inline double PlaneTrackBoost(size_t track_size) {
  return std::sqrt(std::clamp<double>(double(track_size), 3.0, 9.0) / 3.0);
}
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
Json PlaneErrors(const Reconstruction& model, const std::vector<PlaneConstraint>& planes);
// Names of the boolean checks that failed.
Json FailedChecks(const Json& checks);
Json FilterSparseStructure(const Scene& scene, Reconstruction& model,
                           const AlignmentLimits& limits, const fs::path& las_sample_cache = {},
                           const ShutterMotion* motion = nullptr);
}  // namespace geosun
