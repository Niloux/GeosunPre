#pragma once
#include "geometry/model.h"
#include "sfm/optimization.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun {
struct AlignmentLimits {
  double support_fraction = .25, median_m = .1, p90_m = .3;
  double median_px = 2, p90_px = 4;
};
struct AlignmentResidual {
  size_t nearest = 0;
  double distance = 0., plane = 0.;
  bool supported = false;
};
Json EvaluateAlignmentAcceptance(const std::vector<AlignmentResidual>& rows,
                                 const std::vector<std::array<int64_t, 3>>& tiles,
                                 const AlignmentLimits& limits);
Json Align(const Scene& scene, Reconstruction& model, int workers, const AlignmentLimits& limits,
           int ba_workers = 0, const fs::path& las_sample_cache = {});
std::vector<PlaneConstraint> LasPlaneConstraints(const Scene& scene, const Reconstruction& model,
                                                 int workers, const fs::path& las_sample_cache = {});
// Absolute point-to-plane distances of the constrained points that still have tracks.
Json PlaneErrors(const Reconstruction& model, const std::vector<PlaneConstraint>& planes);
// Names of the boolean checks that failed.
Json FailedChecks(const Json& checks);
Json FilterSparseStructure(const Scene& scene, Reconstruction& model,
                           const AlignmentLimits& limits, const fs::path& las_sample_cache = {});
}  // namespace geosun
