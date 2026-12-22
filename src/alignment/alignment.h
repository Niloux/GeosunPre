#pragma once
#include "geometry/model.h"
#include "io/scene.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun {
Json EvaluateAlignmentAcceptance(const std::vector<AlignmentResidual>& rows,
                                 const std::vector<std::array<int64_t, 3>>& tiles,
                                 const AlignmentLimits& limits);
Json Align(const Scene& scene, Reconstruction& model, int workers, const AlignmentLimits& limits,
           int ba_workers = 0, const fs::path& las_sample_cache = {});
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
