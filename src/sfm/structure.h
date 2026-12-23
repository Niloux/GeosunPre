#pragma once
#include "geometry/model.h"
#include "io/scene.h"
#include <vector>

namespace geosun {
struct Pair;

struct StructureCleanup {
  Reconstruction candidate;
  Json report;
  bool accepted = false;
};

StructureCleanup CleanSparseStructure(const Scene& scene, const Reconstruction& source, int workers,
                                      const AlignmentLimits& limits,
                                      const fs::path& las_sample_cache = {},
                                      const ShutterMotion* motion = nullptr,
                                      const fs::path& matches_path = {});

// Read-only seam audit over all verified SfM pairs (covering consecutive frames, non-consecutive
// loop revisits, and cross-lens stereo pairs). Operates on compacted feature indices matching
// `pairs` before FeatureCompaction::ExpandInPlace.
Json AuditVerifiedPairSeams(const Scene& scene, const Reconstruction& model,
                            const std::vector<Pair>& pairs, int workers,
                            double severe_gap_m = 0.20);

// Read-only seam audit over consecutive same-lens exposures on an expanded/cleaned model using
// archived matches.bin (uncompacted feature indices).
Json AuditConsecutiveVisualSeams(const Scene& scene, const Reconstruction& model,
                                 const fs::path& matches_path, const ShutterMotion* motion,
                                 int workers, double severe_gap_m = 0.20);
}  // namespace geosun
