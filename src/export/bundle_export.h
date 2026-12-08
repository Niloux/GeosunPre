#pragma once
#include "geometry/model.h"
#include "geometry/supervision.h"
#include "io/scene.h"

namespace geosun {
// A rolling-shutter corrected model is delivered with the original photos and its readout motion.
// With crop, each lens's photos, masks and model are cut to the window of its valid domain.
Json ExportBundle(const Scene& scene, const Reconstruction& model, const fs::path& work,
                  const fs::path& output, bool include_ply, double voxel, const Json& report,
                  const SupervisionOptions& supervision = {}, bool crop = true,
                  uint64_t ply_max_points = 2500000ULL);
Json CheckBundle(const fs::path& output, const std::string& project = {});
}  // namespace geosun
