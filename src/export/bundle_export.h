#pragma once
#include "geometry/model.h"
#include "geometry/supervision.h"
#include "io/scene.h"

namespace geosun {
// A rolling-shutter corrected model is delivered with the original photos and its readout motion.
// Each lens's photos, masks and model are cut to the valid-domain crop window.
Json ExportBundle(const Scene& scene, const Reconstruction& model, const fs::path& work,
                  const fs::path& output, double voxel, const Json& report,
                  const SupervisionOptions& supervision = {},
                  uint64_t ply_max_points = 2500000ULL, int workers = 0);
Json CheckBundle(const fs::path& output, const std::string& project = {});
}  // namespace geosun
