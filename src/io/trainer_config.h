#pragma once
#include "core/runtime.h"
#include <array>
#include <cstdint>
#include <optional>

namespace geosun {

struct AdaptiveTrainerInput {
  size_t registered_images = 0;
  uint64_t geom_points = 0;
  double vram_gb = 0.0;
  fs::path template_path;
  std::optional<std::array<double, 6>> cropbox;
  std::optional<std::array<double, 3>> cropbox_rotation;
};

struct AdaptiveTrainerResult {
  Json config;
  Json summary;
  uint64_t ply_cap = 2500000;
};

double QueryGpuVramGiB();
Json LoadTrainerTemplate(const fs::path& template_path = {});
void ApplyRoiCropBoxFromInit(const Json& init, AdaptiveTrainerInput& input);
AdaptiveTrainerResult BuildAdaptiveTrainerConfig(const AdaptiveTrainerInput& input);
Json WriteTrainerConfigForBundle(const fs::path& output, double vram_gb = 0.0,
                                 const fs::path& template_path = {});

}  // namespace geosun
