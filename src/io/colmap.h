#pragma once
#include "geometry/model.h"
#include "io/scene.h"

namespace geosun {
void WriteColmap(const fs::path& path, const Scene& scene, const Reconstruction& model);
// shutter is the delivery's rolling_shutter.json when its photos are the original rolling-shutter
// images; point errors are then verified with that projection, returned in motion.
Reconstruction ReadColmap(const fs::path& path, Scene& scene, const Json* shutter,
                          ShutterMotion& motion,
                          const ShutterMotion* preloaded_motion = nullptr);
// rolling_shutter.json of a delivery with original photos, keyed by COLMAP camera and image IDs.
Json DeliveryShutterJson(const Scene& scene, const Reconstruction& model,
                         const ShutterMotion& motion);
ShutterMotion DeliveryShutterFromJson(const Json& value, const Scene& scene,
                                      const Reconstruction& model);
}  // namespace geosun
