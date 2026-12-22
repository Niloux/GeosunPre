#pragma once
#include "geometry/model.h"
#include "io/scene.h"

namespace geosun {
struct ShutterCorrection {
  // Accepted: refined reference (middle-line) poses, intrinsics and 3D points with true original
  // photo observations kept intact; downstream cleanup and export evaluate them directly under
  // motion without a lossy pixel-rectification round-trip.
  Reconstruction candidate;
  ShutterMotion motion;
  Json report;
  bool accepted = false;
  bool rig_refined = false;
};
// Estimates per-image readout rotation and per-lens readout time jointly with cameras, points and
// the shared intrinsics, the readout translation following the navigation velocity. Held-out
// tracks, the LAS surface fit and agreement between the readout time and the camera rotation rate
// decide acceptance.
ShutterCorrection CorrectRollingShutter(const Scene& scene, const Reconstruction& source,
                                        const fs::path& work, int workers,
                                        const AlignmentLimits& limits, int ba_workers);
}  // namespace geosun
