#pragma once
#include "geometry/monocular.h"
#include "geometry/supervision.h"
#include "io/las.h"
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace geosun {
struct OrientedDriftGrid {
  static constexpr double kVoxelSizeM = 1.5;
  static constexpr double kMaxAbsErrM = 0.35;
  static constexpr double kMinMedianAbsErrM = 0.045;
  static constexpr double kMinP75AbsErrM = 0.060;
  static constexpr double kMinSeedErrM = 0.040;
  static constexpr double kMinLasDepthM = 0.20;
  static constexpr double kFacingMinDot = 0.15;
  static constexpr size_t kMinPoints = 3;
  static constexpr size_t kMinObs = 10;

  struct VoxelKey {
    int32_t x = 0, y = 0, z = 0;
    bool operator==(const VoxelKey& o) const noexcept {
      return x == o.x && y == o.y && z == o.z;
    }
  };
  struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
      uint64_t h = uint64_t(uint32_t(k.x)) * 0x9e3779b185ebca87ULL;
      h ^= uint64_t(uint32_t(k.y)) * 0xc2b2ae3d27d4eb4fULL + 0x9e3779b97f4a7c15ULL + (h << 6) +
           (h >> 2);
      h ^= uint64_t(uint32_t(k.z)) * 0x165667b19e3779f9ULL + 0x9e3779b97f4a7c15ULL + (h << 6) +
           (h >> 2);
      return size_t(h);
    }
  };

  static int DominantAxisBin(const Eigen::Vector3d& n_world);  // 0..5: +X,-X,+Y,-Y,+Z,-Z
  static Eigen::Vector3d AxisForBin(int bin);
  static VoxelKey VoxelOf(const Eigen::Vector3d& world_xyz);

  bool IsDrifted(const Eigen::Vector3d& world_xyz, const Eigen::Vector3d& world_normal) const;
  bool IsDriftedFacing(const Eigen::Vector3d& world_xyz,
                       const Eigen::Vector3d& view_dir_to_cam) const;
  bool Empty() const { return drifted_voxels.empty(); }

  std::unordered_map<VoxelKey, uint8_t, VoxelKeyHash> drifted_voxels;
  std::vector<DriftedSfmSeed> seeds;
  Json report;
};

// Intersects a pre-cleanup model with delivery-registered images, optionally converts rolling-
// shutter reference pixels back to original photo coordinates, and shifts camera/pixel coordinates
// into crop windows without throwing on out-of-window rim features (skipped by BuildOrientedDriftGrid).
Reconstruction PrepareDriftModelForExport(const Reconstruction& raw_drift,
                                          const Reconstruction& selected,
                                          const ShutterMotion* uncropped_motion,
                                          const std::array<CropWindow, 2>* windows,
                                          int workers = 8);

// Detects locally drifted oriented surfaces (1.5 m voxels x 6 dominant world normal bins) by
// comparing geometrically-gated SfM 3D points (typically from the pre-cleanup model) against
// cleaned projected LAS depths & normals in las_proj.bin, and emits visual SfM seeds on those
// drifted surfaces for points3D.ply initialization.
OrientedDriftGrid BuildOrientedDriftGrid(
    const Scene& scene, const Reconstruction& drift_model, const Reconstruction& delivery_model,
    const fs::path& masks_dir, const SupervisionOptions& options,
    const SupervisionLasProjections& las_proj, const ShutterMotion* motion = nullptr);

// Stage 1 (pre-MoGe LAS) drift mask (U8 1ch, 255 = drifted; dilated 5x5 when dilate=true). Pixels
// lacking LAS normals fall back to IsDriftedFacing against drifted bins facing the camera.
Image BuildPreMogeDriftGrid(const MonocularLens& lens, const Pose& pose,
                            const Eigen::Vector3d* omega, int axis, const Image* las_depth,
                            const std::vector<uint32_t>* las_normal_codes,
                            const OrientedDriftGrid& drift, bool dilate = true);

// Stage 2 (post-MoGe dense metric_depth + BGR-ordered OpenCV normal_rgb) drift mask (U8 1ch,
// 255 = drifted) covering no-LAS gaps and grazing surfaces.
Image BuildPostMogeDriftGrid(const MonocularLens& lens, const Pose& pose,
                             const Eigen::Vector3d* omega, int axis, const Image& metric_depth,
                             const Image& normal_rgb, const Image& allowed,
                             const OrientedDriftGrid& drift);
}  // namespace geosun
