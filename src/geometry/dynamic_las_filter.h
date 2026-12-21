#pragma once
#include "core/image.h"
#include "core/runtime.h"
#include "geometry/model.h"
#include "io/las.h"
#include "io/scene.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace geosun {

struct DynamicLasFilterStats {
  bool enabled = false;
  bool synced_gps_time = false;
  std::string clock_mode = "none";  // "week_seconds" | "adjusted_gps" | "full_gps" | "unsynced" | "none"
  uint64_t culled_near_camera = 0;
  uint64_t culled_sync_mask = 0;
  uint64_t total_tested = 0;
  Json ToJson() const;
};

// Filters transient dynamic LAS points (e.g. scanned pedestrians) and simultaneous near-camera
// self-hits during LAS ingestion using rigid-rig capture invariance: within the synchronized
// window (|t_cam - t_P| <= kSyncWindowSec), points within kNearCameraRadiusM of a simultaneous
// camera center or projecting solely into dynamic masks (mask == 0 inside valid non-rig domain)
// are culled. Cross-pass static surfaces (such as the floor 0.22-0.24m under start/end ground
// frames or walls passed closely on another trajectory pass) are never culled timelessly.
class DynamicLasFilter {
 public:
  static constexpr int kVersion = 2;
  static constexpr double kNearCameraRadiusM = 0.30;
  static constexpr double kSyncWindowSec = 0.60;
  static constexpr int kMaskMaxSize = 512;

  DynamicLasFilter(const Scene& scene, const Reconstruction& uncropped_model,
                   const fs::path& masks_dir, double time_offset_s = 0.0);

  // Evaluates one ScanLas chunk in parallel; writes 1 to out_drop[i] when point i should be culled.
  // On first call for a LAS header, auto-detects GPS clock mode (week_seconds / adjusted_gps /
  // full_gps); if < 10% points overlap camera span or gps_time is absent, disables sync culling.
  void FilterChunk(const LasHeader& header, const std::vector<LasPoint>& chunk,
                   std::vector<uint8_t>& out_drop, int workers = 0);

  DynamicLasFilterStats Stats() const;

 private:
  struct FrameEntry {
    uint32_t image_id = 0;
    uint32_t camera = 0;
    double week_sec = 0.0;
    double full_gps = 0.0;
    double sort_time = 0.0;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    // Tri-state downsampled mask: 0 = static observable, 1 = dynamic (mask==0 in valid non-rig),
    // 2 = out of valid domain or rig-occluded (unobservable). Empty when mask file is absent.
    int width = 0;
    int height = 0;
    std::vector<uint8_t> tri_mask;
  };

  struct CamParams {
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    double k1 = 0.0, k2 = 0.0, k3 = 0.0, k4 = 0.0;
    double sx = 1.0, sy = 1.0;
    int full_w = 0, full_h = 0;
    int grid_w = 0, grid_h = 0;
  };

  void DetectClockMode(const LasHeader& header, const std::vector<LasPoint>& chunk);

  std::array<CamParams, 2> cams_{};
  std::vector<FrameEntry> frames_;
  std::vector<double> frame_times_;
  bool clock_checked_ = false;
  DynamicLasFilterStats stats_;
};

}  // namespace geosun
