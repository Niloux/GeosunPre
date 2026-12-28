#pragma once
#include "gpu/device.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun::diffuse_gpu {

struct GpuCameraGrid {
  float params[8]{};      // fx, fy, cx, cy, k1, k2, k3, k4
  float scale_x = 1.0f;
  float scale_y = 1.0f;
  float rs_axis_size = 1.0f;
  int32_t width = 0;
  int32_t height = 0;
  int32_t rs_axis = 1;    // 1: rows (y), 0: cols (x)
  int32_t has_motion = 0;
};

struct GpuViewMeta {
  uint64_t pixel_offset = 0;  // pixel offset into d_depth_mm / d_weight (and *3 into d_srgb)
  float rot[9]{};             // row-major R (camera from world)
  float center[3]{};          // world camera optical center
  float fwd[3]{};             // R.row(2)
  float rs_rot[3]{};          // shutter rotation vector
  float rs_disp[3]{};         // readout[cid] * velocity
  uint32_t orig_k = 0;        // original view index for deterministic tie-breaking
  int32_t width = 0;
  int32_t height = 0;
  uint32_t camera_id = 0;
  uint32_t pad = 0;
};

struct GpuSubCell {
  uint32_t t1_begin = 0;
  uint32_t t1_end = 0;
  uint32_t t2_begin = 0;
  uint32_t t2_end = 0;
};

struct GpuWorkTile {
  uint32_t subcell_id = 0;
  uint32_t pt_begin = 0;
  uint32_t pt_count = 0;
  uint32_t pad = 0;
};

// Status byte returned per processed point:
//   0            : fallback (not recolored; keep original RGB)
//   1..64        : recolored via multi-view trimmed mean with `status` valid views
//   0x80 | 2     : recolored via consistent two-view blend
inline constexpr uint8_t kStatusTwoViewBit = 0x80u;

// Maximum sub-cell half-diagonal (m) used for Phase-1 exact top-8 early-stop bound.
inline constexpr float kSubCellSizeM = 2.5f;
inline constexpr float kSubCellHalfDiagM = 2.1650635f;

// GPU-resident (or bounded-VRAM LRU-paged) context for multi-view diffuse point recoloring.
class GpuDiffuseRecolorer {
 public:
  // Creates GPU buffers sized to fit within available VRAM (or `max_view_slots_override` if > 0).
  // `cam_rays[c]` has `grids[c].width * grids[c].height` entries (empty if grid is empty).
  GpuDiffuseRecolorer(const std::array<GpuCameraGrid, 2>& grids,
                      const std::array<std::vector<Vec3f>, 2>& cam_rays,
                      const std::array<std::vector<uint8_t>, 2>& cam_ray_valid,
                      uint32_t total_views, uint32_t max_view_slots_override = 0);
  ~GpuDiffuseRecolorer();
  GpuDiffuseRecolorer(const GpuDiffuseRecolorer&) = delete;
  GpuDiffuseRecolorer& operator=(const GpuDiffuseRecolorer&) = delete;

  uint32_t SlotCapacity() const noexcept { return slot_capacity_; }
  size_t SlotStridePixels() const noexcept { return slot_stride_px_; }
  bool AllViewsFit() const noexcept { return all_views_fit_; }

  // Bulk-uploads all views when AllViewsFit() is true (supports both identical and heterogeneous
  // lens grid dimensions using each view's packed `pixel_offset`).
  void UploadAllViewsContiguous(const GpuViewMeta* metas, uint32_t num_views,
                                const uint16_t* depth_mm, const uint8_t* weight,
                                const uint8_t* srgb, size_t total_pixels);

  // Waits for all pending async uploads/kernels on the internal stream to finish.
  void Synchronize();

  // Uploads a single view into `slot` (0 <= slot < SlotCapacity()).
  void UploadViewSlot(uint32_t slot, const GpuViewMeta& meta, const uint16_t* depth_mm,
                      const uint8_t* weight, const uint8_t* srgb, size_t num_pixels);

  // Runs diffuse recoloring on `point_count` spatially grouped points.
  // `out_status` (point_count bytes) is always overwritten; `out_rgb` (3 * point_count bytes) is
  // written with valid sRGB bytes for every index where `out_status[i] != 0`.
  void RecolorBatch(const Vec3f* points_xyz, uint32_t point_count, const GpuSubCell* subcells,
                    uint32_t subcell_count, const GpuWorkTile* work_tiles,
                    uint32_t work_tile_count, const uint32_t* t1_slots, const float* t1_dists,
                    uint32_t t1_count, const uint32_t* t2_slots, uint32_t t2_count,
                    uint8_t* out_rgb, uint8_t* out_status);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  uint32_t slot_capacity_ = 0;
  size_t slot_stride_px_ = 0;
  bool all_views_fit_ = false;
};

}  // namespace geosun::diffuse_gpu
