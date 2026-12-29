#pragma once
#include "gpu/device.h"
#include <cstdint>
#include <memory>

namespace geosun {

struct SkyRefineGpuParams {
  int width = 0;
  int height = 0;
  int r_in = 0;
  int r_out = 0;
  int r_fg = 0;
  int r_gf = 0;
  int r_canopy = 0;
  int r_stat = 0;
  int min_seed_count = 16;
  bool allow_half_sub_gf = false;
  float alpha_threshold = 0.35f;
};

struct SkyRefineGpuResult {
  bool valid = false;
  uint64_t pore_count = 0;
};

inline constexpr uint8_t kSkyRefineFlagBand = 0x01;
inline constexpr uint8_t kSkyRefineFlagMaskIs255 = 0x02;
inline constexpr uint8_t kSkyRefineFlagEditable = 0x04;
inline constexpr uint8_t kSkyRefineFlagPoreCand = 0x08;

// Reusable single-stream CUDA workspace for RefineOutdoorSkyBoundary.
class SkyRefineGpuWorkspace {
 public:
  SkyRefineGpuWorkspace();
  ~SkyRefineGpuWorkspace();
  SkyRefineGpuWorkspace(const SkyRefineGpuWorkspace&) = delete;
  SkyRefineGpuWorkspace& operator=(const SkyRefineGpuWorkspace&) = delete;

  SkyRefineGpuResult Run(const SkyRefineGpuParams& params, const uint8_t* bgr_roi,
                         const uint8_t* mask_roi, const uint8_t* dom_roi,
                         const uint8_t* las_lock_roi, float* out_alpha_sky, uint8_t* out_flags);

  // Zero-copy device BGR input variant executing directly on caller_stream (when valid).
  // When pore_count > 0 and out_bgr_roi_if_pores is non-null, copies d_bgr_roi D2H for pore check.
  SkyRefineGpuResult RunDeviceBgr(const SkyRefineGpuParams& params, const uint8_t* d_bgr_roi,
                                  StreamHandle caller_stream, const uint8_t* mask_roi,
                                  const uint8_t* dom_roi, const uint8_t* las_lock_roi,
                                  float* out_alpha_sky, uint8_t* out_flags,
                                  uint8_t* out_bgr_roi_if_pores = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Thread-safe bounded pool of reusable CUDA workspaces for Pass 3 parallel sky refinement.
class SkyRefineGpuPool {
 public:
  explicit SkyRefineGpuPool(int max_streams = 3);
  ~SkyRefineGpuPool();
  SkyRefineGpuPool(const SkyRefineGpuPool&) = delete;
  SkyRefineGpuPool& operator=(const SkyRefineGpuPool&) = delete;

  SkyRefineGpuResult Run(const SkyRefineGpuParams& params, const uint8_t* bgr_roi,
                         const uint8_t* mask_roi, const uint8_t* dom_roi,
                         const uint8_t* las_lock_roi, float* out_alpha_sky, uint8_t* out_flags);

  // Zero-copy device BGR input variant executing directly on caller_stream (when valid).
  // When pore_count > 0 and out_bgr_roi_if_pores is non-null, copies d_bgr_roi D2H for pore check.
  SkyRefineGpuResult RunDeviceBgr(const SkyRefineGpuParams& params, const uint8_t* d_bgr_roi,
                                  StreamHandle caller_stream, const uint8_t* mask_roi,
                                  const uint8_t* dom_roi, const uint8_t* las_lock_roi,
                                  float* out_alpha_sky, uint8_t* out_flags,
                                  uint8_t* out_bgr_roi_if_pores = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace geosun
