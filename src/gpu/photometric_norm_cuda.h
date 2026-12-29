#pragma once
#include "gpu/device.h"
#include "io/crop.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace geosun {

// Exact device-side sRGB <-> linear LUTs matching CPU ExportNormalizedJpeg.
struct PhotometricNormTables {
  std::unique_ptr<DeviceBuffer> srgb_to_lin;  // 256 floats
  std::unique_ptr<DeviceBuffer> lin_to_srgb;  // 16385 uint8_t

  PhotometricNormTables();
  ~PhotometricNormTables() = default;
  PhotometricNormTables(const PhotometricNormTables&) = delete;
  PhotometricNormTables& operator=(const PhotometricNormTables&) = delete;
  PhotometricNormTables(PhotometricNormTables&&) noexcept = default;
  PhotometricNormTables& operator=(PhotometricNormTables&&) noexcept = default;
};

// Dual-mode GPU inverse vignetting descriptor:
// - Map mode: dense [out_h * out_w * 3] float32 (~140 MiB/lens at 3600x3600)
// - LUT fallback mode: 1D KB8 radial LUT [3 * (kSize + 1)] float32 (~49 KiB/lens)
struct GpuVignettingData {
  std::unique_ptr<DeviceBuffer> map_rgb;
  int map_width = 0;
  int map_height = 0;

  std::unique_ptr<DeviceBuffer> lut_rgb;
  int lut_size = 0;
  double rd_sq_scale = 1.0;
  double fx = 1.0;
  double fy = 1.0;
  double cx = 0.0;
  double cy = 0.0;

  bool HasMap() const noexcept { return map_rgb && map_width > 0 && map_height > 0; }
  bool HasLut() const noexcept { return lut_rgb && lut_size > 0; }
};

GpuVignettingData BuildGpuVignettingData(const Camera& cam, const VignettingLut& lut,
                                         const VignettingMap* optional_map = nullptr);

// Fused crop + 3-channel KB8 de-vignetting + highlight-safe WB + exposure shift + 0.92 soft-knee
// + sRGB encoding matching CPU ExportNormalizedJpeg pixel math (<= 1 LSB across both map & LUT).
void LaunchPhotometricNormalizeCuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x,
                                    int crop_y, int out_w, int out_h, const GpuVignettingData& vig,
                                    const PhotometricNormTables& tables,
                                    const std::array<double, 3>& wb_gains, double pixel_ev_shift,
                                    uint8_t* d_dst_rgb, StreamHandle stream);

// Crop + exact separable Area (downscale) / Linear (upscale) resize on device U8 3-ch images,
// with optional neutral-gray (128) letterbox padding and optional RGB->BGR channel swap.
void LaunchCropResizeAreaRgbCuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x,
                                 int crop_y, int crop_w, int crop_h, int dst_w, int dst_h,
                                 int pad_x, int pad_y, int content_w, int content_h,
                                 bool fill_letterbox_128, bool swap_rb_to_bgr, uint8_t* d_dst,
                                 StreamHandle stream);

// Fast contiguous crop of a device U8 3-ch image with optional RGB->BGR channel swap.
void LaunchCropRgbU8Cuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x, int crop_y,
                         int crop_w, int crop_h, bool swap_rb_to_bgr, uint8_t* d_dst,
                         StreamHandle stream);

// Gathers RGB triplets at integer pixel coordinates [x0, y0, x1, y1, ...] from device RGB8.
void LaunchSampleRgbPointsCuda(const uint8_t* d_rgb, int width, int height, const int* d_xy_pairs,
                               int count, uint8_t* d_out_rgb, StreamHandle stream);

struct GpuSharpnessResult {
  float sharpness_p80 = -1.0f;
  uint32_t edge_count = 0;
};

inline constexpr int kSharpnessHistBins = 16384;
inline constexpr size_t kSharpnessHistScratchBytes = (size_t(kSharpnessHistBins) + 1u) * sizeof(uint32_t);

// Fused multi-scale downsample for StaticMasks Pass 1: writes diffuse BGR and photo BGR,
// computes 1/4 grayscale purely on device (`d_quarter_gray`), and optionally reduces scalar
// sharpness_p80 on device using a 1-bit packed validity mask over lattice
// (x = 3,5..quarter_w-4, y = 3,5..quarter_h-4). When `d_valid_lattice_bits == nullptr` or
// `quarter_w < 8 || quarter_h < 8`, `d_sharpness_out` (if non-null) receives {-1.0f, 0}.
void LaunchStaticMasksPass1DownsampleAndSharpnessCuda(
    const uint8_t* d_src_rgb, int src_w, int src_h, int diffuse_w, int diffuse_h, int photo_w,
    int photo_h, int quarter_w, int quarter_h, uint8_t* d_diffuse_bgr, uint8_t* d_photo_bgr,
    uint8_t* d_quarter_gray, const uint8_t* d_valid_lattice_bits, int valid_w, int valid_h,
    int min_edges, uint32_t* d_sharpness_hist, GpuSharpnessResult* d_sharpness_out,
    StreamHandle stream);

// Builds bit-packed photometric-blind mask (LSB-first matching PackBinaryMaskBits) on device.
void LaunchBuildPhotometricBlindMaskPackedCuda(const uint8_t* d_rgb, int width, int height,
                                               uint8_t* d_packed_out, StreamHandle stream);

}  // namespace geosun
