#pragma once
#include "core/runtime.h"
#include "geometry/model.h"
#include "io/scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace geosun {
// Precomputed per-lens geometry on the coarse photometric calibration grid (PhotoGridSize).
struct PhotometricCamGrid {
  Camera grid_cam;
  int width = 0, height = 0;
  double scale_x = 1.0, scale_y = 1.0;
  std::vector<Eigen::Vector3d> rays;
  std::vector<float> rho;  // normalized KB8 incidence angle theta / (80 deg)
  Image domain;            // PixelType::U8, 1ch
};

// Bit flags stored per coarse photometric grid pixel in PhotometricViewData::flags.
inline constexpr uint8_t kPhotoFlagStatic = 0x01;
inline constexpr uint8_t kPhotoFlagDepthSmooth = 0x02;
inline constexpr uint8_t kPhotoFlagLowSeedGrad = 0x04;
inline constexpr uint8_t kPhotoFlagLowTrackGrad = 0x08;
inline constexpr uint8_t kPhotoFlagMaxSat = 0x10;
inline constexpr uint8_t kPhotoFlagRawSky = 0x20;
inline constexpr double kPhotoMaxSeedGrad = 0.10;
inline constexpr double kPhotoMaxTrackGrad = 0.12;
inline constexpr float kPhotoMaxSatSrgbThresh = 0.975f;

// IEC 61966-2-1 linear <-> 16-bit sRGB and millimeter depth helpers for compact photometric views.
inline float LinToSrgb(float lin) {
  if (!(lin > 0.0f))
    return 0.0f;
  if (lin >= 1.0f)
    return 1.0f;
  return lin <= 0.0031308f ? lin * 12.92f : 1.055f * std::pow(lin, 1.0f / 2.4f) - 0.055f;
}
inline uint16_t SrgbFloatToU16(float srgb) {
  if (!(srgb > 0.0f))
    return 0;
  if (srgb >= 1.0f)
    return 65535u;
  return uint16_t(std::clamp(int(std::lround(double(srgb) * 65535.0)), 0, 65535));
}
inline uint16_t LinFloatToSrgbU16(float lin) { return SrgbFloatToU16(LinToSrgb(lin)); }
inline const std::array<float, 65536>& SrgbU16ToLinLut() {
  static const std::array<float, 65536> kLut = [] {
    std::array<float, 65536> t{};
    for (int i = 0; i < 65536; ++i)
      t[size_t(i)] = SrgbToLin(float(double(i) / 65535.0));
    return t;
  }();
  return kLut;
}
inline float SrgbU16Luminance(const uint16_t* rgb) {
  return (0.299f * float(rgb[0]) + 0.587f * float(rgb[1]) + 0.114f * float(rgb[2])) *
         (1.0f / 65535.0f);
}
inline float PhotoDepthMeters(uint16_t mm) { return float(mm) * 0.001f; }
inline uint16_t PhotoDepthToMm(float meters) {
  if (!(meters > 0.0f) || !std::isfinite(meters))
    return 0;
  if (meters >= 65.535f)
    return 65535u;
  return uint16_t(std::clamp<long>(std::lround(double(meters) * 1000.0), 1L, 65535L));
}

// Per-image coarse grid buffers (9 B/px vs 30 B/px F32); rgb_srgb_u16 is strictly in RGB channel
// order (0=R, 1=G, 2=B) in un-devignetted blurred IEC sRGB space quantized to [0, 65535].
struct PhotometricViewData {
  Image rgb_srgb_u16;  // PixelType::U16, 3ch, RGB in [0, 65535]
  Image depth_mm;      // PixelType::U16, 1ch, cleaned LAS ray depth in millimeters (0 = invalid)
  Image flags;         // PixelType::U8, 1ch, bitmask of kPhotoFlag*
};

struct PhotometricCalibration {
  bool calibrated = false;
  bool wb_calibrated = false;
  bool active_light = false;
  double active_light_ref_dist_m = 2.0;
  // [camera 0..1][channel R/G/B][r^2, r^4, r^6] log2 vignetting polynomial coefficients:
  // V_{c,k}(rho) = exp2(c0*rho^2 + c1*rho^4 + c2*rho^6).
  std::array<std::array<std::array<double, 3>, 3>, 2> vig_coeffs_rgb{};
  std::array<int, 2> vig_order{3, 3};
  double reference_ev = 0.0;
  std::vector<double> exposure_ev;
  std::vector<double> pixel_ev_shift;
  std::vector<double> residual_ev;
  std::vector<double> active_light_gamma;  // per-image inverse-square attenuation exponent [0, 2.5]
  std::vector<uint8_t> exposure_valid;
  std::vector<std::array<double, 3>> wb_gains;  // RGB gains normalized to unit luminance
  Json report;
};

// Evaluates V_{c,k}(rho) = exp2(c0*r^2 + c1*r^4 + c2*r^6) clamped to [0.40, 1.05].
double EvaluateVignettingGain(const std::array<double, 3>& coeffs, int order, double rho);

// Solves per-lens 3-channel KB8 radial vignetting, per-frame relative exposure EV, and
// temporally-smoothed 3-channel white-balance gains via exact Schur-complement Huber IRLS over
// fused LAS surface tracks and verified SfM tracks, with 10% spatial-block holdout validation.
PhotometricCalibration SolvePhotometricCalibration(
    const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
    const std::vector<uint32_t>& written, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::vector<double>& seconds, const std::array<PhotometricCamGrid, 2>& grids,
    const std::vector<PhotometricViewData>& views, int workers);

// Plans headroom-safe pixel homogenization and records post-correction clipping diagnostics.
void PlanSafeHomogenization(const Reconstruction& model, const std::vector<uint32_t>& written,
                            const std::array<PhotometricCamGrid, 2>& grids,
                            const std::vector<PhotometricViewData>& views,
                            PhotometricCalibration& cal);

// Computes a bright-side / highlight-safe reference EV for passive-light scenes: picks the
// lowest-EV substantial KDE mode (>= 25% of peak density) capped at p10 + 0.60 EV so bimodal
// outdoor+indoor scenes anchor on the sunlit mode instead of a narrower dark mode.
double ComputeBrightSideReferenceEv(const std::vector<double>& vals);

// Decision constants recorded in static_masks.json for cache invalidation.
Json PhotometricRules();

inline constexpr uint32_t kDiffuseViewsFormatVersion = 4;

// Computes the linear exposure multiplier applied when building diffuse views for PLY recoloring.
// Both passive-light and active-light scenes normalize diffuse observations into the canonical
// reference_ev exposure space (reference_ev - exposure_ev), preventing indoor/shadow auto-exposure
// boost from baking into points3D.ply while downstream PPISP initializes directly from residual_ev.
inline double ComputeDiffuseViewEvScale(const PhotometricCalibration& cal, uint32_t image_id) {
  if (image_id < cal.exposure_valid.size() && cal.exposure_valid[image_id] &&
      image_id < cal.exposure_ev.size() && std::isfinite(cal.exposure_ev[image_id]) &&
      std::isfinite(cal.reference_ev)) {
    return std::exp2(cal.reference_ev - cal.exposure_ev[image_id]);
  }
  return 1.0;
}

struct DiffuseViewRecord {
  uint32_t image_id = 0;
  uint32_t camera_id = 0;
  Image depth_mm;        // PixelType::U16, 1ch, cleaned LAS ray depth in millimeters (0 = invalid)
  Image diffuse_weight;  // PixelType::U8, 1ch, 0..255
  Image srgb_cal;        // PixelType::U8, 3ch, RGB order, reference-EV calibrated sRGB
};

void WriteDiffuseViewsArchive(const fs::path& path, const std::array<PhotometricCamGrid, 2>& grids,
                              const std::vector<DiffuseViewRecord>& views);

// Reusable single-load multi-view diffuse recoloring session.
// Loads diffuse_views.bin once into contiguous storage and runs GPU-accelerated spatially-grouped
// recoloring (with bounded-VRAM LRU view paging and CPU fallback only when a single sub-cell
// exceeds physical VRAM capacity, or when force_cpu is explicitly requested in tests).
class DiffuseRecolorer {
 public:
  DiffuseRecolorer(const Reconstruction& model, const ShutterMotion* motion,
                   const fs::path& diffuse_views_path, int workers,
                   uint32_t max_gpu_view_slots_override = 0, bool force_cpu = false);
  ~DiffuseRecolorer();
  DiffuseRecolorer(const DiffuseRecolorer&) = delete;
  DiffuseRecolorer& operator=(const DiffuseRecolorer&) = delete;

  Json RecolorPlyBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                        const fs::path& ply_path);
  Json RecolorPlyFile(const fs::path& ply_path);
  Json RecolorInitShards(const fs::path& shards_dir);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Stream-recolors points3D.ply vertices in-place using visibility-first calibrated multi-view
// trimmed-mean [25%, 65%] diffuse sRGB (25 m Tier-1 + 50 m Tier-2 fallback, consistent 2-view).
Json RecolorPlyDiffuse(const fs::path& ply_path, const Reconstruction& model,
                       const ShutterMotion* motion, const fs::path& diffuse_views_path,
                       int workers);
// Recolors an in-memory 27-byte/vertex PLY payload in-place and publishes points3D.ply once.
Json RecolorPlyDiffuseBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                             const fs::path& ply_path, const Reconstruction& model,
                             const ShutterMotion* motion, const fs::path& diffuse_views_path,
                             int workers);
// Stream-recolors spatial init shards (GSIS0001) in bounded RAM chunks and marks index.bin recolored.
Json RecolorInitShardsDiffuse(const fs::path& shards_dir, const Reconstruction& model,
                              const ShutterMotion* motion, const fs::path& diffuse_views_path,
                              int workers);
}  // namespace geosun
