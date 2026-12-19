#pragma once
#include "geometry/model.h"
#include "io/scene.h"
#include <array>
#include <vector>

namespace geosun {
struct RoiCropBox;
// Precomputed per-lens geometry on the coarse photometric calibration grid (PhotoGridSize).
struct PhotometricCamGrid {
  Camera grid_cam;
  int width = 0, height = 0;
  double scale_x = 1.0, scale_y = 1.0;
  std::vector<Eigen::Vector3d> rays;
  std::vector<float> rho;  // normalized KB8 incidence angle theta / (80 deg)
  Image domain;            // PixelType::U8, 1ch
};

// Per-image coarse grid buffers; rgb_lin is strictly in RGB channel order (0=R, 1=G, 2=B) in
// un-devignetted IEC linear sRGB space.
struct PhotometricViewData {
  Image rgb_lin;       // PixelType::F32, 3ch, RGB
  Image lum_srgb;      // PixelType::F32, 1ch, blurred sRGB luminance
  Image max_srgb;      // PixelType::F32, 1ch, unblurred max(R, G, B) in [0, 1]
  Image grad_srgb;     // PixelType::F32, 1ch, sRGB gradient magnitude
  Image depth;         // PixelType::F32, 1ch, cleaned LAS ray depth (m)
  Image depth_smooth;  // PixelType::U8, 1ch
  Image static_mask;   // PixelType::U8, 1ch
};

struct PhotometricCalibration {
  bool calibrated = false;
  bool wb_calibrated = false;
  // [camera 0..1][channel R/G/B][r^2, r^4, r^6] log2 vignetting polynomial coefficients:
  // V_{c,k}(rho) = exp2(c0*rho^2 + c1*rho^4 + c2*rho^6).
  std::array<std::array<std::array<double, 3>, 3>, 2> vig_coeffs_rgb{};
  std::array<int, 2> vig_order{3, 3};
  double reference_ev = 0.0;
  std::vector<double> exposure_ev;
  std::vector<double> pixel_ev_shift;
  std::vector<double> residual_ev;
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

// Decision constants recorded in static_masks.json for cache invalidation.
Json PhotometricRules();

struct DiffuseViewRecord {
  uint32_t image_id = 0;
  uint32_t camera_id = 0;
  Image depth;           // PixelType::F32, 1ch, cleaned LAS ray depth (m)
  Image diffuse_weight;  // PixelType::U8, 1ch, 0..255
  Image srgb_cal;        // PixelType::U8, 3ch, RGB order, reference-EV calibrated sRGB
};

void WriteDiffuseViewsArchive(const fs::path& path, const std::array<PhotometricCamGrid, 2>& grids,
                              const std::vector<DiffuseViewRecord>& views);

// Compact 320px per-camera anchored MoGe-2 depth cache (2 mm uint16 quantization) produced by
// ExportSupervision and consumed immediately by CleanMergeAndRecolorPlyBuffer for multi-view
// LAS ghost carving.
struct MonoDepth320Grid {
  int32_t width = 0;
  int32_t height = 0;
  int32_t crop_x = 0;
  int32_t crop_y = 0;
  double scale_x = 1.0;  // maps cropped source pixel -> mono grid pixel
  double scale_y = 1.0;
};

struct MonoDepth320Cache {
  static constexpr float kDepthScale = 500.0f;      // 2 mm per unit (1..65534 -> 0.002..131.068 m)
  static constexpr float kInvDepthScale = 0.002f;
  static constexpr uint16_t kDynamicIgnoreSentinel = 65535u;
  std::array<MonoDepth320Grid, 2> grids{};
  // Indexed by scene image_id (size = model.images.size()); empty if frame unanchored/unregistered.
  std::vector<std::vector<uint16_t>> depth_q;
};

// Stream-recolors points3D.ply vertices in-place using calibrated multi-view trimmed-mean
// [25%, 65%] diffuse sRGB from up to 24 directionally-stratified neighboring views.
Json RecolorPlyDiffuse(const fs::path& ply_path, const Reconstruction& model,
                       const ShutterMotion* motion, const fs::path& diffuse_views_path,
                       int workers);
// Recolors an in-memory 27-byte/vertex PLY payload in-place and publishes points3D.ply once.
Json RecolorPlyDiffuseBuffer(std::vector<uint8_t>& vertices_buf, uint64_t vertex_count,
                             const fs::path& ply_path, const Reconstruction& model,
                             const ShutterMotion* motion, const fs::path& diffuse_views_path,
                             int workers);
// Carves dynamic/ghost LAS vertices against multi-view anchored MoGe-2 depths + dynamic masks,
// merges high-precision visual SfM points while suppressing duplicate/drifted LAS shells,
// recolors the merged cloud with calibrated diffuse sRGB, and publishes points3D.ply atomically.
// Updates vertices_buf and vertex_count to the final merged point cloud.
Json CleanMergeAndRecolorPlyBuffer(std::vector<uint8_t>& vertices_buf, uint64_t& vertex_count,
                                   const fs::path& ply_path, const Reconstruction& model,
                                   const ShutterMotion* motion, const fs::path& diffuse_views_path,
                                   const MonoDepth320Cache* mono_depth_cache,
                                   const RoiCropBox* roi_box, int workers);
}  // namespace geosun
