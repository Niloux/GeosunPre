#pragma once
#include "core/image_ops.h"
#include "geometry/camera.h"
#include "geometry/model.h"
#include "gpu/inference.h"
#include <memory>
#include <vector>

namespace geosun {
// Single-pass wide-FOV monocular geometry plan on the supervision grid.
struct MonocularLens {
  Camera source, grid;
  int input_size = 0;
  size_t covered_pixels = 0;
  Image rays;  // PixelType::F32, 3 channels: unit OpenCV grid ray per pixel, zero outside valid domain
  Json ToJson() const;
};

MonocularLens PlanMonocularLens(const Camera& source, const Camera& grid, int input_size);

// Single-pass geometry engine outputs (either owning Images for unit tests or zero-copy views
// backed by Models::Predict pooled pinned host buffers).
struct MonocularEstimate {
  Image normal;       // PixelType::F32, 3ch (size x size): unit OpenCV camera-frame normal
  Image logd;         // PixelType::F32, 1ch (size x size): raw relative log-depth
  Image sky;          // PixelType::F32, 1ch (size x size): sky probability in [0, 1]
  Image see_through;  // PixelType::F32, 1ch (size x size): see-through probability in [0, 1]
  Image valid;        // PixelType::F32, 1ch (size x size): validity probability in [0, 1]
  ImageView normal_view;
  ImageView logd_view;
  ImageView sky_view;
  ImageView see_through_view;
  ImageView valid_view;
  std::shared_ptr<const void> backing;
  float log_scale = 0.0f;
  SquareInputTransform transform;

  ImageView NormalView() const { return normal_view.Empty() ? normal.View() : normal_view; }
  ImageView LogdView() const { return logd_view.Empty() ? logd.View() : logd_view; }
  ImageView SkyView() const { return sky_view.Empty() ? sky.View() : sky_view; }
  ImageView SeeThroughView() const {
    return see_through_view.Empty() ? see_through.View() : see_through_view;
  }
  ImageView ValidView() const { return valid_view.Empty() ? valid.View() : valid_view; }
};

class MonocularEstimator {
  struct Workspace;
  Models& models_;
  int size_ = 0;
  std::unique_ptr<Workspace> workspace_;

 public:
  explicit MonocularEstimator(Models& models);
  ~MonocularEstimator();
  int InputSize() const { return size_; }
  // prepared_rgb is the size_ x size_ RGB8 image produced by PrepareSquareModelInput.
  MonocularEstimate Estimate(ImageView prepared_rgb, const SquareInputTransform& transform);
};

struct MonocularSsiResult {
  Image depth_u16;           // PixelType::U16, 1ch: 0 invalid/hole; verified LAS [min_d, max_d] -> [1311, 65535]
  Image normal_oct16;        // PixelType::U8, 2ch: full-sphere front-negZ octahedron [0, 254], (255, 255) invalid
  Image geo_invalid;         // PixelType::U8, 1ch on supervision grid: 255 where min(valid, 1-sky) < 0.5 or nonfinite
  Image geo_sky;             // PixelType::U8, 1ch on supervision grid: 255 where p_sky >= 0.5
  Image geo_see_through;     // PixelType::U8, 1ch on supervision grid: 255 where p_see_through >= 0.5
  Image metric_depth;        // PixelType::F32, 1ch: single-frame aligned ray distance (OOB/solid/gating only)
  Image verified_las_depth;  // PixelType::F32, 1ch: sparse verified raw LAS ray distance (m), 0 in holes/rejected
  double min_distance = 0.0;
  double max_distance = 0.0;
  double median_logd = 0.0;
  double log_scale = 0.0;
  double aligned_scale = 1.0;
  bool las_aligned = false;
  Json report;
};

// Suppresses background penetration behind connected foreground LAS surfaces while preventing
// isolated single-pixel shallow stray returns from eroding surrounding background walls.
Image CleanLasDepth(ImageView las_depth, ImageView allowed);

// Marks pixels on the supervision grid where passive RGB has collapsed into underexposed
// black crush or overexposed highlight clipping with negligible local 5x5 contrast.
Image BuildPhotometricBlindMask(ImageView rgb_grid);

// Decodes single-pass fisheye monocular geometry (logd median shift + log_scale, unit OpenCV
// normals, explicit geo_sky vs geo_invalid separation), fits a single per-frame LAS scale factor,
// verifies raw cleaned LAS ray distances per pixel without interpolation or bilateral filling
// (relaxing monocular veto to local 5x5 LiDAR surface coherence on photometrically blind pixels),
// fuses planar LAS normals strictly on verified LAS pixels, and independently encodes dense
// OpenCV camera-frame normals for all allowed foreground pixels.
MonocularSsiResult EncodeSupervisionMaps(
    const MonocularLens& lens,
    const MonocularEstimate& estimate,
    ImageView allowed,
    const Image* las_depth = nullptr,
    const std::vector<uint32_t>* las_normal_codes = nullptr,
    bool need_geo_masks = true,
    ImageView rgb_blind = {});
}  // namespace geosun
