#pragma once
#include "geometry/static_masks.h"
#include "core/image_ops.h"
#include "geometry/photometric.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace geosun {
class NvJpegPool;
class SkyRefineGpuPool;
struct DeviceBuffer;
}

namespace geosun::static_masks_internal {

inline bool IsJpegPath(const fs::path& path) {
  std::string ext = path.extension().u8string();
  for (char& ch : ext) {
    if (ch >= 'A' && ch <= 'Z')
      ch = char(ch - 'A' + 'a');
  }
  return ext == ".jpg" || ext == ".jpeg";
}

struct GpuScratchItem {
  std::unique_ptr<DeviceBuffer> a;
  std::unique_ptr<DeviceBuffer> b;
  std::unique_ptr<DeviceBuffer> c;
  std::unique_ptr<DeviceBuffer> d;
  std::unique_ptr<DeviceBuffer> e;
  std::unique_ptr<DeviceBuffer> f;
  std::vector<uint8_t> h_bits;
  std::vector<int> sx_map;
};

struct GpuScratchPool {
  std::mutex mu;
  std::deque<std::unique_ptr<GpuScratchItem>> free_items;
  std::unique_ptr<GpuScratchItem> Acquire() {
    std::lock_guard<std::mutex> lock(mu);
    if (!free_items.empty()) {
      auto item = std::move(free_items.back());
      free_items.pop_back();
      return item;
    }
    return std::make_unique<GpuScratchItem>();
  }
  void Release(std::unique_ptr<GpuScratchItem> item) {
    if (!item)
      return;
    std::lock_guard<std::mutex> lock(mu);
    free_items.push_back(std::move(item));
  }
};

inline constexpr uint8_t RawMaskMovable = 64;
inline constexpr uint8_t RawMaskMirror = 96;
inline constexpr double MovableMaxRangeM = 12.0;
inline constexpr double MovableMinTimeSepS = 3.0;
inline constexpr size_t MovableMinSeenTimeSep = 5;
inline constexpr size_t MovableMinUnflagged = 5;
inline constexpr double MovableMaxFlaggedRatio = 0.20;
inline constexpr size_t MovableMinPhotoDiffCells = 4;
inline constexpr double MovableMinPhotoDiffShare = 0.75;
inline constexpr double MovablePhotoDiffL1 = 0.22;
inline constexpr int MovableJudgeVersion = 2;
inline constexpr int MovableSampleGrid = 4;
inline constexpr size_t MovableMaxSurfaceSamples = 16;
inline constexpr size_t MovableMinSurfaceSamples = 3;
inline constexpr int MovableMaskMarginPx = 4;
inline constexpr int MapSize = 1024;
inline constexpr int MinArea = 16;
inline constexpr int MinSamples = 12;
inline constexpr int ThumbScale = 6;
inline constexpr double MinRatio = .65;
inline constexpr double MinSpan = 40;
inline constexpr double MinSpanShare = .60;
inline constexpr int MinSeen = 8;
inline constexpr double MaxRange = 12;
inline constexpr double ValidShare = .8;
inline constexpr double ShadowReach = .08;
inline constexpr double OperatorRimMinShare = 0.012;
inline constexpr double JudgeMinSelfDistM = 0.5;
inline constexpr double JudgeCellSizeM = 0.5;
inline constexpr double JudgeMinFlaggedSpreadM = 1.5;
inline constexpr double RigMinMoveDistM = 0.8;
inline constexpr double RigFallbackMoveDistM = 0.4;
inline constexpr size_t RigMinFrames = 12;
inline constexpr size_t RigMaxFrames = 48;
// Thresholds on unit per-pixel luminance gradient scale (Sobel3x3F32 / 8).
inline constexpr float RigMinGradCoh = 0.62f;
inline constexpr float RigMinGradNorm = 0.025f;
inline constexpr float RigCohEps = 0.012f;
inline constexpr int RigMinCompArea = 12;
inline constexpr int RigDilateRadius = 4;
inline constexpr double RigMaxCompShare = 0.06;
inline constexpr double RigMaxTotalShare = 0.15;
inline constexpr int SkyCoreErosion = 2;
inline constexpr double SkyLasShare = .5;
inline constexpr double SkyImageMinShare = .005;
inline constexpr double SkySceneMinImageShare = .05;
inline constexpr size_t SkySceneMinImages = 8;
inline constexpr int SkyEdgeGuidedRadius4k = 12;
inline constexpr double SkyEdgeAlphaThreshold = .35;
inline constexpr int SkyCanopyPoreMaxArea4k = 2500;
inline constexpr double SkyCanopyFoliageBorderShare = .65;
inline constexpr uint8_t LasGuardValid = 0x01;
inline constexpr uint8_t LasGuardInterior = 0x02;
inline constexpr int PhotoGridSize = 320;
inline constexpr int DiffuseGridSize = 480;
inline constexpr uint32_t DiffuseViewsVersion = kDiffuseViewsFormatVersion;
inline constexpr double PhotoMinDepthM = 0.35;
inline constexpr double PhotoMaxDepthM = 12.0;
inline constexpr double PhotoMaxDepthGrad = 0.35;
inline constexpr int DiffuseNonKeepMaxArea = 32;
inline constexpr int BlurMinEdges = 256;
inline constexpr int BlurMinImagesPerLens = 8;
inline constexpr double BlurMinMotionDegS = 25.0;
inline constexpr double BlurMotionStartRel = 0.85;
inline constexpr double BlurMotionFullRel = 0.60;
inline constexpr double BlurMotionMinWeight = 0.20;
inline constexpr double BlurSevereStartRel = 0.55;
inline constexpr double BlurSevereFullRel = 0.35;
inline constexpr double BlurSevereMinWeight = 0.15;

struct Candidate {
  uint32_t image = 0;
  int label = 0, area = 0;
  double x = 0, y = 0;
  bool located = false;
  Eigen::Vector3d place = Eigen::Vector3d::Zero();
  size_t seen = 0, flagged = 0;
  double span = 0;
  double total_seen_span = 0;
  std::string reason;
};

struct MovableCandidate {
  uint32_t image = 0;
  int label = 0, area = 0;
  double x = 0, y = 0;
  bool located = false;
  Eigen::Vector3d place = Eigen::Vector3d::Zero();
  std::vector<Eigen::Vector3d> samples;  // actual LAS surface points near component median depth
  size_t seen_time_sep = 0;
  size_t flagged_time_sep = 0;
  size_t unflagged_unoccluded = 0;
  size_t photo_diff_cells = 0;
  std::string reason;
};

struct SkyComponent {
  int label = 0, area = 0, core_area = 0, core_las = 0;
  bool surface = false;
};

struct SkyImage {
  bool has_raw_sky = false;
  int valid_grid_pixels = 0;
  int open_sky_grid_pixels = 0;
  std::vector<SkyComponent> components;
};

// Compact 1-bit binary mask (1 bit per pixel, 8x smaller than U8 Image).
struct BitMask2D {
  int width = 0, height = 0;
  std::vector<uint8_t> bits;

  bool Empty() const { return bits.empty() || width <= 0 || height <= 0; }
  static BitMask2D Create(int w, int h) {
    BitMask2D out;
    if (w <= 0 || h <= 0)
      return out;
    out.width = w;
    out.height = h;
    out.bits.assign((size_t(w) * size_t(h) + 7u) / 8u, 0);
    return out;
  }
  bool Get(int y, int x) const {
    const size_t idx = size_t(y) * size_t(width) + size_t(x);
    return ((bits[idx >> 3] >> (idx & 7u)) & 1u) != 0;
  }
  void Set(int y, int x) {
    const size_t idx = size_t(y) * size_t(width) + size_t(x);
    bits[idx >> 3] |= uint8_t(1u << (idx & 7u));
  }
  static BitMask2D PackGeU8(ImageView src, uint8_t threshold) {
    if (src.Empty())
      return {};
    if (src.type != PixelType::U8 || src.channels != 1)
      throw std::runtime_error("BitMask2D::PackGeU8 requires 1-channel U8 image");
    BitMask2D out = Create(src.width, src.height);
    const uint8_t* p = src.TypedData<uint8_t>();
    const size_t n = src.Pixels();
    for (size_t i = 0; i < n; ++i)
      if (p[i] >= threshold)
        out.bits[i >> 3] |= uint8_t(1u << (i & 7u));
    return out;
  }
};

// Compact 2-bit per-pixel LAS sky guard (4x smaller than U8 Image; bits: LasGuardValid, LasGuardInterior).
struct LasSkyGuard {
  int width = 0, height = 0;
  std::vector<uint8_t> packed;

  bool Empty() const { return packed.empty() || width <= 0 || height <= 0; }
  static LasSkyGuard Create(int w, int h) {
    LasSkyGuard out;
    if (w <= 0 || h <= 0)
      return out;
    out.width = w;
    out.height = h;
    out.packed.assign((size_t(w) * size_t(h) + 3u) / 4u, 0);
    return out;
  }
  uint8_t At(int y, int x) const {
    const size_t idx = size_t(y) * size_t(width) + size_t(x);
    return uint8_t((packed[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u);
  }
  void Set(int y, int x, uint8_t flags) {
    const size_t idx = size_t(y) * size_t(width) + size_t(x);
    const unsigned shift = unsigned((idx & 3u) * 2u);
    packed[idx >> 2] =
        uint8_t((packed[idx >> 2] & ~(0x03u << shift)) | ((flags & 0x03u) << shift));
  }
  void Or(int y, int x, uint8_t flags) {
    const size_t idx = size_t(y) * size_t(width) + size_t(x);
    packed[idx >> 2] |= uint8_t((flags & 0x03u) << ((idx & 3u) * 2u));
  }
};

struct PhotoView {
  Image diffuse_depth_mm;     // PixelType::U16, 1ch, millimeters on diffuse_grids
  BitMask2D diffuse_bimodal;  // 1-bit per pixel on diffuse_grids, freed during Pass 2.5
  Image diffuse_bgr;          // PixelType::U8, 3ch, unblurred Area BGR, transformed in-place to srgb_cal
  Image diffuse_weight;
  Image srgb_cal;
  uint64_t static_grid_px = 0;
  double weight_sum = 0.0;
  float sharpness_p80 = -1.0f;
  float ang_rate_deg_s = 0.0f;
  float blur_weight = 1.0f;
  bool blur_motion_triggered = false;
  bool blur_severe_triggered = false;
};

struct Context {
  const Scene& scene;
  const Reconstruction& model;
  const ShutterMotion* motion = nullptr;
  const std::function<fs::path(uint32_t)> &source, &destination;
  std::array<Image, 2> domains, full_domains, grid_rim_bands, rig_masks;
  std::array<size_t, 2> rig_selected_frames{0, 0};
  std::array<double, 2> rig_mask_share{0.0, 0.0};
  std::vector<Eigen::Matrix3d> rotations;
  std::vector<Eigen::Vector3d> translations, centers;
  std::vector<double> seconds;
  std::vector<BitMask2D> thumbs;
  std::vector<BitMask2D> movable_thumbs;
  std::vector<BitMask2D> open_sky_thumbs;
  std::vector<LasSkyGuard> las_sky_guard;
  std::vector<std::vector<Candidate>> candidates;
  std::vector<std::vector<MovableCandidate>> movable_candidates;
  std::array<int, 2> full_domain_grid_pixels{0, 0};
  std::vector<SkyImage> skies;
  std::array<PhotometricCamGrid, 2> photo_grids;
  std::array<PhotometricCamGrid, 2> diffuse_grids;
  std::vector<PhotometricViewData> photo_data;
  std::vector<PhotoView> photo_views;
  PhotometricCalibration photo_cal;
  double photo_seconds = 0.0;
  bool keep_sky = true;
  SkyRefineGpuPool* sky_gpu = nullptr;
  NvJpegPool* nvjpeg_pool = nullptr;
  mutable GpuScratchPool gpu_scratch;
};

struct ApplyCounts {
  uint64_t person_unmasked = 0;
  uint64_t movable_masked = 0;
  uint64_t rig_masked = 0;
  uint64_t sky_cleared = 0;
  uint64_t sky_edge_to_sky = 0;
  uint64_t sky_edge_to_static = 0;
  int x0 = INT_MAX, y0 = INT_MAX, x1 = 0, y1 = 0;
};

inline Image EqU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] == v ? 255 : 0;
  return out;
}

inline Image NeqU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] != v ? 255 : 0;
  return out;
}

inline Image GtU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] > v ? 255 : 0;
  return out;
}

inline Image GeU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] >= v ? 255 : 0;
  return out;
}

inline Image GtF32(ImageView a, float v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const float* p = a.TypedData<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] > v ? 255 : 0;
  return out;
}

inline Image LeF32(ImageView a, float v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const float* p = a.TypedData<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] <= v ? 255 : 0;
  return out;
}

inline Image AndU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = (ap[i] & bp[i]);
  return out;
}

inline Image OrU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = (ap[i] | bp[i]);
  return out;
}

inline Image AndNotU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = uint8_t(ap[i] & ~bp[i]);
  return out;
}

inline void SetMaskWhere(Image& dst, ImageView mask, uint8_t val) {
  const uint8_t* mp = mask.TypedData<uint8_t>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    if (mp[i])
      dst.bytes[i] = val;
}

inline void AndMaskInPlace(Image& dst, ImageView mask) {
  const uint8_t* mp = mask.TypedData<uint8_t>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    dst.bytes[i] &= mp[i];
}

inline Image CropLabelEq(const ConnectedComponents& cc, const Rect& roi, int32_t label) {
  Image out = Image::Create(roi.width, roi.height, 1, PixelType::U8, false);
  for (int y = 0; y < roi.height; ++y) {
    const int32_t* row = cc.labels.data() + size_t(roi.y + y) * size_t(cc.width) + size_t(roi.x);
    uint8_t* dp = out.Row<uint8_t>(y);
    for (int x = 0; x < roi.width; ++x)
      dp[x] = row[x] == label ? 255 : 0;
  }
  return out;
}

inline Image LabelEq(const ConnectedComponents& cc, int32_t label) {
  return CropLabelEq(cc, {0, 0, cc.width, cc.height}, label);
}

Image SampleMaskPredicateNearest(ImageView mask, const Image* optional_domain, uint8_t target_val,
                                 bool match_equal, int dst_w, int dst_h);
Image DownsampleMaskPredicateArea(ImageView mask, const Image* optional_domain, uint8_t target_val,
                                  bool match_equal, int dst_w, int dst_h);
std::string ClassifyStaticCandidate(size_t seen, size_t flagged, double flagged_span,
                                    double total_seen_span, double flagged_spread_m);
std::string ClassifyMovableCandidate(size_t seen_time_sep, size_t flagged_time_sep,
                                     size_t unflagged_unoccluded, size_t photo_diff_cells);
struct MovableSurfaceSample {
  int x = 0;  // local offset within component bounding box
  int y = 0;
  double depth_m = 0.0;
};
// Selects up to MovableMaxSurfaceSamples actual LAS surface pixels from the interior core of a
// movable component using a foreground depth band (p25) and 4x4 spatial grid stratification.
std::vector<MovableSurfaceSample> SelectMovableSurfacePixels(const Image& comp_patch,
                                                             const Image& depth_grid,
                                                             const Rect& box);
bool IsMovableViewFlagged(size_t flagged_pts, size_t visible_pts);
bool IsMovableDepthFreeSpace(const Image& depth_mm, int gx, int gy, double d_proj);
int AdaptiveRestoreDilateRadius(int full_w, int full_h, int grid_w, int grid_h);
LasSkyGuard BuildLasSkyGuard(ImageView depth);
uint64_t RescueLasInteriorSky(const LasSkyGuard& las_sky_guard, Image& mask);

void BuildDiffuseDepth(const Image& depth_1024, int dw, int dh, Image& depth_mm_out,
                       BitMask2D& bimodal_out);
void BuildPhotoView(Context& context, uint32_t id, const Image& full_mask,
                    const Image& depth_1024);
void DetectFixedRigOccluders(Context& context, const std::vector<uint32_t>& written);
void DetectPhotometricTransients(Context& context, const std::vector<uint32_t>& written,
                                 int workers);
void RefineOutdoorSkyBoundary(const Context& context, uint32_t id, Image& mask,
                              ApplyCounts& counts);

}  // namespace geosun::static_masks_internal
