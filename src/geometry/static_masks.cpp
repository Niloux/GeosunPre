#include "geometry/static_masks.h"
#include "core/image_ops.h"
#include "geometry/photometric.h"
#include "geometry/supervision.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace geosun {
namespace {
constexpr int MapSize = 1024, MinArea = 16, MinSamples = 12;
// Masks of all images are kept at 1/ThumbScale of the photo to look up what each view masked.
constexpr int ThumbScale = 6;
// A candidate is static when the place it covers is flagged transient in a sizeable share of the
// views that see that place, over a long time: a picture, poster or seated person is flagged in
// every view that really sees it, a walking person only while passing, the operator only where the
// rig is. Visibility is geometric only (no occlusion test: views from the next room count), which
// is why the share of a true picture is about 0.4 and the minimum is low.
constexpr double MinRatio = .2, MinSpan = 40;
constexpr int MinSeen = 8;
// Views see the place from 0.8 m to MaxRange within this share of the lens's valid radius.
constexpr double MaxRange = 12, ValidShare = .8;
// A static candidate this close (fraction of the image width) to one that stays masked stays
// masked: a shadow darkens the floor in every view the same way, so it must follow its person.
constexpr double ShadowReach = .08;
// Operator / rim self-occlusion protection and spatial deduplication for static-person recovery.
constexpr double OperatorRimMinShare = 0.03;
constexpr double JudgeMinSelfDistM = 0.5;
constexpr double JudgeCellSizeM = 0.5;
constexpr double JudgeMinFlaggedSpreadM = 1.5;
// Per-lens fixed rig occluder detection via temporal gradient coherence across moving poses.
constexpr double RigMinMoveDistM = 0.8;
constexpr double RigFallbackMoveDistM = 0.4;
constexpr size_t RigMinFrames = 12;
constexpr size_t RigMaxFrames = 48;
constexpr float RigMinGradCoh = 0.62f;
constexpr float RigMinGradNorm = 0.028f;
constexpr float RigCohEps = 0.03f;
constexpr int RigMinCompArea = 12;
constexpr int RigDilateRadius = 4;
constexpr double RigMaxCompShare = 0.06;
constexpr double RigMaxTotalShare = 0.15;
// Sky verification: erode each 1024-grid sky component so LAS edge spread on trees or roofs does
// not enter thin outdoor gaps, then check whether the interior has dense LAS depth returns.
constexpr int SkyCoreErosion = 2;
constexpr double SkyLasShare = .5, SkyImageMinShare = .005, SkySceneMinImageShare = .05;
constexpr size_t SkySceneMinImages = 8;
constexpr int SkyEdgeGuidedRadius4k = 12;
constexpr double SkyEdgeAlphaThreshold = .35;
constexpr int SkyCanopyPoreMaxArea4k = 2500;
constexpr double SkyCanopyFoliageBorderShare = .65;
// Multi-view photometric calibration and motion-blur frame weighting.
constexpr int PhotoGridSize = 320;
constexpr double PhotoMinDepthM = 0.35, PhotoMaxDepthM = 12.0, PhotoMaxDepthGrad = 0.35;
// Reject coarse diffuse recolor grid cells where Ignore (0) or Sky (128) covers >= 12.5% (32/255).
constexpr int DiffuseNonKeepMaxArea = 32;
// Motion-blur / camera-shake frame attenuation exported to manifest.json (blur_weight).
constexpr int BlurMinEdges = 256;
constexpr int BlurMinImagesPerLens = 8;
constexpr double BlurMinMotionDegS = 25.0;
constexpr double BlurMotionStartRel = 0.85;
constexpr double BlurMotionFullRel = 0.60;
constexpr double BlurMotionMinWeight = 0.20;
constexpr double BlurSevereStartRel = 0.55;
constexpr double BlurSevereFullRel = 0.35;
constexpr double BlurSevereMinWeight = 0.15;

struct Candidate {
  uint32_t image = 0;
  int label = 0, area = 0;
  double x = 0, y = 0;
  bool located = false;
  Eigen::Vector3d place = Eigen::Vector3d::Zero();
  size_t seen = 0, flagged = 0;
  double span = 0;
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
Image EqU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] == v ? 255 : 0;
  return out;
}
Image NeqU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] != v ? 255 : 0;
  return out;
}
Image GtU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] > v ? 255 : 0;
  return out;
}
Image GeU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] >= v ? 255 : 0;
  return out;
}
Image LtU8(ImageView a, uint8_t v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* p = a.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] < v ? 255 : 0;
  return out;
}
Image GtF32(ImageView a, float v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const float* p = a.TypedData<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] > v ? 255 : 0;
  return out;
}
Image LeF32(ImageView a, float v) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const float* p = a.TypedData<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = p[i] <= v ? 255 : 0;
  return out;
}
Image AndU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = (ap[i] & bp[i]);
  return out;
}
Image OrU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = (ap[i] | bp[i]);
  return out;
}
Image AndNotU8(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::U8, false);
  const uint8_t* ap = a.TypedData<uint8_t>();
  const uint8_t* bp = b.TypedData<uint8_t>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    out.bytes[i] = uint8_t(ap[i] & ~bp[i]);
  return out;
}
void SetMaskWhere(Image& dst, ImageView mask, uint8_t val) {
  const uint8_t* mp = mask.TypedData<uint8_t>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    if (mp[i])
      dst.bytes[i] = val;
}
void OrMaskInPlace(Image& dst, ImageView mask) {
  const uint8_t* mp = mask.TypedData<uint8_t>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    dst.bytes[i] |= mp[i];
}
void AndMaskInPlace(Image& dst, ImageView mask) {
  const uint8_t* mp = mask.TypedData<uint8_t>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    dst.bytes[i] &= mp[i];
}
Image CropLabelEq(const ConnectedComponents& cc, const Rect& roi, int32_t label) {
  Image out = Image::Create(roi.width, roi.height, 1, PixelType::U8, false);
  for (int y = 0; y < roi.height; ++y) {
    const int32_t* row = cc.labels.data() + size_t(roi.y + y) * size_t(cc.width) + size_t(roi.x);
    uint8_t* dp = out.Row<uint8_t>(y);
    for (int x = 0; x < roi.width; ++x)
      dp[x] = row[x] == label ? 255 : 0;
  }
  return out;
}
Image LabelEq(const ConnectedComponents& cc, int32_t label) {
  return CropLabelEq(cc, {0, 0, cc.width, cc.height}, label);
}
Image MulF32(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::F32, false);
  const float *ap = a.TypedData<float>(), *bp = b.TypedData<float>();
  float* dp = out.Data<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = ap[i] * bp[i];
  return out;
}
Image SubF32(ImageView a, ImageView b) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::F32, false);
  const float *ap = a.TypedData<float>(), *bp = b.TypedData<float>();
  float* dp = out.Data<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = ap[i] - bp[i];
  return out;
}
Image AddConstF32(ImageView a, float c) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::F32, false);
  const float* ap = a.TypedData<float>();
  float* dp = out.Data<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = ap[i] + c;
  return out;
}
void AddF32InPlace(Image& dst, ImageView src) {
  const float* sp = src.TypedData<float>();
  float* dp = dst.Data<float>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] += sp[i];
}
Image ScaleF32(ImageView a, float s) {
  Image out = Image::Create(a.width, a.height, 1, PixelType::F32, false);
  const float* ap = a.TypedData<float>();
  float* dp = out.Data<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = ap[i] * s;
  return out;
}
Image DivAddEpsF32(ImageView num, ImageView den, float eps) {
  Image out = Image::Create(num.width, num.height, 1, PixelType::F32, false);
  const float *np = num.TypedData<float>(), *dp = den.TypedData<float>();
  float* qp = out.Data<float>();
  const size_t n = num.Pixels();
  for (size_t i = 0; i < n; ++i)
    qp[i] = np[i] / (dp[i] + eps);
  return out;
}
void OrCropInPlace(Image& dst, const Rect& roi, ImageView patch) {
  for (int y = 0; y < roi.height; ++y) {
    uint8_t* dp = dst.Row<uint8_t>(roi.y + y) + roi.x;
    const uint8_t* sp = patch.Row<uint8_t>(y);
    for (int x = 0; x < roi.width; ++x)
      dp[x] |= sp[x];
  }
}
void SetCropMaskWhere(Image& dst, const Rect& roi, ImageView mask, uint8_t val) {
  for (int y = 0; y < roi.height; ++y) {
    uint8_t* dp = dst.Row<uint8_t>(roi.y + y) + roi.x;
    const uint8_t* mp = mask.Row<uint8_t>(y);
    for (int x = 0; x < roi.width; ++x)
      if (mp[x])
        dp[x] = val;
  }
}
struct PhotoView {
  Image diffuse_weight;
  Image srgb_cal;
  Image raw_sky_small;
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
  std::vector<Image> thumbs;  // transient share of each view, 1/ThumbScale
  std::vector<Image> las_interior;  // 1024-grid interior LAS returns for outdoor edge locking
  std::vector<std::vector<Candidate>> candidates;
  std::array<int, 2> full_domain_grid_pixels{0, 0};
  std::vector<SkyImage> skies;
  std::array<PhotometricCamGrid, 2> photo_grids;
  std::vector<PhotometricViewData> photo_data;
  std::vector<PhotoView> photo_views;
  PhotometricCalibration photo_cal;
  double photo_seconds = 0.0;
  bool keep_sky = true;
};
struct Labelled {
  Image mask, transient_map;
  ConnectedComponents cc;
};
void CleanAndDownsampleLasDepth(const Image& depth_1024, int gw, int gh, Image& depth_out_img,
                                Image& smooth_out_img) {
  const int h1024 = depth_1024.height, w1024 = depth_1024.width;
  Image las_inf = Image::Create(w1024, h1024, 1, PixelType::F32, false);
  for (int y = 0; y < h1024; ++y) {
    const float* src = depth_1024.Row<float>(y);
    float* dst = las_inf.Row<float>(y);
    for (int x = 0; x < w1024; ++x) {
      const float d = src[x];
      dst[x] = (std::isfinite(d) && d >= 0.20f && d <= 60.0f) ? d : 1e9f;
    }
  }
  const Image las_min = Erode(las_inf, 5, 5, MorphShape::Rect, BorderMode::Replicate, 1e9);
  Image clean = Image::Create(w1024, h1024, 1, PixelType::F32, true);
  for (int y = 0; y < h1024; ++y) {
    const float* src = las_inf.Row<float>(y);
    const float* mmin = las_min.Row<float>(y);
    float* dst = clean.Row<float>(y);
    for (int x = 0; x < w1024; ++x) {
      const float d = src[x];
      if (d < 1e8f && d <= mmin[x] * 1.08f + 0.08f)
        dst[x] = d;
    }
  }

  Image pooled = Image::Create(gw, gh, 1, PixelType::F32, true);
  Image bimodal = Image::Create(gw, gh, 1, PixelType::U8, true);
  std::vector<float> block_vals;
  for (int gy = 0; gy < gh; ++gy) {
    const int y0 = (gy * h1024) / gh;
    const int y1 = std::max(y0 + 1, ((gy + 1) * h1024) / gh);
    float* dst = pooled.Row<float>(gy);
    uint8_t* bm = bimodal.Row<uint8_t>(gy);
    for (int gx = 0; gx < gw; ++gx) {
      const int x0 = (gx * w1024) / gw;
      const int x1 = std::max(x0 + 1, ((gx + 1) * w1024) / gw);
      block_vals.clear();
      float d_min = 1e9f, d_max = 0.f;
      for (int sy = y0; sy < y1; ++sy) {
        const float* row = clean.Row<float>(sy);
        for (int sx = x0; sx < x1; ++sx) {
          const float v = row[sx];
          if (v > 0.f) {
            block_vals.push_back(v);
            d_min = std::min(d_min, v);
            d_max = std::max(d_max, v);
          }
        }
      }
      if (block_vals.empty())
        continue;
      if (d_max - d_min > std::max(0.30f, 0.15f * d_min))
        bm[gx] = 1;
      const float thresh = d_min * 1.06f + 0.06f;
      double sum = 0.0;
      int cnt = 0;
      for (float v : block_vals) {
        if (v <= thresh) {
          sum += v;
          ++cnt;
        }
      }
      if (cnt > 0)
        dst[gx] = float(sum / double(cnt));
    }
  }

  // Conservative 1-pixel hole fill where >= 5 neighbors agree smoothly.
  Image depth_out = pooled;
  float nbrs[8];
  for (int y = 1; y < gh - 1; ++y) {
    const float* r_prev = pooled.Row<float>(y - 1);
    const float* r_cur = pooled.Row<float>(y);
    const float* r_next = pooled.Row<float>(y + 1);
    float* dst = depth_out.Row<float>(y);
    for (int x = 1; x < gw - 1; ++x) {
      if (r_cur[x] > 0.f)
        continue;
      int cnt = 0;
      float d_min = 1e9f, d_max = 0.f;
      const float vals[8] = {r_prev[x - 1], r_prev[x], r_prev[x + 1], r_cur[x - 1],
                             r_cur[x + 1],  r_next[x - 1], r_next[x], r_next[x + 1]};
      for (float v : vals) {
        if (v > 0.f) {
          nbrs[cnt++] = v;
          d_min = std::min(d_min, v);
          d_max = std::max(d_max, v);
        }
      }
      if (cnt >= 5 && d_max - d_min <= std::max(0.10f, 0.06f * d_min)) {
        std::nth_element(nbrs, nbrs + cnt / 2, nbrs + cnt);
        dst[x] = nbrs[cnt / 2];
      }
    }
  }

  Image gx_mat, gy_mat;
  Sobel3x3F32(depth_out, gx_mat, gy_mat);
  Image smooth_out = Image::Create(gw, gh, 1, PixelType::U8, true);
  for (int y = 1; y < gh - 1; ++y) {
    const float* r_prev = depth_out.Row<float>(y - 1);
    const float* r_cur = depth_out.Row<float>(y);
    const float* r_next = depth_out.Row<float>(y + 1);
    const uint8_t* bm = bimodal.Row<uint8_t>(y);
    const float* gxp = gx_mat.Row<float>(y);
    const float* gyp = gy_mat.Row<float>(y);
    uint8_t* sp = smooth_out.Row<uint8_t>(y);
    for (int x = 1; x < gw - 1; ++x) {
      if (bm[x])
        continue;
      const float d = r_cur[x];
      if (d < float(PhotoMinDepthM) || d > float(PhotoMaxDepthM))
        continue;
      bool all_valid = true;
      float d_min = d, d_max = d;
      const float* rows[3] = {r_prev, r_cur, r_next};
      for (int ry = 0; ry < 3 && all_valid; ++ry) {
        for (int dx = -1; dx <= 1; ++dx) {
          const float v = rows[ry][x + dx];
          if (v <= 0.f) {
            all_valid = false;
            break;
          }
          d_min = std::min(d_min, v);
          d_max = std::max(d_max, v);
        }
      }
      if (!all_valid)
        continue;
      if (d_max - d_min > std::max(0.15f, 0.10f * d))
        continue;
      if (std::hypot(gxp[x], gyp[x]) / std::max(d, 0.2f) < float(PhotoMaxDepthGrad))
        sp[x] = 255;
    }
  }
  depth_out_img = std::move(depth_out);
  smooth_out_img = std::move(smooth_out);
}
void BuildPhotoView(Context& context, uint32_t id, const Image& full_mask,
                    const Image& depth_1024) {
  const uint32_t cid = context.model.images[id].camera;
  const auto& grid = context.photo_grids[cid];
  PhotometricViewData data;
  PhotoView view;
  CleanAndDownsampleLasDepth(depth_1024, grid.width, grid.height, data.depth, data.depth_smooth);

  Image bgr = ReadImage(context.scene.images[id].source, ImageReadMode::ColorQuarter);
  if (bgr.Empty() || bgr.channels != 3 || bgr.width < grid.width || bgr.height < grid.height)
    bgr = ReadImage(context.scene.images[id].source, ImageReadMode::Color);
  if (bgr.Empty() || bgr.channels != 3)
    throw std::runtime_error("Invalid photo channels for photometric mask: " +
                             context.scene.images[id].name);

  const Image& full_domain = context.full_domains[cid];
  const Image static_full = AndU8(EqU8(full_mask, 255), full_domain);
  if (bgr.height >= 8 && bgr.width >= 8) {
    const Image gray_bgr = BgrToGray(bgr);
    const Image static_sharp = Resize(static_full, bgr.width, bgr.height, ResizeMode::Nearest);
    Image gray_f = Image::Create(bgr.width, bgr.height, 1, PixelType::F32, false);
    float* gp = gray_f.Data<float>();
    for (size_t i = 0; i < gray_bgr.Pixels(); ++i)
      gp[i] = float(gray_bgr.bytes[i]) * (1.0f / 255.0f);
    std::vector<float> ratios;
    ratios.reserve(size_t((bgr.height / 2) * (bgr.width / 2)) / 8);
    for (int y = 3; y < bgr.height - 3; y += 2) {
      const float* r_m3 = gray_f.Row<float>(y - 3);
      const float* r_m1 = gray_f.Row<float>(y - 1);
      const float* row = gray_f.Row<float>(y);
      const float* r_p1 = gray_f.Row<float>(y + 1);
      const float* r_p3 = gray_f.Row<float>(y + 3);
      const uint8_t* sp = static_sharp.Row<uint8_t>(y);
      for (int x = 3; x < bgr.width - 3; x += 2) {
        if (!sp[x] || row[x] >= 0.92f)
          continue;
        const float cgrad =
            std::max(std::abs(row[x + 3] - row[x - 3]), std::abs(r_p3[x] - r_m3[x]));
        if (cgrad <= 0.12f)
          continue;
        const float fgrad =
            std::max(std::abs(row[x + 1] - row[x - 1]), std::abs(r_p1[x] - r_m1[x]));
        ratios.push_back(fgrad / (cgrad + 1e-4f));
      }
    }
    if (ratios.size() >= size_t(BlurMinEdges)) {
      const size_t q80 =
          std::min(ratios.size() - 1, size_t(std::floor(0.80 * double(ratios.size() - 1))));
      std::nth_element(ratios.begin(), ratios.begin() + std::ptrdiff_t(q80), ratios.end());
      view.sharpness_p80 = ratios[q80];
    }
  }

  const Image small_bgr = Resize(bgr, grid.width, grid.height, ResizeMode::Area);
  data.max_srgb = Image::Create(grid.width, grid.height, 1, PixelType::F32, false);
  Image rgb_f = Image::Create(grid.width, grid.height, 3, PixelType::F32, false);
  for (int y = 0; y < grid.height; ++y) {
    const uint8_t* sp = small_bgr.Row<uint8_t>(y);
    float* mp = data.max_srgb.Row<float>(y);
    float* fp = rgb_f.Row<float>(y);
    for (int x = 0; x < grid.width; ++x) {
      const uint8_t b = sp[3 * x], g = sp[3 * x + 1], r = sp[3 * x + 2];
      mp[x] = float(std::max({b, g, r})) / 255.0f;
      fp[3 * x] = float(b) / 255.0f;
      fp[3 * x + 1] = float(g) / 255.0f;
      fp[3 * x + 2] = float(r) / 255.0f;
    }
  }
  rgb_f = GaussianBlurF32(rgb_f, 3, 3, 0.7);

  data.lum_srgb = Image::Create(grid.width, grid.height, 1, PixelType::F32, false);
  data.rgb_lin = Image::Create(grid.width, grid.height, 3, PixelType::F32, false);
  for (int y = 0; y < grid.height; ++y) {
    const float* sp = rgb_f.Row<float>(y);
    float* ps = data.lum_srgb.Row<float>(y);
    float* rl = data.rgb_lin.Row<float>(y);
    for (int x = 0; x < grid.width; ++x) {
      const float b = std::clamp(sp[3 * x], 0.f, 1.f);
      const float g = std::clamp(sp[3 * x + 1], 0.f, 1.f);
      const float r = std::clamp(sp[3 * x + 2], 0.f, 1.f);
      const float bl = SrgbToLin(b), gl = SrgbToLin(g), rl_v = SrgbToLin(r);
      ps[x] = 0.114f * b + 0.587f * g + 0.299f * r;
      rl[3 * x] = rl_v;
      rl[3 * x + 1] = gl;
      rl[3 * x + 2] = bl;  // RGB order
    }
  }
  Image gx, gy;
  Sobel3x3F32(data.lum_srgb, gx, gy);
  data.grad_srgb = MagnitudeF32(gx, gy);

  const Image& grid_domain = grid.domain;
  const Image static_resized = Resize(static_full, grid.width, grid.height, ResizeMode::Area);
  data.static_mask = AndU8(GeU8(static_resized, 252), grid_domain);
  const Image sky_resized = Resize(AndU8(EqU8(full_mask, 128), full_domain), grid.width,
                                   grid.height, ResizeMode::Area);
  view.raw_sky_small = AndU8(GeU8(sky_resized, 128), grid_domain);

  context.photo_data[id] = std::move(data);
  context.photo_views[id] = std::move(view);
}
// Transient components of an image's mask, on the given grid.
Labelled Label(const Context& context, uint32_t id, Point2i grid) {
  const auto& name = context.scene.images[id].name;
  const auto& camera = context.model.cameras[context.model.images[id].camera];
  Labelled out;
  out.mask = ReadImage(context.source(id), ImageReadMode::Gray);
  if (out.mask.width != camera.width || out.mask.height != camera.height)
    throw std::runtime_error("Mask size differs from its camera: " + name);
  const Image& domain = context.domains[context.model.images[id].camera];
  out.transient_map = Resize(AndU8(EqU8(out.mask, 0), domain), grid.x, grid.y, ResizeMode::Nearest);
  out.cc = ConnectedComponentsWithStats(out.transient_map, 8);
  return out;
}
// Pass 1, per image: where each transient candidate is in the world (median LAS point of it).
void Collect(Context& context, uint32_t id, const Image& depth) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto labelled = Label(context, id, {depth.width, depth.height});
  BuildPhotoView(context, id, labelled.mask, depth);
  const double scale_x = double(camera.width) / depth.width, scale_y = double(camera.height) / depth.height;
  const Image& domain = context.domains[model.images[id].camera];
  const Image transient =
      Resize(AndU8(EqU8(labelled.mask, 0), domain), camera.width / ThumbScale,
             camera.height / ThumbScale, ResizeMode::Area);
  context.thumbs[id] = GeU8(transient, 80);
  std::vector<Candidate> found;
  for (int k = 1; k < labelled.cc.count; ++k) {
    const auto& st = labelled.cc.stats[size_t(k)];
    Candidate c;
    c.image = id;
    c.label = k;
    c.area = st.area;
    if (c.area < MinArea)
      continue;
    c.x = st.cx;
    c.y = st.cy;
    const Rect box{st.left, st.top, st.width, st.height};
    const uint32_t cid = model.images[id].camera;
    if (context.grid_rim_bands[cid].width != labelled.cc.width ||
        context.grid_rim_bands[cid].height != labelled.cc.height)
      throw std::runtime_error("Static masks rim band size differs from label grid");
    const Image comp_patch = CropLabelEq(labelled.cc, box, k);
    if (double(c.area) >= OperatorRimMinShare * double(context.full_domain_grid_pixels[cid])) {
      const Image rim_patch = Crop(context.grid_rim_bands[cid], box);
      if (CountNonZero(AndU8(comp_patch, rim_patch)) > 0) {
        c.reason = "operator_rim";
        found.push_back(std::move(c));
        continue;
      }
    }
    const auto pixels = FindNonZero(comp_patch);
    std::array<std::vector<double>, 3> coordinates;
    for (const auto& p : pixels) {
      const double d = depth.At<float>(p.y + box.y, p.x + box.x);
      if (d <= 0)
        continue;
      const Eigen::Vector2d pixel{(p.x + box.x + .5) * scale_x, (p.y + box.y + .5) * scale_y};
      const auto ray = camera.Ray(pixel);
      const Eigen::Vector3d moved = ray * d;
      const Eigen::Vector3d cam_point =
          context.motion ? context.motion->Reference(
                               id, model.images[id].camera,
                               context.motion->Fraction(camera, pixel), moved)
                         : moved;
      const Eigen::Vector3d world =
          context.rotations[id].transpose() * (cam_point - context.translations[id]);
      for (int a = 0; a < 3; ++a)
        coordinates[a].push_back(world[a]);
    }
    if (coordinates[0].size() < size_t(MinSamples) || coordinates[0].size() < pixels.size() * 3 / 10) {
      c.reason = "no_las";
    } else {
      for (int a = 0; a < 3; ++a) {
        auto& values = coordinates[a];
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        c.place[a] = values[values.size() / 2];
      }
      c.located = true;
    }
    found.push_back(std::move(c));
  }
  context.candidates[id] = std::move(found);
  const Image raw_sky = EqU8(labelled.mask, 128);
  if (CountNonZero(raw_sky) > 0) {
    SkyImage sky_info;
    sky_info.has_raw_sky = true;
    sky_info.valid_grid_pixels = context.full_domain_grid_pixels[model.images[id].camera];
    const Image sky_down = Resize(raw_sky, depth.width, depth.height, ResizeMode::Area);
    const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
    const int k_sky = 2 * SkyCoreErosion + 1;
    const Image valid_las = GtF32(depth, 0.f);
    context.las_interior[id] =
        Erode(valid_las, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    for (int k = 1; k < sky_cc.count; ++k) {
      const auto& st = sky_cc.stats[size_t(k)];
      SkyComponent comp;
      comp.label = k;
      comp.area = st.area;
      const Rect box{st.left, st.top, st.width, st.height};
      if (comp.area >= MinArea && box.width > 2 * SkyCoreErosion &&
          box.height > 2 * SkyCoreErosion) {
        const Image patch = CropLabelEq(sky_cc, box, k);
        const Image core =
            Erode(patch, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
        comp.core_area = int(CountNonZero(core));
        if (comp.core_area >= MinArea) {
          const auto core_pixels = FindNonZero(core);
          for (const auto& p : core_pixels)
            if (depth.At<float>(p.y + box.y, p.x + box.x) > 0.f)
              ++comp.core_las;
          if (comp.core_las >= MinSamples &&
              double(comp.core_las) >= SkyLasShare * double(comp.core_area))
            comp.surface = true;
        }
      }
      if (!comp.surface)
        sky_info.open_sky_grid_pixels += comp.area;
      sky_info.components.push_back(comp);
    }
    context.skies[id] = std::move(sky_info);
  }
}
// Pass 2: how many spatially distinct 0.5 m viewpoint cells that see a candidate's place flagged it.
void Judge(Context& context, Candidate& c) {
  const auto& model = context.model;
  struct CellStat {
    int total = 0;
    int flagged = 0;
    double min_t = 1e30;
    double max_t = -1e30;
    Eigen::Vector3d flagged_pos_sum = Eigen::Vector3d::Zero();
  };
  std::map<std::tuple<int, int, int>, CellStat> cells;
  for (uint32_t b = 0; b < model.images.size(); ++b) {
    if (b == c.image || !model.images[b].registered)
      continue;
    if ((context.centers[b] - context.centers[c.image]).norm() < JudgeMinSelfDistM)
      continue;
    const Eigen::Vector3d seen = context.rotations[b] * c.place + context.translations[b];
    const auto& other = model.cameras[model.images[b].camera];
    if (seen.z() <= .3 || seen.norm() < .8 || seen.norm() > MaxRange)
      continue;
    const auto pixel = other.Project(seen);
    const double dx = (pixel.x() - other.params[2]) / other.params[0],
                 dy = (pixel.y() - other.params[3]) / other.params[1];
    if (dx * dx + dy * dy > std::pow(other.Radius(), 2) * ValidShare * ValidShare || pixel.x() < 0 ||
        pixel.y() < 0 || pixel.x() >= other.width || pixel.y() >= other.height)
      continue;
    const Image& thumb = context.thumbs[b];
    const int tx = int(pixel.x() / ThumbScale), ty = int(pixel.y() / ThumbScale);
    bool flagged = false;
    for (int y = std::max(0, ty - 1); y <= std::min(thumb.height - 1, ty + 1) && !flagged; ++y)
      for (int x = std::max(0, tx - 1); x <= std::min(thumb.width - 1, tx + 1); ++x)
        if (thumb.At<uint8_t>(y, x)) {
          flagged = true;
          break;
        }
    const Eigen::Vector3d& cam_pos = context.centers[b];
    const std::tuple<int, int, int> cell_key{int(std::floor(cam_pos.x() / JudgeCellSizeM)),
                                             int(std::floor(cam_pos.y() / JudgeCellSizeM)),
                                             int(std::floor(cam_pos.z() / JudgeCellSizeM))};
    auto& stat = cells[cell_key];
    ++stat.total;
    if (flagged) {
      ++stat.flagged;
      stat.min_t = std::min(stat.min_t, context.seconds[b]);
      stat.max_t = std::max(stat.max_t, context.seconds[b]);
      stat.flagged_pos_sum += cam_pos;
    }
  }
  c.seen = cells.size();
  double first = context.seconds[c.image], last = first;
  Eigen::Vector3d bb_min(1e30, 1e30, 1e30), bb_max(-1e30, -1e30, -1e30);
  for (const auto& [key, stat] : cells) {
    (void)key;
    if (stat.flagged > 0 && 2 * stat.flagged >= stat.total) {
      ++c.flagged;
      first = std::min(first, stat.min_t);
      last = std::max(last, stat.max_t);
      const Eigen::Vector3d mean_p = stat.flagged_pos_sum / double(stat.flagged);
      bb_min = bb_min.cwiseMin(mean_p);
      bb_max = bb_max.cwiseMax(mean_p);
    }
  }
  const double flagged_spread_m = c.flagged >= 2 ? (bb_max - bb_min).norm() : 0.0;
  c.span = last - first;
  if (c.seen < size_t(MinSeen))
    c.reason = "few_views";
  else if (double(c.flagged) / double(c.seen) >= MinRatio && c.span >= MinSpan &&
           flagged_spread_m >= JudgeMinFlaggedSpreadM)
    c.reason = "static";
  else
    c.reason = "dynamic";
}
struct ApplyCounts {
  uint64_t person_unmasked = 0;
  uint64_t rig_masked = 0;
  uint64_t sky_cleared = 0;
  uint64_t sky_edge_to_sky = 0;
  uint64_t sky_edge_to_static = 0;
  int x0 = INT_MAX, y0 = INT_MAX, x1 = 0, y1 = 0;
};

class BoundedTaskPool {
 public:
  BoundedTaskPool(int workers, size_t max_pending)
      : max_pending_(std::max<size_t>(1, max_pending)) {
    const int n = std::max(1, workers);
    threads_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      threads_.emplace_back([this] { WorkerLoop(); });
  }
  ~BoundedTaskPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  template <class Fn>
  void Enqueue(Fn&& fn) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_space_.wait(lock, [&] { return pending_ < max_pending_ || err_ != nullptr; });
    if (err_)
      std::rethrow_exception(err_);
    queue_.emplace_back(std::forward<Fn>(fn));
    ++pending_;
    lock.unlock();
    cv_work_.notify_one();
  }
  void Wait() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [&] { return pending_ == 0; });
    if (err_) {
      auto ex = err_;
      err_ = nullptr;
      std::rethrow_exception(ex);
    }
  }

 private:
  void WorkerLoop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty())
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        task();
      } catch (...) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!err_)
          err_ = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        --pending_;
      }
      cv_space_.notify_all();
      cv_done_.notify_all();
    }
  }
  size_t max_pending_;
  std::mutex mu_;
  std::condition_variable cv_work_, cv_space_, cv_done_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::thread> threads_;
  size_t pending_ = 0;
  bool stopping_ = false;
  std::exception_ptr err_;
};

const std::array<float, 256>& ByteToFloatLut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i)
      t[size_t(i)] = float(double(i) / 255.0);
    return t;
  }();
  return lut;
}

struct AxisSample {
  int i0 = 0, i1 = 0;
  float f = 0.f;
};

std::vector<AxisSample> BuildResizeAxis(int src_len, int dst_len) {
  std::vector<AxisSample> out(static_cast<size_t>(dst_len));
  const float scale = float(src_len) / float(dst_len);
  const float max_pos = float(std::max(0, src_len - 1));
  for (int i = 0; i < dst_len; ++i) {
    const float u = std::clamp((float(i) + 0.5f) * scale - 0.5f, 0.f, max_pos);
    const int i0 = int(std::floor(u));
    const int i1 = std::min(i0 + 1, src_len - 1);
    out[size_t(i)] = {i0, i1, u - float(i0)};
  }
  return out;
}

inline float SampleGrid(ImageView src, const AxisSample& ys, const AxisSample& xs) {
  const float* r0 = src.Row<float>(ys.i0);
  const float* r1 = src.Row<float>(ys.i1);
  const float a = r0[xs.i0] + xs.f * (r0[xs.i1] - r0[xs.i0]);
  const float b = r1[xs.i0] + xs.f * (r1[xs.i1] - r1[xs.i0]);
  return a + ys.f * (b - a);
}

// Smooth local per-channel mean and variance over seed_mask != 0 using 4x block accumulation
// (exact squared-sum accumulation before smoothing avoids downsampling variance bias), blending
// to global seed statistics where local seed support falls below 64 pixels. Returns 1/4-res grids.
void LocalColorStats(ImageView bgr_roi, ImageView seed_mask, int box_size, float min_var,
                     std::array<Image, 3>& mean_ds, std::array<Image, 3>& var_ds) {
  const int rows = seed_mask.height, cols = seed_mask.width;
  constexpr int ds = 4;
  const int rows_ds = (rows + ds - 1) / ds, cols_ds = (cols + ds - 1) / ds;
  const auto& lut = ByteToFloatLut();
  Image ds_w = Image::Create(cols_ds, rows_ds, 1, PixelType::F64, true);
  std::array<Image, 3> ds_c, ds_c2;
  for (int c = 0; c < 3; ++c) {
    ds_c[c] = Image::Create(cols_ds, rows_ds, 1, PixelType::F64, true);
    ds_c2[c] = Image::Create(cols_ds, rows_ds, 1, PixelType::F64, true);
  }
  std::array<double, 3> g_sum{}, g_sum2{};
  size_t g_count = 0;
  for (int y = 0; y < rows; ++y) {
    const int by = y / ds;
    const uint8_t* m = seed_mask.Row<uint8_t>(y);
    const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(y);
    double* wp = ds_w.Row<double>(by);
    double *c0p = ds_c[0].Row<double>(by), *c1p = ds_c[1].Row<double>(by),
           *c2p = ds_c[2].Row<double>(by);
    double *s0p = ds_c2[0].Row<double>(by), *s1p = ds_c2[1].Row<double>(by),
           *s2p = ds_c2[2].Row<double>(by);
    for (int x = 0; x < cols; ++x)
      if (m[x]) {
        const uint8_t* px = bgr_p + 3 * x;
        const double v0 = lut[px[0]], v1 = lut[px[1]], v2 = lut[px[2]];
        g_sum[0] += v0;
        g_sum[1] += v1;
        g_sum[2] += v2;
        g_sum2[0] += v0 * v0;
        g_sum2[1] += v1 * v1;
        g_sum2[2] += v2 * v2;
        ++g_count;
        const int bx = x / ds;
        wp[bx] += 1.0;
        c0p[bx] += v0;
        c1p[bx] += v1;
        c2p[bx] += v2;
        s0p[bx] += v0 * v0;
        s1p[bx] += v1 * v1;
        s2p[bx] += v2 * v2;
      }
  }
  std::array<float, 3> g_mean{.5f, .5f, .5f}, g_var{.25f, .25f, .25f};
  if (g_count > 0) {
    for (int c = 0; c < 3; ++c) {
      const double m = g_sum[c] / double(g_count);
      g_mean[c] = float(m);
      g_var[c] = std::max(min_var, float(g_sum2[c] / double(g_count) - m * m));
    }
  }
  const int box_ds = std::max(3, ((box_size + ds / 2) / ds) | 1);
  const Image sw = BoxFilterF64(ds_w, box_ds, box_ds, false, BorderMode::Reflect101);
  for (int c = 0; c < 3; ++c) {
    const Image sm = BoxFilterF64(ds_c[c], box_ds, box_ds, false, BorderMode::Reflect101);
    const Image sm2 = BoxFilterF64(ds_c2[c], box_ds, box_ds, false, BorderMode::Reflect101);
    mean_ds[c] = Image::Create(cols_ds, rows_ds, 1, PixelType::F32, false);
    var_ds[c] = Image::Create(cols_ds, rows_ds, 1, PixelType::F32, false);
    for (int by = 0; by < rows_ds; ++by) {
      const double* swp = sw.Row<double>(by);
      const double* smp = sm.Row<double>(by);
      const double* sm2p = sm2.Row<double>(by);
      float* mo = mean_ds[c].Row<float>(by);
      float* vo = var_ds[c].Row<float>(by);
      for (int bx = 0; bx < cols_ds; ++bx) {
        const double cnt = swp[bx];
        if (cnt >= 64.0) {
          const double m = smp[bx] / cnt;
          mo[bx] = float(m);
          vo[bx] = std::max(min_var, float(sm2p[bx] / cnt - m * m));
        } else if (cnt > 1.0) {
          const double m_loc = smp[bx] / cnt;
          const float v_loc = std::max(min_var, float(sm2p[bx] / cnt - m_loc * m_loc));
          const float blend = float(cnt / 64.0);
          mo[bx] = blend * float(m_loc) + (1.f - blend) * g_mean[c];
          vo[bx] = std::max(min_var, blend * v_loc + (1.f - blend) * g_var[c]);
        } else {
          mo[bx] = g_mean[c];
          vo[bx] = g_var[c];
        }
      }
    }
  }
}
void GuidedFilterCoefficients(const std::array<Image, 3>& ch, ImageView p, int radius, float eps,
                              std::array<Image, 3>& ma, Image& mb) {
  const int ks = 2 * radius + 1;
  auto box = [&](ImageView m) { return BoxFilterF32(m, ks, ks, true, BorderMode::Reflect101); };
  std::array<Image, 3> mean_i, cov_ip;
  const Image mean_p = box(p);
  for (int c = 0; c < 3; ++c) {
    mean_i[c] = box(ch[c]);
    cov_ip[c] = SubF32(box(MulF32(ch[c], p)), MulF32(mean_i[c], mean_p));
  }
  const Image v00 = AddConstF32(SubF32(box(MulF32(ch[0], ch[0])), MulF32(mean_i[0], mean_i[0])), eps);
  const Image v01 = SubF32(box(MulF32(ch[0], ch[1])), MulF32(mean_i[0], mean_i[1]));
  const Image v02 = SubF32(box(MulF32(ch[0], ch[2])), MulF32(mean_i[0], mean_i[2]));
  const Image v11 = AddConstF32(SubF32(box(MulF32(ch[1], ch[1])), MulF32(mean_i[1], mean_i[1])), eps);
  const Image v12 = SubF32(box(MulF32(ch[1], ch[2])), MulF32(mean_i[1], mean_i[2]));
  const Image v22 = AddConstF32(SubF32(box(MulF32(ch[2], ch[2])), MulF32(mean_i[2], mean_i[2])), eps);
  const int rows = p.height, cols = p.width;
  std::array<Image, 3> a;
  for (int c = 0; c < 3; ++c)
    a[c] = Image::Create(cols, rows, 1, PixelType::F32, false);
  Image b = Image::Create(cols, rows, 1, PixelType::F32, false);
  for (int y = 0; y < rows; ++y) {
    const float *r00 = v00.Row<float>(y), *r01 = v01.Row<float>(y), *r02 = v02.Row<float>(y),
                *r11 = v11.Row<float>(y), *r12 = v12.Row<float>(y), *r22 = v22.Row<float>(y);
    const float *c0 = cov_ip[0].Row<float>(y), *c1 = cov_ip[1].Row<float>(y),
                *c2 = cov_ip[2].Row<float>(y), *mp = mean_p.Row<float>(y);
    const float *m0 = mean_i[0].Row<float>(y), *m1 = mean_i[1].Row<float>(y),
                *m2 = mean_i[2].Row<float>(y);
    float *a0p = a[0].Row<float>(y), *a1p = a[1].Row<float>(y), *a2p = a[2].Row<float>(y),
          *bp = b.Row<float>(y);
    for (int x = 0; x < cols; ++x) {
      const double d00 = r00[x], d01 = r01[x], d02 = r02[x], d11 = r11[x], d12 = r12[x],
                   d22 = r22[x];
      const double adj00 = d11 * d22 - d12 * d12;
      const double adj01 = d02 * d12 - d01 * d22;
      const double adj02 = d01 * d12 - d02 * d11;
      const double adj11 = d00 * d22 - d02 * d02;
      const double adj12 = d02 * d01 - d00 * d12;
      const double adj22 = d00 * d11 - d01 * d01;
      const double det = d00 * adj00 + d01 * adj01 + d02 * adj02;
      const double inv = det > 1e-12 ? 1.0 / det : 0.0;
      const double k0 = c0[x], k1 = c1[x], k2 = c2[x];
      const double av0 = (adj00 * k0 + adj01 * k1 + adj02 * k2) * inv;
      const double av1 = (adj01 * k0 + adj11 * k1 + adj12 * k2) * inv;
      const double av2 = (adj02 * k0 + adj12 * k1 + adj22 * k2) * inv;
      a0p[x] = float(av0);
      a1p[x] = float(av1);
      a2p[x] = float(av2);
      bp[x] = float(double(mp[x]) - av0 * m0[x] - av1 * m1[x] - av2 * m2[x]);
    }
  }
  ma = {box(a[0]), box(a[1]), box(a[2])};
  mb = box(b);
}
// 3-channel Fast Guided Filter: solves linear model coefficients at 2x downsample when radius >= 6,
// then evaluates at full resolution strictly inside the boundary band.
Image GuidedFilterColor(ImageView bgr_roi, ImageView p, ImageView band, int radius, float eps) {
  const int rows = p.height, cols = p.width;
  const auto& lut = ByteToFloatLut();
  Image q = Image::Create(cols, rows, 1, PixelType::F32, true);
  if (radius >= 6 && cols >= 64 && rows >= 64) {
    const int sub_w = cols / 2, sub_h = rows / 2;
    const int r_sub = std::max(2, (radius + 1) / 2);
    std::array<Image, 3> ch_sub;
    for (int c = 0; c < 3; ++c)
      ch_sub[c] = Image::Create(sub_w, sub_h, 1, PixelType::F32, false);
    if (cols % 2 == 0 && rows % 2 == 0) {
      for (int sy = 0; sy < sub_h; ++sy) {
        const uint8_t* r0 = bgr_roi.Row<uint8_t>(2 * sy);
        const uint8_t* r1 = bgr_roi.Row<uint8_t>(2 * sy + 1);
        float *o0 = ch_sub[0].Row<float>(sy), *o1 = ch_sub[1].Row<float>(sy),
              *o2 = ch_sub[2].Row<float>(sy);
        for (int sx = 0; sx < sub_w; ++sx) {
          const uint8_t* a = r0 + 6 * sx;
          const uint8_t* b = r0 + 6 * sx + 3;
          const uint8_t* c = r1 + 6 * sx;
          const uint8_t* d = r1 + 6 * sx + 3;
          o0[sx] = 0.25f * (lut[a[0]] + lut[b[0]] + lut[c[0]] + lut[d[0]]);
          o1[sx] = 0.25f * (lut[a[1]] + lut[b[1]] + lut[c[1]] + lut[d[1]]);
          o2[sx] = 0.25f * (lut[a[2]] + lut[b[2]] + lut[c[2]] + lut[d[2]]);
        }
      }
    } else {
      const Image bgr_sub = Resize(bgr_roi, sub_w, sub_h, ResizeMode::Area);
      for (int sy = 0; sy < sub_h; ++sy) {
        const uint8_t* sp = bgr_sub.Row<uint8_t>(sy);
        float *o0 = ch_sub[0].Row<float>(sy), *o1 = ch_sub[1].Row<float>(sy),
              *o2 = ch_sub[2].Row<float>(sy);
        for (int sx = 0; sx < sub_w; ++sx) {
          o0[sx] = lut[sp[3 * sx]];
          o1[sx] = lut[sp[3 * sx + 1]];
          o2[sx] = lut[sp[3 * sx + 2]];
        }
      }
    }
    const Image p_sub = Resize(p, sub_w, sub_h, ResizeMode::Area);
    std::array<Image, 3> ma_sub;
    Image mb_sub;
    GuidedFilterCoefficients(ch_sub, p_sub, r_sub, eps, ma_sub, mb_sub);
    const auto x_axes = BuildResizeAxis(sub_w, cols);
    const auto y_axes = BuildResizeAxis(sub_h, rows);
    for (int y = 0; y < rows; ++y) {
      const uint8_t* bp = band.Row<uint8_t>(y);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(y);
      const AxisSample& ys = y_axes[size_t(y)];
      const float* a0r0 = ma_sub[0].Row<float>(ys.i0);
      const float* a0r1 = ma_sub[0].Row<float>(ys.i1);
      const float* a1r0 = ma_sub[1].Row<float>(ys.i0);
      const float* a1r1 = ma_sub[1].Row<float>(ys.i1);
      const float* a2r0 = ma_sub[2].Row<float>(ys.i0);
      const float* a2r1 = ma_sub[2].Row<float>(ys.i1);
      const float* br0 = mb_sub.Row<float>(ys.i0);
      const float* br1 = mb_sub.Row<float>(ys.i1);
      float* qo = q.Row<float>(y);
      for (int x = 0; x < cols; ++x) {
        if (!bp[x])
          continue;
        const AxisSample& xs = x_axes[size_t(x)];
        auto sample_row = [&](const float* r0, const float* r1) {
          const float v0 = r0[xs.i0] + xs.f * (r0[xs.i1] - r0[xs.i0]);
          const float v1 = r1[xs.i0] + xs.f * (r1[xs.i1] - r1[xs.i0]);
          return v0 + ys.f * (v1 - v0);
        };
        const uint8_t* px = bgr_p + 3 * x;
        const float val = sample_row(a0r0, a0r1) * lut[px[0]] +
                          sample_row(a1r0, a1r1) * lut[px[1]] +
                          sample_row(a2r0, a2r1) * lut[px[2]] + sample_row(br0, br1);
        qo[x] = std::clamp(val, 0.f, 1.f);
      }
    }
    return q;
  }
  std::array<Image, 3> ch, ma;
  for (int c = 0; c < 3; ++c)
    ch[c] = Image::Create(cols, rows, 1, PixelType::F32, false);
  for (int y = 0; y < rows; ++y) {
    const uint8_t* sp = bgr_roi.Row<uint8_t>(y);
    float *c0 = ch[0].Row<float>(y), *c1 = ch[1].Row<float>(y), *c2 = ch[2].Row<float>(y);
    for (int x = 0; x < cols; ++x) {
      c0[x] = lut[sp[3 * x]];
      c1[x] = lut[sp[3 * x + 1]];
      c2[x] = lut[sp[3 * x + 2]];
    }
  }
  Image mb;
  GuidedFilterCoefficients(ch, p, radius, eps, ma, mb);
  for (int y = 0; y < rows; ++y) {
    const uint8_t* bp = band.Row<uint8_t>(y);
    const float *p0 = ma[0].Row<float>(y), *p1 = ma[1].Row<float>(y), *p2 = ma[2].Row<float>(y),
                *pb = mb.Row<float>(y);
    const float *i0 = ch[0].Row<float>(y), *i1 = ch[1].Row<float>(y), *i2 = ch[2].Row<float>(y);
    float* qo = q.Row<float>(y);
    for (int x = 0; x < cols; ++x)
      if (bp[x])
        qo[x] = std::clamp(p0[x] * i0[x] + p1[x] * i1[x] + p2[x] * i2[x] + pb[x], 0.f, 1.f);
  }
  return q;
}
// Refines coarse SAM3 128/255 sky edges using the full-resolution photo, locking interior LAS
// returns as foreground and clearing small sunlit sky pores trapped inside dark tree canopies.
void RefineOutdoorSkyBoundary(const Context& context, uint32_t id, Image& mask,
                              ApplyCounts& counts) {
  const uint32_t cam_idx = context.model.images[id].camera;
  const auto& camera = context.model.cameras[cam_idx];
  const Image sky = EqU8(mask, 128);
  const Rect sky_box = BoundingRect(sky);
  if (sky_box.Empty())
    return;
  const double scale = std::clamp(std::max(camera.width, camera.height) / 4000.0, .5, 2.0);
  const int r_in = std::max(6, int(std::lround(18.0 * scale)));
  const int r_out = std::max(10, int(std::lround(28.0 * scale)));
  const int r_fg = std::max(16, int(std::lround(44.0 * scale)));
  const int r_gf = std::max(4, int(std::lround(SkyEdgeGuidedRadius4k * scale)));
  const int r_canopy = std::max(24, int(std::lround(120.0 * scale)));
  const int r_stat = std::max(32, int(std::lround(128.0 * scale)));
  const int max_pore_area = std::max(16, int(std::lround(SkyCanopyPoreMaxArea4k * scale * scale)));
  const int pad = r_canopy + r_gf + 4;
  const int x0 = std::max(0, sky_box.x - pad), y0 = std::max(0, sky_box.y - pad);
  const int x1 = std::min(camera.width, sky_box.x + sky_box.width + pad);
  const int y1 = std::min(camera.height, sky_box.y + sky_box.height + pad);
  const Rect roi{x0, y0, x1 - x0, y1 - y0};
  const Image sky_roi = Crop(sky, roi);
  const Image sky_padded = CopyMakeBorder(sky_roi, 1, 1, 1, 1, BorderMode::Constant, 0.0);
  const Image dist_in = DistanceTransformL2(sky_padded);
  const Image sky_core = GtF32(Crop(dist_in, {1, 1, roi.width, roi.height}), float(r_in));
  if (CountNonZero(sky_core) < 64)
    return;
  const Image bgr = ReadImage(context.scene.images[id].source, ImageReadMode::Color);
  if (bgr.width != camera.width || bgr.height != camera.height || bgr.channels != 3)
    throw std::runtime_error("Photo size differs from its camera: " + context.scene.images[id].name);
  Image las_lock = Image::Create(roi.width, roi.height, 1, PixelType::U8, true);
  if (!context.las_interior[id].Empty()) {
    const Image las_full =
        Resize(context.las_interior[id], camera.width, camera.height, ResizeMode::Nearest);
    las_lock = Crop(las_full, roi);
  }
  Image mask_roi = Crop(mask, roi);
  const Image dom_roi = Crop(context.full_domains[cam_idx], roi);
  const Image editable = AndU8(AndU8(NeqU8(dom_roi, 0), NeqU8(mask_roi, 0)), EqU8(las_lock, 0));
  const Image dist_out = DistanceTransformL2(EqU8(sky_roi, 0));
  const Image sky_outer = LeF32(dist_out, float(r_out));
  const Image sky_fg_shell = LeF32(dist_out, float(r_fg));
  const Image sky_canopy = LeF32(dist_out, float(r_canopy));
  const Image mask_eq_255 = EqU8(mask_roi, 255);
  Image fg_seed = OrU8(AndU8(AndNotU8(sky_fg_shell, sky_outer), mask_eq_255),
                       AndU8(AndU8(sky_outer, mask_eq_255), NeqU8(las_lock, 0)));
  if (CountNonZero(fg_seed) < 64)
    fg_seed = AndU8(mask_eq_255, NeqU8(dom_roi, 0));
  if (CountNonZero(fg_seed) < 64)
    return;
  const Image bgr_roi = Crop(bgr, roi);
  std::array<Image, 3> mu_sky_ds, var_sky_ds, mu_fg_ds, var_fg_ds;
  LocalColorStats(bgr_roi, sky_core, 2 * r_stat + 1, .03f * .03f, mu_sky_ds, var_sky_ds);
  LocalColorStats(bgr_roi, fg_seed, 2 * r_stat + 1, .05f * .05f, mu_fg_ds, var_fg_ds);
  const Image p_prior =
      BoxFilterF32(sky_roi, 2 * r_gf + 1, 2 * r_gf + 1, true, BorderMode::Reflect101);
  const Image band = AndU8(AndNotU8(sky_outer, sky_core), editable);
  const auto ds_x_axes = BuildResizeAxis(mu_sky_ds[0].width, roi.width);
  const auto ds_y_axes = BuildResizeAxis(mu_sky_ds[0].height, roi.height);
  const auto& lut = ByteToFloatLut();
  Image p0 = Image::Create(roi.width, roi.height, 1, PixelType::F32, false);
  for (int y = 0; y < roi.height; ++y) {
    const uint8_t* bp = band.Row<uint8_t>(y);
    const uint8_t* lp = las_lock.Row<uint8_t>(y);
    const uint8_t* mp = mask_roi.Row<uint8_t>(y);
    const uint8_t* dp = dom_roi.Row<uint8_t>(y);
    const uint8_t* sp = sky_roi.Row<uint8_t>(y);
    const float* pp = p_prior.Row<float>(y);
    const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(y);
    const AxisSample& ys = ds_y_axes[size_t(y)];
    float* out = p0.Row<float>(y);
    for (int x = 0; x < roi.width; ++x) {
      if (bp[x]) {
        const AxisSample& xs = ds_x_axes[size_t(x)];
        const uint8_t* px = bgr_p + 3 * x;
        const float c0 = lut[px[0]], c1 = lut[px[1]], c2 = lut[px[2]];
        const float d0s = c0 - SampleGrid(mu_sky_ds[0], ys, xs);
        const float d1s = c1 - SampleGrid(mu_sky_ds[1], ys, xs);
        const float d2s = c2 - SampleGrid(mu_sky_ds[2], ys, xs);
        const float d0f = c0 - SampleGrid(mu_fg_ds[0], ys, xs);
        const float d1f = c1 - SampleGrid(mu_fg_ds[1], ys, xs);
        const float d2f = c2 - SampleGrid(mu_fg_ds[2], ys, xs);
        const float d_sky2 =
            std::clamp(d0s * d0s / SampleGrid(var_sky_ds[0], ys, xs) +
                           d1s * d1s / SampleGrid(var_sky_ds[1], ys, xs) +
                           d2s * d2s / SampleGrid(var_sky_ds[2], ys, xs),
                       0.f, 36.f);
        const float d_fg2 =
            std::clamp(d0f * d0f / SampleGrid(var_fg_ds[0], ys, xs) +
                           d1f * d1f / SampleGrid(var_fg_ds[1], ys, xs) +
                           d2f * d2f / SampleGrid(var_fg_ds[2], ys, xs),
                       0.f, 36.f);
        const float prior = std::clamp(pp[x] * (1.f / 255.f), .15f, .85f);
        const float logit =
            std::clamp(std::log(prior / (1.f - prior)) + .5f * (d_fg2 - d_sky2), -20.f, 20.f);
        out[x] = 1.f / (1.f + std::exp(-logit));
      } else if (lp[x] || !mp[x] || !dp[x]) {
        out[x] = 0.f;
      } else {
        out[x] = sp[x] ? 1.f : 0.f;
      }
    }
  }
  const Image alpha_sky = GuidedFilterColor(bgr_roi, p0, band, r_gf, 1e-3f);
  for (int y = 0; y < roi.height; ++y) {
    const uint8_t* bp = band.Row<uint8_t>(y);
    const float* ap = alpha_sky.Row<float>(y);
    uint8_t* mp = mask_roi.Row<uint8_t>(y);
    uint8_t* dst_full = mask.Row<uint8_t>(roi.y + y) + roi.x;
    for (int x = 0; x < roi.width; ++x) {
      if (!bp[x])
        continue;
      const uint8_t next = ap[x] >= float(SkyEdgeAlphaThreshold) ? 128 : 255;
      if (mp[x] == 255 && next == 128)
        ++counts.sky_edge_to_sky;
      else if (mp[x] == 128 && next == 255)
        ++counts.sky_edge_to_static;
      mp[x] = next;
      dst_full[x] = next;
    }
  }
  // Tree canopy sky pores near the open sky, guarded by a dark-foliage border so glass facades are
  // never touched.
  const Image mask_is_255 = EqU8(mask_roi, 255);
  const Image canopy_zone = AndU8(AndNotU8(sky_canopy, sky_outer), AndU8(editable, mask_is_255));
  Image pore_cand = Image::Create(roi.width, roi.height, 1, PixelType::U8, true);
  for (int y = 0; y < roi.height; ++y) {
    const uint8_t* cz = canopy_zone.Row<uint8_t>(y);
    const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(y);
    const AxisSample& ys = ds_y_axes[size_t(y)];
    uint8_t* po = pore_cand.Row<uint8_t>(y);
    for (int x = 0; x < roi.width; ++x) {
      if (!cz[x])
        continue;
      const uint8_t* px = bgr_p + 3 * x;
      const float b = lut[px[0]], g = lut[px[1]], r = lut[px[2]];
      const float lum = .114f * b + .587f * g + .299f * r;
      const float chroma = std::max({b, g, r}) - std::min({b, g, r});
      if (chroma > .12f)
        continue;
      const AxisSample& xs = ds_x_axes[size_t(x)];
      const float ms0 = SampleGrid(mu_sky_ds[0], ys, xs);
      const float ms1 = SampleGrid(mu_sky_ds[1], ys, xs);
      const float ms2 = SampleGrid(mu_sky_ds[2], ys, xs);
      const float vs0 = SampleGrid(var_sky_ds[0], ys, xs);
      const float vs1 = SampleGrid(var_sky_ds[1], ys, xs);
      const float vs2 = SampleGrid(var_sky_ds[2], ys, xs);
      const float mu_l = .114f * ms0 + .587f * ms1 + .299f * ms2;
      const float var_l = .114f * .114f * vs0 + .587f * .587f * vs1 + .299f * .299f * vs2;
      if (lum < std::max(.70f, mu_l - 1.5f * std::sqrt(var_l)))
        continue;
      const float d0 = b - ms0, d1 = g - ms1, d2 = r - ms2;
      const float d_sky2 = d0 * d0 / vs0 + d1 * d1 / vs1 + d2 * d2 / vs2;
      if (d_sky2 <= 4.f)
        po[x] = 255;
    }
  }
  if (CountNonZero(pore_cand) == 0)
    return;
  const ConnectedComponents cc = ConnectedComponentsWithStats(pore_cand, 8);
  Image pore_to_sky = Image::Create(roi.width, roi.height, 1, PixelType::U8, true);
  for (int k = 1; k < cc.count; ++k) {
    const auto& st = cc.stats[size_t(k)];
    if (st.area < 4 || st.area > max_pore_area)
      continue;
    const int bx = std::max(0, st.left - 5);
    const int by = std::max(0, st.top - 5);
    const int bx1 = std::min(roi.width, st.left + st.width + 5);
    const int by1 = std::min(roi.height, st.top + st.height + 5);
    const Rect pbox{bx, by, bx1 - bx, by1 - by};
    const Image comp_patch = CropLabelEq(cc, pbox, k);
    const Image outer9 = Dilate(comp_patch, 9, 9, MorphShape::Rect);
    const Image mask_patch_255 = Crop(mask_is_255, pbox);
    const Image border = AndU8(AndNotU8(outer9, comp_patch), mask_patch_255);
    int border_total = 0, border_foliage = 0;
    for (int py = 0; py < pbox.height; ++py) {
      const uint8_t* br = border.Row<uint8_t>(py);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(pbox.y + py) + 3 * pbox.x;
      for (int px = 0; px < pbox.width; ++px)
        if (br[px]) {
          ++border_total;
          const uint8_t* c = bgr_p + 3 * px;
          const float b = lut[c[0]], g = lut[c[1]], r = lut[c[2]];
          const float lum = .114f * b + .587f * g + .299f * r;
          if (lum < .45f && (2.f * g - r - b > .03f || lum < .28f))
            ++border_foliage;
        }
    }
    if (border_total < 12 ||
        double(border_foliage) < SkyCanopyFoliageBorderShare * double(border_total))
      continue;
    const Image outer3 = Dilate(comp_patch, 3, 3, MorphShape::Rect);
    const Image editable_patch = Crop(editable, pbox);
    const Image halo_cand = AndU8(AndNotU8(outer3, comp_patch), AndU8(editable_patch, mask_patch_255));
    Image halo = Image::Create(pbox.width, pbox.height, 1, PixelType::U8, true);
    for (int py = 0; py < pbox.height; ++py) {
      const uint8_t* hp = halo_cand.Row<uint8_t>(py);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(pbox.y + py) + 3 * pbox.x;
      uint8_t* ho = halo.Row<uint8_t>(py);
      for (int px = 0; px < pbox.width; ++px)
        if (hp[px]) {
          const uint8_t* c = bgr_p + 3 * px;
          if (.114f * lut[c[0]] + .587f * lut[c[1]] + .299f * lut[c[2]] >= .65f)
            ho[px] = 255;
        }
    }
    OrCropInPlace(pore_to_sky, pbox, OrU8(comp_patch, halo));
  }
  const Image new_pore_sky = AndU8(pore_to_sky, mask_is_255);
  counts.sky_edge_to_sky += uint64_t(CountNonZero(new_pore_sky));
  SetCropMaskWhere(mask, roi, new_pore_sky, 128);
}
void DetectFixedRigOccluders(Context& context, const std::vector<uint32_t>& written) {
  for (int c = 0; c < 2; ++c) {
    std::vector<uint32_t> cam_ids;
    for (const uint32_t id : written) {
      if (context.model.images[id].camera == uint32_t(c) &&
          !context.photo_data[id].lum_srgb.Empty())
        cam_ids.push_back(id);
    }
    auto pick_separated = [&](double min_dist_m) {
      std::vector<uint32_t> picked;
      for (const uint32_t id : cam_ids) {
        const Eigen::Vector3d& pos = context.centers[id];
        bool ok = true;
        for (const uint32_t prev : picked) {
          if ((pos - context.centers[prev]).norm() < min_dist_m) {
            ok = false;
            break;
          }
        }
        if (ok)
          picked.push_back(id);
      }
      return picked;
    };
    std::vector<uint32_t> selected = pick_separated(RigMinMoveDistM);
    if (selected.size() < RigMinFrames)
      selected = pick_separated(RigFallbackMoveDistM);
    if (selected.size() < RigMinFrames)
      continue;
    if (selected.size() > RigMaxFrames) {
      std::vector<uint32_t> sub;
      sub.reserve(RigMaxFrames);
      for (size_t k = 0; k < RigMaxFrames; ++k) {
        const size_t idx = (k * selected.size()) / RigMaxFrames;
        sub.push_back(selected[idx]);
      }
      selected = std::move(sub);
    }
    context.rig_selected_frames[c] = selected.size();

    const auto& pg = context.photo_grids[c];
    const Image& grid_domain = pg.domain;
    const int dom_area = int(CountNonZero(grid_domain));
    if (dom_area <= 0)
      continue;

    Image sum_gx = Image::Create(pg.width, pg.height, 1, PixelType::F32, true);
    Image sum_gy = Image::Create(pg.width, pg.height, 1, PixelType::F32, true);
    Image sum_gn = Image::Create(pg.width, pg.height, 1, PixelType::F32, true);
    Image gx, gy;
    for (const uint32_t id : selected) {
      Sobel3x3F32(context.photo_data[id].lum_srgb, gx, gy);
      const Image gn = MagnitudeF32(gx, gy);
      AddF32InPlace(sum_gx, gx);
      AddF32InPlace(sum_gy, gy);
      AddF32InPlace(sum_gn, gn);
    }

    const float inv_n = 1.0f / float(selected.size());
    const Image mean_mag = MagnitudeF32(ScaleF32(sum_gx, inv_n), ScaleF32(sum_gy, inv_n));
    const Image gn_mean = ScaleF32(sum_gn, inv_n);
    const Image g_coh = DivAddEpsF32(mean_mag, gn_mean, float(RigCohEps));

    const Image inner_dom =
        Erode(grid_domain, 5, 5, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    const Image border_band = Dilate(EqU8(inner_dom, 0), 9, 9, MorphShape::Ellipse);

    Image edges = Image::Create(pg.width, pg.height, 1, PixelType::U8, false);
    {
      const float *cp = g_coh.Data<float>(), *gnp = gn_mean.Data<float>();
      const uint8_t* idp = inner_dom.Data<uint8_t>();
      const size_t npix = edges.Pixels();
      for (size_t i = 0; i < npix; ++i)
        edges.bytes[i] =
            (double(cp[i]) >= RigMinGradCoh && double(gnp[i]) >= RigMinGradNorm && idp[i] > 0)
                ? 255
                : 0;
    }
    const Image edges_c = MorphClose(edges, 5, 5, MorphShape::Ellipse);

    Image rig = Image::Create(pg.width, pg.height, 1, PixelType::U8, true);
    const Image free_mask = AndU8(GtU8(inner_dom, 0), EqU8(edges_c, 0));
    const ConnectedComponents cc_free = ConnectedComponentsWithStats(free_mask, 4);
    int main_label = 0, main_area = -1;
    for (int k = 1; k < cc_free.count; ++k) {
      const int area = cc_free.stats[size_t(k)].area;
      if (area > main_area) {
        main_area = area;
        main_label = k;
      }
    }
    for (int k = 1; k < cc_free.count; ++k) {
      if (k == main_label)
        continue;
      const int area = cc_free.stats[size_t(k)].area;
      if (double(area) > RigMaxCompShare * double(dom_area))
        continue;
      const Image comp = LabelEq(cc_free, k);
      if (CountNonZero(AndU8(comp, border_band)) > 0)
        SetMaskWhere(rig, comp, 255);
    }

    const ConnectedComponents cc_edge = ConnectedComponentsWithStats(edges_c, 8);
    const Image anchor = OrU8(border_band, rig);
    for (int k = 1; k < cc_edge.count; ++k) {
      const int area = cc_edge.stats[size_t(k)].area;
      if (area < RigMinCompArea || double(area) > RigMaxCompShare * double(dom_area))
        continue;
      const Image comp = LabelEq(cc_edge, k);
      if (CountNonZero(AndU8(comp, anchor)) > 0)
        SetMaskWhere(rig, comp, 255);
    }

    if (double(CountNonZero(rig)) > RigMaxTotalShare * double(dom_area)) {
      Log("Static masks: rig occluder candidate on camera " + std::to_string(c) +
          " exceeded share guard; ignored");
      std::fill(rig.bytes.begin(), rig.bytes.end(), uint8_t{0});
    }
    if (CountNonZero(rig) > 0) {
      rig = Dilate(rig, 2 * RigDilateRadius + 1, 2 * RigDilateRadius + 1, MorphShape::Ellipse);
      AndMaskInPlace(rig, grid_domain);
      context.rig_masks[c] = std::move(rig);
      context.rig_mask_share[c] = double(CountNonZero(context.rig_masks[c])) / double(dom_area);
    }
  }

  for (const uint32_t id : written) {
    const uint32_t cid = context.model.images[id].camera;
    if (context.rig_masks[cid].Empty())
      continue;
    SetMaskWhere(context.photo_data[id].static_mask, context.rig_masks[cid], 0);
  }
}

void ComputeMotionBlurWeights(Context& context, const std::vector<uint32_t>& written,
                              Json& blur_report) {
  auto smoothstep = [](double x) -> double {
    const double t = std::clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  };
  for (const uint32_t id : written) {
    const uint32_t cid = context.model.images[id].camera;
    double deg_s = 0.0;
    if (context.motion && std::abs(context.motion->readout[cid]) > 1e-5) {
      deg_s = (context.motion->rotation[id].norm() / std::abs(context.motion->readout[cid])) *
              (180.0 / Pi);
    } else {
      double best_dt = 1e9;
      uint32_t best_j = id;
      for (const uint32_t j : written) {
        if (j == id || context.model.images[j].camera != cid)
          continue;
        const double dt = std::abs(context.seconds[j] - context.seconds[id]);
        if (dt >= 0.05 && dt <= 2.5 && dt < best_dt) {
          best_dt = dt;
          best_j = j;
        }
      }
      if (best_j != id) {
        const Eigen::Matrix3d dR = context.rotations[id] * context.rotations[best_j].transpose();
        const double cos_a = std::clamp(0.5 * (dR.trace() - 1.0), -1.0, 1.0);
        deg_s = (std::acos(cos_a) / best_dt) * (180.0 / Pi);
      }
    }
    context.photo_views[id].ang_rate_deg_s = float(deg_s);
  }

  std::array<double, 2> lens_s_ref{0.0, 0.0};
  size_t attenuated = 0, motion_attenuated = 0, severe_attenuated = 0;
  double min_w = 1.0, w_sum = 0.0;
  size_t w_cnt = 0;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<uint32_t> lens_ids;
    std::vector<float> rates;
    for (const uint32_t id : written) {
      if (context.model.images[id].camera == cid && context.photo_views[id].sharpness_p80 > 0.0f) {
        lens_ids.push_back(id);
        rates.push_back(context.photo_views[id].ang_rate_deg_s);
      }
    }
    if (lens_ids.size() < size_t(BlurMinImagesPerLens))
      continue;
    std::nth_element(rates.begin(), rates.begin() + std::ptrdiff_t(rates.size() / 2), rates.end());
    const float med_ang = rates[rates.size() / 2];
    std::vector<float> calm;
    calm.reserve(lens_ids.size());
    for (const uint32_t id : lens_ids) {
      if (context.photo_views[id].ang_rate_deg_s <= med_ang + 1e-6f)
        calm.push_back(context.photo_views[id].sharpness_p80);
    }
    if (calm.size() < 5) {
      calm.clear();
      for (const uint32_t id : lens_ids)
        calm.push_back(context.photo_views[id].sharpness_p80);
    }
    std::nth_element(calm.begin(), calm.begin() + std::ptrdiff_t(calm.size() / 2), calm.end());
    const double s_ref = double(calm[calm.size() / 2]);
    lens_s_ref[cid] = s_ref;
    if (s_ref <= 0.1)
      continue;
    for (const uint32_t id : lens_ids) {
      auto& view = context.photo_views[id];
      const double rel = double(view.sharpness_p80) / s_ref;
      double w_mot = 1.0, w_sev = 1.0;
      if (double(view.ang_rate_deg_s) > BlurMinMotionDegS && rel < BlurMotionStartRel) {
        const double u =
            smoothstep((BlurMotionStartRel - rel) / (BlurMotionStartRel - BlurMotionFullRel));
        w_mot = 1.0 - (1.0 - BlurMotionMinWeight) * u;
        view.blur_motion_triggered = w_mot < 0.999;
      }
      if (rel < BlurSevereStartRel) {
        const double u =
            smoothstep((BlurSevereStartRel - rel) / (BlurSevereStartRel - BlurSevereFullRel));
        w_sev = 1.0 - (1.0 - BlurSevereMinWeight) * u;
        view.blur_severe_triggered = w_sev < 0.999;
      }
      view.blur_weight = float(std::min(w_mot, w_sev));
    }
  }
  for (const uint32_t id : written) {
    const auto& view = context.photo_views[id];
    if (view.blur_weight < 0.999f)
      ++attenuated;
    if (view.blur_motion_triggered)
      ++motion_attenuated;
    if (view.blur_severe_triggered)
      ++severe_attenuated;
    min_w = std::min(min_w, double(view.blur_weight));
    w_sum += double(view.blur_weight);
    ++w_cnt;
  }
  blur_report = {{"lens_s_ref", {lens_s_ref[0], lens_s_ref[1]}},
                 {"attenuated_images", attenuated},
                 {"motion_attenuated_images", motion_attenuated},
                 {"severe_attenuated_images", severe_attenuated},
                 {"min_blur_weight", min_w},
                 {"mean_blur_weight", w_cnt > 0 ? w_sum / double(w_cnt) : 1.0}};
}

void DetectPhotometricTransients(Context& context, const std::vector<uint32_t>& written,
                                 int workers) {
  const auto started = Clock::now();
  if (written.size() < 2)
    return;

  for (const uint32_t id : written) {
    auto& view = context.photo_views[id];
    if (!context.keep_sky && !view.raw_sky_small.Empty())
      OrMaskInPlace(context.photo_data[id].static_mask, view.raw_sky_small);
    view.raw_sky_small = {};
  }

  context.photo_cal = SolvePhotometricCalibration(
      context.scene, context.model, context.motion, written, context.rotations,
      context.translations, context.centers, context.seconds, context.photo_grids,
      context.photo_data, workers);

  if (context.photo_cal.calibrated) {
    Json blur_report;
    ComputeMotionBlurWeights(context, written, blur_report);
    context.photo_cal.report["motion_blur"] = std::move(blur_report);

    PlanSafeHomogenization(context.model, written, context.photo_grids, context.photo_data,
                           context.photo_cal);

    auto lin_to_srgb_u8 = [](float lin) -> uint8_t {
      const float c = std::clamp(lin, 0.0f, 1.0f);
      const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
      return uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
    };
    ParallelFor(written.size(), workers, 1, [&](size_t idx) {
      const uint32_t id = written[idx];
      const uint32_t cid = context.model.images[id].camera;
      const auto& grid = context.photo_grids[cid];
      const auto& data = context.photo_data[id];
      auto& view = context.photo_views[id];
      const auto& wb = context.photo_cal.wb_gains[id];
      const auto& vc = context.photo_cal.vig_coeffs_rgb[cid];
      const int ord = context.photo_cal.vig_order[cid];
      const double ev_scale =
          context.photo_cal.exposure_valid[id]
              ? std::exp2(context.photo_cal.reference_ev - context.photo_cal.exposure_ev[id])
              : 1.0;

      view.srgb_cal = Image::Create(grid.width, grid.height, 3, PixelType::U8, false);
      view.diffuse_weight = Image::Create(grid.width, grid.height, 1, PixelType::U8, false);
      const uint8_t frame_w = uint8_t(std::clamp(
          int(std::lround(std::clamp(view.blur_weight, 0.0f, 1.0f) * 255.0f)), 0, 255));
      const double frame_w_norm = double(frame_w) / 255.0;

      for (int y = 0; y < grid.height; ++y) {
        const float* rp = data.rgb_lin.Row<float>(y);
        const uint8_t* dp = grid.domain.Row<uint8_t>(y);
        const uint8_t* sp = data.static_mask.Row<uint8_t>(y);
        uint8_t* calp = view.srgb_cal.Row<uint8_t>(y);
        uint8_t* wp = view.diffuse_weight.Row<uint8_t>(y);
        for (int x = 0; x < grid.width; ++x) {
          const float rho = grid.rho[size_t(y) * size_t(grid.width) + size_t(x)];
          const double vr = EvaluateVignettingGain(vc[0], ord, rho);
          const double vg = EvaluateVignettingGain(vc[1], ord, rho);
          const double vb = EvaluateVignettingGain(vc[2], ord, rho);
          const float cr = float(double(rp[3 * x]) / vr * wb[0] * ev_scale);
          const float cg = float(double(rp[3 * x + 1]) / vg * wb[1] * ev_scale);
          const float cb = float(double(rp[3 * x + 2]) / vb * wb[2] * ev_scale);
          calp[3 * x] = lin_to_srgb_u8(cr);
          calp[3 * x + 1] = lin_to_srgb_u8(cg);
          calp[3 * x + 2] = lin_to_srgb_u8(cb);
          if (!dp[x]) {
            wp[x] = 0;
          } else {
            wp[x] = frame_w;
            if (sp[x]) {
              ++view.static_grid_px;
              view.weight_sum += frame_w_norm;
            }
          }
        }
      }
    });
  }

  for (const uint32_t id : written) {
    auto& data = context.photo_data[id];
    data.rgb_lin = {};
    data.lum_srgb = {};
    data.max_srgb = {};
    data.grad_srgb = {};
    data.depth_smooth = {};
    data.static_mask = {};
  }
  context.photo_seconds = Seconds(started);
}
// Pass 3, per image: static candidates become static in the mask, unless a candidate that stays
// masked is next to them; false-positive sky components and indoor skies become static too.
ApplyCounts Apply(Context& context, uint32_t id, Point2i grid) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto& found = context.candidates[id];
  auto labelled = Label(context, id, grid);
  ApplyCounts counts;
  const bool any = std::any_of(found.begin(), found.end(),
                               [](const Candidate& c) { return c.reason == "static"; });
  if (any) {
    Image stays = labelled.transient_map;
    for (const auto& c : found)
      if (c.reason == "static")
        SetMaskWhere(stays, LabelEq(labelled.cc, c.label), 0);
    const int reach = int(ShadowReach * grid.x);
    stays = Dilate(stays, 2 * reach + 1, 2 * reach + 1, MorphShape::Ellipse);
    Image restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
    for (auto& c : found) {
      if (c.reason != "static")
        continue;
      const Image region = LabelEq(labelled.cc, c.label);
      if (CountNonZero(AndU8(stays, region)))
        c.reason = "static_near_masked";
      else
        SetMaskWhere(restored, region, 255);
    }
    if (CountNonZero(restored)) {
      Image region = Resize(restored, camera.width, camera.height, ResizeMode::Nearest);
      region = Dilate(region, 5, 5, MorphShape::Rect);
      const Image change =
          AndU8(AndU8(region, EqU8(labelled.mask, 0)), context.domains[model.images[id].camera]);
      counts.person_unmasked = uint64_t(CountNonZero(change));
      SetMaskWhere(labelled.mask, change, 255);
    }
  }
  const auto& sky_info = context.skies[id];
  if (sky_info.has_raw_sky) {
    const Image raw_sky = EqU8(labelled.mask, 128);
    if (!context.keep_sky) {
      counts.sky_cleared = uint64_t(CountNonZero(raw_sky));
      SetMaskWhere(labelled.mask, raw_sky, 255);
    } else if (std::any_of(sky_info.components.begin(), sky_info.components.end(),
                           [](const SkyComponent& c) { return c.surface; })) {
      const Image sky_down = Resize(raw_sky, grid.x, grid.y, ResizeMode::Area);
      const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
      Image sky_restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
      for (const auto& comp : sky_info.components)
        if (comp.surface)
          SetMaskWhere(sky_restored, LabelEq(sky_cc, comp.label), 255);
      sky_restored = Dilate(sky_restored, 3, 3, MorphShape::Rect);
      const Image full_sky_restored =
          Resize(sky_restored, camera.width, camera.height, ResizeMode::Nearest);
      const Image sky_change = AndU8(full_sky_restored, raw_sky);
      counts.sky_cleared = uint64_t(CountNonZero(sky_change));
      SetMaskWhere(labelled.mask, sky_change, 255);
    }
  }
  const uint32_t cam_idx = model.images[id].camera;
  if (!context.rig_masks[cam_idx].Empty()) {
    const Image rig_up =
        Resize(context.rig_masks[cam_idx], camera.width, camera.height, ResizeMode::Linear);
    const Image rig_change =
        AndU8(AndU8(GeU8(rig_up, 128), context.full_domains[cam_idx]), NeqU8(labelled.mask, 0));
    counts.rig_masked = uint64_t(CountNonZero(rig_change));
    SetMaskWhere(labelled.mask, rig_change, 0);
  }
  if (context.keep_sky && CountNonZero(EqU8(labelled.mask, 128)) > 0)
    RefineOutdoorSkyBoundary(context, id, labelled.mask, counts);
  const auto cols_max = ReduceMaxCols(labelled.mask);
  const auto rows_max = ReduceMaxRows(labelled.mask);
  for (int x = 0; x < labelled.mask.width; ++x)
    if (cols_max[size_t(x)]) {
      counts.x0 = std::min(counts.x0, x);
      counts.x1 = x + 1;
    }
  for (int y = 0; y < labelled.mask.height; ++y)
    if (rows_max[size_t(y)]) {
      counts.y0 = std::min(counts.y0, y);
      counts.y1 = y + 1;
    }
  const auto path = context.destination(id);
  fs::create_directories(path.parent_path());
  WriteImage(path, labelled.mask, 1);
  auto& diffuse_w = context.photo_views[id].diffuse_weight;
  if (!diffuse_w.Empty()) {
    const Image non_keep_small =
        Resize(NeqU8(labelled.mask, 255), diffuse_w.width, diffuse_w.height, ResizeMode::Area);
    SetMaskWhere(diffuse_w, GeU8(non_keep_small, DiffuseNonKeepMaxArea), 0);
  }
  return counts;
}
}  // namespace
Json StaticMaskRules() {
  return {{"flagged_share_minimum", MinRatio},
          {"span_seconds_minimum", MinSpan},
          {"views_seeing_minimum", MinSeen},
          {"max_range_m", MaxRange},
          {"shadow_reach", ShadowReach},
          {"operator_rim_min_share", OperatorRimMinShare},
          {"judge_min_self_dist_m", JudgeMinSelfDistM},
          {"judge_cell_size_m", JudgeCellSizeM},
          {"judge_min_flagged_spread_m", JudgeMinFlaggedSpreadM},
          {"rig_min_move_dist_m", RigMinMoveDistM},
          {"rig_fallback_move_dist_m", RigFallbackMoveDistM},
          {"rig_min_frames", RigMinFrames},
          {"rig_max_frames", RigMaxFrames},
          {"rig_min_grad_coherence", RigMinGradCoh},
          {"rig_min_grad_norm", RigMinGradNorm},
          {"rig_min_comp_area", RigMinCompArea},
          {"rig_dilate_radius", RigDilateRadius},
          {"rig_max_comp_share", RigMaxCompShare},
          {"rig_max_total_share", RigMaxTotalShare},
          {"sky_core_erosion_pixels", SkyCoreErosion},
          {"sky_las_share_minimum", SkyLasShare},
          {"sky_image_share_minimum", SkyImageMinShare},
          {"sky_scene_image_share_minimum", SkySceneMinImageShare},
          {"sky_scene_images_minimum", SkySceneMinImages},
          {"sky_edge_guided_filter_radius_4k", SkyEdgeGuidedRadius4k},
          {"sky_edge_alpha_threshold", SkyEdgeAlphaThreshold},
          {"sky_canopy_pore_max_area_4k", SkyCanopyPoreMaxArea4k},
          {"sky_canopy_foliage_border_share", SkyCanopyFoliageBorderShare},
          {"photo_grid_size", PhotoGridSize},
          {"photo_min_depth_m", PhotoMinDepthM},
          {"photo_max_depth_m", PhotoMaxDepthM},
          {"photo_max_depth_grad", PhotoMaxDepthGrad},
          {"diffuse_non_keep_max_area", DiffuseNonKeepMaxArea},
          {"blur_min_edges", BlurMinEdges},
          {"blur_min_images_per_lens", BlurMinImagesPerLens},
          {"blur_min_motion_deg_s", BlurMinMotionDegS},
          {"blur_motion_start_rel", BlurMotionStartRel},
          {"blur_motion_full_rel", BlurMotionFullRel},
          {"blur_motion_min_weight", BlurMotionMinWeight},
          {"blur_severe_start_rel", BlurSevereStartRel},
          {"blur_severe_full_rel", BlurSevereFullRel},
          {"blur_severe_min_weight", BlurSevereMinWeight},
          {"photometric_calibration", PhotometricRules()}};
}
Json StaticMasks(const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
                 const LasHeader& header, LasSurfelCache& cache,
                 const std::function<fs::path(uint32_t)>& source,
                 const std::function<fs::path(uint32_t)>& destination) {
  const auto started = Clock::now();
  Context context{scene, model, motion, source, destination};
  context.thumbs.resize(model.images.size());
  context.las_interior.resize(model.images.size());
  context.candidates.resize(model.images.size());
  context.skies.resize(model.images.size());
  context.photo_data.resize(model.images.size());
  context.photo_views.resize(model.images.size());
  for (int c = 0; c < 2; ++c) {
    Image domain = model.cameras[c].Mask();
    context.full_domains[c] = domain;
    const auto grid_cam = MapCamera(model.cameras[c], MapSize);
    const Image grid_domain = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    context.full_domain_grid_pixels[c] = int(CountNonZero(grid_domain));
    domain = Erode(domain, 31, 31, MorphShape::Ellipse);
    context.domains[c] = domain;
    const Image eroded_grid = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    const Image inner_grid =
        Erode(eroded_grid, 9, 9, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    context.grid_rim_bands[c] = AndU8(GtU8(eroded_grid, 0), EqU8(inner_grid, 0));

    auto& pg = context.photo_grids[c];
    pg.grid_cam = MapCamera(model.cameras[c], PhotoGridSize);
    pg.width = pg.grid_cam.width;
    pg.height = pg.grid_cam.height;
    pg.scale_x = double(pg.width) / double(model.cameras[c].width);
    pg.scale_y = double(pg.height) / double(model.cameras[c].height);
    pg.domain = pg.grid_cam.Mask();
    pg.rays.resize(size_t(pg.width) * size_t(pg.height));
    pg.rho.resize(size_t(pg.width) * size_t(pg.height), 0.f);
    for (int y = 0; y < pg.height; ++y) {
      const uint8_t* dp = pg.domain.Row<uint8_t>(y);
      for (int x = 0; x < pg.width; ++x) {
        if (!dp[x])
          continue;
        const size_t gidx = size_t(y) * size_t(pg.width) + size_t(x);
        const Eigen::Vector3d ray = model.cameras[c].Ray(
            {(x + 0.5) / pg.scale_x, (y + 0.5) / pg.scale_y});
        pg.rays[gidx] = ray;
        const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
        pg.rho[gidx] = float(theta / (80.0 * Pi / 180.0));
      }
    }
  }
  for (const auto& image : model.images) {
    context.rotations.push_back(image.pose.Rotation().toRotationMatrix());
    context.translations.push_back(image.pose.Translation());
    context.centers.push_back(image.pose.Center());
  }
  // Exposure times from the names: week-second-millisecond_frame-lens.
  for (const auto& image : scene.images) {
    const auto file = fs::u8path(image.name).filename().u8string();
    int week, second, millisecond;
    if (std::sscanf(file.c_str(), "%d-%d-%d_", &week, &second, &millisecond) != 3)
      throw std::runtime_error("Cannot read the exposure time from " + image.name);
    context.seconds.push_back(week * 604800. + second + millisecond / 1000.);
  }
  // Pass 1: every image's candidates and their places, while the LAS is projected.
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  const int pool_workers = std::clamp(workers, 1, 12);
  size_t images = 0;
  {
    BoundedTaskPool pool(pool_workers, size_t(pool_workers) * 2);
    ProjectLasDepths(cache, header, model, motion, MapSize,
                     [&](uint32_t id, Image&& depth) {
                       pool.Enqueue([&context, id, depth = std::move(depth)]() {
                         Collect(context, id, depth);
                       });
                       if (++images % 64 == 0)
                         Log("Static masks: located " + std::to_string(images) + "/" +
                             std::to_string(model.Registered()));
                     });
    pool.Wait();
  }
  // Pass 2: judge every candidate against all views.
  std::vector<std::pair<uint32_t, size_t>> work;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    for (size_t k = 0; k < context.candidates[i].size(); ++k)
      if (context.candidates[i][k].located)
        work.emplace_back(i, k);
  ParallelFor(work.size(), workers, 4, [&](size_t i) {
    Judge(context, context.candidates[work[i].first][work[i].second]);
  });
  // Scene-level sky decision before Pass 2.5 and Pass 3.
  std::vector<uint32_t> written;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      written.push_back(i);
  size_t raw_sky_images = 0, open_sky_images = 0, surface_sky_components = 0;
  for (const auto id : written) {
    const auto& s = context.skies[id];
    if (!s.has_raw_sky)
      continue;
    ++raw_sky_images;
    for (const auto& comp : s.components)
      surface_sky_components += comp.surface ? 1 : 0;
    if (s.valid_grid_pixels > 0 &&
        double(s.open_sky_grid_pixels) >= SkyImageMinShare * double(s.valid_grid_pixels))
      ++open_sky_images;
  }
  const size_t min_open_images = std::min<size_t>(SkySceneMinImages, (written.size() + 1) / 2);
  context.keep_sky =
      open_sky_images >= min_open_images &&
      double(open_sky_images) >= SkySceneMinImageShare * double(written.size());
  // Pass 2.25: per-lens fixed rig self-occlusion detection before photometric calibration.
  DetectFixedRigOccluders(context, written);
  // Pass 2.5: multi-view photometric outlier detection (moving shadows and specular glare).
  DetectPhotometricTransients(context, written, workers);
  // Pass 3: the new masks, on the same grid as pass 1.
  const auto map_camera = [&](uint32_t id) { return MapCamera(model.cameras[model.images[id].camera], MapSize); };
  std::vector<ApplyCounts> applied(model.images.size());
  ParallelFor(written.size(), workers, 1, [&](size_t i) {
    const auto grid = map_camera(written[i]);
    applied[written[i]] = Apply(context, written[i], {grid.width, grid.height});
  });
  if (context.photo_cal.calibrated && !written.empty()) {
    std::vector<DiffuseViewRecord> records;
    records.reserve(written.size());
    for (const uint32_t id : written) {
      auto& data = context.photo_data[id];
      auto& view = context.photo_views[id];
      if (!data.depth.Empty() && !view.diffuse_weight.Empty() && !view.srgb_cal.Empty()) {
        records.push_back({id, model.images[id].camera, std::move(data.depth),
                           std::move(view.diffuse_weight), std::move(view.srgb_cal)});
      }
    }
    if (!records.empty()) {
      WriteDiffuseViewsArchive(context.destination(written.front()).parent_path() / "diffuse_views.bin",
                               context.photo_grids, records);
    }
  }
  Json rows = Json::array();
  std::map<std::string, size_t> reasons;
  uint64_t pixels = 0, rig_pixels = 0, sky_pixels = 0, sky_edge_to_sky = 0, sky_edge_to_static = 0;
  uint64_t static_grid_px = 0;
  double weight_sum = 0.0;
  size_t changed = 0, rig_changed = 0, sky_changed = 0, sky_edge_refined = 0;
  std::array<std::array<int, 4>, 2> camera_extents{
      {{INT_MAX, INT_MAX, 0, 0}, {INT_MAX, INT_MAX, 0, 0}}};
  for (const auto id : written) {
    if (applied[id].x1 > applied[id].x0 && applied[id].y1 > applied[id].y0) {
      auto& ext = camera_extents[model.images[id].camera];
      ext[0] = std::min(ext[0], applied[id].x0);
      ext[1] = std::min(ext[1], applied[id].y0);
      ext[2] = std::max(ext[2], applied[id].x1);
      ext[3] = std::max(ext[3], applied[id].y1);
    }
    pixels += applied[id].person_unmasked;
    changed += applied[id].person_unmasked > 0;
    rig_pixels += applied[id].rig_masked;
    rig_changed += applied[id].rig_masked > 0;
    sky_pixels += applied[id].sky_cleared;
    sky_changed += applied[id].sky_cleared > 0;
    sky_edge_to_sky += applied[id].sky_edge_to_sky;
    sky_edge_to_static += applied[id].sky_edge_to_static;
    sky_edge_refined += (applied[id].sky_edge_to_sky > 0 || applied[id].sky_edge_to_static > 0);
    static_grid_px += context.photo_views[id].static_grid_px;
    weight_sum += context.photo_views[id].weight_sum;
    for (const auto& c : context.candidates[id]) {
      ++reasons[c.reason];
      Json row = {{"image_index", id},
                  {"name", scene.images[id].name},
                  {"area", c.area},
                  {"x", c.x},
                  {"y", c.y},
                  {"reason", c.reason}};
      if (c.located)
        row["place"] = {c.place.x(), c.place.y(), c.place.z()};
      if (c.seen) {
        row["seen"] = c.seen;
        row["flagged"] = c.flagged;
        row["ratio"] = double(c.flagged) / double(c.seen);
        row["span_seconds"] = c.span;
      }
      rows.push_back(std::move(row));
    }
  }
  Json exposure_ev = Json::array();
  Json blur_weights = Json::array();
  if (context.photo_cal.calibrated) {
    for (const auto id : written) {
      const double bw = double(context.photo_views[id].blur_weight);
      blur_weights.push_back({{"image_index", id}, {"blur_weight", bw}});
      if (context.photo_cal.exposure_valid[id]) {
        const auto& wb = context.photo_cal.wb_gains[id];
        exposure_ev.push_back({{"image_index", id},
                               {"ev", context.photo_cal.exposure_ev[id]},
                               {"pixel_ev_shift", context.photo_cal.pixel_ev_shift[id]},
                               {"residual_ev", context.photo_cal.residual_ev[id]},
                               {"wb_gains", {wb[0], wb[1], wb[2]}},
                               {"blur_weight", bw}});
      }
    }
  }
  const auto& pm = context.photo_cal.report;
  const double holdout_p50 =
      pm.contains("holdout") ? pm.at("holdout").value("lum_after_p50_ev", 0.0) : 0.0;
  const double new_clip_pct =
      100.0 * (pm.contains("homogenization") ? pm.at("homogenization").value("new_clip_rate", 0.0)
                                             : 0.0);
  const double mean_static_weight =
      static_grid_px > 0 ? weight_sum / double(static_grid_px) : 1.0;
  const size_t blur_attenuated =
      pm.contains("motion_blur") ? pm.at("motion_blur").value("attenuated_images", size_t(0)) : 0;
  Log("Static masks: unmasked " + std::to_string(pixels) + " person pixels (" +
      std::to_string(changed) + " images), rig masked " + std::to_string(rig_pixels) + " px (" +
      std::to_string(rig_changed) + " images, shares=[" +
      std::to_string(100.0 * context.rig_mask_share[0]) + "%, " +
      std::to_string(100.0 * context.rig_mask_share[1]) + "%]), sky " +
      std::string(context.keep_sky ? "kept" : "cleared (indoor)") + ", cleared " +
      std::to_string(sky_pixels) + " sky pixels (" + std::to_string(sky_changed) +
      " images), edge refined " + std::to_string(sky_edge_refined) + " images (+" +
      std::to_string(sky_edge_to_sky) + " sky, +" + std::to_string(sky_edge_to_static) +
      " static), photometric " +
      std::string(context.photo_cal.calibrated ? "calibrated" : "uncalibrated") +
      " (holdout_p50=" + std::to_string(holdout_p50) + " EV, new_clip=" +
      std::to_string(new_clip_pct) + "%, wb=" +
      std::string(context.photo_cal.wb_calibrated ? "calibrated" : "off") +
      ", mean_blur_w=" + std::to_string(mean_static_weight) + ", blur_atten=" +
      std::to_string(blur_attenuated) + ") in " +
      std::to_string(context.photo_seconds) + " s");
  Json photometric_report = context.photo_cal.report;
  photometric_report["diffuse_weights"] = {{"static_grid_pixels", static_grid_px},
                                           {"mean_static_weight", mean_static_weight}};
  photometric_report["seconds"] = context.photo_seconds;
  Json camera_extents_json = Json::array();
  for (int c = 0; c < 2; ++c)
    camera_extents_json.push_back(
        {camera_extents[c][0], camera_extents[c][1], camera_extents[c][2], camera_extents[c][3]});
  return {{"images", written.size()},
          {"images_changed", changed},
          {"components", rows.size()},
          {"unmasked_pixels", pixels},
          {"rig_occluder",
           {{"selected_frames", {context.rig_selected_frames[0], context.rig_selected_frames[1]}},
            {"mask_share", {context.rig_mask_share[0], context.rig_mask_share[1]}},
            {"masked_images", rig_changed},
            {"masked_pixels", rig_pixels}}},
          {"reasons", reasons},
          {"camera_nonzero_extents", std::move(camera_extents_json)},
          {"sky",
           {{"kept", context.keep_sky},
            {"images_with_raw_sky", raw_sky_images},
            {"images_with_open_sky", open_sky_images},
            {"surface_components", surface_sky_components},
            {"images_changed", sky_changed},
            {"cleared_pixels", sky_pixels},
            {"edge_refined_images", sky_edge_refined},
            {"edge_to_sky_pixels", sky_edge_to_sky},
            {"edge_to_static_pixels", sky_edge_to_static}}},
          {"photometric", std::move(photometric_report)},
          {"rules", StaticMaskRules()},
          {"seconds", Seconds(started)},
          {"exposure_ev", exposure_ev},
          {"blur_weights", blur_weights},
          {"component_rows", rows}};
}
}  // namespace geosun
