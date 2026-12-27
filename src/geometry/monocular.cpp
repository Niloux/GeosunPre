#include "geometry/monocular.h"
#include "core/image_ops.h"
#include "gpu/preprocessing.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace geosun {
namespace {
constexpr size_t MinimumFrameLasSamples = 32;
constexpr double FrameScaleMin = 0.20;
constexpr double FrameScaleExtendedMin = 0.05;
constexpr double FrameScaleMax = 4.0;
constexpr size_t ExtendedScaleMinSamples = 1024;
constexpr double ExtendedScaleMinInlierShare = 0.70;
constexpr double ExtendedScaleMaxLogMad = 0.25;
constexpr size_t ConsensusModeMinInliers = 4096;
constexpr double ConsensusModeMinGainRatio = 1.15;
constexpr float LasNormalAgreeMinCos = 0.50f;
constexpr float LasVerifyMinLogRatio = -0.55f;
constexpr float LasVerifyMaxLogRatio = 0.45f;
constexpr size_t MinFrameVerifiedLasPixels = 256;
constexpr double MinFrameVerifiedLasRatio = 0.25;
constexpr float BlindUnderMaxLuma = 0.055f;
constexpr float BlindUnderMaxChannel = 0.12f;
constexpr float BlindUnderMaxContrast = 0.050f;
constexpr float BlindOverMinChannel = 0.96f;
constexpr float BlindOverMaxContrast = 0.030f;
constexpr int BlindLasMinCoherentNeighbors = 6;
constexpr float BlindLasMinIncidenceCos = 0.08f;
constexpr float GeoSeeThroughThreshold = 0.50f;
constexpr float SeeThroughNormalAgreeMinCos = 0.70f;
constexpr float SeeThroughMaxAbsLogRatio = 0.25f;

double QuantileInPlace(std::vector<double>& v, double f) {
  if (v.empty())
    return INFINITY;
  const double at = f * double(v.size() - 1);
  const size_t i = size_t(at), j = std::min(i + 1, v.size() - 1);
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(i), v.end());
  const double low = v[i];
  if (i == j)
    return low;
  const double high = *std::min_element(v.begin() + std::ptrdiff_t(i + 1), v.end());
  return low + (at - double(i)) * (high - low);
}

template <size_t K>
std::array<double, K> QuantilesInPlace(std::vector<double>& v, std::array<double, K> fs) {
  std::array<double, K> out{};
  if (v.empty()) {
    out.fill(INFINITY);
    return out;
  }
  const size_t n = v.size();
  size_t last_pivot = 0;
  bool has_pivot = false;
  for (size_t q = 0; q < K; ++q) {
    const double at = fs[q] * double(n - 1);
    const size_t i = size_t(at), j = std::min(i + 1, n - 1);
    if (!has_pivot || i > last_pivot) {
      const size_t start = has_pivot ? (last_pivot + 1) : 0;
      std::nth_element(v.begin() + std::ptrdiff_t(start), v.begin() + std::ptrdiff_t(i), v.end());
      last_pivot = i;
      has_pivot = true;
    }
    const double low = v[i];
    if (i == j) {
      out[q] = low;
    } else {
      const double high = *std::min_element(v.begin() + std::ptrdiff_t(i + 1), v.end());
      out[q] = low + (at - double(i)) * (high - low);
    }
  }
  return out;
}

double ComputeContentMedianLogd(const float* logd_ptr, const float* sky_ptr, const float* valid_ptr,
                                int full_w, const SquareInputTransform& t) {
  const int cw = t.content_w, ch = t.content_h;
  const int stride = std::max(1, int(std::sqrt(double(cw) * double(ch) / 65536.0)));
  std::vector<double> vals;
  vals.reserve(size_t((cw + stride - 1) / stride) * size_t((ch + stride - 1) / stride));

  auto collect = [&](int step, bool require_valid_nonsky) {
    vals.clear();
    const int off = step / 2;
    for (int y = off; y < ch; y += step) {
      const size_t row = size_t(t.pad_y + y) * size_t(full_w) + size_t(t.pad_x);
      for (int x = off; x < cw; x += step) {
        const size_t idx = row + size_t(x);
        const float ld = logd_ptr[idx];
        if (!std::isfinite(ld))
          continue;
        if (require_valid_nonsky && !(sky_ptr[idx] < 0.5f && valid_ptr[idx] > 0.5f))
          continue;
        vals.push_back(double(ld));
      }
    }
  };

  collect(stride, true);
  if (vals.size() < 64 && stride > 1)
    collect(1, true);
  if (vals.size() < 64)
    collect(stride, false);
  if (vals.empty())
    return 0.0;
  return QuantileInPlace(vals, 0.5);
}

Eigen::Vector3f DecodeOctahedralNormal(uint32_t code) {
  const uint32_t hi = code >> 16;
  const uint32_t lo = code & 65535u;
  if (code == 0u || hi == 0u || lo == 0u)
    return Eigen::Vector3f::Zero();
  float x = float(hi - 1u) / 65534.f * 2.f - 1.f;
  float y = float(lo - 1u) / 65534.f * 2.f - 1.f;
  const float z = 1.f - std::abs(x) - std::abs(y);
  if (z < 0.f) {
    const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
    const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
    x = fx;
    y = fy;
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (!(len > 1e-6f) || !std::isfinite(len))
    return Eigen::Vector3f::Zero();
  const float inv = 1.f / len;
  return {x * inv, y * inv, z * inv};
}

float SmoothRamp(float v, float lo, float hi) {
  const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

struct NormalFusionStats {
  size_t las_normal_pixels = 0;
  size_t fused_pixels = 0;
  size_t blind_fused_pixels = 0;
  double mean_weight = 0.0;
  double median_angle_before_deg = 0.0;
  double p90_angle_before_deg = 0.0;
  double median_angle_after_deg = 0.0;
};

NormalFusionStats FuseLasNormals(int w, int h, const Image& rays, const uint8_t* allowed_ptr,
                                 const float* las_clean_ptr, const uint8_t* rgb_blind_ptr,
                                 const std::vector<Eigen::Vector3f>& decoded_las_n,
                                 const std::vector<uint8_t>& decoded_las_n_valid,
                                 const std::vector<float>& merged,
                                 const std::vector<uint8_t>& geo_valid_flag,
                                 std::vector<uint8_t>& has_normal,
                                 std::vector<Eigen::Vector3f>& blended_normals) {
  NormalFusionStats stats;
  const size_t pixels = size_t(w) * size_t(h);
  if (!las_clean_ptr || decoded_las_n.size() != pixels || decoded_las_n_valid.size() != pixels ||
      rays.type != PixelType::F32 || rays.channels != 3 || rays.width != w || rays.height != h)
    return stats;

  const float* rays_ptr = rays.Data<float>();

  // Pack valid LAS surfel 3D point + unit normal + depth into one contiguous 28-byte AoS struct
  // (d == 0 marks invalid) so the 5x5 neighborhood loop reads 1 stream instead of 4 scattered arrays.
  struct LasSurfelPx {
    float px, py, pz;
    float nx, ny, nz;
    float d;
  };
  std::vector<LasSurfelPx> las_px(pixels, LasSurfelPx{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
  for (size_t i = 0; i < pixels; ++i) {
    const float d = las_clean_ptr[i];
    if (!allowed_ptr[i] || !(d > 0.f) || !decoded_las_n_valid[i])
      continue;
    const Eigen::Vector3f& n = decoded_las_n[i];
    const float* rp = rays_ptr + 3 * i;
    if (-(n[0] * rp[0] + n[1] * rp[1] + n[2] * rp[2]) < 0.15f)
      continue;
    las_px[i] = {d * rp[0], d * rp[1], d * rp[2], n[0], n[1], n[2], d};
    ++stats.las_normal_pixels;
  }
  if (stats.las_normal_pixels == 0)
    return stats;

  constexpr float RadToDeg = 180.f / float(Pi);
  constexpr float Cos12Deg = 0.9781476f;
  const float min_ratio_lo = std::exp(LasVerifyMinLogRatio) * 0.9999f;
  const float min_ratio_hi = std::exp(LasVerifyMinLogRatio) * 1.0001f;
  const float max_ratio_lo = std::exp(LasVerifyMaxLogRatio) * 0.9999f;
  const float max_ratio_hi = std::exp(LasVerifyMaxLogRatio) * 1.0001f;
  double weight_sum = 0.0;
  std::vector<double> angles_before;
  std::vector<double> angles_after;
  angles_before.reserve(stats.las_normal_pixels / 8 + 16);
  angles_after.reserve(stats.las_normal_pixels / 8 + 16);

  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      const LasSurfelPx& ci = las_px[i];
      if (!(ci.d > 0.f))
        continue;
      const bool is_blind = rgb_blind_ptr && rgb_blind_ptr[i] != 0;
      if (!is_blind && (!has_normal[i] || !geo_valid_flag[i] || !(merged[i] > 0.05f)))
        continue;

      const float d_p = ci.d;
      if (!(d_p < 30.0f))
        continue;
      const float w_dist = 1.f - SmoothRamp(d_p, 15.0f, 30.0f);

      if (!is_blind) {
        const float mf = merged[i];
        if (d_p < mf * min_ratio_lo || d_p > mf * max_ratio_hi)
          continue;
        if (d_p <= mf * min_ratio_hi || d_p >= mf * max_ratio_lo) {
          const float log_r = std::log(d_p / mf);
          if (log_r < LasVerifyMinLogRatio || log_r > LasVerifyMaxLogRatio)
            continue;
        }
      }

      const float plane_tol = std::max(0.025f, 0.008f * d_p);
      const float max_dd = 0.25f * d_p;
      const float pix = ci.px, piy = ci.py, piz = ci.pz;
      const float nix = ci.nx, niy = ci.ny, niz = ci.nz;
      float snx = 0.f, sny = 0.f, snz = 0.f;
      int n_in = 0;
      const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
      for (int yy = y0; yy <= y1; ++yy) {
        const LasSurfelPx* row = las_px.data() + size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1; ++xx) {
          const LasSurfelPx& q = row[xx];
          if (!(q.d > 0.f))
            continue;
          if (std::abs(q.d - d_p) > max_dd)
            continue;
          const float dist_plane =
              (q.px - pix) * nix + (q.py - piy) * niy + (q.pz - piz) * niz;
          if (std::abs(dist_plane) > plane_tol)
            continue;
          snx += q.nx;
          sny += q.ny;
          snz += q.nz;
          ++n_in;
        }
      }
      if (n_in <= 12)
        continue;
      const float sn_norm = std::sqrt(snx * snx + sny * sny + snz * snz);
      if (!(sn_norm > 1e-6f))
        continue;
      const float inv_sn = 1.f / sn_norm;
      const Eigen::Vector3f ns(snx * inv_sn, sny * inv_sn, snz * inv_sn);
      const float r_len = std::clamp(sn_norm / float(n_in), 0.f, 1.f);
      const float disp_deg = std::sqrt(2.f * std::max(0.f, 1.f - r_len)) * RadToDeg;
      if (!(disp_deg < 12.0f) || (nix * ns[0] + niy * ns[1] + niz * ns[2]) < Cos12Deg)
        continue;

      const float* rp = rays_ptr + 3 * i;
      const Eigen::Vector3f r_exp(rp[0], rp[1], rp[2]);
      const float cos_inc = -(ns.dot(r_exp));
      if (!(cos_inc > 0.15f))
        continue;
      const float w_inc = SmoothRamp(cos_inc, 0.15f, 0.35f);
      const float w_density = SmoothRamp(float(n_in), 12.0f, 20.0f);
      const float w_coherence = 1.f - SmoothRamp(disp_deg, 5.0f, 12.0f);

      if (is_blind) {
        const float w_blind = w_density * w_coherence * w_inc * w_dist;
        if (!(w_blind > 1e-4f))
          continue;
        const bool had_mono = has_normal[i] != 0;
        const float angle_before_deg =
            had_mono ? (std::acos(std::clamp(blended_normals[i].dot(ns), -1.f, 1.f)) * RadToDeg)
                     : 0.f;
        blended_normals[i] = ns;
        has_normal[i] = 1;
        ++stats.fused_pixels;
        ++stats.blind_fused_pixels;
        weight_sum += 1.0;
        if (had_mono && (stats.fused_pixels & 7u) == 1u) {
          angles_before.push_back(double(angle_before_deg));
          angles_after.push_back(0.0);
        }
        continue;
      }

      const Eigen::Vector3f nm = blended_normals[i];
      const float dot_before = nm.dot(ns);
      if (!(dot_before > LasNormalAgreeMinCos))
        continue;
      const float angle_before_deg = std::acos(std::clamp(dot_before, -1.f, 1.f)) * RadToDeg;

      const float w_blend = 0.90f * w_density * w_coherence * w_inc * w_dist;
      if (!(w_blend > 1e-4f))
        continue;

      Eigen::Vector3f nf = (1.f - w_blend) * nm + w_blend * ns;
      const float nf_len = nf.norm();
      if (!(nf_len > 1e-6f) || !std::isfinite(nf_len))
        continue;
      nf *= (1.f / nf_len);
      if (nf.dot(r_exp) > 0.f)
        nf = -nf;
      blended_normals[i] = nf;

      ++stats.fused_pixels;
      weight_sum += double(w_blend);
      if ((stats.fused_pixels & 7u) == 1u) {
        angles_before.push_back(double(angle_before_deg));
        const float dot_after = nf.dot(ns);
        angles_after.push_back(double(std::acos(std::clamp(dot_after, -1.f, 1.f)) * RadToDeg));
      }
    }
  }

  if (stats.fused_pixels > 0) {
    stats.mean_weight = weight_sum / double(stats.fused_pixels);
    if (!angles_before.empty()) {
      const auto bq = QuantilesInPlace<2>(angles_before, {0.5, 0.9});
      stats.median_angle_before_deg = bq[0];
      stats.p90_angle_before_deg = bq[1];
      stats.median_angle_after_deg = QuantileInPlace(angles_after, 0.5);
    }
  }
  return stats;
}
}  // namespace

Json MonocularLens::ToJson() const {
  return {{"mode", "single_pass"},
          {"input_size", input_size},
          {"grid", {grid.width, grid.height}},
          {"covered_pixels", covered_pixels}};
}

MonocularLens PlanMonocularLens(const Camera& source, const Camera& grid, int input_size) {
  if (input_size < 64)
    throw std::runtime_error("Monocular input size must be at least 64 pixels");
  MonocularLens lens;
  lens.source = source;
  lens.grid = grid;
  lens.input_size = input_size;
  const int w = grid.width, h = grid.height;
  const double radius = grid.Radius();
  lens.rays = Image::Create(w, h, 3, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const double dx = (x + 0.5 - grid.params[2]) / grid.params[0];
      const double dy = (y + 0.5 - grid.params[3]) / grid.params[1];
      if (dx * dx + dy * dy > radius * radius)
        continue;
      const auto ray = grid.Ray({x + 0.5, y + 0.5});
      float* rptr = &lens.rays.At<float>(y, x, 0);
      rptr[0] = float(ray.x());
      rptr[1] = float(ray.y());
      rptr[2] = float(ray.z());
      ++lens.covered_pixels;
    }
  }
  if (lens.covered_pixels == 0)
    throw std::runtime_error("Lens has no valid rays");
  return lens;
}

struct MonocularEstimator::Workspace {
  ImagePreprocessor preprocessor;
  explicit Workspace(StreamHandle stream) : preprocessor(stream) {}
};

MonocularEstimator::MonocularEstimator(Models& models)
    : models_(models),
      workspace_(std::make_unique<Workspace>(models.Stream())) {
  const auto& manifest = models.Manifest();
  if (!manifest.contains("models") || !manifest.at("models").contains("geometry") ||
      manifest.at("models").at("geometry").at("outputs") !=
          Json{"normal", "logd", "sky", "see_through", "valid", "log_scale"} ||
      !manifest.contains("geometry_size")) {
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Model package missing required component");
#else
    throw std::runtime_error(
        "Model package geometry engine differs from the Spirula single-pass contract; "
        "rebuild models with run.ps1 prepare-models");
#endif
  }
  size_ = manifest.at("geometry_size").get<int>();
  if (size_ < 64)
    throw std::runtime_error("Invalid geometry model input size");
  // Load and warm the engine now so device memory budgets measured afterwards see it.
  const std::vector<float> blank(size_t(3) * size_t(size_) * size_t(size_), 0.f);
  models_.Predict("geometry",
                  {Tensor::Float({1, 3, size_, size_}, blank.data(), blank.size())}, true);
}

MonocularEstimator::~MonocularEstimator() = default;

MonocularEstimate MonocularEstimator::Estimate(ImageView prepared_rgb,
                                               const SquareInputTransform& transform) {
  if (prepared_rgb.Empty() || prepared_rgb.type != PixelType::U8 || prepared_rgb.channels != 3 ||
      prepared_rgb.width != size_ || prepared_rgb.height != size_ || transform.size != size_ ||
      transform.pad_x < 0 || transform.pad_y < 0 || transform.content_w <= 0 ||
      transform.content_h <= 0 || transform.pad_x + transform.content_w > size_ ||
      transform.pad_y + transform.content_h > size_)
    throw std::runtime_error("Monocular input or transform differs from the geometry engine");

  workspace_->preprocessor.Upload(prepared_rgb);
  const Tensor input = workspace_->preprocessor.Normalize(size_, size_);
  auto outputs = std::make_shared<std::vector<Tensor>>(models_.Predict("geometry", {input}, false));

  const std::vector<int64_t> norm_shape{1, size_, size_, 3};
  const std::vector<int64_t> map_shape{1, size_, size_};
  const std::vector<int64_t> scale_shape{1};
  if (outputs->size() != 6 || (*outputs)[0].shape != norm_shape ||
      (*outputs)[1].shape != map_shape || (*outputs)[2].shape != map_shape ||
      (*outputs)[3].shape != map_shape || (*outputs)[4].shape != map_shape ||
      (*outputs)[5].shape != scale_shape)
    throw std::runtime_error("Geometry engine output contract differs");

  const float log_scale = (*outputs)[5].Floats()[0];
  if (!std::isfinite(log_scale))
    throw std::runtime_error("Geometry engine returned nonfinite log_scale");

  MonocularEstimate est;
  est.normal_view = ImageView{(*outputs)[0].Floats(), size_, size_, 3, PixelType::F32};
  est.logd_view = ImageView{(*outputs)[1].Floats(), size_, size_, 1, PixelType::F32};
  est.sky_view = ImageView{(*outputs)[2].Floats(), size_, size_, 1, PixelType::F32};
  est.see_through_view = ImageView{(*outputs)[3].Floats(), size_, size_, 1, PixelType::F32};
  est.valid_view = ImageView{(*outputs)[4].Floats(), size_, size_, 1, PixelType::F32};
  est.backing = std::move(outputs);
  est.log_scale = log_scale;
  est.transform = transform;
  return est;
}

Image CleanLasDepth(ImageView las_depth, ImageView allowed) {
  if (las_depth.Empty())
    return {};
  if (las_depth.type != PixelType::F32 || las_depth.channels != 1 ||
      las_depth.width != allowed.width || las_depth.height != allowed.height)
    throw std::runtime_error("LAS depth map differs from the supervision grid");
  const int h = las_depth.height, w = las_depth.width;
  Image las_valid = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    const float* src = las_depth.Row<float>(y);
    const uint8_t* allow = allowed.Row<uint8_t>(y);
    float* dst = las_valid.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      if (allow[x] && std::isfinite(d) && d >= 0.20f && d <= 60.0f)
        dst[x] = d;
    }
  }
  Image las_fg_inf = Image::Create(w, h, 1, PixelType::F32, false);
  const float* v_ptr = las_valid.Data<float>();
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 1), y1 = std::min(h - 1, y + 1);
    float* dst = las_fg_inf.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      const float d_i = v_ptr[i];
      if (!(d_i > 0.f)) {
        dst[x] = 1e9f;
        continue;
      }
      int n_coh = 0;
      const float tol = 0.08f * d_i + 0.05f;
      const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
      for (int yy = y0; yy <= y1 && n_coh < 2; ++yy) {
        const size_t row = size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1 && n_coh < 2; ++xx) {
          const size_t q = row + size_t(xx);
          if (q == i)
            continue;
          const float d_q = v_ptr[q];
          if (d_q > 0.f && std::abs(d_q - d_i) <= tol)
            ++n_coh;
        }
      }
      dst[x] = (n_coh >= 2) ? d_i : 1e9f;
    }
  }
  const Image las_min = Erode(las_fg_inf, 5, 5, MorphShape::Rect, BorderMode::Replicate, 1e9);
  Image las_clean = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    const float* src = las_valid.Row<float>(y);
    const float* mmin = las_min.Row<float>(y);
    float* dst = las_clean.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      if (d > 0.f && d <= mmin[x] * 1.06f + 0.02f)
        dst[x] = d;
    }
  }
  return las_clean;
}

Image BuildPhotometricBlindMask(ImageView rgb_grid) {
  if (rgb_grid.Empty())
    return {};
  if (rgb_grid.type != PixelType::U8 || rgb_grid.channels != 3)
    throw std::runtime_error("BuildPhotometricBlindMask requires 3-channel U8 RGB image");
  const int w = rgb_grid.width, h = rgb_grid.height;
  constexpr float Inv255 = 1.f / 255.f;
  // 5-row sliding ring buffer keeps working set in L1 cache (~60 KB vs 12 MB VirtualAlloc).
  constexpr int kRing = 5;
  std::vector<float> luma_ring(size_t(kRing) * size_t(w));
  std::vector<float> hmin_ring(size_t(kRing) * size_t(w));
  std::vector<float> hmax_ring(size_t(kRing) * size_t(w));
  std::array<int, kRing> ring_y{-1, -1, -1, -1, -1};
  auto ensure_row = [&](int ry) {
    const int slot = ry % kRing;
    if (ring_y[size_t(slot)] == ry)
      return;
    const uint8_t* src = rgb_grid.Row<uint8_t>(ry);
    float* lrow = luma_ring.data() + size_t(slot) * size_t(w);
    for (int x = 0; x < w; ++x) {
      const float r = float(src[3 * x]) * Inv255;
      const float g = float(src[3 * x + 1]) * Inv255;
      const float b = float(src[3 * x + 2]) * Inv255;
      lrow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    }
    float* lo = hmin_ring.data() + size_t(slot) * size_t(w);
    float* hi = hmax_ring.data() + size_t(slot) * size_t(w);
    for (int x = 0; x < w; ++x) {
      const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
      float mn = lrow[x0], mx = lrow[x0];
      for (int xx = x0 + 1; xx <= x1; ++xx) {
        mn = std::min(mn, lrow[xx]);
        mx = std::max(mx, lrow[xx]);
      }
      lo[x] = mn;
      hi[x] = mx;
    }
    ring_y[size_t(slot)] = ry;
  };
  Image blind = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
    for (int yy = y0; yy <= y1; ++yy)
      ensure_row(yy);
    const uint8_t* src = rgb_grid.Row<uint8_t>(y);
    const float* lrow = luma_ring.data() + size_t(y % kRing) * size_t(w);
    uint8_t* dst = blind.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      float mn = hmin_ring[size_t(y0 % kRing) * size_t(w) + size_t(x)];
      float mx = hmax_ring[size_t(y0 % kRing) * size_t(w) + size_t(x)];
      for (int yy = y0 + 1; yy <= y1; ++yy) {
        const size_t idx = size_t(yy % kRing) * size_t(w) + size_t(x);
        mn = std::min(mn, hmin_ring[idx]);
        mx = std::max(mx, hmax_ring[idx]);
      }
      const float contrast = mx - mn;
      const float r = float(src[3 * x]) * Inv255;
      const float g = float(src[3 * x + 1]) * Inv255;
      const float b = float(src[3 * x + 2]) * Inv255;
      const float cmax = std::max({r, g, b});
      const float cmin = std::min({r, g, b});
      const bool dark_blind = lrow[x] <= BlindUnderMaxLuma && cmax <= BlindUnderMaxChannel &&
                              contrast <= BlindUnderMaxContrast;
      const bool bright_blind = cmin >= BlindOverMinChannel && contrast <= BlindOverMaxContrast;
      if (dark_blind || bright_blind)
        dst[x] = 255;
    }
  }
  return blind;
}

MonocularSsiResult EncodeSupervisionMaps(const MonocularLens& lens,
                                         const MonocularEstimate& estimate,
                                         ImageView allowed,
                                         const Image* las_depth,
                                         const std::vector<uint32_t>* las_normal_codes,
                                         bool need_geo_masks,
                                         ImageView rgb_blind) {
  const int w = lens.grid.width, h = lens.grid.height, isize = lens.input_size;
  if (allowed.Empty() || allowed.type != PixelType::U8 || allowed.channels != 1 ||
      allowed.width != w || allowed.height != h)
    throw std::runtime_error("Static mask differs from the lens plan");
  if (!rgb_blind.Empty() && (rgb_blind.type != PixelType::U8 || rgb_blind.channels != 1 ||
                             rgb_blind.width != w || rgb_blind.height != h))
    throw std::runtime_error("Photometric blind mask differs from the supervision grid");

  const ImageView nview = estimate.NormalView();
  const ImageView ldview = estimate.LogdView();
  const ImageView sview = estimate.SkyView();
  const ImageView stview = estimate.SeeThroughView();
  const ImageView vview = estimate.ValidView();
  if (nview.Empty() || nview.type != PixelType::F32 || nview.channels != 3 ||
      nview.width != isize || nview.height != isize ||
      ldview.Empty() || ldview.type != PixelType::F32 || ldview.channels != 1 ||
      ldview.width != isize || ldview.height != isize ||
      sview.Empty() || sview.type != PixelType::F32 || sview.channels != 1 ||
      sview.width != isize || sview.height != isize ||
      (!stview.Empty() && (stview.type != PixelType::F32 || stview.channels != 1 ||
                           stview.width != isize || stview.height != isize)) ||
      vview.Empty() || vview.type != PixelType::F32 || vview.channels != 1 ||
      vview.width != isize || vview.height != isize)
    throw std::runtime_error("Monocular estimate differs from the lens plan");
  if (!std::isfinite(estimate.log_scale))
    throw std::runtime_error("Monocular estimate has nonfinite log_scale");

  SquareInputTransform t = estimate.transform;
  if (t.size == 0)
    t = {isize, 0, 0, isize, isize, false};
  if (t.size != isize || t.pad_x < 0 || t.pad_y < 0 || t.content_w <= 0 || t.content_h <= 0 ||
      t.pad_x + t.content_w > isize || t.pad_y + t.content_h > isize)
    throw std::runtime_error("Monocular estimate transform is out of bounds");

  const float* n_ptr = nview.TypedData<float>();
  const float* ld_ptr = ldview.TypedData<float>();
  const float* sky_ptr = sview.TypedData<float>();
  const float* st_ptr = stview.Empty() ? nullptr : stview.TypedData<float>();
  const float* val_ptr = vview.TypedData<float>();
  const uint8_t* allowed_ptr = allowed.TypedData<uint8_t>();
  const uint8_t* rgb_blind_ptr = rgb_blind.Empty() ? nullptr : rgb_blind.TypedData<uint8_t>();
  const float* rays_ptr = lens.rays.Data<float>();

  const double median_logd = ComputeContentMedianLogd(ld_ptr, sky_ptr, val_ptr, isize, t);
  const float log_shift = float(double(estimate.log_scale) - median_logd);

  const Image las_clean =
      las_depth && !las_depth->Empty() ? CleanLasDepth(*las_depth, allowed) : Image{};
  const float* las_clean_ptr = las_clean.Empty() ? nullptr : las_clean.Data<float>();

  const size_t pixels = size_t(w) * size_t(h);
  Image geo_invalid = Image::Create(w, h, 1, PixelType::U8, true);
  Image geo_sky = Image::Create(w, h, 1, PixelType::U8, true);
  Image geo_see_through = Image::Create(w, h, 1, PixelType::U8, true);
  std::vector<float> raw_dist(pixels, 0.f);
  std::vector<uint8_t> geo_valid_flag(pixels, 0);
  std::vector<Eigen::Vector3f> blended_normals(pixels, Eigen::Vector3f::Zero());
  std::vector<uint8_t> has_normal(pixels, 0);
  size_t valid_geo_pixels = 0;

  // Precompute bilinear coordinates clamped strictly inside [pad_x, pad_x+content_w-1] x [pad_y, pad_y+content_h-1].
  struct BilinearTap {
    int i0 = 0, i1 = 0;
    float w0 = 1.f, w1 = 0.f;
  };
  auto build_taps = [](int dst_n, int pad, int content_n) {
    std::vector<BilinearTap> taps(static_cast<size_t>(dst_n));
    const double scale = double(content_n) / double(dst_n);
    const int lo = pad;
    const int hi = pad + content_n - 1;
    for (int i = 0; i < dst_n; ++i) {
      const double f = double(pad) + (double(i) + 0.5) * scale - 0.5;
      const double fc = std::clamp(f, double(lo), double(hi));
      const int i0 = std::clamp(int(std::floor(fc)), lo, hi);
      const int i1 = std::min(i0 + 1, hi);
      const float a = (i1 == i0) ? 0.f : float(fc - double(i0));
      taps[size_t(i)] = {i0, i1, 1.f - a, a};
    }
    return taps;
  };
  const auto x_taps = build_taps(w, t.pad_x, t.content_w);
  const auto y_taps = build_taps(h, t.pad_y, t.content_h);

  uint8_t* geo_invalid_ptr = geo_invalid.bytes.data();
  uint8_t* geo_sky_ptr = geo_sky.bytes.data();
  uint8_t* geo_st_ptr = geo_see_through.bytes.data();
  for (int y = 0; y < h; ++y) {
    const auto& yt = y_taps[size_t(y)];
    const size_t y0_row = size_t(yt.i0) * size_t(isize);
    const size_t y1_row = size_t(yt.i1) * size_t(isize);
    const float wy0 = yt.w0, wy1 = yt.w1;
    const float* sky_r0 = sky_ptr + y0_row;
    const float* sky_r1 = sky_ptr + y1_row;
    const float* st_r0 = st_ptr ? (st_ptr + y0_row) : nullptr;
    const float* st_r1 = st_ptr ? (st_ptr + y1_row) : nullptr;
    const float* val_r0 = val_ptr + y0_row;
    const float* val_r1 = val_ptr + y1_row;
    const float* ld_r0 = ld_ptr + y0_row;
    const float* ld_r1 = ld_ptr + y1_row;
    const float* n_r0 = n_ptr + y0_row * 3;
    const float* n_r1 = n_ptr + y1_row * 3;
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!need_geo_masks && !allowed_ptr[i])
        continue;
      const float* r_cv = rays_ptr + 3 * i;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      const auto& xt = x_taps[size_t(x)];
      const float wx0 = xt.w0, wx1 = xt.w1;
      const int x0 = xt.i0, x1 = xt.i1;
      const float p_sky =
          wy0 * (wx0 * sky_r0[x0] + wx1 * sky_r0[x1]) + wy1 * (wx0 * sky_r1[x0] + wx1 * sky_r1[x1]);
      const float p_st = st_ptr ? (wy0 * (wx0 * st_r0[x0] + wx1 * st_r0[x1]) +
                                   wy1 * (wx0 * st_r1[x0] + wx1 * st_r1[x1]))
                                : 0.f;
      const bool is_sky = std::isfinite(p_sky) && p_sky >= 0.5f;
      if (need_geo_masks && is_sky)
        geo_sky_ptr[i] = 255;
      if (std::isfinite(p_st) && p_st >= GeoSeeThroughThreshold && !is_sky)
        geo_st_ptr[i] = 255;
      if (is_sky) {
        if (need_geo_masks)
          geo_invalid_ptr[i] = 255;
        continue;
      }
      const float p_val =
          wy0 * (wx0 * val_r0[x0] + wx1 * val_r0[x1]) + wy1 * (wx0 * val_r1[x0] + wx1 * val_r1[x1]);
      const bool finite_probs = std::isfinite(p_sky) && std::isfinite(p_val);
      const float conf = finite_probs ? std::min(p_val, 1.f - p_sky) : 0.f;
      if (!finite_probs || conf < 0.5f) {
        if (need_geo_masks)
          geo_invalid_ptr[i] = 255;
        continue;
      }
      const float ld_val =
          wy0 * (wx0 * ld_r0[x0] + wx1 * ld_r0[x1]) + wy1 * (wx0 * ld_r1[x0] + wx1 * ld_r1[x1]);
      const float w00 = wx0 * wy0, w10 = wx1 * wy0, w01 = wx0 * wy1, w11 = wx1 * wy1;
      const float* p00 = n_r0 + size_t(x0) * 3;
      const float* p10 = n_r0 + size_t(x1) * 3;
      const float* p01 = n_r1 + size_t(x0) * 3;
      const float* p11 = n_r1 + size_t(x1) * 3;
      Eigen::Vector3f n(w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0],
                        w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1],
                        w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]);
      const float n_norm = n.norm();
      if (!std::isfinite(ld_val) || !std::isfinite(n_norm) || !(n_norm > 1e-6f)) {
        if (need_geo_masks)
          geo_invalid_ptr[i] = 255;
        continue;
      }

      const float d = std::exp(std::clamp(ld_val + log_shift, -10.f, 11.f));
      if (!std::isfinite(d) || !(d > 0.f)) {
        if (need_geo_masks)
          geo_invalid_ptr[i] = 255;
        continue;
      }
      raw_dist[i] = d;
      geo_valid_flag[i] = 1;
      ++valid_geo_pixels;

      if (allowed_ptr[i]) {
        n *= (1.f / n_norm);
        const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);
        if (n.dot(r_exp) > 0.f)
          n = -n;
        blended_normals[i] = n;
        has_normal[i] = 1;
      }
    }
  }

  std::vector<Eigen::Vector3f> decoded_las_n;
  std::vector<uint8_t> decoded_las_n_valid;
  if (las_clean_ptr && las_normal_codes && las_normal_codes->size() == pixels) {
    decoded_las_n.assign(pixels, Eigen::Vector3f::Zero());
    decoded_las_n_valid.assign(pixels, 0);
    for (size_t i = 0; i < pixels; ++i) {
      const uint32_t code = (*las_normal_codes)[i];
      if (!allowed_ptr[i] || !(las_clean_ptr[i] > 0.f) || code == 0u)
        continue;
      const Eigen::Vector3f n = DecodeOctahedralNormal(code);
      if (n[0] != 0.f || n[1] != 0.f || n[2] != 0.f) {
        decoded_las_n[i] = n;
        decoded_las_n_valid[i] = 1;
      }
    }
  }
  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;

  // Single per-frame median LAS scale fit on non-blind normal-consistent pixels.
  // Nominal range [0.20, 4.0] covers standard scenes; close-up / scale-ambiguous tunnels where
  // LiDAR is strictly closer than monocular (a in [0.05, 0.20)) are accepted only when relative
  // 3D shape self-verifies tightly (>= 1024 normal-consistent pixels, >= 70% inliers, log MAD <= 0.22).
  // Upper bound stays strictly 4.0 to block through-glass laser penetration (d_las >> raw_dist).
  double aligned_scale = 1.0;
  bool las_aligned = false;
  std::string scale_regime = "rejected";
  double extended_scale_inlier_share = 0.0;
  double extended_scale_log_mad = 0.0;
  if (las_clean_ptr) {
    std::vector<double> ratios;
    ratios.reserve(pixels / 4);
    size_t normal_confirmed_samples = 0;
    for (size_t i = 0; i < pixels; ++i) {
      if (!allowed_ptr[i] || geo_st_ptr[i] || (rgb_blind_ptr && rgb_blind_ptr[i]) ||
          !geo_valid_flag[i] || !(raw_dist[i] > 0.05f))
        continue;
      const float d_las = las_clean_ptr[i];
      if (!(d_las > 0.f))
        continue;
      const bool has_valid_pair_n =
          have_las_normals && decoded_las_n_valid[i] && has_normal[i];
      if (has_valid_pair_n && decoded_las_n[i].dot(blended_normals[i]) < LasNormalAgreeMinCos)
        continue;
      if (has_valid_pair_n)
        ++normal_confirmed_samples;
      ratios.push_back(double(d_las) / double(raw_dist[i]));
    }
    if (ratios.size() >= MinimumFrameLasSamples) {
      double a_scale = QuantileInPlace(ratios, 0.5);
      if (std::isfinite(a_scale) && a_scale >= FrameScaleMin && a_scale <= FrameScaleMax) {
        aligned_scale = a_scale;
        las_aligned = true;
        scale_regime = "nominal";
        // If a skewed/bimodal ratio distribution (e.g. dense multi-layer foliage penetration)
        // pulls the median off the dominant coherent surface (< 50% inliers), refine with a 1D
        // sliding-window consensus mode inside [FrameScaleMin, FrameScaleMax].
        if (ratios.size() >= ConsensusModeMinInliers) {
          const double inv_a = 1.0 / a_scale;
          size_t med_inliers = 0;
          for (const double r : ratios) {
            const double lr = std::log(r * inv_a);
            if (lr >= double(LasVerifyMinLogRatio) && lr <= double(LasVerifyMaxLogRatio))
              ++med_inliers;
          }
          if (med_inliers * 2 < ratios.size()) {
            constexpr double kBinW = 0.05;
            const double kLo = std::log(FrameScaleMin) - 1.0;
            const double kHi = std::log(FrameScaleMax) + 1.0;
            const int n_bins = int(std::ceil((kHi - kLo) / kBinW));
            std::vector<size_t> hist(size_t(n_bins), 0);
            for (const double r : ratios) {
              if (r <= 0.0)
                continue;
              const int b = int(std::floor((std::log(r) - kLo) / kBinW));
              if (b >= 0 && b < n_bins)
                ++hist[size_t(b)];
            }
            const int b_min_center = std::max(0, int(std::floor((std::log(FrameScaleMin) - kLo) / kBinW)));
            const int b_max_center = std::min(n_bins - 1, int(std::floor((std::log(FrameScaleMax) - kLo) / kBinW)));
            const int win_lo = int(std::floor(double(LasVerifyMinLogRatio) / kBinW));
            const int win_hi = int(std::ceil(double(LasVerifyMaxLogRatio) / kBinW));
            int best_c = -1;
            size_t best_cnt = 0;
            for (int c = b_min_center; c <= b_max_center; ++c) {
              size_t cnt = 0;
              const int lo = std::max(0, c + win_lo);
              const int hi = std::min(n_bins - 1, c + win_hi);
              for (int b = lo; b <= hi; ++b)
                cnt += hist[size_t(b)];
              if (cnt > best_cnt) {
                best_cnt = cnt;
                best_c = c;
              }
            }
            if (best_c >= 0 && best_cnt >= ConsensusModeMinInliers &&
                double(best_cnt) >= ConsensusModeMinGainRatio * double(med_inliers)) {
              const double c_log = kLo + (double(best_c) + 0.5) * kBinW;
              std::vector<double> mode_inliers;
              mode_inliers.reserve(best_cnt);
              for (const double r : ratios) {
                const double lr = std::log(r) - c_log;
                if (lr >= double(LasVerifyMinLogRatio) && lr <= double(LasVerifyMaxLogRatio))
                  mode_inliers.push_back(r);
              }
              if (mode_inliers.size() >= ConsensusModeMinInliers) {
                const double a_mode = QuantileInPlace(mode_inliers, 0.5);
                if (std::isfinite(a_mode) && a_mode >= FrameScaleMin && a_mode <= FrameScaleMax) {
                  size_t exact_inliers = 0;
                  const double inv_m = 1.0 / a_mode;
                  for (const double r : ratios) {
                    const double lr = std::log(r * inv_m);
                    if (lr >= double(LasVerifyMinLogRatio) && lr <= double(LasVerifyMaxLogRatio))
                      ++exact_inliers;
                  }
                  if (exact_inliers >= ConsensusModeMinInliers &&
                      double(exact_inliers) >= ConsensusModeMinGainRatio * double(med_inliers)) {
                    aligned_scale = a_mode;
                    scale_regime = "consensus_mode";
                  }
                }
              }
            }
          }
        }
      } else if (std::isfinite(a_scale) && a_scale >= FrameScaleExtendedMin &&
                 a_scale < FrameScaleMin &&
                 normal_confirmed_samples >= ExtendedScaleMinSamples) {
        const double inv_a = 1.0 / a_scale;
        size_t inliers = 0;
        std::vector<double> abs_log_res;
        abs_log_res.reserve(ratios.size());
        for (const double r : ratios) {
          const double lr = std::log(r * inv_a);
          if (lr >= double(LasVerifyMinLogRatio) && lr <= double(LasVerifyMaxLogRatio))
            ++inliers;
          abs_log_res.push_back(std::abs(lr));
        }
        extended_scale_inlier_share = double(inliers) / double(ratios.size());
        extended_scale_log_mad = QuantileInPlace(abs_log_res, 0.5);
        if (extended_scale_inlier_share >= ExtendedScaleMinInlierShare &&
            extended_scale_log_mad <= ExtendedScaleMaxLogMad) {
          aligned_scale = a_scale;
          las_aligned = true;
          scale_regime = "extended_closeup";
        }
      }
    }
  }

  std::vector<float> merged(pixels, 0.f);
  const float scale_f = float(aligned_scale);
  for (size_t i = 0; i < pixels; ++i) {
    if (geo_valid_flag[i])
      merged[i] = scale_f * raw_dist[i];
  }

  // Pixel-wise verification of raw cleaned LAS depths (zero interpolation, zero bilateral fill).
  size_t candidate_las_pixels = 0;
  size_t verified_pixels = 0;
  size_t blind_bypass_pixels = 0;
  size_t see_through_las_excluded = 0;
  Image verified_las = Image::Create(w, h, 1, PixelType::F32, true);
  if (las_clean_ptr) {
    float* ver_ptr = verified_las.Data<float>();
    for (int y = 0; y < h; ++y) {
      const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * size_t(w) + size_t(x);
        if (!allowed_ptr[i])
          continue;
        const float d_las = las_clean_ptr[i];
        if (!(d_las >= 0.20f && d_las <= 60.0f) || !std::isfinite(d_las))
          continue;
        const bool is_see_through = geo_st_ptr[i] != 0;
        if (is_see_through) {
          // On transparent/see-through glass surfaces, block rgb_blind glare bypass and reject
          // through-glass reflections/depth mismatches (excluding rejected glass returns from
          // candidate_las_pixels), while preserving 3D parallax where LAS and monocular geometry
          // strictly agree (clear glass looking straight through to real exterior/interior scenes).
          const bool is_blind = rgb_blind_ptr && rgb_blind_ptr[i] != 0;
          bool st_ok = false;
          if (!is_blind && las_aligned && geo_valid_flag[i] && std::isfinite(merged[i]) &&
              merged[i] > 0.05f) {
            const bool norm_ok =
                !(have_las_normals && decoded_las_n_valid[i] && has_normal[i]) ||
                decoded_las_n[i].dot(blended_normals[i]) >= SeeThroughNormalAgreeMinCos;
            const float log_r = std::log(d_las / merged[i]);
            if (norm_ok && std::abs(log_r) <= SeeThroughMaxAbsLogRatio)
              st_ok = true;
          }
          if (!st_ok) {
            ++see_through_las_excluded;
            continue;
          }
          ++candidate_las_pixels;
          ver_ptr[i] = d_las;
          ++verified_pixels;
          continue;
        }
        ++candidate_las_pixels;
        const bool is_blind = rgb_blind_ptr && rgb_blind_ptr[i] != 0;
        if (is_blind) {
          if (have_las_normals && decoded_las_n_valid[i]) {
            const float* r_cv = rays_ptr + 3 * i;
            const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);
            if (-(decoded_las_n[i].dot(r_exp)) < BlindLasMinIncidenceCos)
              continue;
          }
          const float tol = std::max(0.10f, 0.08f * d_las);
          const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
          int n_coh = 0;
          for (int yy = y0; yy <= y1 && n_coh < BlindLasMinCoherentNeighbors; ++yy) {
            const size_t row = size_t(yy) * size_t(w);
            for (int xx = x0; xx <= x1 && n_coh < BlindLasMinCoherentNeighbors; ++xx) {
              const size_t q = row + size_t(xx);
              if (q == i)
                continue;
              const float d_q = las_clean_ptr[q];
              if (d_q > 0.f && std::abs(d_q - d_las) <= tol)
                ++n_coh;
            }
          }
          if (n_coh < BlindLasMinCoherentNeighbors)
            continue;
          ver_ptr[i] = d_las;
          ++verified_pixels;
          ++blind_bypass_pixels;
          continue;
        }
        if (!las_aligned)
          continue;
        if (!geo_valid_flag[i] || !std::isfinite(merged[i]) || !(merged[i] > 0.05f))
          continue;
        if (have_las_normals && decoded_las_n_valid[i] && has_normal[i] &&
            decoded_las_n[i].dot(blended_normals[i]) < LasNormalAgreeMinCos)
          continue;
        const float log_r = std::log(d_las / merged[i]);
        if (log_r < LasVerifyMinLogRatio || log_r > LasVerifyMaxLogRatio)
          continue;
        ver_ptr[i] = d_las;
        ++verified_pixels;
      }
    }
  }
  const double verified_ratio =
      candidate_las_pixels > 0 ? double(verified_pixels) / double(candidate_las_pixels) : 0.0;
  const bool frame_depth_valid =
      (las_aligned || blind_bypass_pixels >= MinFrameVerifiedLasPixels) &&
      verified_pixels >= MinFrameVerifiedLasPixels && verified_ratio >= MinFrameVerifiedLasRatio;
  if (!frame_depth_valid) {
    std::memset(verified_las.Data<float>(), 0, verified_las.ByteSize());
    verified_pixels = 0;
    blind_bypass_pixels = 0;
  }

  const float* verified_las_ptr = frame_depth_valid ? verified_las.Data<float>() : nullptr;
  const NormalFusionStats normal_fusion =
      FuseLasNormals(w, h, lens.rays, allowed_ptr, verified_las_ptr, rgb_blind_ptr, decoded_las_n,
                     decoded_las_n_valid, merged, geo_valid_flag, has_normal, blended_normals);

  MonocularSsiResult out;
  out.depth_u16 = Image::Create(w, h, 1, PixelType::U16, true);
  out.normal_rgb = Image::Create(w, h, 3, PixelType::U8, true);
  out.geo_invalid = std::move(geo_invalid);
  out.geo_sky = std::move(geo_sky);
  out.geo_see_through = std::move(geo_see_through);
  out.metric_depth = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    float* md_row = out.metric_depth.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (geo_valid_flag[i] && std::isfinite(merged[i]) && merged[i] > 0.f)
        md_row[x] = merged[i];
    }
  }
  out.verified_las_depth = std::move(verified_las);
  out.median_logd = median_logd;
  out.log_scale = double(estimate.log_scale);
  out.aligned_scale = aligned_scale;
  out.las_aligned = las_aligned;

  if (frame_depth_valid) {
    const float* vptr = out.verified_las_depth.Data<float>();
    std::vector<double> valid_depths;
    valid_depths.reserve(verified_pixels);
    for (size_t i = 0; i < pixels; ++i) {
      if (vptr[i] > 0.f && std::isfinite(vptr[i]))
        valid_depths.push_back(double(vptr[i]));
    }
    if (valid_depths.size() >= MinFrameVerifiedLasPixels) {
      const auto d_qs = QuantilesInPlace<2>(valid_depths, {0.001, 0.999});
      const double min_d = std::max(0.05, d_qs[0]);
      const double max_d = std::max(min_d + 1e-3, d_qs[1]);
      out.min_distance = min_d;
      out.max_distance = max_d;
      const double denom = std::max(max_d - min_d, 1e-6);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          const size_t i = size_t(y) * size_t(w) + size_t(x);
          const float dv = vptr[i];
          if (!(dv > 0.f) || !std::isfinite(dv))
            continue;
          const double clamped = std::clamp(double(dv), min_d, max_d);
          const double normalized = 0.02 + 0.98 * ((clamped - min_d) / denom);
          out.depth_u16.At<uint16_t>(y, x) =
              uint16_t(std::clamp(std::lround(normalized * 65535.0), 1311L, 65535L));
        }
    }
  }

  const auto encode_norm = [](double v) -> uint8_t {
    return uint8_t(std::clamp(std::lround(127.5 * (v + 1.0)), 0L, 255L));
  };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!allowed_ptr[i] || !has_normal[i])
        continue;
      const auto& n = blended_normals[i];
      uint8_t* rgb = &out.normal_rgb.At<uint8_t>(y, x, 0);
      rgb[0] = encode_norm(n[2]);
      rgb[1] = encode_norm(n[1]);
      rgb[2] = encode_norm(n[0]);
    }

  out.report = {{"min_distance_m", out.min_distance},
                {"max_distance_m", out.max_distance},
                {"valid_pixels", valid_geo_pixels},
                {"median_logd", median_logd},
                {"log_scale", double(estimate.log_scale)},
                {"aligned_scale", aligned_scale},
                {"las_aligned", las_aligned},
                {"las_alignment",
                 {{"candidate_las_pixels", candidate_las_pixels},
                  {"verified_las_pixels", verified_pixels},
                  {"blind_bypass_las_pixels", blind_bypass_pixels},
                  {"see_through_las_excluded", see_through_las_excluded},
                  {"verified_ratio", verified_ratio},
                  {"las_aligned", las_aligned},
                  {"scale_regime", scale_regime},
                  {"extended_scale_inlier_share", extended_scale_inlier_share},
                  {"extended_scale_log_mad", extended_scale_log_mad},
                  {"frame_depth_valid", frame_depth_valid}}},
                {"las_normal_fusion",
                 {{"las_normal_pixels", normal_fusion.las_normal_pixels},
                  {"fused_pixels", normal_fusion.fused_pixels},
                  {"blind_fused_pixels", normal_fusion.blind_fused_pixels},
                  {"mean_weight", normal_fusion.mean_weight},
                  {"median_angle_before_deg", normal_fusion.median_angle_before_deg},
                  {"p90_angle_before_deg", normal_fusion.p90_angle_before_deg},
                  {"median_angle_after_deg", normal_fusion.median_angle_after_deg}}}};
  return out;
}
}  // namespace geosun
