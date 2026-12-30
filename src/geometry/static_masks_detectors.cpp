#include "geometry/static_masks_internal.h"
#include "gpu/device.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/photometric_norm_cuda.h"
#include "io/raw_jpeg_cache.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace geosun::static_masks_internal {
namespace {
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
  Image depth_mm = Image::Create(gw, gh, 1, PixelType::U16, true);
  for (int y = 0; y < gh; ++y) {
    const float* src = depth_out.Row<float>(y);
    uint16_t* dst = depth_mm.Row<uint16_t>(y);
    for (int x = 0; x < gw; ++x)
      dst[x] = PhotoDepthToMm(src[x]);
  }
  depth_out_img = std::move(depth_mm);
  smooth_out_img = std::move(smooth_out);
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
}  // namespace

void BuildDiffuseDepth(const Image& depth_1024, int dw, int dh, Image& depth_mm_out,
                       BitMask2D& bimodal_out) {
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
  // 3x3 foreground guard cleans 1-px sparse-LAS poke-through leaks without 5x5 halo bloat.
  const Image las_min = Erode(las_inf, 3, 3, MorphShape::Rect, BorderMode::Replicate, 1e9);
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

  Image pooled = Image::Create(dw, dh, 1, PixelType::F32, true);
  BitMask2D bimodal = BitMask2D::Create(dw, dh);
  std::vector<float> block_vals;
  block_vals.reserve(16);
  for (int gy = 0; gy < dh; ++gy) {
    const int y0 = (gy * h1024) / dh;
    const int y1 = std::max(y0 + 1, ((gy + 1) * h1024) / dh);
    float* dst = pooled.Row<float>(gy);
    for (int gx = 0; gx < dw; ++gx) {
      const int x0 = (gx * w1024) / dw;
      const int x1 = std::max(x0 + 1, ((gx + 1) * w1024) / dw);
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
        bimodal.Set(gy, gx);
      // Majority median eliminates nearest-corner oblique-surface bias and matches the
      // dominant surface contributing to the Area-downsampled pixel RGB.
      const size_t mid = block_vals.size() / 2;
      std::nth_element(block_vals.begin(), block_vals.begin() + std::ptrdiff_t(mid),
                       block_vals.end());
      dst[gx] = block_vals[mid];
    }
  }

  // Conservative 1-pixel hole fill where >= 5 neighbors agree smoothly.
  Image depth_m = pooled;
  float nbrs[8];
  for (int y = 1; y < dh - 1; ++y) {
    const float* r_prev = pooled.Row<float>(y - 1);
    const float* r_cur = pooled.Row<float>(y);
    const float* r_next = pooled.Row<float>(y + 1);
    float* dst = depth_m.Row<float>(y);
    for (int x = 1; x < dw - 1; ++x) {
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

  Image depth_mm = Image::Create(dw, dh, 1, PixelType::U16, true);
  for (int y = 0; y < dh; ++y) {
    const float* src = depth_m.Row<float>(y);
    uint16_t* dst = depth_mm.Row<uint16_t>(y);
    for (int x = 0; x < dw; ++x)
      dst[x] = PhotoDepthToMm(src[x]);
  }
  depth_mm_out = std::move(depth_mm);
  bimodal_out = std::move(bimodal);
}

void BuildPhotoView(Context& context, uint32_t id, const Image& full_mask,
                    const Image& depth_1024) {
  const uint32_t cid = context.model.images[id].camera;
  const auto& grid = context.photo_grids[cid];
  const auto& dgrid = context.diffuse_grids[cid];
  PhotometricViewData data;
  PhotoView view;
  Image depth_smooth;
  CleanAndDownsampleLasDepth(depth_1024, grid.width, grid.height, data.depth_mm, depth_smooth);
  BuildDiffuseDepth(depth_1024, dgrid.width, dgrid.height, view.diffuse_depth_mm,
                    view.diffuse_bimodal);

  const int min_w = std::max(grid.width, dgrid.width);
  const int min_h = std::max(grid.height, dgrid.height);
  const Image& full_domain = context.full_domains[cid];
  Image gray_bgr;
  Image small_bgr;
  bool used_gpu = false;
  if (context.nvjpeg_pool && IsJpegPath(context.scene.images[id].source)) {
    const auto raw_bytes = ReadImageBytesCachedShared(context.scene.images[id].source);
    auto slot = context.nvjpeg_pool->AcquireSlot();
    int full_w = 0, full_h = 0;
    uint8_t* d_rgb = nullptr;
    context.nvjpeg_pool->DecodeToDeviceRgb(*slot, raw_bytes->data(), raw_bytes->size(), full_w,
                                           full_h, d_rgb);
    if (full_w <= 0 || full_h <= 0)
      throw std::runtime_error("Invalid decoded photo size for photometric mask: " +
                               context.scene.images[id].name);
    int q_w = std::max(1, (full_w + 3) / 4);
    int q_h = std::max(1, (full_h + 3) / 4);
    if (q_w < min_w || q_h < min_h) {
      q_w = full_w;
      q_h = full_h;
    }
    auto scratch = context.gpu_scratch.Acquire();
    struct ScratchRelease {
      GpuScratchPool& pool;
      std::unique_ptr<GpuScratchItem> item;
      StreamHandle stream{};
      bool completed = false;
      ~ScratchRelease() {
        if (!item)
          return;
        bool sync_ok = true;
        if (!completed) {
          try {
            SynchronizeStream(stream);
          } catch (...) {
            sync_ok = false;
          }
        }
        if (sync_ok && !HasFatalCudaError())
          pool.Release(std::move(item));
      }
    } scratch_guard{context.gpu_scratch, std::move(scratch), slot.Stream(), false};
    auto ensure_buf = [](std::unique_ptr<DeviceBuffer>& buf, size_t bytes) {
      if (!buf || buf->bytes < bytes)
        buf = std::make_unique<DeviceBuffer>(bytes);
    };
    const size_t diff_bytes = size_t(dgrid.width) * size_t(dgrid.height) * 3u;
    const size_t photo_bytes = size_t(grid.width) * size_t(grid.height) * 3u;
    const size_t qgray_bytes = size_t(q_w) * size_t(q_h);
    ensure_buf(scratch_guard.item->a, diff_bytes);
    ensure_buf(scratch_guard.item->b, photo_bytes);
    ensure_buf(scratch_guard.item->c, qgray_bytes);
    ensure_buf(scratch_guard.item->e, kSharpnessHistScratchBytes);
    ensure_buf(scratch_guard.item->f, sizeof(GpuSharpnessResult));

    const uint8_t* d_valid_bits = nullptr;
    int valid_w = 0;
    int valid_h = 0;
    if (q_w >= 8 && q_h >= 8) {
      valid_w = (q_w - 5) / 2;
      valid_h = (q_h - 5) / 2;
      const size_t bit_bytes = (size_t(valid_w) * size_t(valid_h) + 7u) / 8u;
      scratch_guard.item->h_bits.assign(bit_bytes, 0u);
      scratch_guard.item->sx_map.resize(size_t(valid_w));
      const double sx_scale = double(full_mask.width) / double(q_w);
      const double sy_scale = double(full_mask.height) / double(q_h);
      for (int lx = 0; lx < valid_w; ++lx)
        scratch_guard.item->sx_map[size_t(lx)] =
            std::min(int(std::floor(double(3 + 2 * lx) * sx_scale)), full_mask.width - 1);
      for (int ly = 0; ly < valid_h; ++ly) {
        const int sy =
            std::min(int(std::floor(double(3 + 2 * ly) * sy_scale)), full_mask.height - 1);
        const uint8_t* mrow = full_mask.Row<uint8_t>(sy);
        const uint8_t* drow = full_domain.Row<uint8_t>(sy);
        const size_t row_base = size_t(ly) * size_t(valid_w);
        for (int lx = 0; lx < valid_w; ++lx) {
          const int sx = scratch_guard.item->sx_map[size_t(lx)];
          if (mrow[sx] == 255 && drow[sx] != 0) {
            const size_t bit_idx = row_base + size_t(lx);
            scratch_guard.item->h_bits[bit_idx >> 3] |= uint8_t(1u << (bit_idx & 7));
          }
        }
      }
      ensure_buf(scratch_guard.item->d, bit_bytes);
      CopyH2DAsync(scratch_guard.item->d->data, scratch_guard.item->h_bits.data(), bit_bytes,
                   slot.Stream());
      d_valid_bits = static_cast<const uint8_t*>(scratch_guard.item->d->data);
    }

    LaunchStaticMasksPass1DownsampleAndSharpnessCuda(
        d_rgb, full_w, full_h, dgrid.width, dgrid.height, grid.width, grid.height, q_w, q_h,
        static_cast<uint8_t*>(scratch_guard.item->a->data),
        static_cast<uint8_t*>(scratch_guard.item->b->data),
        static_cast<uint8_t*>(scratch_guard.item->c->data), d_valid_bits, valid_w, valid_h,
        BlurMinEdges, static_cast<uint32_t*>(scratch_guard.item->e->data),
        static_cast<GpuSharpnessResult*>(scratch_guard.item->f->data), slot.Stream());
    view.diffuse_bgr = Image::Create(dgrid.width, dgrid.height, 3, PixelType::U8, false);
    small_bgr = Image::Create(grid.width, grid.height, 3, PixelType::U8, false);
    GpuSharpnessResult sharp_out{};
    CopyD2HAsync(view.diffuse_bgr.bytes.data(), scratch_guard.item->a->data, diff_bytes,
                 slot.Stream());
    CopyD2HAsync(small_bgr.bytes.data(), scratch_guard.item->b->data, photo_bytes, slot.Stream());
    CopyD2HAsync(&sharp_out, scratch_guard.item->f->data, sizeof(sharp_out), slot.Stream());
    SynchronizeStream(slot.Stream());
    scratch_guard.completed = true;
    view.sharpness_p80 = sharp_out.sharpness_p80;
    used_gpu = true;
  }
  if (!used_gpu) {
    Image bgr = ReadImage(context.scene.images[id].source, ImageReadMode::ColorQuarter);
    if (bgr.Empty() || bgr.channels != 3 || bgr.width < min_w || bgr.height < min_h)
      bgr = ReadImage(context.scene.images[id].source, ImageReadMode::Color);
    if (bgr.Empty() || bgr.channels != 3)
      throw std::runtime_error("Invalid photo channels for photometric mask: " +
                               context.scene.images[id].name);
    if (bgr.height >= 8 && bgr.width >= 8)
      gray_bgr = BgrToGray(bgr);
    view.diffuse_bgr = Resize(bgr, dgrid.width, dgrid.height, ResizeMode::Area);
    small_bgr = Resize(bgr, grid.width, grid.height, ResizeMode::Area);
  }
  if (!gray_bgr.Empty() && gray_bgr.height >= 8 && gray_bgr.width >= 8) {
    const Image static_sharp =
        SampleMaskPredicateNearest(full_mask, &full_domain, 255, true, gray_bgr.width,
                                   gray_bgr.height);
    Image gray_f = Image::Create(gray_bgr.width, gray_bgr.height, 1, PixelType::F32, false);
    float* gp = gray_f.Data<float>();
    for (size_t i = 0; i < gray_bgr.Pixels(); ++i)
      gp[i] = float(gray_bgr.bytes[i]) * (1.0f / 255.0f);
    std::vector<float> ratios;
    ratios.reserve(size_t((gray_bgr.height / 2) * (gray_bgr.width / 2)) / 8);
    for (int y = 3; y < gray_bgr.height - 3; y += 2) {
      const float* r_m3 = gray_f.Row<float>(y - 3);
      const float* r_m1 = gray_f.Row<float>(y - 1);
      const float* row = gray_f.Row<float>(y);
      const float* r_p1 = gray_f.Row<float>(y + 1);
      const float* r_p3 = gray_f.Row<float>(y + 3);
      const uint8_t* sp = static_sharp.Row<uint8_t>(y);
      for (int x = 3; x < gray_bgr.width - 3; x += 2) {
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
  data.flags = Image::Create(grid.width, grid.height, 1, PixelType::U8, true);
  Image rgb_f = Image::Create(grid.width, grid.height, 3, PixelType::F32, false);
  for (int y = 0; y < grid.height; ++y) {
    const uint8_t* sp = small_bgr.Row<uint8_t>(y);
    uint8_t* flp = data.flags.Row<uint8_t>(y);
    float* fp = rgb_f.Row<float>(y);
    for (int x = 0; x < grid.width; ++x) {
      const uint8_t b = sp[3 * x], g = sp[3 * x + 1], r = sp[3 * x + 2];
      if (float(std::max({b, g, r})) / 255.0f >= kPhotoMaxSatSrgbThresh)
        flp[x] |= kPhotoFlagMaxSat;
      fp[3 * x] = float(b) / 255.0f;
      fp[3 * x + 1] = float(g) / 255.0f;
      fp[3 * x + 2] = float(r) / 255.0f;
    }
  }
  rgb_f = GaussianBlurF32(rgb_f, 3, 3, 0.7);

  Image lum_srgb = Image::Create(grid.width, grid.height, 1, PixelType::F32, false);
  data.rgb_srgb_u16 = Image::Create(grid.width, grid.height, 3, PixelType::U16, false);
  for (int y = 0; y < grid.height; ++y) {
    const float* sp = rgb_f.Row<float>(y);
    float* ps = lum_srgb.Row<float>(y);
    uint16_t* dst16 = data.rgb_srgb_u16.Row<uint16_t>(y);
    for (int x = 0; x < grid.width; ++x) {
      const float b = std::clamp(sp[3 * x], 0.f, 1.f);
      const float g = std::clamp(sp[3 * x + 1], 0.f, 1.f);
      const float r = std::clamp(sp[3 * x + 2], 0.f, 1.f);
      ps[x] = 0.114f * b + 0.587f * g + 0.299f * r;
      dst16[3 * x] = SrgbFloatToU16(r);
      dst16[3 * x + 1] = SrgbFloatToU16(g);
      dst16[3 * x + 2] = SrgbFloatToU16(b);  // RGB order
    }
  }
  Image gx, gy;
  Sobel3x3F32(lum_srgb, gx, gy);
  const Image grad_srgb = MagnitudeF32(gx, gy);

  const Image& grid_domain = grid.domain;
  const Image static_resized =
      DownsampleMaskPredicateArea(full_mask, &full_domain, 255, true, grid.width, grid.height);
  const Image sky_resized =
      DownsampleMaskPredicateArea(full_mask, &full_domain, 128, true, grid.width, grid.height);
  for (int y = 0; y < grid.height; ++y) {
    const uint8_t* dp = grid_domain.Row<uint8_t>(y);
    const uint8_t* stp = static_resized.Row<uint8_t>(y);
    const uint8_t* skp = sky_resized.Row<uint8_t>(y);
    const uint8_t* dsm = depth_smooth.Row<uint8_t>(y);
    const float* gp = grad_srgb.Row<float>(y);
    uint8_t* flp = data.flags.Row<uint8_t>(y);
    for (int x = 0; x < grid.width; ++x) {
      uint8_t f = flp[x];
      if (dp[x] && stp[x] >= 252)
        f |= kPhotoFlagStatic;
      if (dsm[x])
        f |= kPhotoFlagDepthSmooth;
      if (gp[x] < float(kPhotoMaxSeedGrad))
        f |= kPhotoFlagLowSeedGrad;
      if (gp[x] < float(kPhotoMaxTrackGrad))
        f |= kPhotoFlagLowTrackGrad;
      if (dp[x] && skp[x] >= 128)
        f |= kPhotoFlagRawSky;
      flp[x] = f;
    }
  }

  context.photo_data[id] = std::move(data);
  context.photo_views[id] = std::move(view);
}

void DetectFixedRigOccluders(Context& context, const std::vector<uint32_t>& written) {
  for (int c = 0; c < 2; ++c) {
    std::vector<uint32_t> cam_ids;
    for (const uint32_t id : written) {
      if (context.model.images[id].camera == uint32_t(c) &&
          !context.photo_data[id].rgb_srgb_u16.Empty())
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
    Image lum = Image::Create(pg.width, pg.height, 1, PixelType::F32, false);
    Image gx, gy;
    for (const uint32_t id : selected) {
      const Image& rgb16 = context.photo_data[id].rgb_srgb_u16;
      for (int y = 0; y < pg.height; ++y) {
        const uint16_t* rp = rgb16.Row<uint16_t>(y);
        float* lp = lum.Row<float>(y);
        for (int x = 0; x < pg.width; ++x)
          lp[x] = SrgbU16Luminance(rp + 3 * x);
      }
      Sobel3x3F32(lum, gx, gy);
      const Image gn = MagnitudeF32(gx, gy);
      AddF32InPlace(sum_gx, gx);
      AddF32InPlace(sum_gy, gy);
      AddF32InPlace(sum_gn, gn);
    }

    // Sobel3x3F32 computes the unnormalized 3x3 kernel (ramp slope 1 -> magnitude 8);
    // divide by 8 so RigMinGradNorm and RigCohEps operate on unit per-pixel gradient scale.
    const float inv_n = 1.0f / (8.0f * float(selected.size()));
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
    if (context.rig_masks[cid].Empty() || context.photo_data[id].flags.Empty())
      continue;
    uint8_t* fp = context.photo_data[id].flags.Data<uint8_t>();
    const uint8_t* rp = context.rig_masks[cid].Data<uint8_t>();
    const size_t n = context.photo_data[id].flags.Pixels();
    for (size_t i = 0; i < n; ++i)
      if (rp[i])
        fp[i] &= uint8_t(~kPhotoFlagStatic);
  }
}

void DetectPhotometricTransients(Context& context, const std::vector<uint32_t>& written,
                                 int workers) {
  const auto started = Clock::now();
  if (written.size() < 2) {
    for (const uint32_t id : written) {
      context.photo_data[id].rgb_srgb_u16 = {};
      context.photo_data[id].flags = {};
      context.photo_views[id].diffuse_bgr = {};
      context.photo_views[id].diffuse_bimodal = {};
      context.photo_views[id].diffuse_depth_mm = {};
    }
    return;
  }

  if (!context.keep_sky) {
    for (const uint32_t id : written) {
      auto& flags = context.photo_data[id].flags;
      if (flags.Empty())
        continue;
      uint8_t* fp = flags.Data<uint8_t>();
      const size_t n = flags.Pixels();
      for (size_t i = 0; i < n; ++i)
        if (fp[i] & kPhotoFlagRawSky)
          fp[i] |= kPhotoFlagStatic;
    }
  }

  context.photo_cal = SolvePhotometricCalibration(
      context.scene, context.model, context.motion, written, context.rotations,
      context.translations, context.centers, context.seconds, context.photo_grids,
      context.photo_data, workers);

  // Motion-blur weights depend solely on per-frame static-edge sharpness and angular velocity,
  // independent of whether ambient/active photometric calibration passed holdout gates.
  {
    Json blur_report;
    ComputeMotionBlurWeights(context, written, blur_report);
    context.photo_cal.report["motion_blur"] = std::move(blur_report);
  }

  if (context.photo_cal.calibrated) {
    PlanSafeHomogenization(context.model, written, context.photo_grids, context.photo_data,
                           context.photo_cal);

    // Release calibration RGB grids BEFORE allocating diffuse_weight so peak RAM never overlaps
    // the coarse calibration images with diffuse outputs.
    for (const uint32_t id : written)
      context.photo_data[id].rgb_srgb_u16 = {};

    auto lin_to_srgb_u8 = [](float lin) -> uint8_t {
      return uint8_t(std::clamp(int(std::lround(double(LinToSrgb(lin)) * 255.0)), 0, 255));
    };
    const bool comp_active_light = context.photo_cal.active_light;
    const double ref_dist_m = std::max(0.25, context.photo_cal.active_light_ref_dist_m);
    ParallelFor(written.size(), workers, 1, [&](size_t idx) {
      const uint32_t id = written[idx];
      const uint32_t cid = context.model.images[id].camera;
      const auto& grid = context.photo_grids[cid];
      const auto& dgrid = context.diffuse_grids[cid];
      auto& data = context.photo_data[id];
      auto& view = context.photo_views[id];
      const auto& wb = context.photo_cal.wb_gains[id];
      const auto& vc = context.photo_cal.vig_coeffs_rgb[cid];
      const int ord = context.photo_cal.vig_order[cid];
      const double ev_scale = ComputeDiffuseViewEvScale(context.photo_cal, id);
      const float wb_r = float(wb[0]);
      const float wb_g = float(wb[1]);
      const float wb_b = float(wb[2]);
      const bool highlight_wb_enabled =
          !comp_active_light && wb_r > 0.0f && wb_g > 0.0f && wb_b > 0.0f;
      const float wb_sat = std::max({1.0f, wb_r, wb_g, wb_b});
      auto soft_knee = [](float v) -> float {
        constexpr float kKnee = 0.92f;
        constexpr float kHeadroom = 1.0f - kKnee;
        if (!(v > 0.0f))
          return 0.0f;
        if (v <= kKnee)
          return v;
        if (!std::isfinite(v))
          return 1.0f;
        const float over = v - kKnee;
        return std::clamp(kKnee + kHeadroom * (over / (over + kHeadroom)), 0.0f, 1.0f);
      };
      const double gamma_i =
          (comp_active_light && id < context.photo_cal.active_light_gamma.size())
              ? context.photo_cal.active_light_gamma[id]
              : 0.0;
      const bool apply_dist_comp =
          comp_active_light && gamma_i > 0.01 && !view.diffuse_depth_mm.Empty();

      const uint8_t frame_w = uint8_t(std::clamp(
          int(std::lround(std::clamp(view.blur_weight, 0.0f, 1.0f) * 255.0f)), 0, 255));
      const double frame_w_norm = double(frame_w) / 255.0;
      if (data.flags.Empty() || data.flags.width != grid.width || data.flags.height != grid.height ||
          data.flags.channels != 1 || data.flags.type != PixelType::U8)
        throw std::runtime_error("Invalid photometric flags grid during calibration");
      for (int y = 0; y < grid.height; ++y) {
        const uint8_t* dp = grid.domain.Row<uint8_t>(y);
        const uint8_t* fp = data.flags.Row<uint8_t>(y);
        for (int x = 0; x < grid.width; ++x) {
          if (dp[x] && (fp[x] & kPhotoFlagStatic)) {
            ++view.static_grid_px;
            view.weight_sum += frame_w_norm;
          }
        }
      }
      data.flags = {};

      if (view.diffuse_bgr.Empty() || view.diffuse_bgr.width != dgrid.width ||
          view.diffuse_bgr.height != dgrid.height || view.diffuse_bgr.channels != 3 ||
          view.diffuse_bgr.type != PixelType::U8)
        throw std::runtime_error("Invalid diffuse_bgr for in-place photometric calibration");
      // Transform diffuse_bgr -> srgb_cal in-place (identical 3ch U8 layout) to save 2+ GiB peak.
      view.srgb_cal = std::move(view.diffuse_bgr);
      view.diffuse_bgr = {};
      view.diffuse_weight = Image::Create(dgrid.width, dgrid.height, 1, PixelType::U8, false);
      const uint8_t bimodal_w = uint8_t(frame_w / 2);
      const bool has_bimodal = !view.diffuse_bimodal.Empty();
      if (has_bimodal &&
          (view.diffuse_bimodal.width != dgrid.width || view.diffuse_bimodal.height != dgrid.height))
        throw std::runtime_error("Invalid diffuse_bimodal dimensions during photometric calibration");

      for (int y = 0; y < dgrid.height; ++y) {
        const uint16_t* drow = apply_dist_comp ? view.diffuse_depth_mm.Row<uint16_t>(y) : nullptr;
        const uint8_t* dp = dgrid.domain.Row<uint8_t>(y);
        uint8_t* calp = view.srgb_cal.Row<uint8_t>(y);
        uint8_t* wp = view.diffuse_weight.Row<uint8_t>(y);
        for (int x = 0; x < dgrid.width; ++x) {
          const float rho = dgrid.rho[size_t(y) * size_t(dgrid.width) + size_t(x)];
          const double vr = EvaluateVignettingGain(vc[0], ord, rho);
          const double vg = EvaluateVignettingGain(vc[1], ord, rho);
          const double vb = EvaluateVignettingGain(vc[2], ord, rho);
          double dist_gain = 1.0;
          if (drow && drow[x] > 250u) {
            const double dm = double(drow[x]) * 0.001;
            dist_gain = std::clamp(std::pow(dm / ref_dist_m, gamma_i), 0.5, 2.0);
          }
          const double scale = ev_scale * dist_gain;
          const float bl = SrgbToLin(float(calp[3 * x]) * (1.0f / 255.0f));
          const float gl = SrgbToLin(float(calp[3 * x + 1]) * (1.0f / 255.0f));
          const float rl = SrgbToLin(float(calp[3 * x + 2]) * (1.0f / 255.0f));
          float er = wb_r, eg = wb_g, eb = wb_b;
          if (highlight_wb_enabled) {
            constexpr float kSatLoLin = 0.88f;
            constexpr float kSatHiLin = 0.985f;
            constexpr float kInvSatSpan = 1.0f / (kSatHiLin - kSatLoLin);
            const float min_lin = std::min({rl, gl, bl});
            if (min_lin > kSatLoLin) {
              const float u = std::min(1.0f, (min_lin - kSatLoLin) * kInvSatSpan);
              const float t = u * u * (3.0f - 2.0f * u);
              er += t * (wb_sat - wb_r);
              eg += t * (wb_sat - wb_g);
              eb += t * (wb_sat - wb_b);
            }
          }
          float cr = float(double(rl) / vr * double(er) * scale);
          float cg = float(double(gl) / vg * double(eg) * scale);
          float cb = float(double(bl) / vb * double(eb) * scale);
          if (!comp_active_light) {
            cr = soft_knee(cr);
            cg = soft_knee(cg);
            cb = soft_knee(cb);
          }
          calp[3 * x] = lin_to_srgb_u8(cr);
          calp[3 * x + 1] = lin_to_srgb_u8(cg);
          calp[3 * x + 2] = lin_to_srgb_u8(cb);
          if (!dp[x]) {
            wp[x] = 0;
          } else {
            wp[x] = (has_bimodal && view.diffuse_bimodal.Get(y, x)) ? bimodal_w : frame_w;
          }
        }
      }
      view.diffuse_bimodal = {};
    });
  } else {
    for (const uint32_t id : written) {
      context.photo_data[id].rgb_srgb_u16 = {};
      context.photo_data[id].flags = {};
      context.photo_views[id].diffuse_bgr = {};
      context.photo_views[id].diffuse_bimodal = {};
      context.photo_views[id].diffuse_depth_mm = {};
    }
  }
  context.photo_seconds = Seconds(started);
}

}  // namespace geosun::static_masks_internal
