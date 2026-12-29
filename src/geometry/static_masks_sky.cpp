#include "geometry/static_masks_internal.h"
#include "gpu/device.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/photometric_norm_cuda.h"
#include "gpu/sky_refine_cuda.h"
#include "io/raw_jpeg_cache.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace geosun::static_masks_internal {
namespace {

void DilateBinaryRect(const std::vector<uint8_t>& src, int w, int h, int rad,
                      std::vector<uint8_t>& tmp, std::vector<uint8_t>& dst) {
  const size_t total = size_t(w) * size_t(h);
  tmp.assign(total, 0);
  dst.assign(total, 0);
  for (int y = 0; y < h; ++y) {
    const uint8_t* sr = src.data() + size_t(y) * size_t(w);
    uint8_t* tr = tmp.data() + size_t(y) * size_t(w);
    for (int x = 0; x < w; ++x) {
      if (!sr[x])
        continue;
      const int x0 = std::max(0, x - rad), x1 = std::min(w - 1, x + rad);
      for (int xx = x0; xx <= x1; ++xx)
        tr[xx] = 255;
    }
  }
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - rad), y1 = std::min(h - 1, y + rad);
    uint8_t* dr = dst.data() + size_t(y) * size_t(w);
    for (int yy = y0; yy <= y1; ++yy) {
      const uint8_t* tr = tmp.data() + size_t(yy) * size_t(w);
      for (int x = 0; x < w; ++x)
        dr[x] |= tr[x];
    }
  }
}

void RefineCanopyPores(const ConnectedComponents& cc, const uint8_t* flags, ImageView bgr_roi,
                       const std::array<float, 256>& lut, int roi_w, int roi_h, int min_area,
                       int max_area, int pad, int border_rad, int min_border_total,
                       double min_foliage_share, Image& pore_to_sky) {
  std::vector<uint8_t> comp_buf, tmp_buf, outer_buf, halo_dil_buf;
  for (int k = 1; k < cc.count; ++k) {
    const auto& st = cc.stats[size_t(k)];
    if (st.area < min_area || st.area > max_area)
      continue;
    const int bx = std::max(0, st.left - pad);
    const int by = std::max(0, st.top - pad);
    const int bx1 = std::min(roi_w, st.left + st.width + pad);
    const int by1 = std::min(roi_h, st.top + st.height + pad);
    const int pw = bx1 - bx, ph = by1 - by;
    if (pw <= 0 || ph <= 0)
      continue;
    const size_t patch_n = size_t(pw) * size_t(ph);
    comp_buf.resize(patch_n);
    for (int py = 0; py < ph; ++py) {
      const int32_t* lrow = cc.labels.data() + size_t(by + py) * size_t(cc.width) + size_t(bx);
      uint8_t* cr = comp_buf.data() + size_t(py) * size_t(pw);
      for (int px = 0; px < pw; ++px)
        cr[px] = (lrow[px] == k) ? uint8_t(255) : uint8_t(0);
    }
    DilateBinaryRect(comp_buf, pw, ph, border_rad, tmp_buf, outer_buf);
    int border_total = 0, border_foliage = 0;
    for (int py = 0; py < ph; ++py) {
      const uint8_t* frow = flags + size_t(by + py) * size_t(roi_w) + size_t(bx);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(by + py) + 3 * bx;
      const uint8_t* cr = comp_buf.data() + size_t(py) * size_t(pw);
      const uint8_t* odr = outer_buf.data() + size_t(py) * size_t(pw);
      for (int px = 0; px < pw; ++px) {
        if (odr[px] && !cr[px] && (frow[px] & kSkyRefineFlagMaskIs255)) {
          ++border_total;
          const uint8_t* c = bgr_p + 3 * px;
          const float b = lut[c[0]], g = lut[c[1]], r = lut[c[2]];
          const float lum = .114f * b + .587f * g + .299f * r;
          if (lum < .45f && (2.f * g - r - b > .03f || lum < .28f))
            ++border_foliage;
        }
      }
    }
    if (border_total < min_border_total ||
        double(border_foliage) < min_foliage_share * double(border_total))
      continue;
    DilateBinaryRect(comp_buf, pw, ph, 1, tmp_buf, halo_dil_buf);
    for (int py = 0; py < ph; ++py) {
      const uint8_t* frow = flags + size_t(by + py) * size_t(roi_w) + size_t(bx);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(by + py) + 3 * bx;
      const uint8_t* cr = comp_buf.data() + size_t(py) * size_t(pw);
      const uint8_t* hdr = halo_dil_buf.data() + size_t(py) * size_t(pw);
      uint8_t* dst = pore_to_sky.Row<uint8_t>(by + py) + bx;
      for (int px = 0; px < pw; ++px) {
        if (cr[px]) {
          dst[px] = 255;
        } else if (hdr[px] && (frow[px] & kSkyRefineFlagEditable) &&
                   (frow[px] & kSkyRefineFlagMaskIs255)) {
          const uint8_t* c = bgr_p + 3 * px;
          if (.114f * lut[c[0]] + .587f * lut[c[1]] + .299f * lut[c[2]] >= .65f)
            dst[px] = 255;
        }
      }
    }
  }
}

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

SkyRefineGpuResult ExecuteSkyRefineGpu(const Context& context, const SkyRefineGpuParams& params,
                                       const Image& bgr_roi, const Image& mask_roi,
                                       const Image& dom_roi, const Image& las_lock,
                                       Image& alpha_sky, std::vector<uint8_t>& out_flags) {
  const size_t n = size_t(params.width) * size_t(params.height);
  alpha_sky = Image::Create(params.width, params.height, 1, PixelType::F32, false);
  out_flags.resize(n);
  if (context.sky_gpu) {
    return context.sky_gpu->Run(params, bgr_roi.Data<uint8_t>(), mask_roi.Data<uint8_t>(),
                                dom_roi.Data<uint8_t>(), las_lock.Data<uint8_t>(),
                                alpha_sky.Data<float>(), out_flags.data());
  }
  SkyRefineGpuWorkspace single_ws;
  return single_ws.Run(params, bgr_roi.Data<uint8_t>(), mask_roi.Data<uint8_t>(),
                       dom_roi.Data<uint8_t>(), las_lock.Data<uint8_t>(), alpha_sky.Data<float>(),
                       out_flags.data());
}

Image ExtractCanopyPores(const std::vector<uint8_t>& out_flags, const Image& bgr_roi, int w, int h,
                         int min_area, int max_area, int pad, int border_rad,
                         int min_border_total) {
  Image pore_cand = Image::Create(w, h, 1, PixelType::U8, false);
  const size_t n = size_t(w) * size_t(h);
  for (size_t i = 0; i < n; ++i)
    pore_cand.bytes[i] = (out_flags[i] & kSkyRefineFlagPoreCand) ? uint8_t(255) : uint8_t(0);
  const ConnectedComponents cc = ConnectedComponentsWithStats(pore_cand, 8);
  Image pore_to_sky = Image::Create(w, h, 1, PixelType::U8, true);
  RefineCanopyPores(cc, out_flags.data(), bgr_roi, ByteToFloatLut(), w, h, min_area, max_area, pad,
                    border_rad, min_border_total, SkyCanopyFoliageBorderShare, pore_to_sky);
  for (size_t i = 0; i < n; ++i)
    if (pore_to_sky.bytes[i] && !(out_flags[i] & kSkyRefineFlagMaskIs255))
      pore_to_sky.bytes[i] = 0;
  return pore_to_sky;
}

}  // namespace

LasSkyGuard BuildLasSkyGuard(ImageView depth) {
  if (depth.Empty() || depth.type != PixelType::F32 || depth.channels != 1)
    return {};
  const int w = depth.width, h = depth.height;
  LasSkyGuard guard = LasSkyGuard::Create(w, h);
  // Keep LasGuardValid strictly from raw depth > 0 so canopy-pore locking stays exact.
  Image las_filled = Image::Create(w, h, 1, PixelType::F32, false);
  for (int y = 0; y < h; ++y) {
    const float* row = depth.Row<float>(y);
    float* frow = las_filled.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = row[x];
      if (d > 0.f && std::isfinite(d)) {
        guard.Or(y, x, LasGuardValid);
        frow[x] = d;
      } else {
        frow[x] = 0.f;
      }
    }
  }
  // Heal isolated 1-px interior LAS pinholes (non-cascading, >= 5/8 neighbors + L&R and U&D
  // orthogonal bracket + same depth surface) for LasGuardInterior only, so a single scanline
  // pinhole inside an overexposed white wall does not punch a 5x5 grid-px 128 sky hole.
  for (int y = 1; y + 1 < h; ++y) {
    const float* r_prev = depth.Row<float>(y - 1);
    const float* r_curr = depth.Row<float>(y);
    const float* r_next = depth.Row<float>(y + 1);
    float* dst_row = las_filled.Row<float>(y);
    for (int x = 1; x + 1 < w; ++x) {
      if (dst_row[x] > 0.f)
        continue;
      const bool has_lr = (r_curr[x - 1] > 0.f && std::isfinite(r_curr[x - 1]) &&
                           r_curr[x + 1] > 0.f && std::isfinite(r_curr[x + 1]));
      const bool has_ud = (r_prev[x] > 0.f && std::isfinite(r_prev[x]) &&
                           r_next[x] > 0.f && std::isfinite(r_next[x]));
      if (!(has_lr && has_ud))
        continue;
      const float* rows[3] = {r_prev, r_curr, r_next};
      int valid_n = 0;
      float d_min = std::numeric_limits<float>::infinity();
      float d_max = 0.f;
      for (int dy = 0; dy < 3; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dy == 1 && dx == 0)
            continue;
          const float dn = rows[dy][x + dx];
          if (dn > 0.f && std::isfinite(dn)) {
            ++valid_n;
            d_min = std::min(d_min, dn);
            d_max = std::max(d_max, dn);
          }
        }
      }
      if (valid_n >= 5 && d_max - d_min <= std::max(0.15f * d_min, 0.25f))
        dst_row[x] = 0.5f * (d_min + d_max);
    }
  }
  Image las_cont = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 1; y + 1 < h; ++y) {
    const float* row_prev = las_filled.Row<float>(y - 1);
    const float* row_curr = las_filled.Row<float>(y);
    const float* row_next = las_filled.Row<float>(y + 1);
    uint8_t* crow = las_cont.Row<uint8_t>(y);
    for (int x = 1; x + 1 < w; ++x) {
      const float d = row_curr[x];
      if (!(d > 0.f) || !std::isfinite(d))
        continue;
      const float tol = std::max(0.15f * d, 0.25f);
      const float* rows[3] = {row_prev, row_curr, row_next};
      bool continuous = true;
      for (int dy = 0; dy < 3 && continuous; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dy == 1 && dx == 0)
            continue;
          const float dn = rows[dy][x + dx];
          if (!(dn > 0.f) || !std::isfinite(dn) || std::abs(dn - d) > tol) {
            continuous = false;
            break;
          }
        }
      }
      if (continuous)
        crow[x] = 255;
    }
  }
  const Image interior = Erode(las_cont, 3, 3, MorphShape::Rect, BorderMode::Constant, 0.0);
  for (int y = 0; y < h; ++y) {
    const uint8_t* irow = interior.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x)
      if (irow[x])
        guard.Or(y, x, LasGuardInterior);
  }
  return guard;
}

uint64_t RescueLasInteriorSky(const LasSkyGuard& las_sky_guard, Image& mask) {
  if (las_sky_guard.Empty() || mask.Empty() || mask.type != PixelType::U8 || mask.channels != 1)
    return 0;
  const int w = mask.width, h = mask.height;
  const double sx = double(las_sky_guard.width) / double(w);
  const double sy = double(las_sky_guard.height) / double(h);
  std::vector<int> gx_map(static_cast<size_t>(w));
  for (int x = 0; x < w; ++x)
    gx_map[size_t(x)] = std::min(int(std::floor(x * sx)), las_sky_guard.width - 1);
  uint64_t cleared = 0;
  for (int y = 0; y < h; ++y) {
    uint8_t* mrow = mask.Row<uint8_t>(y);
    if (!std::memchr(mrow, 128, size_t(w)))
      continue;
    const int gy = std::min(int(std::floor(y * sy)), las_sky_guard.height - 1);
    for (int x = 0; x < w; ++x) {
      if (mrow[x] == 128 && (las_sky_guard.At(gy, gx_map[size_t(x)]) & LasGuardInterior)) {
        mrow[x] = 255;
        ++cleared;
      }
    }
  }
  return cleared;
}

void RefineOutdoorSkyBoundary(const Context& context, uint32_t id, Image& mask,
                              ApplyCounts& counts) {
  const uint32_t cam_idx = context.model.images[id].camera;
  const auto& camera = context.model.cameras[cam_idx];
  int s_x0 = mask.width, s_y0 = mask.height, s_x1 = -1, s_y1 = -1;
  for (int y = 0; y < mask.height; ++y) {
    const uint8_t* row = mask.Row<uint8_t>(y);
    if (!std::memchr(row, 128, size_t(mask.width)))
      continue;
    s_y0 = std::min(s_y0, y);
    s_y1 = y;
    for (int x = 0; x < mask.width; ++x)
      if (row[x] == 128) {
        s_x0 = std::min(s_x0, x);
        s_x1 = std::max(s_x1, x);
      }
  }
  if (s_x1 < s_x0)
    return;
  const Rect sky_box{s_x0, s_y0, s_x1 - s_x0 + 1, s_y1 - s_y0 + 1};
  const bool use_half = std::max(camera.width, camera.height) > 2200;

  if (!use_half) {
    const double scale = std::clamp(std::max(camera.width, camera.height) / 4000.0, .5, 2.0);
    const int r_in = std::max(6, int(std::lround(18.0 * scale)));
    const int r_out = std::max(10, int(std::lround(28.0 * scale)));
    const int r_fg = std::max(16, int(std::lround(44.0 * scale)));
    const int r_gf = std::max(4, int(std::lround(SkyEdgeGuidedRadius4k * scale)));
    const int r_canopy = std::max(24, int(std::lround(120.0 * scale)));
    const int r_stat = std::max(32, int(std::lround(128.0 * scale)));
    const int max_pore_area = std::max(16, int(std::lround(SkyCanopyPoreMaxArea4k * scale * scale)));
    // Exact necessary condition: dist_in > r_in requires sky width and height > 2 * r_in.
    if (sky_box.width <= 2 * r_in || sky_box.height <= 2 * r_in)
      return;
    const int pad = r_canopy + r_gf + 4;
    const int x0 = std::max(0, sky_box.x - pad), y0 = std::max(0, sky_box.y - pad);
    const int x1 = std::min(camera.width, sky_box.x + sky_box.width + pad);
    const int y1 = std::min(camera.height, sky_box.y + sky_box.height + pad);
    const Rect roi{x0, y0, x1 - x0, y1 - y0};

    const Image mask_roi = Crop(mask, roi);
    const Image dom_roi = Crop(context.full_domains[cam_idx], roi);
    Image las_lock = Image::Create(roi.width, roi.height, 1, PixelType::U8, true);
    if (id < context.las_sky_guard.size() && !context.las_sky_guard[id].Empty()) {
      const auto& lg = context.las_sky_guard[id];
      const double sx = double(lg.width) / double(camera.width);
      const double sy = double(lg.height) / double(camera.height);
      for (int y = 0; y < roi.height; ++y) {
        const int ly = std::min(int(std::floor((roi.y + y) * sy)), lg.height - 1);
        uint8_t* dst = las_lock.Row<uint8_t>(y);
        for (int x = 0; x < roi.width; ++x)
          dst[x] = (lg.At(ly, std::min(int(std::floor((roi.x + x) * sx)), lg.width - 1)) &
                    LasGuardValid)
                       ? uint8_t(255)
                       : uint8_t(0);
      }
    }

    SkyRefineGpuParams gpu_params;
    gpu_params.width = roi.width;
    gpu_params.height = roi.height;
    gpu_params.r_in = r_in;
    gpu_params.r_out = r_out;
    gpu_params.r_fg = r_fg;
    gpu_params.r_gf = r_gf;
    gpu_params.r_canopy = r_canopy;
    gpu_params.r_stat = r_stat;
    gpu_params.min_seed_count = 64;
    gpu_params.allow_half_sub_gf = true;
    gpu_params.alpha_threshold = float(SkyEdgeAlphaThreshold);

    Image bgr_roi;
    Image alpha_sky;
    std::vector<uint8_t> out_flags;
    SkyRefineGpuResult gpu_res;
    if (context.nvjpeg_pool && IsJpegPath(context.scene.images[id].source)) {
      const auto raw_bytes = ReadImageBytesCachedShared(context.scene.images[id].source);
      auto slot = context.nvjpeg_pool->AcquireSlot();
      int full_w = 0, full_h = 0;
      uint8_t* d_rgb = nullptr;
      context.nvjpeg_pool->DecodeToDeviceRgb(*slot, raw_bytes->data(), raw_bytes->size(), full_w,
                                             full_h, d_rgb);
      if (full_w != camera.width || full_h != camera.height)
        throw std::runtime_error("Photo size differs from its camera: " +
                                 context.scene.images[id].name);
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
      const size_t roi_bytes = size_t(roi.width) * size_t(roi.height) * 3u;
      if (!scratch_guard.item->a || scratch_guard.item->a->bytes < roi_bytes)
        scratch_guard.item->a = std::make_unique<DeviceBuffer>(roi_bytes);
      LaunchCropRgbU8Cuda(d_rgb, full_w, full_h, roi.x, roi.y, roi.width, roi.height, true,
                          static_cast<uint8_t*>(scratch_guard.item->a->data), slot.Stream());
      alpha_sky = Image::Create(roi.width, roi.height, 1, PixelType::F32, false);
      out_flags.resize(size_t(roi.width) * size_t(roi.height));
      if (context.sky_gpu) {
        gpu_res = context.sky_gpu->RunDeviceBgr(
            gpu_params, static_cast<const uint8_t*>(scratch_guard.item->a->data), slot.Stream(),
            mask_roi.Data<uint8_t>(), dom_roi.Data<uint8_t>(), las_lock.Data<uint8_t>(),
            alpha_sky.Data<float>(), out_flags.data(), nullptr);
      } else {
        SkyRefineGpuWorkspace single_ws;
        gpu_res = single_ws.RunDeviceBgr(
            gpu_params, static_cast<const uint8_t*>(scratch_guard.item->a->data), slot.Stream(),
            mask_roi.Data<uint8_t>(), dom_roi.Data<uint8_t>(), las_lock.Data<uint8_t>(),
            alpha_sky.Data<float>(), out_flags.data(), nullptr);
      }
      if (gpu_res.valid && gpu_res.pore_count > 0) {
        bgr_roi = Image::Create(roi.width, roi.height, 3, PixelType::U8, false);
        CopyD2HAsync(bgr_roi.bytes.data(), scratch_guard.item->a->data, roi_bytes, slot.Stream());
        SynchronizeStream(slot.Stream());
        scratch_guard.completed = true;
      }
    } else {
      const Image bgr = ReadImage(context.scene.images[id].source, ImageReadMode::Color);
      if (bgr.width != camera.width || bgr.height != camera.height || bgr.channels != 3)
        throw std::runtime_error("Photo size differs from its camera: " +
                                 context.scene.images[id].name);
      bgr_roi = Crop(bgr, roi);
      gpu_res = ExecuteSkyRefineGpu(context, gpu_params, bgr_roi, mask_roi, dom_roi, las_lock,
                                    alpha_sky, out_flags);
    }
    if (!gpu_res.valid)
      return;

    // One-way edge rescue (128 -> 255 only): preserves thin wires/poles dropped into 128 without
    // letting color-only sky Gaussians erode bright white concrete pillars/beams into 128 sky.
    for (int y = 0; y < roi.height; ++y) {
      const uint8_t* frow = out_flags.data() + size_t(y) * size_t(roi.width);
      const float* ap = alpha_sky.Row<float>(y);
      uint8_t* dst_full = mask.Row<uint8_t>(roi.y + y) + roi.x;
      for (int x = 0; x < roi.width; ++x) {
        if ((frow[x] & kSkyRefineFlagBand) && dst_full[x] == 128 &&
            ap[x] < float(SkyEdgeAlphaThreshold)) {
          dst_full[x] = 255;
          ++counts.sky_edge_to_static;
        }
      }
    }
    if (gpu_res.pore_count == 0)
      return;
    const Image new_pore_sky = ExtractCanopyPores(out_flags, bgr_roi, roi.width, roi.height, 4,
                                                  max_pore_area, 5, 4, 12);
    for (int y = 0; y < roi.height; ++y) {
      const uint8_t* pr = new_pore_sky.Row<uint8_t>(y);
      uint8_t* dst = mask.Row<uint8_t>(roi.y + y) + roi.x;
      for (int x = 0; x < roi.width; ++x) {
        if (pr[x]) {
          dst[x] = 128;
          ++counts.sky_edge_to_sky;
        }
      }
    }
    return;
  }

  // Half-res (~2K) refinement for > 2200px photos; GuidedFilterColor runs with allow_half_sub=false
  // so its effective filtering resolution stays identical while cutting work by 4x.
  const bool use_gpu_half = context.nvjpeg_pool && IsJpegPath(context.scene.images[id].source);
  Image bgr_half_cpu;
  int work_w = (camera.width + 1) / 2;
  int work_h = (camera.height + 1) / 2;
  if (!use_gpu_half) {
    bgr_half_cpu = ReadImage(context.scene.images[id].source, ImageReadMode::ColorHalf);
    if (bgr_half_cpu.Empty() || bgr_half_cpu.channels != 3 ||
        std::abs(bgr_half_cpu.width * 2 - camera.width) > 2 ||
        std::abs(bgr_half_cpu.height * 2 - camera.height) > 2)
      throw std::runtime_error("Half-res photo size differs from its camera: " +
                               context.scene.images[id].name);
    work_w = bgr_half_cpu.width;
    work_h = bgr_half_cpu.height;
  }
  const double scale_w = std::clamp(std::max(work_w, work_h) / 4000.0, 0.25, 2.0);
  const int r_in = std::max(3, int(std::lround(18.0 * scale_w)));
  const int r_out = std::max(5, int(std::lround(28.0 * scale_w)));
  const int r_fg = std::max(8, int(std::lround(44.0 * scale_w)));
  const int r_gf = std::max(2, int(std::lround(SkyEdgeGuidedRadius4k * scale_w)));
  const int r_canopy = std::max(12, int(std::lround(120.0 * scale_w)));
  const int r_stat = std::max(16, int(std::lround(128.0 * scale_w)));
  const int max_pore_area = std::max(4, int(std::lround(SkyCanopyPoreMaxArea4k * scale_w * scale_w)));
  const int sb_x0 = (sky_box.x * work_w) / camera.width;
  const int sb_y0 = (sky_box.y * work_h) / camera.height;
  const int sb_x1 =
      std::min(work_w, ((sky_box.x + sky_box.width) * work_w + camera.width - 1) / camera.width);
  const int sb_y1 =
      std::min(work_h, ((sky_box.y + sky_box.height) * work_h + camera.height - 1) / camera.height);
  if (sb_x1 - sb_x0 <= 2 * r_in || sb_y1 - sb_y0 <= 2 * r_in)
    return;
  const int pad = r_canopy + r_gf + 4;
  const int wx0 = std::max(0, sb_x0 - pad), wy0 = std::max(0, sb_y0 - pad);
  const int wx1 = std::min(work_w, sb_x1 + pad), wy1 = std::min(work_h, sb_y1 + pad);
  const Rect roi_w{wx0, wy0, wx1 - wx0, wy1 - wy0};
  const int fx0 = (roi_w.x * camera.width) / work_w;
  const int fy0 = (roi_w.y * camera.height) / work_h;
  const int fx1 =
      std::min(camera.width, ((roi_w.x + roi_w.width) * camera.width + work_w - 1) / work_w);
  const int fy1 =
      std::min(camera.height, ((roi_w.y + roi_w.height) * camera.height + work_h - 1) / work_h);
  const Rect roi_full{fx0, fy0, fx1 - fx0, fy1 - fy0};

  const bool has_las_guard =
      id < context.las_sky_guard.size() && !context.las_sky_guard[id].Empty();
  const LasSkyGuard* lg = has_las_guard ? &context.las_sky_guard[id] : nullptr;
  const double las_sx_scale = has_las_guard ? double(lg->width) / double(camera.width) : 0.0;
  const double las_sy_scale = has_las_guard ? double(lg->height) / double(camera.height) : 0.0;
  std::vector<int> las_sx_full;
  if (has_las_guard) {
    las_sx_full.resize(static_cast<size_t>(roi_full.width));
    for (int x = 0; x < roi_full.width; ++x)
      las_sx_full[size_t(x)] =
          std::min(int(std::floor((roi_full.x + x) * las_sx_scale)), lg->width - 1);
  }
  const Image& full_dom = context.full_domains[cam_idx];

  Image mask_roi_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::U8, false);
  Image dom_roi_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::U8, false);
  Image las_lock_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::U8, false);
  std::vector<int> full_sx(static_cast<size_t>(roi_w.width));
  const double sx_f = double(roi_full.width) / double(roi_w.width);
  const double sy_f = double(roi_full.height) / double(roi_w.height);
  for (int x = 0; x < roi_w.width; ++x)
    full_sx[size_t(x)] = std::min(int(std::floor((x + 0.5) * sx_f)), roi_full.width - 1);
  for (int y = 0; y < roi_w.height; ++y) {
    const int fy = std::min(int(std::floor((y + 0.5) * sy_f)), roi_full.height - 1);
    const uint8_t* mrow = mask.Row<uint8_t>(roi_full.y + fy) + roi_full.x;
    const uint8_t* drow = full_dom.Row<uint8_t>(roi_full.y + fy) + roi_full.x;
    const int ly =
        has_las_guard
            ? std::min(int(std::floor((roi_full.y + fy) * las_sy_scale)), lg->height - 1)
            : 0;
    uint8_t* mw = mask_roi_w.Row<uint8_t>(y);
    uint8_t* dw = dom_roi_w.Row<uint8_t>(y);
    uint8_t* lw = las_lock_w.Row<uint8_t>(y);
    for (int x = 0; x < roi_w.width; ++x) {
      const int fx = full_sx[size_t(x)];
      mw[x] = mrow[fx];
      dw[x] = drow[fx];
      lw[x] = (has_las_guard && (lg->At(ly, las_sx_full[size_t(fx)]) & LasGuardValid))
                  ? uint8_t(255)
                  : uint8_t(0);
    }
  }
  SkyRefineGpuParams gpu_params;
  gpu_params.width = roi_w.width;
  gpu_params.height = roi_w.height;
  gpu_params.r_in = r_in;
  gpu_params.r_out = r_out;
  gpu_params.r_fg = r_fg;
  gpu_params.r_gf = r_gf;
  gpu_params.r_canopy = r_canopy;
  gpu_params.r_stat = r_stat;
  gpu_params.min_seed_count = 16;
  gpu_params.allow_half_sub_gf = false;
  gpu_params.alpha_threshold = float(SkyEdgeAlphaThreshold);

  Image bgr_roi_w;
  Image alpha_sky_w;
  std::vector<uint8_t> out_flags_w;
  SkyRefineGpuResult gpu_res;
  if (use_gpu_half) {
    const auto raw_bytes = ReadImageBytesCachedShared(context.scene.images[id].source);
    auto slot = context.nvjpeg_pool->AcquireSlot();
    int full_w = 0, full_h = 0;
    uint8_t* d_rgb = nullptr;
    context.nvjpeg_pool->DecodeToDeviceRgb(*slot, raw_bytes->data(), raw_bytes->size(), full_w,
                                           full_h, d_rgb);
    if (full_w != camera.width || full_h != camera.height)
      throw std::runtime_error("Photo size differs from its camera: " +
                               context.scene.images[id].name);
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
    const size_t roi_bytes = size_t(roi_w.width) * size_t(roi_w.height) * 3u;
    if (!scratch_guard.item->a || scratch_guard.item->a->bytes < roi_bytes)
      scratch_guard.item->a = std::make_unique<DeviceBuffer>(roi_bytes);
    LaunchCropResizeAreaRgbCuda(d_rgb, full_w, full_h, roi_full.x, roi_full.y, roi_full.width,
                                roi_full.height, roi_w.width, roi_w.height, 0, 0, roi_w.width,
                                roi_w.height, false, true,
                                static_cast<uint8_t*>(scratch_guard.item->a->data), slot.Stream());
    alpha_sky_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::F32, false);
    out_flags_w.resize(size_t(roi_w.width) * size_t(roi_w.height));
    if (context.sky_gpu) {
      gpu_res = context.sky_gpu->RunDeviceBgr(
          gpu_params, static_cast<const uint8_t*>(scratch_guard.item->a->data), slot.Stream(),
          mask_roi_w.Data<uint8_t>(), dom_roi_w.Data<uint8_t>(), las_lock_w.Data<uint8_t>(),
          alpha_sky_w.Data<float>(), out_flags_w.data(), nullptr);
    } else {
      SkyRefineGpuWorkspace single_ws;
      gpu_res = single_ws.RunDeviceBgr(
          gpu_params, static_cast<const uint8_t*>(scratch_guard.item->a->data), slot.Stream(),
          mask_roi_w.Data<uint8_t>(), dom_roi_w.Data<uint8_t>(), las_lock_w.Data<uint8_t>(),
          alpha_sky_w.Data<float>(), out_flags_w.data(), nullptr);
    }
    if (gpu_res.valid && gpu_res.pore_count > 0) {
      bgr_roi_w = Image::Create(roi_w.width, roi_w.height, 3, PixelType::U8, false);
      CopyD2HAsync(bgr_roi_w.bytes.data(), scratch_guard.item->a->data, roi_bytes, slot.Stream());
      SynchronizeStream(slot.Stream());
      scratch_guard.completed = true;
    }
  } else {
    bgr_roi_w = Crop(bgr_half_cpu, roi_w);
    gpu_res = ExecuteSkyRefineGpu(context, gpu_params, bgr_roi_w, mask_roi_w, dom_roi_w, las_lock_w,
                                  alpha_sky_w, out_flags_w);
  }
  if (!gpu_res.valid)
    return;

  Image new_pore_sky_w;
  if (gpu_res.pore_count > 0) {
    new_pore_sky_w = ExtractCanopyPores(out_flags_w, bgr_roi_w, roi_w.width, roi_w.height, 2,
                                        max_pore_area, 3, 2, 6);
  }
  const bool has_pores = !new_pore_sky_w.Empty() && CountNonZero(new_pore_sky_w) > 0;
  std::vector<uint8_t> row_active_w(static_cast<size_t>(roi_w.height), 0);
  for (int wy = 0; wy < roi_w.height; ++wy) {
    const uint8_t* fr = out_flags_w.data() + size_t(wy) * size_t(roi_w.width);
    const uint8_t* pr = has_pores ? new_pore_sky_w.Row<uint8_t>(wy) : nullptr;
    for (int wx = 0; wx < roi_w.width; ++wx) {
      if ((fr[wx] & kSkyRefineFlagBand) || (pr && pr[wx])) {
        row_active_w[size_t(wy)] = 1;
        break;
      }
    }
  }
  const double nn_sx = double(roi_w.width) / double(roi_full.width);
  const double nn_sy = double(roi_w.height) / double(roi_full.height);
  std::vector<int> nn_x_map(static_cast<size_t>(roi_full.width));
  for (int x = 0; x < roi_full.width; ++x)
    nn_x_map[size_t(x)] = std::min(int(std::floor(x * nn_sx)), roi_w.width - 1);
  const auto alpha_x_axes = BuildResizeAxis(roi_w.width, roi_full.width);
  const auto alpha_y_axes = BuildResizeAxis(roi_w.height, roi_full.height);
  for (int y = 0; y < roi_full.height; ++y) {
    const int wy = std::min(int(std::floor(y * nn_sy)), roi_w.height - 1);
    if (!row_active_w[size_t(wy)])
      continue;
    const uint8_t* fr = out_flags_w.data() + size_t(wy) * size_t(roi_w.width);
    const uint8_t* pr = has_pores ? new_pore_sky_w.Row<uint8_t>(wy) : nullptr;
    const AxisSample& ay = alpha_y_axes[size_t(y)];
    const uint8_t* df = full_dom.Row<uint8_t>(roi_full.y + y) + roi_full.x;
    const int ly =
        has_las_guard
            ? std::min(int(std::floor((roi_full.y + y) * las_sy_scale)), lg->height - 1)
            : 0;
    uint8_t* dst = mask.Row<uint8_t>(roi_full.y + y) + roi_full.x;
    for (int x = 0; x < roi_full.width; ++x) {
      const int wx = nn_x_map[size_t(x)];
      const uint8_t b = (fr[wx] & kSkyRefineFlagBand) ? uint8_t(1) : uint8_t(0);
      const uint8_t p = pr ? pr[wx] : uint8_t(0);
      if (!b && !p)
        continue;
      if (!df[x] || !dst[x])
        continue;
      if (b && dst[x] == 128) {
        const float af = SampleGrid(alpha_sky_w, ay, alpha_x_axes[size_t(x)]);
        if (af < float(SkyEdgeAlphaThreshold)) {
          dst[x] = 255;
          ++counts.sky_edge_to_static;
        }
      } else if (p && dst[x] == 255 &&
                 !(has_las_guard && (lg->At(ly, las_sx_full[size_t(x)]) & LasGuardValid))) {
        dst[x] = 128;
        ++counts.sky_edge_to_sky;
      }
    }
  }
}

}  // namespace geosun::static_masks_internal
