#include "geometry/static_masks_internal.h"
#include <algorithm>
#include <cmath>

namespace geosun::static_masks_internal {
namespace {
void MulF32Into(ImageView a, ImageView b, Image& dst) {
  const float *ap = a.TypedData<float>(), *bp = b.TypedData<float>();
  float* dp = dst.Data<float>();
  const size_t n = a.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = ap[i] * bp[i];
}

void SubMulInPlaceF32(Image& dst, ImageView a, ImageView b, float add_c = 0.0f) {
  float* dp = dst.Data<float>();
  const float *ap = a.TypedData<float>(), *bp = b.TypedData<float>();
  const size_t n = dst.Pixels();
  for (size_t i = 0; i < n; ++i)
    dp[i] = dp[i] - ap[i] * bp[i] + add_c;
}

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

void RefineCanopyPores(const ConnectedComponents& cc, ImageView editable, ImageView mask_is_255,
                       ImageView bgr_roi, const std::array<float, 256>& lut, int roi_w, int roi_h,
                       int min_area, int max_area, int pad, int border_rad, int min_border_total,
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
      const uint8_t* mrow = mask_is_255.Row<uint8_t>(by + py) + bx;
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(by + py) + 3 * bx;
      const uint8_t* cr = comp_buf.data() + size_t(py) * size_t(pw);
      const uint8_t* odr = outer_buf.data() + size_t(py) * size_t(pw);
      for (int px = 0; px < pw; ++px) {
        if (odr[px] && !cr[px] && mrow[px]) {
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
      const uint8_t* erow = editable.Row<uint8_t>(by + py) + bx;
      const uint8_t* mrow = mask_is_255.Row<uint8_t>(by + py) + bx;
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(by + py) + 3 * bx;
      const uint8_t* cr = comp_buf.data() + size_t(py) * size_t(pw);
      const uint8_t* hdr = halo_dil_buf.data() + size_t(py) * size_t(pw);
      uint8_t* dst = pore_to_sky.Row<uint8_t>(by + py) + bx;
      for (int px = 0; px < pw; ++px) {
        if (cr[px]) {
          dst[px] = 255;
        } else if (hdr[px] && erow[px] && mrow[px]) {
          const uint8_t* c = bgr_p + 3 * px;
          if (.114f * lut[c[0]] + .587f * lut[c[1]] + .299f * lut[c[2]] >= .65f)
            dst[px] = 255;
        }
      }
    }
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
  const int rows = p.height, cols = p.width;
  Image prod = Image::Create(cols, rows, 1, PixelType::F32, false);
  std::array<Image, 3> mean_i, cov_ip;
  const Image mean_p = box(p);
  for (int c = 0; c < 3; ++c) {
    mean_i[c] = box(ch[c]);
    MulF32Into(ch[c], p, prod);
    cov_ip[c] = box(prod);
    SubMulInPlaceF32(cov_ip[c], mean_i[c], mean_p);
  }
  auto var_ij = [&](int i, int j, float diag_eps) {
    MulF32Into(ch[i], ch[j], prod);
    Image v = box(prod);
    SubMulInPlaceF32(v, mean_i[i], mean_i[j], diag_eps);
    return v;
  };
  const Image v00 = var_ij(0, 0, eps);
  const Image v01 = var_ij(0, 1, 0.0f);
  const Image v02 = var_ij(0, 2, 0.0f);
  const Image v11 = var_ij(1, 1, eps);
  const Image v12 = var_ij(1, 2, 0.0f);
  const Image v22 = var_ij(2, 2, eps);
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

Image GuidedFilterColor(ImageView bgr_roi, ImageView p, ImageView band, int radius, float eps,
                          bool allow_half_sub = true) {
  const int rows = p.height, cols = p.width;
  const auto& lut = ByteToFloatLut();
  Image q = Image::Create(cols, rows, 1, PixelType::F32, true);
  if (allow_half_sub && radius >= 6 && cols >= 64 && rows >= 64) {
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
      const float* p_in = p.Row<float>(y);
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
        if (!bp[x]) {
          qo[x] = p_in[x];
          continue;
        }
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
    const float* p_in = p.Row<float>(y);
    const float *p0 = ma[0].Row<float>(y), *p1 = ma[1].Row<float>(y), *p2 = ma[2].Row<float>(y),
                *pb = mb.Row<float>(y);
    const float *i0 = ch[0].Row<float>(y), *i1 = ch[1].Row<float>(y), *i2 = ch[2].Row<float>(y);
    float* qo = q.Row<float>(y);
    for (int x = 0; x < cols; ++x)
      qo[x] = bp[x] ? std::clamp(p0[x] * i0[x] + p1[x] * i1[x] + p2[x] * i2[x] + pb[x], 0.f, 1.f)
                    : p_in[x];
  }
  return q;
}
}  // namespace

Image BuildLasSkyGuard(ImageView depth) {
  if (depth.Empty() || depth.type != PixelType::F32 || depth.channels != 1)
    return {};
  const int w = depth.width, h = depth.height;
  Image guard = Image::Create(w, h, 1, PixelType::U8, true);
  // Keep LasGuardValid strictly from raw depth > 0 so canopy-pore locking stays exact.
  Image las_filled = Image::Create(w, h, 1, PixelType::F32, false);
  for (int y = 0; y < h; ++y) {
    const float* row = depth.Row<float>(y);
    uint8_t* grow = guard.Row<uint8_t>(y);
    float* frow = las_filled.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = row[x];
      if (d > 0.f && std::isfinite(d)) {
        grow[x] = LasGuardValid;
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
  const size_t n = guard.Pixels();
  for (size_t i = 0; i < n; ++i)
    if (interior.bytes[i])
      guard.bytes[i] |= LasGuardInterior;
  return guard;
}

uint64_t RescueLasInteriorSky(ImageView las_sky_guard, Image& mask) {
  if (las_sky_guard.Empty() || mask.Empty() || las_sky_guard.type != PixelType::U8 ||
      las_sky_guard.channels != 1 || mask.type != PixelType::U8 || mask.channels != 1)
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
    const uint8_t* grow = las_sky_guard.Row<uint8_t>(gy);
    for (int x = 0; x < w; ++x) {
      if (mrow[x] == 128 && (grow[gx_map[size_t(x)]] & LasGuardInterior)) {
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
    const Image sky = EqU8(mask, 128);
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
    if (!context.las_sky_guard[id].Empty()) {
      const auto& lg = context.las_sky_guard[id];
      const double sx = double(lg.width) / double(camera.width);
      const double sy = double(lg.height) / double(camera.height);
      for (int y = 0; y < roi.height; ++y) {
        const int ly = std::min(int(std::floor((roi.y + y) * sy)), lg.height - 1);
        const uint8_t* lrow = lg.Row<uint8_t>(ly);
        uint8_t* dst = las_lock.Row<uint8_t>(y);
        for (int x = 0; x < roi.width; ++x)
          dst[x] = (lrow[std::min(int(std::floor((roi.x + x) * sx)), lg.width - 1)] &
                    LasGuardValid)
                       ? uint8_t(255)
                       : uint8_t(0);
      }
    }
    Image mask_roi = Crop(mask, roi);
    const Image dom_roi = Crop(context.full_domains[cam_idx], roi);
    const Image active_roi = AndU8(NeqU8(dom_roi, 0), NeqU8(mask_roi, 0));
    const Image editable_to_sky = AndU8(active_roi, EqU8(las_lock, 0));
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
    const Image band = AndU8(AndNotU8(sky_outer, sky_core), active_roi);
    const auto ds_x_axes = BuildResizeAxis(mu_sky_ds[0].width, roi.width);
    const auto ds_y_axes = BuildResizeAxis(mu_sky_ds[0].height, roi.height);
    const auto& lut = ByteToFloatLut();
    Image p0 = Image::Create(roi.width, roi.height, 1, PixelType::F32, false);
    for (int y = 0; y < roi.height; ++y) {
      const uint8_t* bp = band.Row<uint8_t>(y);
      const uint8_t* mp = mask_roi.Row<uint8_t>(y);
      const uint8_t* dp = dom_roi.Row<uint8_t>(y);
      const uint8_t* sp = sky_roi.Row<uint8_t>(y);
      const float* pp = p_prior.Row<float>(y);
      const uint8_t* bgr_p = bgr_roi.Row<uint8_t>(y);
      const AxisSample& ys = ds_y_axes[size_t(y)];
      float* out = p0.Row<float>(y);
      for (int x = 0; x < roi.width; ++x) {
        if (!mp[x] || !dp[x]) {
          out[x] = 0.f;
        } else if (bp[x]) {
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
        } else {
          out[x] = sp[x] ? 1.f : 0.f;
        }
      }
    }
    const Image alpha_sky = GuidedFilterColor(bgr_roi, p0, band, r_gf, 1e-3f, true);
    // One-way edge rescue (128 -> 255 only): preserves thin wires/poles dropped into 128 without
    // letting color-only sky Gaussians erode bright white concrete pillars/beams into 128 sky.
    for (int y = 0; y < roi.height; ++y) {
      const uint8_t* bp = band.Row<uint8_t>(y);
      const float* ap = alpha_sky.Row<float>(y);
      uint8_t* mp = mask_roi.Row<uint8_t>(y);
      uint8_t* dst_full = mask.Row<uint8_t>(roi.y + y) + roi.x;
      for (int x = 0; x < roi.width; ++x) {
        if (!bp[x] || mp[x] != 128)
          continue;
        if (ap[x] < float(SkyEdgeAlphaThreshold)) {
          mp[x] = 255;
          dst_full[x] = 255;
          ++counts.sky_edge_to_static;
        }
      }
    }
    const Image mask_is_255 = EqU8(mask_roi, 255);
    const Image canopy_zone =
        AndU8(AndNotU8(sky_canopy, sky_roi), AndU8(editable_to_sky, mask_is_255));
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
    RefineCanopyPores(cc, editable_to_sky, mask_is_255, bgr_roi, lut, roi.width, roi.height, 4,
                      max_pore_area, 5, 4, 12, SkyCanopyFoliageBorderShare, pore_to_sky);
    const Image new_pore_sky = AndU8(pore_to_sky, mask_is_255);
    counts.sky_edge_to_sky += uint64_t(CountNonZero(new_pore_sky));
    SetCropMaskWhere(mask, roi, new_pore_sky, 128);
    return;
  }

  // Half-res (~2K) refinement for > 2200px photos; GuidedFilterColor runs with allow_half_sub=false
  // so its effective filtering resolution stays identical while cutting CPU work by 4x.
  const Image bgr = ReadImage(context.scene.images[id].source, ImageReadMode::ColorHalf);
  if (bgr.Empty() || bgr.channels != 3 ||
      std::abs(bgr.width * 2 - camera.width) > 2 || std::abs(bgr.height * 2 - camera.height) > 2)
    throw std::runtime_error("Half-res photo size differs from its camera: " +
                             context.scene.images[id].name);
  const int work_w = bgr.width, work_h = bgr.height;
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

  const bool has_las_guard = !context.las_sky_guard[id].Empty();
  const auto& lg = context.las_sky_guard[id];
  const double las_sx_scale = has_las_guard ? double(lg.width) / double(camera.width) : 0.0;
  const double las_sy_scale = has_las_guard ? double(lg.height) / double(camera.height) : 0.0;
  std::vector<int> las_sx_full;
  if (has_las_guard) {
    las_sx_full.resize(static_cast<size_t>(roi_full.width));
    for (int x = 0; x < roi_full.width; ++x)
      las_sx_full[size_t(x)] =
          std::min(int(std::floor((roi_full.x + x) * las_sx_scale)), lg.width - 1);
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
    const uint8_t* lrow =
        has_las_guard
            ? lg.Row<uint8_t>(
                  std::min(int(std::floor((roi_full.y + fy) * las_sy_scale)), lg.height - 1))
            : nullptr;
    uint8_t* mw = mask_roi_w.Row<uint8_t>(y);
    uint8_t* dw = dom_roi_w.Row<uint8_t>(y);
    uint8_t* lw = las_lock_w.Row<uint8_t>(y);
    for (int x = 0; x < roi_w.width; ++x) {
      const int fx = full_sx[size_t(x)];
      mw[x] = mrow[fx];
      dw[x] = drow[fx];
      lw[x] = (lrow && (lrow[las_sx_full[size_t(fx)]] & LasGuardValid)) ? uint8_t(255) : uint8_t(0);
    }
  }

  const Image sky_roi_w = EqU8(mask_roi_w, 128);
  const Image sky_padded_w = CopyMakeBorder(sky_roi_w, 1, 1, 1, 1, BorderMode::Constant, 0.0);
  const Image dist_in_w = DistanceTransformL2(sky_padded_w);
  const Image sky_core_w = GtF32(Crop(dist_in_w, {1, 1, roi_w.width, roi_w.height}), float(r_in));
  if (CountNonZero(sky_core_w) < 16)
    return;
  const Image active_w = AndU8(NeqU8(dom_roi_w, 0), NeqU8(mask_roi_w, 0));
  const Image editable_to_sky_w = AndU8(active_w, EqU8(las_lock_w, 0));
  const Image dist_out_w = DistanceTransformL2(EqU8(sky_roi_w, 0));
  const Image sky_outer_w = LeF32(dist_out_w, float(r_out));
  const Image sky_fg_shell_w = LeF32(dist_out_w, float(r_fg));
  const Image sky_canopy_w = LeF32(dist_out_w, float(r_canopy));
  const Image mask_eq_255_w = EqU8(mask_roi_w, 255);
  Image fg_seed_w = OrU8(AndU8(AndNotU8(sky_fg_shell_w, sky_outer_w), mask_eq_255_w),
                         AndU8(AndU8(sky_outer_w, mask_eq_255_w), NeqU8(las_lock_w, 0)));
  if (CountNonZero(fg_seed_w) < 16)
    fg_seed_w = AndU8(mask_eq_255_w, NeqU8(dom_roi_w, 0));
  if (CountNonZero(fg_seed_w) < 16)
    return;

  const Image bgr_roi_w = Crop(bgr, roi_w);
  std::array<Image, 3> mu_sky_ds, var_sky_ds, mu_fg_ds, var_fg_ds;
  LocalColorStats(bgr_roi_w, sky_core_w, 2 * r_stat + 1, .03f * .03f, mu_sky_ds, var_sky_ds);
  LocalColorStats(bgr_roi_w, fg_seed_w, 2 * r_stat + 1, .05f * .05f, mu_fg_ds, var_fg_ds);
  const Image p_prior_w =
      BoxFilterF32(sky_roi_w, 2 * r_gf + 1, 2 * r_gf + 1, true, BorderMode::Reflect101);
  const Image band_w = AndU8(AndNotU8(sky_outer_w, sky_core_w), active_w);
  const auto ds_x_axes = BuildResizeAxis(mu_sky_ds[0].width, roi_w.width);
  const auto ds_y_axes = BuildResizeAxis(mu_sky_ds[0].height, roi_w.height);
  const auto& lut = ByteToFloatLut();
  Image p0_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::F32, false);
  for (int y = 0; y < roi_w.height; ++y) {
    const uint8_t* bp = band_w.Row<uint8_t>(y);
    const uint8_t* mp = mask_roi_w.Row<uint8_t>(y);
    const uint8_t* dp = dom_roi_w.Row<uint8_t>(y);
    const uint8_t* sp = sky_roi_w.Row<uint8_t>(y);
    const float* pp = p_prior_w.Row<float>(y);
    const uint8_t* bgr_p = bgr_roi_w.Row<uint8_t>(y);
    const AxisSample& ys = ds_y_axes[size_t(y)];
    float* out = p0_w.Row<float>(y);
    for (int x = 0; x < roi_w.width; ++x) {
      if (!mp[x] || !dp[x]) {
        out[x] = 0.f;
      } else if (bp[x]) {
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
      } else {
        out[x] = sp[x] ? 1.f : 0.f;
      }
    }
  }
  const Image alpha_sky_w = GuidedFilterColor(bgr_roi_w, p0_w, band_w, r_gf, 1e-3f, false);
  for (int y = 0; y < roi_w.height; ++y) {
    const uint8_t* bp = band_w.Row<uint8_t>(y);
    const float* ap = alpha_sky_w.Row<float>(y);
    uint8_t* mp = mask_roi_w.Row<uint8_t>(y);
    for (int x = 0; x < roi_w.width; ++x)
      if (bp[x] && mp[x] == 128 && ap[x] < float(SkyEdgeAlphaThreshold))
        mp[x] = 255;
  }

  const Image mask_is_255_w = EqU8(mask_roi_w, 255);
  const Image canopy_zone_w =
      AndU8(AndNotU8(sky_canopy_w, sky_roi_w), AndU8(editable_to_sky_w, mask_is_255_w));
  Image pore_cand_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::U8, true);
  for (int y = 0; y < roi_w.height; ++y) {
    const uint8_t* cz = canopy_zone_w.Row<uint8_t>(y);
    const uint8_t* bgr_p = bgr_roi_w.Row<uint8_t>(y);
    const AxisSample& ys = ds_y_axes[size_t(y)];
    uint8_t* po = pore_cand_w.Row<uint8_t>(y);
    for (int x = 0; x < roi_w.width; ++x) {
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
  Image new_pore_sky_w;
  if (CountNonZero(pore_cand_w) > 0) {
    const ConnectedComponents cc = ConnectedComponentsWithStats(pore_cand_w, 8);
    Image pore_to_sky_w = Image::Create(roi_w.width, roi_w.height, 1, PixelType::U8, true);
    RefineCanopyPores(cc, editable_to_sky_w, mask_is_255_w, bgr_roi_w, lut, roi_w.width,
                      roi_w.height, 2, max_pore_area, 3, 2, 6, SkyCanopyFoliageBorderShare,
                      pore_to_sky_w);
    if (CountNonZero(pore_to_sky_w) > 0)
      new_pore_sky_w = AndU8(pore_to_sky_w, mask_is_255_w);
  }

  const bool has_pores = !new_pore_sky_w.Empty() && CountNonZero(new_pore_sky_w) > 0;
  std::vector<uint8_t> row_active_w(static_cast<size_t>(roi_w.height), 0);
  for (int wy = 0; wy < roi_w.height; ++wy) {
    const uint8_t* br = band_w.Row<uint8_t>(wy);
    const uint8_t* pr = has_pores ? new_pore_sky_w.Row<uint8_t>(wy) : nullptr;
    for (int wx = 0; wx < roi_w.width; ++wx) {
      if (br[wx] || (pr && pr[wx])) {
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
    const uint8_t* br = band_w.Row<uint8_t>(wy);
    const uint8_t* pr = has_pores ? new_pore_sky_w.Row<uint8_t>(wy) : nullptr;
    const AxisSample& ay = alpha_y_axes[size_t(y)];
    const uint8_t* df = full_dom.Row<uint8_t>(roi_full.y + y) + roi_full.x;
    const uint8_t* lrow =
        has_las_guard
            ? lg.Row<uint8_t>(
                  std::min(int(std::floor((roi_full.y + y) * las_sy_scale)), lg.height - 1))
            : nullptr;
    uint8_t* dst = mask.Row<uint8_t>(roi_full.y + y) + roi_full.x;
    for (int x = 0; x < roi_full.width; ++x) {
      const int wx = nn_x_map[size_t(x)];
      const uint8_t b = br[wx];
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
      } else if (p && dst[x] == 255 && !(lrow && (lrow[las_sx_full[size_t(x)]] & LasGuardValid))) {
        dst[x] = 128;
        ++counts.sky_edge_to_sky;
      }
    }
  }
}

}  // namespace geosun::static_masks_internal
