#include "gpu/photometric_norm_cuda.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace geosun {
namespace {

constexpr int kLinLutSize = 16384;
constexpr float kSatLoLin = 0.88f;
constexpr float kSatHiLin = 0.985f;
constexpr float kInvSatSpan = 1.0f / (kSatHiLin - kSatLoLin);
constexpr float kKnee = 0.92f;
constexpr float kHeadroom = 1.0f - kKnee;

constexpr float kBlindUnderMaxLuma = 0.055f;
constexpr float kBlindUnderMaxChannel = 0.12f;
constexpr float kBlindUnderMaxContrast = 0.050f;
constexpr float kBlindOverMinChannel = 0.96f;
constexpr float kBlindOverMaxContrast = 0.030f;

__device__ __forceinline__ float SoftKneeDevice(float v) {
  if (!(v > 0.0f))
    return 0.0f;
  if (v <= kKnee)
    return v;
  if (!isfinite(v))
    return 1.0f;
  const float over = v - kKnee;
  return fminf(fmaxf(kKnee + kHeadroom * (over / (over + kHeadroom)), 0.0f), 1.0f);
}

__device__ __forceinline__ void WriteNormalizedPixelDevice(
    uint8_t r_u8, uint8_t g_u8, uint8_t b_u8, float iv_r, float iv_g, float iv_b,
    const float* __restrict__ srgb_to_lin, const uint8_t* __restrict__ lin_to_srgb, float exp_gain,
    float wb_r, float wb_g, float wb_b, float wb_sat, bool highlight_wb_enabled, uint8_t* dst) {
  const float sr = srgb_to_lin[r_u8];
  const float sg = srgb_to_lin[g_u8];
  const float sb = srgb_to_lin[b_u8];
  const float min_lin = fminf(sr, fminf(sg, sb));
  float er = wb_r;
  float eg = wb_g;
  float eb = wb_b;
  if (highlight_wb_enabled && min_lin > kSatLoLin) {
    const float u = fminf(1.0f, (min_lin - kSatLoLin) * kInvSatSpan);
    const float t = u * u * (3.0f - 2.0f * u);
    er += t * (wb_sat - wb_r);
    eg += t * (wb_sat - wb_g);
    eb += t * (wb_sat - wb_b);
  }
  const float lr = SoftKneeDevice(sr * exp_gain * er * iv_r);
  const float lg = SoftKneeDevice(sg * exp_gain * eg * iv_g);
  const float lb = SoftKneeDevice(sb * exp_gain * eb * iv_b);
  dst[0] = lin_to_srgb[int(lr * float(kLinLutSize) + 0.5f)];
  dst[1] = lin_to_srgb[int(lg * float(kLinLutSize) + 0.5f)];
  dst[2] = lin_to_srgb[int(lb * float(kLinLutSize) + 0.5f)];
}

__global__ void PhotometricNormalizeMapKernel(
    const uint8_t* __restrict__ src_rgb, int src_w, int crop_x, int crop_y, int out_w, int out_h,
    const float* __restrict__ map_rgb, const float* __restrict__ srgb_to_lin,
    const uint8_t* __restrict__ lin_to_srgb, float exp_gain, float wb_r, float wb_g, float wb_b,
    float wb_sat, bool highlight_wb_enabled, uint8_t* __restrict__ dst_rgb) {
  const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= out_w || y >= out_h)
    return;
  const size_t src_off = (size_t(crop_y + y) * size_t(src_w) + size_t(crop_x + x)) * 3u;
  const size_t dst_off = (size_t(y) * size_t(out_w) + size_t(x)) * 3u;
  WriteNormalizedPixelDevice(src_rgb[src_off + 0], src_rgb[src_off + 1], src_rgb[src_off + 2],
                             map_rgb[dst_off + 0], map_rgb[dst_off + 1], map_rgb[dst_off + 2],
                             srgb_to_lin, lin_to_srgb, exp_gain, wb_r, wb_g, wb_b, wb_sat,
                             highlight_wb_enabled, dst_rgb + dst_off);
}

__global__ void PhotometricNormalizeLutKernel(
    const uint8_t* __restrict__ src_rgb, int src_w, int crop_x, int crop_y, int out_w, int out_h,
    const float* __restrict__ lut_rgb, int lut_size, double rd_sq_scale, double fx, double fy,
    double cx, double cy, const float* __restrict__ srgb_to_lin,
    const uint8_t* __restrict__ lin_to_srgb, float exp_gain, float wb_r, float wb_g, float wb_b,
    float wb_sat, bool highlight_wb_enabled, uint8_t* __restrict__ dst_rgb) {
  const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= out_w || y >= out_h)
    return;
  const double dx = (double(crop_x + x) + 0.5 - cx) / fx;
  const double dy = (double(crop_y + y) + 0.5 - cy) / fy;
  const double rd2 = dx * dx + dy * dy;
  const double fidx = fmin(rd2 * rd_sq_scale, double(lut_size));
  const int idx0 = min(int(fidx), lut_size - 1);
  const float frac = float(fidx - double(idx0));
  const float w0 = 1.0f - frac;
  const size_t stride = size_t(lut_size + 1);
  const float iv_r = lut_rgb[0 * stride + size_t(idx0)] * w0 +
                     lut_rgb[0 * stride + size_t(idx0 + 1)] * frac;
  const float iv_g = lut_rgb[1 * stride + size_t(idx0)] * w0 +
                     lut_rgb[1 * stride + size_t(idx0 + 1)] * frac;
  const float iv_b = lut_rgb[2 * stride + size_t(idx0)] * w0 +
                     lut_rgb[2 * stride + size_t(idx0 + 1)] * frac;
  const size_t src_off = (size_t(crop_y + y) * size_t(src_w) + size_t(crop_x + x)) * 3u;
  const size_t dst_off = (size_t(y) * size_t(out_w) + size_t(x)) * 3u;
  WriteNormalizedPixelDevice(src_rgb[src_off + 0], src_rgb[src_off + 1], src_rgb[src_off + 2],
                             iv_r, iv_g, iv_b, srgb_to_lin, lin_to_srgb, exp_gain, wb_r, wb_g, wb_b,
                             wb_sat, highlight_wb_enabled, dst_rgb + dst_off);
}

__device__ __forceinline__ uint8_t ClampU8Round(float v) {
  const int iv = int(v + 0.5f);
  return uint8_t(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

__device__ __forceinline__ void EvalAreaOrLinearPixel(
    const uint8_t* __restrict__ src, int src_w, int crop_x, int crop_y, int crop_w, int crop_h,
    int cx, int cy, int content_w, int content_h, float& out_r, float& out_g, float& out_b) {
  if (content_w == crop_w && content_h == crop_h) {
    const size_t off = (size_t(crop_y + cy) * size_t(src_w) + size_t(crop_x + cx)) * 3u;
    out_r = float(src[off + 0]);
    out_g = float(src[off + 1]);
    out_b = float(src[off + 2]);
    return;
  }

  // Axis X span (Area when downscaling, Linear when upscaling/equal, matching Resize()).
  int x0 = 0, x1 = 0;
  double x_lo = 0.0, x_hi = 0.0, x_inv = 1.0;
  bool x_linear = (content_w >= crop_w);
  int lx0 = 0, lx1 = 0;
  float lwx0 = 1.0f, lwx1 = 0.0f;
  if (!x_linear) {
    const double sx = double(crop_w) / double(content_w);
    x_lo = double(cx) * sx;
    x_hi = double(cx + 1) * sx;
    x0 = max(0, int(floor(x_lo)));
    x1 = min(crop_w - 1, int(ceil(x_hi)) - 1);
    double sum_x = 0.0;
    for (int ix = x0; ix <= x1; ++ix)
      sum_x += fmax(0.0, fmin(x_hi, double(ix + 1)) - fmax(x_lo, double(ix)));
    x_inv = (sum_x > 0.0) ? (1.0 / sum_x) : 1.0;
  } else {
    const double fx = (double(cx) + 0.5) * (double(crop_w) / double(content_w)) - 0.5;
    const int s0 = int(floor(fx));
    const double a = fx - double(s0);
    lx0 = max(0, min(crop_w - 1, s0));
    lx1 = max(0, min(crop_w - 1, s0 + 1));
    if (lx1 == lx0 + 1) {
      lwx0 = float(1.0 - a);
      lwx1 = float(a);
    }
  }

  // Axis Y span
  int y0 = 0, y1 = 0;
  double y_lo = 0.0, y_hi = 0.0, y_inv = 1.0;
  bool y_linear = (content_h >= crop_h);
  int ly0 = 0, ly1 = 0;
  float lwy0 = 1.0f, lwy1 = 0.0f;
  if (!y_linear) {
    const double sy = double(crop_h) / double(content_h);
    y_lo = double(cy) * sy;
    y_hi = double(cy + 1) * sy;
    y0 = max(0, int(floor(y_lo)));
    y1 = min(crop_h - 1, int(ceil(y_hi)) - 1);
    double sum_y = 0.0;
    for (int iy = y0; iy <= y1; ++iy)
      sum_y += fmax(0.0, fmin(y_hi, double(iy + 1)) - fmax(y_lo, double(iy)));
    y_inv = (sum_y > 0.0) ? (1.0 / sum_y) : 1.0;
  } else {
    const double fy = (double(cy) + 0.5) * (double(crop_h) / double(content_h)) - 0.5;
    const int s0 = int(floor(fy));
    const double a = fy - double(s0);
    ly0 = max(0, min(crop_h - 1, s0));
    ly1 = max(0, min(crop_h - 1, s0 + 1));
    if (ly1 == ly0 + 1) {
      lwy0 = float(1.0 - a);
      lwy1 = float(a);
    }
  }

  auto eval_row = [&](int iy, float& rr, float& rg, float& rb) {
    const uint8_t* row = src + (size_t(crop_y + iy) * size_t(src_w) + size_t(crop_x)) * 3u;
    if (x_linear) {
      const size_t o0 = size_t(lx0) * 3u;
      const size_t o1 = size_t(lx1) * 3u;
      rr = lwx0 * float(row[o0 + 0]) + lwx1 * float(row[o1 + 0]);
      rg = lwx0 * float(row[o0 + 1]) + lwx1 * float(row[o1 + 1]);
      rb = lwx0 * float(row[o0 + 2]) + lwx1 * float(row[o1 + 2]);
      return;
    }
    rr = 0.0f;
    rg = 0.0f;
    rb = 0.0f;
    for (int ix = x0; ix <= x1; ++ix) {
      const double ov = fmax(0.0, fmin(x_hi, double(ix + 1)) - fmax(x_lo, double(ix)));
      const float wx = float(ov * x_inv);
      const size_t o = size_t(ix) * 3u;
      rr += wx * float(row[o + 0]);
      rg += wx * float(row[o + 1]);
      rb += wx * float(row[o + 2]);
    }
  };

  if (y_linear) {
    float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
    eval_row(ly0, r0, g0, b0);
    if (lwy1 > 0.0f) {
      float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
      eval_row(ly1, r1, g1, b1);
      out_r = lwy0 * r0 + lwy1 * r1;
      out_g = lwy0 * g0 + lwy1 * g1;
      out_b = lwy0 * b0 + lwy1 * b1;
    } else {
      out_r = r0;
      out_g = g0;
      out_b = b0;
    }
    return;
  }

  float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
  for (int iy = y0; iy <= y1; ++iy) {
    const double ov = fmax(0.0, fmin(y_hi, double(iy + 1)) - fmax(y_lo, double(iy)));
    const float wy = float(ov * y_inv);
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    eval_row(iy, rr, rg, rb);
    acc_r += wy * rr;
    acc_g += wy * rg;
    acc_b += wy * rb;
  }
  out_r = acc_r;
  out_g = acc_g;
  out_b = acc_b;
}

template <bool FillLetterbox, bool SwapRb>
__global__ void CropResizeAreaRgbKernel(const uint8_t* __restrict__ src_rgb, int src_w, int crop_x,
                                        int crop_y, int crop_w, int crop_h, int dst_w, int dst_h,
                                        int pad_x, int pad_y, int content_w, int content_h,
                                        uint8_t* __restrict__ dst) {
  const int dx = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int dy = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx >= dst_w || dy >= dst_h)
    return;
  const size_t dst_off = (size_t(dy) * size_t(dst_w) + size_t(dx)) * 3u;
  if (dx < pad_x || dx >= pad_x + content_w || dy < pad_y || dy >= pad_y + content_h) {
    if constexpr (FillLetterbox) {
      dst[dst_off + 0] = 128u;
      dst[dst_off + 1] = 128u;
      dst[dst_off + 2] = 128u;
    }
    return;
  }
  float rr = 0.0f, rg = 0.0f, rb = 0.0f;
  EvalAreaOrLinearPixel(src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, dx - pad_x, dy - pad_y,
                        content_w, content_h, rr, rg, rb);
  const uint8_t ur = ClampU8Round(rr);
  const uint8_t ug = ClampU8Round(rg);
  const uint8_t ub = ClampU8Round(rb);
  if constexpr (SwapRb) {
    dst[dst_off + 0] = ub;
    dst[dst_off + 1] = ug;
    dst[dst_off + 2] = ur;
  } else {
    dst[dst_off + 0] = ur;
    dst[dst_off + 1] = ug;
    dst[dst_off + 2] = ub;
  }
}

template <bool SwapRb>
__global__ void CropRgbU8Kernel(const uint8_t* __restrict__ src_rgb, int src_w, int crop_x,
                                int crop_y, int crop_w, int crop_h, uint8_t* __restrict__ dst) {
  const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= crop_w || y >= crop_h)
    return;
  const size_t src_off = (size_t(crop_y + y) * size_t(src_w) + size_t(crop_x + x)) * 3u;
  const size_t dst_off = (size_t(y) * size_t(crop_w) + size_t(x)) * 3u;
  const uint8_t r = src_rgb[src_off + 0];
  const uint8_t g = src_rgb[src_off + 1];
  const uint8_t b = src_rgb[src_off + 2];
  if constexpr (SwapRb) {
    dst[dst_off + 0] = b;
    dst[dst_off + 1] = g;
    dst[dst_off + 2] = r;
  } else {
    dst[dst_off + 0] = r;
    dst[dst_off + 1] = g;
    dst[dst_off + 2] = b;
  }
}

__global__ void SampleRgbPointsKernel(const uint8_t* __restrict__ rgb, int w, int h,
                                      const int* __restrict__ xy_pairs, int count,
                                      uint8_t* __restrict__ out_rgb) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count)
    return;
  const int rx = max(0, min(w - 1, xy_pairs[2 * i + 0]));
  const int ry = max(0, min(h - 1, xy_pairs[2 * i + 1]));
  const size_t src_off = (size_t(ry) * size_t(w) + size_t(rx)) * 3u;
  out_rgb[3 * i + 0] = rgb[src_off + 0];
  out_rgb[3 * i + 1] = rgb[src_off + 1];
  out_rgb[3 * i + 2] = rgb[src_off + 2];
}

constexpr float kSharpnessMaxRatio = 8.5f;  // Upper bound on 1.0f / (0.12f + 1e-4f) = 8.3264f
constexpr float kSharpnessBinWidth = kSharpnessMaxRatio / float(kSharpnessHistBins);
constexpr float kSharpnessInvBinWidth = float(kSharpnessHistBins) / kSharpnessMaxRatio;

__global__ void StaticMasksPass1MultiScaleKernel(
    const uint8_t* __restrict__ src_rgb, int src_w, int src_h, int diffuse_w, int diffuse_h,
    int photo_w, int photo_h, int quarter_w, int quarter_h, uint8_t* __restrict__ dst_diffuse_bgr,
    uint8_t* __restrict__ dst_photo_bgr, uint8_t* __restrict__ dst_quarter_gray) {
  const int dx = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int dy = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx < diffuse_w && dy < diffuse_h) {
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    EvalAreaOrLinearPixel(src_rgb, src_w, 0, 0, src_w, src_h, dx, dy, diffuse_w, diffuse_h, rr, rg,
                          rb);
    const size_t off = (size_t(dy) * size_t(diffuse_w) + size_t(dx)) * 3u;
    dst_diffuse_bgr[off + 0] = ClampU8Round(rb);
    dst_diffuse_bgr[off + 1] = ClampU8Round(rg);
    dst_diffuse_bgr[off + 2] = ClampU8Round(rr);
  }
  if (dx < photo_w && dy < photo_h) {
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    EvalAreaOrLinearPixel(src_rgb, src_w, 0, 0, src_w, src_h, dx, dy, photo_w, photo_h, rr, rg, rb);
    const size_t off = (size_t(dy) * size_t(photo_w) + size_t(dx)) * 3u;
    dst_photo_bgr[off + 0] = ClampU8Round(rb);
    dst_photo_bgr[off + 1] = ClampU8Round(rg);
    dst_photo_bgr[off + 2] = ClampU8Round(rr);
  }
  if (dx < quarter_w && dy < quarter_h) {
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    EvalAreaOrLinearPixel(src_rgb, src_w, 0, 0, src_w, src_h, dx, dy, quarter_w, quarter_h, rr, rg,
                          rb);
    const uint8_t ur = ClampU8Round(rr);
    const uint8_t ug = ClampU8Round(rg);
    const uint8_t ub = ClampU8Round(rb);
    const float gray = 0.114f * float(ub) + 0.587f * float(ug) + 0.299f * float(ur);
    dst_quarter_gray[size_t(dy) * size_t(quarter_w) + size_t(dx)] = ClampU8Round(gray);
  }
}

__global__ void SharpnessHistKernel(const uint8_t* __restrict__ gray, int q_w, int q_h,
                                    const uint8_t* __restrict__ valid_bits, int valid_w,
                                    int valid_h, uint32_t* __restrict__ hist_and_count) {
  const int lx = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int ly = int(blockIdx.y * blockDim.y + threadIdx.y);
  if (lx >= valid_w || ly >= valid_h)
    return;
  const size_t bit_idx = size_t(ly) * size_t(valid_w) + size_t(lx);
  if ((valid_bits[bit_idx >> 3] & uint8_t(1u << (bit_idx & 7))) == 0u)
    return;
  const int x = 3 + 2 * lx;
  const int y = 3 + 2 * ly;
  if (x >= q_w - 3 || y >= q_h - 3)
    return;
  constexpr float kInv255 = 1.0f / 255.0f;
  const uint8_t* row = gray + size_t(y) * size_t(q_w);
  const float center = float(row[x]) * kInv255;
  if (center >= 0.92f)
    return;
  const float cgrad = fmaxf(
      fabsf(float(row[x + 3]) * kInv255 - float(row[x - 3]) * kInv255),
      fabsf(float(gray[size_t(y + 3) * size_t(q_w) + size_t(x)]) * kInv255 -
            float(gray[size_t(y - 3) * size_t(q_w) + size_t(x)]) * kInv255));
  if (cgrad <= 0.12f)
    return;
  const float fgrad = fmaxf(
      fabsf(float(row[x + 1]) * kInv255 - float(row[x - 1]) * kInv255),
      fabsf(float(gray[size_t(y + 1) * size_t(q_w) + size_t(x)]) * kInv255 -
            float(gray[size_t(y - 1) * size_t(q_w) + size_t(x)]) * kInv255));
  const float ratio = fgrad / (cgrad + 1e-4f);
  int bin = int(ratio * kSharpnessInvBinWidth);
  if (bin < 0)
    bin = 0;
  else if (bin >= kSharpnessHistBins)
    bin = kSharpnessHistBins - 1;
  atomicAdd(&hist_and_count[bin], 1u);
  atomicAdd(&hist_and_count[kSharpnessHistBins], 1u);
}

__global__ void SharpnessP80ReduceKernel(const uint32_t* __restrict__ hist_and_count,
                                         uint32_t min_edges, GpuSharpnessResult* __restrict__ out) {
  const uint32_t count = hist_and_count[kSharpnessHistBins];
  out->edge_count = count;
  if (count < min_edges) {
    out->sharpness_p80 = -1.0f;
    return;
  }
  const uint32_t target =
      min(count - 1u, uint32_t(floor(0.80 * double(count - 1u))));
  uint32_t acc = 0u;
  for (int b = 0; b < kSharpnessHistBins; ++b) {
    acc += hist_and_count[b];
    if (acc > target) {
      out->sharpness_p80 = (float(b) + 0.5f) * kSharpnessBinWidth;
      return;
    }
  }
  out->sharpness_p80 = kSharpnessMaxRatio;
}

__global__ void WriteEmptySharpnessKernel(GpuSharpnessResult* __restrict__ out) {
  out->sharpness_p80 = -1.0f;
  out->edge_count = 0u;
}

__global__ void BuildPhotometricBlindMaskPackedKernel(const uint8_t* __restrict__ rgb, int w,
                                                      int h, size_t n_pixels, size_t n_bytes,
                                                      uint8_t* __restrict__ packed_out) {
  const size_t byte_idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (byte_idx >= n_bytes)
    return;
  constexpr float kInv255 = 1.0f / 255.0f;
  uint8_t packed = 0u;
  const size_t base = byte_idx * 8u;
  for (int bit = 0; bit < 8; ++bit) {
    const size_t idx = base + size_t(bit);
    if (idx >= n_pixels)
      break;
    const int y = int(idx / size_t(w));
    const int x = int(idx - size_t(y) * size_t(w));
    const size_t off = idx * 3u;
    const float r = float(rgb[off + 0]) * kInv255;
    const float g = float(rgb[off + 1]) * kInv255;
    const float b = float(rgb[off + 2]) * kInv255;
    const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float cmax = fmaxf(r, fmaxf(g, b));
    const float cmin = fminf(r, fminf(g, b));

    // Fast skip: pixels outside both dark and bright blind thresholds cannot set the bit.
    const bool maybe_dark = (luma <= kBlindUnderMaxLuma && cmax <= kBlindUnderMaxChannel);
    const bool maybe_bright = (cmin >= kBlindOverMinChannel);
    if (!maybe_dark && !maybe_bright)
      continue;

    const int y0 = max(0, y - 2);
    const int y1 = min(h - 1, y + 2);
    const int x0 = max(0, x - 2);
    const int x1 = min(w - 1, x + 2);
    float mn = luma;
    float mx = luma;
    for (int yy = y0; yy <= y1; ++yy) {
      const uint8_t* row = rgb + size_t(yy) * size_t(w) * 3u;
      for (int xx = x0; xx <= x1; ++xx) {
        const size_t noff = size_t(xx) * 3u;
        const float nl = 0.2126f * (float(row[noff + 0]) * kInv255) +
                         0.7152f * (float(row[noff + 1]) * kInv255) +
                         0.0722f * (float(row[noff + 2]) * kInv255);
        mn = fminf(mn, nl);
        mx = fmaxf(mx, nl);
      }
    }
    const float contrast = mx - mn;
    const bool dark_blind = maybe_dark && (contrast <= kBlindUnderMaxContrast);
    const bool bright_blind = maybe_bright && (contrast <= kBlindOverMaxContrast);
    if (dark_blind || bright_blind)
      packed |= uint8_t(1u << bit);
  }
  packed_out[byte_idx] = packed;
}

}  // namespace

PhotometricNormTables::PhotometricNormTables() {
  EnsureCudaDeviceOnCurrentThread();
  std::array<float, 256> h_srgb_to_lin{};
  for (int i = 0; i < 256; ++i) {
    const double c = double(i) / 255.0;
    h_srgb_to_lin[size_t(i)] =
        float(c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4));
  }
  std::vector<uint8_t> h_lin_to_srgb(size_t(kLinLutSize) + 1u);
  for (int i = 0; i <= kLinLutSize; ++i) {
    const double x = double(i) / double(kLinLutSize);
    const double s = x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
    h_lin_to_srgb[size_t(i)] = static_cast<uint8_t>(std::clamp(std::lround(s * 255.0), 0L, 255L));
  }
  srgb_to_lin = std::make_unique<DeviceBuffer>(h_srgb_to_lin.size() * sizeof(float));
  lin_to_srgb = std::make_unique<DeviceBuffer>(h_lin_to_srgb.size());
  CopyH2D(srgb_to_lin->data, h_srgb_to_lin.data(), srgb_to_lin->bytes);
  CopyH2D(lin_to_srgb->data, h_lin_to_srgb.data(), lin_to_srgb->bytes);
}

GpuVignettingData BuildGpuVignettingData(const Camera& cam, const VignettingLut& lut,
                                         const VignettingMap* optional_map) {
  EnsureCudaDeviceOnCurrentThread();
  GpuVignettingData out;
  out.rd_sq_scale = lut.rd_sq_scale;
  out.fx = cam.params[0];
  out.fy = cam.params[1];
  out.cx = cam.params[2];
  out.cy = cam.params[3];
  if (optional_map && optional_map->width > 0 && optional_map->height > 0 &&
      optional_map->inv_vig_rgb.size() ==
          size_t(optional_map->width) * size_t(optional_map->height) * 3u) {
    const size_t bytes = optional_map->inv_vig_rgb.size() * sizeof(float);
    out.map_rgb = std::make_unique<DeviceBuffer>(bytes);
    CopyH2D(out.map_rgb->data, optional_map->inv_vig_rgb.data(), bytes);
    out.map_width = optional_map->width;
    out.map_height = optional_map->height;
    return out;
  }
  const size_t stride = size_t(VignettingLut::kSize) + 1u;
  std::vector<float> packed(3u * stride, 1.0f);
  for (int ch = 0; ch < 3; ++ch) {
    const auto& src = lut.inv_vig[size_t(ch)];
    if (src.size() != stride)
      throw std::runtime_error("Invalid VignettingLut size for GPU upload");
    std::copy(src.begin(), src.end(), packed.begin() + std::ptrdiff_t(size_t(ch) * stride));
  }
  out.lut_rgb = std::make_unique<DeviceBuffer>(packed.size() * sizeof(float));
  CopyH2D(out.lut_rgb->data, packed.data(), out.lut_rgb->bytes);
  out.lut_size = VignettingLut::kSize;
  return out;
}

void LaunchPhotometricNormalizeCuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x,
                                    int crop_y, int out_w, int out_h, const GpuVignettingData& vig,
                                    const PhotometricNormTables& tables,
                                    const std::array<double, 3>& wb_gains, double pixel_ev_shift,
                                    uint8_t* d_dst_rgb, StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_src_rgb || !d_dst_rgb || !tables.srgb_to_lin || !tables.lin_to_srgb)
    throw std::invalid_argument("Null buffer passed to LaunchPhotometricNormalizeCuda");
  if (src_w <= 0 || src_h <= 0 || crop_x < 0 || crop_y < 0 || out_w <= 0 || out_h <= 0 ||
      crop_x + out_w > src_w || crop_y + out_h > src_h)
    throw std::invalid_argument("Crop window lies outside source dimensions on GPU");
  if (!std::isfinite(pixel_ev_shift) || !std::isfinite(wb_gains[0]) || !std::isfinite(wb_gains[1]) ||
      !std::isfinite(wb_gains[2]) || wb_gains[0] < 0.0 || wb_gains[1] < 0.0 || wb_gains[2] < 0.0)
    throw std::invalid_argument("Invalid photometric gains for GPU normalization");
  const float exp_gain = float(std::exp2(-pixel_ev_shift));
  if (!std::isfinite(exp_gain) || exp_gain < 0.0f)
    throw std::invalid_argument("Invalid exposure gain for GPU normalization");

  const float wb_r = float(wb_gains[0]);
  const float wb_g = float(wb_gains[1]);
  const float wb_b = float(wb_gains[2]);
  const bool highlight_wb_enabled = (wb_r > 0.0f && wb_g > 0.0f && wb_b > 0.0f);
  const float wb_sat = std::max({1.0f, wb_r, wb_g, wb_b});
  const dim3 block(32, 8);
  const dim3 grid(unsigned((out_w + 31) / 32), unsigned((out_h + 7) / 8));
  const cudaStream_t cs = ToCudaStream(stream);

  if (vig.HasMap() && vig.map_width == out_w && vig.map_height == out_h) {
    PhotometricNormalizeMapKernel<<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, out_w, out_h, static_cast<const float*>(vig.map_rgb->data),
        static_cast<const float*>(tables.srgb_to_lin->data),
        static_cast<const uint8_t*>(tables.lin_to_srgb->data), exp_gain, wb_r, wb_g, wb_b, wb_sat,
        highlight_wb_enabled, d_dst_rgb);
  } else if (vig.HasLut() && vig.fx > 0.0 && vig.fy > 0.0) {
    PhotometricNormalizeLutKernel<<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, out_w, out_h, static_cast<const float*>(vig.lut_rgb->data),
        vig.lut_size, vig.rd_sq_scale, vig.fx, vig.fy, vig.cx, vig.cy,
        static_cast<const float*>(tables.srgb_to_lin->data),
        static_cast<const uint8_t*>(tables.lin_to_srgb->data), exp_gain, wb_r, wb_g, wb_b, wb_sat,
        highlight_wb_enabled, d_dst_rgb);
  } else {
    throw std::invalid_argument("GpuVignettingData has neither matching map nor valid LUT");
  }
  CudaCheck(cudaGetLastError());
}

void LaunchCropResizeAreaRgbCuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x,
                                 int crop_y, int crop_w, int crop_h, int dst_w, int dst_h,
                                 int pad_x, int pad_y, int content_w, int content_h,
                                 bool fill_letterbox_128, bool swap_rb_to_bgr, uint8_t* d_dst,
                                 StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_src_rgb || !d_dst)
    throw std::invalid_argument("Null buffer passed to LaunchCropResizeAreaRgbCuda");
  if (src_w <= 0 || src_h <= 0 || crop_x < 0 || crop_y < 0 || crop_w <= 0 || crop_h <= 0 ||
      crop_x + crop_w > src_w || crop_y + crop_h > src_h || dst_w <= 0 || dst_h <= 0 ||
      pad_x < 0 || pad_y < 0 || content_w <= 0 || content_h <= 0 || pad_x + content_w > dst_w ||
      pad_y + content_h > dst_h)
    throw std::invalid_argument("Invalid dimensions passed to LaunchCropResizeAreaRgbCuda");

  const dim3 block(16, 16);
  const dim3 grid(unsigned((dst_w + 15) / 16), unsigned((dst_h + 15) / 16));
  const cudaStream_t cs = ToCudaStream(stream);
  if (fill_letterbox_128 && swap_rb_to_bgr)
    CropResizeAreaRgbKernel<true, true><<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h, pad_x, pad_y, content_w,
        content_h, d_dst);
  else if (fill_letterbox_128 && !swap_rb_to_bgr)
    CropResizeAreaRgbKernel<true, false><<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h, pad_x, pad_y, content_w,
        content_h, d_dst);
  else if (!fill_letterbox_128 && swap_rb_to_bgr)
    CropResizeAreaRgbKernel<false, true><<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h, pad_x, pad_y, content_w,
        content_h, d_dst);
  else
    CropResizeAreaRgbKernel<false, false><<<grid, block, 0, cs>>>(
        d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, dst_w, dst_h, pad_x, pad_y, content_w,
        content_h, d_dst);
  CudaCheck(cudaGetLastError());
}

void LaunchCropRgbU8Cuda(const uint8_t* d_src_rgb, int src_w, int src_h, int crop_x, int crop_y,
                         int crop_w, int crop_h, bool swap_rb_to_bgr, uint8_t* d_dst,
                         StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_src_rgb || !d_dst || src_w <= 0 || src_h <= 0 || crop_x < 0 || crop_y < 0 || crop_w <= 0 ||
      crop_h <= 0 || crop_x + crop_w > src_w || crop_y + crop_h > src_h)
    throw std::invalid_argument("Invalid arguments passed to LaunchCropRgbU8Cuda");
  const dim3 block(32, 8);
  const dim3 grid(unsigned((crop_w + 31) / 32), unsigned((crop_h + 7) / 8));
  const cudaStream_t cs = ToCudaStream(stream);
  if (swap_rb_to_bgr)
    CropRgbU8Kernel<true>
        <<<grid, block, 0, cs>>>(d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, d_dst);
  else
    CropRgbU8Kernel<false>
        <<<grid, block, 0, cs>>>(d_src_rgb, src_w, crop_x, crop_y, crop_w, crop_h, d_dst);
  CudaCheck(cudaGetLastError());
}

void LaunchSampleRgbPointsCuda(const uint8_t* d_rgb, int width, int height, const int* d_xy_pairs,
                               int count, uint8_t* d_out_rgb, StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (count <= 0)
    return;
  if (!d_rgb || !d_xy_pairs || !d_out_rgb || width <= 0 || height <= 0)
    throw std::invalid_argument("Invalid arguments passed to LaunchSampleRgbPointsCuda");
  SampleRgbPointsKernel<<<unsigned((count + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      d_rgb, width, height, d_xy_pairs, count, d_out_rgb);
  CudaCheck(cudaGetLastError());
}

void LaunchStaticMasksPass1DownsampleAndSharpnessCuda(
    const uint8_t* d_src_rgb, int src_w, int src_h, int diffuse_w, int diffuse_h, int photo_w,
    int photo_h, int quarter_w, int quarter_h, uint8_t* d_diffuse_bgr, uint8_t* d_photo_bgr,
    uint8_t* d_quarter_gray, const uint8_t* d_valid_lattice_bits, int valid_w, int valid_h,
    int min_edges, uint32_t* d_sharpness_hist, GpuSharpnessResult* d_sharpness_out,
    StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_src_rgb || !d_diffuse_bgr || !d_photo_bgr || !d_quarter_gray || src_w <= 0 || src_h <= 0 ||
      diffuse_w <= 0 || diffuse_h <= 0 || photo_w <= 0 || photo_h <= 0 || quarter_w <= 0 ||
      quarter_h <= 0)
    throw std::invalid_argument(
        "Invalid arguments passed to LaunchStaticMasksPass1DownsampleAndSharpnessCuda");
  const cudaStream_t cs = ToCudaStream(stream);
  const int max_w = std::max({diffuse_w, photo_w, quarter_w});
  const int max_h = std::max({diffuse_h, photo_h, quarter_h});
  const dim3 block(16, 16);
  const dim3 grid(unsigned((max_w + 15) / 16), unsigned((max_h + 15) / 16));
  StaticMasksPass1MultiScaleKernel<<<grid, block, 0, cs>>>(
      d_src_rgb, src_w, src_h, diffuse_w, diffuse_h, photo_w, photo_h, quarter_w, quarter_h,
      d_diffuse_bgr, d_photo_bgr, d_quarter_gray);
  CudaCheck(cudaGetLastError());

  if (!d_sharpness_out)
    return;
  if (!d_valid_lattice_bits || !d_sharpness_hist || quarter_w < 8 || quarter_h < 8 ||
      valid_w <= 0 || valid_h <= 0 || min_edges < 0) {
    WriteEmptySharpnessKernel<<<1, 1, 0, cs>>>(d_sharpness_out);
    CudaCheck(cudaGetLastError());
    return;
  }
  MemsetDeviceAsync(d_sharpness_hist, 0, kSharpnessHistScratchBytes, stream);
  const dim3 sgrid(unsigned((valid_w + 15) / 16), unsigned((valid_h + 15) / 16));
  SharpnessHistKernel<<<sgrid, block, 0, cs>>>(d_quarter_gray, quarter_w, quarter_h,
                                               d_valid_lattice_bits, valid_w, valid_h,
                                               d_sharpness_hist);
  CudaCheck(cudaGetLastError());
  SharpnessP80ReduceKernel<<<1, 1, 0, cs>>>(d_sharpness_hist, uint32_t(min_edges), d_sharpness_out);
  CudaCheck(cudaGetLastError());
}

void LaunchBuildPhotometricBlindMaskPackedCuda(const uint8_t* d_rgb, int width, int height,
                                               uint8_t* d_packed_out, StreamHandle stream) {
  EnsureCudaDeviceOnCurrentThread();
  if (!d_rgb || !d_packed_out || width <= 0 || height <= 0)
    throw std::invalid_argument(
        "Invalid arguments passed to LaunchBuildPhotometricBlindMaskPackedCuda");
  const size_t n_pixels = size_t(width) * size_t(height);
  const size_t n_bytes = (n_pixels + 7u) / 8u;
  BuildPhotometricBlindMaskPackedKernel<<<unsigned((n_bytes + 255u) / 256u), 256, 0,
                                          ToCudaStream(stream)>>>(d_rgb, width, height, n_pixels,
                                                                  n_bytes, d_packed_out);
  CudaCheck(cudaGetLastError());
}

}  // namespace geosun
