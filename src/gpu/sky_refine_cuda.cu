#include "gpu/sky_refine_cuda.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace geosun {
namespace {

constexpr float kDtInf = 1e18f;
constexpr uint8_t kInternalSkyCore = 0x01;
constexpr uint8_t kInternalFgPrimary = 0x02;
constexpr uint8_t kInternalFgFallback = 0x04;
constexpr uint8_t kInternalBand = 0x08;
constexpr uint8_t kInternalEditable = 0x10;
constexpr uint8_t kInternalCanopyZone = 0x20;

__device__ __forceinline__ int MapReflect101(int idx, int n) {
  if (n <= 1)
    return 0;
  while (idx < 0 || idx >= n) {
    if (idx < 0)
      idx = -idx;
    if (idx >= n)
      idx = 2 * (n - 1) - idx;
  }
  return idx;
}

__device__ __forceinline__ float SampleBilinearGrid(const float* grid, int gw, int gh, int dst_x,
                                                    int dst_y, int dst_w, int dst_h) {
  const float ux = fminf(fmaxf((float(dst_x) + 0.5f) * (float(gw) / float(dst_w)) - 0.5f, 0.f),
                         float(max(0, gw - 1)));
  const float uy = fminf(fmaxf((float(dst_y) + 0.5f) * (float(gh) / float(dst_h)) - 0.5f, 0.f),
                         float(max(0, gh - 1)));
  const int x0 = int(floorf(ux));
  const int y0 = int(floorf(uy));
  const int x1 = min(x0 + 1, gw - 1);
  const int y1 = min(y0 + 1, gh - 1);
  const float fx = ux - float(x0);
  const float fy = uy - float(y0);
  const float* r0 = grid + size_t(y0) * size_t(gw);
  const float* r1 = grid + size_t(y1) * size_t(gw);
  const float a = r0[x0] + fx * (r0[x1] - r0[x0]);
  const float b = r1[x0] + fx * (r1[x1] - r1[x0]);
  return a + fy * (b - a);
}

// 16x16 shared-memory transpose (in: [H x W], out: [W x H]).
__global__ void TransposeF32Kernel(const float* __restrict__ in, float* __restrict__ out, int w,
                                   int h) {
  __shared__ float tile[16][17];
  const int x = blockIdx.x * 16 + threadIdx.x;
  const int y = blockIdx.y * 16 + threadIdx.y;
  if (x < w && y < h)
    tile[threadIdx.y][threadIdx.x] = in[size_t(y) * size_t(w) + size_t(x)];
  __syncthreads();
  const int ox = blockIdx.y * 16 + threadIdx.x;
  const int oy = blockIdx.x * 16 + threadIdx.y;
  if (ox < h && oy < w)
    out[size_t(oy) * size_t(h) + size_t(ox)] = tile[threadIdx.x][threadIdx.y];
}

// Pass 1 of exact L2 distance transform along columns for binary sky predicate.
// PadBorderZero=true:  zero where mask != 128 AND at virtual y=-1, y=h (matches CopyMakeBorder(1,0)).
// PadBorderZero=false: zero where mask == 128, no border zeros (matches EqU8(sky_roi, 0)).
template <bool PadBorderZero>
__global__ void DtColsBinaryKernel(const uint8_t* __restrict__ mask, float* __restrict__ col_d2,
                                   int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= w)
    return;
  constexpr int kBig = 1000000;
  int last = PadBorderZero ? -1 : -kBig;
  for (int y = 0; y < h; ++y) {
    const uint8_t mv = mask[size_t(y) * size_t(w) + size_t(x)];
    const bool is_zero = PadBorderZero ? (mv != 128) : (mv == 128);
    if (is_zero)
      last = y;
    const int d = (!PadBorderZero && last < 0) ? kBig : (y - last);
    col_d2[size_t(y) * size_t(w) + size_t(x)] = float(d);
  }
  last = PadBorderZero ? h : (h + kBig);
  for (int y = h - 1; y >= 0; --y) {
    const uint8_t mv = mask[size_t(y) * size_t(w) + size_t(x)];
    const bool is_zero = PadBorderZero ? (mv != 128) : (mv == 128);
    if (is_zero)
      last = y;
    const int d_dn = (!PadBorderZero && last >= h) ? kBig : (last - y);
    const int d_up = int(col_d2[size_t(y) * size_t(w) + size_t(x)]);
    const int d = min(d_up, d_dn);
    col_d2[size_t(y) * size_t(w) + size_t(x)] = (d >= kBig) ? kDtInf : float(d) * float(d);
  }
}

// Pass 2 of exact Felzenszwalb-Huttenlocher L2 distance transform along rows, operating on
// transposed [W x H] arrays so all warp loads/stores (including v and z stacks) are coalesced.
template <bool PadBorderZero>
__global__ void DtRowsTransposedKernel(const float* __restrict__ f_t, float* __restrict__ out_t,
                                       int* __restrict__ v_buf, float* __restrict__ z_buf, int w,
                                       int h) {
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= h)
    return;
  const size_t stride = size_t(h);
  int k = 0;

  auto push_parabola = [&](int q, float fq) {
    if (fq >= kDtInf * 0.5f)
      return;
    while (k > 0) {
      const int r = v_buf[size_t(k - 1) * stride + size_t(y)];
      const float fr = (r < 0 || r >= w) ? 0.0f : f_t[size_t(r) * stride + size_t(y)];
      const float s =
          ((fq + float(q) * float(q)) - (fr + float(r) * float(r))) / (2.0f * float(q - r));
      if (s <= z_buf[size_t(k - 1) * stride + size_t(y)]) {
        --k;
      } else {
        v_buf[size_t(k) * stride + size_t(y)] = q;
        z_buf[size_t(k) * stride + size_t(y)] = s;
        ++k;
        z_buf[size_t(k) * stride + size_t(y)] = kDtInf;
        return;
      }
    }
    v_buf[size_t(y)] = q;
    z_buf[size_t(y)] = -kDtInf;
    z_buf[stride + size_t(y)] = kDtInf;
    k = 1;
  };

  if (PadBorderZero)
    push_parabola(-1, 0.0f);
  for (int q = 0; q < w; ++q)
    push_parabola(q, f_t[size_t(q) * stride + size_t(y)]);
  if (PadBorderZero)
    push_parabola(w, 0.0f);

  if (k == 0) {
    for (int q = 0; q < w; ++q)
      out_t[size_t(q) * stride + size_t(y)] = sqrtf(kDtInf);
    return;
  }
  int idx = 0;
  for (int q = 0; q < w; ++q) {
    while (z_buf[size_t(idx + 1) * stride + size_t(y)] < float(q))
      ++idx;
    const int r = v_buf[size_t(idx) * stride + size_t(y)];
    const float fr = (r < 0 || r >= w) ? 0.0f : f_t[size_t(r) * stride + size_t(y)];
    const float diff = float(q - r);
    out_t[size_t(q) * stride + size_t(y)] = sqrtf(diff * diff + fr);
  }
}

__global__ void ClassifyFlagsAndCountKernel(const uint8_t* __restrict__ mask,
                                            const uint8_t* __restrict__ dom,
                                            const uint8_t* __restrict__ las_lock,
                                            const float* __restrict__ dist_in,
                                            const float* __restrict__ dist_out,
                                            uint8_t* __restrict__ flags,
                                            unsigned long long* __restrict__ counts, int n,
                                            float r_in, float r_out, float r_fg, float r_canopy) {
  __shared__ unsigned int s_sky[256];
  __shared__ unsigned int s_fgp[256];
  __shared__ unsigned int s_fgf[256];
  unsigned int c_sky = 0, c_fgp = 0, c_fgf = 0;

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const uint8_t mv = mask[i];
    const uint8_t dv = dom[i];
    const uint8_t lv = las_lock[i];
    const bool sky_core = dist_in[i] > r_in;
    const float dout = dist_out[i];
    const bool sky_outer = dout <= r_out;
    const bool sky_fg_shell = dout <= r_fg;
    const bool sky_canopy = dout <= r_canopy;
    const bool active = (dv != 0 && mv != 0);
    const bool editable = active && (lv == 0);
    const bool is_255 = (mv == 255);
    const bool fg_primary =
        ((sky_fg_shell && !sky_outer && is_255) || (sky_outer && is_255 && lv != 0));
    const bool fg_fallback = (is_255 && dv != 0);
    const bool band = (sky_outer && !sky_core && active);
    const bool canopy_zone = (sky_canopy && is_255 && editable);

    uint8_t f = 0;
    if (sky_core) {
      f |= kInternalSkyCore;
      ++c_sky;
    }
    if (fg_primary) {
      f |= kInternalFgPrimary;
      ++c_fgp;
    }
    if (fg_fallback) {
      f |= kInternalFgFallback;
      ++c_fgf;
    }
    if (band)
      f |= kInternalBand;
    if (editable)
      f |= kInternalEditable;
    if (canopy_zone)
      f |= kInternalCanopyZone;
    flags[i] = f;
  }

  const int tid = threadIdx.x;
  s_sky[tid] = c_sky;
  s_fgp[tid] = c_fgp;
  s_fgf[tid] = c_fgf;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sky[tid] += s_sky[tid + stride];
      s_fgp[tid] += s_fgp[tid + stride];
      s_fgf[tid] += s_fgf[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_sky[0])
      atomicAdd(&counts[0], (unsigned long long)s_sky[0]);
    if (s_fgp[0])
      atomicAdd(&counts[1], (unsigned long long)s_fgp[0]);
    if (s_fgf[0])
      atomicAdd(&counts[2], (unsigned long long)s_fgf[0]);
  }
}

// 4x block accumulation for LocalColorStats in FP64 (matches CPU LocalColorStats).
__global__ void AccumLocalColorStats4xKernel(const uint8_t* __restrict__ bgr,
                                             const uint8_t* __restrict__ flags, uint8_t seed_bit,
                                             int w, int h, int cols_ds, int rows_ds,
                                             double* __restrict__ ds_planes,
                                             double* __restrict__ g_accum) {
  const int bx = blockIdx.x * blockDim.x + threadIdx.x;
  const int by = blockIdx.y * blockDim.y + threadIdx.y;
  double w_sum = 0.0;
  double c0 = 0.0, c1 = 0.0, c2 = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;

  if (bx < cols_ds && by < rows_ds) {
    const int y0 = by * 4;
    const int y1 = min(h, y0 + 4);
    const int x0 = bx * 4;
    const int x1 = min(w, x0 + 4);
    for (int y = y0; y < y1; ++y) {
      const size_t row_off = size_t(y) * size_t(w);
      for (int x = x0; x < x1; ++x) {
        const size_t idx = row_off + size_t(x);
        if (flags[idx] & seed_bit) {
          const uint8_t* px = bgr + idx * 3;
          const double v0 = double(float(double(px[0]) / 255.0));
          const double v1 = double(float(double(px[1]) / 255.0));
          const double v2 = double(float(double(px[2]) / 255.0));
          w_sum += 1.0;
          c0 += v0;
          c1 += v1;
          c2 += v2;
          s0 += v0 * v0;
          s1 += v1 * v1;
          s2 += v2 * v2;
        }
      }
    }
    const size_t ds_n = size_t(cols_ds) * size_t(rows_ds);
    const size_t di = size_t(by) * size_t(cols_ds) + size_t(bx);
    ds_planes[0 * ds_n + di] = w_sum;
    ds_planes[1 * ds_n + di] = c0;
    ds_planes[2 * ds_n + di] = c1;
    ds_planes[3 * ds_n + di] = c2;
    ds_planes[4 * ds_n + di] = s0;
    ds_planes[5 * ds_n + di] = s1;
    ds_planes[6 * ds_n + di] = s2;
  }

  __shared__ double sh[7][128];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  sh[0][tid] = w_sum;
  sh[1][tid] = c0;
  sh[2][tid] = c1;
  sh[3][tid] = c2;
  sh[4][tid] = s0;
  sh[5][tid] = s1;
  sh[6][tid] = s2;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 7; ++k)
        sh[k][tid] += sh[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0 && sh[0][0] > 0.0) {
    for (int k = 0; k < 7; ++k)
      atomicAdd(&g_accum[k], sh[k][0]);
  }
}

__global__ void BoxHorizF64Kernel(const double* __restrict__ in, double* __restrict__ out, int w,
                                  int h, int r) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y;
  if (y >= h || x >= w)
    return;
  const double* row = in + size_t(y) * size_t(w);
  double sum = 0.0;
  for (int dx = -r; dx <= r; ++dx)
    sum += row[MapReflect101(x + dx, w)];
  out[size_t(y) * size_t(w) + size_t(x)] = sum;
}

__global__ void BoxVertF64Kernel(const double* __restrict__ in, double* __restrict__ out, int w,
                                 int h, int r) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;
  double sum = 0.0;
  for (int dy = -r; dy <= r; ++dy)
    sum += in[size_t(MapReflect101(y + dy, h)) * size_t(w) + size_t(x)];
  out[size_t(y) * size_t(w) + size_t(x)] = sum;
}

__global__ void FinalizeLocalColorStatsKernel(const double* __restrict__ sw,
                                              const double* __restrict__ sm,
                                              const double* __restrict__ sm2,
                                              const double* __restrict__ g_accum, int channel,
                                              int n, float min_var, float* __restrict__ mean_out,
                                              float* __restrict__ var_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const double g_cnt = g_accum[0];
  float g_mean = 0.5f, g_var = 0.25f;
  if (g_cnt > 0.0) {
    const double gm = g_accum[1 + channel] / g_cnt;
    g_mean = float(gm);
    g_var = fmaxf(min_var, float(g_accum[4 + channel] / g_cnt - gm * gm));
  }
  const double cnt = sw[i];
  if (cnt >= 64.0) {
    const double m = sm[i] / cnt;
    mean_out[i] = float(m);
    var_out[i] = fmaxf(min_var, float(sm2[i] / cnt - m * m));
  } else if (cnt > 1.0) {
    const double m_loc = sm[i] / cnt;
    const float v_loc = fmaxf(min_var, float(sm2[i] / cnt - m_loc * m_loc));
    const float blend = float(cnt / 64.0);
    mean_out[i] = blend * float(m_loc) + (1.0f - blend) * g_mean;
    var_out[i] = fmaxf(min_var, blend * v_loc + (1.0f - blend) * g_var);
  } else {
    mean_out[i] = g_mean;
    var_out[i] = g_var;
  }
}

// Generic fused 1D horizontal box filter (Reflect101) with shared-memory halo caching.
// Mode: 0=plain float, 1=mask==128 ? 255.f : 0.f, 2=bgr[c]/255.f, 3=(bgr[c]/255.f)*p,
//       4=(bgr[c1]/255.f)*(bgr[c2]/255.f), 5=float a * float b.
template <int Mode>
__device__ __forceinline__ float EvalHorizInput(const float* f0, const float* f1,
                                                const uint8_t* u8_in, size_t idx, int c0, int c1) {
  if constexpr (Mode == 0)
    return f0[idx];
  else if constexpr (Mode == 1)
    return u8_in[idx] == 128 ? 255.0f : 0.0f;
  else if constexpr (Mode == 2)
    return float(u8_in[idx * 3 + c0]) * (1.0f / 255.0f);
  else if constexpr (Mode == 3)
    return (float(u8_in[idx * 3 + c0]) * (1.0f / 255.0f)) * f0[idx];
  else if constexpr (Mode == 4)
    return (float(u8_in[idx * 3 + c0]) * (1.0f / 255.0f)) *
           (float(u8_in[idx * 3 + c1]) * (1.0f / 255.0f));
  else
    return f0[idx] * f1[idx];
}

template <int Mode>
__global__ void BoxHorizF32SharedKernel(const float* __restrict__ f0, const float* __restrict__ f1,
                                        const uint8_t* __restrict__ u8_in, float* __restrict__ out,
                                        int w, int h, int r, int c0, int c1) {
  extern __shared__ float smem[];
  const int y = blockIdx.y;
  if (y >= h)
    return;
  const int x_base = blockIdx.x * blockDim.x;
  const int tile_w = blockDim.x + 2 * r;
  const size_t row_off = size_t(y) * size_t(w);
  for (int s = threadIdx.x; s < tile_w; s += blockDim.x) {
    const int sx = MapReflect101(x_base + s - r, w);
    smem[s] = EvalHorizInput<Mode>(f0, f1, u8_in, row_off + size_t(sx), c0, c1);
  }
  __syncthreads();
  const int x = x_base + threadIdx.x;
  if (x >= w)
    return;
  float sum = 0.0f;
  const int center = threadIdx.x + r;
  for (int dx = -r; dx <= r; ++dx)
    sum += smem[center + dx];
  out[row_off + size_t(x)] = sum;
}

template <int Mode>
__global__ void BoxHorizF32GlobalKernel(const float* __restrict__ f0, const float* __restrict__ f1,
                                        const uint8_t* __restrict__ u8_in, float* __restrict__ out,
                                        int w, int h, int r, int c0, int c1) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y;
  if (y >= h || x >= w)
    return;
  const size_t row_off = size_t(y) * size_t(w);
  float sum = 0.0f;
  for (int dx = -r; dx <= r; ++dx) {
    const int sx = MapReflect101(x + dx, w);
    sum += EvalHorizInput<Mode>(f0, f1, u8_in, row_off + size_t(sx), c0, c1);
  }
  out[row_off + size_t(x)] = sum;
}

// Vertical box filter pass with optional fused "- sub_a * sub_b + add_c" epilogue.
template <bool SubMul>
__global__ void BoxVertF32Kernel(const float* __restrict__ in, float* __restrict__ out,
                                 const float* __restrict__ sub_a, const float* __restrict__ sub_b,
                                 int w, int h, int r, float inv_area, float add_c) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;
  float sum = 0.0f;
  for (int dy = -r; dy <= r; ++dy)
    sum += in[size_t(MapReflect101(y + dy, h)) * size_t(w) + size_t(x)];
  const size_t idx = size_t(y) * size_t(w) + size_t(x);
  float val = sum * inv_area;
  if constexpr (SubMul)
    val = val - sub_a[idx] * sub_b[idx] + add_c;
  out[idx] = val;
}

__global__ void ComputeP0Kernel(const uint8_t* __restrict__ bgr, const uint8_t* __restrict__ mask,
                                const uint8_t* __restrict__ dom, const uint8_t* __restrict__ flags,
                                const float* __restrict__ p_prior,
                                const float* __restrict__ ds_stats, int w, int h, int ds_w,
                                int ds_h, float* __restrict__ p0_out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;
  const size_t idx = size_t(y) * size_t(w) + size_t(x);
  const uint8_t mv = mask[idx];
  const uint8_t dv = dom[idx];
  if (!mv || !dv) {
    p0_out[idx] = 0.0f;
    return;
  }
  if (!(flags[idx] & kInternalBand)) {
    p0_out[idx] = (mv == 128) ? 1.0f : 0.0f;
    return;
  }
  const size_t ds_n = size_t(ds_w) * size_t(ds_h);
  const float* mu_s0 = ds_stats + 0 * ds_n;
  const float* mu_s1 = ds_stats + 1 * ds_n;
  const float* mu_s2 = ds_stats + 2 * ds_n;
  const float* var_s0 = ds_stats + 3 * ds_n;
  const float* var_s1 = ds_stats + 4 * ds_n;
  const float* var_s2 = ds_stats + 5 * ds_n;
  const float* mu_f0 = ds_stats + 6 * ds_n;
  const float* mu_f1 = ds_stats + 7 * ds_n;
  const float* mu_f2 = ds_stats + 8 * ds_n;
  const float* var_f0 = ds_stats + 9 * ds_n;
  const float* var_f1 = ds_stats + 10 * ds_n;
  const float* var_f2 = ds_stats + 11 * ds_n;

  const uint8_t* px = bgr + idx * 3;
  constexpr float kInv255 = 1.0f / 255.0f;
  const float c0 = float(px[0]) * kInv255;
  const float c1 = float(px[1]) * kInv255;
  const float c2 = float(px[2]) * kInv255;

  const float d0s = c0 - SampleBilinearGrid(mu_s0, ds_w, ds_h, x, y, w, h);
  const float d1s = c1 - SampleBilinearGrid(mu_s1, ds_w, ds_h, x, y, w, h);
  const float d2s = c2 - SampleBilinearGrid(mu_s2, ds_w, ds_h, x, y, w, h);
  const float d0f = c0 - SampleBilinearGrid(mu_f0, ds_w, ds_h, x, y, w, h);
  const float d1f = c1 - SampleBilinearGrid(mu_f1, ds_w, ds_h, x, y, w, h);
  const float d2f = c2 - SampleBilinearGrid(mu_f2, ds_w, ds_h, x, y, w, h);

  const float vs0 = SampleBilinearGrid(var_s0, ds_w, ds_h, x, y, w, h);
  const float vs1 = SampleBilinearGrid(var_s1, ds_w, ds_h, x, y, w, h);
  const float vs2 = SampleBilinearGrid(var_s2, ds_w, ds_h, x, y, w, h);
  const float vf0 = SampleBilinearGrid(var_f0, ds_w, ds_h, x, y, w, h);
  const float vf1 = SampleBilinearGrid(var_f1, ds_w, ds_h, x, y, w, h);
  const float vf2 = SampleBilinearGrid(var_f2, ds_w, ds_h, x, y, w, h);

  const float d_sky2 =
      fminf(fmaxf(d0s * d0s / vs0 + d1s * d1s / vs1 + d2s * d2s / vs2, 0.0f), 36.0f);
  const float d_fg2 =
      fminf(fmaxf(d0f * d0f / vf0 + d1f * d1f / vf1 + d2f * d2f / vf2, 0.0f), 36.0f);
  const float prior = fminf(fmaxf(p_prior[idx] * kInv255, 0.15f), 0.85f);
  const float logit =
      fminf(fmaxf(logf(prior / (1.0f - prior)) + 0.5f * (d_fg2 - d_sky2), -20.0f), 20.0f);
  p0_out[idx] = 1.0f / (1.0f + expf(-logit));
}

// Exact Area downsample for GuidedFilterColor allow_half_sub=true (sub_w = w/2, sub_h = h/2).
__global__ void DownsampleAreaSubKernel(const uint8_t* __restrict__ bgr,
                                        const float* __restrict__ p0, int w, int h, int sub_w,
                                        int sub_h, float* __restrict__ ch0, float* __restrict__ ch1,
                                        float* __restrict__ ch2, float* __restrict__ p_sub) {
  const int sx = blockIdx.x * blockDim.x + threadIdx.x;
  const int sy = blockIdx.y * blockDim.y + threadIdx.y;
  if (sx >= sub_w || sy >= sub_h)
    return;
  constexpr float kInv255 = 1.0f / 255.0f;
  const size_t dst_idx = size_t(sy) * size_t(sub_w) + size_t(sx);
  if ((w & 1) == 0 && (h & 1) == 0) {
    const size_t r0 = size_t(2 * sy) * size_t(w) + size_t(2 * sx);
    const size_t r1 = r0 + size_t(w);
    const uint8_t* a = bgr + r0 * 3;
    const uint8_t* b = bgr + (r0 + 1) * 3;
    const uint8_t* c = bgr + r1 * 3;
    const uint8_t* d = bgr + (r1 + 1) * 3;
    ch0[dst_idx] = 0.25f * kInv255 * float(int(a[0]) + int(b[0]) + int(c[0]) + int(d[0]));
    ch1[dst_idx] = 0.25f * kInv255 * float(int(a[1]) + int(b[1]) + int(c[1]) + int(d[1]));
    ch2[dst_idx] = 0.25f * kInv255 * float(int(a[2]) + int(b[2]) + int(c[2]) + int(d[2]));
    p_sub[dst_idx] = 0.25f * (p0[r0] + p0[r0 + 1] + p0[r1] + p0[r1 + 1]);
    return;
  }
  const double scale_x = double(w) / double(sub_w);
  const double scale_y = double(h) / double(sub_h);
  const double x_lo = sx * scale_x, x_hi = (sx + 1) * scale_x;
  const double y_lo = sy * scale_y, y_hi = (sy + 1) * scale_y;
  const int ix0 = max(0, int(floor(x_lo)));
  const int ix1 = min(w - 1, int(ceil(x_hi)) - 1);
  const int iy0 = max(0, int(floor(y_lo)));
  const int iy1 = min(h - 1, int(ceil(y_hi)) - 1);
  double w_tot = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0, ap = 0.0;
  for (int iy = iy0; iy <= iy1; ++iy) {
    const double wy = fmax(0.0, fmin(y_hi, double(iy + 1)) - fmax(y_lo, double(iy)));
    for (int ix = ix0; ix <= ix1; ++ix) {
      const double wx = fmax(0.0, fmin(x_hi, double(ix + 1)) - fmax(x_lo, double(ix)));
      const double ww = wx * wy;
      const size_t si = size_t(iy) * size_t(w) + size_t(ix);
      const uint8_t* px = bgr + si * 3;
      a0 += ww * double(px[0]);
      a1 += ww * double(px[1]);
      a2 += ww * double(px[2]);
      ap += ww * double(p0[si]);
      w_tot += ww;
    }
  }
  const double inv = w_tot > 0.0 ? (1.0 / w_tot) : 1.0;
  ch0[dst_idx] = float(a0 * inv) * kInv255;
  ch1[dst_idx] = float(a1 * inv) * kInv255;
  ch2[dst_idx] = float(a2 * inv) * kInv255;
  p_sub[dst_idx] = float(ap * inv);
}

// Pixel-wise 3x3 symmetric Cramer solve in FP64; writes a[0..2], b in-place over v00..v11.
__global__ void SolveGuided3x3InPlaceKernel(float* __restrict__ v00, float* __restrict__ v01,
                                            float* __restrict__ v02, float* __restrict__ v11,
                                            const float* __restrict__ v12,
                                            const float* __restrict__ v22,
                                            const float* __restrict__ c0,
                                            const float* __restrict__ c1,
                                            const float* __restrict__ c2,
                                            const float* __restrict__ m0,
                                            const float* __restrict__ m1,
                                            const float* __restrict__ m2,
                                            const float* __restrict__ mp, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const double d00 = v00[i], d01 = v01[i], d02 = v02[i], d11 = v11[i], d12 = v12[i], d22 = v22[i];
  const double adj00 = d11 * d22 - d12 * d12;
  const double adj01 = d02 * d12 - d01 * d22;
  const double adj02 = d01 * d12 - d02 * d11;
  const double adj11 = d00 * d22 - d02 * d02;
  const double adj12 = d02 * d01 - d00 * d12;
  const double adj22 = d00 * d11 - d01 * d01;
  const double det = d00 * adj00 + d01 * adj01 + d02 * adj02;
  const double inv = det > 1e-12 ? (1.0 / det) : 0.0;
  const double k0 = c0[i], k1 = c1[i], k2 = c2[i];
  const double av0 = (adj00 * k0 + adj01 * k1 + adj02 * k2) * inv;
  const double av1 = (adj01 * k0 + adj11 * k1 + adj12 * k2) * inv;
  const double av2 = (adj02 * k0 + adj12 * k1 + adj22 * k2) * inv;
  v00[i] = float(av0);
  v01[i] = float(av1);
  v02[i] = float(av2);
  v11[i] = float(double(mp[i]) - av0 * double(m0[i]) - av1 * double(m1[i]) - av2 * double(m2[i]));
}

// Fused alpha_sky evaluation, post-rescue mask_is_255, and canopy pore candidate detection.
template <bool Subsampled>
__global__ void FinalizeAlphaAndPoresKernel(
    const uint8_t* __restrict__ bgr, const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ flags, const float* __restrict__ p0,
    const float* __restrict__ ma0, const float* __restrict__ ma1, const float* __restrict__ ma2,
    const float* __restrict__ mb, const float* __restrict__ ds_stats, int w, int h, int coef_w,
    int coef_h, int ds_w, int ds_h, float alpha_threshold, float* __restrict__ out_alpha,
    uint8_t* __restrict__ out_flags, unsigned long long* __restrict__ pore_count) {
  __shared__ unsigned int s_pores[256];
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  unsigned int is_pore = 0;

  if (x < w && y < h) {
    const size_t idx = size_t(y) * size_t(w) + size_t(x);
    const uint8_t f = flags[idx];
    const uint8_t mv = mask[idx];
    const uint8_t* px = bgr + idx * 3;
    constexpr float kInv255 = 1.0f / 255.0f;
    const float b = float(px[0]) * kInv255;
    const float g = float(px[1]) * kInv255;
    const float r = float(px[2]) * kInv255;

    float alpha = p0[idx];
    if (f & kInternalBand) {
      float a0, a1, a2, bv;
      if constexpr (Subsampled) {
        a0 = SampleBilinearGrid(ma0, coef_w, coef_h, x, y, w, h);
        a1 = SampleBilinearGrid(ma1, coef_w, coef_h, x, y, w, h);
        a2 = SampleBilinearGrid(ma2, coef_w, coef_h, x, y, w, h);
        bv = SampleBilinearGrid(mb, coef_w, coef_h, x, y, w, h);
      } else {
        a0 = ma0[idx];
        a1 = ma1[idx];
        a2 = ma2[idx];
        bv = mb[idx];
      }
      alpha = fminf(fmaxf(a0 * b + a1 * g + a2 * r + bv, 0.0f), 1.0f);
    }
    out_alpha[idx] = alpha;

    const bool rescued = ((f & kInternalBand) != 0) && (mv == 128) && (alpha < alpha_threshold);
    const bool is_255 = (mv == 255) || rescued;

    uint8_t of = 0;
    if (f & kInternalBand)
      of |= kSkyRefineFlagBand;
    if (is_255)
      of |= kSkyRefineFlagMaskIs255;
    if (f & kInternalEditable)
      of |= kSkyRefineFlagEditable;

    if (f & kInternalCanopyZone) {
      const float lum = 0.114f * b + 0.587f * g + 0.299f * r;
      const float cmax = fmaxf(b, fmaxf(g, r));
      const float cmin = fminf(b, fminf(g, r));
      if (cmax - cmin <= 0.12f) {
        const size_t ds_n = size_t(ds_w) * size_t(ds_h);
        const float ms0 = SampleBilinearGrid(ds_stats + 0 * ds_n, ds_w, ds_h, x, y, w, h);
        const float ms1 = SampleBilinearGrid(ds_stats + 1 * ds_n, ds_w, ds_h, x, y, w, h);
        const float ms2 = SampleBilinearGrid(ds_stats + 2 * ds_n, ds_w, ds_h, x, y, w, h);
        const float vs0 = SampleBilinearGrid(ds_stats + 3 * ds_n, ds_w, ds_h, x, y, w, h);
        const float vs1 = SampleBilinearGrid(ds_stats + 4 * ds_n, ds_w, ds_h, x, y, w, h);
        const float vs2 = SampleBilinearGrid(ds_stats + 5 * ds_n, ds_w, ds_h, x, y, w, h);
        const float mu_l = 0.114f * ms0 + 0.587f * ms1 + 0.299f * ms2;
        const float var_l = 0.114f * 0.114f * vs0 + 0.587f * 0.587f * vs1 + 0.299f * 0.299f * vs2;
        if (lum >= fmaxf(0.70f, mu_l - 1.5f * sqrtf(var_l))) {
          const float d0 = b - ms0, d1 = g - ms1, d2 = r - ms2;
          if (d0 * d0 / vs0 + d1 * d1 / vs1 + d2 * d2 / vs2 <= 4.0f) {
            of |= kSkyRefineFlagPoreCand;
            is_pore = 1;
          }
        }
      }
    }
    out_flags[idx] = of;
  }

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  s_pores[tid] = is_pore;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_pores[tid] += s_pores[tid + stride];
    __syncthreads();
  }
  if (tid == 0 && s_pores[0])
    atomicAdd(pore_count, (unsigned long long)s_pores[0]);
}

template <int Mode, bool SubMul>
void LaunchBoxFilterF32(const float* f0, const float* f1, const uint8_t* u8_in, float* tmp_h,
                        float* dst, const float* sub_a, const float* sub_b, int w, int h, int r,
                        int c0, int c1, float add_c, cudaStream_t stream) {
  constexpr int kBlockX = 256;
  const dim3 h_block(kBlockX, 1);
  const dim3 h_grid((w + kBlockX - 1) / kBlockX, h);
  const size_t smem_bytes = size_t(kBlockX + 2 * r) * sizeof(float);
  if (r <= 128 && smem_bytes <= 16384) {
    BoxHorizF32SharedKernel<Mode><<<h_grid, h_block, smem_bytes, stream>>>(
        f0, f1, u8_in, tmp_h, w, h, r, c0, c1);
  } else {
    BoxHorizF32GlobalKernel<Mode><<<h_grid, h_block, 0, stream>>>(
        f0, f1, u8_in, tmp_h, w, h, r, c0, c1);
  }
  CudaCheck(cudaGetLastError());

  const dim3 v_block(32, 8);
  const dim3 v_grid((w + 31) / 32, (h + 7) / 8);
  const float ks = float(2 * r + 1);
  const float inv_area = 1.0f / (ks * ks);
  BoxVertF32Kernel<SubMul><<<v_grid, v_block, 0, stream>>>(tmp_h, dst, sub_a, sub_b, w, h, r,
                                                           inv_area, add_c);
  CudaCheck(cudaGetLastError());
}

void LaunchBoxFilterF64(const double* src, double* tmp_h, double* dst, int w, int h, int r,
                        cudaStream_t stream) {
  const dim3 h_block(256, 1);
  const dim3 h_grid((w + 255) / 256, h);
  BoxHorizF64Kernel<<<h_grid, h_block, 0, stream>>>(src, tmp_h, w, h, r);
  CudaCheck(cudaGetLastError());
  const dim3 v_block(32, 8);
  const dim3 v_grid((w + 31) / 32, (h + 7) / 8);
  BoxVertF64Kernel<<<v_grid, v_block, 0, stream>>>(tmp_h, dst, w, h, r);
  CudaCheck(cudaGetLastError());
}

}  // namespace

struct SkyRefineGpuWorkspace::Impl {
  cudaStream_t stream = nullptr;
  size_t cap_pixels = 0;
  size_t cap_dt = 0;
  size_t cap_ds = 0;
  size_t cap_sub = 0;

  std::unique_ptr<DeviceBuffer> d_floats;     // 15 * cap_dt floats
  std::unique_ptr<DeviceBuffer> d_sub;        // 4 * cap_sub floats (only when allow_half_sub_gf)
  std::unique_ptr<DeviceBuffer> d_u8;         // 8 * cap_pixels bytes
  std::unique_ptr<DeviceBuffer> d_ds_f64;     // 11 * cap_ds doubles
  std::unique_ptr<DeviceBuffer> d_ds_stats;   // 12 * cap_ds floats
  std::unique_ptr<DeviceBuffer> d_scalars;    // 256 bytes (counts + pore_count + g_accum)
  std::unique_ptr<HostBuffer> h_in;           // 6 * cap_pixels bytes
  std::unique_ptr<HostBuffer> h_out;          // 5 * cap_pixels bytes
  std::unique_ptr<HostBuffer> h_scalars;      // 256 bytes

  Impl() {
    EnsureCudaDeviceOnCurrentThread();
    CudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    d_scalars = std::make_unique<DeviceBuffer>(256);
    h_scalars = std::make_unique<HostBuffer>(256);
  }
  ~Impl() {
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
  }

  void Reserve(int w, int h, bool need_sub) {
    const size_t n = size_t(w) * size_t(h);
    const size_t dt = std::max(n, size_t(h) * size_t(w + 3));
    const size_t ds = size_t((w + 3) / 4) * size_t((h + 3) / 4);
    const size_t sub = need_sub ? (size_t(w / 2) * size_t(h / 2)) : 0;
    if (n > cap_pixels || dt > cap_dt) {
      const size_t new_n = std::max(n, cap_pixels);
      const size_t new_dt = std::max(dt, cap_dt);
      // Grow with small headroom so slight ROI size variations across frames avoid reallocation.
      cap_pixels = new_n + new_n / 16;
      cap_dt = std::max(cap_pixels, new_dt + new_dt / 16);
      d_floats = std::make_unique<DeviceBuffer>(15 * cap_dt * sizeof(float));
      d_u8 = std::make_unique<DeviceBuffer>(8 * cap_pixels);
      h_in = std::make_unique<HostBuffer>(6 * cap_pixels);
      h_out = std::make_unique<HostBuffer>(5 * cap_pixels);
    }
    if (ds > cap_ds) {
      cap_ds = ds + ds / 16 + 64;
      d_ds_f64 = std::make_unique<DeviceBuffer>(11 * cap_ds * sizeof(double));
      d_ds_stats = std::make_unique<DeviceBuffer>(12 * cap_ds * sizeof(float));
    }
    if (need_sub && sub > cap_sub) {
      cap_sub = sub + sub / 16 + 64;
      d_sub = std::make_unique<DeviceBuffer>(4 * cap_sub * sizeof(float));
    }
  }
};

SkyRefineGpuWorkspace::SkyRefineGpuWorkspace() : impl_(std::make_unique<Impl>()) {}
SkyRefineGpuWorkspace::~SkyRefineGpuWorkspace() = default;

SkyRefineGpuResult SkyRefineGpuWorkspace::Run(const SkyRefineGpuParams& params,
                                              const uint8_t* bgr_roi, const uint8_t* mask_roi,
                                              const uint8_t* dom_roi, const uint8_t* las_lock_roi,
                                              float* out_alpha_sky, uint8_t* out_flags) {
  EnsureCudaDeviceOnCurrentThread();
  const int w = params.width, h = params.height;
  if (w <= 0 || h <= 0 || !bgr_roi || !mask_roi || !dom_roi || !las_lock_roi || !out_alpha_sky ||
      !out_flags)
    throw std::invalid_argument("Invalid SkyRefineGpuWorkspace::Run arguments");

  const bool use_sub_gf = params.allow_half_sub_gf && params.r_gf >= 6 && w >= 64 && h >= 64;
  auto& st = *impl_;
  st.Reserve(w, h, use_sub_gf);

  const size_t n = size_t(w) * size_t(h);
  uint8_t* d_bgr = static_cast<uint8_t*>(st.d_u8->data);
  uint8_t* h_in_base = static_cast<uint8_t*>(st.h_in->data);
  std::memcpy(h_in_base, bgr_roi, 3 * n);
  std::memcpy(h_in_base + 3 * n, mask_roi, n);
  std::memcpy(h_in_base + 4 * n, dom_roi, n);
  std::memcpy(h_in_base + 5 * n, las_lock_roi, n);
  CudaCheck(cudaMemcpyAsync(d_bgr, h_in_base, 6 * n, cudaMemcpyHostToDevice, st.stream));
  return RunDeviceBgr(params, d_bgr, FromCudaStream(st.stream), nullptr, nullptr, nullptr,
                      out_alpha_sky, out_flags, nullptr);
}

SkyRefineGpuResult SkyRefineGpuWorkspace::RunDeviceBgr(const SkyRefineGpuParams& params,
                                                       const uint8_t* d_bgr_roi,
                                                       StreamHandle caller_stream,
                                                       const uint8_t* mask_roi,
                                                       const uint8_t* dom_roi,
                                                       const uint8_t* las_lock_roi,
                                                       float* out_alpha_sky, uint8_t* out_flags,
                                                       uint8_t* out_bgr_roi_if_pores) {
  EnsureCudaDeviceOnCurrentThread();
  SkyRefineGpuResult res;
  const int w = params.width, h = params.height;
  if (w <= 0 || h <= 0 || !d_bgr_roi || !out_alpha_sky || !out_flags)
    throw std::invalid_argument("Invalid SkyRefineGpuWorkspace::RunDeviceBgr arguments");

  const bool use_sub_gf = params.allow_half_sub_gf && params.r_gf >= 6 && w >= 64 && h >= 64;
  auto& st = *impl_;
  st.Reserve(w, h, use_sub_gf);
  const cudaStream_t run_stream = caller_stream ? ToCudaStream(caller_stream) : st.stream;

  const size_t n = size_t(w) * size_t(h);
  const size_t slot_f = st.cap_dt;
  auto fslot = [&](int k) -> float* {
    return static_cast<float*>(st.d_floats->data) + size_t(k) * slot_f;
  };
  uint8_t* d_u8_base = static_cast<uint8_t*>(st.d_u8->data);
  const uint8_t* d_bgr = d_bgr_roi;
  uint8_t* d_mask = d_u8_base + 3 * n;
  uint8_t* d_dom = d_mask + n;
  uint8_t* d_las = d_dom + n;
  uint8_t* d_flags = d_las + n;
  uint8_t* d_out_flags = d_flags + n;

  // When mask/dom/las are provided (direct device BGR path), stage and upload only those 3 planes.
  if (mask_roi && dom_roi && las_lock_roi) {
    uint8_t* h_in_base = static_cast<uint8_t*>(st.h_in->data);
    std::memcpy(h_in_base + 3 * n, mask_roi, n);
    std::memcpy(h_in_base + 4 * n, dom_roi, n);
    std::memcpy(h_in_base + 5 * n, las_lock_roi, n);
    CudaCheck(cudaMemcpyAsync(d_mask, h_in_base + 3 * n, 3 * n, cudaMemcpyHostToDevice,
                              run_stream));
  }
  CudaCheck(cudaMemsetAsync(st.d_scalars->data, 0, 256, run_stream));

  // 1) Exact L2 distance transforms: dist_in (padded 1-px zero border) and dist_out (unpadded).
  float* d_dist_in = fslot(0);
  float* d_dist_out = fslot(1);
  float* d_dt_col = fslot(2);
  float* d_dt_col_t = fslot(3);
  int* d_dt_v = reinterpret_cast<int*>(fslot(4));
  float* d_dt_z = fslot(5);
  float* d_dt_row_t = fslot(6);

  const dim3 t_block(16, 16);
  const dim3 t_grid_wh((w + 15) / 16, (h + 15) / 16);
  const dim3 t_grid_hw((h + 15) / 16, (w + 15) / 16);

  DtColsBinaryKernel<true><<<(w + 255) / 256, 256, 0, run_stream>>>(d_mask, d_dt_col, w, h);
  TransposeF32Kernel<<<t_grid_wh, t_block, 0, run_stream>>>(d_dt_col, d_dt_col_t, w, h);
  DtRowsTransposedKernel<true><<<(h + 255) / 256, 256, 0, run_stream>>>(d_dt_col_t, d_dt_row_t,
                                                                         d_dt_v, d_dt_z, w, h);
  TransposeF32Kernel<<<t_grid_hw, t_block, 0, run_stream>>>(d_dt_row_t, d_dist_in, h, w);

  DtColsBinaryKernel<false><<<(w + 255) / 256, 256, 0, run_stream>>>(d_mask, d_dt_col, w, h);
  TransposeF32Kernel<<<t_grid_wh, t_block, 0, run_stream>>>(d_dt_col, d_dt_col_t, w, h);
  DtRowsTransposedKernel<false><<<(h + 255) / 256, 256, 0, run_stream>>>(d_dt_col_t, d_dt_row_t,
                                                                          d_dt_v, d_dt_z, w, h);
  TransposeF32Kernel<<<t_grid_hw, t_block, 0, run_stream>>>(d_dt_row_t, d_dist_out, h, w);
  CudaCheck(cudaGetLastError());

  // 2) Classify pixel flags and count sky_core / fg_seed_primary / fg_seed_fallback.
  auto* d_counts = static_cast<unsigned long long*>(st.d_scalars->data);
  const int count_blocks = std::min(512, int((n + 255) / 256));
  ClassifyFlagsAndCountKernel<<<count_blocks, 256, 0, run_stream>>>(
      d_mask, d_dom, d_las, d_dist_in, d_dist_out, d_flags, d_counts, int(n), float(params.r_in),
      float(params.r_out), float(params.r_fg), float(params.r_canopy));
  CudaCheck(cudaGetLastError());

  auto* h_counts = static_cast<unsigned long long*>(st.h_scalars->data);
  CudaCheck(cudaMemcpyAsync(h_counts, d_counts, 3 * sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost, run_stream));
  CudaCheck(cudaStreamSynchronize(run_stream));
  if (h_counts[0] < uint64_t(params.min_seed_count))
    return res;
  uint8_t fg_seed_bit = kInternalFgPrimary;
  if (h_counts[1] < uint64_t(params.min_seed_count)) {
    if (h_counts[2] < uint64_t(params.min_seed_count))
      return res;
    fg_seed_bit = kInternalFgFallback;
  }

  // 3) LocalColorStats for sky_core and fg_seed on 4x downsampled grid.
  const int ds_w = (w + 3) / 4;
  const int ds_h = (h + 3) / 4;
  const size_t ds_n = size_t(ds_w) * size_t(ds_h);
  const int box_size = 2 * params.r_stat + 1;
  const int box_ds = std::max(3, ((box_size + 2) / 4) | 1);
  const int r_ds = box_ds / 2;

  double* d_ds_base = static_cast<double*>(st.d_ds_f64->data);
  double* d_ds_tmp = d_ds_base + 7 * ds_n;
  double* d_sw = d_ds_base + 8 * ds_n;
  double* d_sm = d_ds_base + 9 * ds_n;
  double* d_sm2 = d_ds_base + 10 * ds_n;
  double* d_g_accum = reinterpret_cast<double*>(static_cast<uint8_t*>(st.d_scalars->data) + 64);
  float* d_ds_stats = static_cast<float*>(st.d_ds_stats->data);

  auto run_local_stats = [&](uint8_t seed_bit, float min_var, float* out_mu_base,
                             float* out_var_base) {
    CudaCheck(cudaMemsetAsync(d_g_accum, 0, 7 * sizeof(double), run_stream));
    const dim3 acc_block(16, 8);
    const dim3 acc_grid((ds_w + 15) / 16, (ds_h + 7) / 8);
    AccumLocalColorStats4xKernel<<<acc_grid, acc_block, 0, run_stream>>>(
        d_bgr, d_flags, seed_bit, w, h, ds_w, ds_h, d_ds_base, d_g_accum);
    CudaCheck(cudaGetLastError());
    LaunchBoxFilterF64(d_ds_base + 0 * ds_n, d_ds_tmp, d_sw, ds_w, ds_h, r_ds, run_stream);
    for (int c = 0; c < 3; ++c) {
      LaunchBoxFilterF64(d_ds_base + size_t(1 + c) * ds_n, d_ds_tmp, d_sm, ds_w, ds_h, r_ds,
                         run_stream);
      LaunchBoxFilterF64(d_ds_base + size_t(4 + c) * ds_n, d_ds_tmp, d_sm2, ds_w, ds_h, r_ds,
                         run_stream);
      FinalizeLocalColorStatsKernel<<<(ds_n + 255) / 256, 256, 0, run_stream>>>(
          d_sw, d_sm, d_sm2, d_g_accum, c, int(ds_n), min_var, out_mu_base + size_t(c) * ds_n,
          out_var_base + size_t(c) * ds_n);
      CudaCheck(cudaGetLastError());
    }
  };
  run_local_stats(kInternalSkyCore, 0.03f * 0.03f, d_ds_stats + 0 * ds_n, d_ds_stats + 3 * ds_n);
  run_local_stats(fg_seed_bit, 0.05f * 0.05f, d_ds_stats + 6 * ds_n, d_ds_stats + 9 * ds_n);

  // 4) p_prior = BoxFilterF32(sky_roi, 2*r_gf+1) and fused p0 logit.
  float* d_p0 = fslot(0);
  float* d_tmp_h = fslot(1);
  float* d_p_prior = fslot(2);
  LaunchBoxFilterF32<1, false>(nullptr, nullptr, d_mask, d_tmp_h, d_p_prior, nullptr, nullptr, w, h,
                               params.r_gf, 0, 0, 0.0f, run_stream);

  const dim3 px_block(16, 16);
  const dim3 px_grid((w + 15) / 16, (h + 15) / 16);
  ComputeP0Kernel<<<px_grid, px_block, 0, run_stream>>>(d_bgr, d_mask, d_dom, d_flags, d_p_prior,
                                                        d_ds_stats, w, h, ds_w, ds_h, d_p0);
  CudaCheck(cudaGetLastError());

  // 5) GuidedFilterColor (either direct on W*H or subsampled on (W/2)*(H/2)).
  float* d_mean_p = fslot(2);
  float* d_mean_i[3] = {fslot(3), fslot(4), fslot(5)};
  float* d_cov_ip[3] = {fslot(6), fslot(7), fslot(8)};
  float* d_v[6] = {fslot(9), fslot(10), fslot(11), fslot(12), fslot(13), fslot(14)};
  constexpr float kEps = 1e-3f;

  int coef_w = w, coef_h = h;
  if (use_sub_gf) {
    coef_w = w / 2;
    coef_h = h / 2;
    const size_t sub_n = size_t(coef_w) * size_t(coef_h);
    const int r_sub = std::max(2, (params.r_gf + 1) / 2);
    float* d_sub_base = static_cast<float*>(st.d_sub->data);
    float* ch_sub[3] = {d_sub_base, d_sub_base + sub_n, d_sub_base + 2 * sub_n};
    float* p_sub = d_sub_base + 3 * sub_n;
    const dim3 sub_grid((coef_w + 15) / 16, (coef_h + 15) / 16);
    DownsampleAreaSubKernel<<<sub_grid, px_block, 0, run_stream>>>(
        d_bgr, d_p0, w, h, coef_w, coef_h, ch_sub[0], ch_sub[1], ch_sub[2], p_sub);
    CudaCheck(cudaGetLastError());

    LaunchBoxFilterF32<0, false>(p_sub, nullptr, nullptr, d_tmp_h, d_mean_p, nullptr, nullptr,
                                 coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    for (int c = 0; c < 3; ++c) {
      LaunchBoxFilterF32<0, false>(ch_sub[c], nullptr, nullptr, d_tmp_h, d_mean_i[c], nullptr,
                                   nullptr, coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
      LaunchBoxFilterF32<5, true>(ch_sub[c], p_sub, nullptr, d_tmp_h, d_cov_ip[c], d_mean_i[c],
                                  d_mean_p, coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    }
    LaunchBoxFilterF32<5, true>(ch_sub[0], ch_sub[0], nullptr, d_tmp_h, d_v[0], d_mean_i[0],
                                d_mean_i[0], coef_w, coef_h, r_sub, 0, 0, kEps, run_stream);
    LaunchBoxFilterF32<5, true>(ch_sub[0], ch_sub[1], nullptr, d_tmp_h, d_v[1], d_mean_i[0],
                                d_mean_i[1], coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    LaunchBoxFilterF32<5, true>(ch_sub[0], ch_sub[2], nullptr, d_tmp_h, d_v[2], d_mean_i[0],
                                d_mean_i[2], coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    LaunchBoxFilterF32<5, true>(ch_sub[1], ch_sub[1], nullptr, d_tmp_h, d_v[3], d_mean_i[1],
                                d_mean_i[1], coef_w, coef_h, r_sub, 0, 0, kEps, run_stream);
    LaunchBoxFilterF32<5, true>(ch_sub[1], ch_sub[2], nullptr, d_tmp_h, d_v[4], d_mean_i[1],
                                d_mean_i[2], coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    LaunchBoxFilterF32<5, true>(ch_sub[2], ch_sub[2], nullptr, d_tmp_h, d_v[5], d_mean_i[2],
                                d_mean_i[2], coef_w, coef_h, r_sub, 0, 0, kEps, run_stream);
    SolveGuided3x3InPlaceKernel<<<(sub_n + 255) / 256, 256, 0, run_stream>>>(
        d_v[0], d_v[1], d_v[2], d_v[3], d_v[4], d_v[5], d_cov_ip[0], d_cov_ip[1], d_cov_ip[2],
        d_mean_i[0], d_mean_i[1], d_mean_i[2], d_mean_p, int(sub_n));
    CudaCheck(cudaGetLastError());
    for (int c = 0; c < 3; ++c)
      LaunchBoxFilterF32<0, false>(d_v[c], nullptr, nullptr, d_tmp_h, d_cov_ip[c], nullptr, nullptr,
                                   coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
    LaunchBoxFilterF32<0, false>(d_v[3], nullptr, nullptr, d_tmp_h, d_mean_p, nullptr, nullptr,
                                 coef_w, coef_h, r_sub, 0, 0, 0.0f, run_stream);
  } else {
    const int rg = params.r_gf;
    LaunchBoxFilterF32<0, false>(d_p0, nullptr, nullptr, d_tmp_h, d_mean_p, nullptr, nullptr, w, h,
                                 rg, 0, 0, 0.0f, run_stream);
    for (int c = 0; c < 3; ++c) {
      LaunchBoxFilterF32<2, false>(nullptr, nullptr, d_bgr, d_tmp_h, d_mean_i[c], nullptr, nullptr,
                                   w, h, rg, c, 0, 0.0f, run_stream);
      LaunchBoxFilterF32<3, true>(d_p0, nullptr, d_bgr, d_tmp_h, d_cov_ip[c], d_mean_i[c], d_mean_p,
                                  w, h, rg, c, 0, 0.0f, run_stream);
    }
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[0], d_mean_i[0], d_mean_i[0],
                                w, h, rg, 0, 0, kEps, run_stream);
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[1], d_mean_i[0], d_mean_i[1],
                                w, h, rg, 0, 1, 0.0f, run_stream);
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[2], d_mean_i[0], d_mean_i[2],
                                w, h, rg, 0, 2, 0.0f, run_stream);
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[3], d_mean_i[1], d_mean_i[1],
                                w, h, rg, 1, 1, kEps, run_stream);
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[4], d_mean_i[1], d_mean_i[2],
                                w, h, rg, 1, 2, 0.0f, run_stream);
    LaunchBoxFilterF32<4, true>(nullptr, nullptr, d_bgr, d_tmp_h, d_v[5], d_mean_i[2], d_mean_i[2],
                                w, h, rg, 2, 2, kEps, run_stream);
    SolveGuided3x3InPlaceKernel<<<(n + 255) / 256, 256, 0, run_stream>>>(
        d_v[0], d_v[1], d_v[2], d_v[3], d_v[4], d_v[5], d_cov_ip[0], d_cov_ip[1], d_cov_ip[2],
        d_mean_i[0], d_mean_i[1], d_mean_i[2], d_mean_p, int(n));
    CudaCheck(cudaGetLastError());
    for (int c = 0; c < 3; ++c)
      LaunchBoxFilterF32<0, false>(d_v[c], nullptr, nullptr, d_tmp_h, d_cov_ip[c], nullptr, nullptr,
                                   w, h, rg, 0, 0, 0.0f, run_stream);
    LaunchBoxFilterF32<0, false>(d_v[3], nullptr, nullptr, d_tmp_h, d_mean_p, nullptr, nullptr, w,
                                 h, rg, 0, 0, 0.0f, run_stream);
  }

  // 6) Finalize alpha_sky + post-rescue mask_is_255 + canopy pore candidates + pore_count.
  float* d_alpha_out = d_v[0];
  auto* d_pore_count = d_counts + 3;
  if (use_sub_gf) {
    FinalizeAlphaAndPoresKernel<true><<<px_grid, px_block, 0, run_stream>>>(
        d_bgr, d_mask, d_flags, d_p0, d_cov_ip[0], d_cov_ip[1], d_cov_ip[2], d_mean_p, d_ds_stats,
        w, h, coef_w, coef_h, ds_w, ds_h, params.alpha_threshold, d_alpha_out, d_out_flags,
        d_pore_count);
  } else {
    FinalizeAlphaAndPoresKernel<false><<<px_grid, px_block, 0, run_stream>>>(
        d_bgr, d_mask, d_flags, d_p0, d_cov_ip[0], d_cov_ip[1], d_cov_ip[2], d_mean_p, d_ds_stats,
        w, h, coef_w, coef_h, ds_w, ds_h, params.alpha_threshold, d_alpha_out, d_out_flags,
        d_pore_count);
  }
  CudaCheck(cudaGetLastError());

  // 7) Async D2H copy of alpha_sky, out_flags, and pore_count, then synchronize stream.
  uint8_t* h_out_base = static_cast<uint8_t*>(st.h_out->data);
  float* h_alpha = reinterpret_cast<float*>(h_out_base);
  uint8_t* h_flags = h_out_base + n * sizeof(float);
  CudaCheck(cudaMemcpyAsync(h_alpha, d_alpha_out, n * sizeof(float), cudaMemcpyDeviceToHost,
                            run_stream));
  CudaCheck(cudaMemcpyAsync(h_flags, d_out_flags, n, cudaMemcpyDeviceToHost, run_stream));
  CudaCheck(cudaMemcpyAsync(h_counts + 3, d_pore_count, sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost, run_stream));
  CudaCheck(cudaStreamSynchronize(run_stream));

  std::memcpy(out_alpha_sky, h_alpha, n * sizeof(float));
  std::memcpy(out_flags, h_flags, n);
  res.valid = true;
  res.pore_count = h_counts[3];
  if (res.pore_count > 0 && out_bgr_roi_if_pores) {
    CudaCheck(cudaMemcpyAsync(out_bgr_roi_if_pores, d_bgr, 3 * n, cudaMemcpyDeviceToHost,
                              run_stream));
    CudaCheck(cudaStreamSynchronize(run_stream));
  }
  return res;
}

struct SkyRefineGpuPool::Impl {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::unique_ptr<SkyRefineGpuWorkspace>> workspaces;
  std::deque<size_t> idle;

  explicit Impl(int max_streams) {
    EnsureCudaDeviceOnCurrentThread();
    int count = std::max(1, max_streams);
    DeviceMemoryInfo mem;
    if (TryQueryDeviceMemory(mem)) {
      constexpr size_t kReserve = size_t(1024) << 20;
      constexpr size_t kPerStream = size_t(384) << 20;
      const int fit = mem.free_bytes > kReserve
                          ? std::max(1, int((mem.free_bytes - kReserve) / kPerStream))
                          : 1;
      count = std::min(count, fit);
    }
    workspaces.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
      workspaces.push_back(std::make_unique<SkyRefineGpuWorkspace>());
      idle.push_back(size_t(i));
    }
  }
};

SkyRefineGpuPool::SkyRefineGpuPool(int max_streams)
    : impl_(std::make_unique<Impl>(max_streams)) {}
SkyRefineGpuPool::~SkyRefineGpuPool() = default;

SkyRefineGpuResult SkyRefineGpuPool::Run(const SkyRefineGpuParams& params, const uint8_t* bgr_roi,
                                         const uint8_t* mask_roi, const uint8_t* dom_roi,
                                         const uint8_t* las_lock_roi, float* out_alpha_sky,
                                         uint8_t* out_flags) {
  auto& st = *impl_;
  size_t slot = 0;
  {
    std::unique_lock<std::mutex> lock(st.mu);
    st.cv.wait(lock, [&] { return !st.idle.empty(); });
    slot = st.idle.front();
    st.idle.pop_front();
  }
  struct Release {
    Impl& st;
    size_t slot;
    ~Release() {
      {
        std::lock_guard<std::mutex> lock(st.mu);
        st.idle.push_back(slot);
      }
      st.cv.notify_one();
    }
  } release{st, slot};
  return st.workspaces[slot]->Run(params, bgr_roi, mask_roi, dom_roi, las_lock_roi, out_alpha_sky,
                                  out_flags);
}

SkyRefineGpuResult SkyRefineGpuPool::RunDeviceBgr(const SkyRefineGpuParams& params,
                                                  const uint8_t* d_bgr_roi,
                                                  StreamHandle caller_stream,
                                                  const uint8_t* mask_roi, const uint8_t* dom_roi,
                                                  const uint8_t* las_lock_roi, float* out_alpha_sky,
                                                  uint8_t* out_flags,
                                                  uint8_t* out_bgr_roi_if_pores) {
  auto& st = *impl_;
  size_t slot = 0;
  {
    std::unique_lock<std::mutex> lock(st.mu);
    st.cv.wait(lock, [&] { return !st.idle.empty(); });
    slot = st.idle.front();
    st.idle.pop_front();
  }
  struct Release {
    Impl& st;
    size_t slot;
    ~Release() {
      {
        std::lock_guard<std::mutex> lock(st.mu);
        st.idle.push_back(slot);
      }
      st.cv.notify_one();
    }
  } release{st, slot};
  return st.workspaces[slot]->RunDeviceBgr(params, d_bgr_roi, caller_stream, mask_roi, dom_roi,
                                           las_lock_roi, out_alpha_sky, out_flags,
                                           out_bgr_roi_if_pores);
}

}  // namespace geosun
