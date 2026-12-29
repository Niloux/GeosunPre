#include "gpu/device_cuda.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::nvjpeg_cuda {
namespace {

__device__ __forceinline__ int ClampByteRound(float v) {
  const int iv = __float2int_rn(v);
  return iv < 0 ? 0 : (iv > 255 ? 255 : iv);
}

__device__ __forceinline__ float SampleChromaFancy(const uint8_t* plane, int cw, int ch, int x,
                                                   int y, int w, int h, int h_ratio, int v_ratio) {
  if (h_ratio == 1 && v_ratio == 1)
    return float(plane[size_t(y) * size_t(cw) + size_t(x)]);

  int cx0 = 0, cx1 = 0;
  float wx = 1.0f;
  if (h_ratio == 2) {
    const int cx = min(x >> 1, cw - 1);
    const int nbr = (x & 1) == 0 ? max(cx - 1, 0) : min(cx + 1, cw - 1);
    cx0 = cx;
    cx1 = nbr;
    wx = 0.75f;
  } else {
    cx0 = min(int((int64_t(x) * cw) / max(1, w)), cw - 1);
    cx1 = cx0;
  }

  int cy0 = 0, cy1 = 0;
  float wy = 1.0f;
  if (v_ratio == 2) {
    const int cy = min(y >> 1, ch - 1);
    const int nbr = (y & 1) == 0 ? max(cy - 1, 0) : min(cy + 1, ch - 1);
    cy0 = cy;
    cy1 = nbr;
    wy = 0.75f;
  } else {
    cy0 = min(int((int64_t(y) * ch) / max(1, h)), ch - 1);
    cy1 = cy0;
  }

  const uint8_t* r0 = plane + size_t(cy0) * size_t(cw);
  const uint8_t* r1 = plane + size_t(cy1) * size_t(cw);
  const float c0 = wx * float(r0[cx0]) + (1.0f - wx) * float(r0[cx1]);
  const float c1 = wx * float(r1[cx0]) + (1.0f - wx) * float(r1[cx1]);
  return wy * c0 + (1.0f - wy) * c1;
}

__global__ void YuvToRgbiKernel(const uint8_t* __restrict__ y_plane, int y_pitch,
                                const uint8_t* __restrict__ cb_plane, int cb_w, int cb_h,
                                const uint8_t* __restrict__ cr_plane, int cr_w, int cr_h,
                                uint8_t* __restrict__ dst_rgb, int w, int h, int h_ratio,
                                int v_ratio) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;
  const float luma = float(y_plane[size_t(y) * size_t(y_pitch) + size_t(x)]);
  const float cb = SampleChromaFancy(cb_plane, cb_w, cb_h, x, y, w, h, h_ratio, v_ratio) - 128.0f;
  const float cr = SampleChromaFancy(cr_plane, cr_w, cr_h, x, y, w, h, h_ratio, v_ratio) - 128.0f;
  const size_t off = (size_t(y) * size_t(w) + size_t(x)) * 3;
  dst_rgb[off + 0] = uint8_t(ClampByteRound(luma + 1.402f * cr));
  dst_rgb[off + 1] = uint8_t(ClampByteRound(luma - 0.344136286f * cb - 0.714136286f * cr));
  dst_rgb[off + 2] = uint8_t(ClampByteRound(luma + 1.772f * cb));
}

__device__ __forceinline__ float RgbToCb(float r, float g, float b) {
  return -0.168735892f * r - 0.331264108f * g + 0.5f * b + 128.0f;
}

__device__ __forceinline__ float RgbToCr(float r, float g, float b) {
  return 0.5f * r - 0.418687589f * g - 0.081312411f * b + 128.0f;
}

__global__ void RgbiToYuv444Kernel(const uint8_t* __restrict__ rgb, uint8_t* __restrict__ y_out,
                                   uint8_t* __restrict__ cb_out, uint8_t* __restrict__ cr_out,
                                   int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h)
    return;
  const size_t idx = size_t(y) * size_t(w) + size_t(x);
  const float r = float(rgb[idx * 3 + 0]);
  const float g = float(rgb[idx * 3 + 1]);
  const float b = float(rgb[idx * 3 + 2]);
  y_out[idx] = uint8_t(ClampByteRound(0.299f * r + 0.587f * g + 0.114f * b));
  cb_out[idx] = uint8_t(ClampByteRound(RgbToCb(r, g, b)));
  cr_out[idx] = uint8_t(ClampByteRound(RgbToCr(r, g, b)));
}

__global__ void RgbiToYuvSubsampledKernel(const uint8_t* __restrict__ rgb,
                                          uint8_t* __restrict__ y_out,
                                          uint8_t* __restrict__ cb_out,
                                          uint8_t* __restrict__ cr_out, int w, int h, int cw,
                                          int ch, int h_step, int v_step) {
  const int cx = blockIdx.x * blockDim.x + threadIdx.x;
  const int cy = blockIdx.y * blockDim.y + threadIdx.y;
  if (cx >= cw || cy >= ch)
    return;
  const int x0 = cx * h_step;
  const int y0 = cy * v_step;
  float cb_sum = 0.0f;
  float cr_sum = 0.0f;
  int count = 0;
  for (int dy = 0; dy < v_step; ++dy) {
    const int py = min(y0 + dy, h - 1);
    const bool valid_y = (y0 + dy < h);
    for (int dx = 0; dx < h_step; ++dx) {
      const int px = min(x0 + dx, w - 1);
      const bool valid_x = (x0 + dx < w);
      const size_t idx = size_t(py) * size_t(w) + size_t(px);
      const float r = float(rgb[idx * 3 + 0]);
      const float g = float(rgb[idx * 3 + 1]);
      const float b = float(rgb[idx * 3 + 2]);
      if (valid_x && valid_y)
        y_out[idx] = uint8_t(ClampByteRound(0.299f * r + 0.587f * g + 0.114f * b));
      cb_sum += RgbToCb(r, g, b);
      cr_sum += RgbToCr(r, g, b);
      ++count;
    }
  }
  const float inv = 1.0f / float(count);
  const size_t cidx = size_t(cy) * size_t(cw) + size_t(cx);
  cb_out[cidx] = uint8_t(ClampByteRound(cb_sum * inv));
  cr_out[cidx] = uint8_t(ClampByteRound(cr_sum * inv));
}

}  // namespace

void LaunchYuvToRgbi(const uint8_t* y_plane, int y_pitch, const uint8_t* cb_plane, int cb_w,
                     int cb_h, const uint8_t* cr_plane, int cr_w, int cr_h, uint8_t* dst_rgb,
                     int w, int h, int h_ratio, int v_ratio, cudaStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid(unsigned((w + 15) / 16), unsigned((h + 15) / 16));
  YuvToRgbiKernel<<<grid, block, 0, stream>>>(y_plane, y_pitch, cb_plane, cb_w, cb_h, cr_plane,
                                              cr_w, cr_h, dst_rgb, w, h, h_ratio, v_ratio);
  CudaCheck(cudaGetLastError());
}

void LaunchRgbiToYuv(const uint8_t* rgb, uint8_t* y_out, uint8_t* cb_out, uint8_t* cr_out, int w,
                     int h, int cw, int ch, int h_step, int v_step, cudaStream_t stream) {
  const dim3 block(16, 16);
  if (h_step == 1 && v_step == 1) {
    const dim3 grid(unsigned((w + 15) / 16), unsigned((h + 15) / 16));
    RgbiToYuv444Kernel<<<grid, block, 0, stream>>>(rgb, y_out, cb_out, cr_out, w, h);
  } else {
    const dim3 grid(unsigned((cw + 15) / 16), unsigned((ch + 15) / 16));
    RgbiToYuvSubsampledKernel<<<grid, block, 0, stream>>>(rgb, y_out, cb_out, cr_out, w, h, cw, ch,
                                                          h_step, v_step);
  }
  CudaCheck(cudaGetLastError());
}

}  // namespace geosun::nvjpeg_cuda
