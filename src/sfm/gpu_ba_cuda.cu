#include "sfm/gpu_ba_cuda.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace geosun {
int ActiveCudaDevice();
void EnsureCudaDeviceOnCurrentThread();

namespace {

inline void CheckCuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("GPU BA CUDA error (") + what + "): " +
                             cudaGetErrorString(err));
}

inline void CheckCublas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("GPU BA cuBLAS error (") + what + "): status=" +
                             std::to_string(int(st)));
}

inline void CheckCusolver(cusolverStatus_t st, const char* what) {
  if (st != CUSOLVER_STATUS_SUCCESS)
    throw std::runtime_error(std::string("GPU BA cuSOLVER error (") + what + "): status=" +
                             std::to_string(int(st)));
}

inline void CheckCusparse(cusparseStatus_t st, const char* what) {
  if (st != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(std::string("GPU BA cuSPARSE error (") + what + "): status=" +
                             std::to_string(int(st)));
}

template <class T>
struct CudaArray {
  T* ptr = nullptr;
  size_t count = 0;

  CudaArray() = default;
  ~CudaArray() { Free(); }
  CudaArray(const CudaArray&) = delete;
  CudaArray& operator=(const CudaArray&) = delete;

  void Free() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    count = 0;
  }

  void Alloc(size_t n, const char* tag) {
    if (n == count && (n == 0 || ptr != nullptr))
      return;
    Free();
    if (n == 0)
      return;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), tag);
    count = n;
  }

  void Upload(const T* src, size_t n, cudaStream_t stream, const char* tag) {
    Alloc(n, tag);
    if (n > 0)
      CheckCuda(cudaMemcpyAsync(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice, stream), tag);
  }

  void Zero(cudaStream_t stream, const char* tag) {
    if (count > 0 && ptr)
      CheckCuda(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream), tag);
  }
};

// --- Device pure-FP64 math matching src/sfm/optimization_internal.h verbatim ---

__device__ __forceinline__ void QuatToRotMatDev(const double* pose, double R[9]) {
  double qx = pose[0], qy = pose[1], qz = pose[2], qw = pose[3];
  const double inv_n = rsqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  qx *= inv_n;
  qy *= inv_n;
  qz *= inv_n;
  qw *= inv_n;
  const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const double wx = qw * qx, wy = qw * qy, wz = qw * qz;
  R[0] = 1.0 - 2.0 * (yy + zz);
  R[1] = 2.0 * (xy - wz);
  R[2] = 2.0 * (xz + wy);
  R[3] = 2.0 * (xy + wz);
  R[4] = 1.0 - 2.0 * (xx + zz);
  R[5] = 2.0 * (yz - wx);
  R[6] = 2.0 * (xz - wy);
  R[7] = 2.0 * (yz + wx);
  R[8] = 1.0 - 2.0 * (xx + yy);
}

__device__ __forceinline__ void RodriguesAndLeftJacDev(double wx, double wy, double wz,
                                                       double R[9], double Jl[9], bool need_jl) {
  const double t2 = wx * wx + wy * wy + wz * wz;
  const double theta = sqrt(t2);
  double a, b, c;
  if (theta < 1e-4) {
    a = 1.0 - t2 / 6.0 + t2 * t2 / 120.0;
    b = 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
    c = (1.0 / 6.0) - t2 / 120.0 + t2 * t2 / 5040.0;
  } else {
    double s, co;
    sincos(theta, &s, &co);
    a = s / theta;
    b = (1.0 - co) / t2;
    c = (theta - s) / (t2 * theta);
  }
  // K = Skew(w), K^2 = w w^T - t2 I
  const double k2_00 = -(wy * wy + wz * wz);
  const double k2_11 = -(wx * wx + wz * wz);
  const double k2_22 = -(wx * wx + wy * wy);
  const double k2_01 = wx * wy;
  const double k2_02 = wx * wz;
  const double k2_12 = wy * wz;

  R[0] = 1.0 + b * k2_00;
  R[1] = -a * wz + b * k2_01;
  R[2] = a * wy + b * k2_02;
  R[3] = a * wz + b * k2_01;
  R[4] = 1.0 + b * k2_11;
  R[5] = -a * wx + b * k2_12;
  R[6] = -a * wy + b * k2_02;
  R[7] = a * wx + b * k2_12;
  R[8] = 1.0 + b * k2_22;

  if (need_jl) {
    Jl[0] = 1.0 + c * k2_00;
    Jl[1] = -b * wz + c * k2_01;
    Jl[2] = b * wy + c * k2_02;
    Jl[3] = b * wz + c * k2_01;
    Jl[4] = 1.0 + c * k2_11;
    Jl[5] = -b * wx + c * k2_12;
    Jl[6] = -b * wy + c * k2_02;
    Jl[7] = b * wx + c * k2_12;
    Jl[8] = 1.0 + c * k2_22;
  }
}

__device__ __forceinline__ void ProjectAndJacobiansDev(const double* cam, double vx, double vy,
                                                       double vz, double& px, double& py,
                                                       double dv[6], double dcam[16],
                                                       bool need_dv, bool need_dcam) {
  const double r = hypot(vx, vy);
  if (r < 1e-15) {
    px = cam[2];
    py = cam[3];
    if (need_dv) {
      dv[0] = cam[0] / vz;
      dv[1] = 0.0;
      dv[2] = 0.0;
      dv[3] = 0.0;
      dv[4] = cam[1] / vz;
      dv[5] = 0.0;
    }
    if (need_dcam) {
      for (int i = 0; i < 16; ++i)
        dcam[i] = 0.0;
      const double inv_z = 1.0 / vz;
      dcam[0] = vx * inv_z;
      dcam[2] = 1.0;
      dcam[9] = vy * inv_z;
      dcam[11] = 1.0;
    }
    return;
  }
  const double theta = atan2(r, vz);
  const double t2 = theta * theta;
  const double radial =
      theta * (1.0 + t2 * (cam[4] + t2 * (cam[5] + t2 * (cam[6] + t2 * cam[7]))));
  const double scale = radial / r;
  px = cam[0] * vx * scale + cam[2];
  py = cam[1] * vy * scale + cam[3];
  if (need_dv) {
    if (r < 1e-10) {
      dv[0] = cam[0] / vz;
      dv[1] = 0.0;
      dv[2] = 0.0;
      dv[3] = 0.0;
      dv[4] = cam[1] / vz;
      dv[5] = 0.0;
    } else {
      const double slope =
          1.0 +
          t2 * (3.0 * cam[4] + t2 * (5.0 * cam[5] + t2 * (7.0 * cam[6] + t2 * 9.0 * cam[7])));
      const double inv_r = 1.0 / r;
      const double drx = vx * inv_r;
      const double dry = vy * inv_r;
      const double inv_n2 = 1.0 / (vx * vx + vy * vy + vz * vz);
      const double dtx = (vz * drx) * inv_n2;
      const double dty = (vz * dry) * inv_n2;
      const double dtz = (-r) * inv_n2;
      const double dsx = (slope * dtx - scale * drx) * inv_r;
      const double dsy = (slope * dty - scale * dry) * inv_r;
      const double dsz = (slope * dtz) * inv_r;
      dv[0] = cam[0] * (vx * dsx + scale);
      dv[1] = cam[0] * (vx * dsy);
      dv[2] = cam[0] * (vx * dsz);
      dv[3] = cam[1] * (vy * dsx);
      dv[4] = cam[1] * (vy * dsy + scale);
      dv[5] = cam[1] * (vy * dsz);
    }
  }
  if (need_dcam) {
    for (int i = 0; i < 16; ++i)
      dcam[i] = 0.0;
    dcam[0] = vx * scale;
    dcam[2] = 1.0;
    dcam[9] = vy * scale;
    dcam[11] = 1.0;
    double power = theta * t2;
    const double inv_r = 1.0 / r;
    for (int k = 4; k < 8; ++k) {
      const double radial_k = power * inv_r;
      dcam[k] = cam[0] * vx * radial_k;
      dcam[8 + k] = cam[1] * vy * radial_k;
      power *= t2;
    }
  }
}

// Symmetric 3x3 packed [a00, a01, a02, a11, a12, a22] -> inverse via Cholesky.
__device__ __forceinline__ void Invert3x3SpdDev(const double A[6], double invA[6]) {
  double a00 = A[0], a01 = A[1], a02 = A[2], a11 = A[3], a12 = A[4], a22 = A[5];
  double l00, l10, l20, l11, l21, l22;
  bool ok = (a00 > 0.0);
  if (ok) {
    l00 = sqrt(a00);
    l10 = a01 / l00;
    l20 = a02 / l00;
    const double d1 = a11 - l10 * l10;
    if (d1 > 0.0) {
      l11 = sqrt(d1);
      l21 = (a12 - l20 * l10) / l11;
      const double d2 = a22 - l20 * l20 - l21 * l21;
      if (d2 > 0.0) {
        l22 = sqrt(d2);
      } else {
        ok = false;
      }
    } else {
      ok = false;
    }
  }
  if (!ok) {
    const double reg = 1e-12 * fmax(1.0, fabs(a00) + fabs(a11) + fabs(a22));
    a00 += reg;
    a11 += reg;
    a22 += reg;
    l00 = sqrt(fmax(a00, 1e-30));
    l10 = a01 / l00;
    l20 = a02 / l00;
    l11 = sqrt(fmax(a11 - l10 * l10, 1e-30));
    l21 = (a12 - l20 * l10) / l11;
    l22 = sqrt(fmax(a22 - l20 * l20 - l21 * l21, 1e-30));
  }
  // Invert lower triangular L:
  const double i00 = 1.0 / l00;
  const double i11 = 1.0 / l11;
  const double i22 = 1.0 / l22;
  const double i10 = -l10 * i00 * i11;
  const double i20 = (l10 * l21 - l20 * l11) * i00 * i11 * i22;
  const double i21 = -l21 * i11 * i22;
  // invA = L^{-T} L^{-1}
  invA[0] = i00 * i00 + i10 * i10 + i20 * i20;
  invA[1] = i10 * i11 + i20 * i21;
  invA[2] = i20 * i22;
  invA[3] = i11 * i11 + i21 * i21;
  invA[4] = i21 * i22;
  invA[5] = i22 * i22;
}

__device__ __forceinline__ int64_t LookupUpperBlockOffsetDev(const int* row_ptr,
                                                             const int* col_blk,
                                                             const int64_t* val_offset, int rb,
                                                             int cb) {
  int lo = row_ptr[rb];
  int hi = row_ptr[rb + 1];
  while (lo < hi) {
    const int mid = lo + ((hi - lo) >> 1);
    const int c = col_blk[mid];
    if (c < cb)
      lo = mid + 1;
    else
      hi = mid;
  }
  return (lo < row_ptr[rb + 1] && col_blk[lo] == cb) ? val_offset[lo] : int64_t(-1);
}

__device__ __forceinline__ double WarpReduceSum(double v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

struct ObsEvalResult {
  bool ok = true;
  double cost = 0.0;
  double w = 1.0;
  double rx = 0.0, ry = 0.0;
  double J_pt[6]{};      // 2x3 row-major (scaled by s_pt)
  double J_img[24]{};    // 2 x d_img row-major (scaled by s_f)
  double J_cam[18]{};    // 2 x d_cam row-major (scaled by s_f)
  bool depth_active = false;
  double r_d = 0.0;
  double J_pt_d[3]{};    // 1x3 (scaled by s_pt)
  double J_img_d[6]{};   // 1x6 for pose_var (scaled by s_f)
};

__device__ __forceinline__ void EvaluateObservationScaledDev(
    bool shutter, const GpuBaObs& o, const double pt[3], const double* img_p,
    const GpuBaImageDesc& img_desc, const double* cam_p, const GpuBaCamDesc& cam_desc,
    const double s_pt[3], const double* s_f, bool need_jac, ObsEvalResult& out) {
  double R[9];
  QuatToRotMatDev(img_p, R);
  const double rx_pt = R[0] * pt[0] + R[1] * pt[1] + R[2] * pt[2];
  const double ry_pt = R[3] * pt[0] + R[4] * pt[1] + R[5] * pt[2];
  const double rz_pt = R[6] * pt[0] + R[7] * pt[1] + R[8] * pt[2];
  const double vr_x = rx_pt + img_p[4];
  const double vr_y = ry_pt + img_p[5];
  const double vr_z = rz_pt + img_p[6];

  double vx, vy, vz;
  double r_rs[9], J_l[9];
  double readout = 0.0;
  if (shutter) {
    if (vr_z <= 1e-6) {
      out.ok = false;
      return;
    }
    readout = cam_p[8];
    const double bx = vr_x - o.s * readout * img_p[10];
    const double by = vr_y - o.s * readout * img_p[11];
    const double bz = vr_z - o.s * readout * img_p[12];
    RodriguesAndLeftJacDev(o.s * img_p[7], o.s * img_p[8], o.s * img_p[9], r_rs, J_l,
                           need_jac && img_desc.w_var);
    vx = r_rs[0] * bx + r_rs[1] * by + r_rs[2] * bz;
    vy = r_rs[3] * bx + r_rs[4] * by + r_rs[5] * bz;
    vz = r_rs[6] * bx + r_rs[7] * by + r_rs[8] * bz;
  } else {
    vx = vr_x;
    vy = vr_y;
    vz = vr_z;
  }
  if (vz <= 1e-6) {
    out.ok = false;
    return;
  }

  double proj_x, proj_y;
  double dv[6], dcam[16];
  const bool need_dcam = need_jac && (cam_desc.f_blk >= 0);
  ProjectAndJacobiansDev(cam_p, vx, vy, vz, proj_x, proj_y, dv, dcam, need_jac, need_dcam);
  out.rx = proj_x - o.px;
  out.ry = proj_y - o.py;
  const double sq = out.rx * out.rx + out.ry * out.ry;
  if (sq <= 4.0) {
    out.cost = 0.5 * sq;
    out.w = 1.0;
  } else {
    const double nrm = sqrt(sq);
    out.cost = 2.0 * nrm - 2.0;
    out.w = 2.0 / nrm;
  }

  if (o.depth_gain > 0.0 && vr_z < o.depth_min) {
    out.depth_active = true;
    out.r_d = o.depth_gain * (o.depth_min - vr_z);
    out.cost += 0.5 * out.r_d * out.r_d;
  } else {
    out.depth_active = false;
  }

  if (!need_jac)
    return;

  double ja[6];
  if (shutter) {
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 3; ++c) {
        ja[r * 3 + c] = dv[r * 3 + 0] * r_rs[0 * 3 + c] + dv[r * 3 + 1] * r_rs[1 * 3 + c] +
                        dv[r * 3 + 2] * r_rs[2 * 3 + c];
      }
    }
  } else {
    for (int i = 0; i < 6; ++i)
      ja[i] = dv[i];
  }

  // J_pt = ja * R * diag(s_pt)
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.J_pt[r * 3 + c] =
          (ja[r * 3 + 0] * R[0 * 3 + c] + ja[r * 3 + 1] * R[1 * 3 + c] +
           ja[r * 3 + 2] * R[2 * 3 + c]) *
          s_pt[c];
    }
  }

  // J_img (tangent cols) * diag(s_f)
  const int d_img = img_desc.tangent_dim;
  if (img_desc.f_blk >= 0 && d_img > 0) {
    const double* sf = s_f + img_desc.tangent_pos;
    int col = 0;
    if (img_desc.pose_var) {
      // -2 * ja * Skew(rotated)
      for (int r = 0; r < 2; ++r) {
        const double j0 = ja[r * 3 + 0], j1 = ja[r * 3 + 1], j2 = ja[r * 3 + 2];
        out.J_img[r * d_img + col + 0] = 2.0 * (j2 * ry_pt - j1 * rz_pt) * sf[col + 0];
        out.J_img[r * d_img + col + 1] = 2.0 * (j0 * rz_pt - j2 * rx_pt) * sf[col + 1];
        out.J_img[r * d_img + col + 2] = 2.0 * (j1 * rx_pt - j0 * ry_pt) * sf[col + 2];
        out.J_img[r * d_img + col + 3] = j0 * sf[col + 3];
        out.J_img[r * d_img + col + 4] = j1 * sf[col + 4];
        out.J_img[r * d_img + col + 5] = j2 * sf[col + 5];
      }
      col += 6;
    }
    if (shutter && img_desc.w_var) {
      // -s * dv * Skew(v) * J_l
      for (int r = 0; r < 2; ++r) {
        const double d0 = dv[r * 3 + 0], d1 = dv[r * 3 + 1], d2 = dv[r * 3 + 2];
        const double m0 = o.s * (d2 * vy - d1 * vz);
        const double m1 = o.s * (d0 * vz - d2 * vx);
        const double m2 = o.s * (d1 * vx - d0 * vy);
        out.J_img[r * d_img + col + 0] = (m0 * J_l[0] + m1 * J_l[3] + m2 * J_l[6]) * sf[col + 0];
        out.J_img[r * d_img + col + 1] = (m0 * J_l[1] + m1 * J_l[4] + m2 * J_l[7]) * sf[col + 1];
        out.J_img[r * d_img + col + 2] = (m0 * J_l[2] + m1 * J_l[5] + m2 * J_l[8]) * sf[col + 2];
      }
      col += 3;
    }
    if (shutter && img_desc.v_var) {
      const double sr = -o.s * readout;
      for (int r = 0; r < 2; ++r) {
        out.J_img[r * d_img + col + 0] = sr * ja[r * 3 + 0] * sf[col + 0];
        out.J_img[r * d_img + col + 1] = sr * ja[r * 3 + 1] * sf[col + 1];
        out.J_img[r * d_img + col + 2] = sr * ja[r * 3 + 2] * sf[col + 2];
      }
    }
  }

  // J_cam (active tangent cols) * diag(s_f)
  const int d_cam = cam_desc.tangent_dim;
  if (cam_desc.f_blk >= 0 && d_cam > 0) {
    const double* sf = s_f + cam_desc.tangent_pos;
    for (int k = 0; k < 8; ++k) {
      const int t = cam_desc.ambient_to_tangent[k];
      if (t >= 0) {
        out.J_cam[0 * d_cam + t] = dcam[0 * 8 + k] * sf[t];
        out.J_cam[1 * d_cam + t] = dcam[1 * 8 + k] * sf[t];
      }
    }
    if (shutter && cam_desc.ambient_to_tangent[8] >= 0) {
      const int t = cam_desc.ambient_to_tangent[8];
      const double j0 = -o.s * (ja[0] * img_p[10] + ja[1] * img_p[11] + ja[2] * img_p[12]);
      const double j1 = -o.s * (ja[3] * img_p[10] + ja[4] * img_p[11] + ja[5] * img_p[12]);
      out.J_cam[0 * d_cam + t] = j0 * sf[t];
      out.J_cam[1 * d_cam + t] = j1 * sf[t];
    }
  }

  if (out.depth_active) {
    out.J_pt_d[0] = -o.depth_gain * R[6] * s_pt[0];
    out.J_pt_d[1] = -o.depth_gain * R[7] * s_pt[1];
    out.J_pt_d[2] = -o.depth_gain * R[8] * s_pt[2];
    if (img_desc.f_blk >= 0 && img_desc.pose_var) {
      const double* sf = s_f + img_desc.tangent_pos;
      out.J_img_d[0] = -2.0 * o.depth_gain * ry_pt * sf[0];
      out.J_img_d[1] = 2.0 * o.depth_gain * rx_pt * sf[1];
      out.J_img_d[2] = 0.0;
      out.J_img_d[3] = 0.0;
      out.J_img_d[4] = 0.0;
      out.J_img_d[5] = -o.depth_gain * sf[5];
    } else {
      for (int i = 0; i < 6; ++i)
        out.J_img_d[i] = 0.0;
    }
  }
}

// --- Kernels ---

__global__ void MarkDiagAndPriorBitsetKernel(uint32_t* bitset, int num_f, int words_per_row,
                                             const int* prior_rb, const int* prior_cb,
                                             int num_prior) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_f) {
    atomicOr(&bitset[size_t(idx) * words_per_row + (idx >> 5)], 1u << (idx & 31));
  }
  if (idx < num_prior) {
    int a = prior_rb[idx], b = prior_cb[idx];
    if (a > b) {
      const int tmp = a;
      a = b;
      b = tmp;
    }
    if (a >= 0 && b < num_f)
      atomicOr(&bitset[size_t(a) * words_per_row + (b >> 5)], 1u << (b & 31));
  }
}

__global__ void MarkTrackBitsetKernel(uint32_t* bitset, int words_per_row,
                                      const GpuBaTrackMeta* tracks, int num_tracks,
                                      const GpuBaObs* obs, const GpuBaImageDesc* images,
                                      int cam0_fblk, int cam1_fblk) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_tracks)
    return;
  const GpuBaTrackMeta tr = tracks[tid];
  const int beg = tr.obs_begin;
  const int k = tr.obs_count;
  if (tr.is_fixed) {
    for (int i = 0; i < k; ++i) {
      const GpuBaObs& o = obs[beg + i];
      const int ib = o.img_f_blk;
      const int cid = images[o.img_idx].cam_id;
      const int cb = (cid == 0) ? cam0_fblk : cam1_fblk;
      if (ib >= 0 && cb >= 0) {
        const int lo = ib < cb ? ib : cb;
        const int hi = ib < cb ? cb : ib;
        atomicOr(&bitset[size_t(lo) * words_per_row + (hi >> 5)], 1u << (hi & 31));
      }
    }
    return;
  }
  bool used_c0 = false, used_c1 = false;
  for (int i = 0; i < k; ++i) {
    const GpuBaObs& oi = obs[beg + i];
    const int cid = images[oi.img_idx].cam_id;
    if (cid == 0)
      used_c0 = true;
    else
      used_c1 = true;
    const int bi = oi.img_f_blk;
    if (bi < 0)
      continue;
    for (int j = i + 1; j < k; ++j) {
      const int bj = obs[beg + j].img_f_blk;
      if (bj < 0)
        continue;
      const int lo = bi < bj ? bi : bj;
      const int hi = bi < bj ? bj : bi;
      atomicOr(&bitset[size_t(lo) * words_per_row + (hi >> 5)], 1u << (hi & 31));
    }
  }
  for (int i = 0; i < k; ++i) {
    const int bi = obs[beg + i].img_f_blk;
    if (bi < 0)
      continue;
    if (used_c0 && cam0_fblk >= 0) {
      const int lo = bi < cam0_fblk ? bi : cam0_fblk;
      const int hi = bi < cam0_fblk ? cam0_fblk : bi;
      atomicOr(&bitset[size_t(lo) * words_per_row + (hi >> 5)], 1u << (hi & 31));
    }
    if (used_c1 && cam1_fblk >= 0) {
      const int lo = bi < cam1_fblk ? bi : cam1_fblk;
      const int hi = bi < cam1_fblk ? cam1_fblk : bi;
      atomicOr(&bitset[size_t(lo) * words_per_row + (hi >> 5)], 1u << (hi & 31));
    }
  }
  if (used_c0 && used_c1 && cam0_fblk >= 0 && cam1_fblk >= 0) {
    const int lo = cam0_fblk < cam1_fblk ? cam0_fblk : cam1_fblk;
    const int hi = cam0_fblk < cam1_fblk ? cam1_fblk : cam0_fblk;
    atomicOr(&bitset[size_t(lo) * words_per_row + (hi >> 5)], 1u << (hi & 31));
  }
}

__global__ void EvalObsCostGradDiagKernel(bool shutter, const GpuBaObs* obs,
                                          const int* obs_track_id, int num_obs,
                                          const GpuBaTrackMeta* tracks, const double* points,
                                          const double* img_params, const GpuBaImageDesc* images,
                                          const double* cam_params, GpuBaCamDesc cam0,
                                          GpuBaCamDesc cam1, double* g_y, double* diag_y,
                                          double* g_z, double* diag_z, double* out_cost,
                                          int* eval_failed) {
  __shared__ double sh_cost;
  __shared__ double sh_g_cam[2][9];
  __shared__ double sh_d_cam[2][9];
  if (threadIdx.x == 0)
    sh_cost = 0.0;
  if (threadIdx.x < 18) {
    sh_g_cam[threadIdx.x / 9][threadIdx.x % 9] = 0.0;
    sh_d_cam[threadIdx.x / 9][threadIdx.x % 9] = 0.0;
  }
  __syncthreads();

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_obs) {
    const GpuBaObs o = obs[idx];
    const int tid = obs_track_id[idx];
    const GpuBaTrackMeta tr = tracks[tid];
    const GpuBaImageDesc img_desc = images[o.img_idx];
    const int img_stride = shutter ? 13 : 7;
    const int cam_stride = shutter ? 9 : 8;
    const GpuBaCamDesc cam_desc = (img_desc.cam_id == 0) ? cam0 : cam1;
    const double ones3[3] = {1.0, 1.0, 1.0};
    // Unscaled evaluation: pass nullptr-safe ones via stack? Wait: s_f is indexed by tangent_pos.
    // Instead compute directly with unscaled s_f = ones12.
    const double pt[3] = {points[tid * 3 + 0], points[tid * 3 + 1], points[tid * 3 + 2]};
    // Temporarily shift tangent_pos to 0 so s_f_ones[0..11] works with zero global read!
    GpuBaImageDesc img_local = img_desc;
    img_local.tangent_pos = 0;
    GpuBaCamDesc cam_local = cam_desc;
    cam_local.tangent_pos = 0;
    const double ones12[12] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    ObsEvalResult ev;
    EvaluateObservationScaledDev(shutter, o, pt, img_params + size_t(o.img_idx) * img_stride,
                                 img_local, cam_params + size_t(img_desc.cam_id) * cam_stride,
                                 cam_local, ones3, ones12, true, ev);
    if (!ev.ok) {
      atomicExch(eval_failed, 1);
    } else {
      atomicAdd(&sh_cost, ev.cost);
      if (!tr.is_fixed) {
        for (int c = 0; c < 3; ++c) {
          double gc = ev.w * (ev.J_pt[c] * ev.rx + ev.J_pt[3 + c] * ev.ry);
          double dc = ev.w * (ev.J_pt[c] * ev.J_pt[c] + ev.J_pt[3 + c] * ev.J_pt[3 + c]);
          if (ev.depth_active) {
            gc += ev.J_pt_d[c] * ev.r_d;
            dc += ev.J_pt_d[c] * ev.J_pt_d[c];
          }
          atomicAdd(&g_y[tid * 3 + c], gc);
          atomicAdd(&diag_y[tid * 3 + c], dc);
        }
      }
      if (img_desc.f_blk >= 0 && img_desc.tangent_dim > 0) {
        const int d = img_desc.tangent_dim;
        const int base = img_desc.tangent_pos;
        for (int c = 0; c < d; ++c) {
          double gc = ev.w * (ev.J_img[c] * ev.rx + ev.J_img[d + c] * ev.ry);
          double dc = ev.w * (ev.J_img[c] * ev.J_img[c] + ev.J_img[d + c] * ev.J_img[d + c]);
          if (ev.depth_active && img_desc.pose_var && c < 6) {
            gc += ev.J_img_d[c] * ev.r_d;
            dc += ev.J_img_d[c] * ev.J_img_d[c];
          }
          atomicAdd(&g_z[base + c], gc);
          atomicAdd(&diag_z[base + c], dc);
        }
      }
      if (cam_desc.f_blk >= 0 && cam_desc.tangent_dim > 0) {
        const int d = cam_desc.tangent_dim;
        const int cid = img_desc.cam_id;
        for (int c = 0; c < d; ++c) {
          const double gc = ev.w * (ev.J_cam[c] * ev.rx + ev.J_cam[d + c] * ev.ry);
          const double dc = ev.w * (ev.J_cam[c] * ev.J_cam[c] + ev.J_cam[d + c] * ev.J_cam[d + c]);
          atomicAdd(&sh_g_cam[cid][c], gc);
          atomicAdd(&sh_d_cam[cid][c], dc);
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && sh_cost != 0.0)
    atomicAdd(out_cost, sh_cost);
  if (threadIdx.x < 18) {
    const int cid = threadIdx.x / 9;
    const int c = threadIdx.x % 9;
    const GpuBaCamDesc cd = (cid == 0) ? cam0 : cam1;
    if (cd.f_blk >= 0 && c < cd.tangent_dim) {
      if (sh_g_cam[cid][c] != 0.0)
        atomicAdd(&g_z[cd.tangent_pos + c], sh_g_cam[cid][c]);
      if (sh_d_cam[cid][c] != 0.0)
        atomicAdd(&diag_z[cd.tangent_pos + c], sh_d_cam[cid][c]);
    }
  }
}

__global__ void EvalPlaneCostGradDiagKernel(const GpuBaPlane* planes, const int* plane_track_id,
                                            int num_planes, const GpuBaTrackMeta* tracks,
                                            const double* points, double a2, double* g_y,
                                            double* diag_y, double* out_cost) {
  __shared__ double sh_cost;
  if (threadIdx.x == 0)
    sh_cost = 0.0;
  __syncthreads();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_planes) {
    const GpuBaPlane pl = planes[idx];
    const int tid = plane_track_id[idx];
    const double rp = pl.ux * (points[tid * 3 + 0] - pl.cx) +
                      pl.uy * (points[tid * 3 + 1] - pl.cy) +
                      pl.uz * (points[tid * 3 + 2] - pl.cz);
    const double sq = rp * rp;
    const double denom = 1.0 + sq / a2;
    atomicAdd(&sh_cost, 0.5 * pl.weight * a2 * log(denom));
    if (!tracks[tid].is_fixed) {
      const double wp = pl.weight / denom;
      atomicAdd(&g_y[tid * 3 + 0], wp * rp * pl.ux);
      atomicAdd(&g_y[tid * 3 + 1], wp * rp * pl.uy);
      atomicAdd(&g_y[tid * 3 + 2], wp * rp * pl.uz);
      atomicAdd(&diag_y[tid * 3 + 0], wp * pl.ux * pl.ux);
      atomicAdd(&diag_y[tid * 3 + 1], wp * pl.uy * pl.uy);
      atomicAdd(&diag_y[tid * 3 + 2], wp * pl.uz * pl.uz);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && sh_cost != 0.0)
    atomicAdd(out_cost, sh_cost);
}

__global__ void ComputePointJacobiScalingKernel(const double* diag_y, double* s_pt, int n3) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n3)
    s_pt[idx] = 1.0 / (1.0 + sqrt(fmax(diag_y[idx], 0.0)));
}

// --- Bucket 0 (KMAX=8, 8 warps/block) & Bucket 1 (KMAX=32, 4 warps/block) Fused Schur Kernel ---

template <int KMAX, int WARPS_PER_BLOCK>
__global__ void LinearizeAndEliminateWarpBucketKernel(
    bool shutter, double radius, bool reuse_diagonal, double plane_a2, int track_begin,
    int track_count, const GpuBaTrackMeta* tracks, const GpuBaObs* obs, const GpuBaPlane* planes,
    const double* points, const double* img_params, const GpuBaImageDesc* images,
    const double* cam_params, GpuBaCamDesc cam0, GpuBaCamDesc cam1, const double* s_pt,
    const double* s_f, const int* row_ptr, const int* col_blk, const int64_t* val_offset,
    int64_t cam_s_off00, int64_t cam_s_off01, int64_t cam_s_off11, double* S_vals, double* g_z,
    double* g_red, double* diag_FtF, double* inv_ED_out, double* g_y_out, double* diag_EtE_io,
    double* out_cost, int* eval_failed) {
  // Block-level hot camera accumulator (2.4 KB)
  __shared__ double sh_S_cam[3][81];
  __shared__ double sh_g_z_cam[2][9];
  __shared__ double sh_g_red_cam[2][9];
  __shared__ double sh_diag_cam[2][9];
  __shared__ double sh_cost;

  // Per-warp scratch
  __shared__ double w_ef_obs[WARPS_PER_BLOCK][KMAX * 36];
  __shared__ double w_ef_cam[WARPS_PER_BLOCK][2 * 27];
  __shared__ double w_Ti[WARPS_PER_BLOCK][36];
  __shared__ double w_inv_ed[WARPS_PER_BLOCK][6];
  __shared__ double w_inv_ed_gy[WARPS_PER_BLOCK][3];
  __shared__ int w_obs_fblk[WARPS_PER_BLOCK][KMAX];
  __shared__ int w_obs_dim[WARPS_PER_BLOCK][KMAX];
  __shared__ int w_obs_pos[WARPS_PER_BLOCK][KMAX];
  __shared__ uint8_t w_cam_used[WARPS_PER_BLOCK][2];

  const int t = threadIdx.x;
  const int bdim = WARPS_PER_BLOCK * 32;
  for (int i = t; i < 3 * 81; i += bdim)
    sh_S_cam[i / 81][i % 81] = 0.0;
  if (t < 18) {
    sh_g_z_cam[t / 9][t % 9] = 0.0;
    sh_g_red_cam[t / 9][t % 9] = 0.0;
    sh_diag_cam[t / 9][t % 9] = 0.0;
  }
  if (t == 0)
    sh_cost = 0.0;
  __syncthreads();

  const int warp_in_blk = t >> 5;
  const int lane = t & 31;
  const int local_tr = blockIdx.x * WARPS_PER_BLOCK + warp_in_blk;

  if (local_tr < track_count) {
    const int tid = track_begin + local_tr;
    const GpuBaTrackMeta tr = tracks[tid];
    const int k = tr.obs_count;
    const int img_stride = shutter ? 13 : 7;
    const int cam_stride = shutter ? 9 : 8;
    const double pt[3] = {points[tid * 3 + 0], points[tid * 3 + 1], points[tid * 3 + 2]};
    const double sp[3] = {s_pt[tid * 3 + 0], s_pt[tid * 3 + 1], s_pt[tid * 3 + 2]};

    double my_cost = 0.0;
    double my_ete[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double my_gy[3] = {0.0, 0.0, 0.0};
    double my_ef_cam[27];
    for (int i = 0; i < 27; ++i)
      my_ef_cam[i] = 0.0;
    int my_cid = -1;
    bool any_fail = false;

    if (lane < k) {
      const GpuBaObs o = obs[tr.obs_begin + lane];
      const GpuBaImageDesc img_desc = images[o.img_idx];
      const GpuBaCamDesc cam_desc = (img_desc.cam_id == 0) ? cam0 : cam1;
      my_cid = img_desc.cam_id;
      w_obs_fblk[warp_in_blk][lane] = img_desc.f_blk;
      w_obs_dim[warp_in_blk][lane] = img_desc.tangent_dim;
      w_obs_pos[warp_in_blk][lane] = img_desc.tangent_pos;

      ObsEvalResult ev;
      EvaluateObservationScaledDev(shutter, o, pt, img_params + size_t(o.img_idx) * img_stride,
                                   img_desc, cam_params + size_t(my_cid) * cam_stride, cam_desc,
                                   sp, s_f, true, ev);
      if (!ev.ok) {
        any_fail = true;
      } else {
        my_cost = ev.cost;
        const int d_img = img_desc.tangent_dim;
        const int d_cam = cam_desc.tangent_dim;

        // Direct F^T F, g_z, g_red, diag_FtF for image block
        if (img_desc.f_blk >= 0 && d_img > 0) {
          const int64_t diag_slot =
              LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset, img_desc.f_blk, img_desc.f_blk);
          for (int r = 0; r < d_img; ++r) {
            const double j0r = ev.J_img[r], j1r = ev.J_img[d_img + r];
            double gr = ev.w * (j0r * ev.rx + j1r * ev.ry);
            if (ev.depth_active && img_desc.pose_var && r < 6)
              gr += ev.J_img_d[r] * ev.r_d;
            atomicAdd(&g_z[img_desc.tangent_pos + r], gr);
            atomicAdd(&g_red[img_desc.tangent_pos + r], gr);
            for (int c = 0; c < d_img; ++c) {
              double h = ev.w * (j0r * ev.J_img[c] + j1r * ev.J_img[d_img + c]);
              if (ev.depth_active && img_desc.pose_var && r < 6 && c < 6)
                h += ev.J_img_d[r] * ev.J_img_d[c];
              if (r == c)
                atomicAdd(&diag_FtF[img_desc.tangent_pos + r], h);
              atomicAdd(&S_vals[diag_slot + r * d_img + c], h);
            }
          }
          // Cross (img, cam): img_f_blk < cam_f_blk always
          if (cam_desc.f_blk >= 0 && d_cam > 0) {
            const int64_t ic_slot = LookupUpperBlockOffsetDev(
                row_ptr, col_blk, val_offset, img_desc.f_blk, cam_desc.f_blk);
            for (int r = 0; r < d_img; ++r) {
              const double j0r = ev.J_img[r], j1r = ev.J_img[d_img + r];
              for (int c = 0; c < d_cam; ++c) {
                const double h = ev.w * (j0r * ev.J_cam[c] + j1r * ev.J_cam[d_cam + c]);
                atomicAdd(&S_vals[ic_slot + r * d_cam + c], h);
              }
            }
          }
        }
        // Direct F^T F, g_z, g_red, diag_FtF for hot camera block (block shared mem)
        if (cam_desc.f_blk >= 0 && d_cam > 0) {
          const int cam_pair = (my_cid == 0) ? 0 : 2;
          for (int r = 0; r < d_cam; ++r) {
            const double j0r = ev.J_cam[r], j1r = ev.J_cam[d_cam + r];
            const double gr = ev.w * (j0r * ev.rx + j1r * ev.ry);
            atomicAdd(&sh_g_z_cam[my_cid][r], gr);
            atomicAdd(&sh_g_red_cam[my_cid][r], gr);
            for (int c = 0; c < d_cam; ++c) {
              const double h = ev.w * (j0r * ev.J_cam[c] + j1r * ev.J_cam[d_cam + c]);
              if (r == c)
                atomicAdd(&sh_diag_cam[my_cid][r], h);
              atomicAdd(&sh_S_cam[cam_pair][r * d_cam + c], h);
            }
          }
        }

        if (!tr.is_fixed) {
          // E^T E (6 symmetric) & g_y (3)
          my_ete[0] = ev.w * (ev.J_pt[0] * ev.J_pt[0] + ev.J_pt[3] * ev.J_pt[3]);
          my_ete[1] = ev.w * (ev.J_pt[0] * ev.J_pt[1] + ev.J_pt[3] * ev.J_pt[4]);
          my_ete[2] = ev.w * (ev.J_pt[0] * ev.J_pt[2] + ev.J_pt[3] * ev.J_pt[5]);
          my_ete[3] = ev.w * (ev.J_pt[1] * ev.J_pt[1] + ev.J_pt[4] * ev.J_pt[4]);
          my_ete[4] = ev.w * (ev.J_pt[1] * ev.J_pt[2] + ev.J_pt[4] * ev.J_pt[5]);
          my_ete[5] = ev.w * (ev.J_pt[2] * ev.J_pt[2] + ev.J_pt[5] * ev.J_pt[5]);
          my_gy[0] = ev.w * (ev.J_pt[0] * ev.rx + ev.J_pt[3] * ev.ry);
          my_gy[1] = ev.w * (ev.J_pt[1] * ev.rx + ev.J_pt[4] * ev.ry);
          my_gy[2] = ev.w * (ev.J_pt[2] * ev.rx + ev.J_pt[5] * ev.ry);
          if (ev.depth_active) {
            my_ete[0] += ev.J_pt_d[0] * ev.J_pt_d[0];
            my_ete[1] += ev.J_pt_d[0] * ev.J_pt_d[1];
            my_ete[2] += ev.J_pt_d[0] * ev.J_pt_d[2];
            my_ete[3] += ev.J_pt_d[1] * ev.J_pt_d[1];
            my_ete[4] += ev.J_pt_d[1] * ev.J_pt_d[2];
            my_ete[5] += ev.J_pt_d[2] * ev.J_pt_d[2];
            my_gy[0] += ev.J_pt_d[0] * ev.r_d;
            my_gy[1] += ev.J_pt_d[1] * ev.r_d;
            my_gy[2] += ev.J_pt_d[2] * ev.r_d;
          }
          // EF_obs[lane] (3 x d_img)
          if (img_desc.f_blk >= 0 && d_img > 0) {
            double* ef_dst = &w_ef_obs[warp_in_blk][lane * 36];
            for (int p = 0; p < 3; ++p) {
              for (int c = 0; c < d_img; ++c) {
                double v = ev.w * (ev.J_pt[p] * ev.J_img[c] + ev.J_pt[3 + p] * ev.J_img[d_img + c]);
                if (ev.depth_active && img_desc.pose_var && c < 6)
                  v += ev.J_pt_d[p] * ev.J_img_d[c];
                ef_dst[p * d_img + c] = v;
              }
            }
          }
          // EF_cam local (3 x d_cam)
          if (cam_desc.f_blk >= 0 && d_cam > 0) {
            for (int p = 0; p < 3; ++p) {
              for (int c = 0; c < d_cam; ++c) {
                my_ef_cam[p * d_cam + c] =
                    ev.w * (ev.J_pt[p] * ev.J_cam[c] + ev.J_pt[3 + p] * ev.J_cam[d_cam + c]);
              }
            }
          }
        }
      }
    }

    const unsigned fail_mask = __ballot_sync(0xFFFFFFFFu, any_fail);
    if (fail_mask != 0) {
      if (lane == 0)
        atomicExch(eval_failed, 1);
    } else {
      const double sum_cost = WarpReduceSum(my_cost);
      if (lane == 0) {
        double tr_cost = sum_cost;
        for (int pi = 0; pi < tr.plane_count; ++pi) {
          const GpuBaPlane pl = planes[tr.plane_begin + pi];
          const double rp = pl.ux * (pt[0] - pl.cx) + pl.uy * (pt[1] - pl.cy) +
                            pl.uz * (pt[2] - pl.cz);
          const double denom = 1.0 + (rp * rp) / plane_a2;
          tr_cost += 0.5 * pl.weight * plane_a2 * log(denom);
        }
        atomicAdd(&sh_cost, tr_cost);
      }

      if (!tr.is_fixed) {
        double ete_s[6], gy_s[3];
        for (int i = 0; i < 6; ++i)
          ete_s[i] = WarpReduceSum(my_ete[i]);
        for (int i = 0; i < 3; ++i)
          gy_s[i] = WarpReduceSum(my_gy[i]);

        const unsigned m_c0 = __ballot_sync(0xFFFFFFFFu, my_cid == 0);
        const unsigned m_c1 = __ballot_sync(0xFFFFFFFFu, my_cid == 1);
        if (lane == 0) {
          w_cam_used[warp_in_blk][0] = (m_c0 != 0 && cam0.f_blk >= 0) ? 1 : 0;
          w_cam_used[warp_in_blk][1] = (m_c1 != 0 && cam1.f_blk >= 0) ? 1 : 0;
        }
        if (m_c0 != 0 && cam0.f_blk >= 0) {
          const int n = 3 * cam0.tangent_dim;
          for (int i = 0; i < n; ++i) {
            const double val = WarpReduceSum(my_cid == 0 ? my_ef_cam[i] : 0.0);
            if (lane == 0)
              w_ef_cam[warp_in_blk][i] = val;
          }
        }
        if (m_c1 != 0 && cam1.f_blk >= 0) {
          const int n = 3 * cam1.tangent_dim;
          for (int i = 0; i < n; ++i) {
            const double val = WarpReduceSum(my_cid == 1 ? my_ef_cam[i] : 0.0);
            if (lane == 0)
              w_ef_cam[warp_in_blk][27 + i] = val;
          }
        }

        if (lane == 0) {
          // Add PlaneCost to E^T E and g_y
          for (int pi = 0; pi < tr.plane_count; ++pi) {
            const GpuBaPlane pl = planes[tr.plane_begin + pi];
            const double rp = pl.ux * (pt[0] - pl.cx) + pl.uy * (pt[1] - pl.cy) +
                              pl.uz * (pt[2] - pl.cz);
            const double wp = pl.weight / (1.0 + (rp * rp) / plane_a2);
            const double u0 = pl.ux * sp[0], u1 = pl.uy * sp[1], u2 = pl.uz * sp[2];
            ete_s[0] += wp * u0 * u0;
            ete_s[1] += wp * u0 * u1;
            ete_s[2] += wp * u0 * u2;
            ete_s[3] += wp * u1 * u1;
            ete_s[4] += wp * u1 * u2;
            ete_s[5] += wp * u2 * u2;
            gy_s[0] += wp * rp * u0;
            gy_s[1] += wp * rp * u1;
            gy_s[2] += wp * rp * u2;
          }
          // LM damping D_y^2 = clamp(diag(E^T E), 1e-6, 1e32) / radius
          double dy0, dy1, dy2;
          if (!reuse_diagonal) {
            dy0 = fmin(1e32, fmax(1e-6, ete_s[0]));
            dy1 = fmin(1e32, fmax(1e-6, ete_s[3]));
            dy2 = fmin(1e32, fmax(1e-6, ete_s[5]));
            diag_EtE_io[tid * 3 + 0] = dy0;
            diag_EtE_io[tid * 3 + 1] = dy1;
            diag_EtE_io[tid * 3 + 2] = dy2;
          } else {
            dy0 = diag_EtE_io[tid * 3 + 0];
            dy1 = diag_EtE_io[tid * 3 + 1];
            dy2 = diag_EtE_io[tid * 3 + 2];
          }
          ete_s[0] += dy0 / radius;
          ete_s[3] += dy1 / radius;
          ete_s[5] += dy2 / radius;

          double inv_ed[6];
          Invert3x3SpdDev(ete_s, inv_ed);
          for (int i = 0; i < 6; ++i) {
            w_inv_ed[warp_in_blk][i] = inv_ed[i];
            inv_ED_out[tid * 6 + i] = inv_ed[i];
          }
          for (int i = 0; i < 3; ++i)
            g_y_out[tid * 3 + i] = gy_s[i];
          w_inv_ed_gy[warp_in_blk][0] =
              inv_ed[0] * gy_s[0] + inv_ed[1] * gy_s[1] + inv_ed[2] * gy_s[2];
          w_inv_ed_gy[warp_in_blk][1] =
              inv_ed[1] * gy_s[0] + inv_ed[3] * gy_s[1] + inv_ed[4] * gy_s[2];
          w_inv_ed_gy[warp_in_blk][2] =
              inv_ed[2] * gy_s[0] + inv_ed[4] * gy_s[1] + inv_ed[5] * gy_s[2];
        }
        __syncwarp();

        // Update g_red -= EF^T * (inv_ED * g_y)
        const double ig0 = w_inv_ed_gy[warp_in_blk][0];
        const double ig1 = w_inv_ed_gy[warp_in_blk][1];
        const double ig2 = w_inv_ed_gy[warp_in_blk][2];
        if (lane < k) {
          const int fb = w_obs_fblk[warp_in_blk][lane];
          if (fb >= 0) {
            const int d = w_obs_dim[warp_in_blk][lane];
            const int pos = w_obs_pos[warp_in_blk][lane];
            const double* ef = &w_ef_obs[warp_in_blk][lane * 36];
            for (int c = 0; c < d; ++c) {
              const double sub = ef[0 * d + c] * ig0 + ef[1 * d + c] * ig1 + ef[2 * d + c] * ig2;
              atomicAdd(&g_red[pos + c], -sub);
            }
          }
        }
        if (lane == 0) {
          for (int cid = 0; cid < 2; ++cid) {
            if (!w_cam_used[warp_in_blk][cid])
              continue;
            const int d = (cid == 0) ? cam0.tangent_dim : cam1.tangent_dim;
            const double* ef = &w_ef_cam[warp_in_blk][cid * 27];
            for (int c = 0; c < d; ++c) {
              const double sub = ef[0 * d + c] * ig0 + ef[1 * d + c] * ig1 + ef[2 * d + c] * ig2;
              atomicAdd(&sh_g_red_cam[cid][c], -sub);
            }
          }
        }
        __syncwarp();

        // Schur outer product S_upper -= EF^T * inv_ED * EF
        const double i00 = w_inv_ed[warp_in_blk][0], i01 = w_inv_ed[warp_in_blk][1],
                     i02 = w_inv_ed[warp_in_blk][2], i11 = w_inv_ed[warp_in_blk][3],
                     i12 = w_inv_ed[warp_in_blk][4], i22 = w_inv_ed[warp_in_blk][5];

        for (int i = 0; i < k; ++i) {
          const int bi = w_obs_fblk[warp_in_blk][i];
          if (bi < 0)
            continue;
          const int di = w_obs_dim[warp_in_blk][i];
          const double* ef_i = &w_ef_obs[warp_in_blk][i * 36];
          // T_i (di x 3) = ef_i^T * inv_ED
          if (lane < di) {
            const double e0 = ef_i[0 * di + lane];
            const double e1 = ef_i[1 * di + lane];
            const double e2 = ef_i[2 * di + lane];
            w_Ti[warp_in_blk][lane * 3 + 0] = e0 * i00 + e1 * i01 + e2 * i02;
            w_Ti[warp_in_blk][lane * 3 + 1] = e0 * i01 + e1 * i11 + e2 * i12;
            w_Ti[warp_in_blk][lane * 3 + 2] = e0 * i02 + e1 * i12 + e2 * i22;
          }
          __syncwarp();

          for (int j = i; j < k; ++j) {
            const int bj = w_obs_fblk[warp_in_blk][j];
            if (bj < 0)
              continue;
            const int dj = w_obs_dim[warp_in_blk][j];
            const double* ef_j = &w_ef_obs[warp_in_blk][j * 36];
            int64_t slot = 0;
            if (lane == 0)
              slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset, bi, bj);
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            const int total = di * dj;
            for (int idx = lane; idx < total; idx += 32) {
              const int r = idx / dj;
              const int c = idx % dj;
              const double val = w_Ti[warp_in_blk][r * 3 + 0] * ef_j[0 * dj + c] +
                                 w_Ti[warp_in_blk][r * 3 + 1] * ef_j[1 * dj + c] +
                                 w_Ti[warp_in_blk][r * 3 + 2] * ef_j[2 * dj + c];
              atomicAdd(&S_vals[slot + idx], -val);
            }
          }
          // Image-Camera pairs (bi < cam_f_blk always)
          for (int cid = 0; cid < 2; ++cid) {
            if (!w_cam_used[warp_in_blk][cid])
              continue;
            const GpuBaCamDesc& cd = (cid == 0) ? cam0 : cam1;
            const int dc = cd.tangent_dim;
            const double* ef_c = &w_ef_cam[warp_in_blk][cid * 27];
            int64_t slot = 0;
            if (lane == 0)
              slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset, bi, cd.f_blk);
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            const int total = di * dc;
            for (int idx = lane; idx < total; idx += 32) {
              const int r = idx / dc;
              const int c = idx % dc;
              const double val = w_Ti[warp_in_blk][r * 3 + 0] * ef_c[0 * dc + c] +
                                 w_Ti[warp_in_blk][r * 3 + 1] * ef_c[1 * dc + c] +
                                 w_Ti[warp_in_blk][r * 3 + 2] * ef_c[2 * dc + c];
              atomicAdd(&S_vals[slot + idx], -val);
            }
          }
          // Ensure all warp lanes finish reading w_Ti before next i or c1 overwrites it (SM >= 70 ITS).
          __syncwarp();
        }
        // Camera-Camera pairs (block-shared mem)
        for (int c1 = 0; c1 < 2; ++c1) {
          if (!w_cam_used[warp_in_blk][c1])
            continue;
          const int d1 = (c1 == 0) ? cam0.tangent_dim : cam1.tangent_dim;
          const double* ef1 = &w_ef_cam[warp_in_blk][c1 * 27];
          if (lane < d1) {
            const double e0 = ef1[0 * d1 + lane];
            const double e1 = ef1[1 * d1 + lane];
            const double e2 = ef1[2 * d1 + lane];
            w_Ti[warp_in_blk][lane * 3 + 0] = e0 * i00 + e1 * i01 + e2 * i02;
            w_Ti[warp_in_blk][lane * 3 + 1] = e0 * i01 + e1 * i11 + e2 * i12;
            w_Ti[warp_in_blk][lane * 3 + 2] = e0 * i02 + e1 * i12 + e2 * i22;
          }
          __syncwarp();
          for (int c2 = c1; c2 < 2; ++c2) {
            if (!w_cam_used[warp_in_blk][c2])
              continue;
            const int d2 = (c2 == 0) ? cam0.tangent_dim : cam1.tangent_dim;
            const double* ef2 = &w_ef_cam[warp_in_blk][c2 * 27];
            const int pair = (c1 == 0 && c2 == 0) ? 0 : ((c1 == 0 && c2 == 1) ? 1 : 2);
            const int total = d1 * d2;
            for (int idx = lane; idx < total; idx += 32) {
              const int r = idx / d2;
              const int c = idx % d2;
              const double val = w_Ti[warp_in_blk][r * 3 + 0] * ef2[0 * d2 + c] +
                                 w_Ti[warp_in_blk][r * 3 + 1] * ef2[1 * d2 + c] +
                                 w_Ti[warp_in_blk][r * 3 + 2] * ef2[2 * d2 + c];
              atomicAdd(&sh_S_cam[pair][idx], -val);
            }
          }
          __syncwarp();
        }
      }
    }
  }

  // Block-level flush of hot camera blocks & cost (all threads participate).
  __syncthreads();
  if (t == 0 && sh_cost != 0.0)
    atomicAdd(out_cost, sh_cost);
  if (t < 18) {
    const int cid = t / 9;
    const int c = t % 9;
    const GpuBaCamDesc cd = (cid == 0) ? cam0 : cam1;
    if (cd.f_blk >= 0 && c < cd.tangent_dim) {
      if (sh_g_z_cam[cid][c] != 0.0)
        atomicAdd(&g_z[cd.tangent_pos + c], sh_g_z_cam[cid][c]);
      if (sh_g_red_cam[cid][c] != 0.0)
        atomicAdd(&g_red[cd.tangent_pos + c], sh_g_red_cam[cid][c]);
      if (sh_diag_cam[cid][c] != 0.0)
        atomicAdd(&diag_FtF[cd.tangent_pos + c], sh_diag_cam[cid][c]);
    }
  }
  const int64_t cam_offs[3] = {cam_s_off00, cam_s_off01, cam_s_off11};
  const int cam_sz[3] = {cam0.tangent_dim * cam0.tangent_dim, cam0.tangent_dim * cam1.tangent_dim,
                         cam1.tangent_dim * cam1.tangent_dim};
  for (int pair = 0; pair < 3; ++pair) {
    if (cam_offs[pair] < 0)
      continue;
    const int n = cam_sz[pair];
    if (t < n && sh_S_cam[pair][t] != 0.0)
      atomicAdd(&S_vals[cam_offs[pair] + t], sh_S_cam[pair][t]);
  }
}

// --- Bucket 2 (k > 32, 1 block = 128 threads per track, global EF_obs scratch) ---

__global__ void LinearizeAndEliminateLongTrackKernel(
    bool shutter, double radius, bool reuse_diagonal, double plane_a2, int track_begin,
    int track_count, const int* scratch_obs_offsets, double* global_ef_scratch,
    const GpuBaTrackMeta* tracks, const GpuBaObs* obs, const GpuBaPlane* planes,
    const double* points, const double* img_params, const GpuBaImageDesc* images,
    const double* cam_params, GpuBaCamDesc cam0, GpuBaCamDesc cam1, const double* s_pt,
    const double* s_f, const int* row_ptr, const int* col_blk, const int64_t* val_offset,
    int64_t cam_s_off00, int64_t cam_s_off01, int64_t cam_s_off11, double* S_vals, double* g_z,
    double* g_red, double* diag_FtF, double* inv_ED_out, double* g_y_out, double* diag_EtE_io,
    double* out_cost, int* eval_failed) {
  const int local_tr = blockIdx.x;
  if (local_tr >= track_count)
    return;

  __shared__ double sh_S_cam[3][81];
  __shared__ double sh_g_z_cam[2][9];
  __shared__ double sh_g_red_cam[2][9];
  __shared__ double sh_diag_cam[2][9];
  __shared__ double sh_ef_cam[2][27];
  __shared__ double sh_ete[6];
  __shared__ double sh_gy[3];
  __shared__ double sh_inv_ed[6];
  __shared__ double sh_inv_ed_gy[3];
  __shared__ double sh_Ti[36];
  __shared__ double sh_cost;
  __shared__ int sh_cam_used[2];
  __shared__ int sh_fail;

  const int t = threadIdx.x;
  for (int i = t; i < 3 * 81; i += 128)
    sh_S_cam[i / 81][i % 81] = 0.0;
  if (t < 18) {
    sh_g_z_cam[t / 9][t % 9] = 0.0;
    sh_g_red_cam[t / 9][t % 9] = 0.0;
    sh_diag_cam[t / 9][t % 9] = 0.0;
  }
  if (t < 54)
    sh_ef_cam[t / 27][t % 27] = 0.0;
  if (t < 6)
    sh_ete[t] = 0.0;
  if (t < 3)
    sh_gy[t] = 0.0;
  if (t == 0) {
    sh_cost = 0.0;
    sh_cam_used[0] = 0;
    sh_cam_used[1] = 0;
    sh_fail = 0;
  }
  __syncthreads();

  const int tid = track_begin + local_tr;
  const GpuBaTrackMeta tr = tracks[tid];
  const int k = tr.obs_count;
  const int img_stride = shutter ? 13 : 7;
  const int cam_stride = shutter ? 9 : 8;
  const double pt[3] = {points[tid * 3 + 0], points[tid * 3 + 1], points[tid * 3 + 2]};
  const double sp[3] = {s_pt[tid * 3 + 0], s_pt[tid * 3 + 1], s_pt[tid * 3 + 2]};
  double* ef_base = global_ef_scratch + size_t(scratch_obs_offsets[local_tr]) * 36;

  double my_cost = 0.0;
  double my_ete[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double my_gy[3] = {0.0, 0.0, 0.0};

  for (int m = t; m < k; m += 128) {
    const GpuBaObs o = obs[tr.obs_begin + m];
    const GpuBaImageDesc img_desc = images[o.img_idx];
    const int cid = img_desc.cam_id;
    const GpuBaCamDesc cam_desc = (cid == 0) ? cam0 : cam1;
    ObsEvalResult ev;
    EvaluateObservationScaledDev(shutter, o, pt, img_params + size_t(o.img_idx) * img_stride,
                                 img_desc, cam_params + size_t(cid) * cam_stride, cam_desc, sp,
                                 s_f, true, ev);
    if (!ev.ok) {
      atomicExch(&sh_fail, 1);
      continue;
    }
    my_cost += ev.cost;
    const int d_img = img_desc.tangent_dim;
    const int d_cam = cam_desc.tangent_dim;
    if (cam_desc.f_blk >= 0)
      atomicExch(&sh_cam_used[cid], 1);

    if (img_desc.f_blk >= 0 && d_img > 0) {
      const int64_t diag_slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset,
                                                          img_desc.f_blk, img_desc.f_blk);
      for (int r = 0; r < d_img; ++r) {
        const double j0r = ev.J_img[r], j1r = ev.J_img[d_img + r];
        double gr = ev.w * (j0r * ev.rx + j1r * ev.ry);
        if (ev.depth_active && img_desc.pose_var && r < 6)
          gr += ev.J_img_d[r] * ev.r_d;
        atomicAdd(&g_z[img_desc.tangent_pos + r], gr);
        atomicAdd(&g_red[img_desc.tangent_pos + r], gr);
        for (int c = 0; c < d_img; ++c) {
          double h = ev.w * (j0r * ev.J_img[c] + j1r * ev.J_img[d_img + c]);
          if (ev.depth_active && img_desc.pose_var && r < 6 && c < 6)
            h += ev.J_img_d[r] * ev.J_img_d[c];
          if (r == c)
            atomicAdd(&diag_FtF[img_desc.tangent_pos + r], h);
          atomicAdd(&S_vals[diag_slot + r * d_img + c], h);
        }
      }
      if (cam_desc.f_blk >= 0 && d_cam > 0) {
        const int64_t ic_slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset,
                                                          img_desc.f_blk, cam_desc.f_blk);
        for (int r = 0; r < d_img; ++r) {
          const double j0r = ev.J_img[r], j1r = ev.J_img[d_img + r];
          for (int c = 0; c < d_cam; ++c) {
            const double h = ev.w * (j0r * ev.J_cam[c] + j1r * ev.J_cam[d_cam + c]);
            atomicAdd(&S_vals[ic_slot + r * d_cam + c], h);
          }
        }
      }
    }
    if (cam_desc.f_blk >= 0 && d_cam > 0) {
      const int cam_pair = (cid == 0) ? 0 : 2;
      for (int r = 0; r < d_cam; ++r) {
        const double j0r = ev.J_cam[r], j1r = ev.J_cam[d_cam + r];
        const double gr = ev.w * (j0r * ev.rx + j1r * ev.ry);
        atomicAdd(&sh_g_z_cam[cid][r], gr);
        atomicAdd(&sh_g_red_cam[cid][r], gr);
        for (int c = 0; c < d_cam; ++c) {
          const double h = ev.w * (j0r * ev.J_cam[c] + j1r * ev.J_cam[d_cam + c]);
          if (r == c)
            atomicAdd(&sh_diag_cam[cid][r], h);
          atomicAdd(&sh_S_cam[cam_pair][r * d_cam + c], h);
        }
      }
    }
    if (!tr.is_fixed) {
      my_ete[0] += ev.w * (ev.J_pt[0] * ev.J_pt[0] + ev.J_pt[3] * ev.J_pt[3]);
      my_ete[1] += ev.w * (ev.J_pt[0] * ev.J_pt[1] + ev.J_pt[3] * ev.J_pt[4]);
      my_ete[2] += ev.w * (ev.J_pt[0] * ev.J_pt[2] + ev.J_pt[3] * ev.J_pt[5]);
      my_ete[3] += ev.w * (ev.J_pt[1] * ev.J_pt[1] + ev.J_pt[4] * ev.J_pt[4]);
      my_ete[4] += ev.w * (ev.J_pt[1] * ev.J_pt[2] + ev.J_pt[4] * ev.J_pt[5]);
      my_ete[5] += ev.w * (ev.J_pt[2] * ev.J_pt[2] + ev.J_pt[5] * ev.J_pt[5]);
      my_gy[0] += ev.w * (ev.J_pt[0] * ev.rx + ev.J_pt[3] * ev.ry);
      my_gy[1] += ev.w * (ev.J_pt[1] * ev.rx + ev.J_pt[4] * ev.ry);
      my_gy[2] += ev.w * (ev.J_pt[2] * ev.rx + ev.J_pt[5] * ev.ry);
      if (ev.depth_active) {
        my_ete[0] += ev.J_pt_d[0] * ev.J_pt_d[0];
        my_ete[1] += ev.J_pt_d[0] * ev.J_pt_d[1];
        my_ete[2] += ev.J_pt_d[0] * ev.J_pt_d[2];
        my_ete[3] += ev.J_pt_d[1] * ev.J_pt_d[1];
        my_ete[4] += ev.J_pt_d[1] * ev.J_pt_d[2];
        my_ete[5] += ev.J_pt_d[2] * ev.J_pt_d[2];
        my_gy[0] += ev.J_pt_d[0] * ev.r_d;
        my_gy[1] += ev.J_pt_d[1] * ev.r_d;
        my_gy[2] += ev.J_pt_d[2] * ev.r_d;
      }
      if (img_desc.f_blk >= 0 && d_img > 0) {
        double* ef_dst = ef_base + size_t(m) * 36;
        for (int p = 0; p < 3; ++p) {
          for (int c = 0; c < d_img; ++c) {
            double v = ev.w * (ev.J_pt[p] * ev.J_img[c] + ev.J_pt[3 + p] * ev.J_img[d_img + c]);
            if (ev.depth_active && img_desc.pose_var && c < 6)
              v += ev.J_pt_d[p] * ev.J_img_d[c];
            ef_dst[p * d_img + c] = v;
          }
        }
      }
      if (cam_desc.f_blk >= 0 && d_cam > 0) {
        for (int p = 0; p < 3; ++p) {
          for (int c = 0; c < d_cam; ++c) {
            const double v =
                ev.w * (ev.J_pt[p] * ev.J_cam[c] + ev.J_pt[3 + p] * ev.J_cam[d_cam + c]);
            atomicAdd(&sh_ef_cam[cid][p * d_cam + c], v);
          }
        }
      }
    }
  }

  atomicAdd(&sh_cost, my_cost);
  if (!tr.is_fixed) {
    for (int i = 0; i < 6; ++i)
      atomicAdd(&sh_ete[i], my_ete[i]);
    for (int i = 0; i < 3; ++i)
      atomicAdd(&sh_gy[i], my_gy[i]);
  }
  __syncthreads();

  if (sh_fail != 0) {
    if (t == 0)
      atomicExch(eval_failed, 1);
    return;
  }

  if (t == 0) {
    for (int pi = 0; pi < tr.plane_count; ++pi) {
      const GpuBaPlane pl = planes[tr.plane_begin + pi];
      const double rp =
          pl.ux * (pt[0] - pl.cx) + pl.uy * (pt[1] - pl.cy) + pl.uz * (pt[2] - pl.cz);
      const double denom = 1.0 + (rp * rp) / plane_a2;
      sh_cost += 0.5 * pl.weight * plane_a2 * log(denom);
      if (!tr.is_fixed) {
        const double wp = pl.weight / denom;
        const double u0 = pl.ux * sp[0], u1 = pl.uy * sp[1], u2 = pl.uz * sp[2];
        sh_ete[0] += wp * u0 * u0;
        sh_ete[1] += wp * u0 * u1;
        sh_ete[2] += wp * u0 * u2;
        sh_ete[3] += wp * u1 * u1;
        sh_ete[4] += wp * u1 * u2;
        sh_ete[5] += wp * u2 * u2;
        sh_gy[0] += wp * rp * u0;
        sh_gy[1] += wp * rp * u1;
        sh_gy[2] += wp * rp * u2;
      }
    }
    if (!tr.is_fixed) {
      double dy0, dy1, dy2;
      if (!reuse_diagonal) {
        dy0 = fmin(1e32, fmax(1e-6, sh_ete[0]));
        dy1 = fmin(1e32, fmax(1e-6, sh_ete[3]));
        dy2 = fmin(1e32, fmax(1e-6, sh_ete[5]));
        diag_EtE_io[tid * 3 + 0] = dy0;
        diag_EtE_io[tid * 3 + 1] = dy1;
        diag_EtE_io[tid * 3 + 2] = dy2;
      } else {
        dy0 = diag_EtE_io[tid * 3 + 0];
        dy1 = diag_EtE_io[tid * 3 + 1];
        dy2 = diag_EtE_io[tid * 3 + 2];
      }
      sh_ete[0] += dy0 / radius;
      sh_ete[3] += dy1 / radius;
      sh_ete[5] += dy2 / radius;
      Invert3x3SpdDev(sh_ete, sh_inv_ed);
      for (int i = 0; i < 6; ++i)
        inv_ED_out[tid * 6 + i] = sh_inv_ed[i];
      for (int i = 0; i < 3; ++i)
        g_y_out[tid * 3 + i] = sh_gy[i];
      sh_inv_ed_gy[0] =
          sh_inv_ed[0] * sh_gy[0] + sh_inv_ed[1] * sh_gy[1] + sh_inv_ed[2] * sh_gy[2];
      sh_inv_ed_gy[1] =
          sh_inv_ed[1] * sh_gy[0] + sh_inv_ed[3] * sh_gy[1] + sh_inv_ed[4] * sh_gy[2];
      sh_inv_ed_gy[2] =
          sh_inv_ed[2] * sh_gy[0] + sh_inv_ed[4] * sh_gy[1] + sh_inv_ed[5] * sh_gy[2];
      for (int cid = 0; cid < 2; ++cid) {
        if (!sh_cam_used[cid])
          continue;
        const int d = (cid == 0) ? cam0.tangent_dim : cam1.tangent_dim;
        for (int c = 0; c < d; ++c) {
          const double sub = sh_ef_cam[cid][0 * d + c] * sh_inv_ed_gy[0] +
                             sh_ef_cam[cid][1 * d + c] * sh_inv_ed_gy[1] +
                             sh_ef_cam[cid][2 * d + c] * sh_inv_ed_gy[2];
          sh_g_red_cam[cid][c] -= sub;
        }
      }
    }
  }
  __syncthreads();

  if (!tr.is_fixed) {
    // Update g_red for all observations
    for (int m = t; m < k; m += 128) {
      const GpuBaObs& o = obs[tr.obs_begin + m];
      if (o.img_f_blk < 0)
        continue;
      const GpuBaImageDesc& id = images[o.img_idx];
      const int d = id.tangent_dim;
      const double* ef = ef_base + size_t(m) * 36;
      for (int c = 0; c < d; ++c) {
        const double sub = ef[0 * d + c] * sh_inv_ed_gy[0] + ef[1 * d + c] * sh_inv_ed_gy[1] +
                           ef[2 * d + c] * sh_inv_ed_gy[2];
        atomicAdd(&g_red[id.tangent_pos + c], -sub);
      }
    }

    const int warp_id = t >> 5;
    const int lane = t & 31;
    const double i00 = sh_inv_ed[0], i01 = sh_inv_ed[1], i02 = sh_inv_ed[2], i11 = sh_inv_ed[3],
                 i12 = sh_inv_ed[4], i22 = sh_inv_ed[5];

    for (int i = 0; i < k; ++i) {
      const GpuBaObs& oi = obs[tr.obs_begin + i];
      const int bi = oi.img_f_blk;
      if (bi < 0)
        continue;
      const int di = images[oi.img_idx].tangent_dim;
      const double* ef_i = ef_base + size_t(i) * 36;
      if (t < di) {
        const double e0 = ef_i[0 * di + t];
        const double e1 = ef_i[1 * di + t];
        const double e2 = ef_i[2 * di + t];
        sh_Ti[t * 3 + 0] = e0 * i00 + e1 * i01 + e2 * i02;
        sh_Ti[t * 3 + 1] = e0 * i01 + e1 * i11 + e2 * i12;
        sh_Ti[t * 3 + 2] = e0 * i02 + e1 * i12 + e2 * i22;
      }
      __syncthreads();

      // 4 warps split j in [i, k)
      for (int j = i + warp_id; j < k; j += 4) {
        const GpuBaObs& oj = obs[tr.obs_begin + j];
        const int bj = oj.img_f_blk;
        if (bj < 0)
          continue;
        const int dj = images[oj.img_idx].tangent_dim;
        const double* ef_j = ef_base + size_t(j) * 36;
        int64_t slot = 0;
        if (lane == 0)
          slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset, bi, bj);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        const int total = di * dj;
        for (int idx = lane; idx < total; idx += 32) {
          const int r = idx / dj;
          const int c = idx % dj;
          const double val = sh_Ti[r * 3 + 0] * ef_j[0 * dj + c] +
                             sh_Ti[r * 3 + 1] * ef_j[1 * dj + c] +
                             sh_Ti[r * 3 + 2] * ef_j[2 * dj + c];
          atomicAdd(&S_vals[slot + idx], -val);
        }
      }
      // Image-Camera pairs (warp 0 handles cam 0, warp 1 handles cam 1)
      if (warp_id < 2 && sh_cam_used[warp_id]) {
        const GpuBaCamDesc& cd = (warp_id == 0) ? cam0 : cam1;
        const int dc = cd.tangent_dim;
        int64_t slot = 0;
        if (lane == 0)
          slot = LookupUpperBlockOffsetDev(row_ptr, col_blk, val_offset, bi, cd.f_blk);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        const int total = di * dc;
        for (int idx = lane; idx < total; idx += 32) {
          const int r = idx / dc;
          const int c = idx % dc;
          const double val = sh_Ti[r * 3 + 0] * sh_ef_cam[warp_id][0 * dc + c] +
                             sh_Ti[r * 3 + 1] * sh_ef_cam[warp_id][1 * dc + c] +
                             sh_Ti[r * 3 + 2] * sh_ef_cam[warp_id][2 * dc + c];
          atomicAdd(&S_vals[slot + idx], -val);
        }
      }
      __syncthreads();
    }

    // Camera-Camera pairs (warp 0)
    if (warp_id == 0) {
      for (int c1 = 0; c1 < 2; ++c1) {
        if (!sh_cam_used[c1])
          continue;
        const int d1 = (c1 == 0) ? cam0.tangent_dim : cam1.tangent_dim;
        if (lane < d1) {
          const double e0 = sh_ef_cam[c1][0 * d1 + lane];
          const double e1 = sh_ef_cam[c1][1 * d1 + lane];
          const double e2 = sh_ef_cam[c1][2 * d1 + lane];
          sh_Ti[lane * 3 + 0] = e0 * i00 + e1 * i01 + e2 * i02;
          sh_Ti[lane * 3 + 1] = e0 * i01 + e1 * i11 + e2 * i12;
          sh_Ti[lane * 3 + 2] = e0 * i02 + e1 * i12 + e2 * i22;
        }
        __syncwarp();
        for (int c2 = c1; c2 < 2; ++c2) {
          if (!sh_cam_used[c2])
            continue;
          const int d2 = (c2 == 0) ? cam0.tangent_dim : cam1.tangent_dim;
          const int pair = (c1 == 0 && c2 == 0) ? 0 : ((c1 == 0 && c2 == 1) ? 1 : 2);
          const int total = d1 * d2;
          for (int idx = lane; idx < total; idx += 32) {
            const int r = idx / d2;
            const int c = idx % d2;
            const double val = sh_Ti[r * 3 + 0] * sh_ef_cam[c2][0 * d2 + c] +
                               sh_Ti[r * 3 + 1] * sh_ef_cam[c2][1 * d2 + c] +
                               sh_Ti[r * 3 + 2] * sh_ef_cam[c2][2 * d2 + c];
            sh_S_cam[pair][idx] -= val;
          }
        }
        // Ensure all warp-0 lanes finish reading sh_Ti before next c1 overwrites it (SM >= 70 ITS).
        __syncwarp();
      }
    }
  }
  __syncthreads();

  // Flush block hot camera blocks & cost once
  if (t == 0 && sh_cost != 0.0)
    atomicAdd(out_cost, sh_cost);
  if (t < 18) {
    const int cid = t / 9;
    const int c = t % 9;
    const GpuBaCamDesc cd = (cid == 0) ? cam0 : cam1;
    if (cd.f_blk >= 0 && c < cd.tangent_dim) {
      if (sh_g_z_cam[cid][c] != 0.0)
        atomicAdd(&g_z[cd.tangent_pos + c], sh_g_z_cam[cid][c]);
      if (sh_g_red_cam[cid][c] != 0.0)
        atomicAdd(&g_red[cd.tangent_pos + c], sh_g_red_cam[cid][c]);
      if (sh_diag_cam[cid][c] != 0.0)
        atomicAdd(&diag_FtF[cd.tangent_pos + c], sh_diag_cam[cid][c]);
    }
  }
  const int64_t cam_offs[3] = {cam_s_off00, cam_s_off01, cam_s_off11};
  const int cam_sz[3] = {cam0.tangent_dim * cam0.tangent_dim, cam0.tangent_dim * cam1.tangent_dim,
                         cam1.tangent_dim * cam1.tangent_dim};
  for (int pair = 0; pair < 3; ++pair) {
    if (cam_offs[pair] < 0)
      continue;
    const int n = cam_sz[pair];
    if (t < n && sh_S_cam[pair][t] != 0.0)
      atomicAdd(&S_vals[cam_offs[pair] + t], sh_S_cam[pair][t]);
  }
}

__global__ void ScatterPriorBlocksKernel(const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                         const int* prior_c_sizes, const int* prior_val_offsets,
                                         int num_prior_blocks, const double* prior_vals,
                                         double* S_vals) {
  const int bid = blockIdx.x;
  if (bid >= num_prior_blocks)
    return;
  const int64_t s_off = prior_s_offsets[bid];
  const int n = prior_r_sizes[bid] * prior_c_sizes[bid];
  const int v_off = prior_val_offsets[bid];
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    atomicAdd(&S_vals[s_off + i], prior_vals[v_off + i]);
}

__global__ void AddPriorGradAndDiagKernel(int n, const double* prior_grad, const double* prior_diag,
                                          double* g_z, double* g_red, double* diag_FtF) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const double pg = prior_grad[idx];
    g_z[idx] += pg;
    g_red[idx] += pg;
    diag_FtF[idx] += prior_diag[idx];
  }
}

__global__ void AddSchurDiagonalDampingKernel(int num_f_blocks, const int* f_blk_pos,
                                              const int* f_blk_size, const int64_t* diag_s_offsets,
                                              double radius, bool reuse_diagonal,
                                              const double* diag_FtF, double* diag_FtF_saved,
                                              double* S_vals) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int pos = f_blk_pos[b];
  const int sz = f_blk_size[b];
  const int64_t s_off = diag_s_offsets[b];
  for (int r = 0; r < sz; ++r) {
    double d;
    if (!reuse_diagonal) {
      d = fmin(1e32, fmax(1e-6, diag_FtF[pos + r]));
      diag_FtF_saved[pos + r] = d;
    } else {
      d = diag_FtF_saved[pos + r];
    }
    S_vals[s_off + r * sz + r] += d / radius;
  }
}

// --- Task 3 Kernels: Frobenius norms, Symmetric Block-CSR SpMV, Dense unpack, BCJ gather,
//     CG fused vector ops, and zero-Jacobian-storage BackSubstitute + algebraic model_cost_change ---

__global__ void ComputeBlockFrobeniusNormsKernel(int num_upper_blocks, const int* block_rb,
                                                 const int* col_blk, const int64_t* val_offset,
                                                 const int* f_blk_size, const double* S_vals,
                                                 double* out_norms) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= num_upper_blocks)
    return;
  const int rb = block_rb[warp_id];
  const int cb = col_blk[warp_id];
  const int n = f_blk_size[rb] * f_blk_size[cb];
  const double* blk = S_vals + val_offset[warp_id];
  double s = 0.0;
  for (int i = lane; i < n; i += 32) {
    const double v = blk[i];
    s += v * v;
  }
  s = WarpReduceSum(s);
  if (lane == 0)
    out_norms[warp_id] = sqrt(s);
}

// 1 warp per upper-triangular block (rb <= cb), 8 warps per 256-thread block.
// Coalesced load of S_vals block into shared memory followed by zero-atomic warp dot products.
__global__ void SymmetricBlockCsrSpMvKernel(int num_upper_blocks, const int* block_rb,
                                            const int* col_blk, const int64_t* val_offset,
                                            const int* f_blk_pos, const int* f_blk_size,
                                            const double* S_vals, const double* x, double* y) {
  __shared__ double sh_B[8][144];
  __shared__ double sh_xr[8][12];
  __shared__ double sh_xc[8][12];

  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bid = blockIdx.x * 8 + w;
  if (bid >= num_upper_blocks)
    return;

  const int rb = block_rb[bid];
  const int cb = col_blk[bid];
  const int r0 = f_blk_pos[rb];
  const int c0 = f_blk_pos[cb];
  const int rsz = f_blk_size[rb];
  const int csz = f_blk_size[cb];
  const double* blk = S_vals + val_offset[bid];

  if (rsz == 12 && csz == 12) {
#pragma unroll
    for (int i = lane; i < 144; i += 32)
      sh_B[w][i] = blk[i];
    if (lane < 12)
      sh_xr[w][lane] = x[r0 + lane];
    if (lane >= 16 && lane < 28)
      sh_xc[w][lane - 16] = x[c0 + (lane - 16)];
    __syncwarp();

    if (lane < 12) {
      double acc = 0.0;
#pragma unroll
      for (int c = 0; c < 12; ++c)
        acc += sh_B[w][lane * 12 + c] * sh_xc[w][c];
      atomicAdd(&y[r0 + lane], acc);
    } else if (rb != cb && lane >= 16 && lane < 28) {
      const int c = lane - 16;
      double acc = 0.0;
#pragma unroll
      for (int r = 0; r < 12; ++r)
        acc += sh_B[w][r * 12 + c] * sh_xr[w][r];
      atomicAdd(&y[c0 + c], acc);
    }
    return;
  }

  if (rsz == 6 && csz == 6) {
    sh_B[w][lane] = blk[lane];
    if (lane < 4)
      sh_B[w][32 + lane] = blk[32 + lane];
    if (lane < 6)
      sh_xr[w][lane] = x[r0 + lane];
    if (lane >= 16 && lane < 22)
      sh_xc[w][lane - 16] = x[c0 + (lane - 16)];
    __syncwarp();

    if (lane < 6) {
      double acc = 0.0;
#pragma unroll
      for (int c = 0; c < 6; ++c)
        acc += sh_B[w][lane * 6 + c] * sh_xc[w][c];
      atomicAdd(&y[r0 + lane], acc);
    } else if (rb != cb && lane >= 16 && lane < 22) {
      const int c = lane - 16;
      double acc = 0.0;
#pragma unroll
      for (int r = 0; r < 6; ++r)
        acc += sh_B[w][r * 6 + c] * sh_xr[w][r];
      atomicAdd(&y[c0 + c], acc);
    }
    return;
  }

  // Generic path for mixed block sizes (all block sizes in gpu_ba are <= 12).
  const int n = rsz * csz;
  for (int i = lane; i < n; i += 32)
    sh_B[w][i] = blk[i];
  if (lane < rsz)
    sh_xr[w][lane] = x[r0 + lane];
  if (lane >= 16 && lane < 16 + csz)
    sh_xc[w][lane - 16] = x[c0 + (lane - 16)];
  __syncwarp();

  if (lane < rsz) {
    double acc = 0.0;
    for (int c = 0; c < csz; ++c)
      acc += sh_B[w][lane * csz + c] * sh_xc[w][c];
    atomicAdd(&y[r0 + lane], acc);
  } else if (rb != cb && lane >= 16 && lane < 16 + csz) {
    const int c = lane - 16;
    double acc = 0.0;
    for (int r = 0; r < rsz; ++r)
      acc += sh_B[w][r * csz + c] * sh_xr[w][r];
    atomicAdd(&y[c0 + c], acc);
  }
}

__global__ void UnpackUpperBlockCsrToColMajorUpperKernel(
    int num_upper_blocks, int N, const int* block_rb, const int* col_blk,
    const int64_t* val_offset, const int* f_blk_pos, const int* f_blk_size, const double* S_vals,
    double* dense_upper) {
  const int bid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (bid >= num_upper_blocks)
    return;
  const int rb = block_rb[bid];
  const int cb = col_blk[bid];
  const int r0 = f_blk_pos[rb];
  const int c0 = f_blk_pos[cb];
  const int rsz = f_blk_size[rb];
  const int csz = f_blk_size[cb];
  const int n = rsz * csz;
  const double* blk = S_vals + val_offset[bid];
  for (int i = lane; i < n; i += 32) {
    const int r = i / csz;
    const int c = i % csz;
    const int gr = r0 + r;
    const int gc = c0 + c;
    if (gr <= gc)
      dense_upper[size_t(gc) * size_t(N) + size_t(gr)] = blk[i];
  }
}

__global__ void NegateVectorKernel(int n, const double* src, double* dst1, double* dst2) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    const double v = -src[idx];
    dst1[idx] = v;
    if (dst2)
      dst2[idx] = v;
  }
}

__global__ void GatherBcjBlocksKernel(int num_gather, const int64_t* s_offsets,
                                      const int* dst_offsets, const int* lengths,
                                      const double* S_vals, double* gather_buf) {
  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (gid >= num_gather)
    return;
  const int64_t s_off = s_offsets[gid];
  const int d_off = dst_offsets[gid];
  const int len = lengths[gid];
  for (int i = lane; i < len; i += 32)
    gather_buf[d_off + i] = S_vals[s_off + i];
}

struct CgDeviceScalars {
  double one;
  double zero;
  double rho;
  double last_rho;
  double beta;
  double pq;
  double alpha;
  double accum_q;
  double accum_r;
  double Q_prev;
  double norm_b;
  double norm_r_prev;
  double q_tol;
  double eff_rtol;
  int stop_flag;  // 0=run, 1=r_tol, 2=q_tol, 3=breakdown_ok, 4=breakdown_fail, 5=nonfinite
  int stop_iter;
};

struct CgPinnedStatus {
  int stop_flag = 0;
  int stop_iter = 0;
};

static_assert(std::is_standard_layout_v<CgDeviceScalars> &&
                  std::is_standard_layout_v<CgPinnedStatus> &&
                  sizeof(CgPinnedStatus) == 2 * sizeof(int) &&
                  offsetof(CgDeviceScalars, stop_iter) - offsetof(CgDeviceScalars, stop_flag) ==
                      sizeof(int) &&
                  offsetof(CgPinnedStatus, stop_flag) == 0 &&
                  offsetof(CgPinnedStatus, stop_iter) == sizeof(int),
              "CgDeviceScalars::{stop_flag, stop_iter} must stay contiguous with CgPinnedStatus");

struct CublasPointerModeGuard {
  cublasHandle_t handle = nullptr;
  cublasPointerMode_t prev = CUBLAS_POINTER_MODE_HOST;

  CublasPointerModeGuard(cublasHandle_t h, cublasPointerMode_t next) : handle(h) {
    CheckCublas(cublasGetPointerMode(handle, &prev), "cublasGetPointerMode");
    CheckCublas(cublasSetPointerMode(handle, next), "cublasSetPointerMode");
  }
  ~CublasPointerModeGuard() {
    if (handle)
      (void)cublasSetPointerMode(handle, prev);
  }
  CublasPointerModeGuard(const CublasPointerModeGuard&) = delete;
  CublasPointerModeGuard& operator=(const CublasPointerModeGuard&) = delete;
};

__global__ void CoarseAccumClusterCentersKernel(int num_f_blocks, const int* block_cluster_id,
                                                const int* f_blk_img_idx,
                                                const GpuBaImageDesc* images,
                                                const double* img_params, int img_stride,
                                                double* cluster_center, int* cluster_count) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int cid = block_cluster_id[b];
  const int img_idx = f_blk_img_idx[b];
  if (cid < 0 || img_idx < 0 || !images[img_idx].pose_var)
    return;
  const double* p = img_params + size_t(img_idx) * size_t(img_stride);
  double R[9];
  QuatToRotMatDev(p, R);
  // C = -R^T t
  const double tx = p[4], ty = p[5], tz = p[6];
  const double cx = -(R[0] * tx + R[3] * ty + R[6] * tz);
  const double cy = -(R[1] * tx + R[4] * ty + R[7] * tz);
  const double cz = -(R[2] * tx + R[5] * ty + R[8] * tz);
  atomicAdd(&cluster_center[cid * 3 + 0], cx);
  atomicAdd(&cluster_center[cid * 3 + 1], cy);
  atomicAdd(&cluster_center[cid * 3 + 2], cz);
  atomicAdd(&cluster_count[cid], 1);
}

__global__ void CoarseBuildZPoseKernel(int num_f_blocks, const int* block_cluster_id,
                                       const int* f_blk_img_idx, const GpuBaImageDesc* images,
                                       const int* f_blk_pos, const double* img_params,
                                       int img_stride, const double* s_f,
                                       const double* cluster_center, const int* cluster_count,
                                       double* Z_pose, double* col_norm2) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int cid = block_cluster_id[b];
  const int img_idx = f_blk_img_idx[b];
  double* Z = Z_pose + size_t(b) * 36;
  if (cid < 0 || img_idx < 0 || !images[img_idx].pose_var) {
    for (int i = 0; i < 36; ++i)
      Z[i] = 0.0;
    return;
  }
  const int cnt = max(1, cluster_count[cid]);
  const double ckx = cluster_center[cid * 3 + 0] / double(cnt);
  const double cky = cluster_center[cid * 3 + 1] / double(cnt);
  const double ckz = cluster_center[cid * 3 + 2] / double(cnt);
  const double* p = img_params + size_t(img_idx) * size_t(img_stride);
  double R[9];
  QuatToRotMatDev(p, R);
  const int pos = f_blk_pos[b];
  double inv_sf[6];
  for (int r = 0; r < 6; ++r)
    inv_sf[r] = 1.0 / fmax(s_f[pos + r], 1e-18);

  // Z_b (6x6 row-major) maps world (delta_theta, delta_c) about C_k to scaled tangent dz:
  //   dq = 0.5 * R * delta_theta / s_f[0..2]
  //   dt = R * (delta_c + C_k x delta_theta) / s_f[3..5]
  // Skew(C_k) = [0, -ckz, cky; ckz, 0, -ckx; -cky, ckx, 0]
  const double Sk[9] = {0.0, -ckz, cky, ckz, 0.0, -ckx, -cky, ckx, 0.0};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      Z[r * 6 + c] = 0.5 * R[r * 3 + c] * inv_sf[r];
      Z[r * 6 + (3 + c)] = 0.0;
      const double rs = R[r * 3 + 0] * Sk[0 * 3 + c] + R[r * 3 + 1] * Sk[1 * 3 + c] +
                        R[r * 3 + 2] * Sk[2 * 3 + c];
      Z[(3 + r) * 6 + c] = rs * inv_sf[3 + r];
      Z[(3 + r) * 6 + (3 + c)] = R[r * 3 + c] * inv_sf[3 + r];
    }
  }
  for (int c = 0; c < 6; ++c) {
    double n2 = 0.0;
    for (int r = 0; r < 6; ++r)
      n2 += Z[r * 6 + c] * Z[r * 6 + c];
    atomicAdd(&col_norm2[cid * 6 + c], n2);
  }
}

__global__ void CoarseNormalizeZPoseKernel(int num_f_blocks, const int* block_cluster_id,
                                           const int* f_blk_img_idx, const GpuBaImageDesc* images,
                                           const double* col_norm2, double* Z_pose) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int cid = block_cluster_id[b];
  const int img_idx = f_blk_img_idx[b];
  if (cid < 0 || img_idx < 0 || !images[img_idx].pose_var)
    return;
  double* Z = Z_pose + size_t(b) * 36;
  double inv_n[6];
  for (int c = 0; c < 6; ++c) {
    const double n2 = col_norm2[cid * 6 + c];
    inv_n[c] = (n2 > 1e-30) ? (1.0 / sqrt(n2)) : 0.0;
  }
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c)
      Z[r * 6 + c] *= inv_n[c];
}

__global__ void CoarseAssembleMatrixKernel(int num_upper_blocks, int D, int num_clusters,
                                           const int* block_rb, const int* col_blk,
                                           const int64_t* val_offset, const int* f_blk_size,
                                           const int* block_cluster_id,
                                           const int* block_global_off, const double* Z_pose,
                                           const double* S_vals, double* S_coarse) {
  const int bid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (bid >= num_upper_blocks)
    return;
  const int rb = block_rb[bid];
  const int cb = col_blk[bid];
  const int cr_id = block_cluster_id[rb];
  const int cc_id = block_cluster_id[cb];
  const int gr_off = block_global_off[rb];
  const int gc_off = block_global_off[cb];
  const int cr_base = (cr_id >= 0) ? (cr_id * 6) : ((gr_off >= 0) ? (num_clusters * 6 + gr_off) : -1);
  const int cc_base = (cc_id >= 0) ? (cc_id * 6) : ((gc_off >= 0) ? (num_clusters * 6 + gc_off) : -1);
  if (cr_base < 0 || cc_base < 0)
    return;

  const int rsz = f_blk_size[rb];
  const int csz = f_blk_size[cb];
  const int cr_dim = (cr_id >= 0) ? 6 : rsz;
  const int cc_dim = (cc_id >= 0) ? 6 : csz;
  const double* S_blk = S_vals + val_offset[bid];
  const double* Zr = (cr_id >= 0) ? (Z_pose + size_t(rb) * 36) : nullptr;
  const double* Zc = (cc_id >= 0) ? (Z_pose + size_t(cb) * 36) : nullptr;

  // Fast path: 1 warp computes up to 12x12 = 144 entries of T = Zr^T S_blk Zc.
  const int total = cr_dim * cc_dim;
  for (int idx = lane; idx < total; idx += 32) {
    const int i = idx / cc_dim;
    const int j = idx % cc_dim;
    double val = 0.0;
    if (Zr && Zc) {
      for (int p = 0; p < 6; ++p) {
        const double zp = Zr[p * 6 + i];
        double row_sum = 0.0;
        for (int q = 0; q < 6; ++q)
          row_sum += S_blk[p * csz + q] * Zc[q * 6 + j];
        val += zp * row_sum;
      }
    } else if (Zr && !Zc) {
      for (int p = 0; p < 6; ++p)
        val += Zr[p * 6 + i] * S_blk[p * csz + j];
    } else if (!Zr && Zc) {
      for (int q = 0; q < 6; ++q)
        val += S_blk[i * csz + q] * Zc[q * 6 + j];
    } else {
      val = S_blk[i * csz + j];
    }
    const int gr = cr_base + i;
    const int gc = cc_base + j;
    if (gr <= gc)
      atomicAdd(&S_coarse[size_t(gc) * size_t(D) + size_t(gr)], val);
    if (rb != cb && gc <= gr)
      atomicAdd(&S_coarse[size_t(gr) * size_t(D) + size_t(gc)], val);
  }
}

__global__ void CoarseRestrictKernel(int num_f_blocks, int num_clusters, const int* f_blk_pos,
                                     const int* f_blk_size, const int* block_cluster_id,
                                     const int* block_global_off, const double* Z_pose,
                                     const double* r_vec, double* rhs) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int cid = block_cluster_id[b];
  const int goff = block_global_off[b];
  const int pos = f_blk_pos[b];
  if (cid >= 0) {
    const double* Z = Z_pose + size_t(b) * 36;
    double* dst = rhs + cid * 6;
    for (int c = 0; c < 6; ++c) {
      double acc = 0.0;
      for (int r = 0; r < 6; ++r)
        acc += Z[r * 6 + c] * r_vec[pos + r];
      atomicAdd(&dst[c], acc);
    }
  } else if (goff >= 0) {
    const int sz = f_blk_size[b];
    double* dst = rhs + num_clusters * 6 + goff;
    for (int r = 0; r < sz; ++r)
      dst[r] = r_vec[pos + r];
  }
}

__global__ void CoarseProlongKernel(int num_f_blocks, int num_clusters, const int* f_blk_pos,
                                    const int* f_blk_size, const int* block_cluster_id,
                                    const int* block_global_off, const double* Z_pose,
                                    const double* u, double* z_vec) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= num_f_blocks)
    return;
  const int cid = block_cluster_id[b];
  const int goff = block_global_off[b];
  const int pos = f_blk_pos[b];
  if (cid >= 0) {
    const double* Z = Z_pose + size_t(b) * 36;
    const double* src = u + cid * 6;
    for (int r = 0; r < 6; ++r) {
      double acc = 0.0;
      for (int c = 0; c < 6; ++c)
        acc += Z[r * 6 + c] * src[c];
      z_vec[pos + r] += acc;
    }
  } else if (goff >= 0) {
    const int sz = f_blk_size[b];
    const double* src = u + num_clusters * 6 + goff;
    for (int r = 0; r < sz; ++r)
      z_vec[pos + r] += src[r];
  }
}

__global__ void CgInitScalarsKernel(CgDeviceScalars* s, double norm_b, double q_tol,
                                    double eff_rtol) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  s->one = 1.0;
  s->zero = 0.0;
  s->rho = 0.0;
  s->last_rho = 0.0;
  s->beta = 0.0;
  s->pq = 0.0;
  s->alpha = 0.0;
  s->accum_q = 0.0;
  s->accum_r = 0.0;
  s->Q_prev = 0.0;
  s->norm_b = norm_b;
  s->norm_r_prev = norm_b;
  s->q_tol = q_tol;
  s->eff_rtol = eff_rtol;
  s->stop_flag = 0;
  s->stop_iter = 0;
}

__global__ void CgInjectFaultKernel(CgDeviceScalars* s, int kind) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  if (kind == 1)
    s->pq = 0.0;
  else if (kind == 2)
    s->rho = -1.0;
  else if (kind == 3)
    s->rho = __longlong_as_double(0x7ff8000000000000LL);
}

__global__ void CgComputeBetaKernel(CgDeviceScalars* s, int iter) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  if (s->stop_flag != 0) {
    s->beta = 0.0;
    return;
  }
  const double rho = s->rho;
  if (!isfinite(rho) || rho <= 0.0 || (iter > 1 && !(s->last_rho > 0.0))) {
    s->stop_flag =
        (iter > 1 && isfinite(s->norm_r_prev) && s->norm_r_prev <= 1e-12 * s->norm_b) ? 3 : 4;
    s->stop_iter = iter;
    s->beta = 0.0;
    return;
  }
  s->beta = (iter == 1) ? 0.0 : (rho / s->last_rho);
  if (!isfinite(s->beta)) {
    s->stop_flag = 5;
    s->stop_iter = iter;
    s->beta = 0.0;
    return;
  }
  s->last_rho = rho;
}

__global__ void CgComputeAlphaKernel(CgDeviceScalars* s, int iter) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  if (s->stop_flag != 0) {
    s->alpha = 0.0;
    return;
  }
  const double pq = s->pq;
  if (!isfinite(pq) || pq <= 0.0) {
    s->stop_flag =
        (iter > 1 && isfinite(s->norm_r_prev) && s->norm_r_prev <= 1e-12 * s->norm_b) ? 3 : 4;
    s->stop_iter = iter;
    s->alpha = 0.0;
    return;
  }
  const double alpha = s->rho / pq;
  if (!isfinite(alpha)) {
    s->stop_flag = 5;
    s->stop_iter = iter;
    s->alpha = 0.0;
    return;
  }
  s->alpha = alpha;
  s->accum_q = 0.0;
  s->accum_r = 0.0;
}

__global__ void UpdateCgDirectionKernel(int n, const double* z, const CgDeviceScalars* s,
                                        int is_first_iter, double* p) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  // Force p to exact zero when stopped so residual-reset cublasDaxpy (0.0 * p) can never inject NaN.
  if (s->stop_flag != 0) {
    p[idx] = 0.0;
    return;
  }
  p[idx] = is_first_iter ? z[idx] : (z[idx] + s->beta * p[idx]);
}

__global__ void UpdateCgXAndRKernel(int n, const CgDeviceScalars* s, const double* p,
                                    const double* q, double* x, double* r) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n || s->stop_flag != 0)
    return;
  const double alpha = s->alpha;
  x[idx] += alpha * p[idx];
  r[idx] -= alpha * q[idx];
}

__global__ void ComputeResidualResetKernel(int n, const CgDeviceScalars* s, const double* b,
                                           const double* s_x, double* r) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n || s->stop_flag != 0)
    return;
  r[idx] = b[idx] - s_x[idx];
}

__global__ void ComputeCgQuadAndNormKernel(int n, const CgDeviceScalars* s, const double* x,
                                           const double* b, const double* r,
                                           double* out_q, double* out_r) {
  if (s->stop_flag != 0)
    return;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  double qv = 0.0;
  double rv = 0.0;
  if (idx < n) {
    const double ri = r[idx];
    qv = x[idx] * (b[idx] + ri);
    rv = ri * ri;
  }
  qv = WarpReduceSum(qv);
  rv = WarpReduceSum(rv);
  __shared__ double sh_q[8];
  __shared__ double sh_r[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sh_q[w] = qv;
    sh_r[w] = rv;
  }
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double sq = (lane < n_warps) ? sh_q[lane] : 0.0;
    double sr = (lane < n_warps) ? sh_r[lane] : 0.0;
    sq = WarpReduceSum(sq);
    sr = WarpReduceSum(sr);
    if (lane == 0) {
      atomicAdd(out_q, sq);
      atomicAdd(out_r, sr);
    }
  }
}

__global__ void CgEvaluateConvergenceKernel(CgDeviceScalars* s, int iter) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || s->stop_flag != 0)
    return;
  const double Q_k = -0.5 * s->accum_q;
  const double norm_r = sqrt(fmax(0.0, s->accum_r));
  if (!isfinite(Q_k) || !isfinite(norm_r)) {
    s->stop_flag = 5;
    s->stop_iter = iter;
    return;
  }
  s->norm_r_prev = norm_r;
  if (s->q_tol > 0.0 && iter > 1 && Q_k < 0.0 && Q_k < s->Q_prev) {
    const double zeta = double(iter) * (Q_k - s->Q_prev) / Q_k;
    if (zeta <= s->q_tol) {
      s->stop_flag = 2;
      s->stop_iter = iter;
      return;
    }
  }
  s->Q_prev = Q_k;
  if (norm_r <= s->eff_rtol * s->norm_b) {
    s->stop_flag = 1;
    s->stop_iter = iter;
  }
}

// Recomputes E^T F dz across observations (zero stored J) into d_etf_dz[3 * num_tracks].
__global__ void ObsBackSubAccumKernel(bool shutter, const GpuBaObs* obs, const int* obs_track_id,
                                      int num_obs, const GpuBaTrackMeta* tracks,
                                      const double* points, const double* img_params,
                                      const GpuBaImageDesc* images, const double* cam_params,
                                      GpuBaCamDesc cam0, GpuBaCamDesc cam1, const double* s_pt,
                                      const double* s_f, const double* dz, double* etf_dz,
                                      int* eval_failed) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_obs)
    return;
  const int tid = obs_track_id[idx];
  if (tracks[tid].is_fixed)
    return;
  const GpuBaObs o = obs[idx];
  const GpuBaImageDesc img_desc = images[o.img_idx];
  const GpuBaCamDesc cam_desc = (img_desc.cam_id == 0) ? cam0 : cam1;
  if (img_desc.f_blk < 0 && cam_desc.f_blk < 0)
    return;

  const int img_stride = shutter ? 13 : 7;
  const int cam_stride = shutter ? 9 : 8;
  const double pt[3] = {points[tid * 3 + 0], points[tid * 3 + 1], points[tid * 3 + 2]};
  const double sp[3] = {s_pt[tid * 3 + 0], s_pt[tid * 3 + 1], s_pt[tid * 3 + 2]};

  ObsEvalResult ev;
  EvaluateObservationScaledDev(shutter, o, pt, img_params + size_t(o.img_idx) * img_stride,
                               img_desc, cam_params + size_t(img_desc.cam_id) * cam_stride,
                               cam_desc, sp, s_f, true, ev);
  if (!ev.ok) {
    atomicExch(eval_failed, 1);
    return;
  }

  double fdz0 = 0.0, fdz1 = 0.0, fdz_d = 0.0;
  if (img_desc.f_blk >= 0 && img_desc.tangent_dim > 0) {
    const int d = img_desc.tangent_dim;
    const double* dz_i = dz + img_desc.tangent_pos;
    for (int c = 0; c < d; ++c) {
      const double v = dz_i[c];
      fdz0 += ev.J_img[c] * v;
      fdz1 += ev.J_img[d + c] * v;
      if (ev.depth_active && img_desc.pose_var && c < 6)
        fdz_d += ev.J_img_d[c] * v;
    }
  }
  if (cam_desc.f_blk >= 0 && cam_desc.tangent_dim > 0) {
    const int d = cam_desc.tangent_dim;
    const double* dz_c = dz + cam_desc.tangent_pos;
    for (int c = 0; c < d; ++c) {
      const double v = dz_c[c];
      fdz0 += ev.J_cam[c] * v;
      fdz1 += ev.J_cam[d + c] * v;
    }
  }

  for (int p = 0; p < 3; ++p) {
    double acc = ev.w * (ev.J_pt[p] * fdz0 + ev.J_pt[3 + p] * fdz1);
    if (ev.depth_active)
      acc += ev.J_pt_d[p] * fdz_d;
    atomicAdd(&etf_dz[tid * 3 + p], acc);
  }
}

__global__ void SolvePointDyAndAccumDmKernel(int num_tracks, double inv_radius,
                                             const GpuBaTrackMeta* tracks, const double* inv_ED,
                                             const double* g_y, const double* etf_dz,
                                             const double* diag_EtE, double* dy_out,
                                             double* dm_and_gdot_accum) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  double local_dm = 0.0;
  double local_gdot = 0.0;
  if (tid < num_tracks) {
    if (tracks[tid].is_fixed) {
      dy_out[tid * 3 + 0] = 0.0;
      dy_out[tid * 3 + 1] = 0.0;
      dy_out[tid * 3 + 2] = 0.0;
    } else {
      const double g0 = g_y[tid * 3 + 0];
      const double g1 = g_y[tid * 3 + 1];
      const double g2 = g_y[tid * 3 + 2];
      const double r0 = g0 + etf_dz[tid * 3 + 0];
      const double r1 = g1 + etf_dz[tid * 3 + 1];
      const double r2 = g2 + etf_dz[tid * 3 + 2];
      const double i00 = inv_ED[tid * 6 + 0];
      const double i01 = inv_ED[tid * 6 + 1];
      const double i02 = inv_ED[tid * 6 + 2];
      const double i11 = inv_ED[tid * 6 + 3];
      const double i12 = inv_ED[tid * 6 + 4];
      const double i22 = inv_ED[tid * 6 + 5];
      const double d0 = -(i00 * r0 + i01 * r1 + i02 * r2);
      const double d1 = -(i01 * r0 + i11 * r1 + i12 * r2);
      const double d2 = -(i02 * r0 + i12 * r1 + i22 * r2);
      dy_out[tid * 3 + 0] = d0;
      dy_out[tid * 3 + 1] = d1;
      dy_out[tid * 3 + 2] = d2;

      const double dy2_0 = diag_EtE[tid * 3 + 0] * inv_radius;
      const double dy2_1 = diag_EtE[tid * 3 + 1] * inv_radius;
      const double dy2_2 = diag_EtE[tid * 3 + 2] * inv_radius;
      local_gdot = g0 * d0 + g1 * d1 + g2 * d2;
      local_dm = -local_gdot + dy2_0 * d0 * d0 + dy2_1 * d1 * d1 + dy2_2 * d2 * d2;
    }
  }
  local_dm = WarpReduceSum(local_dm);
  local_gdot = WarpReduceSum(local_gdot);
  __shared__ double sh_dm[8];
  __shared__ double sh_gd[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sh_dm[w] = local_dm;
    sh_gd[w] = local_gdot;
  }
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double s = (lane < n_warps) ? sh_dm[lane] : 0.0;
    double sg = (lane < n_warps) ? sh_gd[lane] : 0.0;
    s = WarpReduceSum(s);
    sg = WarpReduceSum(sg);
    if (lane == 0) {
      if (s != 0.0)
        atomicAdd(&dm_and_gdot_accum[0], s);
      if (sg != 0.0)
        atomicAdd(&dm_and_gdot_accum[1], sg);
    }
  }
}

__global__ void UpdateCandidatePointsKernel(int num_tracks, double alpha,
                                            const GpuBaTrackMeta* tracks, const double* points,
                                            const double* s_pt, const double* dy,
                                            double* cand_points) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_tracks)
    return;
  if (tracks[tid].is_fixed) {
    cand_points[tid * 3 + 0] = points[tid * 3 + 0];
    cand_points[tid * 3 + 1] = points[tid * 3 + 1];
    cand_points[tid * 3 + 2] = points[tid * 3 + 2];
  } else {
    cand_points[tid * 3 + 0] = points[tid * 3 + 0] + alpha * s_pt[tid * 3 + 0] * dy[tid * 3 + 0];
    cand_points[tid * 3 + 1] = points[tid * 3 + 1] + alpha * s_pt[tid * 3 + 1] * dy[tid * 3 + 1];
    cand_points[tid * 3 + 2] = points[tid * 3 + 2] + alpha * s_pt[tid * 3 + 2] * dy[tid * 3 + 2];
  }
}

__global__ void EvalObsCostOnlyKernel(bool shutter, const GpuBaObs* obs, const int* obs_track_id,
                                      int num_obs, const double* points, const double* img_params,
                                      const GpuBaImageDesc* images, const double* cam_params,
                                      double* out_cost, int* eval_failed) {
  double local_cost = 0.0;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_obs) {
    const GpuBaObs o = obs[idx];
    const int tid = obs_track_id[idx];
    const GpuBaImageDesc img_desc = images[o.img_idx];
    const int img_stride = shutter ? 13 : 7;
    const int cam_stride = shutter ? 9 : 8;
    const double* pose = img_params + size_t(o.img_idx) * img_stride;
    const double* cam = cam_params + size_t(img_desc.cam_id) * cam_stride;

    double R[9];
    QuatToRotMatDev(pose, R);
    const double px3 = points[tid * 3 + 0];
    const double py3 = points[tid * 3 + 1];
    const double pz3 = points[tid * 3 + 2];
    const double rx = R[0] * px3 + R[1] * py3 + R[2] * pz3;
    const double ry = R[3] * px3 + R[4] * py3 + R[5] * pz3;
    const double rz = R[6] * px3 + R[7] * py3 + R[8] * pz3;
    const double base_z = rz + pose[6];
    if (base_z <= 1e-6) {
      atomicExch(eval_failed, 1);
    } else {
      double vx = rx + pose[4];
      double vy = ry + pose[5];
      double vz = base_z;
      if (shutter) {
        const double readout = cam[8];
        const double bx = vx - o.s * readout * pose[10];
        const double by = vy - o.s * readout * pose[11];
        const double bz = vz - o.s * readout * pose[12];
        double Rrs[9], dummy[9];
        RodriguesAndLeftJacDev(o.s * pose[7], o.s * pose[8], o.s * pose[9], Rrs, dummy, false);
        vx = Rrs[0] * bx + Rrs[1] * by + Rrs[2] * bz;
        vy = Rrs[3] * bx + Rrs[4] * by + Rrs[5] * bz;
        vz = Rrs[6] * bx + Rrs[7] * by + Rrs[8] * bz;
      }
      if (vz <= 1e-6) {
        atomicExch(eval_failed, 1);
      } else {
        double ux, uy;
        double dv[6], dcam[16];
        ProjectAndJacobiansDev(cam, vx, vy, vz, ux, uy, dv, dcam, false, false);
        const double ex = ux - o.px;
        const double ey = uy - o.py;
        const double sq = ex * ex + ey * ey;
        constexpr double a = 2.0;
        local_cost = 0.5 * ((sq <= a * a) ? sq : (2.0 * a * sqrt(sq) - a * a));
        if (o.depth_gain > 0.0 && base_z < o.depth_min) {
          const double rd = o.depth_gain * (o.depth_min - base_z);
          local_cost += 0.5 * rd * rd;
        }
      }
    }
  }
  local_cost = WarpReduceSum(local_cost);
  __shared__ double sh_c[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0)
    sh_c[w] = local_cost;
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double s = (lane < n_warps) ? sh_c[lane] : 0.0;
    s = WarpReduceSum(s);
    if (lane == 0 && s != 0.0)
      atomicAdd(out_cost, s);
  }
}

__global__ void EvalPlaneCostOnlyKernel(const GpuBaPlane* planes, const int* plane_track_id,
                                        int num_planes, const double* points, double a2,
                                        double* out_cost) {
  double local_cost = 0.0;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_planes) {
    const GpuBaPlane pl = planes[idx];
    const int tid = plane_track_id[idx];
    const double rp = pl.ux * (points[tid * 3 + 0] - pl.cx) +
                      pl.uy * (points[tid * 3 + 1] - pl.cy) +
                      pl.uz * (points[tid * 3 + 2] - pl.cz);
    local_cost = 0.5 * pl.weight * a2 * log(1.0 + (rp * rp) / a2);
  }
  local_cost = WarpReduceSum(local_cost);
  __shared__ double sh_c[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0)
    sh_c[w] = local_cost;
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double s = (lane < n_warps) ? sh_c[lane] : 0.0;
    s = WarpReduceSum(s);
    if (lane == 0 && s != 0.0)
      atomicAdd(out_cost, s);
  }
}

__device__ __forceinline__ double WarpReduceMax(double v) {
  for (int offset = 16; offset > 0; offset >>= 1)
    v = fmax(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
  return v;
}

__global__ void ComputePtGradInfKernel(int num_tracks, bool from_scaled_gy,
                                       const GpuBaTrackMeta* tracks, const double* g_y,
                                       const double* s_pt, double* block_max) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  double v = 0.0;
  if (tid < num_tracks && !tracks[tid].is_fixed) {
    for (int a = 0; a < 3; ++a) {
      double g = fabs(g_y[tid * 3 + a]);
      if (from_scaled_gy)
        g /= s_pt[tid * 3 + a];
      v = fmax(v, g);
    }
  }
  v = WarpReduceMax(v);
  __shared__ double sh_m[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0)
    sh_m[w] = v;
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double m = (lane < n_warps) ? sh_m[lane] : 0.0;
    m = WarpReduceMax(m);
    if (lane == 0)
      block_max[blockIdx.x] = m;
  }
}

__global__ void AccumSchurDmKernel(int n, double inv_radius, const double* g_z, const double* g_red,
                                   const double* dz, const double* s_dz,
                                   const double* diag_FtF_saved, double* dm_accum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double local_dm = 0.0;
  if (i < n) {
    const double dzi = dz[i];
    const double dz2 = diag_FtF_saved[i] * inv_radius;
    local_dm = -(g_z[i] + g_red[i]) * dzi - dzi * s_dz[i] + dz2 * dzi * dzi;
  }
  local_dm = WarpReduceSum(local_dm);
  __shared__ double sh_dm[8];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0)
    sh_dm[w] = local_dm;
  __syncthreads();
  if (w == 0) {
    const int n_warps = blockDim.x >> 5;
    double s = (lane < n_warps) ? sh_dm[lane] : 0.0;
    s = WarpReduceSum(s);
    if (lane == 0 && s != 0.0)
      atomicAdd(dm_accum, s);
  }
}

__global__ void PerturbDiag0Kernel(const int64_t* diag_s_offsets, double delta, double* S_vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    S_vals[diag_s_offsets[0]] += delta;
}

}  // namespace

struct GpuBaCudaState {
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cusolverDnHandle_t cusolver = nullptr;
  cusparseHandle_t cusparse = nullptr;

  bool shutter = false;
  int num_tracks = 0;
  int bucket_offsets[3] = {0, 0, 0};
  int bucket_counts[3] = {0, 0, 0};
  int num_obs = 0;
  int num_planes = 0;
  int num_images = 0;
  int num_f_blocks = 0;
  int total_f_tangent_dim = 0;
  double plane_a2 = 1.0;
  GpuBaCamDesc cameras[2]{};

  int num_upper_blocks = 0;
  int64_t s_nnz_upper = 0;
  int64_t cam_s_off[3] = {-1, -1, -1};

  // Host copies of S_upper structure for fast O(1) prior mapping and BCJ setup
  std::vector<int> h_row_ptr;
  std::vector<int> h_col_blk;
  std::vector<int64_t> h_val_offset;

  // Static device data
  CudaArray<GpuBaTrackMeta> d_tracks;
  CudaArray<GpuBaObs> d_obs;
  CudaArray<int> d_obs_track_id;
  CudaArray<GpuBaPlane> d_planes;
  CudaArray<int> d_plane_track_id;
  CudaArray<GpuBaImageDesc> d_images;
  CudaArray<int> d_f_blk_pos;
  CudaArray<int> d_f_blk_size;
  CudaArray<int> d_bucket2_scratch_offsets;
  CudaArray<double> d_bucket2_ef;

  // Dynamic state (current & candidate for O(1) swap on accept)
  CudaArray<double> d_points;
  CudaArray<double> d_img_params;
  CudaArray<double> d_cam_params;
  CudaArray<double> d_cand_points;
  CudaArray<double> d_cand_img_params;
  CudaArray<double> d_cand_cam_params;
  CudaArray<double> d_pt_grad_block_max;

  // Upper-triangular Block-CSR S_upper
  CudaArray<int> d_row_ptr;
  CudaArray<int> d_block_rb;
  CudaArray<int> d_col_blk;
  CudaArray<int64_t> d_val_offset;
  CudaArray<int64_t> d_diag_s_offsets;
  CudaArray<double> d_S_vals;

  // Elimination / LM buffers
  CudaArray<double> d_inv_ED;
  CudaArray<double> d_g_y;
  CudaArray<double> d_diag_EtE;
  CudaArray<double> d_s_pt;
  CudaArray<double> d_g_z;
  CudaArray<double> d_g_red;
  CudaArray<double> d_diag_FtF;
  CudaArray<double> d_diag_FtF_saved;
  CudaArray<double> d_s_f;
  CudaArray<double> d_obs_cost;
  CudaArray<int> d_eval_failed;

  // Linear solver & BackSubstitute buffers
  CudaArray<double> d_dz;
  CudaArray<double> d_S_dz;
  CudaArray<double> d_dy;
  CudaArray<double> d_etf_dz;
  CudaArray<double> d_dm_accum;
  CudaArray<double> d_block_norms;
  CudaArray<double> d_spmv_x;
  CudaArray<double> d_spmv_y;

  // Path 1: GPU FP64 Dense Cholesky buffers (allocated lazily)
  CudaArray<double> d_dense_S;
  CudaArray<double> d_cusolver_work;
  CudaArray<int> d_dev_info;
  int cusolver_lwork = 0;

  // Path 2: BCJ GPU gather, CSR, border factor V, and PCG vectors (allocated lazily)
  int bcj_num_gather = 0;
  int bcj_total_gather_doubles = 0;
  int bcj_csr_nnz = 0;
  int bcj_global_dim = 0;
  CudaArray<int64_t> d_bcj_gather_s_off;
  CudaArray<int> d_bcj_gather_dst_off;
  CudaArray<int> d_bcj_gather_len;
  CudaArray<double> d_bcj_gather_buf;
  CudaArray<int> d_bcj_csr_rows;
  CudaArray<int> d_bcj_csr_cols;
  CudaArray<double> d_bcj_csr_vals;
  CudaArray<double> d_bcj_V;
  CudaArray<double> d_bcj_tmp_g;
  CudaArray<uint8_t> d_bcj_spmv_buf;
  cusparseSpMatDescr_t bcj_csr_mat = nullptr;
  cusparseDnVecDescr_t bcj_vec_r = nullptr;
  cusparseDnVecDescr_t bcj_vec_z = nullptr;
  CudaArray<double> d_cg_b;
  CudaArray<double> d_cg_r;
  CudaArray<double> d_cg_z;
  CudaArray<double> d_cg_p;
  CudaArray<double> d_cg_q;
  CudaArray<CgDeviceScalars> d_cg_scalars;
  CgPinnedStatus* h_cg_status_pinned = nullptr;

  // Optional 2-level SPD Additive Schwarz coarse space (rigid 6-DOF per cluster + global blocks)
  int coarse_num_clusters = 0;
  int coarse_global_dim = 0;
  int coarse_dim = 0;
  int coarse_lwork = 0;
  bool coarse_ready = false;
  CudaArray<int> d_block_cluster_id;
  CudaArray<int> d_block_global_coarse_off;
  CudaArray<int> d_f_blk_img_idx;
  CudaArray<double> d_cluster_center;
  CudaArray<int> d_cluster_count;
  CudaArray<double> d_coarse_col_norm2;
  CudaArray<double> d_coarse_Z_pose;  // num_f_blocks * 36 (row-major 6x6 per pose block)
  CudaArray<double> d_coarse_S;       // col-major coarse_dim x coarse_dim upper factor U
  CudaArray<double> d_coarse_rhs;
  CudaArray<double> d_coarse_work;
  CudaArray<int> d_coarse_info;

  // Reusable prior scatter buffers
  CudaArray<int64_t> d_prior_s_offsets;
  CudaArray<int> d_prior_r_sizes;
  CudaArray<int> d_prior_c_sizes;
  CudaArray<int> d_prior_val_offsets;
  CudaArray<double> d_prior_vals;
  CudaArray<double> d_prior_grad;
  CudaArray<double> d_prior_diag;

  void DestroyBcjDescriptors() {
    if (bcj_vec_z) {
      cusparseDestroyDnVec(bcj_vec_z);
      bcj_vec_z = nullptr;
    }
    if (bcj_vec_r) {
      cusparseDestroyDnVec(bcj_vec_r);
      bcj_vec_r = nullptr;
    }
    if (bcj_csr_mat) {
      cusparseDestroySpMat(bcj_csr_mat);
      bcj_csr_mat = nullptr;
    }
  }

  void DestroyHandles() noexcept {
    if (stream)
      cudaStreamSynchronize(stream);
    DestroyBcjDescriptors();
    if (cusparse) {
      cusparseDestroy(cusparse);
      cusparse = nullptr;
    }
    if (cusolver) {
      cusolverDnDestroy(cusolver);
      cusolver = nullptr;
    }
    if (cublas) {
      cublasDestroy(cublas);
      cublas = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (h_cg_status_pinned) {
      cudaFreeHost(h_cg_status_pinned);
      h_cg_status_pinned = nullptr;
    }
  }

  GpuBaCudaState() {
    EnsureCudaDeviceOnCurrentThread();
    try {
      CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
      CheckCublas(cublasCreate(&cublas), "cublasCreate");
      CheckCublas(cublasSetStream(cublas, stream), "cublasSetStream");
      CheckCusolver(cusolverDnCreate(&cusolver), "cusolverDnCreate");
      CheckCusolver(cusolverDnSetStream(cusolver, stream), "cusolverDnSetStream");
      CheckCusparse(cusparseCreate(&cusparse), "cusparseCreate");
      CheckCusparse(cusparseSetStream(cusparse, stream), "cusparseSetStream");
    } catch (...) {
      DestroyHandles();
      throw;
    }
  }

  ~GpuBaCudaState() { DestroyHandles(); }
};

bool GpuBaCudaRuntimeReady() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
    return false;
  EnsureCudaDeviceOnCurrentThread();
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, ActiveCudaDevice()) != cudaSuccess)
    return false;
  return prop.major >= 8;
}

GpuBaCudaState* GpuBaCreateState() { return new GpuBaCudaState(); }
void GpuBaDestroyState(GpuBaCudaState* st) { delete st; }

bool GpuBaInitStaticAndBuildUpperCsr(GpuBaCudaState* st, const GpuBaCudaInitDesc& desc,
                                     int* out_num_upper_blocks, int64_t* out_s_nnz_upper) {
  EnsureCudaDeviceOnCurrentThread();
  st->shutter = desc.shutter;
  st->num_tracks = desc.num_tracks;
  for (int i = 0; i < 3; ++i) {
    st->bucket_offsets[i] = desc.bucket_offsets[i];
    st->bucket_counts[i] = desc.bucket_counts[i];
  }
  st->num_obs = desc.num_obs;
  st->num_planes = desc.num_planes;
  st->num_images = desc.num_images;
  st->num_f_blocks = desc.num_f_blocks;
  st->total_f_tangent_dim = desc.total_f_tangent_dim;
  st->plane_a2 = desc.plane_gate_over_sigma * desc.plane_gate_over_sigma;
  st->cameras[0] = desc.cameras[0];
  st->cameras[1] = desc.cameras[1];

  // Build obs -> track_id and plane -> track_id maps on host for O(1) EvalCostGradDiag.
  std::vector<int> obs_tid(size_t(desc.num_obs), 0);
  std::vector<int> plane_tid(size_t(desc.num_planes), 0);
  for (int ti = 0; ti < desc.num_tracks; ++ti) {
    const auto& tr = desc.tracks[ti];
    for (int k = 0; k < tr.obs_count; ++k)
      obs_tid[size_t(tr.obs_begin + k)] = ti;
    for (int k = 0; k < tr.plane_count; ++k)
      plane_tid[size_t(tr.plane_begin + k)] = ti;
  }

  st->d_tracks.Upload(desc.tracks, size_t(desc.num_tracks), st->stream, "d_tracks");
  st->d_obs.Upload(desc.obs, size_t(desc.num_obs), st->stream, "d_obs");
  st->d_obs_track_id.Upload(obs_tid.data(), obs_tid.size(), st->stream, "d_obs_track_id");
  st->d_planes.Upload(desc.planes, size_t(desc.num_planes), st->stream, "d_planes");
  st->d_plane_track_id.Upload(plane_tid.data(), plane_tid.size(), st->stream, "d_plane_track_id");
  st->d_images.Upload(desc.images, size_t(desc.num_images), st->stream, "d_images");
  st->d_f_blk_pos.Upload(desc.f_blk_pos, size_t(desc.num_f_blocks), st->stream, "d_f_blk_pos");
  st->d_f_blk_size.Upload(desc.f_blk_size, size_t(desc.num_f_blocks), st->stream, "d_f_blk_size");
  std::vector<int> f_img_idx(size_t(desc.num_f_blocks), -1);
  for (int i = 0; i < desc.num_images; ++i) {
    const int fb = desc.images[i].f_blk;
    if (fb >= 0 && fb < desc.num_f_blocks)
      f_img_idx[size_t(fb)] = i;
  }
  st->d_f_blk_img_idx.Upload(f_img_idx.data(), f_img_idx.size(), st->stream, "d_f_blk_img_idx");
  if (desc.bucket_counts[2] > 0) {
    st->d_bucket2_scratch_offsets.Upload(desc.bucket2_scratch_offsets,
                                         size_t(desc.bucket_counts[2]), st->stream,
                                         "d_bucket2_scratch_offsets");
    st->d_bucket2_ef.Alloc(size_t(desc.bucket2_obs_total) * 36, "d_bucket2_ef");
  }

  const int img_stride = desc.shutter ? 13 : 7;
  const int cam_stride = desc.shutter ? 9 : 8;
  st->d_points.Upload(desc.init_points, size_t(desc.num_tracks) * 3, st->stream, "d_points");
  st->d_img_params.Upload(desc.init_img_params, size_t(desc.num_images) * size_t(img_stride),
                          st->stream, "d_img_params");
  st->d_cam_params.Upload(desc.init_cam_params, size_t(2 * cam_stride), st->stream, "d_cam_params");
  st->d_cand_points.Alloc(size_t(desc.num_tracks) * 3, "d_cand_points");
  st->d_cand_img_params.Alloc(size_t(desc.num_images) * size_t(img_stride), "d_cand_img_params");
  st->d_cand_cam_params.Alloc(size_t(2 * cam_stride), "d_cand_cam_params");

  // Build upper-triangular adjacency bitset on GPU.
  const int words_per_row = (desc.num_f_blocks + 31) / 32;
  CudaArray<uint32_t> d_bitset;
  d_bitset.Alloc(size_t(desc.num_f_blocks) * size_t(words_per_row), "d_bitset");
  d_bitset.Zero(st->stream, "d_bitset zero");

  CudaArray<int> d_pr_rb, d_pr_cb;
  d_pr_rb.Upload(desc.prior_pairs_rb, size_t(desc.num_prior_pairs), st->stream, "d_pr_rb");
  d_pr_cb.Upload(desc.prior_pairs_cb, size_t(desc.num_prior_pairs), st->stream, "d_pr_cb");

  const int n_dp = std::max(desc.num_f_blocks, desc.num_prior_pairs);
  if (n_dp > 0) {
    MarkDiagAndPriorBitsetKernel<<<(n_dp + 255) / 256, 256, 0, st->stream>>>(
        d_bitset.ptr, desc.num_f_blocks, words_per_row, d_pr_rb.ptr, d_pr_cb.ptr,
        desc.num_prior_pairs);
    CheckCuda(cudaGetLastError(), "MarkDiagAndPriorBitsetKernel");
  }
  if (desc.num_tracks > 0) {
    MarkTrackBitsetKernel<<<(desc.num_tracks + 255) / 256, 256, 0, st->stream>>>(
        d_bitset.ptr, words_per_row, st->d_tracks.ptr, desc.num_tracks, st->d_obs.ptr,
        st->d_images.ptr, desc.cameras[0].f_blk, desc.cameras[1].f_blk);
    CheckCuda(cudaGetLastError(), "MarkTrackBitsetKernel");
  }

  std::vector<uint32_t> h_bitset(size_t(desc.num_f_blocks) * size_t(words_per_row));
  CheckCuda(cudaMemcpyAsync(h_bitset.data(), d_bitset.ptr, h_bitset.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, st->stream),
            "bitset D2H");
  CheckCuda(cudaStreamSynchronize(st->stream), "bitset sync");
  d_bitset.Free();

  // Extract sorted upper-triangular Block-CSR on host (< 2 ms for 4,311 blocks).
  st->h_row_ptr.assign(size_t(desc.num_f_blocks + 1), 0);
  int total_blocks = 0;
  for (int rb = 0; rb < desc.num_f_blocks; ++rb) {
    const uint32_t* row_w = h_bitset.data() + size_t(rb) * size_t(words_per_row);
    int cnt = 0;
    for (int w = (rb >> 5); w < words_per_row; ++w) {
      uint32_t bits = row_w[w];
      if (w == (rb >> 5))
        bits &= (~0u << (rb & 31));
      while (bits) {
        bits &= (bits - 1);
        ++cnt;
      }
    }
    st->h_row_ptr[size_t(rb)] = total_blocks;
    total_blocks += cnt;
  }
  st->h_row_ptr[size_t(desc.num_f_blocks)] = total_blocks;
  st->h_col_blk.resize(size_t(total_blocks));
  st->h_val_offset.resize(size_t(total_blocks));
  std::vector<int> h_block_rb(size_t(total_blocks), 0);
  std::vector<int64_t> h_diag_s_offsets(size_t(desc.num_f_blocks), -1);

  int64_t scalar_nnz = 0;
  int dst = 0;
  for (int rb = 0; rb < desc.num_f_blocks; ++rb) {
    const uint32_t* row_w = h_bitset.data() + size_t(rb) * size_t(words_per_row);
    const int rsz = desc.f_blk_size[rb];
    for (int w = (rb >> 5); w < words_per_row; ++w) {
      uint32_t bits = row_w[w];
      if (w == (rb >> 5))
        bits &= (~0u << (rb & 31));
      while (bits) {
        unsigned long bit_idx = 0;
#ifdef _MSC_VER
        _BitScanForward(&bit_idx, bits);
#else
        bit_idx = static_cast<unsigned long>(__builtin_ctz(bits));
#endif
        const int cb = (w << 5) + int(bit_idx);
        if (cb < desc.num_f_blocks) {
          h_block_rb[size_t(dst)] = rb;
          st->h_col_blk[size_t(dst)] = cb;
          st->h_val_offset[size_t(dst)] = scalar_nnz;
          if (cb == rb)
            h_diag_s_offsets[size_t(rb)] = scalar_nnz;
          scalar_nnz += int64_t(rsz) * int64_t(desc.f_blk_size[cb]);
          ++dst;
        }
        bits &= (bits - 1);
      }
    }
  }
  st->num_upper_blocks = total_blocks;
  st->s_nnz_upper = scalar_nnz;

  // Post-bitset VRAM capacity check (with 512 MiB margin + Path 2 BCJ & 2-level coarse scratch).
  size_t free_b = 0, total_b = 0;
  CheckCuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  size_t coarse_est_bytes = 0;
  if (desc.total_f_tangent_dim > 6000) {
    const size_t d_max = (free_b >= (size_t(1024) << 20)) ? 3072u : 2048u;
    const size_t z_pose_bytes =
        size_t(desc.num_f_blocks) * (36 * sizeof(double) + 2 * sizeof(int)) +
        (d_max / 6) * (9 * sizeof(double) + sizeof(int));
    const size_t coarse_mat_bytes =
        d_max * d_max * sizeof(double) + d_max * sizeof(double) + sizeof(int);
    const size_t coarse_work_margin = size_t(32) << 20;
    coarse_est_bytes = z_pose_bytes + coarse_mat_bytes + coarse_work_margin;
  }
  const size_t bcj_est_bytes =
      (desc.total_f_tangent_dim > 6000)
          ? size_t(desc.total_f_tangent_dim) *
                    (192 * (sizeof(int) + sizeof(double)) + 48 * sizeof(double) +
                     192 * sizeof(double)) +
                coarse_est_bytes
          : 0;
  const size_t need_bytes =
      size_t(scalar_nnz) * sizeof(double) +
      size_t(total_blocks) * (2 * sizeof(int) + sizeof(int64_t)) +
      size_t(desc.num_f_blocks + 1) * (sizeof(int) + sizeof(int64_t)) +
      size_t(desc.num_tracks) * 21 * sizeof(double) +
      size_t(desc.total_f_tangent_dim) * 18 * sizeof(double) + bcj_est_bytes +
      (size_t(512) << 20);
  if (need_bytes > free_b)
    return false;

  // Cache hot camera block offsets in S_upper.
  auto lookup_host = [&](int rb, int cb) -> int64_t {
    if (rb < 0 || cb < 0)
      return -1;
    if (rb > cb)
      std::swap(rb, cb);
    const int beg = st->h_row_ptr[size_t(rb)];
    const int end = st->h_row_ptr[size_t(rb + 1)];
    const auto it =
        std::lower_bound(st->h_col_blk.begin() + beg, st->h_col_blk.begin() + end, cb);
    if (it != st->h_col_blk.begin() + end && *it == cb)
      return st->h_val_offset[size_t(it - st->h_col_blk.begin())];
    return -1;
  };
  st->cam_s_off[0] = lookup_host(desc.cameras[0].f_blk, desc.cameras[0].f_blk);
  st->cam_s_off[1] = lookup_host(desc.cameras[0].f_blk, desc.cameras[1].f_blk);
  st->cam_s_off[2] = lookup_host(desc.cameras[1].f_blk, desc.cameras[1].f_blk);

  st->d_row_ptr.Upload(st->h_row_ptr.data(), st->h_row_ptr.size(), st->stream, "d_row_ptr");
  st->d_block_rb.Upload(h_block_rb.data(), h_block_rb.size(), st->stream, "d_block_rb");
  st->d_col_blk.Upload(st->h_col_blk.data(), st->h_col_blk.size(), st->stream, "d_col_blk");
  st->d_val_offset.Upload(st->h_val_offset.data(), st->h_val_offset.size(), st->stream,
                          "d_val_offset");
  st->d_diag_s_offsets.Upload(h_diag_s_offsets.data(), h_diag_s_offsets.size(), st->stream,
                              "d_diag_s_offsets");
  st->d_S_vals.Alloc(size_t(scalar_nnz), "d_S_vals");

  st->d_inv_ED.Alloc(size_t(desc.num_tracks) * 6, "d_inv_ED");
  st->d_g_y.Alloc(size_t(desc.num_tracks) * 3, "d_g_y");
  st->d_diag_EtE.Alloc(size_t(desc.num_tracks) * 3, "d_diag_EtE");
  st->d_s_pt.Alloc(size_t(desc.num_tracks) * 3, "d_s_pt");
  st->d_g_z.Alloc(size_t(desc.total_f_tangent_dim), "d_g_z");
  st->d_g_red.Alloc(size_t(desc.total_f_tangent_dim), "d_g_red");
  st->d_diag_FtF.Alloc(size_t(desc.total_f_tangent_dim), "d_diag_FtF");
  st->d_diag_FtF_saved.Alloc(size_t(desc.total_f_tangent_dim), "d_diag_FtF_saved");
  st->d_s_f.Alloc(size_t(desc.total_f_tangent_dim), "d_s_f");
  st->d_obs_cost.Alloc(1, "d_obs_cost");
  st->d_eval_failed.Alloc(1, "d_eval_failed");
  st->d_dz.Alloc(size_t(desc.total_f_tangent_dim), "d_dz");
  st->d_S_dz.Alloc(size_t(desc.total_f_tangent_dim), "d_S_dz");
  st->d_dy.Alloc(size_t(desc.num_tracks) * 3, "d_dy");
  st->d_etf_dz.Alloc(size_t(desc.num_tracks) * 3, "d_etf_dz");
  st->d_dm_accum.Alloc(2, "d_dm_accum");
  st->d_cg_scalars.Alloc(1, "d_cg_scalars");
  if (!st->h_cg_status_pinned) {
    CheckCuda(cudaHostAlloc(reinterpret_cast<void**>(&st->h_cg_status_pinned),
                            sizeof(CgPinnedStatus), cudaHostAllocDefault),
              "h_cg_status_pinned");
  }
  *st->h_cg_status_pinned = CgPinnedStatus{};

  CheckCuda(cudaStreamSynchronize(st->stream), "init sync");
  if (out_num_upper_blocks)
    *out_num_upper_blocks = total_blocks;
  if (out_s_nnz_upper)
    *out_s_nnz_upper = scalar_nnz;
  return true;
}

void GpuBaCopyUpperCsrMetaToHost(const GpuBaCudaState* st, int* out_row_ptr, int* out_col_blk,
                                 int64_t* out_val_offset) {
  std::memcpy(out_row_ptr, st->h_row_ptr.data(), st->h_row_ptr.size() * sizeof(int));
  if (!st->h_col_blk.empty())
    std::memcpy(out_col_blk, st->h_col_blk.data(), st->h_col_blk.size() * sizeof(int));
  if (!st->h_val_offset.empty())
    std::memcpy(out_val_offset, st->h_val_offset.data(), st->h_val_offset.size() * sizeof(int64_t));
}

void GpuBaUploadState(GpuBaCudaState* st, const double* points, const double* img_params,
                      const double* cam_params) {
  EnsureCudaDeviceOnCurrentThread();
  const int img_stride = st->shutter ? 13 : 7;
  const int cam_stride = st->shutter ? 9 : 8;
  if (points)
    st->d_points.Upload(points, size_t(st->num_tracks) * 3, st->stream, "upload points");
  if (img_params)
    st->d_img_params.Upload(img_params, size_t(st->num_images) * size_t(img_stride), st->stream,
                            "upload img_params");
  if (cam_params)
    st->d_cam_params.Upload(cam_params, size_t(2 * cam_stride), st->stream, "upload cam_params");
  CheckCuda(cudaStreamSynchronize(st->stream), "upload state sync");
}

bool GpuBaEvalCostGradDiag(GpuBaCudaState* st, const double* prior_diag_z_unscaled,
                           bool init_jacobi_scaling, double* out_obs_cost,
                           double* out_g_z_unscaled, double* out_diag_z_unscaled,
                           double* out_s_f) {
  EnsureCudaDeviceOnCurrentThread();
  st->d_g_y.Zero(st->stream, "zero g_y");
  st->d_diag_EtE.Zero(st->stream, "zero diag_y");
  st->d_g_z.Zero(st->stream, "zero g_z");
  st->d_diag_FtF.Zero(st->stream, "zero diag_z");
  st->d_obs_cost.Zero(st->stream, "zero cost");
  st->d_eval_failed.Zero(st->stream, "zero eval_failed");

  if (st->num_obs > 0) {
    EvalObsCostGradDiagKernel<<<(st->num_obs + 255) / 256, 256, 0, st->stream>>>(
        st->shutter, st->d_obs.ptr, st->d_obs_track_id.ptr, st->num_obs, st->d_tracks.ptr,
        st->d_points.ptr, st->d_img_params.ptr, st->d_images.ptr, st->d_cam_params.ptr,
        st->cameras[0], st->cameras[1], st->d_g_y.ptr, st->d_diag_EtE.ptr, st->d_g_z.ptr,
        st->d_diag_FtF.ptr, st->d_obs_cost.ptr, st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "EvalObsCostGradDiagKernel");
  }
  if (st->num_planes > 0) {
    EvalPlaneCostGradDiagKernel<<<(st->num_planes + 255) / 256, 256, 0, st->stream>>>(
        st->d_planes.ptr, st->d_plane_track_id.ptr, st->num_planes, st->d_tracks.ptr,
        st->d_points.ptr, st->plane_a2, st->d_g_y.ptr, st->d_diag_EtE.ptr, st->d_obs_cost.ptr);
    CheckCuda(cudaGetLastError(), "EvalPlaneCostGradDiagKernel");
  }

  if (init_jacobi_scaling && st->num_tracks > 0) {
    const int n3 = st->num_tracks * 3;
    ComputePointJacobiScalingKernel<<<(n3 + 255) / 256, 256, 0, st->stream>>>(
        st->d_diag_EtE.ptr, st->d_s_pt.ptr, n3);
    CheckCuda(cudaGetLastError(), "ComputePointJacobiScalingKernel");
  }

  int h_fail = 0;
  double h_cost = 0.0;
  std::vector<double> h_gz(size_t(st->total_f_tangent_dim), 0.0);
  std::vector<double> h_dz(size_t(st->total_f_tangent_dim), 0.0);
  struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;
    bool armed = true;
    ~StreamSyncOnUnwind() {
      if (armed && stream)
        (void)cudaStreamSynchronize(stream);
    }
  } sync_guard{st->stream, true};
  CheckCuda(cudaMemcpyAsync(&h_fail, st->d_eval_failed.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H eval_failed");
  CheckCuda(cudaMemcpyAsync(&h_cost, st->d_obs_cost.ptr, sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H obs_cost");
  if (st->total_f_tangent_dim > 0) {
    CheckCuda(cudaMemcpyAsync(h_gz.data(), st->d_g_z.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H g_z");
    CheckCuda(cudaMemcpyAsync(h_dz.data(), st->d_diag_FtF.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H diag_z");
  }
  sync_guard.armed = false;
  CheckCuda(cudaStreamSynchronize(st->stream), "EvalCostGradDiag sync");
  if (h_fail != 0)
    return false;

  if (out_obs_cost)
    *out_obs_cost = h_cost;
  if (out_g_z_unscaled)
    std::memcpy(out_g_z_unscaled, h_gz.data(), h_gz.size() * sizeof(double));
  if (out_diag_z_unscaled)
    std::memcpy(out_diag_z_unscaled, h_dz.data(), h_dz.size() * sizeof(double));

  if (init_jacobi_scaling) {
    std::vector<double> h_sf(size_t(st->total_f_tangent_dim), 1.0);
    for (int i = 0; i < st->total_f_tangent_dim; ++i) {
      const double d = h_dz[size_t(i)] + (prior_diag_z_unscaled ? prior_diag_z_unscaled[i] : 0.0);
      h_sf[size_t(i)] = 1.0 / (1.0 + std::sqrt(std::max(0.0, d)));
    }
    st->d_s_f.Upload(h_sf.data(), h_sf.size(), st->stream, "upload s_f");
    CheckCuda(cudaStreamSynchronize(st->stream), "upload s_f sync");
    if (out_s_f)
      std::memcpy(out_s_f, h_sf.data(), h_sf.size() * sizeof(double));
  }
  return true;
}

void GpuBaLaunchTrackEliminateAsync(GpuBaCudaState* st, double radius, bool reuse_diagonal) {
  EnsureCudaDeviceOnCurrentThread();
  st->d_S_vals.Zero(st->stream, "zero S_vals");
  st->d_g_z.Zero(st->stream, "zero g_z");
  st->d_g_red.Zero(st->stream, "zero g_red");
  st->d_diag_FtF.Zero(st->stream, "zero diag_FtF");
  st->d_obs_cost.Zero(st->stream, "zero obs_cost");
  st->d_eval_failed.Zero(st->stream, "zero eval_failed");

  // Bucket 0: k <= 8 (8 warps/block = 256 threads)
  if (st->bucket_counts[0] > 0) {
    const int grid = (st->bucket_counts[0] + 7) / 8;
    LinearizeAndEliminateWarpBucketKernel<8, 8><<<grid, 256, 0, st->stream>>>(
        st->shutter, radius, reuse_diagonal, st->plane_a2, st->bucket_offsets[0],
        st->bucket_counts[0], st->d_tracks.ptr, st->d_obs.ptr, st->d_planes.ptr, st->d_points.ptr,
        st->d_img_params.ptr, st->d_images.ptr, st->d_cam_params.ptr, st->cameras[0],
        st->cameras[1], st->d_s_pt.ptr, st->d_s_f.ptr, st->d_row_ptr.ptr, st->d_col_blk.ptr,
        st->d_val_offset.ptr, st->cam_s_off[0], st->cam_s_off[1], st->cam_s_off[2],
        st->d_S_vals.ptr, st->d_g_z.ptr, st->d_g_red.ptr, st->d_diag_FtF.ptr, st->d_inv_ED.ptr,
        st->d_g_y.ptr, st->d_diag_EtE.ptr, st->d_obs_cost.ptr, st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "LinearizeAndEliminateWarpBucket<8,8>");
  }
  // Bucket 1: 9 <= k <= 32 (4 warps/block = 128 threads, ~41 KB static shared memory)
  if (st->bucket_counts[1] > 0) {
    static std::atomic<int> carveout_dev{-1};
    const int cur_dev = ActiveCudaDevice();
    if (carveout_dev.load(std::memory_order_relaxed) != cur_dev) {
      if (cudaFuncSetAttribute(LinearizeAndEliminateWarpBucketKernel<32, 4>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError();
      }
      carveout_dev.store(cur_dev, std::memory_order_relaxed);
    }
    const int grid = (st->bucket_counts[1] + 3) / 4;
    LinearizeAndEliminateWarpBucketKernel<32, 4><<<grid, 128, 0, st->stream>>>(
        st->shutter, radius, reuse_diagonal, st->plane_a2, st->bucket_offsets[1],
        st->bucket_counts[1], st->d_tracks.ptr, st->d_obs.ptr, st->d_planes.ptr, st->d_points.ptr,
        st->d_img_params.ptr, st->d_images.ptr, st->d_cam_params.ptr, st->cameras[0],
        st->cameras[1], st->d_s_pt.ptr, st->d_s_f.ptr, st->d_row_ptr.ptr, st->d_col_blk.ptr,
        st->d_val_offset.ptr, st->cam_s_off[0], st->cam_s_off[1], st->cam_s_off[2],
        st->d_S_vals.ptr, st->d_g_z.ptr, st->d_g_red.ptr, st->d_diag_FtF.ptr, st->d_inv_ED.ptr,
        st->d_g_y.ptr, st->d_diag_EtE.ptr, st->d_obs_cost.ptr, st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "LinearizeAndEliminateWarpBucket<32,4>");
  }
  // Bucket 2: k > 32 (1 block of 128 threads per track)
  if (st->bucket_counts[2] > 0) {
    LinearizeAndEliminateLongTrackKernel<<<st->bucket_counts[2], 128, 0, st->stream>>>(
        st->shutter, radius, reuse_diagonal, st->plane_a2, st->bucket_offsets[2],
        st->bucket_counts[2], st->d_bucket2_scratch_offsets.ptr, st->d_bucket2_ef.ptr,
        st->d_tracks.ptr, st->d_obs.ptr, st->d_planes.ptr, st->d_points.ptr, st->d_img_params.ptr,
        st->d_images.ptr, st->d_cam_params.ptr, st->cameras[0], st->cameras[1], st->d_s_pt.ptr,
        st->d_s_f.ptr, st->d_row_ptr.ptr, st->d_col_blk.ptr, st->d_val_offset.ptr,
        st->cam_s_off[0], st->cam_s_off[1], st->cam_s_off[2], st->d_S_vals.ptr, st->d_g_z.ptr,
        st->d_g_red.ptr, st->d_diag_FtF.ptr, st->d_inv_ED.ptr, st->d_g_y.ptr, st->d_diag_EtE.ptr,
        st->d_obs_cost.ptr, st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "LinearizeAndEliminateLongTrackKernel");
  }
}

bool GpuBaFinishEliminateWithPriors(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                    const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                    const int* prior_c_sizes, const int* prior_val_offsets,
                                    int num_prior_blocks, const double* prior_vals,
                                    int total_prior_vals, const double* prior_grad_scaled,
                                    const double* prior_diag_scaled, double* out_obs_cost) {
  EnsureCudaDeviceOnCurrentThread();
  // Scatter CPU camera-only priors into S_upper, g_z, g_red, diag_FtF.
  if (num_prior_blocks > 0 && total_prior_vals > 0) {
    st->d_prior_s_offsets.Upload(prior_s_offsets, size_t(num_prior_blocks), st->stream,
                                 "prior_s_off");
    st->d_prior_r_sizes.Upload(prior_r_sizes, size_t(num_prior_blocks), st->stream, "prior_r_sz");
    st->d_prior_c_sizes.Upload(prior_c_sizes, size_t(num_prior_blocks), st->stream, "prior_c_sz");
    st->d_prior_val_offsets.Upload(prior_val_offsets, size_t(num_prior_blocks), st->stream,
                                   "prior_v_off");
    st->d_prior_vals.Upload(prior_vals, size_t(total_prior_vals), st->stream, "prior_vals");
    ScatterPriorBlocksKernel<<<num_prior_blocks, 64, 0, st->stream>>>(
        st->d_prior_s_offsets.ptr, st->d_prior_r_sizes.ptr, st->d_prior_c_sizes.ptr,
        st->d_prior_val_offsets.ptr, num_prior_blocks, st->d_prior_vals.ptr, st->d_S_vals.ptr);
    CheckCuda(cudaGetLastError(), "ScatterPriorBlocksKernel");
  }
  if (prior_grad_scaled && prior_diag_scaled && st->total_f_tangent_dim > 0) {
    st->d_prior_grad.Upload(prior_grad_scaled, size_t(st->total_f_tangent_dim), st->stream,
                            "prior_grad");
    st->d_prior_diag.Upload(prior_diag_scaled, size_t(st->total_f_tangent_dim), st->stream,
                            "prior_diag");
    AddPriorGradAndDiagKernel<<<(st->total_f_tangent_dim + 255) / 256, 256, 0, st->stream>>>(
        st->total_f_tangent_dim, st->d_prior_grad.ptr, st->d_prior_diag.ptr, st->d_g_z.ptr,
        st->d_g_red.ptr, st->d_diag_FtF.ptr);
    CheckCuda(cudaGetLastError(), "AddPriorGradAndDiagKernel");
  }

  // Add LM damping D_z^2 = clamp(diag_FtF, 1e-6, 1e32) / radius to S_upper diagonal blocks.
  if (st->num_f_blocks > 0) {
    AddSchurDiagonalDampingKernel<<<(st->num_f_blocks + 255) / 256, 256, 0, st->stream>>>(
        st->num_f_blocks, st->d_f_blk_pos.ptr, st->d_f_blk_size.ptr, st->d_diag_s_offsets.ptr,
        radius, reuse_diagonal, st->d_diag_FtF.ptr, st->d_diag_FtF_saved.ptr, st->d_S_vals.ptr);
    CheckCuda(cudaGetLastError(), "AddSchurDiagonalDampingKernel");
  }

  int h_fail = 0;
  double h_cost = 0.0;
  struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;
    bool armed = true;
    ~StreamSyncOnUnwind() {
      if (armed && stream)
        (void)cudaStreamSynchronize(stream);
    }
  } sync_guard{st->stream, true};
  CheckCuda(cudaMemcpyAsync(&h_fail, st->d_eval_failed.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H eval_failed");
  CheckCuda(cudaMemcpyAsync(&h_cost, st->d_obs_cost.ptr, sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H obs_cost");
  sync_guard.armed = false;
  CheckCuda(cudaStreamSynchronize(st->stream), "LinearizeAndEliminate sync");
  if (out_obs_cost)
    *out_obs_cost = h_cost;
  return h_fail == 0;
}

bool GpuBaLinearizeAndEliminate(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                const int* prior_c_sizes, const int* prior_val_offsets,
                                int num_prior_blocks, const double* prior_vals,
                                int total_prior_vals, const double* prior_grad_scaled,
                                const double* prior_diag_scaled, double* out_obs_cost) {
  GpuBaLaunchTrackEliminateAsync(st, radius, reuse_diagonal);
  return GpuBaFinishEliminateWithPriors(
      st, radius, reuse_diagonal, prior_s_offsets, prior_r_sizes, prior_c_sizes, prior_val_offsets,
      num_prior_blocks, prior_vals, total_prior_vals, prior_grad_scaled, prior_diag_scaled,
      out_obs_cost);
}

void GpuBaDownloadDebugState(const GpuBaCudaState* st, double* out_s_vals, double* out_g_z,
                             double* out_g_red, double* out_diag_ftf) {
  EnsureCudaDeviceOnCurrentThread();
  if (out_s_vals && st->s_nnz_upper > 0)
    CheckCuda(cudaMemcpyAsync(out_s_vals, st->d_S_vals.ptr,
                              size_t(st->s_nnz_upper) * sizeof(double), cudaMemcpyDeviceToHost,
                              st->stream),
              "D2H S_vals");
  if (out_g_z && st->total_f_tangent_dim > 0)
    CheckCuda(cudaMemcpyAsync(out_g_z, st->d_g_z.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H g_z");
  if (out_g_red && st->total_f_tangent_dim > 0)
    CheckCuda(cudaMemcpyAsync(out_g_red, st->d_g_red.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H g_red");
  if (out_diag_ftf && st->total_f_tangent_dim > 0)
    CheckCuda(cudaMemcpyAsync(out_diag_ftf, st->d_diag_FtF.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H diag_FtF");
  CheckCuda(cudaStreamSynchronize(st->stream), "DownloadDebugState sync");
}

namespace {

void SymmetricBlockCsrSpMvDev(GpuBaCudaState* st, const double* d_x, double* d_y) {
  if (st->total_f_tangent_dim <= 0)
    return;
  CheckCuda(cudaMemsetAsync(d_y, 0, size_t(st->total_f_tangent_dim) * sizeof(double), st->stream),
            "SpMV zero y");
  if (st->num_upper_blocks <= 0)
    return;
  const int grid = (st->num_upper_blocks + 7) / 8;
  SymmetricBlockCsrSpMvKernel<<<grid, 256, 0, st->stream>>>(
      st->num_upper_blocks, st->d_block_rb.ptr, st->d_col_blk.ptr, st->d_val_offset.ptr,
      st->d_f_blk_pos.ptr, st->d_f_blk_size.ptr, st->d_S_vals.ptr, d_x, d_y);
  CheckCuda(cudaGetLastError(), "SymmetricBlockCsrSpMvKernel");
}

}  // namespace

void GpuBaComputeBlockFrobeniusNorms(GpuBaCudaState* st, double* out_norms) {
  EnsureCudaDeviceOnCurrentThread();
  if (st->num_upper_blocks <= 0)
    return;
  st->d_block_norms.Alloc(size_t(st->num_upper_blocks), "d_block_norms");
  const int grid = (st->num_upper_blocks + 7) / 8;
  ComputeBlockFrobeniusNormsKernel<<<grid, 256, 0, st->stream>>>(
      st->num_upper_blocks, st->d_block_rb.ptr, st->d_col_blk.ptr, st->d_val_offset.ptr,
      st->d_f_blk_size.ptr, st->d_S_vals.ptr, st->d_block_norms.ptr);
  CheckCuda(cudaGetLastError(), "ComputeBlockFrobeniusNormsKernel");
  CheckCuda(cudaMemcpyAsync(out_norms, st->d_block_norms.ptr,
                            size_t(st->num_upper_blocks) * sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H block_norms");
  CheckCuda(cudaStreamSynchronize(st->stream), "block_norms sync");
}

void GpuBaSymmetricBlockCsrSpMvHost(GpuBaCudaState* st, const double* h_x, double* h_y) {
  EnsureCudaDeviceOnCurrentThread();
  const size_t n = size_t(st->total_f_tangent_dim);
  if (n == 0)
    return;
  st->d_spmv_x.Upload(h_x, n, st->stream, "d_spmv_x");
  st->d_spmv_y.Alloc(n, "d_spmv_y");
  SymmetricBlockCsrSpMvDev(st, st->d_spmv_x.ptr, st->d_spmv_y.ptr);
  CheckCuda(cudaMemcpyAsync(h_y, st->d_spmv_y.ptr, n * sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H spmv_y");
  CheckCuda(cudaStreamSynchronize(st->stream), "spmv sync");
}

GpuBaLinearResult GpuBaSolveDenseCholeskyFp64(GpuBaCudaState* st) {
  EnsureCudaDeviceOnCurrentThread();
  const int N = st->total_f_tangent_dim;
  if (N <= 0)
    return {GpuBaLinearStatus::Success, 0};

  const size_t nn = size_t(N) * size_t(N);
  if (st->d_dense_S.count != nn) {
    st->d_dense_S.Alloc(nn, "d_dense_S");
    st->d_dev_info.Alloc(1, "d_dev_info");
    int lwork = 0;
    CheckCusolver(cusolverDnDpotrf_bufferSize(st->cusolver, CUBLAS_FILL_MODE_UPPER, N,
                                              st->d_dense_S.ptr, N, &lwork),
                  "potrf_bufferSize");
    st->cusolver_lwork = std::max(1, lwork);
    st->d_cusolver_work.Alloc(size_t(st->cusolver_lwork), "d_cusolver_work");
  }

  st->d_dense_S.Zero(st->stream, "zero d_dense_S");
  if (st->num_upper_blocks > 0) {
    const int grid = (st->num_upper_blocks + 7) / 8;
    UnpackUpperBlockCsrToColMajorUpperKernel<<<grid, 256, 0, st->stream>>>(
        st->num_upper_blocks, N, st->d_block_rb.ptr, st->d_col_blk.ptr, st->d_val_offset.ptr,
        st->d_f_blk_pos.ptr, st->d_f_blk_size.ptr, st->d_S_vals.ptr, st->d_dense_S.ptr);
    CheckCuda(cudaGetLastError(), "UnpackUpperBlockCsrToColMajorUpperKernel");
  }
  NegateVectorKernel<<<(N + 255) / 256, 256, 0, st->stream>>>(N, st->d_g_red.ptr, st->d_dz.ptr,
                                                              st->d_S_dz.ptr);
  CheckCuda(cudaGetLastError(), "NegateVectorKernel");

  CheckCusolver(cusolverDnDpotrf(st->cusolver, CUBLAS_FILL_MODE_UPPER, N, st->d_dense_S.ptr, N,
                                 st->d_cusolver_work.ptr, st->cusolver_lwork, st->d_dev_info.ptr),
                "cusolverDnDpotrf");
  int h_info = 0;
  CheckCuda(cudaMemcpyAsync(&h_info, st->d_dev_info.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H potrf info");
  CheckCuda(cudaStreamSynchronize(st->stream), "potrf sync");
  if (h_info < 0)
    throw std::runtime_error("GPU BA cusolverDnDpotrf invalid arg: " + std::to_string(h_info));
  if (h_info > 0)
    return {GpuBaLinearStatus::NumericalFailure, 0};

  CheckCusolver(cusolverDnDpotrs(st->cusolver, CUBLAS_FILL_MODE_UPPER, N, 1, st->d_dense_S.ptr, N,
                                 st->d_dz.ptr, N, st->d_dev_info.ptr),
                "cusolverDnDpotrs");
  CheckCuda(cudaMemcpyAsync(&h_info, st->d_dev_info.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H potrs info");
  double dz_norm = 0.0;
  CheckCublas(cublasDnrm2(st->cublas, N, st->d_dz.ptr, 1, &dz_norm), "dense dz nrm2");
  CheckCuda(cudaStreamSynchronize(st->stream), "potrs sync");
  if (h_info < 0)
    throw std::runtime_error("GPU BA cusolverDnDpotrs invalid arg: " + std::to_string(h_info));
  if (h_info > 0 || !std::isfinite(dz_norm))
    return {GpuBaLinearStatus::NumericalFailure, 0};
  return {GpuBaLinearStatus::Success, 1};
}

void GpuBaReleaseDenseBuffers(GpuBaCudaState* st) {
  if (!st)
    return;
  EnsureCudaDeviceOnCurrentThread();
  CheckCuda(cudaStreamSynchronize(st->stream), "release dense sync");
  st->d_dense_S.Free();
  st->d_cusolver_work.Free();
  st->d_dev_info.Free();
  st->cusolver_lwork = 0;
}

void GpuBaInitBcjGpu(GpuBaCudaState* st, const int64_t* gather_s_offsets,
                     const int* gather_dst_offsets, const int* gather_lengths, int num_gather,
                     int total_gather_doubles, const int* csr_rows, const int* csr_cols,
                     int csr_nnz, int global_dim) {
  EnsureCudaDeviceOnCurrentThread();
  st->DestroyBcjDescriptors();
  const int N = st->total_f_tangent_dim;
  st->bcj_num_gather = num_gather;
  st->bcj_total_gather_doubles = total_gather_doubles;
  st->bcj_csr_nnz = csr_nnz;
  st->bcj_global_dim = global_dim;

  st->d_bcj_gather_s_off.Upload(gather_s_offsets, size_t(num_gather), st->stream, "bcj_g_soff");
  st->d_bcj_gather_dst_off.Upload(gather_dst_offsets, size_t(num_gather), st->stream, "bcj_g_doff");
  st->d_bcj_gather_len.Upload(gather_lengths, size_t(num_gather), st->stream, "bcj_g_len");
  st->d_bcj_gather_buf.Alloc(size_t(total_gather_doubles), "bcj_gather_buf");

  st->d_cg_b.Alloc(size_t(N), "d_cg_b");
  st->d_cg_r.Alloc(size_t(N), "d_cg_r");
  st->d_cg_z.Alloc(size_t(N), "d_cg_z");
  st->d_cg_p.Alloc(size_t(N), "d_cg_p");
  st->d_cg_q.Alloc(size_t(N), "d_cg_q");

  if (csr_nnz > 0) {
    st->d_bcj_csr_rows.Upload(csr_rows, size_t(N + 1), st->stream, "bcj_csr_rows");
    st->d_bcj_csr_cols.Upload(csr_cols, size_t(csr_nnz), st->stream, "bcj_csr_cols");
    st->d_bcj_csr_vals.Alloc(size_t(csr_nnz), "bcj_csr_vals");
    st->d_bcj_csr_vals.Zero(st->stream, "bcj_csr_vals zero");
    CheckCusparse(cusparseCreateCsr(&st->bcj_csr_mat, N, N, csr_nnz, st->d_bcj_csr_rows.ptr,
                                    st->d_bcj_csr_cols.ptr, st->d_bcj_csr_vals.ptr,
                                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                    CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
                  "cusparseCreateCsr");
    CheckCusparse(cusparseCreateDnVec(&st->bcj_vec_r, N, st->d_cg_r.ptr, CUDA_R_64F),
                  "cusparseCreateDnVec r");
    CheckCusparse(cusparseCreateDnVec(&st->bcj_vec_z, N, st->d_cg_z.ptr, CUDA_R_64F),
                  "cusparseCreateDnVec z");
    const double one = 1.0, zero = 0.0;
    size_t buf_sz = 0;
    CheckCusparse(cusparseSpMV_bufferSize(st->cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                          st->bcj_csr_mat, st->bcj_vec_r, &zero, st->bcj_vec_z,
                                          CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz),
                  "cusparseSpMV_bufferSize");
    st->d_bcj_spmv_buf.Alloc(std::max<size_t>(1, buf_sz), "d_bcj_spmv_buf");
  }
  if (global_dim > 0) {
    st->d_bcj_V.Alloc(size_t(N) * size_t(global_dim), "d_bcj_V");
    st->d_bcj_tmp_g.Alloc(size_t(global_dim), "d_bcj_tmp_g");
  }
  CheckCuda(cudaStreamSynchronize(st->stream), "InitBcjGpu sync");
}

void GpuBaGatherBcjBlocks(GpuBaCudaState* st, double* out_gather_buf) {
  EnsureCudaDeviceOnCurrentThread();
  if (st->bcj_num_gather <= 0 || st->bcj_total_gather_doubles <= 0)
    return;
  const int grid = (st->bcj_num_gather + 7) / 8;
  GatherBcjBlocksKernel<<<grid, 256, 0, st->stream>>>(
      st->bcj_num_gather, st->d_bcj_gather_s_off.ptr, st->d_bcj_gather_dst_off.ptr,
      st->d_bcj_gather_len.ptr, st->d_S_vals.ptr, st->d_bcj_gather_buf.ptr);
  CheckCuda(cudaGetLastError(), "GatherBcjBlocksKernel");
  CheckCuda(cudaMemcpyAsync(out_gather_buf, st->d_bcj_gather_buf.ptr,
                            size_t(st->bcj_total_gather_doubles) * sizeof(double),
                            cudaMemcpyDeviceToHost, st->stream),
            "D2H bcj_gather_buf");
  CheckCuda(cudaStreamSynchronize(st->stream), "GatherBcjBlocks sync");
}

void GpuBaUploadBcjValues(GpuBaCudaState* st, const double* csr_values, const double* border_V) {
  EnsureCudaDeviceOnCurrentThread();
  if (st->bcj_csr_nnz > 0 && csr_values)
    CheckCuda(cudaMemcpyAsync(st->d_bcj_csr_vals.ptr, csr_values,
                              size_t(st->bcj_csr_nnz) * sizeof(double), cudaMemcpyHostToDevice,
                              st->stream),
              "H2D bcj_csr_vals");
  if (st->bcj_global_dim > 0 && border_V)
    CheckCuda(cudaMemcpyAsync(st->d_bcj_V.ptr, border_V,
                              size_t(st->total_f_tangent_dim) * size_t(st->bcj_global_dim) *
                                  sizeof(double),
                              cudaMemcpyHostToDevice, st->stream),
              "H2D bcj_V");
}

void GpuBaInitCoarseSpace(GpuBaCudaState* st, const int* block_cluster_ids,
                          int num_coarse_clusters, const int* global_coarse_offsets,
                          int global_dim, int max_coarse_dim) {
  EnsureCudaDeviceOnCurrentThread();
  st->coarse_ready = false;
  const int cap = std::clamp(max_coarse_dim, 0, 3072);
  const int D = num_coarse_clusters * 6 + global_dim;
  if (D <= 0 || st->num_f_blocks <= 0 || D > cap) {
    st->coarse_num_clusters = 0;
    st->coarse_global_dim = 0;
    st->coarse_dim = 0;
    return;
  }
  st->coarse_num_clusters = num_coarse_clusters;
  st->coarse_global_dim = global_dim;
  st->coarse_dim = D;
  st->d_block_cluster_id.Upload(block_cluster_ids, size_t(st->num_f_blocks), st->stream,
                                "d_block_cluster_id");
  st->d_block_global_coarse_off.Upload(global_coarse_offsets, size_t(st->num_f_blocks), st->stream,
                                       "d_block_global_coarse_off");
  if (num_coarse_clusters > 0) {
    st->d_cluster_center.Alloc(size_t(num_coarse_clusters) * 3, "d_cluster_center");
    st->d_cluster_count.Alloc(size_t(num_coarse_clusters), "d_cluster_count");
    st->d_coarse_col_norm2.Alloc(size_t(num_coarse_clusters) * 6, "d_coarse_col_norm2");
    st->d_coarse_Z_pose.Alloc(size_t(st->num_f_blocks) * 36, "d_coarse_Z_pose");
  }
  st->d_coarse_S.Alloc(size_t(D) * size_t(D), "d_coarse_S");
  st->d_coarse_rhs.Alloc(size_t(D), "d_coarse_rhs");
  st->d_coarse_info.Alloc(1, "d_coarse_info");
  int lwork = 0;
  CheckCusolver(cusolverDnDpotrf_bufferSize(st->cusolver, CUBLAS_FILL_MODE_UPPER, D,
                                            st->d_coarse_S.ptr, D, &lwork),
                "coarse potrf_bufferSize");
  st->coarse_lwork = std::max(1, lwork);
  st->d_coarse_work.Alloc(size_t(st->coarse_lwork), "d_coarse_work");
  CheckCuda(cudaStreamSynchronize(st->stream), "InitCoarseSpace sync");
}

bool GpuBaUpdateCoarseFactor(GpuBaCudaState* st) {
  EnsureCudaDeviceOnCurrentThread();
  st->coarse_ready = false;
  const int D = st->coarse_dim;
  if (D <= 0 || st->num_f_blocks <= 0)
    return false;
  const int img_stride = st->shutter ? 13 : 7;
  const int grid_f = (st->num_f_blocks + 255) / 256;
  if (st->coarse_num_clusters > 0) {
    st->d_cluster_center.Zero(st->stream, "zero cluster_center");
    st->d_cluster_count.Zero(st->stream, "zero cluster_count");
    st->d_coarse_col_norm2.Zero(st->stream, "zero coarse_col_norm2");
    CoarseAccumClusterCentersKernel<<<grid_f, 256, 0, st->stream>>>(
        st->num_f_blocks, st->d_block_cluster_id.ptr, st->d_f_blk_img_idx.ptr, st->d_images.ptr,
        st->d_img_params.ptr, img_stride, st->d_cluster_center.ptr, st->d_cluster_count.ptr);
    CheckCuda(cudaGetLastError(), "CoarseAccumClusterCentersKernel");
    CoarseBuildZPoseKernel<<<grid_f, 256, 0, st->stream>>>(
        st->num_f_blocks, st->d_block_cluster_id.ptr, st->d_f_blk_img_idx.ptr, st->d_images.ptr,
        st->d_f_blk_pos.ptr, st->d_img_params.ptr, img_stride, st->d_s_f.ptr,
        st->d_cluster_center.ptr, st->d_cluster_count.ptr, st->d_coarse_Z_pose.ptr,
        st->d_coarse_col_norm2.ptr);
    CheckCuda(cudaGetLastError(), "CoarseBuildZPoseKernel");
    CoarseNormalizeZPoseKernel<<<grid_f, 256, 0, st->stream>>>(
        st->num_f_blocks, st->d_block_cluster_id.ptr, st->d_f_blk_img_idx.ptr, st->d_images.ptr,
        st->d_coarse_col_norm2.ptr, st->d_coarse_Z_pose.ptr);
    CheckCuda(cudaGetLastError(), "CoarseNormalizeZPoseKernel");
  }
  st->d_coarse_S.Zero(st->stream, "zero d_coarse_S");
  if (st->num_upper_blocks > 0) {
    const int grid_b = (st->num_upper_blocks + 7) / 8;
    CoarseAssembleMatrixKernel<<<grid_b, 256, 0, st->stream>>>(
        st->num_upper_blocks, D, st->coarse_num_clusters, st->d_block_rb.ptr, st->d_col_blk.ptr,
        st->d_val_offset.ptr, st->d_f_blk_size.ptr, st->d_block_cluster_id.ptr,
        st->d_block_global_coarse_off.ptr,
        st->coarse_num_clusters > 0 ? st->d_coarse_Z_pose.ptr : nullptr, st->d_S_vals.ptr,
        st->d_coarse_S.ptr);
    CheckCuda(cudaGetLastError(), "CoarseAssembleMatrixKernel");
  }
  CheckCusolver(cusolverDnDpotrf(st->cusolver, CUBLAS_FILL_MODE_UPPER, D, st->d_coarse_S.ptr, D,
                                 st->d_coarse_work.ptr, st->coarse_lwork, st->d_coarse_info.ptr),
                "coarse cusolverDnDpotrf");
  int h_info = 0;
  CheckCuda(cudaMemcpyAsync(&h_info, st->d_coarse_info.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H coarse info");
  CheckCuda(cudaStreamSynchronize(st->stream), "UpdateCoarseFactor sync");
  if (h_info < 0)
    throw std::runtime_error("GPU BA coarse cusolverDnDpotrf invalid arg: " +
                             std::to_string(h_info));
  st->coarse_ready = (h_info == 0);
  return st->coarse_ready;
}

namespace {

GpuBaLinearResult SolveBcjPcgFp64Impl(GpuBaCudaState* st, int max_iters, double q_tolerance,
                                      double r_tolerance, int inject_iter,
                                      GpuBaPcgFaultKind fault, bool* out_host_mode_restored) {
  EnsureCudaDeviceOnCurrentThread();
  if (out_host_mode_restored)
    *out_host_mode_restored = false;
  const int N = st->total_f_tangent_dim;
  if (N <= 0) {
    if (out_host_mode_restored) {
      cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
      CheckCublas(cublasGetPointerMode(st->cublas, &mode), "cublasGetPointerMode");
      *out_host_mode_restored = (mode == CUBLAS_POINTER_MODE_HOST);
    }
    return {GpuBaLinearStatus::Success, 0};
  }

  // b = -g_red, r = b, x (d_dz) = 0, S_dz = 0
  NegateVectorKernel<<<(N + 255) / 256, 256, 0, st->stream>>>(N, st->d_g_red.ptr, st->d_cg_b.ptr,
                                                              st->d_cg_r.ptr);
  CheckCuda(cudaGetLastError(), "CG init NegateVectorKernel");
  st->d_dz.Zero(st->stream, "CG zero dz");
  st->d_S_dz.Zero(st->stream, "CG zero S_dz");

  double norm_b = 0.0;
  CheckCublas(cublasDnrm2(st->cublas, N, st->d_cg_b.ptr, 1, &norm_b), "CG norm_b");
  CheckCuda(cudaStreamSynchronize(st->stream), "CG norm_b sync");
  if (!std::isfinite(norm_b)) {
    if (out_host_mode_restored) {
      cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
      CheckCublas(cublasGetPointerMode(st->cublas, &mode), "cublasGetPointerMode");
      *out_host_mode_restored = (mode == CUBLAS_POINTER_MODE_HOST);
    }
    return {GpuBaLinearStatus::NumericalFailure, 0};
  }
  if (norm_b == 0.0) {
    if (out_host_mode_restored) {
      cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
      CheckCublas(cublasGetPointerMode(st->cublas, &mode), "cublasGetPointerMode");
      *out_host_mode_restored = (mode == CUBLAS_POINTER_MODE_HOST);
    }
    return {GpuBaLinearStatus::Success, 0};
  }

  const double one_host = 1.0, zero_host = 0.0;
  const double eff_rtol = (r_tolerance > 0.0) ? r_tolerance : 1e-14;
  CgDeviceScalars* d_sc = st->d_cg_scalars.ptr;
  CgInitScalarsKernel<<<1, 1, 0, st->stream>>>(d_sc, norm_b, q_tolerance, eff_rtol);
  CheckCuda(cudaGetLastError(), "CgInitScalarsKernel");

  constexpr int kCheckStride = 8;
  constexpr int kResetStride = 16;
  const int grid = (N + 255) / 256;
  GpuBaLinearStatus status = GpuBaLinearStatus::NoConvergence;
  int iters_done = 0;

  {
    // Scope CUBLAS_POINTER_MODE_DEVICE so HOST mode is always restored on return or throw.
    CublasPointerModeGuard ptr_mode_guard(st->cublas, CUBLAS_POINTER_MODE_DEVICE);

    for (int iter = 1; iter <= max_iters; ++iter) {
      iters_done = iter;

      // 1. z = M^{-1} r = M_diag0^{-1} r + V (V^T r)
      if (st->bcj_csr_nnz > 0) {
        CheckCusparse(cusparseSpMV(st->cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one_host,
                                   st->bcj_csr_mat, st->bcj_vec_r, &zero_host, st->bcj_vec_z,
                                   CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, st->d_bcj_spmv_buf.ptr),
                      "CG cusparseSpMV");
      } else {
        st->d_cg_z.Zero(st->stream, "CG zero z");
      }
      if (st->bcj_global_dim > 0) {
        CheckCublas(cublasDgemv(st->cublas, CUBLAS_OP_T, N, st->bcj_global_dim, &d_sc->one,
                                st->d_bcj_V.ptr, N, st->d_cg_r.ptr, 1, &d_sc->zero,
                                st->d_bcj_tmp_g.ptr, 1),
                    "CG V^T r");
        CheckCublas(cublasDgemv(st->cublas, CUBLAS_OP_N, N, st->bcj_global_dim, &d_sc->one,
                                st->d_bcj_V.ptr, N, st->d_bcj_tmp_g.ptr, 1, &d_sc->one,
                                st->d_cg_z.ptr, 1),
                    "CG V tmp");
      }
      if (st->coarse_ready && st->coarse_dim > 0) {
        const int grid_f = (st->num_f_blocks + 255) / 256;
        st->d_coarse_rhs.Zero(st->stream, "CG zero coarse rhs");
        CoarseRestrictKernel<<<grid_f, 256, 0, st->stream>>>(
            st->num_f_blocks, st->coarse_num_clusters, st->d_f_blk_pos.ptr, st->d_f_blk_size.ptr,
            st->d_block_cluster_id.ptr, st->d_block_global_coarse_off.ptr,
            st->coarse_num_clusters > 0 ? st->d_coarse_Z_pose.ptr : nullptr, st->d_cg_r.ptr,
            st->d_coarse_rhs.ptr);
        CheckCuda(cudaGetLastError(), "CoarseRestrictKernel");
        CheckCublas(cublasDtrsv(st->cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                CUBLAS_DIAG_NON_UNIT, st->coarse_dim, st->d_coarse_S.ptr,
                                st->coarse_dim, st->d_coarse_rhs.ptr, 1),
                    "CG coarse trsv T");
        CheckCublas(cublasDtrsv(st->cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                CUBLAS_DIAG_NON_UNIT, st->coarse_dim, st->d_coarse_S.ptr,
                                st->coarse_dim, st->d_coarse_rhs.ptr, 1),
                    "CG coarse trsv N");
        CoarseProlongKernel<<<grid_f, 256, 0, st->stream>>>(
            st->num_f_blocks, st->coarse_num_clusters, st->d_f_blk_pos.ptr, st->d_f_blk_size.ptr,
            st->d_block_cluster_id.ptr, st->d_block_global_coarse_off.ptr,
            st->coarse_num_clusters > 0 ? st->d_coarse_Z_pose.ptr : nullptr, st->d_coarse_rhs.ptr,
            st->d_cg_z.ptr);
        CheckCuda(cudaGetLastError(), "CoarseProlongKernel");
      }

      // 2. rho = r^T z (device pointer mode, zero host sync)
      CheckCublas(cublasDdot(st->cublas, N, st->d_cg_r.ptr, 1, st->d_cg_z.ptr, 1, &d_sc->rho),
                  "CG rho");
      if (fault != GpuBaPcgFaultKind::None && fault != GpuBaPcgFaultKind::PqZero &&
          iter == inject_iter) {
        CgInjectFaultKernel<<<1, 1, 0, st->stream>>>(d_sc, static_cast<int>(fault));
        CheckCuda(cudaGetLastError(), "CgInjectFaultKernel rho");
      }
      CgComputeBetaKernel<<<1, 1, 0, st->stream>>>(d_sc, iter);
      CheckCuda(cudaGetLastError(), "CgComputeBetaKernel");

      // 3. p = (iter == 1) ? z : z + beta * p (or exact 0 when stopped)
      UpdateCgDirectionKernel<<<grid, 256, 0, st->stream>>>(
          N, st->d_cg_z.ptr, d_sc, iter == 1 ? 1 : 0, st->d_cg_p.ptr);
      CheckCuda(cudaGetLastError(), "UpdateCgDirectionKernel");

      // 4. q = S * p, pq = p^T q (device pointer mode, zero host sync)
      SymmetricBlockCsrSpMvDev(st, st->d_cg_p.ptr, st->d_cg_q.ptr);
      CheckCublas(cublasDdot(st->cublas, N, st->d_cg_p.ptr, 1, st->d_cg_q.ptr, 1, &d_sc->pq),
                  "CG pq");
      if (fault == GpuBaPcgFaultKind::PqZero && iter == inject_iter) {
        CgInjectFaultKernel<<<1, 1, 0, st->stream>>>(d_sc, static_cast<int>(fault));
        CheckCuda(cudaGetLastError(), "CgInjectFaultKernel pq");
      }
      CgComputeAlphaKernel<<<1, 1, 0, st->stream>>>(d_sc, iter);
      CheckCuda(cudaGetLastError(), "CgComputeAlphaKernel");

      // 5. x += alpha * p, r update (guarded residual reset aligned every 16 iters)
      if (iter % kResetStride == 0) {
        CheckCublas(cublasDaxpy(st->cublas, N, &d_sc->alpha, st->d_cg_p.ptr, 1, st->d_dz.ptr, 1),
                    "CG axpy x");
        SymmetricBlockCsrSpMvDev(st, st->d_dz.ptr, st->d_S_dz.ptr);
        ComputeResidualResetKernel<<<grid, 256, 0, st->stream>>>(
            N, d_sc, st->d_cg_b.ptr, st->d_S_dz.ptr, st->d_cg_r.ptr);
        CheckCuda(cudaGetLastError(), "ComputeResidualResetKernel");
      } else {
        UpdateCgXAndRKernel<<<grid, 256, 0, st->stream>>>(
            N, d_sc, st->d_cg_p.ptr, st->d_cg_q.ptr, st->d_dz.ptr, st->d_cg_r.ptr);
        CheckCuda(cudaGetLastError(), "UpdateCgXAndRKernel");
      }

      // 6. Compute Q_k = -0.5 * x^T (b + r) and ||r||_2 and latch stop_flag on device
      ComputeCgQuadAndNormKernel<<<grid, 256, 0, st->stream>>>(
          N, d_sc, st->d_dz.ptr, st->d_cg_b.ptr, st->d_cg_r.ptr, &d_sc->accum_q, &d_sc->accum_r);
      CheckCuda(cudaGetLastError(), "ComputeCgQuadAndNormKernel");
      CgEvaluateConvergenceKernel<<<1, 1, 0, st->stream>>>(d_sc, iter);
      CheckCuda(cudaGetLastError(), "CgEvaluateConvergenceKernel");

      // Adaptive pinned host sync: 1, 2, 4, 8, 16, 24, 32, ... (and final max_iters)
      const bool check_host =
          (iter == 1 || iter == 2 || iter == 4 || iter == 8 ||
           (iter >= 16 && (iter % kCheckStride) == 0) || iter == max_iters);
      if (check_host) {
        CheckCuda(cudaMemcpyAsync(st->h_cg_status_pinned, &d_sc->stop_flag,
                                  sizeof(CgPinnedStatus), cudaMemcpyDeviceToHost, st->stream),
                  "D2H CG status");
        CheckCuda(cudaStreamSynchronize(st->stream), "CG strided sync");
        const int stop_flag = st->h_cg_status_pinned->stop_flag;
        if (stop_flag != 0) {
          iters_done = st->h_cg_status_pinned->stop_iter;
          if (stop_flag == 1 || stop_flag == 2 || stop_flag == 3)
            status = GpuBaLinearStatus::Success;
          else
            status = GpuBaLinearStatus::NumericalFailure;
          break;
        }
      }
    }
  }  // CublasPointerModeGuard restores CUBLAS_POINTER_MODE_HOST here

  if (out_host_mode_restored) {
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
    CheckCublas(cublasGetPointerMode(st->cublas, &mode), "cublasGetPointerMode");
    *out_host_mode_restored = (mode == CUBLAS_POINTER_MODE_HOST);
  }

  // Always populate exact d_S_dz = S * d_dz before exit so algebraic model_cost_change is exact
  // even when CG exits early on NoConvergence.
  if (status != GpuBaLinearStatus::NumericalFailure) {
    SymmetricBlockCsrSpMvDev(st, st->d_dz.ptr, st->d_S_dz.ptr);
    CheckCuda(cudaStreamSynchronize(st->stream), "CG final S*dz sync");
  }
  return {status, iters_done};
}

}  // namespace

GpuBaLinearResult GpuBaSolveBcjPcgFp64(GpuBaCudaState* st, int max_iters, double q_tolerance,
                                       double r_tolerance) {
  return SolveBcjPcgFp64Impl(st, max_iters, q_tolerance, r_tolerance, -1, GpuBaPcgFaultKind::None,
                             nullptr);
}

GpuBaLinearResult GpuBaSolveBcjPcgWithBreakdownForTest(GpuBaCudaState* st, int max_iters,
                                                       double q_tolerance, double r_tolerance,
                                                       int inject_iter, GpuBaPcgFaultKind fault,
                                                       bool* out_host_mode_restored) {
  return SolveBcjPcgFp64Impl(st, max_iters, q_tolerance, r_tolerance, inject_iter, fault,
                             out_host_mode_restored);
}

bool GpuBaBackSubstituteAndModelCostChange(GpuBaCudaState* st, double radius,
                                           double* out_model_cost_change,
                                           double* out_pt_g_dot_dy) {
  EnsureCudaDeviceOnCurrentThread();
  st->d_etf_dz.Zero(st->stream, "zero etf_dz");
  st->d_dm_accum.Zero(st->stream, "zero dm_accum");
  st->d_eval_failed.Zero(st->stream, "zero eval_failed");

  if (st->num_obs > 0) {
    ObsBackSubAccumKernel<<<(st->num_obs + 255) / 256, 256, 0, st->stream>>>(
        st->shutter, st->d_obs.ptr, st->d_obs_track_id.ptr, st->num_obs, st->d_tracks.ptr,
        st->d_points.ptr, st->d_img_params.ptr, st->d_images.ptr, st->d_cam_params.ptr,
        st->cameras[0], st->cameras[1], st->d_s_pt.ptr, st->d_s_f.ptr, st->d_dz.ptr,
        st->d_etf_dz.ptr, st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "ObsBackSubAccumKernel");
  }
  const double inv_radius = 1.0 / radius;
  if (st->num_tracks > 0) {
    SolvePointDyAndAccumDmKernel<<<(st->num_tracks + 255) / 256, 256, 0, st->stream>>>(
        st->num_tracks, inv_radius, st->d_tracks.ptr, st->d_inv_ED.ptr, st->d_g_y.ptr,
        st->d_etf_dz.ptr, st->d_diag_EtE.ptr, st->d_dy.ptr, st->d_dm_accum.ptr);
    CheckCuda(cudaGetLastError(), "SolvePointDyAndAccumDmKernel");
  }
  if (st->total_f_tangent_dim > 0) {
    AccumSchurDmKernel<<<(st->total_f_tangent_dim + 255) / 256, 256, 0, st->stream>>>(
        st->total_f_tangent_dim, inv_radius, st->d_g_z.ptr, st->d_g_red.ptr, st->d_dz.ptr,
        st->d_S_dz.ptr, st->d_diag_FtF_saved.ptr, st->d_dm_accum.ptr);
    CheckCuda(cudaGetLastError(), "AccumSchurDmKernel");
  }

  int h_fail = 0;
  double h_vals[2] = {0.0, 0.0};
  struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;
    bool armed = true;
    ~StreamSyncOnUnwind() {
      if (armed && stream)
        (void)cudaStreamSynchronize(stream);
    }
  } sync_guard{st->stream, true};
  CheckCuda(cudaMemcpyAsync(&h_fail, st->d_eval_failed.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H backsub fail");
  CheckCuda(cudaMemcpyAsync(h_vals, st->d_dm_accum.ptr, 2 * sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H dm_accum");
  sync_guard.armed = false;
  CheckCuda(cudaStreamSynchronize(st->stream), "BackSub sync");
  if (h_fail != 0 || !std::isfinite(h_vals[0]) || !std::isfinite(h_vals[1]))
    return false;
  if (out_model_cost_change)
    *out_model_cost_change = 0.5 * h_vals[0];
  if (out_pt_g_dot_dy)
    *out_pt_g_dot_dy = h_vals[1];
  return true;
}

double GpuBaComputeUnscaledPtGradInf(GpuBaCudaState* st, bool from_scaled_gy) {
  EnsureCudaDeviceOnCurrentThread();
  if (st->num_tracks <= 0)
    return 0.0;
  const int grid = (st->num_tracks + 255) / 256;
  st->d_pt_grad_block_max.Alloc(size_t(grid), "d_pt_grad_block_max");
  ComputePtGradInfKernel<<<grid, 256, 0, st->stream>>>(
      st->num_tracks, from_scaled_gy, st->d_tracks.ptr, st->d_g_y.ptr, st->d_s_pt.ptr,
      st->d_pt_grad_block_max.ptr);
  CheckCuda(cudaGetLastError(), "ComputePtGradInfKernel");
  std::vector<double> h_max(size_t(grid), 0.0);
  CheckCuda(cudaMemcpyAsync(h_max.data(), st->d_pt_grad_block_max.ptr,
                            size_t(grid) * sizeof(double), cudaMemcpyDeviceToHost, st->stream),
            "D2H pt_grad_max");
  CheckCuda(cudaStreamSynchronize(st->stream), "pt_grad_max sync");
  double m = 0.0;
  for (double v : h_max)
    m = std::max(m, v);
  return m;
}

void GpuBaDownloadScaledGz(const GpuBaCudaState* st, double* out_g_z_scaled) {
  EnsureCudaDeviceOnCurrentThread();
  if (out_g_z_scaled && st->total_f_tangent_dim > 0) {
    CheckCuda(cudaMemcpyAsync(out_g_z_scaled, st->d_g_z.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H g_z_scaled");
    CheckCuda(cudaStreamSynchronize(st->stream), "g_z_scaled sync");
  }
}

void GpuBaLaunchCandidateCostAsync(GpuBaCudaState* st, double alpha, const double* cand_img_params,
                                   const double* cand_cam_params) {
  EnsureCudaDeviceOnCurrentThread();
  const int img_stride = st->shutter ? 13 : 7;
  const int cam_stride = st->shutter ? 9 : 8;
  if (st->num_tracks > 0) {
    UpdateCandidatePointsKernel<<<(st->num_tracks + 255) / 256, 256, 0, st->stream>>>(
        st->num_tracks, alpha, st->d_tracks.ptr, st->d_points.ptr, st->d_s_pt.ptr, st->d_dy.ptr,
        st->d_cand_points.ptr);
    CheckCuda(cudaGetLastError(), "UpdateCandidatePointsKernel");
  }
  if (st->num_images > 0)
    CheckCuda(cudaMemcpyAsync(st->d_cand_img_params.ptr, cand_img_params,
                              size_t(st->num_images) * size_t(img_stride) * sizeof(double),
                              cudaMemcpyHostToDevice, st->stream),
              "H2D cand_img_params");
  CheckCuda(cudaMemcpyAsync(st->d_cand_cam_params.ptr, cand_cam_params,
                            size_t(2 * cam_stride) * sizeof(double), cudaMemcpyHostToDevice,
                            st->stream),
            "H2D cand_cam_params");

  st->d_obs_cost.Zero(st->stream, "zero cand obs_cost");
  st->d_eval_failed.Zero(st->stream, "zero cand eval_failed");
  if (st->num_obs > 0) {
    EvalObsCostOnlyKernel<<<(st->num_obs + 255) / 256, 256, 0, st->stream>>>(
        st->shutter, st->d_obs.ptr, st->d_obs_track_id.ptr, st->num_obs, st->d_cand_points.ptr,
        st->d_cand_img_params.ptr, st->d_images.ptr, st->d_cand_cam_params.ptr, st->d_obs_cost.ptr,
        st->d_eval_failed.ptr);
    CheckCuda(cudaGetLastError(), "EvalObsCostOnlyKernel");
  }
  if (st->num_planes > 0) {
    EvalPlaneCostOnlyKernel<<<(st->num_planes + 255) / 256, 256, 0, st->stream>>>(
        st->d_planes.ptr, st->d_plane_track_id.ptr, st->num_planes, st->d_cand_points.ptr,
        st->plane_a2, st->d_obs_cost.ptr);
    CheckCuda(cudaGetLastError(), "EvalPlaneCostOnlyKernel");
  }
}

bool GpuBaFinishCandidateCost(GpuBaCudaState* st, double* out_obs_cost) {
  EnsureCudaDeviceOnCurrentThread();
  int h_fail = 0;
  double h_cost = 0.0;
  struct StreamSyncOnUnwind {
    cudaStream_t stream = nullptr;
    bool armed = true;
    ~StreamSyncOnUnwind() {
      if (armed && stream)
        (void)cudaStreamSynchronize(stream);
    }
  } sync_guard{st->stream, true};
  CheckCuda(cudaMemcpyAsync(&h_fail, st->d_eval_failed.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H cand eval_failed");
  CheckCuda(cudaMemcpyAsync(&h_cost, st->d_obs_cost.ptr, sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H cand obs_cost");
  sync_guard.armed = false;
  CheckCuda(cudaStreamSynchronize(st->stream), "cand cost sync");
  if (h_fail != 0 || !std::isfinite(h_cost))
    return false;
  if (out_obs_cost)
    *out_obs_cost = h_cost;
  return true;
}

void GpuBaAcceptCandidateState(GpuBaCudaState* st) {
  std::swap(st->d_points.ptr, st->d_cand_points.ptr);
  std::swap(st->d_img_params.ptr, st->d_cand_img_params.ptr);
  std::swap(st->d_cam_params.ptr, st->d_cand_cam_params.ptr);
}

void GpuBaDownloadPoints(const GpuBaCudaState* st, double* out_points) {
  EnsureCudaDeviceOnCurrentThread();
  if (out_points && st->num_tracks > 0) {
    CheckCuda(cudaMemcpyAsync(out_points, st->d_points.ptr,
                              size_t(st->num_tracks) * 3 * sizeof(double), cudaMemcpyDeviceToHost,
                              st->stream),
              "D2H points");
    CheckCuda(cudaStreamSynchronize(st->stream), "download points sync");
  }
}

void GpuBaDownloadLinearStep(const GpuBaCudaState* st, double* out_dz, double* out_s_dz,
                             double* out_dy) {
  EnsureCudaDeviceOnCurrentThread();
  if (out_dz && st->total_f_tangent_dim > 0)
    CheckCuda(cudaMemcpyAsync(out_dz, st->d_dz.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H dz");
  if (out_s_dz && st->total_f_tangent_dim > 0)
    CheckCuda(cudaMemcpyAsync(out_s_dz, st->d_S_dz.ptr,
                              size_t(st->total_f_tangent_dim) * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H S_dz");
  if (out_dy && st->num_tracks > 0)
    CheckCuda(cudaMemcpyAsync(out_dy, st->d_dy.ptr, size_t(st->num_tracks) * 3 * sizeof(double),
                              cudaMemcpyDeviceToHost, st->stream),
              "D2H dy");
  CheckCuda(cudaStreamSynchronize(st->stream), "DownloadLinearStep sync");
}

void GpuBaPerturbFirstDiagForTest(GpuBaCudaState* st, double delta) {
  EnsureCudaDeviceOnCurrentThread();
  if (st->num_f_blocks <= 0)
    return;
  PerturbDiag0Kernel<<<1, 1, 0, st->stream>>>(st->d_diag_s_offsets.ptr, delta, st->d_S_vals.ptr);
  CheckCuda(cudaGetLastError(), "PerturbDiag0Kernel");
  CheckCuda(cudaStreamSynchronize(st->stream), "PerturbDiag0 sync");
}

}  // namespace geosun
