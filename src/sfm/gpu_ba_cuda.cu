#include "sfm/gpu_ba_cuda.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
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

  // Dynamic state
  CudaArray<double> d_points;
  CudaArray<double> d_img_params;
  CudaArray<double> d_cam_params;

  // Upper-triangular Block-CSR S_upper
  CudaArray<int> d_row_ptr;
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

  // Reusable prior scatter buffers
  CudaArray<int64_t> d_prior_s_offsets;
  CudaArray<int> d_prior_r_sizes;
  CudaArray<int> d_prior_c_sizes;
  CudaArray<int> d_prior_val_offsets;
  CudaArray<double> d_prior_vals;
  CudaArray<double> d_prior_grad;
  CudaArray<double> d_prior_diag;

  GpuBaCudaState() {
    EnsureCudaDeviceOnCurrentThread();
    CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("GPU BA cuBLAS create failed");
    cublasSetStream(cublas, stream);
    if (cusolverDnCreate(&cusolver) != CUSOLVER_STATUS_SUCCESS)
      throw std::runtime_error("GPU BA cuSOLVER create failed");
    cusolverDnSetStream(cusolver, stream);
    if (cusparseCreate(&cusparse) != CUSPARSE_STATUS_SUCCESS)
      throw std::runtime_error("GPU BA cuSPARSE create failed");
    cusparseSetStream(cusparse, stream);
  }

  ~GpuBaCudaState() {
    if (cusparse)
      cusparseDestroy(cusparse);
    if (cusolver)
      cusolverDnDestroy(cusolver);
    if (cublas)
      cublasDestroy(cublas);
    if (stream)
      cudaStreamDestroy(stream);
  }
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

  // Post-bitset VRAM capacity check (with 512 MiB margin for BCJ/CG/Dense scratch).
  size_t free_b = 0, total_b = 0;
  CheckCuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  const size_t need_bytes =
      size_t(scalar_nnz) * sizeof(double) + size_t(total_blocks) * (sizeof(int) + sizeof(int64_t)) +
      size_t(desc.num_tracks) * 15 * sizeof(double) +
      size_t(desc.total_f_tangent_dim) * 12 * sizeof(double) + (size_t(512) << 20);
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

  int h_fail = 0;
  double h_cost = 0.0;
  std::vector<double> h_gz(size_t(st->total_f_tangent_dim), 0.0);
  std::vector<double> h_dz(size_t(st->total_f_tangent_dim), 0.0);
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
  if (init_jacobi_scaling && st->num_tracks > 0) {
    const int n3 = st->num_tracks * 3;
    ComputePointJacobiScalingKernel<<<(n3 + 255) / 256, 256, 0, st->stream>>>(
        st->d_diag_EtE.ptr, st->d_s_pt.ptr, n3);
    CheckCuda(cudaGetLastError(), "ComputePointJacobiScalingKernel");
  }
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

bool GpuBaLinearizeAndEliminate(GpuBaCudaState* st, double radius, bool reuse_diagonal,
                                const int64_t* prior_s_offsets, const int* prior_r_sizes,
                                const int* prior_c_sizes, const int* prior_val_offsets,
                                int num_prior_blocks, const double* prior_vals,
                                int total_prior_vals, const double* prior_grad_scaled,
                                const double* prior_diag_scaled, double* out_obs_cost) {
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
  // Bucket 1: 9 <= k <= 32 (4 warps/block = 128 threads)
  if (st->bucket_counts[1] > 0) {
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
  CheckCuda(cudaMemcpyAsync(&h_fail, st->d_eval_failed.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H eval_failed");
  CheckCuda(cudaMemcpyAsync(&h_cost, st->d_obs_cost.ptr, sizeof(double), cudaMemcpyDeviceToHost,
                            st->stream),
            "D2H obs_cost");
  CheckCuda(cudaStreamSynchronize(st->stream), "LinearizeAndEliminate sync");
  if (out_obs_cost)
    *out_obs_cost = h_cost;
  return h_fail == 0;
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

}  // namespace geosun
