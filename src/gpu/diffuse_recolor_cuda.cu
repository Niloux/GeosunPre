#include "gpu/diffuse_recolor_cuda.h"
#include "gpu/device_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace geosun::diffuse_gpu {
static_assert(sizeof(Vec3f) == sizeof(float3) && alignof(Vec3f) == alignof(float3));

namespace {

constexpr int kBlockSize = 128;
constexpr int kNearestQuota = 8;
constexpr int kMaxVisibleObs = 24;
constexpr int kGapFillTargetObs = 12;
constexpr int kTier2TriggerObs = 6;
constexpr int kMaxTestedViews = 256;
constexpr float kTier1MaxDistSq = 25.0f * 25.0f;
constexpr float kTier2MaxDistSq = 50.0f * 50.0f;
constexpr float kMinDistSq = 0.25f * 0.25f;
constexpr float kPreFilterFwdCos = 0.18f;
// cos(79 deg) in float32, matching theta < 79 * pi / 180.
constexpr float kMinViewCos79Deg = 0.190808995f;
constexpr float kTwoViewMaxLumEv = 0.35f;
constexpr float kTwoViewMaxSrgbL1 = 0.10f;
constexpr int kDirGridSide = 20;  // 20x20 = 400 octahedral buckets (~10.1 deg spacing)
constexpr int kDirWords = (kDirGridSide * kDirGridSide + 31) / 32;  // 13 words

struct GpuCamGridPair {
  GpuCameraGrid g[2];
};

struct DirMask {
  uint32_t w[kDirWords];

  __device__ __forceinline__ void Clear() {
#pragma unroll
    for (int i = 0; i < kDirWords; ++i)
      w[i] = 0u;
  }

  // Returns true if bit `b` was ALREADY set; sets bit `b` unconditionally.
  __device__ __forceinline__ bool TestAndSet(int b) {
    const int wi = b >> 5;
    const uint32_t bit = 1u << (b & 31);
    bool was_set = false;
#pragma unroll
    for (int i = 0; i < kDirWords; ++i) {
      if (i == wi) {
        was_set = (w[i] & bit) != 0u;
        w[i] |= bit;
      }
    }
    return was_set;
  }
};

struct GpuColorObs {
  float r, g, b, lum, w, signed_err;
  float dx, dy, dz;
  uint32_t slot;
  uint32_t orig_k;
  uint16_t ui, vi;
};

__device__ __forceinline__ int OctDirBucket(float dx, float dy, float dz) {
  const float inv = 1.0f / (fabsf(dx) + fabsf(dy) + fabsf(dz) + 1e-12f);
  float ox = dx * inv;
  float oy = dy * inv;
  if (dz < 0.0f) {
    const float fx = (1.0f - fabsf(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
    const float fy = (1.0f - fabsf(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    ox = fx;
    oy = fy;
  }
  const int bx = min(max(int((ox * 0.5f + 0.5f) * float(kDirGridSide)), 0), kDirGridSide - 1);
  const int by = min(max(int((oy * 0.5f + 0.5f) * float(kDirGridSide)), 0), kDirGridSide - 1);
  return by * kDirGridSide + bx;
}

__device__ __forceinline__ uint8_t LinToSrgbU8Device(float lin) {
  const float c = fminf(fmaxf(lin, 0.0f), 1.0f);
  const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
  const int q = int(floorf(s * 255.0f + 0.5f));
  return static_cast<uint8_t>(min(max(q, 0), 255));
}

__device__ __forceinline__ bool FisheyeProject(float vx, float vy, float vz, const float* p,
                                               float& px, float& py) {
  const float r = hypotf(vx, vy);
  if (!isfinite(r) || !isfinite(vz))
    return false;
  if (r < 1e-12f) {
    if (!(vz > 0.0f))
      return false;
    px = p[2];
    py = p[3];
    return isfinite(px) && isfinite(py);
  }
  const float t = atan2f(r, vz);
  const float t2 = t * t;
  const float d = t * (1.0f + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7])))) / r;
  px = p[0] * vx * d + p[2];
  py = p[1] * vy * d + p[3];
  return isfinite(px) && isfinite(py);
}

__device__ __forceinline__ void ApplyShutter(const GpuViewMeta& vm, float s, float vx, float vy,
                                             float vz, float& ox, float& oy, float& oz) {
  const float bx = vx - s * vm.rs_disp[0];
  const float by = vy - s * vm.rs_disp[1];
  const float bz = vz - s * vm.rs_disp[2];
  const float wx = s * vm.rs_rot[0];
  const float wy = s * vm.rs_rot[1];
  const float wz = s * vm.rs_rot[2];
  const float t2 = wx * wx + wy * wy + wz * wz;
  const float theta = sqrtf(t2);
  const float a = (theta < 0.05f) ? (1.0f - t2 / 6.0f + t2 * t2 / 120.0f) : (sinf(theta) / theta);
  const float half_s = sinf(0.5f * theta);
  const float b = (theta < 0.05f) ? (0.5f - t2 / 24.0f + t2 * t2 / 720.0f)
                                  : (2.0f * half_s * half_s / t2);
  const float kx = wy * bz - wz * by;
  const float ky = wz * bx - wx * bz;
  const float kz = wx * by - wy * bx;
  const float kkx = wy * kz - wz * ky;
  const float kky = wz * kx - wx * kz;
  const float kkz = wx * ky - wy * kx;
  ox = bx + a * kx + b * kkx;
  oy = by + a * ky + b * kky;
  oz = bz + a * kz + b * kkz;
}

__device__ __forceinline__ bool ProjectPointToView(const GpuCameraGrid& cam, const GpuViewMeta& vm,
                                                   float rel_x, float rel_y, float rel_z,
                                                   float& out_u, float& out_v, float& out_dist,
                                                   float& out_cos) {
  // v = R * (X - center) == R * X + t, keeping coordinates small around camera center.
  const float vx = vm.rot[0] * rel_x + vm.rot[1] * rel_y + vm.rot[2] * rel_z;
  const float vy = vm.rot[3] * rel_x + vm.rot[4] * rel_y + vm.rot[5] * rel_z;
  const float vz = vm.rot[6] * rel_x + vm.rot[7] * rel_y + vm.rot[8] * rel_z;

  float px_x = 0.0f, px_y = 0.0f;
  float rx = vx, ry = vy, rz = vz;
  if (cam.has_motion) {
    if (!(cam.rs_axis_size > 0.0f))
      return false;
    // it = 0: s = 0 -> Apply(0, v) == v.
    if (!(vx * vx + vy * vy + vz * vz > kMinDistSq))
      return false;
    if (!FisheyeProject(vx, vy, vz, cam.params, px_x, px_y))
      return false;
    float c = cam.rs_axis ? px_y : px_x;
    float s = (c - 0.5f * cam.rs_axis_size) / cam.rs_axis_size;

    // it = 1
    ApplyShutter(vm, s, vx, vy, vz, rx, ry, rz);
    if (!(rx * rx + ry * ry + rz * rz > kMinDistSq))
      return false;
    if (!FisheyeProject(rx, ry, rz, cam.params, px_x, px_y))
      return false;
    c = cam.rs_axis ? px_y : px_x;
    s = (c - 0.5f * cam.rs_axis_size) / cam.rs_axis_size;

    // final evaluation
    ApplyShutter(vm, s, vx, vy, vz, rx, ry, rz);
  }

  const float dist = sqrtf(rx * rx + ry * ry + rz * rz);
  if (!(dist > 0.25f && dist <= 51.0f))
    return false;
  const float cos_theta = rz / dist;
  if (!(cos_theta > kMinViewCos79Deg))
    return false;
  if (!FisheyeProject(rx, ry, rz, cam.params, px_x, px_y))
    return false;

  const float u = px_x * cam.scale_x - 0.5f;
  const float v_coord = px_y * cam.scale_y - 0.5f;
  if (!(u >= 1.5f && u < float(cam.width) - 2.5f && v_coord >= 1.5f &&
        v_coord < float(cam.height) - 2.5f))
    return false;

  out_u = u;
  out_v = v_coord;
  out_dist = dist;
  out_cos = fmaxf(0.05f, cos_theta);
  return true;
}

__device__ __forceinline__ float3 ComputeObsNormalWorldDevice(
    const GpuViewMeta& vm, const uint16_t* __restrict__ depth_base,
    const float3* __restrict__ cam_rays, const uint8_t* __restrict__ cam_ray_valid, int ui,
    int vi) {
  if (ui <= 0 || ui + 1 >= vm.width || vi <= 0 || vi + 1 >= vm.height || !cam_rays ||
      !cam_ray_valid)
    return make_float3(0.0f, 0.0f, 0.0f);
  const size_t w = size_t(vm.width);
  const size_t idx = size_t(vi) * w + size_t(ui);
  const size_t il = idx - 1, ir = idx + 1;
  const size_t iu = idx - w, id = idx + w;
  if (!cam_ray_valid[idx] || !cam_ray_valid[il] || !cam_ray_valid[ir] || !cam_ray_valid[iu] ||
      !cam_ray_valid[id])
    return make_float3(0.0f, 0.0f, 0.0f);
  const float d0 = float(depth_base[idx]) * 0.001f;
  const float dl = float(depth_base[il]) * 0.001f;
  const float dr = float(depth_base[ir]) * 0.001f;
  const float du = float(depth_base[iu]) * 0.001f;
  const float dd = float(depth_base[id]) * 0.001f;
  if (d0 <= 0.25f || dl <= 0.25f || dr <= 0.25f || du <= 0.25f || dd <= 0.25f)
    return make_float3(0.0f, 0.0f, 0.0f);
  const float jump_tol = 0.08f * d0 + 0.04f;
  const float max_jump =
      fmaxf(fmaxf(fabsf(dl - d0), fabsf(dr - d0)), fmaxf(fabsf(du - d0), fabsf(dd - d0)));
  if (max_jump > jump_tol)
    return make_float3(0.0f, 0.0f, 0.0f);

  const float3 r0 = cam_rays[idx];
  const float3 rl = cam_rays[il];
  const float3 rr = cam_rays[ir];
  const float3 ru = cam_rays[iu];
  const float3 rd = cam_rays[id];
  const float3 pc = make_float3(r0.x * d0, r0.y * d0, r0.z * d0);
  const float3 ex = make_float3(rr.x * dr - rl.x * dl, rr.y * dr - rl.y * dl,
                                rr.z * dr - rl.z * dl);
  const float3 ey = make_float3(rd.x * dd - ru.x * du, rd.y * dd - ru.y * du,
                                rd.z * dd - ru.z * du);
  float nx = ex.y * ey.z - ex.z * ey.y;
  float ny = ex.z * ey.x - ex.x * ey.z;
  float nz = ex.x * ey.y - ex.y * ey.x;
  const float n_len = sqrtf(nx * nx + ny * ny + nz * nz);
  if (n_len <= 1e-8f)
    return make_float3(0.0f, 0.0f, 0.0f);
  const float inv_n = 1.0f / n_len;
  nx *= inv_n;
  ny *= inv_n;
  nz *= inv_n;
  if (nx * (-pc.x) + ny * (-pc.y) + nz * (-pc.z) < 0.0f) {
    nx = -nx;
    ny = -ny;
    nz = -nz;
  }
  const float pc_inv = rsqrtf(pc.x * pc.x + pc.y * pc.y + pc.z * pc.z + 1e-24f);
  if ((nx * (-pc.x) + ny * (-pc.y) + nz * (-pc.z)) * pc_inv < 0.20f)
    return make_float3(0.0f, 0.0f, 0.0f);

  // World normal = R^T * n_cam.
  float wx = vm.rot[0] * nx + vm.rot[3] * ny + vm.rot[6] * nz;
  float wy = vm.rot[1] * nx + vm.rot[4] * ny + vm.rot[7] * nz;
  float wz = vm.rot[2] * nx + vm.rot[5] * ny + vm.rot[8] * nz;
  const float w_inv = rsqrtf(wx * wx + wy * wy + wz * wz + 1e-24f);
  return make_float3(wx * w_inv, wy * w_inv, wz * w_inv);
}

__global__ void RecolorSubCellsKernel(
    const float3* __restrict__ points_xyz, const GpuSubCell* __restrict__ subcells,
    const GpuWorkTile* __restrict__ work_tiles, uint32_t work_tile_count,
    const uint32_t* __restrict__ t1_slots, const float* __restrict__ t1_dists,
    const uint32_t* __restrict__ t2_slots, const GpuViewMeta* __restrict__ views,
    const uint16_t* __restrict__ all_depth_mm, const uint8_t* __restrict__ all_weight,
    const uint8_t* __restrict__ all_srgb, const float* __restrict__ srgb_lut,
    const float3* __restrict__ cam_rays0, const uint8_t* __restrict__ cam_valid0,
    const float3* __restrict__ cam_rays1, const uint8_t* __restrict__ cam_valid1,
    GpuCamGridPair cam_grids, uint8_t* __restrict__ out_rgb, uint8_t* __restrict__ out_status) {
  const uint32_t tile_idx = blockIdx.x;
  if (tile_idx >= work_tile_count)
    return;
  const GpuWorkTile wt = work_tiles[tile_idx];
  if (threadIdx.x >= wt.pt_count)
    return;

  const uint32_t pt_idx = wt.pt_begin + threadIdx.x;
  const float3 pt = points_xyz[pt_idx];
  if (!isfinite(pt.x) || !isfinite(pt.y) || !isfinite(pt.z)) {
    out_status[pt_idx] = 0u;
    return;
  }
  const GpuSubCell sc = subcells[wt.subcell_id];

  // Phase 1: exact nearest K views within Tier-1 (<= 25 m) using center-distance early stop.
  float top8_d2[kNearestQuota];
  uint32_t top8_pos[kNearestQuota];
  int top8_count = 0;
#pragma unroll
  for (int i = 0; i < kNearestQuota; ++i) {
    top8_d2[i] = 1e30f;
    top8_pos[i] = 0xFFFFFFFFu;
  }
  float stop_dist_center = 1e30f;
  for (uint32_t pos = sc.t1_begin; pos < sc.t1_end; ++pos) {
    if (top8_count == kNearestQuota && t1_dists[pos] > stop_dist_center)
      break;
    const uint32_t slot = t1_slots[pos];
    const GpuViewMeta vm = views[slot];
    const float dx = vm.center[0] - pt.x;
    const float dy = vm.center[1] - pt.y;
    const float dz = vm.center[2] - pt.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (!(d2 >= kMinDistSq && d2 <= kTier1MaxDistSq))
      continue;
    const float neg_dot = -(dx * vm.fwd[0] + dy * vm.fwd[1] + dz * vm.fwd[2]);
    if (!(neg_dot > kPreFilterFwdCos * sqrtf(d2)))
      continue;
    if (top8_count < kNearestQuota || d2 < top8_d2[kNearestQuota - 1]) {
      int ins = (top8_count < kNearestQuota) ? top8_count++ : (kNearestQuota - 1);
      while (ins > 0 && d2 < top8_d2[ins - 1]) {
        top8_d2[ins] = top8_d2[ins - 1];
        top8_pos[ins] = top8_pos[ins - 1];
        --ins;
      }
      top8_d2[ins] = d2;
      top8_pos[ins] = pos;
      if (top8_count == kNearestQuota)
        stop_dist_center = sqrtf(top8_d2[kNearestQuota - 1]) + kSubCellHalfDiagM + 0.05f;
    }
  }

  GpuColorObs obs[kMaxVisibleObs];
  int obs_count = 0;
  int tested_count = 0;

  auto test_view = [&](uint32_t slot, const GpuViewMeta& vm, float dx, float dy, float dz,
                       float inv_d) {
    ++tested_count;
    const GpuCameraGrid& cam = cam_grids.g[vm.camera_id];
    float u = 0.0f, v_coord = 0.0f, d_proj = 0.0f, cos_theta = 0.0f;
    if (!ProjectPointToView(cam, vm, -dx, -dy, -dz, u, v_coord, d_proj, cos_theta))
      return;

    const int x0 = int(floorf(u));
    const int y0 = int(floorf(v_coord));
    if (x0 < 0 || y0 < 0 || x0 + 1 >= vm.width || y0 + 1 >= vm.height)
      return;

    const size_t w = size_t(vm.width);
    const size_t base = size_t(vm.pixel_offset);
    const size_t w00_idx = base + size_t(y0) * w + size_t(x0);
    const size_t w10_idx = w00_idx + 1;
    const size_t w01_idx = w00_idx + w;
    const size_t w11_idx = w01_idx + 1;
    if (all_weight[w00_idx] < 64u || all_weight[w10_idx] < 64u || all_weight[w01_idx] < 64u ||
        all_weight[w11_idx] < 64u)
      return;

    const int ui = int(floorf(u + 0.5f));
    const int vi = int(floorf(v_coord + 0.5f));
    const size_t nidx = base + size_t(vi) * w + size_t(ui);
    const uint8_t w_u8 = all_weight[nidx];
    if (w_u8 < 64u)
      return;

    const float fx = u - float(x0);
    const float fy = v_coord - float(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const float d00 = float(all_depth_mm[w00_idx]) * 0.001f;
    const float d10 = float(all_depth_mm[w10_idx]) * 0.001f;
    const float d01 = float(all_depth_mm[w01_idx]) * 0.001f;
    const float d11 = float(all_depth_mm[w11_idx]) * 0.001f;

    float d_j = 0.0f;
    float step_d = 0.0f;
    const float c_min = fminf(fminf(d00, d10), fminf(d01, d11));
    const float c_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (c_min > 0.25f && (c_max - c_min) <= fmaxf(0.15f, 0.08f * c_min)) {
      d_j = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
    } else {
      d_j = float(all_depth_mm[nidx]) * 0.001f;
      if (d_j <= 0.25f)
        return;
      if (ui > 0 && ui + 1 < vm.width && vi > 0 && vi + 1 < vm.height) {
        const float dl = float(all_depth_mm[nidx - 1]) * 0.001f;
        const float dr = float(all_depth_mm[nidx + 1]) * 0.001f;
        const float du = float(all_depth_mm[nidx - w]) * 0.001f;
        const float dd = float(all_depth_mm[nidx + w]) * 0.001f;
        if (dl > 0.25f && dr > 0.25f && du > 0.25f && dd > 0.25f) {
          const float local_step = fmaxf(0.5f * fabsf(dr - dl), 0.5f * fabsf(dd - du));
          if (local_step <= 0.12f * d_j + 0.05f)
            step_d = fminf(local_step, 0.08f);
        }
      }
    }

    const float signed_err = d_proj - d_j;
    const float occ_tol = fmaxf(0.05f, 0.03f * d_proj) + 0.5f * step_d;
    const float fg_tol = fmaxf(0.10f, 0.05f * d_proj) + 0.5f * step_d;
    if (signed_err > occ_tol || -signed_err > fg_tol)
      return;

    const float rgb_depth_tol = fmaxf(0.15f, 0.08f * d_proj);
    const size_t c_idx[4] = {w00_idx, w10_idx, w01_idx, w11_idx};
    const float c_d[4] = {d00, d10, d01, d11};
    const float c_w[4] = {w00, w10, w01, w11};
    float r_lin = 0.0f, g_lin = 0.0f, b_lin = 0.0f, w_sum = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (c_d[q] > 0.25f && fabsf(c_d[q] - d_proj) <= rgb_depth_tol) {
        const size_t p3 = c_idx[q] * 3u;
        r_lin += c_w[q] * srgb_lut[all_srgb[p3 + 0]];
        g_lin += c_w[q] * srgb_lut[all_srgb[p3 + 1]];
        b_lin += c_w[q] * srgb_lut[all_srgb[p3 + 2]];
        w_sum += c_w[q];
      }
    }
    if (w_sum > 1e-5f) {
      const float inv = 1.0f / w_sum;
      r_lin *= inv;
      g_lin *= inv;
      b_lin *= inv;
    } else {
      const size_t p3 = nidx * 3u;
      r_lin = srgb_lut[all_srgb[p3 + 0]];
      g_lin = srgb_lut[all_srgb[p3 + 1]];
      b_lin = srgb_lut[all_srgb[p3 + 2]];
    }

    const float lum = 0.2126f * r_lin + 0.7152f * g_lin + 0.0722f * b_lin;
    const float w_obs = (float(w_u8) * (1.0f / 255.0f)) * cos_theta / fmaxf(1.0f, d_proj * d_proj);
    if (w_obs > 0.0f && obs_count < kMaxVisibleObs) {
      GpuColorObs& o = obs[obs_count++];
      o.r = r_lin;
      o.g = g_lin;
      o.b = b_lin;
      o.lum = lum;
      o.w = w_obs;
      o.signed_err = signed_err;
      o.dx = dx * inv_d;
      o.dy = dy * inv_d;
      o.dz = dz * inv_d;
      o.slot = slot;
      o.orig_k = vm.orig_k;
      o.ui = uint16_t(ui);
      o.vi = uint16_t(vi);
    }
  };

  auto is_top8 = [&](uint32_t pos) -> bool {
#pragma unroll
    for (int i = 0; i < kNearestQuota; ++i) {
      if (i < top8_count && top8_pos[i] == pos)
        return true;
    }
    return false;
  };

  DirMask dir_mask;
  dir_mask.Clear();

  // Execute Phase 1 tests (exact nearest K views).
  for (int i = 0; i < top8_count && obs_count < kMaxVisibleObs && tested_count < kMaxTestedViews;
       ++i) {
    const uint32_t slot = t1_slots[top8_pos[i]];
    const GpuViewMeta vm = views[slot];
    const float dx = vm.center[0] - pt.x;
    const float dy = vm.center[1] - pt.y;
    const float dz = vm.center[2] - pt.z;
    const float inv_d = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-24f);
    dir_mask.TestAndSet(OctDirBucket(dx * inv_d, dy * inv_d, dz * inv_d));
    test_view(slot, vm, dx, dy, dz, inv_d);
  }

  const DirMask phase1_mask = dir_mask;

  // Phase 2: angularly diverse sweep across remaining Tier-1 candidates.
  for (uint32_t pos = sc.t1_begin;
       pos < sc.t1_end && obs_count < kMaxVisibleObs && tested_count < kMaxTestedViews; ++pos) {
    if (is_top8(pos))
      continue;
    const uint32_t slot = t1_slots[pos];
    const GpuViewMeta vm = views[slot];
    const float dx = vm.center[0] - pt.x;
    const float dy = vm.center[1] - pt.y;
    const float dz = vm.center[2] - pt.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (!(d2 >= kMinDistSq && d2 <= kTier1MaxDistSq))
      continue;
    const float inv_d = rsqrtf(d2);
    const float neg_dot = -(dx * vm.fwd[0] + dy * vm.fwd[1] + dz * vm.fwd[2]);
    if (!(neg_dot * inv_d > kPreFilterFwdCos))
      continue;
    const int b = OctDirBucket(dx * inv_d, dy * inv_d, dz * inv_d);
    if (!dir_mask.TestAndSet(b))
      test_view(slot, vm, dx, dy, dz, inv_d);
  }

  // Phase 3: dense gap fill in Tier-1 if underfilled.
  // Because Phase 2 finished the whole scan whenever obs_count < kGapFillTargetObs and
  // tested_count < kMaxTestedViews, replaying `seen_mask` from `phase1_mask` skips every
  // Phase-2-tested view with zero tested_flag memory.
  if (obs_count < kGapFillTargetObs && tested_count < kMaxTestedViews) {
    DirMask seen_mask = phase1_mask;
    for (uint32_t pos = sc.t1_begin;
         pos < sc.t1_end && obs_count < kGapFillTargetObs && tested_count < kMaxTestedViews;
         ++pos) {
      if (is_top8(pos))
        continue;
      const uint32_t slot = t1_slots[pos];
      const GpuViewMeta vm = views[slot];
      const float dx = vm.center[0] - pt.x;
      const float dy = vm.center[1] - pt.y;
      const float dz = vm.center[2] - pt.z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (!(d2 >= kMinDistSq && d2 <= kTier1MaxDistSq))
        continue;
      const float inv_d = rsqrtf(d2);
      const float neg_dot = -(dx * vm.fwd[0] + dy * vm.fwd[1] + dz * vm.fwd[2]);
      if (!(neg_dot * inv_d > kPreFilterFwdCos))
        continue;
      const int b = OctDirBucket(dx * inv_d, dy * inv_d, dz * inv_d);
      if (!seen_mask.TestAndSet(b))
        continue;  // already tested during Phase 2
      test_view(slot, vm, dx, dy, dz, inv_d);
    }
  }

  // Phase 4: Tier-2 (25..50 m) outer shell, queried only when Tier-1 yields < kTier2TriggerObs.
  if (obs_count < kTier2TriggerObs && tested_count < kMaxTestedViews && sc.t2_begin < sc.t2_end) {
    const DirMask tier2_init_mask = dir_mask;
    for (uint32_t pos = sc.t2_begin;
         pos < sc.t2_end && obs_count < kGapFillTargetObs && tested_count < kMaxTestedViews;
         ++pos) {
      const uint32_t slot = t2_slots[pos];
      const GpuViewMeta vm = views[slot];
      const float dx = vm.center[0] - pt.x;
      const float dy = vm.center[1] - pt.y;
      const float dz = vm.center[2] - pt.z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (!(d2 > kTier1MaxDistSq && d2 <= kTier2MaxDistSq))
        continue;
      const float inv_d = rsqrtf(d2);
      const float neg_dot = -(dx * vm.fwd[0] + dy * vm.fwd[1] + dz * vm.fwd[2]);
      if (!(neg_dot * inv_d > kPreFilterFwdCos))
        continue;
      const int b = OctDirBucket(dx * inv_d, dy * inv_d, dz * inv_d);
      if (!dir_mask.TestAndSet(b))
        test_view(slot, vm, dx, dy, dz, inv_d);
    }
    if (obs_count < kGapFillTargetObs && tested_count < kMaxTestedViews) {
      DirMask seen_mask = tier2_init_mask;
      for (uint32_t pos = sc.t2_begin;
           pos < sc.t2_end && obs_count < kGapFillTargetObs && tested_count < kMaxTestedViews;
           ++pos) {
        const uint32_t slot = t2_slots[pos];
        const GpuViewMeta vm = views[slot];
        const float dx = vm.center[0] - pt.x;
        const float dy = vm.center[1] - pt.y;
        const float dz = vm.center[2] - pt.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 > kTier1MaxDistSq && d2 <= kTier2MaxDistSq))
          continue;
        const float inv_d = rsqrtf(d2);
        const float neg_dot = -(dx * vm.fwd[0] + dy * vm.fwd[1] + dz * vm.fwd[2]);
        if (!(neg_dot * inv_d > kPreFilterFwdCos))
          continue;
        const int b = OctDirBucket(dx * inv_d, dy * inv_d, dz * inv_d);
        if (!seen_mask.TestAndSet(b))
          continue;  // already tested during Tier-2 Phase 2
        test_view(slot, vm, dx, dy, dz, inv_d);
      }
    }
  }

  if (obs_count < 2) {
    out_status[pt_idx] = 0u;
    return;
  }

  // Phase 5: opposing-hemisphere split + on-demand normal filtering.
  bool has_opposing = false;
  for (int a = 0; a < obs_count && !has_opposing; ++a) {
    for (int b = a + 1; b < obs_count; ++b) {
      if (obs[a].dx * obs[b].dx + obs[a].dy * obs[b].dy + obs[a].dz * obs[b].dz < -0.25f) {
        has_opposing = true;
        break;
      }
    }
  }

  bool split_applied = false;
  if (has_opposing) {
    auto obs_score = [](const GpuColorObs& o) {
      return o.w * expf(-fmaxf(0.0f, o.signed_err) / 0.02f - fmaxf(0.0f, -o.signed_err) / 0.08f);
    };
    int best_anchor = 0;
    float best_anchor_score = -1.0f;
    for (int i = 0; i < obs_count; ++i) {
      const float sc_val = obs_score(obs[i]);
      if (sc_val > best_anchor_score) {
        best_anchor_score = sc_val;
        best_anchor = i;
      }
    }
    const float ax = obs[best_anchor].dx;
    const float ay = obs[best_anchor].dy;
    const float az = obs[best_anchor].dz;
    float score_a = 0.0f, score_b = 0.0f;
    for (int i = 0; i < obs_count; ++i) {
      const float dp = obs[i].dx * ax + obs[i].dy * ay + obs[i].dz * az;
      const float sc_val = obs_score(obs[i]);
      if (dp >= 0.15f)
        score_a += sc_val;
      else if (dp <= -0.15f)
        score_b += sc_val;
    }
    const bool keep_a = (score_a >= score_b);
    int win_n = 0;
    for (int i = 0; i < obs_count; ++i) {
      const float dp = obs[i].dx * ax + obs[i].dy * ay + obs[i].dz * az;
      if ((keep_a && dp >= 0.15f) || (!keep_a && dp <= -0.15f)) {
        if (win_n != i)
          obs[win_n] = obs[i];
        ++win_n;
      }
    }
    float3 win_normals[kMaxVisibleObs];
    float n_sum_x = 0.0f, n_sum_y = 0.0f, n_sum_z = 0.0f;
    for (int i = 0; i < win_n; ++i) {
      const GpuViewMeta vm = views[obs[i].slot];
      const float3* rays = (vm.camera_id == 0u) ? cam_rays0 : cam_rays1;
      const uint8_t* valid = (vm.camera_id == 0u) ? cam_valid0 : cam_valid1;
      const float3 nw = ComputeObsNormalWorldDevice(
          vm, all_depth_mm + size_t(vm.pixel_offset), rays, valid, int(obs[i].ui), int(obs[i].vi));
      win_normals[i] = nw;
      if (nw.x * nw.x + nw.y * nw.y + nw.z * nw.z > 0.25f) {
        n_sum_x += obs[i].w * nw.x;
        n_sum_y += obs[i].w * nw.y;
        n_sum_z += obs[i].w * nw.z;
      }
    }
    const float n_sum_sq = n_sum_x * n_sum_x + n_sum_y * n_sum_y + n_sum_z * n_sum_z;
    if (n_sum_sq > 1e-8f) {
      const float inv_n = rsqrtf(n_sum_sq);
      const float ndx = n_sum_x * inv_n;
      const float ndy = n_sum_y * inv_n;
      const float ndz = n_sum_z * inv_n;
      int keep = 0;
      for (int i = 0; i < win_n; ++i) {
        const float3 nw = win_normals[i];
        if (nw.x * nw.x + nw.y * nw.y + nw.z * nw.z > 0.25f &&
            (nw.x * ndx + nw.y * ndy + nw.z * ndz) < 0.25f)
          continue;
        if (keep != i)
          obs[keep] = obs[i];
        ++keep;
      }
      win_n = keep;
    }
    obs_count = win_n;
    split_applied = true;
  }

  if (obs_count < 2) {
    out_status[pt_idx] = 0u;
    return;
  }

  if (!split_applied && obs_count == 2) {
    const float l0 = fmaxf(obs[0].lum, 1e-4f);
    const float l1 = fmaxf(obs[1].lum, 1e-4f);
    if (fabsf(log2f(l0 / l1)) > kTwoViewMaxLumEv) {
      out_status[pt_idx] = 0u;
      return;
    }
    const float dr = fabsf(float(LinToSrgbU8Device(obs[0].r)) - float(LinToSrgbU8Device(obs[1].r)));
    const float dg = fabsf(float(LinToSrgbU8Device(obs[0].g)) - float(LinToSrgbU8Device(obs[1].g)));
    const float db = fabsf(float(LinToSrgbU8Device(obs[0].b)) - float(LinToSrgbU8Device(obs[1].b)));
    if ((dr + dg + db) / (3.0f * 255.0f) > kTwoViewMaxSrgbL1) {
      out_status[pt_idx] = 0u;
      return;
    }
    const float tw = obs[0].w + obs[1].w;
    if (!(tw > 0.0f)) {
      out_status[pt_idx] = 0u;
      return;
    }
    const float sr = (obs[0].w * obs[0].r + obs[1].w * obs[1].r) / tw;
    const float sg = (obs[0].w * obs[0].g + obs[1].w * obs[1].g) / tw;
    const float sb = (obs[0].w * obs[0].b + obs[1].w * obs[1].b) / tw;
    out_rgb[size_t(pt_idx) * 3u + 0u] = LinToSrgbU8Device(sr);
    out_rgb[size_t(pt_idx) * 3u + 1u] = LinToSrgbU8Device(sg);
    out_rgb[size_t(pt_idx) * 3u + 2u] = LinToSrgbU8Device(sb);
    out_status[pt_idx] = kStatusTwoViewBit | 2u;
    return;
  }

  // Sort obs[0..obs_count-1] by (lum, orig_k) ascending (obs_count <= 24).
  for (int i = 1; i < obs_count; ++i) {
    const GpuColorObs key = obs[i];
    int j = i - 1;
    while (j >= 0 &&
           (obs[j].lum > key.lum || (obs[j].lum == key.lum && obs[j].orig_k > key.orig_k))) {
      obs[j + 1] = obs[j];
      --j;
    }
    obs[j + 1] = key;
  }

  float total_w = 0.0f;
  for (int i = 0; i < obs_count; ++i)
    total_w += obs[i].w;
  if (!(total_w > 0.0f)) {
    out_status[pt_idx] = 0u;
    return;
  }

  const float lo_w = 0.25f * total_w;
  const float hi_w = 0.65f * total_w;
  float cum = 0.0f;
  float sum_w = 0.0f, sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
  for (int i = 0; i < obs_count; ++i) {
    const float next = cum + obs[i].w;
    const float overlap = fminf(next, hi_w) - fmaxf(cum, lo_w);
    if (overlap > 0.0f) {
      sum_w += overlap;
      sum_r += overlap * obs[i].r;
      sum_g += overlap * obs[i].g;
      sum_b += overlap * obs[i].b;
    }
    cum = next;
  }
  if (!(sum_w > 0.0f)) {
    out_status[pt_idx] = 0u;
    return;
  }

  out_rgb[size_t(pt_idx) * 3u + 0u] = LinToSrgbU8Device(sum_r / sum_w);
  out_rgb[size_t(pt_idx) * 3u + 1u] = LinToSrgbU8Device(sum_g / sum_w);
  out_rgb[size_t(pt_idx) * 3u + 2u] = LinToSrgbU8Device(sum_b / sum_w);
  out_status[pt_idx] = static_cast<uint8_t>(min(obs_count, 64));
}

template <class T>
void EnsureBuffer(std::unique_ptr<DeviceBuffer>& buf, size_t count) {
  const size_t needed = std::max<size_t>(1u, count) * sizeof(T);
  if (!buf || buf->bytes < needed) {
    buf.reset();
    buf = std::make_unique<DeviceBuffer>(needed);
  }
}

}  // namespace

struct GpuDiffuseRecolorer::Impl {
  GpuCamGridPair cam_grids{};
  std::unique_ptr<DeviceBuffer> d_srgb_lut;
  std::unique_ptr<DeviceBuffer> d_cam_rays[2];
  std::unique_ptr<DeviceBuffer> d_cam_valid[2];

  // View pixel pool (depth_mm, weight, srgb) + view metadata.
  std::vector<GpuViewMeta> host_slot_metas;
  std::unique_ptr<DeviceBuffer> d_views;
  std::unique_ptr<DeviceBuffer> d_depth_mm;
  std::unique_ptr<DeviceBuffer> d_weight;
  std::unique_ptr<DeviceBuffer> d_srgb;

  // Reusable batch scratch buffers.
  std::unique_ptr<DeviceBuffer> d_points;
  std::unique_ptr<DeviceBuffer> d_subcells;
  std::unique_ptr<DeviceBuffer> d_work_tiles;
  std::unique_ptr<DeviceBuffer> d_t1_slots;
  std::unique_ptr<DeviceBuffer> d_t1_dists;
  std::unique_ptr<DeviceBuffer> d_t2_slots;
  std::unique_ptr<DeviceBuffer> d_out_rgb;
  std::unique_ptr<DeviceBuffer> d_out_status;

  // Declared last so reverse-order destruction synchronizes and destroys the stream before freeing
  // any DeviceBuffer or host staging storage.
  ComputeStream stream;
};

GpuDiffuseRecolorer::GpuDiffuseRecolorer(
    const std::array<GpuCameraGrid, 2>& grids, const std::array<std::vector<Vec3f>, 2>& cam_rays,
    const std::array<std::vector<uint8_t>, 2>& cam_ray_valid, uint32_t total_views,
    uint32_t max_view_slots_override)
    : impl_(std::make_unique<Impl>()) {
  EnsureCudaDeviceOnCurrentThread();
  impl_->cam_grids.g[0] = grids[0];
  impl_->cam_grids.g[1] = grids[1];

  const size_t px0 = (grids[0].width > 0 && grids[0].height > 0)
                         ? size_t(grids[0].width) * size_t(grids[0].height)
                         : 0u;
  const size_t px1 = (grids[1].width > 0 && grids[1].height > 0)
                         ? size_t(grids[1].width) * size_t(grids[1].height)
                         : 0u;
  slot_stride_px_ = std::max(px0, px1);

  // Upload IEC 61966-2-1 sRGB -> linear LUT (1 KB).
  std::array<float, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const float c = float(i) / 255.0f;
    lut[size_t(i)] = (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
  }
  impl_->d_srgb_lut = std::make_unique<DeviceBuffer>(sizeof(lut));
  CopyH2DAsync(impl_->d_srgb_lut->data, lut.data(), sizeof(lut), impl_->stream.Handle());

  for (int c = 0; c < 2; ++c) {
    if (!cam_rays[c].empty() && cam_rays[c].size() == cam_ray_valid[c].size()) {
      impl_->d_cam_rays[c] = std::make_unique<DeviceBuffer>(cam_rays[c].size() * sizeof(Vec3f));
      impl_->d_cam_valid[c] = std::make_unique<DeviceBuffer>(cam_ray_valid[c].size());
      CopyH2DAsync(impl_->d_cam_rays[c]->data, cam_rays[c].data(),
                   cam_rays[c].size() * sizeof(Vec3f), impl_->stream.Handle());
      CopyH2DAsync(impl_->d_cam_valid[c]->data, cam_ray_valid[c].data(), cam_ray_valid[c].size(),
                   impl_->stream.Handle());
    }
  }

  if (total_views == 0 || slot_stride_px_ == 0) {
    slot_capacity_ = 0;
    all_views_fit_ = true;
    impl_->stream.Synchronize();
    return;
  }

  const size_t bytes_per_slot = slot_stride_px_ * 6u + sizeof(GpuViewMeta);
  const DeviceMemoryInfo mem = QueryDeviceMemory();
  const size_t reserve = std::max<size_t>(1024ULL << 20, mem.total_bytes / 6u);
  const size_t usable = (mem.free_bytes > reserve) ? ((mem.free_bytes - reserve) * 3u / 4u) : 0u;
  constexpr size_t kMaxPoolBytes = 8ULL << 30;  // cap pool at 8 GiB even on 24+ GiB GPUs
  const size_t pool_budget = std::min(usable, kMaxPoolBytes);
  uint32_t max_slots =
      static_cast<uint32_t>(std::min<size_t>(total_views, pool_budget / bytes_per_slot));
  if (max_view_slots_override > 0)
    max_slots = std::min(max_slots, max_view_slots_override);

  slot_capacity_ = max_slots;
  all_views_fit_ = (slot_capacity_ >= total_views);
  if (slot_capacity_ > 0) {
    const size_t pool_pixels = size_t(slot_capacity_) * slot_stride_px_;
    impl_->host_slot_metas.resize(slot_capacity_);
    impl_->d_views = std::make_unique<DeviceBuffer>(size_t(slot_capacity_) * sizeof(GpuViewMeta));
    impl_->d_depth_mm = std::make_unique<DeviceBuffer>(pool_pixels * sizeof(uint16_t));
    impl_->d_weight = std::make_unique<DeviceBuffer>(pool_pixels);
    impl_->d_srgb = std::make_unique<DeviceBuffer>(pool_pixels * 3u);
  }
  impl_->stream.Synchronize();
}

GpuDiffuseRecolorer::~GpuDiffuseRecolorer() = default;

void GpuDiffuseRecolorer::UploadAllViewsContiguous(const GpuViewMeta* metas, uint32_t num_views,
                                                   const uint16_t* depth_mm,
                                                   const uint8_t* weight, const uint8_t* srgb,
                                                   size_t total_pixels) {
  if (num_views == 0)
    return;
  if (!all_views_fit_ || num_views > slot_capacity_ ||
      total_pixels > size_t(slot_capacity_) * slot_stride_px_) {
    throw std::runtime_error("UploadAllViewsContiguous exceeds GPU diffuse view pool capacity");
  }
  EnsureCudaDeviceOnCurrentThread();
  CopyH2DAsync(impl_->d_views->data, metas, size_t(num_views) * sizeof(GpuViewMeta),
               impl_->stream.Handle());
  CopyH2DAsync(impl_->d_depth_mm->data, depth_mm, total_pixels * sizeof(uint16_t),
               impl_->stream.Handle());
  CopyH2DAsync(impl_->d_weight->data, weight, total_pixels, impl_->stream.Handle());
  CopyH2DAsync(impl_->d_srgb->data, srgb, total_pixels * 3u, impl_->stream.Handle());
}

void GpuDiffuseRecolorer::Synchronize() {
  EnsureCudaDeviceOnCurrentThread();
  impl_->stream.Synchronize();
}

void GpuDiffuseRecolorer::UploadViewSlot(uint32_t slot, const GpuViewMeta& meta,
                                         const uint16_t* depth_mm, const uint8_t* weight,
                                         const uint8_t* srgb, size_t num_pixels) {
  if (slot >= slot_capacity_ || num_pixels > slot_stride_px_)
    throw std::runtime_error("UploadViewSlot out of bounds");
  EnsureCudaDeviceOnCurrentThread();
  const size_t pix_off = size_t(slot) * slot_stride_px_;
  GpuViewMeta& slot_meta = impl_->host_slot_metas[slot];
  slot_meta = meta;
  slot_meta.pixel_offset = static_cast<uint64_t>(pix_off);
  CopyH2DAsync(static_cast<GpuViewMeta*>(impl_->d_views->data) + slot, &slot_meta,
               sizeof(GpuViewMeta), impl_->stream.Handle());
  CopyH2DAsync(static_cast<uint16_t*>(impl_->d_depth_mm->data) + pix_off, depth_mm,
               num_pixels * sizeof(uint16_t), impl_->stream.Handle());
  CopyH2DAsync(static_cast<uint8_t*>(impl_->d_weight->data) + pix_off, weight, num_pixels,
               impl_->stream.Handle());
  CopyH2DAsync(static_cast<uint8_t*>(impl_->d_srgb->data) + pix_off * 3u, srgb, num_pixels * 3u,
               impl_->stream.Handle());
}

void GpuDiffuseRecolorer::RecolorBatch(const Vec3f* points_xyz, uint32_t point_count,
                                       const GpuSubCell* subcells, uint32_t subcell_count,
                                       const GpuWorkTile* work_tiles, uint32_t work_tile_count,
                                       const uint32_t* t1_slots, const float* t1_dists,
                                       uint32_t t1_count, const uint32_t* t2_slots,
                                       uint32_t t2_count, uint8_t* out_rgb, uint8_t* out_status) {
  if (point_count == 0 || work_tile_count == 0)
    return;
  if (slot_capacity_ == 0)
    throw std::runtime_error("GpuDiffuseRecolorer has zero view pool capacity");
  EnsureCudaDeviceOnCurrentThread();

  EnsureBuffer<Vec3f>(impl_->d_points, point_count);
  EnsureBuffer<GpuSubCell>(impl_->d_subcells, subcell_count);
  EnsureBuffer<GpuWorkTile>(impl_->d_work_tiles, work_tile_count);
  EnsureBuffer<uint32_t>(impl_->d_t1_slots, t1_count);
  EnsureBuffer<float>(impl_->d_t1_dists, t1_count);
  EnsureBuffer<uint32_t>(impl_->d_t2_slots, t2_count);
  EnsureBuffer<uint8_t>(impl_->d_out_rgb, size_t(point_count) * 3u);
  EnsureBuffer<uint8_t>(impl_->d_out_status, point_count);

  const StreamHandle s = impl_->stream.Handle();
  CopyH2DAsync(impl_->d_points->data, points_xyz, size_t(point_count) * sizeof(Vec3f), s);
  CopyH2DAsync(impl_->d_subcells->data, subcells, size_t(subcell_count) * sizeof(GpuSubCell), s);
  CopyH2DAsync(impl_->d_work_tiles->data, work_tiles,
               size_t(work_tile_count) * sizeof(GpuWorkTile), s);
  if (t1_count > 0) {
    CopyH2DAsync(impl_->d_t1_slots->data, t1_slots, size_t(t1_count) * sizeof(uint32_t), s);
    CopyH2DAsync(impl_->d_t1_dists->data, t1_dists, size_t(t1_count) * sizeof(float), s);
  }
  if (t2_count > 0) {
    CopyH2DAsync(impl_->d_t2_slots->data, t2_slots, size_t(t2_count) * sizeof(uint32_t), s);
  }

  RecolorSubCellsKernel<<<work_tile_count, kBlockSize, 0, ToCudaStream(s)>>>(
      static_cast<const float3*>(impl_->d_points->data),
      static_cast<const GpuSubCell*>(impl_->d_subcells->data),
      static_cast<const GpuWorkTile*>(impl_->d_work_tiles->data), work_tile_count,
      static_cast<const uint32_t*>(impl_->d_t1_slots->data),
      static_cast<const float*>(impl_->d_t1_dists->data),
      static_cast<const uint32_t*>(impl_->d_t2_slots->data),
      static_cast<const GpuViewMeta*>(impl_->d_views->data),
      static_cast<const uint16_t*>(impl_->d_depth_mm->data),
      static_cast<const uint8_t*>(impl_->d_weight->data),
      static_cast<const uint8_t*>(impl_->d_srgb->data),
      static_cast<const float*>(impl_->d_srgb_lut->data),
      impl_->d_cam_rays[0] ? static_cast<const float3*>(impl_->d_cam_rays[0]->data) : nullptr,
      impl_->d_cam_valid[0] ? static_cast<const uint8_t*>(impl_->d_cam_valid[0]->data) : nullptr,
      impl_->d_cam_rays[1] ? static_cast<const float3*>(impl_->d_cam_rays[1]->data) : nullptr,
      impl_->d_cam_valid[1] ? static_cast<const uint8_t*>(impl_->d_cam_valid[1]->data) : nullptr,
      impl_->cam_grids, static_cast<uint8_t*>(impl_->d_out_rgb->data),
      static_cast<uint8_t*>(impl_->d_out_status->data));
  CudaCheck(cudaGetLastError());

  CopyD2HAsync(out_rgb, impl_->d_out_rgb->data, size_t(point_count) * 3u, s);
  CopyD2HAsync(out_status, impl_->d_out_status->data, point_count, s);
  impl_->stream.Synchronize();
}

}  // namespace geosun::diffuse_gpu
