#define EIGEN_NO_CUDA
#include "gpu/supervision_kernels.h"
#include "gpu/device_cuda.h"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <math_constants.h>

namespace geosun::supervision_gpu {
static_assert(sizeof(Vec3i) == sizeof(int3) && alignof(Vec3i) == alignof(int3));
static_assert(sizeof(Vec3f) == sizeof(float3) && alignof(Vec3f) == alignof(float3));
static_assert(sizeof(Vec4f) == sizeof(float4) && alignof(Vec4f) == alignof(float4));
static_assert(sizeof(Vec3d) == sizeof(double3) && alignof(Vec3d) == alignof(double3));
namespace {
// The world normal is octahedral-coded as two 16-bit values in 1..65535; 0 means no normal.
__device__ unsigned EncodeNormal(float x, float y, float z) {
  const float s = fabsf(x) + fabsf(y) + fabsf(z);
  x /= s;
  y /= s;
  if (z < 0) {
    const float fx = (1 - fabsf(y)) * (x < 0 ? -1.f : 1.f),
                fy = (1 - fabsf(x)) * (y < 0 ? -1.f : 1.f);
    x = fx;
    y = fy;
  }
  const unsigned u = unsigned(lrintf((x * .5f + .5f) * 65534)) + 1,
                 v = unsigned(lrintf((y * .5f + .5f) * 65534)) + 1;
  return u << 16 | v;
}
__device__ float3 DecodeNormal(unsigned code) {
  float x = float((code >> 16) - 1) / 65534 * 2 - 1, y = float((code & 65535) - 1) / 65534 * 2 - 1;
  const float z = 1 - fabsf(x) - fabsf(y);
  if (z < 0) {
    const float fx = (1 - fabsf(y)) * (x < 0 ? -1.f : 1.f),
                fy = (1 - fabsf(x)) * (y < 0 ? -1.f : 1.f);
    x = fx;
    y = fy;
  }
  const float length = sqrtf(x * x + y * y + z * z);
  return make_float3(x / length, y / length, z / length);
}
__device__ void FisheyePixelF(float x, float y, float z, const float* p, float& u, float& v) {
  const float r = hypotf(x, y), theta = atan2f(r, z), tt = theta * theta;
  const float radial = theta * (1.f + tt * (p[4] + tt * (p[5] + tt * (p[6] + tt * p[7])))),
              scale = r > 1e-12f ? radial / r : 0.f;
  u = p[0] * x * scale + p[2];
  v = p[1] * y * scale + p[3];
}
__device__ void RodriguesRotateF(float wx, float wy, float wz, float x, float y, float z,
                                 float& ox, float& oy, float& oz) {
  const float t2 = wx * wx + wy * wy + wz * wz;
  const float theta = sqrtf(t2);
  const float a = theta < 1e-3f ? 1.f - t2 / 6.f + t2 * t2 / 120.f : sinf(theta) / theta;
  const float b = theta < 1e-3f ? 0.5f - t2 / 24.f + t2 * t2 / 720.f : (1.f - cosf(theta)) / t2;
  const float kx = wy * z - wz * y;
  const float ky = wz * x - wx * z;
  const float kz = wx * y - wy * x;
  const float kkx = wy * kz - wz * ky;
  const float kky = wz * kx - wx * kz;
  const float kkz = wx * ky - wy * kx;
  ox = x + a * kx + b * kkx;
  oy = y + a * ky + b * kky;
  oz = z + a * kz + b * kkz;
}
constexpr int kProjectCamTile = 32;

// Keeps each pixel's nearest ray distance (and optionally camera-frame surfel normal). A surfel
// covers the pixels whose rays meet its tangent disk; a point without a footprint covers only its
// projected pixel. Processes up to kProjectCamTile cameras per block so each surfel is loaded once
// from global memory and culled against the tile's raw bounding box before per-camera projection.
template <bool WithNormals>
__global__ void ProjectNearestSurfels(const Surfel* __restrict__ points, int count,
                                      const Projection* __restrict__ cameras, int num_cameras,
                                      const float3* __restrict__ rays, float* __restrict__ nearest,
                                      unsigned long long* __restrict__ packed, int width,
                                      int height) {
  const int cam_base = int(blockIdx.y) * kProjectCamTile;
  const int tile_n = min(kProjectCamTile, num_cameras - cam_base);
  __shared__ Projection s_cams[kProjectCamTile];
  __shared__ long long s_min_raw[3];
  __shared__ long long s_max_raw[3];
  if (threadIdx.x < tile_n) {
    s_cams[threadIdx.x] = cameras[cam_base + threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    long long mn[3] = {LLONG_MAX, LLONG_MAX, LLONG_MAX};
    long long mx[3] = {LLONG_MIN, LLONG_MIN, LLONG_MIN};
    bool valid_box = (tile_n > 0);
    for (int k = 0; k < tile_n && valid_box; ++k) {
      const auto& c = s_cams[k];
      const float frame_scale =
          sqrtf(c.rotation[0] * c.rotation[0] + c.rotation[3] * c.rotation[3] +
                c.rotation[6] * c.rotation[6]);
      const float t_norm =
          sqrtf(c.translation[0] * c.translation[0] + c.translation[1] * c.translation[1] +
                c.translation[2] * c.translation[2]);
      const float max_r = sqrtf(fmaxf(c.max_q2, 0.f)) + t_norm + 2.f;
      if (!(frame_scale > 1e-6f) || !isfinite(max_r)) {
        valid_box = false;
        break;
      }
      for (int a = 0; a < 3; ++a) {
        const float denom = frame_scale * fabsf(c.scales[a]);
        if (!(denom > 1e-12f)) {
          valid_box = false;
          break;
        }
        const float reach_f = ceilf(max_r / denom);
        if (!(reach_f >= 0.f && reach_f < 4294967296.f)) {
          valid_box = false;
          break;
        }
        const long long reach = (long long)reach_f + 4LL;
        const long long ref = (long long)c.ref_raw[a];
        mn[a] = min(mn[a], ref - reach);
        mx[a] = max(mx[a], ref + reach);
      }
    }
    if (!valid_box) {
      for (int a = 0; a < 3; ++a) {
        mn[a] = LLONG_MIN;
        mx[a] = LLONG_MAX;
      }
    }
    for (int a = 0; a < 3; ++a) {
      s_min_raw[a] = mn[a];
      s_max_raw[a] = mx[a];
    }
  }
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto point = points[i];
  if (point.radius < 0.f)
    return;
  const auto raw = point.raw;
  if ((long long)raw.x < s_min_raw[0] || (long long)raw.x > s_max_raw[0] ||
      (long long)raw.y < s_min_raw[1] || (long long)raw.y > s_max_raw[1] ||
      (long long)raw.z < s_min_raw[2] || (long long)raw.z > s_max_raw[2])
    return;

  bool normal_decoded = false;
  float3 world_normal = make_float3(0.f, 0.f, 0.f);
  const size_t img_stride = size_t(width) * size_t(height);

  for (int k = 0; k < tile_n; ++k) {
    const auto& c = s_cams[k];
    const float x = float(int64_t(raw.x) - int64_t(c.ref_raw[0])) * c.scales[0],
                y = float(int64_t(raw.y) - int64_t(c.ref_raw[1])) * c.scales[1],
                z = float(int64_t(raw.z) - int64_t(c.ref_raw[2])) * c.scales[2];
    float pz = c.rotation[6] * x + c.rotation[7] * y + c.rotation[8] * z + c.translation[2];
    if (pz <= 0.f)
      continue;
    float px = c.rotation[0] * x + c.rotation[1] * y + c.rotation[2] * z + c.translation[0],
          py = c.rotation[3] * x + c.rotation[4] * y + c.rotation[5] * z + c.translation[1];
    const float q2 = px * px + py * py + pz * pz;
    if (q2 > c.max_q2)
      continue;
    const float qz_bound = pz + c.qz_slack;
    if (c.min_qz_slope > 0.f && qz_bound * qz_bound < c.min_qz_slope * c.min_qz_slope * q2)
      continue;
    float wx = 0.f, wy = 0.f, wz = 0.f;
    if (c.rolling) {
      // The pixel's readout line sets its camera; a few fixed-point steps settle the line.
      const float qx = px, qy = py, qz = pz;
      bool behind = false;
      for (int iter = 0; iter < 3; ++iter) {
        float u, v;
        FisheyePixelF(px, py, pz, c.params, u, v);
        const float s = c.axis ? (v - .5f * float(height)) / float(height)
                               : (u - .5f * float(width)) / float(width);
        const float bx = qx - s * c.motion[3], by = qy - s * c.motion[4], bz = qz - s * c.motion[5];
        wx = s * c.motion[0];
        wy = s * c.motion[1];
        wz = s * c.motion[2];
        RodriguesRotateF(wx, wy, wz, bx, by, bz, px, py, pz);
        if (pz <= 0.f) {
          behind = true;
          break;
        }
      }
      if (behind)
        continue;
    }
    const float r = hypotf(px, py), theta = atan2f(r, pz), distance = sqrtf(r * r + pz * pz);
    if (theta > float(MaxTheta) || distance < .05f || distance > float(MaxDepth))
      continue;
    const float tt = theta * theta;
    const auto* p = c.params;
    const float radial = theta * (1.f + tt * (p[4] + tt * (p[5] + tt * (p[6] + tt * p[7])))),
                scale = r > 1e-12f ? radial / r : 0.f,
                u = p[0] * px * scale + p[2], v = p[1] * py * scale + p[3];
    if (!(u >= 0.f && v >= 0.f && u < float(width) && v < float(height)))
      continue;
    // The normal turns with the pose and, for rolling shutter, the centre's readout rotation.
    float3 n = make_float3(0.f, 0.f, 0.f);
    if (point.normal) {
      if (!normal_decoded) {
        world_normal = DecodeNormal(point.normal);
        normal_decoded = true;
      }
      const float nx = c.rotation[0] * world_normal.x + c.rotation[1] * world_normal.y +
                       c.rotation[2] * world_normal.z,
                  ny = c.rotation[3] * world_normal.x + c.rotation[4] * world_normal.y +
                       c.rotation[5] * world_normal.z,
                  nz = c.rotation[6] * world_normal.x + c.rotation[7] * world_normal.y +
                       c.rotation[8] * world_normal.z;
      float rx = nx, ry = ny, rz = nz;
      if (c.rolling)
        RodriguesRotateF(wx, wy, wz, nx, ny, nz, rx, ry, rz);
      const float length = sqrtf(rx * rx + ry * ry + rz * rz),
                  facing = rx * px + ry * py + rz * pz > 0.f ? -1.f / length : 1.f / length;
      n = make_float3(rx * facing, ry * facing, rz * facing);
    }
    const size_t image = size_t(cam_base + k) * img_stride;
    auto cover = [&](int pixel, float t, unsigned ncode) {
      if constexpr (WithNormals) {
        const unsigned long long key =
            (static_cast<unsigned long long>(__float_as_uint(t)) << 32) |
            static_cast<unsigned long long>(ncode);
        unsigned long long* addr = packed + image + pixel;
        if (key < *addr)
          atomicMin(addr, key);
      } else {
        const unsigned key = __float_as_uint(t);
        unsigned* addr = reinterpret_cast<unsigned*>(nearest + image + pixel);
        if (key < *addr)
          atomicMin(addr, key);
      }
    };
    const int cu = int(u), cv = int(v);
    const float d = distance, radius = point.radius;
    if (!point.normal) {
      cover(cv * width + cu, d, 0u);
      continue;
    }
    unsigned cam_normal_code = 0u;
    if constexpr (WithNormals) {
      cam_normal_code = EncodeNormal(n.x, n.y, n.z);
    }
    const float3 q = make_float3(px, py, pz);
    const float plane = n.x * q.x + n.y * q.y + n.z * q.z;
    bool centre = false;
    if (radius > 0.f) {
      // Fisheye magnification stays below 1.6 within MaxTheta, so the box holds the footprint.
      const int reach = min(MaxSplat, int(1.6f * p[0] * radius / d) + 1);
      for (int yy = max(0, cv - reach); yy <= min(height - 1, cv + reach); ++yy)
        for (int xx = max(0, cu - reach); xx <= min(width - 1, cu + reach); ++xx) {
          const auto ray = rays[yy * width + xx];
          const float den = n.x * ray.x + n.y * ray.y + n.z * ray.z;
          if (den > -.05f)
            continue;
          const float t = plane / den, ex = t * ray.x - q.x, ey = t * ray.y - q.y,
                      ez = t * ray.z - q.z, e2 = (ex * ex + ey * ey + ez * ez) / (radius * radius);
          if (e2 <= 1.f && t >= .05f && t <= float(MaxDepth)) {
            cover(yy * width + xx, t, den <= -.15f ? cam_normal_code : 0u);
            centre = centre || (xx == cu && yy == cv);
          }
        }
    }
    // The point's own pixel is always covered. When a planar surfel's splat disk is smaller than
    // the sub-pixel offset to the pixel-centre ray (or sparse with radius == 0), preserve its
    // camera-frame normal whenever the ray is non-grazing (den <= -0.15), and for well-sampled
    // surfels (radius > 0) evaluate the verified local tangent plane (fitted over >= NormalRadius)
    // at the pixel-centre ray whenever the intersection lies inside that verified ball.
    if (!centre) {
      const auto ray = rays[cv * width + cu];
      const float den = n.x * ray.x + n.y * ray.y + n.z * ray.z;
      const unsigned ncode = den <= -.15f ? cam_normal_code : 0u;
      float t_center = d;
      if (radius > 0.f && den <= -.15f) {
        const float t = plane / den;
        if (t >= .05f && t <= float(MaxDepth)) {
          const float ex = t * ray.x - q.x, ey = t * ray.y - q.y, ez = t * ray.z - q.z;
          if (ex * ex + ey * ey + ez * ez <= NormalRadius * NormalRadius)
            t_center = t;
        }
      }
      cover(cv * width + cu, t_center, ncode);
    }
  }
}
// Grid-cell key of a slab-relative position; each index fits 21 bits.
__device__ unsigned long long CellKey(int x, int y, int z) {
  return (unsigned long long)x << 42 | (unsigned long long)y << 21 | (unsigned long long)z;
}
__device__ int3 CellOf(float3 p) {
  return make_int3(int(floorf(p.x / NormalCell)), int(floorf(p.y / NormalCell)),
                   int(floorf(p.z / NormalCell)));
}
constexpr unsigned long long EmptyCell = ~0ull;
__device__ unsigned CellSlot(unsigned long long key, unsigned mask) {
  return unsigned((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;
}
__global__ void CellKeys(const int3* raw, int count, int3 origin, float3 scale, float3* xyz,
                         unsigned long long* keys, unsigned* order) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto r = raw[i];
  const float3 p = make_float3(float(r.x - origin.x) * scale.x, float(r.y - origin.y) * scale.y,
                               float(r.z - origin.z) * scale.z);
  xyz[i] = p;
  const auto cell = CellOf(p);
  keys[i] = CellKey(cell.x, cell.y, cell.z);
  order[i] = i;
}
__global__ void Gather(const float3* xyz, const unsigned* order, float3* sorted, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    sorted[i] = xyz[order[i]];
}
__global__ void InsertCells(const unsigned long long* keys, const unsigned* starts,
                            const unsigned* counts, const int* runs, unsigned long long* table,
                            uint2* ranges, unsigned mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= *runs)
    return;
  for (unsigned slot = CellSlot(keys[i], mask);; slot = (slot + 1) & mask)
    if (atomicCAS(table + slot, EmptyCell, keys[i]) == EmptyCell) {
      ranges[slot] = make_uint2(starts[i], counts[i]);
      return;
    }
}
struct CellGrid {
  const float3* xyz;
  const unsigned long long* table;
  const uint2* ranges;
  unsigned mask;
  __device__ uint2 Range(int x, int y, int z) const {
    if (x < 0 || y < 0 || z < 0 || x >= 1 << 21 || y >= 1 << 21 || z >= 1 << 21)
      return make_uint2(0, 0);
    const auto key = CellKey(x, y, z);
    for (unsigned slot = CellSlot(key, mask);; slot = (slot + 1) & mask) {
      const auto found = table[slot];
      if (found == key)
        return ranges[slot];
      if (found == EmptyCell)
        return make_uint2(0, 0);
    }
  }
};
// Smallest-eigenvalue eigenvector of a symmetric 3x3 matrix by cyclic Jacobi rotations;
// values returns the eigenvalues in ascending order.
__device__ void SymmetricEigen(double a[3][3], double values[3], double3& normal) {
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 12; ++sweep) {
    const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off < 1e-30)
      break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (fabs(a[p][q]) < 1e-300)
          continue;
        const double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]),
                     t = (theta >= 0 ? 1 : -1) / (fabs(theta) + sqrt(theta * theta + 1)),
                     cs = 1 / sqrt(t * t + 1), sn = t * cs;
        for (int k = 0; k < 3; ++k) {
          const double kp = a[k][p], kq = a[k][q];
          a[k][p] = cs * kp - sn * kq;
          a[k][q] = sn * kp + cs * kq;
        }
        for (int k = 0; k < 3; ++k) {
          const double pk = a[p][k], qk = a[q][k];
          a[p][k] = cs * pk - sn * qk;
          a[q][k] = sn * pk + cs * qk;
        }
        for (int k = 0; k < 3; ++k) {
          const double kp = v[k][p], kq = v[k][q];
          v[k][p] = cs * kp - sn * kq;
          v[k][q] = sn * kp + cs * kq;
        }
      }
  }
  int index[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j)
      if (a[index[j]][index[j]] < a[index[i]][index[i]]) {
        const int swap = index[i];
        index[i] = index[j];
        index[j] = swap;
      }
  for (int i = 0; i < 3; ++i)
    values[i] = a[index[i]][index[i]];
  normal = make_double3(v[0][index[0]], v[1][index[0]], v[2][index[0]]);
}
// K nearest neighbours of p within the reach, as squared distances and cell-order indices.
__device__ int Nearest(const CellGrid& grid, float3 p, float* best, unsigned* nearest) {
  const int3 cell = CellOf(p);
  const float reach = NormalRings * NormalCell;
  int found = 0;
  for (int ring = 0; ring <= NormalRings; ++ring) {
    for (int dz = -ring; dz <= ring; ++dz)
      for (int dy = -ring; dy <= ring; ++dy)
        for (int dx = -ring; dx <= ring; ++dx) {
          if (max(abs(dx), max(abs(dy), abs(dz))) != ring)
            continue;
          const auto range = grid.Range(cell.x + dx, cell.y + dy, cell.z + dz);
          for (unsigned k = range.x; k < range.x + range.y; ++k) {
            const float3 q = grid.xyz[k];
            const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z,
                        d2 = ex * ex + ey * ey + ez * ez;
            if (d2 > reach * reach || (found == Neighbours && d2 >= best[Neighbours - 1]))
              continue;
            int j = found < Neighbours ? found++ : Neighbours - 1;
            for (; j > 0 && best[j - 1] > d2; --j) {
              best[j] = best[j - 1];
              nearest[j] = nearest[j - 1];
            }
            best[j] = d2;
            nearest[j] = k;
          }
        }
    // Points beyond the searched cube lie farther than ring cells from p.
    const float guaranteed = ring * NormalCell;
    if (found == Neighbours && best[Neighbours - 1] <= guaranteed * guaranteed)
      break;
  }
  return found;
}
// The K-th neighbour distance, or the reach when fewer are found, gives the local area per
// point; computed for every slab point in cell order, halo included.
__global__ void Spacings(CellGrid grid, int count, float* spacing) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= count)
    return;
  float best[Neighbours];
  unsigned nearest[Neighbours];
  const int found = Nearest(grid, grid.xyz[s], best, nearest);
  spacing[s] = found == Neighbours ? sqrtf(best[Neighbours - 1]) : NormalRings * NormalCell;
}
__global__ void MarkOwn(const unsigned* order, int count, unsigned own, unsigned* flags) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < count)
    flags[s] = order[s] < own ? 1u : 0u;
}
// One thread per slab point in cell order; only the slab's own points (original index below
// own) produce surfels, emitted compactly in cell order via compact_idx.
__global__ void EstimateSurfels(CellGrid grid, const unsigned* order, const unsigned* compact_idx,
                                const float* spacings, int count, int own, const int3* raw,
                                float3 scale, Surfel* surfels, float* rms) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= count)
    return;
  const unsigned index = order[s];
  if (index >= unsigned(own))
    return;
  const unsigned dst = compact_idx[s];
  const float3 p = grid.xyz[s];
  const int3 cell = CellOf(p);
  const float reach = NormalRings * NormalCell;
  float best[Neighbours];
  unsigned nearest[Neighbours];
  const int found = Nearest(grid, p, best, nearest);
  Surfel out{{raw[index].x, raw[index].y, raw[index].z}, 0, 0};
  rms[dst] = -1;
  const float spacing = spacings[s];
  if (found < MinNeighbours) {
    out.radius = -1.f;
    surfels[dst] = out;
    return;
  }
  const float radius = fminf(reach, fmaxf(NormalRadius, spacing));
  const int rings = int(ceilf(radius / NormalCell));
  double3 normal = make_double3(0, 0, 1), centre = make_double3(0, 0, 0);
  double values[3] = {0, 0, 0};
  float band = 0;
  int total = 0, inliers = 0;
  for (int pass = 0; pass < 3; ++pass) {
    float sx = 0, sy = 0, sz = 0, sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    int used = 0;
    for (int dz = -rings; dz <= rings; ++dz)
      for (int dy = -rings; dy <= rings; ++dy)
        for (int dx = -rings; dx <= rings; ++dx) {
          const auto range = grid.Range(cell.x + dx, cell.y + dy, cell.z + dz);
          for (unsigned k = range.x; k < range.x + range.y; ++k) {
            const float3 q = grid.xyz[k];
            const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
            if (ex * ex + ey * ey + ez * ez > radius * radius)
              continue;
            if (pass && fabs((ex - centre.x) * normal.x + (ey - centre.y) * normal.y +
                             (ez - centre.z) * normal.z) > band)
              continue;
            sx += ex;
            sy += ey;
            sz += ez;
            sxx += ex * ex;
            sxy += ex * ey;
            sxz += ex * ez;
            syy += ey * ey;
            syz += ey * ez;
            szz += ez * ez;
            ++used;
          }
        }
    if (!pass)
      total = used;
    inliers = used;
    if (used < MinNeighbours)
      break;
    const double m = 1. / used;
    centre = make_double3(sx * m, sy * m, sz * m);
    double a[3][3] = {{sxx * m - centre.x * centre.x, sxy * m - centre.x * centre.y,
                       sxz * m - centre.x * centre.z},
                      {0, syy * m - centre.y * centre.y, syz * m - centre.y * centre.z},
                      {0, 0, szz * m - centre.z * centre.z}};
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];
    SymmetricEigen(a, values, normal);
    // Trim to 2.5 sigma of the first fit, then settle on the fixed inlier band.
    band = pass ? PlaneBand : fmaxf(PlaneBand, 2.5f * sqrtf(float(fmax(values[0], 0.))));
  }
  const double sigma = sqrt(fmax(values[0], 0.)),
               proj_n = centre.x * normal.x + centre.y * normal.y + centre.z * normal.z,
               offset = fabs(proj_n);
  // A stray return ahead of a surface finds its neighbours far away on that surface, whose
  // own points are close together: compare with the median spacing of the neighbours.
  float around[Neighbours];
  int others = 0;
  for (int j = 0; j < found; ++j)
    if (nearest[j] != unsigned(s)) {
      int k = others++;
      for (; k > 0 && around[k - 1] > spacings[nearest[j]]; --k)
        around[k] = around[k - 1];
      around[k] = spacings[nearest[j]];
    }
  const float surface = around[others / 2];
  if (spacing > StraySpacing * surface) {
    out.radius = -1.f;
    surfels[dst] = out;
    return;
  }
  if (inliers >= MinNeighbours && inliers >= .6 * total && sigma <= PlaneRms &&
      values[1] >= .05 * values[2] && offset <= PlaneBand) {
    // Project planar surfels along their fitted normal onto the local trimmed-PCA plane so
    // per-point range noise does not bias close-range atomicMin projection shallow.
    if (fabs(double(scale.x)) > 1e-12)
      out.raw.x += int(llround(proj_n * normal.x / double(scale.x)));
    if (fabs(double(scale.y)) > 1e-12)
      out.raw.y += int(llround(proj_n * normal.y / double(scale.y)));
    if (fabs(double(scale.z)) > 1e-12)
      out.raw.z += int(llround(proj_n * normal.z / double(scale.z)));
    // Only points with all K neighbours inside the reach get a footprint: a sparse
    // neighbourhood gives no spacing. Others, and points without a plane, stay single
    // projected pixels, so stray returns are dropped before culling.
    out.normal = EncodeNormal(float(normal.x), float(normal.y), float(normal.z));
    if (found == Neighbours)
      out.radius = fminf(MaxFootprint,
                         FootprintScale * fminf(spacing, surface) * rsqrtf(float(Neighbours)));
    rms[dst] = float(sigma);
  }
  surfels[dst] = out;
}
template <class Run>
void Cub(std::unique_ptr<DeviceBuffer>& temporary, Run run) {
  size_t bytes = 0;
  CudaCheck(run(nullptr, bytes));
  if (!temporary || bytes > temporary->bytes)
    temporary = std::make_unique<DeviceBuffer>(bytes);
  CudaCheck(run(temporary->data, bytes));
}

struct alignas(16) VoxelAccum {
  long long dx, dy, dz;
  unsigned long long count;
};

struct VoxelAccumAdd {
  __host__ __device__ __forceinline__ VoxelAccum operator()(const VoxelAccum& a,
                                                            const VoxelAccum& b) const {
    return VoxelAccum{a.dx + b.dx, a.dy + b.dy, a.dz + b.dz, a.count + b.count};
  }
};

__global__ void DedupKeys(const int3* raw, int count, int3 origin, float3 scale, double inv_voxel,
                          unsigned long long* keys, unsigned* order) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int3 r = raw[i];
  const long long dx = (long long)r.x - origin.x;
  const long long dy = (long long)r.y - origin.y;
  const long long dz = (long long)r.z - origin.z;
  const int vx = min((1 << 21) - 1, max(0, int(floor(double(dx) * double(scale.x) * inv_voxel))));
  const int vy = min((1 << 21) - 1, max(0, int(floor(double(dy) * double(scale.y) * inv_voxel))));
  const int vz = min((1 << 21) - 1, max(0, int(floor(double(dz) * double(scale.z) * inv_voxel))));
  keys[i] = CellKey(vx, vy, vz);
  order[i] = unsigned(i);
}

__global__ void GatherVoxelAccum(const int3* raw, const unsigned* order, int3 origin, int count,
                                 VoxelAccum* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int3 r = raw[order[i]];
  out[i] = VoxelAccum{(long long)r.x - origin.x, (long long)r.y - origin.y,
                      (long long)r.z - origin.z, 1ull};
}

__device__ int DivRoundNearest(long long sum, long long n) {
  const long long half = n / 2;
  return int(sum >= 0 ? (sum + half) / n : -((-sum + half) / n));
}

__global__ void FinalizeCentroids(const VoxelAccum* agg, int count, int3 origin, int3* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const VoxelAccum a = agg[i];
  const long long n = (long long)a.count;
  out[i] = make_int3(origin.x + DivRoundNearest(a.dx, n), origin.y + DivRoundNearest(a.dy, n),
                     origin.z + DivRoundNearest(a.dz, n));
}
}  // namespace

// Surfels of the slab's first own points; the rest of points is the halo.
std::vector<Surfel> SlabSurfels(const std::vector<Vec3i>& points, size_t own, Vec3i origin,
                                Vec3f scale, StreamHandle stream_handle,
                                SurfelStats& stats) {
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const int count = int(points.size()), blocks = (count + 255) / 256;
  DeviceBuffer raw(count * sizeof(int3)), xyz(count * sizeof(float3)),
      sorted(count * sizeof(float3)), keys(count * 8), keys_out(count * 8), order(count * 4),
      order_out(count * 4), unique(count * 8), counts(count * 4), starts(count * 4), runs(4),
      surfels(own * sizeof(Surfel)), rms(own * sizeof(float));
  std::unique_ptr<DeviceBuffer> temporary;
  CudaCheck(cudaMemcpyAsync(raw.data, points.data(), raw.bytes, cudaMemcpyHostToDevice, stream));
  CellKeys<<<blocks, 256, 0, stream>>>(
      static_cast<const int3*>(raw.data), count, make_int3(origin.x, origin.y, origin.z),
      make_float3(scale.x, scale.y, scale.z),
      static_cast<float3*>(xyz.data), static_cast<unsigned long long*>(keys.data),
      static_cast<unsigned*>(order.data));
  CudaCheck(cudaGetLastError());
  auto* k_in = static_cast<unsigned long long*>(keys.data);
  auto* k_out = static_cast<unsigned long long*>(keys_out.data);
  auto* o_in = static_cast<unsigned*>(order.data);
  auto* o_out = static_cast<unsigned*>(order_out.data);
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceRadixSort::SortPairs(t, b, k_in, k_out, o_in, o_out, count, 0, 63, stream);
  });
  Gather<<<blocks, 256, 0, stream>>>(static_cast<const float3*>(xyz.data), o_out,
                                     static_cast<float3*>(sorted.data), count);
  CudaCheck(cudaGetLastError());
  auto* u = static_cast<unsigned long long*>(unique.data);
  auto* c = static_cast<unsigned*>(counts.data);
  auto* r = static_cast<int*>(runs.data);
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceRunLengthEncode::Encode(t, b, k_out, u, c, r, count, stream);
  });
  int cells = 0;
  CudaCheck(cudaMemcpyAsync(&cells, r, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CudaCheck(cudaStreamSynchronize(stream));
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceScan::ExclusiveSum(t, b, c, static_cast<unsigned*>(starts.data), cells,
                                         stream);
  });
  unsigned slots = 1;
  while (slots < 2u * unsigned(cells))
    slots <<= 1;
  DeviceBuffer table(size_t(slots) * 8), ranges(size_t(slots) * sizeof(uint2));
  CudaCheck(cudaMemsetAsync(table.data, 0xff, table.bytes, stream));
  InsertCells<<<(cells + 255) / 256, 256, 0, stream>>>(
      u, static_cast<const unsigned*>(starts.data), c, r,
      static_cast<unsigned long long*>(table.data), static_cast<uint2*>(ranges.data), slots - 1);
  CudaCheck(cudaGetLastError());
  const CellGrid grid{static_cast<const float3*>(sorted.data),
                      static_cast<const unsigned long long*>(table.data),
                      static_cast<const uint2*>(ranges.data), slots - 1};
  DeviceBuffer spacing(count * sizeof(float));
  Spacings<<<(count + 127) / 128, 128, 0, stream>>>(grid, count,
                                                    static_cast<float*>(spacing.data));
  CudaCheck(cudaGetLastError());
  auto* own_flags = reinterpret_cast<unsigned*>(keys.data);
  auto* compact_idx = reinterpret_cast<unsigned*>(keys_out.data);
  MarkOwn<<<blocks, 256, 0, stream>>>(o_out, count, unsigned(own), own_flags);
  CudaCheck(cudaGetLastError());
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceScan::ExclusiveSum(t, b, own_flags, compact_idx, count, stream);
  });
  EstimateSurfels<<<(count + 127) / 128, 128, 0, stream>>>(
      grid, o_out, compact_idx, static_cast<const float*>(spacing.data), count, int(own),
      static_cast<const int3*>(raw.data), make_float3(scale.x, scale.y, scale.z),
      static_cast<Surfel*>(surfels.data), static_cast<float*>(rms.data));
  CudaCheck(cudaGetLastError());
  std::vector<Surfel> result(own);
  std::vector<float> sigma(own);
  CudaCheck(cudaMemcpyAsync(result.data(), surfels.data, surfels.bytes, cudaMemcpyDeviceToHost,
                            stream));
  CudaCheck(cudaMemcpyAsync(sigma.data(), rms.data, rms.bytes, cudaMemcpyDeviceToHost, stream));
  CudaCheck(cudaStreamSynchronize(stream));
  for (size_t i = 0; i < own; ++i) {
    stats.normals += result[i].normal != 0;
    if (i % 101 == 0 && sigma[i] >= 0) {
      stats.radius.push_back(result[i].radius);
      stats.rms.push_back(sigma[i]);
    }
  }
  return result;
}

std::vector<Vec3i> DedupVoxelCentroids(const std::vector<Vec3i>& points, Vec3i origin, Vec3f scale,
                                       float voxel_m, StreamHandle stream_handle) {
  if (points.empty())
    return {};
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const int count = int(points.size()), blocks = (count + 255) / 256;
  const double inv_voxel = 1.0 / double(voxel_m);
  auto raw = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(int3));
  auto keys_a = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(unsigned long long));
  auto keys_b = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(unsigned long long));
  auto order_a = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(unsigned));
  auto order_b = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(unsigned));
  std::unique_ptr<DeviceBuffer> temporary;
  CudaCheck(cudaMemcpyAsync(raw->data, points.data(), raw->bytes, cudaMemcpyHostToDevice, stream));
  DedupKeys<<<blocks, 256, 0, stream>>>(
      static_cast<const int3*>(raw->data), count, make_int3(origin.x, origin.y, origin.z),
      make_float3(scale.x, scale.y, scale.z), inv_voxel,
      static_cast<unsigned long long*>(keys_a->data), static_cast<unsigned*>(order_a->data));
  CudaCheck(cudaGetLastError());
  auto* k_in = static_cast<unsigned long long*>(keys_a->data);
  auto* k_out = static_cast<unsigned long long*>(keys_b->data);
  auto* o_in = static_cast<unsigned*>(order_a->data);
  auto* o_out = static_cast<unsigned*>(order_b->data);
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceRadixSort::SortPairs(t, b, k_in, k_out, o_in, o_out, count, 0, 63, stream);
  });
  keys_a.reset();
  order_a.reset();
  auto accum_in = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(VoxelAccum));
  GatherVoxelAccum<<<blocks, 256, 0, stream>>>(
      static_cast<const int3*>(raw->data), o_out, make_int3(origin.x, origin.y, origin.z), count,
      static_cast<VoxelAccum*>(accum_in->data));
  CudaCheck(cudaGetLastError());
  raw.reset();
  order_b.reset();
  auto unique_keys = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(unsigned long long));
  auto accum_out = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(VoxelAccum));
  DeviceBuffer num_runs(sizeof(int));
  Cub(temporary, [&](void* t, size_t& b) {
    return cub::DeviceReduce::ReduceByKey(
        t, b, k_out, static_cast<unsigned long long*>(unique_keys->data),
        static_cast<const VoxelAccum*>(accum_in->data), static_cast<VoxelAccum*>(accum_out->data),
        static_cast<int*>(num_runs.data), VoxelAccumAdd{}, count, stream);
  });
  int unique_count = 0;
  CudaCheck(cudaMemcpyAsync(&unique_count, num_runs.data, sizeof(int), cudaMemcpyDeviceToHost,
                            stream));
  CudaCheck(cudaStreamSynchronize(stream));
  keys_b.reset();
  accum_in.reset();
  unique_keys.reset();
  temporary.reset();
  if (unique_count <= 0)
    return {};
  DeviceBuffer out_raw(size_t(unique_count) * sizeof(int3));
  FinalizeCentroids<<<(unique_count + 255) / 256, 256, 0, stream>>>(
      static_cast<const VoxelAccum*>(accum_out->data), unique_count,
      make_int3(origin.x, origin.y, origin.z), static_cast<int3*>(out_raw.data));
  CudaCheck(cudaGetLastError());
  std::vector<Vec3i> result(static_cast<size_t>(unique_count));
  CudaCheck(cudaMemcpyAsync(result.data(), out_raw.data, size_t(unique_count) * sizeof(Vec3i),
                            cudaMemcpyDeviceToHost, stream));
  CudaCheck(cudaStreamSynchronize(stream));
  return result;
}

void ProjectNearest(const Surfel* points, size_t count, size_t images, const Projection* cameras,
                    const Vec3f* rays, float* nearest, int width, int height,
                    StreamHandle stream_handle) {
  if (!count || !images)
    return;
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const dim3 grid(unsigned((count + 255) / 256),
                  unsigned((images + kProjectCamTile - 1) / kProjectCamTile));
  ProjectNearestSurfels<false><<<grid, 256, 0, stream>>>(
      points, int(count), cameras, int(images), reinterpret_cast<const float3*>(rays), nearest,
      nullptr, width, height);
  CudaCheck(cudaGetLastError());
}

void ProjectNearestWithNormals(const Surfel* points, size_t count, size_t images,
                               const Projection* cameras, const Vec3f* rays, uint64_t* packed,
                               int width, int height, StreamHandle stream_handle) {
  if (!count || !images)
    return;
  const cudaStream_t stream = ToCudaStream(stream_handle);
  const dim3 grid(unsigned((count + 255) / 256),
                  unsigned((images + kProjectCamTile - 1) / kProjectCamTile));
  ProjectNearestSurfels<true><<<grid, 256, 0, stream>>>(
      points, int(count), cameras, int(images), reinterpret_cast<const float3*>(rays), nullptr,
      reinterpret_cast<unsigned long long*>(packed), width, height);
  CudaCheck(cudaGetLastError());
}

__global__ void ClearEmptyNearest(float* depths, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && !(depths[i] <= float(MaxDepth)))
    depths[i] = 0;
}

void ResolveNearest(float* depths, size_t count, StreamHandle stream) {
  if (!count)
    return;
  ClearEmptyNearest<<<unsigned((count + 255) / 256), 256, 0, ToCudaStream(stream)>>>(depths, count);
  CudaCheck(cudaGetLastError());
}

__global__ void ResolveNearestWithNormalsKernel(const unsigned long long* packed,
                                                uint16_t* depth_mm, uint32_t* normals,
                                                size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const unsigned long long v = packed[i];
  const float d = __uint_as_float(unsigned(v >> 32));
  if (isfinite(d) && d > 0.f && d <= float(MaxDepth)) {
    depth_mm[i] = uint16_t(min(65535, max(1, __float2int_rn(d * 1000.f))));
    normals[i] = uint32_t(v & 0xffffffffull);
  } else {
    depth_mm[i] = 0;
    normals[i] = 0;
  }
}

void ResolveNearestWithNormals(const uint64_t* packed, uint16_t* depth_mm, uint32_t* normals,
                               size_t count, StreamHandle stream) {
  if (!count)
    return;
  ResolveNearestWithNormalsKernel<<<unsigned((count + 255) / 256), 256, 0, ToCudaStream(stream)>>>(
      reinterpret_cast<const unsigned long long*>(packed), depth_mm, normals, count);
  CudaCheck(cudaGetLastError());
}

namespace {
__global__ void SampleMogeFacesKernel(const uint8_t* prefiltered, int pre_w, int pre_h,
                                      const double* source_params, int src_w, int src_h,
                                      double source_radius, double sx, double sy,
                                      const double* to_camera, double3 omega, int rolling, int axis,
                                      int face_size, double focal, float* out_chw,
                                      uint8_t* out_face_valid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int f = blockIdx.y;
  const size_t face_pixels = size_t(face_size) * face_size;
  if (idx >= int(face_pixels))
    return;
  float sp_f[8];
  for (int i = 0; i < 8; ++i)
    sp_f[i] = float(source_params[i]);
  const int v = idx / face_size, u = idx % face_size;
  const float focal_f = float(focal);
  const float rx0 = (float(u) + 0.5f - float(face_size) * 0.5f) / focal_f;
  const float ry0 = (float(v) + 0.5f - float(face_size) * 0.5f) / focal_f;
  const double* tc = to_camera + size_t(f) * 9;
  float rx = float(tc[0]) * rx0 + float(tc[1]) * ry0 + float(tc[2]);
  float ry = float(tc[3]) * rx0 + float(tc[4]) * ry0 + float(tc[5]);
  float rz = float(tc[6]) * rx0 + float(tc[7]) * ry0 + float(tc[8]);
  const float rlen = rsqrtf(rx * rx + ry * ry + rz * rz);
  rx *= rlen;
  ry *= rlen;
  rz *= rlen;
  float px = rx, py = ry, pz = rz;
  if (rolling) {
    const float axis_size = axis ? float(src_h) : float(src_w);
    const float ox = float(omega.x), oy = float(omega.y), oz = float(omega.z);
    for (int k = 0; k < 3; ++k) {
      if (pz <= 0.f)
        break;
      float u_src = 0.f, v_src = 0.f;
      FisheyePixelF(px, py, pz, sp_f, u_src, v_src);
      float s = ((axis ? v_src : u_src) - 0.5f * axis_size) / axis_size;
      s = fmaxf(-0.5f, fminf(0.5f, s));
      RodriguesRotateF(s * ox, s * oy, s * oz, rx, ry, rz, px, py, pz);
    }
  }
  bool valid = pz > 0.f;
  float u_src = 0.f, v_src = 0.f;
  if (valid) {
    const float r = hypotf(px, py);
    const float theta = atan2f(r, pz);
    if (theta > float(MaxTheta))
      valid = false;
    else {
      FisheyePixelF(px, py, pz, sp_f, u_src, v_src);
      const float dx = (u_src - sp_f[2]) / sp_f[0];
      const float dy = (v_src - sp_f[3]) / sp_f[1];
      const float rad_f = float(source_radius);
      if (!(u_src >= 0.f && v_src >= 0.f && u_src < float(src_w) && v_src < float(src_h) &&
            dx * dx + dy * dy <= rad_f * rad_f))
        valid = false;
    }
  }
  const size_t out_base = size_t(f) * 3 * face_pixels + size_t(idx);
  if (!valid) {
    out_face_valid[size_t(f) * face_pixels + size_t(idx)] = 0;
    // Fill out-of-domain pixels with mid-grey so MoGe-2 does not interpret a black border as a real edge.
    out_chw[out_base] = 0.5f;
    out_chw[out_base + face_pixels] = 0.5f;
    out_chw[out_base + 2 * face_pixels] = 0.5f;
    return;
  }
  const float fx = fmaxf(0.f, fminf(float(pre_w - 1), u_src * float(sx) - 0.5f));
  const float fy = fmaxf(0.f, fminf(float(pre_h - 1), v_src * float(sy) - 0.5f));
  const int x0 = int(floorf(fx)), y0 = int(floorf(fy));
  const int x1 = min(x0 + 1, pre_w - 1), y1 = min(y0 + 1, pre_h - 1);
  const float tx = fx - float(x0), ty = fy - float(y0);
  const float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty), w01 = (1.f - tx) * ty,
              w11 = tx * ty;
  const size_t i00 = (size_t(y0) * pre_w + x0) * 3;
  const size_t i10 = (size_t(y0) * pre_w + x1) * 3;
  const size_t i01 = (size_t(y1) * pre_w + x0) * 3;
  const size_t i11 = (size_t(y1) * pre_w + x1) * 3;
  for (int c = 0; c < 3; ++c) {
    const float val = w00 * prefiltered[i00 + c] + w10 * prefiltered[i10 + c] +
                      w01 * prefiltered[i01 + c] + w11 * prefiltered[i11 + c];
    out_chw[out_base + size_t(c) * face_pixels] = val * (1.f / 255.f);
  }
  out_face_valid[size_t(f) * face_pixels + size_t(idx)] = 255;
}

__global__ void SampleMogeShiftGridKernel(const float* points, const float* mask,
                                          const uint8_t* face_valid, int size, float4* samples) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= 64 * 64)
    return;
  const int f = blockIdx.y;
  const int i = k / 64, j = k % 64;
  const int row = i * size / 64, column = j * size / 64;
  const size_t face_pixels = size_t(size) * size;
  const size_t idx = size_t(f) * face_pixels + size_t(row) * size + column;
  const float pz = points[3 * idx + 2];
  samples[size_t(f) * 4096 + k] =
      (face_valid[idx] && mask[idx] > .5f && isfinite(pz))
          ? make_float4(points[3 * idx], points[3 * idx + 1], pz, 1.f)
          : make_float4(0.f, 0.f, 0.f, 0.f);
}

__global__ void SolveMogeShiftsKernel(const float4* samples, int size, double focal, double* shifts,
                                      uint8_t* shift_ok) {
  __shared__ int s_count[256];
  __shared__ double s_val[256];
  __shared__ double s_val2[256];
  __shared__ double s_nearest;
  __shared__ double s_shift;
  __shared__ double s_damping;
  __shared__ double s_current;
  __shared__ double s_trial_s;
  __shared__ double s_step;
  __shared__ int s_done;

  const int tid = threadIdx.x;
  const int f = blockIdx.x;
  const float4* f_samples = samples + size_t(f) * 4096;

  int local_count = 0;
  double local_nearest = CUDART_INF;
  for (int k = tid; k < 4096; k += 256) {
    const float4 sp = f_samples[k];
    if (sp.w > 0.f) {
      ++local_count;
      local_nearest = fmin(local_nearest, double(sp.z));
    }
  }
  s_count[tid] = local_count;
  s_val[tid] = local_nearest;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_count[tid] += s_count[tid + stride];
      s_val[tid] = fmin(s_val[tid], s_val[tid + stride]);
    }
    __syncthreads();
  }
  if (s_count[0] < 32 || !(focal > 0.0) || !isfinite(focal)) {
    if (tid == 0) {
      shifts[f] = 0.0;
      shift_ok[f] = 0;
    }
    return;
  }
  if (tid == 0) {
    s_nearest = s_val[0];
    s_shift = 0.0;
    s_damping = 1e-3;
    s_done = 0;
  }
  __syncthreads();

  const double inv_focal = 1.0 / focal;
  const double half_size = 0.5 * double(size);
  double local_cost = 0.0;
  if (s_nearest > 1e-6) {
    for (int k = tid; k < 4096; k += 256) {
      const float4 sp = f_samples[k];
      if (sp.w <= 0.f)
        continue;
      const int i = k >> 6, j = k & 63;
      const int row = (i * size) >> 6, column = (j * size) >> 6;
      const double u = (double(column) + 0.5 - half_size) * inv_focal;
      const double v = (double(row) + 0.5 - half_size) * inv_focal;
      const double inv_z = 1.0 / double(sp.z);
      const double ex = double(sp.x) * inv_z - u;
      const double ey = double(sp.y) * inv_z - v;
      local_cost += ex * ex + ey * ey;
    }
  }
  s_val[tid] = local_cost;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_val[tid] += s_val[tid + stride];
    __syncthreads();
  }
  if (tid == 0)
    s_current = s_nearest > 1e-6 ? s_val[0] : CUDART_INF;
  __syncthreads();

  for (int iteration = 0; iteration < 100; ++iteration) {
    double local_grad = 0.0, local_hess = 0.0;
    const double cur_s = s_shift;
    for (int k = tid; k < 4096; k += 256) {
      const float4 sp = f_samples[k];
      if (sp.w <= 0.f)
        continue;
      const int i = k >> 6, j = k & 63;
      const int row = (i * size) >> 6, column = (j * size) >> 6;
      const double u = (double(column) + 0.5 - half_size) * inv_focal;
      const double v = (double(row) + 0.5 - half_size) * inv_focal;
      const double inv_z = 1.0 / (double(sp.z) + cur_s);
      const double inv_z2 = inv_z * inv_z;
      const double jx = -double(sp.x) * inv_z2;
      const double jy = -double(sp.y) * inv_z2;
      local_grad += jx * (double(sp.x) * inv_z - u) + jy * (double(sp.y) * inv_z - v);
      local_hess += jx * jx + jy * jy;
    }
    s_val[tid] = local_grad;
    s_val2[tid] = local_hess;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_val[tid] += s_val[tid + stride];
        s_val2[tid] += s_val2[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      if (!(s_val2[0] > 0.0)) {
        s_done = 1;
      } else {
        s_step = -s_val[0] / (s_val2[0] * (1.0 + s_damping));
        s_trial_s = cur_s + s_step;
      }
    }
    __syncthreads();
    if (s_done)
      break;

    const double trial_s = s_trial_s;
    double local_trial = 0.0;
    if (s_nearest + trial_s > 1e-6) {
      for (int k = tid; k < 4096; k += 256) {
        const float4 sp = f_samples[k];
        if (sp.w <= 0.f)
          continue;
        const int i = k >> 6, j = k & 63;
        const int row = (i * size) >> 6, column = (j * size) >> 6;
        const double u = (double(column) + 0.5 - half_size) * inv_focal;
        const double v = (double(row) + 0.5 - half_size) * inv_focal;
        const double inv_z = 1.0 / (double(sp.z) + trial_s);
        const double ex = double(sp.x) * inv_z - u;
        const double ey = double(sp.y) * inv_z - v;
        local_trial += ex * ex + ey * ey;
      }
    }
    s_val[tid] = local_trial;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride)
        s_val[tid] += s_val[tid + stride];
      __syncthreads();
    }
    if (tid == 0) {
      const double trial = (s_nearest + trial_s > 1e-6) ? s_val[0] : CUDART_INF;
      if (trial < s_current) {
        const bool converged =
            fabs(s_step) < 1e-9 * (1.0 + fabs(cur_s)) || (s_current - trial) < 1e-12 * s_current;
        s_shift = trial_s;
        s_current = trial;
        s_damping = fmax(s_damping / 10.0, 1e-9);
        if (converged)
          s_done = 1;
      } else if ((s_damping *= 10.0) > 1e9) {
        s_done = 1;
      }
    }
    __syncthreads();
    if (s_done)
      break;
  }
  if (tid == 0) {
    const bool ok = isfinite(s_current);
    shift_ok[f] = ok ? 1 : 0;
    shifts[f] = ok ? s_shift : 0.0;
  }
}

__global__ void BuildMogeFaceEstimatesKernel(const float* points, const float* normals,
                                             const float* mask, const uint8_t* face_valid,
                                             const double* shifts, const uint8_t* shift_ok,
                                             const float* metric_scales, const double* to_camera,
                                             int size, double focal, float* out_distance,
                                             float* out_normal, uint32_t* valid_counts) {
  __shared__ unsigned int block_valid[256];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  const int f = blockIdx.y;
  const size_t face_pixels = size_t(size) * size;
  unsigned int is_valid = 0;
  if (idx < int(face_pixels)) {
    const size_t p_idx = size_t(f) * face_pixels + size_t(idx);
    const float pz = points[3 * p_idx + 2];
    const float nx0 = normals[3 * p_idx], ny0 = normals[3 * p_idx + 1],
                nz0 = normals[3 * p_idx + 2];
    const float n0_len = sqrtf(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
    const bool valid_px = face_valid[p_idx] && mask[p_idx] > .5f && isfinite(pz) &&
                          isfinite(n0_len) && n0_len > 1e-6f;
    const float depth = float(double(pz) + shifts[f]);
    if (shift_ok[f] && valid_px && depth > 0.f) {
      const int v = idx / size, u = idx % size;
      const float focal_f = float(focal);
      const float rx = (float(u) + 0.5f - float(size) * 0.5f) / focal_f;
      const float ry = (float(v) + 0.5f - float(size) * 0.5f) / focal_f;
      const float ray_norm = sqrtf(rx * rx + ry * ry + 1.f);
      const double* tc = to_camera + size_t(f) * 9;
      const float inv_n0 = 1.f / n0_len;
      const float t0 = float(tc[0]), t1 = float(tc[1]), t2 = float(tc[2]);
      const float t3 = float(tc[3]), t4 = float(tc[4]), t5 = float(tc[5]);
      const float t6 = float(tc[6]), t7 = float(tc[7]), t8 = float(tc[8]);
      float nx = (t0 * nx0 + t1 * ny0 + t2 * nz0) * inv_n0;
      float ny = (t3 * nx0 + t4 * ny0 + t5 * nz0) * inv_n0;
      float nz = (t6 * nx0 + t7 * ny0 + t8 * nz0) * inv_n0;
      const float cx = t0 * rx + t1 * ry + t2;
      const float cy = t3 * rx + t4 * ry + t5;
      const float cz = t6 * rx + t7 * ry + t8;
      if (nx * cx + ny * cy + nz * cz > 0.f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
      }
      out_distance[p_idx] = depth * ray_norm * metric_scales[f];
      out_normal[3 * p_idx] = nx;
      out_normal[3 * p_idx + 1] = ny;
      out_normal[3 * p_idx + 2] = nz;
      is_valid = 1;
    } else {
      out_distance[p_idx] = 0.f;
      out_normal[3 * p_idx] = 0.f;
      out_normal[3 * p_idx + 1] = 0.f;
      out_normal[3 * p_idx + 2] = 0.f;
    }
  }
  block_valid[tid] = is_valid;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride)
      block_valid[tid] += block_valid[tid + stride];
    __syncthreads();
  }
  if (tid == 0 && block_valid[0] > 0)
    atomicAdd(valid_counts + f, block_valid[0]);
}
}  // namespace

void SampleMogeFaces(const uint8_t* prefiltered, int pre_w, int pre_h, const double* source_params,
                     int src_w, int src_h, double source_radius, double sx, double sy,
                     const double* to_camera, Vec3d omega, int rolling, int axis, int faces,
                     int face_size, double focal, float* out_chw, uint8_t* out_face_valid,
                     StreamHandle stream_handle) {
  if (faces <= 0)
    return;
  const dim3 grid(unsigned((size_t(face_size) * face_size + 255) / 256), unsigned(faces));
  SampleMogeFacesKernel<<<grid, 256, 0, ToCudaStream(stream_handle)>>>(
      prefiltered, pre_w, pre_h, source_params, src_w, src_h, source_radius, sx, sy, to_camera,
      make_double3(omega.x, omega.y, omega.z), rolling, axis, face_size, focal, out_chw,
      out_face_valid);
  CudaCheck(cudaGetLastError());
}

void SampleMogeShiftGrid(const float* points, const float* mask, const uint8_t* face_valid,
                         int faces, int size, Vec4f* samples, StreamHandle stream_handle) {
  if (faces <= 0)
    return;
  const dim3 grid(unsigned((64 * 64 + 255) / 256), unsigned(faces));
  SampleMogeShiftGridKernel<<<grid, 256, 0, ToCudaStream(stream_handle)>>>(
      points, mask, face_valid, size, reinterpret_cast<float4*>(samples));
  CudaCheck(cudaGetLastError());
}

void SolveMogeShifts(const Vec4f* samples, int faces, int size, double focal, double* shifts,
                     uint8_t* shift_ok, StreamHandle stream_handle) {
  if (faces <= 0)
    return;
  SolveMogeShiftsKernel<<<unsigned(faces), 256, 0, ToCudaStream(stream_handle)>>>(
      reinterpret_cast<const float4*>(samples), size, focal, shifts, shift_ok);
  CudaCheck(cudaGetLastError());
}

void BuildMogeFaceEstimates(const float* points, const float* normals, const float* mask,
                            const uint8_t* face_valid, const double* shifts,
                            const uint8_t* shift_ok, const float* metric_scales,
                            const double* to_camera, int faces, int size, double focal,
                            float* out_distance, float* out_normal, uint32_t* valid_counts,
                            StreamHandle stream_handle) {
  if (faces <= 0)
    return;
  const dim3 grid(unsigned((size_t(size) * size + 255) / 256), unsigned(faces));
  BuildMogeFaceEstimatesKernel<<<grid, 256, 0, ToCudaStream(stream_handle)>>>(
      points, normals, mask, face_valid, shifts, shift_ok, metric_scales, to_camera, size, focal,
      out_distance, out_normal, valid_counts);
  CudaCheck(cudaGetLastError());
}
}  // namespace geosun::supervision_gpu
