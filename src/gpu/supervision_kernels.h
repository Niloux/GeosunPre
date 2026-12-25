#pragma once
#include "gpu/device.h"
#include <cstdint>
#include <vector>

namespace geosun::supervision_gpu {
constexpr double MaxDepth = 65.535;
// Half of FieldOfViewDegrees in radians, kept as the published constant.
constexpr double MaxTheta = 1.396263401595464;
// LAS surfels: K nearest neighbours within the hashed-grid reach set the point spacing and the
// footprint; the tangent plane is a trimmed PCA over a ball of at least NormalRadius.
constexpr int Neighbours = 16, MinNeighbours = 10, NormalRings = 2;
constexpr float NormalCell = .03f, NormalRadius = .03f, PlaneBand = .02f, PlaneRms = .01f,
                FootprintScale = 2.f, MaxFootprint = .03f, StraySpacing = 2.f;
// Footprints reach at most this many map pixels from the projected centre.
constexpr int MaxSplat = 3;
// raw holds the LAS integer coordinates; normal is the world-frame code (0: none) and radius
// the tangent footprint disk radius in metres (0: centre pixel only; < 0: isolated stray point
// skipped during projection).
struct Surfel {
  Vec3i raw;
  unsigned normal;
  float radius;
};
// motion holds the readout rotation and the readout translation (readout time times velocity)
// of a rolling-shutter image, both in the reference camera frame; see ShutterMotion.
// max_q2, min_qz_slope and qz_slack bound points before rolling-shutter iteration with no
// false negatives.
struct Projection {
  float rotation[9], translation[3], params[8], scales[3], motion[6], max_q2, min_qz_slope,
      qz_slack;
  int32_t ref_raw[3];
  int rolling, axis;
};
struct SurfelStats {
  uint64_t normals = 0;
  std::vector<float> radius, rms;
};

// Surfels of the slab's first own points; the rest of points is the halo.
std::vector<Surfel> SlabSurfels(const std::vector<Vec3i>& points, size_t own, Vec3i origin,
                                Vec3f scale, StreamHandle stream, SurfelStats& stats);

// Deduplicates points into 3D voxel grid centroids of side length `voxel_m` (meters).
std::vector<Vec3i> DedupVoxelCentroids(const std::vector<Vec3i>& points, Vec3i origin, Vec3f scale,
                                       float voxel_m, StreamHandle stream);
void ProjectNearest(const Surfel* points, size_t count, size_t images, const Projection* cameras,
                    const Vec3f* rays, float* nearest, int width, int height, StreamHandle stream);
void ResolveNearest(float* depths, size_t count, StreamHandle stream);
void ProjectNearestWithNormals(const Surfel* points, size_t count, size_t images,
                               const Projection* cameras, const Vec3f* rays, uint64_t* packed,
                               int width, int height, StreamHandle stream);
void ResolveNearestWithNormals(const uint64_t* packed, uint16_t* depth_mm, uint32_t* normals,
                               size_t count, StreamHandle stream);
}  // namespace geosun::supervision_gpu
