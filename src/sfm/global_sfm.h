#pragma once
#include "sfm/rig.h"
#include "sfm/sfm_internal.h"
#include <Eigen/Core>
#include <cstdint>
#include <optional>
#include <vector>

namespace geosun {

struct GlobalRotationResult {
  std::vector<Eigen::Matrix3d> rotations;
  std::vector<uint8_t> in_component;
  uint32_t root_image = 0;
  bool in_enh_rot_frame = false;
  std::optional<Eigen::Matrix3d> rig_rotation;
  std::vector<uint8_t> clean_pair_mask;
  Json report;
};

// Stage 1: Chatterjee-Govindu SO(3) L1 -> Geman-McClure IRLS global rotation averaging
// fusing verified visual pairs, verified IMU relative rotations, and soft stereo Rig links.
GlobalRotationResult SolveGlobalRotations(const Scene& scene, const std::vector<Pair>& pairs,
                                          const ImuPriorContext& imu,
                                          const std::vector<RigFrame>& rig_frames);

// Stage 1b: Metric odometry consistency filter (active when ENH navigation + verified IMU anchor
// Stage-1 rotations). Rejects periodic spatial-aliasing pairs whose visual translation direction
// or locally-anchored metric baseline scale contradicts the loop-free odometry skeleton beyond the
// bent-SLAM drift envelope. Updates rot.clean_pair_mask in-place and clears rejected pairs'
// inliers so downstream tracks, positioning, PnP rescue, and seam audit stay alias-free.
Json FilterMetricAliasPairs(const Scene& scene, const Reconstruction& model,
                            std::vector<Pair>& pairs,
                            const std::vector<Eigen::Vector3d>& navigation,
                            const ImuPriorContext& imu,
                            const std::vector<RigFrame>& rig_frames,
                            GlobalRotationResult& rot, int workers);

struct GlobalPositionResult {
  std::vector<Eigen::Vector3d> centers;
  std::vector<uint8_t> valid;
  Eigen::Vector3d rig_translation = Eigen::Vector3d::Zero();
  bool aligned_to_nav = false;
  Json report;
};

// Stage 2: Coordinate-frame-consistent 3-path pre-init + GLOMAP-style joint (C_i, X_k, t_ext)
// normalized-ray global positioning + Step 2c robust SE(3) alignment to ENH navigation (updates
// rot.rotations in-place when aligning to ENH).
GlobalPositionResult SolveGlobalPositions(const Scene& scene, const Reconstruction& model,
                                          const std::vector<Pair>& clean_pairs, const Tracks& graph,
                                          const std::vector<Eigen::Vector3d>& navigation,
                                          const ImuPriorContext& imu,
                                          const std::vector<RigFrame>& rig_frames,
                                          GlobalRotationResult& rot, int workers);

// Stage 3: Parallel multi-view robust triangulation over clean Tracks (deduplicating same-image
// observations, selecting best-support pair among widest-parallax pairs + RefinePoint + min_range).
Json GlobalTriangulateTracks(Reconstruction& model, const Tracks& graph,
                             std::vector<uint64_t>& points, int workers, double min_range = 0.0);

}  // namespace geosun
