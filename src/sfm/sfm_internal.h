#pragma once
#include "sfm/reconstruction.h"
#include "sfm/optimization.h"
#include "geometry/model.h"
#include "io/cache.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace geosun {

struct Pair {
  uint32_t a, b;
  Pose relative;
  std::vector<Match> inliers;
  double angle = 0;
};

struct Measurement {
  Eigen::Vector3d ray;
  Eigen::Matrix<double, 3, 2> derivative;
};

using FeatureColors = std::vector<std::vector<std::array<uint8_t, 3>>>;

struct ImuPriorContext {
  bool available = false;
  std::vector<Eigen::Quaterniond> body_rotation;
  std::array<Eigen::Matrix3d, 2> boresight{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
  std::array<bool, 2> verified{false, false};
  std::array<double, 2> boresight_median_deg{-1., -1.};
  std::array<std::string, 2> source{"none", "none"};
  size_t pairs_checked = 0, pairs_rescued = 0, pairs_overruled = 0, pairs_rejected = 0;
  size_t pnp_rescued = 0, pnp_overruled = 0, pnp_rejected = 0;

  void Initialize(const Scene& scene);
  bool RelativeRotation(const Scene& scene, uint32_t a, uint32_t b, Eigen::Matrix3d& R_ba) const;
  void CalibrateHandEye(const Scene& scene, const std::vector<Pair>& pairs);
  void RefreshFromNavigationModel(const Reconstruction& model);
  std::vector<RelativeRotationPrior> BuildRelativeRotationPriors(const Scene& scene) const;
};

std::vector<BodyRelativePositionPrior> BuildBodyRelativePositionPriors(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Vector3d>& navigation, const ImuPriorContext& imu);

struct FeatureCompaction {
  std::vector<std::vector<Eigen::Vector2d>> original_pixels;
  FeatureColors original_colors;
  std::vector<std::vector<uint32_t>> new_to_old, old_to_new;
  size_t features_before = 0, features_after = 0;

  void Compact(Reconstruction& model, std::vector<Pair>& pairs, FeatureColors& colors);
  uint32_t EnsureFeature(Reconstruction& model, FeatureColors& colors,
                         std::vector<std::vector<uint32_t>>& lookup, uint32_t img,
                         uint32_t old_feat, size_t* restored_count = nullptr);
  void ExpandInPlace(Reconstruction& model) const;
  Reconstruction ExpandedCopy(const Reconstruction& model) const;
};

struct Tracks {
  std::vector<std::vector<Observation>> tracks;
  std::vector<std::vector<uint32_t>> lookup;
  explicit Tracks(const Reconstruction& model, const std::vector<Pair>& pairs);
};

Measurement Measure(const Camera& camera, const Eigen::Vector2d& pixel);
std::vector<Eigen::Matrix3d> FivePoint(const std::array<Eigen::Vector3d, 5>& a,
                                       const std::array<Eigen::Vector3d, 5>& b);
bool Triangulate(const Pose& a, const Pose& b, const Eigen::Vector3d& ra, const Eigen::Vector3d& rb,
                 Eigen::Vector3d& point);
double RotationAngleDeg(const Eigen::Matrix3d& R);

std::optional<Similarity> FitImuAnchoredSimilarity(const Scene& scene, const Reconstruction& model,
                                                   const ImuPriorContext& imu,
                                                   const std::vector<uint32_t>& ids,
                                                   const std::vector<Eigen::Vector3d>& centers,
                                                   const std::vector<Eigen::Vector3d>& targets);

Pair VerifyKnownRotation(const Scene& scene, const Reconstruction& model, const MatchSet& matches,
                         const Eigen::Matrix3d& R_prior, const Pose* free_pose = nullptr);

std::vector<Pair> VerifyPairs(const Scene& scene, const Reconstruction& model,
                              const std::filesystem::path& work,
                              const std::vector<std::array<uint32_t, 2>>& candidates, int workers,
                              ImuPriorContext& imu);

bool AddPoint(Reconstruction& model, const std::vector<Observation>& observations,
              uint64_t& identity, bool refine = false, double min_range = 0.0);

size_t Correspondences(const Reconstruction& model, const std::vector<Pair>& pairs,
                       const std::vector<size_t>& neighbors, uint32_t id,
                       std::vector<Eigen::Vector3d>* xyz = nullptr,
                       std::vector<uint32_t>* features = nullptr,
                       std::vector<uint64_t>* identities = nullptr);

struct PoseEstimate {
  enum class ImuAction { None, Rescued, Overruled, Rejected };
  bool ok = false;
  Pose pose;
  size_t inliers = 0;
  size_t occupied_cells = 0;
  ImuAction imu_action = ImuAction::None;
};

bool SolvePnPKnownRotation(const Camera& cam, const ModelImage& image,
                           const std::vector<Eigen::Vector3d>& xyz,
                           const std::vector<uint32_t>& features, const Eigen::Matrix3d& R_pred,
                           const Eigen::Vector3d* navigation, uint32_t id, Pose& out_pose,
                           size_t* out_inliers = nullptr, size_t* out_cells = nullptr);

PoseEstimate EstimateImagePose(const Scene& scene, const Reconstruction& model,
                               const std::vector<Pair>& pairs,
                               const std::vector<size_t>& neighbors, uint32_t id,
                               const std::vector<Eigen::Vector3d>& xyz,
                               const std::vector<uint32_t>& features,
                               const Eigen::Vector3d* navigation, const ImuPriorContext& imu,
                               bool in_nav_frame);

Eigen::Vector3d LocalNavigationTarget(const Scene& scene, const Reconstruction& model,
                                      const std::vector<Pair>& pairs,
                                      const std::vector<size_t>& neighbors,
                                      const std::vector<Eigen::Vector3d>& positions, uint32_t id,
                                      Eigen::Vector3d* out_offset = nullptr,
                                      double* out_spread = nullptr);

Json DiagnoseStallNavigationGate(const Scene& scene, const Reconstruction& model,
                                 const std::vector<Pair>& pairs,
                                 const std::vector<std::vector<size_t>>& adjacency,
                                 const std::vector<Eigen::Vector3d>& positions,
                                 const ImuPriorContext& imu, bool in_nav_frame,
                                 const std::vector<uint32_t>& missing);

size_t GuidedRegisterStalled(const std::filesystem::path& work, const Scene& scene,
                             Reconstruction& m, const std::vector<Pair>& pairs,
                             const std::vector<std::vector<size_t>>& adjacency,
                             const std::vector<Eigen::Vector3d>& positions,
                             const ImuPriorContext& imu, FeatureCompaction& compaction,
                             FeatureColors& colors, Tracks& graph, std::vector<uint64_t>& points,
                             std::set<uint32_t>& recent, size_t& attempted_images);

Json GuidedDensifyTracks(const std::filesystem::path& work, Reconstruction& m,
                         const std::vector<Pair>& pairs,
                         const std::vector<std::vector<size_t>>& adjacency,
                         FeatureCompaction& compaction, FeatureColors& colors, Tracks& graph,
                         double min_range = 0.0);

}  // namespace geosun
