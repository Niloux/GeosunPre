#pragma once
#include "geometry/camera.h"
#include "io/las.h"

namespace geosun {
struct Reconstruction;
struct Exposure {
  uint32_t id = 0, camera = 0;
  std::string name;
  fs::path source;
  int frame = 0, week = 0;
  double seconds = 0, pose_seconds = 0;
  Eigen::Vector3d navigation_raw;
  Json source_file;
};
// Caller-given source files; nothing is discovered from a directory layout.
struct SceneInputs {
  fs::path project, camera_positions, navigation, enh, las;
  std::vector<fs::path> photos;  // directories holding the pose-bound L/R JPEGs
  Json ToJson() const;
  static SceneInputs FromJson(const Json& value);
};
struct Scene : SceneInputs {
  std::array<Camera, 2> cameras;
  std::vector<Exposure> images;
  Json sources;
  Json ToJson() const;
  static Scene FromJson(const Json& value);
};
Scene ReadScene(const SceneInputs& inputs);
cv::Mat ReadImage(const fs::path& path, int mode);
void WriteImage(const fs::path& path, const cv::Mat& image, int png_compression = -1);
struct ResizeCoefficients {
  int start;
  std::vector<int32_t> values;
};
std::vector<ResizeCoefficients> ResizeWeights(int input, int output);
Json ImageHeader(const fs::path& path);
std::vector<Eigen::Vector3d> NavigationPositions(const Scene& scene);
// The scene LAS header in the navigation frame: a LAS in ECEF is converted to it.
LasHeader ReadSceneLas(const Scene& scene);
// Trajectory velocity in the LAS frame (m/s) at every exposure, from +-50 ms of navigation.
std::vector<Eigen::Vector3d> NavigationVelocities(const Scene& scene);
struct ExposureKinematics {
  std::vector<Eigen::Vector3d> velocity;
  std::vector<Eigen::Vector3d> lever_arm;
  std::vector<Eigen::Vector3d> body_position;
  std::vector<Eigen::Quaterniond> body_rotation;
  std::vector<Eigen::Vector3d> omega_world;
  bool has_attitude = false;
};
// High-precision ENH trajectory velocity (within +-half_window_s[camera]), rigid lever arm
// (lens minus trajectory), and 200 Hz IMU attitude/angular velocity in the LAS frame at every
// exposure (shifted by time_offset_s on the POS clock when calibrated).
ExposureKinematics ReadExposureKinematics(const Scene& scene, double time_offset_s = 0.,
                                          std::array<double, 2> half_window_s = {0.02, 0.02});
// Self-calibrates a shared exposure-to-IMU clock offset (s) by minimizing per-lens boresight
// attitude scatter across registered images. Returns 0.0 when unavailable or improvement is minor.
double EstimateImuTimeOffset(const Scene& scene, const Reconstruction& model, Json& report);
}  // namespace geosun
