#pragma once
#include "geometry/model.h"
#include "io/las.h"
#include <optional>

namespace geosun {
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
  fs::path project, camera_calib, camera_positions, navigation, enh, las;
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
inline double ExposureTime(const Exposure& e) { return e.week * 604800. + e.seconds; }
Image ReadImage(const fs::path& path, ImageReadMode mode);
void WriteImage(const fs::path& path, ImageView image, int png_compression = -1);
Json ImageHeader(const fs::path& path);
struct GsmkHeader {
  uint32_t width = 0;
  uint32_t height = 0;
};
GsmkHeader ProbeGsmkHeader(const fs::path& path);
void EncodeGsmk(ImageView image, std::vector<uint8_t>& out_bytes, const fs::path& path);
Image DecodeGsmk(const std::vector<uint8_t>& bytes, ImageReadMode mode, const fs::path& path);
// Fast lossless RLE mask file paths (.gsmk).
inline fs::path MaskCacheFile(const fs::path& dir, uint32_t id) {
  return dir / (std::to_string(id) + ".gsmk");
}
inline fs::path RigMaskCacheFile(const fs::path& dir, int camera) {
  return dir / ("rig_mask_" + std::to_string(camera) + ".gsmk");
}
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
// exposure (shifted by time_offset_s on the POS clock when calibrated; omega_time_offset_s
// overrides the angular-rate sampling offset when provided).
ExposureKinematics ReadExposureKinematics(
    const Scene& scene, double time_offset_s = 0.,
    std::array<double, 2> half_window_s = {0.02, 0.02},
    std::optional<double> omega_time_offset_s = std::nullopt);
struct ImuLensConsistency {
  bool sufficient = false;
  bool verified = false;
  bool verified_via_relative = false;
  Eigen::Quaterniond boresight = Eigen::Quaterniond::Identity();
  double global_median_deg = -1.0;
  double relative_median_deg = -1.0;
};
// Evaluates camera-to-IMU boresight consistency for lens `cid`. Accepts unbent scenes when global
// boresight scatter <= 2.0 deg, or globally bent SLAM trajectories (global <= 8.0 deg) when
// consecutive excited same-lens pairs (dt <= 5 s, camera turn >= 2 deg) match within <= 1.0 deg
// and <= 25% of camera rotation median (strictly rejecting corrupted or static-identity IMUs).
ImuLensConsistency EvaluateLensImuConsistency(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Quaterniond>& body_rotation, uint32_t cid,
    bool always_compute_relative = false);
// Self-calibrates a shared exposure-to-IMU clock offset (s) by minimizing per-lens boresight
// attitude scatter across registered images. Returns 0.0 when unavailable or improvement is minor.
double EstimateImuTimeOffset(const Scene& scene, const Reconstruction& model, Json& report);
// Self-calibrates a shared angular-rate offset (s) around base_offset_s by minimizing 3D readout
// rotation residuals against motion. Returns base_offset_s when improvement does not pass gates.
double EstimateImuOmegaTimeOffset(const Scene& scene, const Reconstruction& model,
                                  const ShutterMotion& motion, double base_offset_s,
                                  std::array<double, 2> half_window_s, Json& report);
Json ModelRegistration(const Reconstruction& model, const Scene& scene);
// Reprojection uses the rolling-shutter projection when motion is given.
Json ModelQuality(const Reconstruction& model, const Scene& scene, double median_limit,
                  double p90_limit, const ShutterMotion* motion = nullptr, int workers = 0);
}  // namespace geosun
