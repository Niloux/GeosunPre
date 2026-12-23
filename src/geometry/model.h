#pragma once
#include "geometry/camera.h"
#include <array>
#include <cstdint>
#include <set>
#include <vector>

namespace geosun {
constexpr uint64_t NoPoint = UINT64_MAX;
constexpr double ShutterRotationBound = 0.25;
constexpr double ShutterReadoutBound = .05;
inline Eigen::Matrix3d SkewSymmetric(const Eigen::Vector3d& w) {
  Eigen::Matrix3d k;
  k << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0;
  return k;
}
inline Eigen::Matrix3d RodriguesMatrix(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  const double t2 = theta * theta;
  const double a = theta < 1e-4 ? 1. - t2 / 6. + t2 * t2 / 120. : std::sin(theta) / theta;
  const double b = theta < 1e-4 ? .5 - t2 / 24. + t2 * t2 / 720. : (1. - std::cos(theta)) / t2;
  const Eigen::Matrix3d k = SkewSymmetric(w);
  return Eigen::Matrix3d::Identity() + a * k + b * (k * k);
}
inline Eigen::Matrix3d LeftJacobianSO3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  const double t2 = theta * theta;
  const double b = theta < 1e-4 ? .5 - t2 / 24. + t2 * t2 / 720. : (1. - std::cos(theta)) / t2;
  const double c =
      theta < 1e-4 ? (1. / 6.) - t2 / 120. + t2 * t2 / 5040. : (theta - std::sin(theta)) / (t2 * theta);
  const Eigen::Matrix3d k = SkewSymmetric(w);
  return Eigen::Matrix3d::Identity() + b * k + c * (k * k);
}
struct Observation {
  uint32_t image, feature;
};
struct ModelImage {
  uint32_t camera = 0;
  Pose pose;
  bool registered = false;
  std::vector<Eigen::Vector2d> pixels;
  std::vector<uint64_t> points;
};
struct ModelPoint {
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  std::array<uint8_t, 3> color{127, 127, 127};
  double error = 0;
  std::vector<Observation> track;
};
// Rolling-shutter motion of every image. The sensor reads out along one image axis, rows (y) or
// columns (x); a pixel at coordinate c on that axis was exposed at the readout fraction
// s = (c - size / 2) / size from the reference (middle-line) pose. Its camera point is
// Exp(s [rotation]x) (v - s readout velocity), where v is the reference camera point, rotation the
// camera-frame rotation vector over one full readout and velocity the camera-frame velocity in m/s.
// The readout time is shared by each lens; its sign carries the line order.
struct ShutterMotion {
  std::vector<Eigen::Vector3d> rotation, velocity;
  std::array<double, 2> readout{};
  int axis = 1;  // 1: rows, 0: columns
  double Fraction(const Camera& camera, const Eigen::Vector2d& pixel) const {
    const double size = axis ? camera.height : camera.width;
    return (pixel[axis] - size / 2) / size;
  }
  // Camera point of reference camera point v for an observation at readout fraction s.
  Eigen::Vector3d Apply(uint32_t image, uint32_t camera, double s, const Eigen::Vector3d& v) const {
    const Eigen::Vector3d b = v - s * readout[camera] * velocity[image];
    return RodriguesMatrix(s * rotation[image]) * b;
  }
  // Inverse of Apply for the same readout fraction.
  Eigen::Vector3d Reference(uint32_t image, uint32_t camera, double s,
                            const Eigen::Vector3d& moved) const {
    return RodriguesMatrix(-s * rotation[image]) * moved + s * readout[camera] * velocity[image];
  }
};
struct PlaneConstraint {
  uint64_t point;
  Eigen::Vector3d center, normal;
  double sigma;
};
struct AlignmentLimits {
  double support_fraction = .25, median_m = .1, p90_m = .3;
  double median_px = 2, p90_px = 4;
};
struct AlignmentResidual {
  size_t nearest = 0;
  double distance = 0., plane = 0.;
  bool supported = false;
};
// Pixel window of a lens's photos; see ValidDomainCrop.
struct CropWindow {
  int x = 0, y = 0, width = 0, height = 0;
  Json ToJson() const { return {{"x", x}, {"y", y}, {"width", width}, {"height", height}}; }
};
// Minimum physical radial distances (m) from a camera optical center:
// - MinMetricRangeM (10 cm) guards metric SfM / cleanup against zero-baseline inside-the-lens
//   phantom points (e.g., 0.6-3 cm artifacts from <1 mm stationary baselines).
// - MinShutterRangeM (20 cm) is shared by rolling-shutter training, validation, refit, and export.
inline constexpr double MinMetricRangeM = 0.10;
inline constexpr double MinShutterRangeM = 0.20;

struct Reconstruction {
  std::array<Camera, 2> cameras;
  std::vector<ModelImage> images;
  std::vector<ModelPoint> points;
  uint32_t gauge_image = 0, scale_image = 1;
  double gauge_baseline = 1;
  size_t Registered() const;
  size_t Observations() const;
  void Apply(const Similarity& transform);
  void RebuildReferences();
  void Filter(double max_error = 6, double min_angle_degrees = .5, int workers = 0,
              const ShutterMotion* motion = nullptr, double min_range = 0.);
  void FilterSubset(const std::set<uint32_t>& subset_images, double max_error = 6,
                    double min_angle_degrees = .5, double min_range = 0.);
  // Mean reprojection distance of a point over its track, 0 for an empty track.
  double PointError(const ModelPoint& point) const;
};
Eigen::Matrix3d Readout(const ShutterMotion& motion, uint32_t image, double s);
Eigen::Vector3d Exposed(const Reconstruction& model, const ShutterMotion& motion,
                        const Observation& o, const Eigen::Vector3d& point);
double ShutterError(const Reconstruction& model, const ShutterMotion& motion, const Observation& o,
                    const Eigen::Vector3d& point);
// Mean rolling-shutter reprojection error of a point over its track.
double ShutterPointError(const Reconstruction& model, const ShutterMotion& motion,
                         const ModelPoint& point);
Json MotionToJson(const ShutterMotion& motion, const Reconstruction& model);
ShutterMotion MotionFromJson(const Json& value, size_t images);
}  // namespace geosun
