#pragma once
#include "gpu/inference.h"
#include "geometry/camera.h"
#include "geometry/model.h"

namespace geosun {
// MoGe-2 runs on square pinhole faces of a fisheye lens: a front face and, for a wide lens, rings
// of tilted faces. Each face is estimated on its own and gathered onto the supervision grid.
struct MonocularFace {
  Eigen::Matrix3d rotation;  // lens camera ray -> face frame
};
// One face covering a grid pixel, at face pixel coordinates (pixel centres at integers).
struct FaceSample {
  float x = 0, y = 0, weight = 0;
  uint8_t face = 0;
};
struct MonocularLens {
  static constexpr int MaxSamples = 3;
  Camera source, grid;
  int size = 0;
  double half_degrees = 0, focal = 0, prefilter = 1;
  int prefilter_width = 0, prefilter_height = 0;
  double prefilter_sx = 1, prefilter_sy = 1;
  std::vector<double> ring_tilts;  // degrees
  std::vector<MonocularFace> faces;
  // Up to MaxSamples faces per grid pixel by descending weight; count 0 outside the domain.
  std::vector<std::array<FaceSample, MaxSamples>> samples;
  std::vector<uint8_t> counts;
  Image rays;  // PixelType::F32, 3 channels: unit grid ray per pixel, zero outside valid domain
  Image Prefilter(ImageView rgb) const;
  int SamplesAtRay(const Eigen::Vector3d& ray_ref,
                   std::array<FaceSample, MaxSamples>& out) const;
  Json ToJson() const;
};
// Half field of view of the faces covering the lens: wide enough for scene context and shared
// across depth and normals in one inference pass per face.
constexpr double FaceHalfDegrees = 45;
// Faces of size x size pixels and the given field of view covering every valid ray of the grid
// camera with at least 5 degrees to a face edge; source is the photo calibration.
MonocularLens PlanMonocularLens(const Camera& source, const Camera& grid, int size,
                                double half_degrees);
struct FaceEstimate {
  Image distance;  // PixelType::F32, 1ch: distance along lens ray in MoGe metric scale, 0 invalid
  Image normal;    // PixelType::F32, 3ch: unit normal in lens camera frame, facing camera
  ImageView distance_view;
  ImageView normal_view;
  std::shared_ptr<const void> backing;
  double shift = 0, metric_scale = 0;
  size_t valid = 0;
  ImageView DistanceView() const { return distance_view.Empty() ? distance.View() : distance_view; }
  ImageView NormalView() const { return normal_view.Empty() ? normal.View() : normal_view; }
  Json ToJson() const;
};
class MonocularEstimator {
  struct Workspace;
  Models& models_;
  int size_;
  std::unique_ptr<Workspace> workspace_;

 public:
  explicit MonocularEstimator(Models& models);
  ~MonocularEstimator();
  int FaceSize() const { return size_; }
  // prefiltered is the RGB8 photo produced by lens.Prefilter(rgb); GPU resampling rotates faces
  // along omega when rolling is true.
  std::vector<FaceEstimate> Estimate(const MonocularLens& lens, ImageView prefiltered,
                                     const Eigen::Vector3d& omega = Eigen::Vector3d::Zero(),
                                     int axis = 1, bool rolling = false);
};
struct MogeSsiResult {
  Image depth_u16;       // PixelType::U16, 1ch: 0 unobserved/hole; sparse observed [min_d, max_d] -> [1311, 65535]
  Image normal_oct16;    // PixelType::U16, 1ch: 0 invalid; decoupled dense octahedral unit normal in OpenCV frame
  Image normal_rgb;      // PixelType::U8, 3ch (BGR byte order for PNG RGB): round(127.5*(n+1))
  Image moge_invalid;    // PixelType::U8, 1ch on supervision grid: 255 where w_sum == 0
  Image observed_depth;  // PixelType::F32, 1ch: verified sparse LAS/SfM ray distance (m), 0 unobserved
  Image metric_depth;    // PixelType::F32, 1ch: internal coarse aligned MoGe depth (m) for OOB/masking only
  double min_distance = 0.0;
  double max_distance = 0.0;
  std::vector<double> face_scales;
  Json report;
};
struct SfmDepthAnchor {
  uint32_t pixel = 0;     // Linear index y * w + x on the supervision grid
  float depth_m = 0.f;    // Metric ray distance from camera centre (with readout motion applied)
  float weight = 1.f;     // Visual triangulation quality weight in (0, 1]
  uint8_t is_direct = 1;  // 1 if directly observed by this image (unoccluded), 0 if covisible
};
// Route B supervision map builder: blends MoGe-2 camera-facing unit normals across all allowed
// pixels (decoupled from depth), runs overlap-coupled affine fit purely as internal coarse depth
// for penetration/drift filtering and OOB/mask generation, fuses coplanar high-confidence LAS
// normals, and exports strictly verified sparse observed LAS/SfM ray depths into depth_u16.
MogeSsiResult EncodeMogeSsiMaps(const MonocularLens& lens,
                                const std::vector<FaceEstimate>& faces,
                                ImageView allowed,
                                const Eigen::Vector3d* omega,
                                int axis,
                                const Image* las_depth = nullptr,
                                const std::vector<uint32_t>* las_normal_codes = nullptr,
                                bool need_moge_invalid = true,
                                bool need_normal_rgb = true,
                                const std::vector<SfmDepthAnchor>* sfm_anchors = nullptr);
}  // namespace geosun
