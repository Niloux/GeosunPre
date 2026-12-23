#pragma once
#include "gpu/inference.h"
#include "geometry/camera.h"
#include "geometry/model.h"

namespace geosun {
// MoGe-2 runs on square pinhole faces of a fisheye lens: a single face for narrow lenses or a
// gravity-upright ring of wide-FOV faces for wide fisheye lenses, gathered onto the supervision grid.
struct MonocularFace {
  Eigen::Matrix3d rotation;  // lens camera ray -> face frame (default camera-upright)
};
// One face covering a grid pixel, at face pixel coordinates (pixel centres at integers).
struct FaceSample {
  float x = 0, y = 0, weight = 0;
  uint8_t face = 0;
};
struct MonocularLens {
  static constexpr int MaxSamples = 6;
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
  size_t covered_pixels = 0;
  Image rays;  // PixelType::F32, 3 channels: unit grid ray per pixel, zero outside valid domain
  Image Prefilter(ImageView rgb) const;
  // Returns per-face camera->face rotations aligned to the given camera-frame gravity up vector.
  std::vector<Eigen::Matrix3d> FaceRotationsForUp(const Eigen::Vector3d& up_cam) const;
  int SamplesAtRay(const Eigen::Vector3d& ray_ref,
                   std::array<FaceSample, MaxSamples>& out) const;
  Json ToJson() const;
};
// Half field of view of the faces covering the lens: wide enough (110 deg) so every face spans
// from the optical centre to room/horizon context in one inference pass per face.
constexpr double FaceHalfDegrees = 55;
// Faces of size x size pixels and the given field of view covering every valid ray of the grid
// camera with at least 5 degrees to a face edge; source is the photo calibration.
MonocularLens PlanMonocularLens(const Camera& source, const Camera& grid, int size,
                                double half_degrees, bool build_pixel_cache = true);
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
  // along omega when rolling is true and aligns face vertical axes to world_up_cam when provided.
  std::vector<FaceEstimate> Estimate(const MonocularLens& lens, ImageView prefiltered,
                                     const Eigen::Vector3d& omega = Eigen::Vector3d::Zero(),
                                     int axis = 1, bool rolling = false,
                                     const Eigen::Vector3d* world_up_cam = nullptr);
};
struct MogeSsiResult {
  Image depth_u16;          // PixelType::U16, 1ch: 0 invalid/hole; verified LAS [min_d, max_d] -> [1311, 65535]
  Image normal_rgb;         // PixelType::U8, 3ch (BGR byte order for PNG RGB): round(127.5*(n+1))
  Image moge_invalid;       // PixelType::U8, 1ch on supervision grid: 255 where w_sum == 0
  Image metric_depth;       // PixelType::F32, 1ch: internal coarse 1-scalar MoGe depth (OOB/sky/normal gating only)
  Image verified_las_depth; // PixelType::F32, 1ch: sparse verified raw LAS ray distance (m), 0 in holes/rejected
  double min_distance = 0.0;
  double max_distance = 0.0;
  std::vector<double> face_scales;
  Json report;
};
// Suppresses background penetration behind connected foreground LAS surfaces while preventing
// isolated single-pixel shallow stray returns from eroding surrounding background walls.
Image CleanLasDepth(ImageView las_depth, ImageView allowed);
// Marks pixels on the supervision grid where passive RGB has collapsed into underexposed
// black crush or overexposed highlight clipping with negligible local 5x5 contrast.
Image BuildPhotometricBlindMask(ImageView rgb_grid);
// Computes coarse 1-scalar-per-face MoGe depth for internal OOB/sky/hole/ghost checks, verifies
// raw cleaned LAS ray distances per pixel without interpolation or bilateral filling (zeroing
// holes, normal conflicts, back-wall penetrations, foreground ghosts, and low-support frames;
// relaxing MoGe veto to local 5x5 LiDAR surface coherence on photometrically blind pixels),
// fuses planar LAS normals strictly on verified LAS pixels, and independently encodes dense
// OpenCV camera-frame normals for all allowed foreground pixels.
MogeSsiResult EncodeMogeSsiMaps(const MonocularLens& lens,
                                const std::vector<FaceEstimate>& faces,
                                ImageView allowed,
                                const Eigen::Vector3d* omega,
                                int axis,
                                const Image* las_depth = nullptr,
                                const std::vector<uint32_t>* las_normal_codes = nullptr,
                                bool need_moge_invalid = true,
                                const Eigen::Vector3d* world_up_cam = nullptr,
                                ImageView rgb_blind = {});
}  // namespace geosun
