#include "geometry/monocular.h"
#include "core/image_ops.h"
#include "gpu/supervision_kernels.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace geosun {
namespace {
// The margin every planned ray keeps to the face edge.
constexpr double FaceMarginDegrees = 5;
// Rings of tilted faces step outwards by this share of the angle a face covers within its margin.
constexpr double RingStep = .85;
// The edge of an outermost ring's face lies this far beyond the widest ray of the lens.
constexpr double OuterRingDegrees = 15;
// Grid weights fall to zero over this outer band of the face, as a share of its half width.
constexpr double FeatherBand = .3;
// Fewest overlapping samples needed to align the relative scale of a tilted face.
constexpr size_t MinimumScaleOverlapSamples = 64;

double Radians(double degrees) { return degrees * Pi / 180; }
// Builds a right-handed camera->face rotation whose optical axis is z_axis and whose image up (-y)
// aligns as closely as possible with up_cam (gravity up in camera coordinates).
Eigen::Matrix3d BuildUprightRotation(const Eigen::Vector3d& z_axis, const Eigen::Vector3d& up_cam) {
  const Eigen::Vector3d az = z_axis.normalized();
  Eigen::Vector3d u = up_cam - up_cam.dot(az) * az;
  if (u.norm() < 1e-4) {
    const Eigen::Vector3d alt =
        std::abs(az.y()) < 0.9 ? Eigen::Vector3d(0.0, -1.0, 0.0) : Eigen::Vector3d(1.0, 0.0, 0.0);
    u = alt - alt.dot(az) * az;
  }
  const Eigen::Vector3d ay = -u.normalized();
  const Eigen::Vector3d ax = ay.cross(az).normalized();
  Eigen::Matrix3d cam_to_face;
  cam_to_face.row(0) = ax.transpose();
  cam_to_face.row(1) = ay.transpose();
  cam_to_face.row(2) = az.transpose();
  return cam_to_face;
}
void AddUprightRing(std::vector<Eigen::Matrix3d>& rotations, int ring, double tilt,
                    const Eigen::Vector3d& up_cam, double azimuth_offset = 0.0) {
  const Eigen::Matrix3d front = BuildUprightRotation(Eigen::Vector3d(0.0, 0.0, 1.0), up_cam);
  const Eigen::Vector3d ax0 = front.row(0).transpose();
  const Eigen::Vector3d ay0 = front.row(1).transpose();
  const Eigen::Vector3d az0 = front.row(2).transpose();
  const double st = std::sin(tilt), ct = std::cos(tilt);
  for (int k = 0; k < ring; ++k) {
    const double azimuth = azimuth_offset + 2.0 * Pi * double(k) / double(ring);
    const Eigen::Vector3d z_dir =
        st * std::cos(azimuth) * ax0 + st * std::sin(azimuth) * ay0 + ct * az0;
    rotations.push_back(BuildUprightRotation(z_dir, up_cam));
  }
}
double FaceBlendWeight(double max_abs_uv, double half_width) {
  const double m = max_abs_uv / half_width;
  if (m >= 1.0)
    return 0.0;
  const double t = std::clamp((1.0 - m) / FeatherBand, 0.0, 1.0);
  // Gentle center preference breaks plateau ties deterministically toward more straight-on views.
  return t * t * (1.0 - 0.1 * std::clamp(m, 0.0, 1.0));
}
}  // namespace
Image MonocularLens::Prefilter(ImageView rgb) const {
  if (rgb.Empty() || rgb.type != PixelType::U8 || rgb.channels != 3 ||
      rgb.width != source.width || rgb.height != source.height)
    throw std::runtime_error("Photo size differs from the lens calibration");
  if (prefilter >= 1) {
    Image out = Image::Create(rgb.width, rgb.height, 3, PixelType::U8, false);
    std::memcpy(out.bytes.data(), rgb.data, out.ByteSize());
    return out;
  }
  return Resize(rgb, prefilter_width, prefilter_height, ResizeMode::Area);
}
std::vector<Eigen::Matrix3d> MonocularLens::FaceRotationsForUp(
    const Eigen::Vector3d& up_cam) const {
  const Eigen::Vector3d eff_up =
      up_cam.norm() > 0.5 ? up_cam.normalized() : Eigen::Vector3d(0.0, -1.0, 0.0);
  const Eigen::Matrix3d front = BuildUprightRotation(Eigen::Vector3d(0.0, 0.0, 1.0), eff_up);
  const Eigen::Vector3d ax0 = front.row(0).transpose();
  const Eigen::Vector3d ay0 = front.row(1).transpose();
  const Eigen::Vector3d az0 = front.row(2).transpose();
  std::vector<Eigen::Matrix3d> out;
  out.reserve(faces.size());
  for (const auto& face : faces) {
    const Eigen::Vector3d z_canon = face.rotation.row(2).transpose();
    const Eigen::Vector3d z_dir =
        z_canon.x() * ax0 + z_canon.y() * ay0 + z_canon.z() * az0;
    out.push_back(BuildUprightRotation(z_dir, eff_up));
  }
  return out;
}
int MonocularLens::SamplesAtRay(const Eigen::Vector3d& ray_ref,
                                std::array<FaceSample, MaxSamples>& out) const {
  const double half_width = std::tan(Radians(half_degrees));
  std::array<FaceSample, 32> found{};
  int count = 0;
  for (size_t f = 0; f < faces.size(); ++f) {
    const Eigen::Vector3d q = faces[f].rotation * ray_ref;
    if (q.z() <= 0)
      continue;
    const double xn = q.x() / q.z(), yn = q.y() / q.z();
    const double weight = FaceBlendWeight(std::max(std::abs(xn), std::abs(yn)), half_width);
    const float fx = float(focal * xn + size / 2. - .5);
    const float fy = float(focal * yn + size / 2. - .5);
    if (weight > 0 && fx >= 0.f && fy >= 0.f && fx < float(size - 1) && fy < float(size - 1) &&
        count < int(found.size()))
      found[size_t(count++)] = {fx, fy, float(weight), uint8_t(f)};
  }
  std::sort(found.begin(), found.begin() + count,
            [](const FaceSample& a, const FaceSample& b) { return a.weight > b.weight; });
  const int keep = std::min(count, MaxSamples);
  for (int k = 0; k < keep; ++k)
    out[size_t(k)] = found[size_t(k)];
  return keep;
}
Json MonocularLens::ToJson() const {
  Json axes = Json::array();
  for (const auto& face : faces) {
    const Eigen::Vector3d axis = face.rotation.transpose().col(2);
    axes.push_back({axis.x(), axis.y(), axis.z()});
  }
  size_t covered = covered_pixels;
  if (covered == 0 && !counts.empty()) {
    for (const auto count : counts)
      covered += count > 0;
  }
  return {{"faces", faces.size()},
          {"face_size", size},
          {"face_field_of_view_degrees", 2 * half_degrees},
          {"edge_margin_degrees", FaceMarginDegrees},
          {"ring_tilt_degrees", ring_tilts},
          {"face_axes", axes},
          {"prefilter_scale", prefilter},
          {"grid", {grid.width, grid.height}},
          {"covered_pixels", covered}};
}
Json FaceEstimate::ToJson() const {
  return {{"valid_pixels", valid}, {"shift", shift}, {"metric_scale", metric_scale}};
}
MonocularLens PlanMonocularLens(const Camera& source, const Camera& grid, int size,
                                double half_degrees, bool build_pixel_cache) {
  if (size < 64)
    throw std::runtime_error("Monocular face size must be at least 64 pixels");
  if (!std::isfinite(half_degrees) || half_degrees <= FaceMarginDegrees || half_degrees >= 85.0)
    throw std::runtime_error("Monocular face half-FOV must lie in (5, 85) degrees");
  MonocularLens lens;
  lens.source = source;
  lens.grid = grid;
  lens.size = size;
  lens.half_degrees = half_degrees;
  lens.focal = size / (2 * std::tan(Radians(half_degrees)));
  const int w = grid.width, h = grid.height;
  const double radius = grid.Radius();
  std::vector<Eigen::Vector3d> rays(size_t(w) * h, Eigen::Vector3d::Zero());
  double widest = 0;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const double dx = (x + .5 - grid.params[2]) / grid.params[0],
                   dy = (y + .5 - grid.params[3]) / grid.params[1];
      if (dx * dx + dy * dy > radius * radius)
        continue;
      const auto ray = grid.Ray({x + .5, y + .5});
      rays[size_t(y) * w + x] = ray;
      widest = std::max(widest, std::acos(std::clamp(ray.z(), -1., 1.)));
    }
  if (widest == 0)
    throw std::runtime_error("Lens has no valid rays");
  const double edge = std::tan(Radians(half_degrees - FaceMarginDegrees));
  auto covered = [&](const std::vector<Eigen::Matrix3d>& rotations) {
    for (const auto& ray : rays) {
      if (ray.isZero())
        continue;
      bool inside = false;
      for (const auto& rotation : rotations) {
        const Eigen::Vector3d q = rotation * ray;
        if (q.z() > 0 && std::max(std::abs(q.x()), std::abs(q.y())) <= edge * q.z()) {
          inside = true;
          break;
        }
      }
      if (!inside)
        return false;
    }
    return true;
  };
  const Eigen::Vector3d cam_up(0.0, -1.0, 0.0);
  const double safe_half = Radians(half_degrees - FaceMarginDegrees);
  std::vector<Eigen::Matrix3d> rotations{Eigen::Matrix3d::Identity()};
  // Single-face plans must fit inside the roll-invariant inscribed cone so arbitrary camera roll
  // in FaceRotationsForUp never clips lens corners.
  if (widest > safe_half || !covered(rotations)) {
    bool single_ring_ok = false;
    // When a single wide-FOV upright ring covers from the optical centre to the lens boundary,
    // omit the centre-only face so every tile retains room/horizon context on close-up walls.
    if (widest <= 2.0 * safe_half - Radians(10.0) && safe_half >= Radians(35.0)) {
      const double tilt = std::clamp(0.45 * widest, Radians(25.0), safe_half - Radians(10.0));
      for (int extra = 0; extra <= 8; ++extra) {
        const int ring = 6 + extra;
        rotations.clear();
        AddUprightRing(rotations, ring, tilt, cam_up, Pi / double(ring));
        if (covered(rotations)) {
          lens.ring_tilts.push_back(tilt * 180.0 / Pi);
          single_ring_ok = true;
          break;
        }
      }
    }
    if (!single_ring_ok) {
      // Fallback for ultra-wide lenses (> 180 deg) or narrow caller-requested face FOVs.
      const double step = RingStep * Radians(2 * (half_degrees - FaceMarginDegrees)),
                   inside = Radians(half_degrees - OuterRingDegrees),
                   outer = std::max(widest - inside, inside);
      std::vector<double> tilts;
      for (double tilt = step; tilt < outer - step / 2; tilt += step)
        tilts.push_back(tilt);
      tilts.push_back(outer);
      for (const double tilt : tilts)
        lens.ring_tilts.push_back(tilt * 180 / Pi);
      for (int extra = 0;; ++extra) {
        if (extra > 8)
          throw std::runtime_error("Monocular faces cannot cover the lens field of view");
        rotations.assign(1, Eigen::Matrix3d::Identity());
        for (const double tilt : tilts)
          AddUprightRing(rotations, int(std::ceil(2 * Pi * std::sin(tilt) / step)) + extra, tilt,
                         cam_up, 0.0);
        if (covered(rotations))
          break;
      }
    }
  }
  lens.prefilter = std::min(1., 2 * lens.focal / source.params[0]);
  lens.prefilter_width =
      lens.prefilter >= 1 ? source.width : int(std::lround(source.width * lens.prefilter));
  lens.prefilter_height =
      lens.prefilter >= 1 ? source.height : int(std::lround(source.height * lens.prefilter));
  lens.prefilter_sx = double(lens.prefilter_width) / double(source.width);
  lens.prefilter_sy = double(lens.prefilter_height) / double(source.height);
  for (const auto& rotation : rotations)
    lens.faces.push_back({rotation});
  if (build_pixel_cache) {
    lens.samples.assign(rays.size(), {});
    lens.counts.assign(rays.size(), 0);
  }
  lens.rays = Image::Create(w, h, 3, PixelType::F32, true);
  for (size_t i = 0; i < rays.size(); ++i) {
    if (rays[i].isZero())
      continue;
    float* rptr = &lens.rays.At<float>(int(i / w), int(i % w), 0);
    rptr[0] = float(rays[i].x());
    rptr[1] = float(rays[i].y());
    rptr[2] = float(rays[i].z());
    if (build_pixel_cache) {
      lens.counts[i] = uint8_t(lens.SamplesAtRay(rays[i], lens.samples[i]));
      lens.covered_pixels += lens.counts[i] > 0;
    } else {
      ++lens.covered_pixels;
    }
  }
  return lens;
}
struct MonocularEstimator::Workspace {
  struct OutputSlot {
    size_t capacity_pixels = 0;
    HostBuffer dist, norm;
    explicit OutputSlot(size_t pixels)
        : capacity_pixels(pixels),
          dist(pixels * sizeof(float)),
          norm(pixels * 3 * sizeof(float)) {}
  };
  struct OutputPool {
    std::mutex mu;
    std::vector<std::unique_ptr<OutputSlot>> free_slots;
  };
  StreamHandle stream{};
  int faces = 0;
  int max_batch = 1;
  int cached_max_batch = 0;
  size_t prefiltered_capacity = 0;
  const MonocularLens* cached_lens = nullptr;
  bool cached_default_to_camera = false;
  std::unique_ptr<DeviceBuffer> d_prefiltered, d_source_params, d_points,
      d_normals, d_masks, d_face_valid, d_metric_scales, d_shift_samples, d_shifts, d_shift_ok,
      d_to_camera, d_out_distance, d_out_normal, d_valid_counts;
  std::shared_ptr<DeviceBuffer> d_all_face_inputs, d_face_input;
  std::unique_ptr<HostBuffer> h_prefiltered, h_metric_scales, h_shifts, h_shift_ok,
      h_to_camera, h_valid_counts;
  std::shared_ptr<OutputPool> output_pool = std::make_shared<OutputPool>();
  explicit Workspace(StreamHandle s) : stream(s) {}
  ~Workspace() {
    if (stream)
      SynchronizeStream(stream);
  }
  std::unique_ptr<OutputSlot> AcquireSlot(size_t total_pixels) {
    std::unique_ptr<OutputSlot> slot;
    {
      std::lock_guard<std::mutex> lock(output_pool->mu);
      auto& free_list = output_pool->free_slots;
      if (!free_list.empty()) {
        slot = std::move(free_list.back());
        free_list.pop_back();
      }
    }
    if (!slot || slot->capacity_pixels < total_pixels)
      slot = std::make_unique<OutputSlot>(total_pixels);
    return slot;
  }
  void ReservePrefiltered(size_t bytes) {
    if (bytes <= prefiltered_capacity)
      return;
    d_prefiltered = std::make_unique<DeviceBuffer>(bytes);
    h_prefiltered = std::make_unique<HostBuffer>(bytes);
    prefiltered_capacity = bytes;
  }
  void Reserve(int count, int size, int batch_cap) {
    if (count <= faces && batch_cap <= max_batch)
      return;
    const size_t face_pixels = size_t(size) * size, total_pixels = size_t(count) * face_pixels;
    d_source_params = std::make_unique<DeviceBuffer>(8 * sizeof(double));
    d_all_face_inputs = std::make_shared<DeviceBuffer>(total_pixels * 3 * sizeof(float));
    d_face_input = std::make_shared<DeviceBuffer>(size_t(batch_cap) * face_pixels * 3 * sizeof(float));
    d_points = std::make_unique<DeviceBuffer>(total_pixels * 3 * sizeof(float));
    d_normals = std::make_unique<DeviceBuffer>(total_pixels * 3 * sizeof(float));
    d_masks = std::make_unique<DeviceBuffer>(total_pixels * sizeof(float));
    d_face_valid = std::make_unique<DeviceBuffer>(total_pixels);
    d_metric_scales = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(float));
    d_shift_samples = std::make_unique<DeviceBuffer>(size_t(count) * 4096 * sizeof(Vec4f));
    d_shifts = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(double));
    d_shift_ok = std::make_unique<DeviceBuffer>(size_t(count));
    d_to_camera = std::make_unique<DeviceBuffer>(size_t(count) * 9 * sizeof(double));
    d_out_distance = std::make_unique<DeviceBuffer>(total_pixels * sizeof(float));
    d_out_normal = std::make_unique<DeviceBuffer>(total_pixels * 3 * sizeof(float));
    d_valid_counts = std::make_unique<DeviceBuffer>(size_t(count) * sizeof(uint32_t));
    h_metric_scales = std::make_unique<HostBuffer>(size_t(count) * sizeof(float));
    h_shifts = std::make_unique<HostBuffer>(size_t(count) * sizeof(double));
    h_shift_ok = std::make_unique<HostBuffer>(size_t(count));
    h_to_camera = std::make_unique<HostBuffer>(size_t(count) * 9 * sizeof(double));
    h_valid_counts = std::make_unique<HostBuffer>(size_t(count) * sizeof(uint32_t));
    faces = count;
    max_batch = batch_cap;
    cached_lens = nullptr;
    cached_default_to_camera = false;
  }
};
MonocularEstimator::MonocularEstimator(Models& models)
    : models_(models),
      workspace_(std::make_unique<Workspace>(models.Stream())) {
  const auto& manifest = models.Manifest();
  if (!manifest.at("models").contains("geometry"))
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Model package missing required component");
#else
    throw std::runtime_error("Model package has no geometry engine; use run.ps1 prepare-models");
#endif
  size_ = manifest.at("geometry_size");
  // Load the engine now, so device memory budgets measured afterwards see it.
  const std::vector<float> blank(size_t(3) * size_ * size_, 0.f);
  models_.Predict("geometry",
                  {Tensor::Float({1, 3, size_, size_}, blank.data(), blank.size())}, true);
}
MonocularEstimator::~MonocularEstimator() = default;
std::vector<FaceEstimate> MonocularEstimator::Estimate(const MonocularLens& lens,
                                                       ImageView prefiltered,
                                                       const Eigen::Vector3d& omega, int axis,
                                                       bool rolling,
                                                       const Eigen::Vector3d* world_up_cam) {
  if (lens.size != size_ || prefiltered.Empty() || prefiltered.type != PixelType::U8 ||
      prefiltered.channels != 3 || prefiltered.width != lens.prefilter_width ||
      prefiltered.height != lens.prefilter_height)
    throw std::runtime_error("Monocular photo differs from the geometry engine or lens plan");
  const int size = size_, faces = int(lens.faces.size());
  if (!faces)
    return {};
  const size_t face_pixels = size_t(size) * size;
  const auto stream = models_.Stream();
  if (workspace_->cached_max_batch <= 0) {
    int mb = models_.MaxBatch("geometry");
    if (mb > 1) {
      const auto mem = QueryDeviceMemory();
      constexpr size_t GiB = size_t(1024) * 1024 * 1024;
      if (mem.free_bytes < 1 * GiB)
        mb = 1;
      else if (mem.free_bytes < 2 * GiB)
        mb = std::min(mb, 2);
      else if (mem.free_bytes < 5 * GiB)
        mb = std::min(mb, 4);
    }
    workspace_->cached_max_batch = std::max(1, mb);
  }
  const int max_batch = std::min(workspace_->cached_max_batch, faces);
  workspace_->Reserve(faces, size, max_batch);
  const size_t pref_bytes = prefiltered.ByteSize();
  workspace_->ReservePrefiltered(pref_bytes);
  std::memcpy(workspace_->h_prefiltered->data, prefiltered.data, pref_bytes);
  CopyH2DAsync(workspace_->d_prefiltered->data, workspace_->h_prefiltered->data, pref_bytes,
               stream);
  if (workspace_->cached_lens != &lens) {
    CopyH2DAsync(workspace_->d_source_params->data, lens.source.params.data(), 8 * sizeof(double),
                 stream);
    workspace_->cached_lens = &lens;
    workspace_->cached_default_to_camera = false;
  }
  if (world_up_cam != nullptr || !workspace_->cached_default_to_camera) {
    const std::vector<Eigen::Matrix3d> custom_rots =
        world_up_cam ? lens.FaceRotationsForUp(*world_up_cam) : std::vector<Eigen::Matrix3d>{};
    auto* to_camera = static_cast<double*>(workspace_->h_to_camera->data);
    for (int f = 0; f < faces; ++f) {
      const Eigen::Matrix3d tc =
          (world_up_cam ? custom_rots[size_t(f)] : lens.faces[size_t(f)].rotation).transpose();
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
          to_camera[f * 9 + r * 3 + c] = tc(r, c);
    }
    CopyH2DAsync(workspace_->d_to_camera->data, to_camera, size_t(faces) * 9 * sizeof(double),
                 stream);
    workspace_->cached_default_to_camera = (world_up_cam == nullptr);
  }
  const Vec3d gpu_omega{omega.x(), omega.y(), omega.z()};
  const bool use_rolling = rolling && !omega.isZero();
  supervision_gpu::SampleMogeFaces(
      static_cast<const uint8_t*>(workspace_->d_prefiltered->data), lens.prefilter_width,
      lens.prefilter_height, static_cast<const double*>(workspace_->d_source_params->data),
      lens.source.width, lens.source.height, lens.source.Radius(), lens.prefilter_sx,
      lens.prefilter_sy, static_cast<const double*>(workspace_->d_to_camera->data), gpu_omega,
      use_rolling ? 1 : 0, axis, faces, size, lens.focal,
      static_cast<float*>(workspace_->d_all_face_inputs->data),
      static_cast<uint8_t*>(workspace_->d_face_valid->data), stream);
  std::vector<Tensor> single_outputs;
  const float* points_ptr = static_cast<const float*>(workspace_->d_points->data);
  const float* normals_ptr = static_cast<const float*>(workspace_->d_normals->data);
  const float* masks_ptr = static_cast<const float*>(workspace_->d_masks->data);
  const float* metric_scales_ptr = static_cast<const float*>(workspace_->d_metric_scales->data);
  if (faces <= max_batch) {
    const std::vector<int64_t> map{faces, size, size, 3};
    Tensor input;
    input.shape = {faces, 3, size, size};
    input.device = workspace_->d_all_face_inputs;
    single_outputs = models_.Predict("geometry", {input}, true);
    if (single_outputs.size() != 4 || single_outputs[0].shape != map ||
        single_outputs[1].shape != map ||
        single_outputs[2].shape != std::vector<int64_t>{faces, size, size} ||
        single_outputs[3].shape != std::vector<int64_t>{faces} || !single_outputs[0].device ||
        !single_outputs[1].device || !single_outputs[2].device || !single_outputs[3].device)
      throw std::runtime_error("Geometry engine output contract differs");
    points_ptr = static_cast<const float*>(single_outputs[0].device->data);
    normals_ptr = static_cast<const float*>(single_outputs[1].device->data);
    masks_ptr = static_cast<const float*>(single_outputs[2].device->data);
    metric_scales_ptr = static_cast<const float*>(single_outputs[3].device->data);
  } else {
    for (int start = 0; start < faces; start += max_batch) {
      const int batch = std::min(max_batch, faces - start);
      const std::vector<int64_t> map{batch, size, size, 3};
      Tensor input;
      input.shape = {batch, 3, size, size};
      CopyD2DAsync(workspace_->d_face_input->data,
                   static_cast<const float*>(workspace_->d_all_face_inputs->data) +
                       size_t(start) * 3 * face_pixels,
                   size_t(batch) * 3 * face_pixels * sizeof(float), stream);
      input.device = workspace_->d_face_input;
      const auto outputs = models_.Predict("geometry", {input}, true);
      if (outputs.size() != 4 || outputs[0].shape != map || outputs[1].shape != map ||
          outputs[2].shape != std::vector<int64_t>{batch, size, size} ||
          outputs[3].shape != std::vector<int64_t>{batch} || !outputs[0].device ||
          !outputs[1].device || !outputs[2].device || !outputs[3].device)
        throw std::runtime_error("Geometry engine output contract differs");
      CopyD2DAsync(static_cast<float*>(workspace_->d_points->data) + size_t(start) * face_pixels * 3,
                   outputs[0].device->data, size_t(batch) * face_pixels * 3 * sizeof(float),
                   stream);
      CopyD2DAsync(static_cast<float*>(workspace_->d_normals->data) + size_t(start) * face_pixels * 3,
                   outputs[1].device->data, size_t(batch) * face_pixels * 3 * sizeof(float),
                   stream);
      CopyD2DAsync(static_cast<float*>(workspace_->d_masks->data) + size_t(start) * face_pixels,
                   outputs[2].device->data, size_t(batch) * face_pixels * sizeof(float), stream);
      CopyD2DAsync(static_cast<float*>(workspace_->d_metric_scales->data) + start,
                   outputs[3].device->data, size_t(batch) * sizeof(float), stream);
    }
  }
  supervision_gpu::SampleMogeShiftGrid(
      points_ptr, masks_ptr,
      static_cast<const uint8_t*>(workspace_->d_face_valid->data), faces, size,
      static_cast<Vec4f*>(workspace_->d_shift_samples->data), stream);
  supervision_gpu::SolveMogeShifts(static_cast<const Vec4f*>(workspace_->d_shift_samples->data),
                                   faces, size, lens.focal,
                                   static_cast<double*>(workspace_->d_shifts->data),
                                   static_cast<uint8_t*>(workspace_->d_shift_ok->data), stream);
  MemsetDeviceAsync(workspace_->d_valid_counts->data, 0, size_t(faces) * sizeof(uint32_t), stream);
  supervision_gpu::BuildMogeFaceEstimates(
      points_ptr, normals_ptr, masks_ptr,
      static_cast<const uint8_t*>(workspace_->d_face_valid->data),
      static_cast<const double*>(workspace_->d_shifts->data),
      static_cast<const uint8_t*>(workspace_->d_shift_ok->data),
      metric_scales_ptr,
      static_cast<const double*>(workspace_->d_to_camera->data), faces, size, lens.focal,
      static_cast<float*>(workspace_->d_out_distance->data),
      static_cast<float*>(workspace_->d_out_normal->data),
      static_cast<uint32_t*>(workspace_->d_valid_counts->data), stream);
  auto slot = workspace_->AcquireSlot(size_t(faces) * face_pixels);
  CopyD2HAsync(workspace_->h_metric_scales->data, metric_scales_ptr,
               size_t(faces) * sizeof(float), stream);
  CopyD2HAsync(workspace_->h_shifts->data, workspace_->d_shifts->data,
               size_t(faces) * sizeof(double), stream);
  CopyD2HAsync(workspace_->h_shift_ok->data, workspace_->d_shift_ok->data, size_t(faces), stream);
  CopyD2HAsync(slot->dist.data, workspace_->d_out_distance->data,
               size_t(faces) * face_pixels * sizeof(float), stream);
  CopyD2HAsync(slot->norm.data, workspace_->d_out_normal->data,
               size_t(faces) * face_pixels * 3 * sizeof(float), stream);
  CopyD2HAsync(workspace_->h_valid_counts->data, workspace_->d_valid_counts->data,
               size_t(faces) * sizeof(uint32_t), stream);
  SynchronizeStream(stream);
  const auto* metric_scales = static_cast<const float*>(workspace_->h_metric_scales->data);
  const auto* shifts = static_cast<const double*>(workspace_->h_shifts->data);
  const auto* shift_ok = static_cast<const uint8_t*>(workspace_->h_shift_ok->data);
  for (int f = 0; f < faces; ++f) {
    if (!std::isfinite(metric_scales[f]) || metric_scales[f] <= 0)
      throw std::runtime_error("Geometry engine returned an invalid metric scale");
  }
  std::weak_ptr<Workspace::OutputPool> weak_pool = workspace_->output_pool;
  std::shared_ptr<const Workspace::OutputSlot> backing(
      slot.release(), [weak_pool](const Workspace::OutputSlot* p) {
        std::unique_ptr<Workspace::OutputSlot> owned(const_cast<Workspace::OutputSlot*>(p));
        if (auto pool = weak_pool.lock()) {
          std::lock_guard<std::mutex> lock(pool->mu);
          pool->free_slots.push_back(std::move(owned));
        }
      });
  const auto* out_dist = static_cast<const float*>(backing->dist.data);
  const auto* out_norm = static_cast<const float*>(backing->norm.data);
  const auto* valid_counts = static_cast<const uint32_t*>(workspace_->h_valid_counts->data);
  std::vector<FaceEstimate> estimates(faces);
  for (int f = 0; f < faces; ++f) {
    auto& e = estimates[f];
    e.metric_scale = metric_scales[f];
    e.shift = shift_ok[f] ? shifts[f] : 0.0;
    e.valid = valid_counts[f];
    e.distance_view =
        ImageView{out_dist + size_t(f) * face_pixels, size, size, 1, PixelType::F32};
    e.normal_view =
        ImageView{out_norm + size_t(f) * face_pixels * 3, size, size, 3, PixelType::F32};
    e.backing = backing;
  }
  return estimates;
}
namespace {
double QuantileInPlace(std::vector<double>& v, double f) {
  if (v.empty())
    return INFINITY;
  const double at = f * double(v.size() - 1);
  const size_t i = size_t(at), j = std::min(i + 1, v.size() - 1);
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(i), v.end());
  const double low = v[i];
  if (i == j)
    return low;
  const double high = *std::min_element(v.begin() + std::ptrdiff_t(i + 1), v.end());
  return low + (at - double(i)) * (high - low);
}

// Evaluates non-decreasing quantile fractions in-place using incremental pivots (zero copy).
template <size_t K>
std::array<double, K> QuantilesInPlace(std::vector<double>& v, std::array<double, K> fs) {
  std::array<double, K> out{};
  if (v.empty()) {
    out.fill(INFINITY);
    return out;
  }
  const size_t n = v.size();
  size_t last_pivot = 0;
  bool has_pivot = false;
  for (size_t q = 0; q < K; ++q) {
    const double at = fs[q] * double(n - 1);
    const size_t i = size_t(at), j = std::min(i + 1, n - 1);
    if (!has_pivot || i > last_pivot) {
      const size_t start = has_pivot ? (last_pivot + 1) : 0;
      std::nth_element(v.begin() + std::ptrdiff_t(start), v.begin() + std::ptrdiff_t(i), v.end());
      last_pivot = i;
      has_pivot = true;
    }
    const double low = v[i];
    if (i == j) {
      out[q] = low;
    } else {
      const double high = *std::min_element(v.begin() + std::ptrdiff_t(i + 1), v.end());
      out[q] = low + (at - double(i)) * (high - low);
    }
  }
  return out;
}

bool SampleFaceFast(const float* d_ptr, const float* n_ptr, int fsize, float fx_f, float fy_f,
                    float& distance, Eigen::Vector3f& normal) {
  const int x = int(fx_f), y = int(fy_f);
  if (x < 0 || y < 0 || x >= fsize - 1 || y >= fsize - 1)
    return false;
  const float fx = fx_f - float(x), fy = fy_f - float(y);
  const float w00 = (1.f - fx) * (1.f - fy);
  const float w10 = fx * (1.f - fy);
  const float w01 = (1.f - fx) * fy;
  const float w11 = fx * fy;
  const size_t idx00 = size_t(y) * size_t(fsize) + size_t(x);
  const size_t idx10 = idx00 + 1;
  const size_t idx01 = idx00 + size_t(fsize);
  const size_t idx11 = idx01 + 1;
  const float d00 = d_ptr[idx00], d10 = d_ptr[idx10], d01 = d_ptr[idx01], d11 = d_ptr[idx11];
  if (!(d00 > 0.f && d10 > 0.f && d01 > 0.f && d11 > 0.f) ||
      !std::isfinite(d00) || !std::isfinite(d10) || !std::isfinite(d01) || !std::isfinite(d11))
    return false;
  const float* n00 = n_ptr + idx00 * 3;
  const float* n10 = n_ptr + idx10 * 3;
  const float* n01 = n_ptr + idx01 * 3;
  const float* n11 = n_ptr + idx11 * 3;
  const float nx = w00 * n00[0] + w10 * n10[0] + w01 * n01[0] + w11 * n11[0];
  const float ny = w00 * n00[1] + w10 * n10[1] + w01 * n01[1] + w11 * n11[1];
  const float nz = w00 * n00[2] + w10 * n10[2] + w01 * n01[2] + w11 * n11[2];
  if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz))
    return false;
  distance = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
  normal = {nx, ny, nz};
  return std::isfinite(distance) && distance > 0.f;
}
struct FacePixelSample {
  uint32_t pixel = 0;
  float distance = 0.f;
  float weight = 0.f;
  float nx = 0.f, ny = 0.f, nz = 0.f;
};
constexpr size_t MinimumFaceLasSamples = 32;
constexpr float MinimumFaceFitWeight = 0.1f;
constexpr double FaceScaleMin = 0.35;
constexpr double FaceScaleMax = 3.0;
constexpr double CrossFaceScaleMinRatio = 0.45;
constexpr double CrossFaceScaleMaxRatio = 2.20;
constexpr float LasNormalAgreeMinCos = 0.50f;
constexpr float LasVerifyMinLogRatio = -0.55f;
constexpr float LasVerifyMaxLogRatio = 0.45f;
constexpr size_t MinFrameVerifiedLasPixels = 256;
constexpr double MinFrameVerifiedLasRatio = 0.25;
constexpr float BlindUnderMaxLuma = 0.055f;
constexpr float BlindUnderMaxChannel = 0.12f;
constexpr float BlindUnderMaxContrast = 0.050f;
constexpr float BlindOverMinChannel = 0.96f;
constexpr float BlindOverMaxContrast = 0.030f;
constexpr int BlindLasMinCoherentNeighbors = 6;
constexpr float BlindLasMinIncidenceCos = 0.08f;

void FitFaceScaleToLas(const std::vector<FacePixelSample>& list, const uint8_t* allowed_ptr,
                       const float* las_clean_ptr, const uint8_t* rgb_blind_ptr,
                       bool have_las_normals,
                       const std::vector<Eigen::Vector3f>& decoded_las_n,
                       const std::vector<uint8_t>& decoded_las_n_valid, double& out_scale,
                       bool& out_aligned) {
  out_scale = 1.0;
  out_aligned = false;
  if (!las_clean_ptr)
    return;

  std::vector<double> ratios;
  ratios.reserve(list.size() / 4);
  for (const auto& item : list) {
    if (!allowed_ptr[item.pixel] || (rgb_blind_ptr && rgb_blind_ptr[item.pixel]) ||
        item.weight < MinimumFaceFitWeight ||
        !(item.distance > 0.05f) || !std::isfinite(item.distance))
      continue;
    const float d_las = las_clean_ptr[item.pixel];
    if (!(d_las > 0.f))
      continue;
    if (have_las_normals && decoded_las_n_valid[item.pixel]) {
      const Eigen::Vector3f fn(item.nx, item.ny, item.nz);
      if (decoded_las_n[item.pixel].dot(fn) < LasNormalAgreeMinCos)
        continue;
    }
    ratios.push_back(double(d_las) / double(item.distance));
  }
  if (ratios.size() < MinimumFaceLasSamples)
    return;

  const double a_scale = QuantileInPlace(ratios, 0.5);
  if (!std::isfinite(a_scale) || a_scale < FaceScaleMin || a_scale > FaceScaleMax)
    return;
  out_scale = a_scale;
  out_aligned = true;
}

Eigen::Vector3f DecodeOctahedralNormal(uint32_t code) {
  const uint32_t hi = code >> 16;
  const uint32_t lo = code & 65535u;
  if (code == 0u || hi == 0u || lo == 0u)
    return Eigen::Vector3f::Zero();
  float x = float(hi - 1u) / 65534.f * 2.f - 1.f;
  float y = float(lo - 1u) / 65534.f * 2.f - 1.f;
  const float z = 1.f - std::abs(x) - std::abs(y);
  if (z < 0.f) {
    const float fx = (1.f - std::abs(y)) * (x < 0.f ? -1.f : 1.f);
    const float fy = (1.f - std::abs(x)) * (y < 0.f ? -1.f : 1.f);
    x = fx;
    y = fy;
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (!(len > 1e-6f) || !std::isfinite(len))
    return Eigen::Vector3f::Zero();
  const float inv = 1.f / len;
  return {x * inv, y * inv, z * inv};
}

float SmoothRamp(float v, float lo, float hi) {
  const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

struct NormalFusionStats {
  size_t las_normal_pixels = 0;
  size_t fused_pixels = 0;
  size_t blind_fused_pixels = 0;
  double mean_weight = 0.0;
  double median_angle_before_deg = 0.0;
  double p90_angle_before_deg = 0.0;
  double median_angle_after_deg = 0.0;
};

NormalFusionStats FuseLasNormals(int w, int h, const Image& rays, const uint8_t* allowed_ptr,
                                 const float* las_clean_ptr, const uint8_t* rgb_blind_ptr,
                                 const std::vector<Eigen::Vector3f>& decoded_las_n,
                                 const std::vector<uint8_t>& decoded_las_n_valid,
                                 const std::vector<float>& merged,
                                 const std::vector<float>& merged_weight,
                                 std::vector<uint8_t>& has_normal,
                                 std::vector<Eigen::Vector3f>& blended_normals) {
  NormalFusionStats stats;
  const size_t pixels = size_t(w) * size_t(h);
  if (!las_clean_ptr || decoded_las_n.size() != pixels || decoded_las_n_valid.size() != pixels ||
      rays.type != PixelType::F32 || rays.channels != 3 || rays.width != w || rays.height != h)
    return stats;

  const float* rays_ptr = rays.Data<float>();

  std::vector<uint8_t> las_ok(pixels, 0);
  std::vector<Eigen::Vector3f> las_p(pixels, Eigen::Vector3f::Zero());
  for (size_t i = 0; i < pixels; ++i) {
    const float d = las_clean_ptr[i];
    if (!allowed_ptr[i] || !(d > 0.f) || !decoded_las_n_valid[i])
      continue;
    const Eigen::Vector3f& n = decoded_las_n[i];
    const float* rp = rays_ptr + 3 * i;
    const Eigen::Vector3f r(rp[0], rp[1], rp[2]);
    if (-(n.dot(r)) < 0.15f)
      continue;
    las_ok[i] = 1;
    las_p[i] = d * r;
    ++stats.las_normal_pixels;
  }
  if (stats.las_normal_pixels == 0)
    return stats;

  constexpr float RadToDeg = 180.f / float(Pi);
  constexpr float Cos12Deg = 0.9781476f;
  double weight_sum = 0.0;
  std::vector<double> angles_before;
  std::vector<double> angles_after;
  angles_before.reserve(stats.las_normal_pixels / 8 + 16);
  angles_after.reserve(stats.las_normal_pixels / 8 + 16);

  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!allowed_ptr[i] || !las_ok[i])
        continue;
      const bool is_blind = rgb_blind_ptr && rgb_blind_ptr[i] != 0;
      if (!is_blind && (!has_normal[i] || !(merged_weight[i] > 0.f) || !(merged[i] > 0.05f)))
        continue;

      const float d_p = las_clean_ptr[i];
      if (!(d_p < 30.0f))
        continue;
      const float w_dist = 1.f - SmoothRamp(d_p, 15.0f, 30.0f);

      if (!is_blind) {
        // Match verified_las glass/ghost log-depth bounds without down-weighting 5x5 coplanar
        // LiDAR normals when coarse MoGe depth drifts inside the verified band.
        const float mf = merged[i];
        const float log_r = std::log(d_p / mf);
        if (log_r < LasVerifyMinLogRatio || log_r > LasVerifyMaxLogRatio)
          continue;
      }

      const float plane_tol = std::max(0.025f, 0.008f * d_p);
      const float max_dd = 0.25f * d_p;
      const Eigen::Vector3f& ni = decoded_las_n[i];
      const Eigen::Vector3f& pi = las_p[i];
      Eigen::Vector3f sn = Eigen::Vector3f::Zero();
      int n_in = 0;
      const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
      for (int yy = y0; yy <= y1; ++yy) {
        const size_t row = size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1; ++xx) {
          const size_t q = row + size_t(xx);
          if (!las_ok[q])
            continue;
          if (std::abs(las_clean_ptr[q] - d_p) > max_dd)
            continue;
          if (std::abs((las_p[q] - pi).dot(ni)) > plane_tol)
            continue;
          sn += decoded_las_n[q];
          ++n_in;
        }
      }
      if (n_in <= 12)
        continue;
      const float sn_norm = std::sqrt(sn.dot(sn));
      if (!(sn_norm > 1e-6f))
        continue;
      const Eigen::Vector3f ns = sn * (1.f / sn_norm);
      const float r_len = std::clamp(sn_norm / float(n_in), 0.f, 1.f);
      const float disp_deg = std::sqrt(2.f * std::max(0.f, 1.f - r_len)) * RadToDeg;
      if (!(disp_deg < 12.0f) || ni.dot(ns) < Cos12Deg)
        continue;

      const float* rp = rays_ptr + 3 * i;
      const Eigen::Vector3f r_exp(rp[0], rp[1], rp[2]);
      const float cos_inc = -(ns.dot(r_exp));
      if (!(cos_inc > 0.15f))
        continue;
      const float w_inc = SmoothRamp(cos_inc, 0.15f, 0.35f);
      const float w_density = SmoothRamp(float(n_in), 12.0f, 20.0f);
      const float w_coherence = 1.f - SmoothRamp(disp_deg, 5.0f, 12.0f);

      if (is_blind) {
        // Photometric blind zone: RGB has lost geometric Fisher information, so MoGe's normal is
        // hallucinated. Replace directly with the strictly verified coplanar LiDAR surfel normal
        // (instead of blending with hallucinated MoGe, which would leave residual error at 18-25 m
        // or cancel opposing vectors).
        const float w_blind = w_density * w_coherence * w_inc * w_dist;
        if (!(w_blind > 1e-4f))
          continue;
        const bool had_moge = has_normal[i] != 0;
        const float angle_before_deg =
            had_moge ? (std::acos(std::clamp(blended_normals[i].dot(ns), -1.f, 1.f)) * RadToDeg)
                     : 0.f;
        blended_normals[i] = ns;
        has_normal[i] = 1;
        ++stats.fused_pixels;
        ++stats.blind_fused_pixels;
        weight_sum += 1.0;
        if (had_moge && (stats.fused_pixels & 7u) == 1u) {
          angles_before.push_back(double(angle_before_deg));
          angles_after.push_back(0.0);
        }
        continue;
      }

      // verified_las already filtered glass see-through and orthogonal normal conflicts; on a
      // verified 5x5 coplanar LiDAR plane, larger MoGe deviation should be corrected rather than
      // penalizing LiDAR weight back toward the inaccurate monocular prediction.
      const Eigen::Vector3f nm = blended_normals[i];
      const float dot_before = nm.dot(ns);
      if (!(dot_before > LasNormalAgreeMinCos))
        continue;
      const float angle_before_deg = std::acos(std::clamp(dot_before, -1.f, 1.f)) * RadToDeg;

      const float w_blend = 0.90f * w_density * w_coherence * w_inc * w_dist;
      if (!(w_blend > 1e-4f))
        continue;

      Eigen::Vector3f nf = (1.f - w_blend) * nm + w_blend * ns;
      const float nf_len = nf.norm();
      if (!(nf_len > 1e-6f) || !std::isfinite(nf_len))
        continue;
      nf *= (1.f / nf_len);
      if (nf.dot(r_exp) > 0.f)
        nf = -nf;
      blended_normals[i] = nf;

      ++stats.fused_pixels;
      weight_sum += double(w_blend);
      if ((stats.fused_pixels & 7u) == 1u) {
        angles_before.push_back(double(angle_before_deg));
        const float dot_after = nf.dot(ns);
        angles_after.push_back(double(std::acos(std::clamp(dot_after, -1.f, 1.f)) * RadToDeg));
      }
    }
  }

  if (stats.fused_pixels > 0) {
    stats.mean_weight = weight_sum / double(stats.fused_pixels);
    if (!angles_before.empty()) {
      const auto bq = QuantilesInPlace<2>(angles_before, {0.5, 0.9});
      stats.median_angle_before_deg = bq[0];
      stats.p90_angle_before_deg = bq[1];
      stats.median_angle_after_deg = QuantileInPlace(angles_after, 0.5);
    }
  }
  return stats;
}
}  // namespace

Image CleanLasDepth(ImageView las_depth, ImageView allowed) {
  if (las_depth.Empty())
    return {};
  if (las_depth.type != PixelType::F32 || las_depth.channels != 1 ||
      las_depth.width != allowed.width || las_depth.height != allowed.height)
    throw std::runtime_error("LAS depth map differs from the supervision grid");
  const int h = las_depth.height, w = las_depth.width;
  Image las_valid = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    const float* src = las_depth.Row<float>(y);
    const uint8_t* allow = allowed.Row<uint8_t>(y);
    float* dst = las_valid.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      if (allow[x] && std::isfinite(d) && d >= 0.20f && d <= 60.0f)
        dst[x] = d;
    }
  }
  // Connected-foreground gating: only pixels with >= 2 depth-coherent 3x3 neighbors may seed
  // the 5x5 minimum erosion, so a single shallow stray return cannot erase 25 wall pixels behind it.
  Image las_fg_inf = Image::Create(w, h, 1, PixelType::F32, false);
  const float* v_ptr = las_valid.Data<float>();
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 1), y1 = std::min(h - 1, y + 1);
    float* dst = las_fg_inf.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      const float d_i = v_ptr[i];
      if (!(d_i > 0.f)) {
        dst[x] = 1e9f;
        continue;
      }
      int n_coh = 0;
      const float tol = 0.08f * d_i + 0.05f;
      const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
      for (int yy = y0; yy <= y1 && n_coh < 2; ++yy) {
        const size_t row = size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1 && n_coh < 2; ++xx) {
          const size_t q = row + size_t(xx);
          if (q == i)
            continue;
          const float d_q = v_ptr[q];
          if (d_q > 0.f && std::abs(d_q - d_i) <= tol)
            ++n_coh;
        }
      }
      dst[x] = (n_coh >= 2) ? d_i : 1e9f;
    }
  }
  const Image las_min = Erode(las_fg_inf, 5, 5, MorphShape::Rect, BorderMode::Replicate, 1e9);
  Image las_clean = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    const float* src = las_valid.Row<float>(y);
    const float* mmin = las_min.Row<float>(y);
    float* dst = las_clean.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      if (d > 0.f && d <= mmin[x] * 1.06f + 0.02f)
        dst[x] = d;
    }
  }
  return las_clean;
}

Image BuildPhotometricBlindMask(ImageView rgb_grid) {
  if (rgb_grid.Empty())
    return {};
  if (rgb_grid.type != PixelType::U8 || rgb_grid.channels != 3)
    throw std::runtime_error("BuildPhotometricBlindMask requires 3-channel U8 RGB image");
  const int w = rgb_grid.width, h = rgb_grid.height;
  const size_t n = size_t(w) * size_t(h);
  std::vector<float> luma(n);
  std::vector<float> hmin(n), hmax(n);
  constexpr float Inv255 = 1.f / 255.f;
  for (int y = 0; y < h; ++y) {
    const uint8_t* src = rgb_grid.Row<uint8_t>(y);
    float* dst = luma.data() + size_t(y) * size_t(w);
    for (int x = 0; x < w; ++x) {
      const float r = float(src[3 * x]) * Inv255;
      const float g = float(src[3 * x + 1]) * Inv255;
      const float b = float(src[3 * x + 2]) * Inv255;
      dst[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    }
  }
  for (int y = 0; y < h; ++y) {
    const float* row = luma.data() + size_t(y) * size_t(w);
    float* lo = hmin.data() + size_t(y) * size_t(w);
    float* hi = hmax.data() + size_t(y) * size_t(w);
    for (int x = 0; x < w; ++x) {
      const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
      float mn = row[x0], mx = row[x0];
      for (int xx = x0 + 1; xx <= x1; ++xx) {
        mn = std::min(mn, row[xx]);
        mx = std::max(mx, row[xx]);
      }
      lo[x] = mn;
      hi[x] = mx;
    }
  }
  Image blind = Image::Create(w, h, 1, PixelType::U8, true);
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
    const uint8_t* src = rgb_grid.Row<uint8_t>(y);
    const float* lrow = luma.data() + size_t(y) * size_t(w);
    uint8_t* dst = blind.Row<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      float mn = hmin[size_t(y0) * size_t(w) + size_t(x)];
      float mx = hmax[size_t(y0) * size_t(w) + size_t(x)];
      for (int yy = y0 + 1; yy <= y1; ++yy) {
        const size_t idx = size_t(yy) * size_t(w) + size_t(x);
        mn = std::min(mn, hmin[idx]);
        mx = std::max(mx, hmax[idx]);
      }
      const float contrast = mx - mn;
      const float r = float(src[3 * x]) * Inv255;
      const float g = float(src[3 * x + 1]) * Inv255;
      const float b = float(src[3 * x + 2]) * Inv255;
      const float cmax = std::max({r, g, b});
      const float cmin = std::min({r, g, b});
      const bool dark_blind = lrow[x] <= BlindUnderMaxLuma && cmax <= BlindUnderMaxChannel &&
                              contrast <= BlindUnderMaxContrast;
      const bool bright_blind = cmin >= BlindOverMinChannel && contrast <= BlindOverMaxContrast;
      if (dark_blind || bright_blind)
        dst[x] = 255;
    }
  }
  return blind;
}

MogeSsiResult EncodeMogeSsiMaps(const MonocularLens& lens,
                                const std::vector<FaceEstimate>& faces,
                                ImageView allowed,
                                const Eigen::Vector3d* omega,
                                int axis,
                                const Image* las_depth,
                                const std::vector<uint32_t>* las_normal_codes,
                                bool need_moge_invalid,
                                const Eigen::Vector3d* world_up_cam,
                                ImageView rgb_blind) {
  const int w = lens.grid.width, h = lens.grid.height, fsize = lens.size;
  if (faces.size() != lens.faces.size() || allowed.Empty() || allowed.type != PixelType::U8 ||
      allowed.channels != 1 || allowed.width != w || allowed.height != h)
    throw std::runtime_error("Static mask or face count differs from the lens plan");
  if (!rgb_blind.Empty() && (rgb_blind.type != PixelType::U8 || rgb_blind.channels != 1 ||
                             rgb_blind.width != w || rgb_blind.height != h))
    throw std::runtime_error("Photometric blind mask differs from the supervision grid");
  const uint8_t* rgb_blind_ptr = rgb_blind.Empty() ? nullptr : rgb_blind.TypedData<uint8_t>();

  const size_t face_count = faces.size();
  std::vector<const float*> face_d_ptrs(face_count, nullptr);
  std::vector<const float*> face_n_ptrs(face_count, nullptr);
  for (size_t f = 0; f < face_count; ++f) {
    const auto& face = faces[f];
    const ImageView dview = face.DistanceView();
    const ImageView nview = face.NormalView();
    if (dview.type != PixelType::F32 || dview.channels != 1 || nview.type != PixelType::F32 ||
        nview.channels != 3 || dview.height != fsize || dview.width != fsize ||
        nview.width != dview.width || nview.height != dview.height)
      throw std::runtime_error("Monocular face estimate differs from the lens plan");
    face_d_ptrs[f] = dview.TypedData<float>();
    face_n_ptrs[f] = nview.TypedData<float>();
  }

  const uint8_t* allowed_ptr = allowed.TypedData<uint8_t>();
  const Image las_clean =
      las_depth && !las_depth->Empty() ? CleanLasDepth(*las_depth, allowed) : Image{};
  const float* las_clean_ptr = las_clean.Empty() ? nullptr : las_clean.Data<float>();
  const size_t pixels = size_t(w) * h;
  const bool rolling = omega && !omega->isZero();
  const bool custom_rotations = (world_up_cam != nullptr);
  const std::vector<Eigen::Matrix3d> custom_rots =
      custom_rotations ? lens.FaceRotationsForUp(*world_up_cam) : std::vector<Eigen::Matrix3d>{};
  auto face_rot = [&](size_t f) -> const Eigen::Matrix3d& {
    return custom_rotations ? custom_rots[f] : lens.faces[f].rotation;
  };

  std::vector<std::vector<FacePixelSample>> face_samples(face_count);
  const size_t reserve_per_face =
      face_count <= 1 ? pixels : std::min(pixels, (pixels * 5) / (2 * face_count));
  for (auto& list : face_samples)
    list.reserve(reserve_per_face);

  Image moge_invalid = Image::Create(w, h, 1, PixelType::U8, true);

  const bool have_pixel_cache = lens.samples.size() == pixels && lens.counts.size() == pixels;
  const bool dynamic_project = rolling || custom_rotations || !have_pixel_cache;
  std::vector<Eigen::Matrix3f> r_pos, face_rot_line, face_rot_static;
  if (rolling) {
    const int axis_len = axis ? h : w;
    r_pos.resize(size_t(axis_len));
    face_rot_line.resize(size_t(axis_len) * face_count);
    for (int c = 0; c < axis_len; ++c) {
      const double s = (c + 0.5 - 0.5 * axis_len) / axis_len;
      const Eigen::Vector3d w_rot = s * (*omega);
      const Eigen::Matrix3d r_neg_c = RodriguesMatrix(-w_rot);
      r_pos[size_t(c)] = RodriguesMatrix(w_rot).cast<float>();
      for (size_t f = 0; f < face_count; ++f)
        face_rot_line[size_t(c) * face_count + f] = (face_rot(f) * r_neg_c).cast<float>();
    }
  } else if (dynamic_project) {
    face_rot_static.resize(face_count);
    for (size_t f = 0; f < face_count; ++f)
      face_rot_static[f] = face_rot(f).cast<float>();
  }
  const float half_width_f = float(std::tan(Radians(lens.half_degrees)));
  const float inv_half_width_f = 1.f / half_width_f;
  const float inv_feather_f = 1.f / float(FeatherBand);
  const float focal_f = float(lens.focal);
  const float half_fsize_f = 0.5f * float(fsize) - 0.5f;
  const float fsize_limit_f = float(fsize - 1);
  const bool direct_face_loop = dynamic_project && face_count <= size_t(MonocularLens::MaxSamples);
  const float* rays_ptr = lens.rays.Data<float>();
  uint8_t* moge_invalid_ptr = moge_invalid.bytes.data();

  auto push_face_sample = [&](size_t f, size_t i, int line, const Eigen::Vector3f& r_exp, float fx,
                              float fy, float weight, float& w_sum) {
    float distance = 0.f;
    Eigen::Vector3f n;
    if (!SampleFaceFast(face_d_ptrs[f], face_n_ptrs[f], fsize, fx, fy, distance, n) ||
        !(weight > 0.f))
      return;
    const float n_norm = n.norm();
    if (!(n_norm > 1e-6f) || !std::isfinite(n_norm))
      return;
    n *= (1.f / n_norm);
    if (rolling)
      n = r_pos[size_t(line)] * n;
    if (n.dot(r_exp) > 0.f)
      n = -n;
    face_samples[f].push_back({uint32_t(i), distance, weight, n[0], n[1], n[2]});
    w_sum += weight;
  };

  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!need_moge_invalid && !allowed_ptr[i])
        continue;
      const float* r_cv = rays_ptr + 3 * i;
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);
      const int line = axis ? y : x;

      int count = 0;
      float w_sum = 0.f;
      if (direct_face_loop) {
        const Eigen::Matrix3f* rots =
            rolling ? (face_rot_line.data() + size_t(line) * face_count) : face_rot_static.data();
        for (size_t f = 0; f < face_count; ++f) {
          const Eigen::Matrix3f& rm = rots[f];
          const float qz = rm(2, 0) * r_exp[0] + rm(2, 1) * r_exp[1] + rm(2, 2) * r_exp[2];
          if (qz <= 0.f)
            continue;
          const float qx = rm(0, 0) * r_exp[0] + rm(0, 1) * r_exp[1] + rm(0, 2) * r_exp[2];
          const float qy = rm(1, 0) * r_exp[0] + rm(1, 1) * r_exp[1] + rm(1, 2) * r_exp[2];
          const float max_q = std::max(std::abs(qx), std::abs(qy));
          if (max_q >= half_width_f * qz)
            continue;
          const float inv_qz = 1.f / qz;
          const float xn = qx * inv_qz, yn = qy * inv_qz;
          const float m = std::max(std::abs(xn), std::abs(yn)) * inv_half_width_f;
          const float t = std::min(1.f, (1.f - m) * inv_feather_f);
          const float weight = t * t * (1.f - 0.1f * std::clamp(m, 0.f, 1.f));
          if (!(weight > 0.f))
            continue;
          const float fx = focal_f * xn + half_fsize_f;
          const float fy = focal_f * yn + half_fsize_f;
          if (fx >= 0.f && fy >= 0.f && fx < fsize_limit_f && fy < fsize_limit_f) {
            ++count;
            push_face_sample(f, i, line, r_exp, fx, fy, weight, w_sum);
          }
        }
      } else {
        std::array<FaceSample, MonocularLens::MaxSamples> samples;
        if (dynamic_project) {
          const Eigen::Matrix3f* rots =
              rolling ? (face_rot_line.data() + size_t(line) * face_count) : face_rot_static.data();
          for (size_t f = 0; f < face_count; ++f) {
            const Eigen::Matrix3f& rm = rots[f];
            const float qz = rm(2, 0) * r_exp[0] + rm(2, 1) * r_exp[1] + rm(2, 2) * r_exp[2];
            if (qz <= 0.f)
              continue;
            const float qx = rm(0, 0) * r_exp[0] + rm(0, 1) * r_exp[1] + rm(0, 2) * r_exp[2];
            const float qy = rm(1, 0) * r_exp[0] + rm(1, 1) * r_exp[1] + rm(1, 2) * r_exp[2];
            const float max_q = std::max(std::abs(qx), std::abs(qy));
            if (max_q >= half_width_f * qz)
              continue;
            const float inv_qz = 1.f / qz;
            const float xn = qx * inv_qz, yn = qy * inv_qz;
            const float m = std::max(std::abs(xn), std::abs(yn)) * inv_half_width_f;
            const float t = std::min(1.f, (1.f - m) * inv_feather_f);
            const float weight = t * t * (1.f - 0.1f * std::clamp(m, 0.f, 1.f));
            if (!(weight > 0.f))
              continue;
            const float fx = focal_f * xn + half_fsize_f;
            const float fy = focal_f * yn + half_fsize_f;
            if (fx >= 0.f && fy >= 0.f && fx < fsize_limit_f && fy < fsize_limit_f) {
              if (count < MonocularLens::MaxSamples ||
                  weight > samples[MonocularLens::MaxSamples - 1].weight) {
                int pos = std::min(count, MonocularLens::MaxSamples - 1);
                while (pos > 0 && samples[size_t(pos - 1)].weight < weight) {
                  samples[size_t(pos)] = samples[size_t(pos - 1)];
                  --pos;
                }
                samples[size_t(pos)] = {fx, fy, weight, uint8_t(f)};
                if (count < MonocularLens::MaxSamples)
                  ++count;
              }
            }
          }
        } else {
          samples = lens.samples[i];
          count = lens.counts[i];
        }
        for (int k = 0; k < count; ++k) {
          const auto& sample = samples[size_t(k)];
          push_face_sample(sample.face, i, line, r_exp, sample.x, sample.y, sample.weight, w_sum);
        }
      }

      if (need_moge_invalid && count > 0 && !(w_sum > 0.f))
        moge_invalid_ptr[i] = 255;
    }

  std::vector<Eigen::Vector3f> decoded_las_n;
  std::vector<uint8_t> decoded_las_n_valid;
  if (las_clean_ptr && las_normal_codes && las_normal_codes->size() == pixels) {
    decoded_las_n.assign(pixels, Eigen::Vector3f::Zero());
    decoded_las_n_valid.assign(pixels, 0);
    for (size_t i = 0; i < pixels; ++i) {
      const uint32_t code = (*las_normal_codes)[i];
      if (!allowed_ptr[i] || !(las_clean_ptr[i] > 0.f) || code == 0u)
        continue;
      const Eigen::Vector3f n = DecodeOctahedralNormal(code);
      if (n[0] != 0.f || n[1] != 0.f || n[2] != 0.f) {
        decoded_las_n[i] = n;
        decoded_las_n_valid[i] = 1;
      }
    }
  }

  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;

  // Coarse 1-scalar-per-face MoGe alignment using each face's own normals (preventing an
  // unaligned/collapsed face from polluting neighboring faces' alignment or blended normals).
  std::vector<double> face_scale(face_count, 1.0);
  std::vector<uint8_t> face_las_aligned(face_count, 0);
  size_t las_aligned_faces = 0;
  for (size_t f = 0; f < face_count; ++f) {
    bool aligned = false;
    FitFaceScaleToLas(face_samples[f], allowed_ptr, las_clean_ptr, rgb_blind_ptr, have_las_normals,
                      decoded_las_n, decoded_las_n_valid, face_scale[f], aligned);
    if (aligned) {
      face_las_aligned[f] = 1;
      ++las_aligned_faces;
    }
  }
  if (las_aligned_faces >= 2) {
    std::vector<double> aligned_scales;
    aligned_scales.reserve(las_aligned_faces);
    for (size_t f = 0; f < face_count; ++f)
      if (face_las_aligned[f])
        aligned_scales.push_back(face_scale[f]);
    const double med_a = QuantileInPlace(aligned_scales, 0.5);
    if (std::isfinite(med_a) && med_a > 0.0) {
      for (size_t f = 0; f < face_count; ++f) {
        if (!face_las_aligned[f])
          continue;
        if (face_scale[f] < CrossFaceScaleMinRatio * med_a ||
            face_scale[f] > CrossFaceScaleMaxRatio * med_a) {
          face_las_aligned[f] = 0;
          face_scale[f] = 1.0;
          --las_aligned_faces;
        }
      }
    }
  }

  // Accumulate LAS-aligned faces directly into merged/blended_normals; allocate fallback
  // buffers only when at least one face failed LAS alignment, and release face_samples &
  // fallback_* immediately before FuseLasNormals to keep peak memory bounded.
  std::vector<float> merged(pixels, 0.f);
  std::vector<float> merged_weight(pixels, 0.f);
  std::vector<Eigen::Vector3f> blended_normals(pixels, Eigen::Vector3f::Zero());
  std::vector<uint8_t> has_normal(pixels, 0);
  {
    auto merge_into = [&](size_t f, std::vector<float>& d_sum, std::vector<float>& d_w,
                          std::vector<Eigen::Vector3f>& n_sum) {
      const float a = float(face_scale[f]);
      for (const auto& item : face_samples[f]) {
        const float w_item = item.weight;
        const uint32_t px = item.pixel;
        d_sum[px] += a * item.distance * w_item;
        d_w[px] += w_item;
        if (allowed_ptr[px])
          n_sum[px] += w_item * Eigen::Vector3f(item.nx, item.ny, item.nz);
      }
    };

    for (size_t f = 0; f < face_count; ++f)
      if (face_las_aligned[f])
        merge_into(f, merged, merged_weight, blended_normals);

    const bool has_unaligned = las_aligned_faces < face_count;
    std::vector<float> fallback_d_sum;
    std::vector<float> fallback_d_w;
    std::vector<Eigen::Vector3f> fallback_n_sum;
    if (has_unaligned) {
      fallback_d_sum.assign(pixels, 0.f);
      fallback_d_w.assign(pixels, 0.f);
      fallback_n_sum.assign(pixels, Eigen::Vector3f::Zero());
      std::vector<float> ratios;
      for (size_t f = 0; f < face_count; ++f) {
        if (face_las_aligned[f])
          continue;
        const auto& list = face_samples[f];
        auto ref_depth = [&](uint32_t px, float& d_ref) -> bool {
          if (merged_weight[px] > 0.f) {
            d_ref = merged[px] / merged_weight[px];
            return true;
          }
          if (fallback_d_w[px] > 0.f) {
            d_ref = fallback_d_sum[px] / fallback_d_w[px];
            return true;
          }
          return false;
        };
        ratios.clear();
        for (const auto& item : list) {
          float d_ref = 0.f;
          if (allowed_ptr[item.pixel] && ref_depth(item.pixel, d_ref))
            ratios.push_back(d_ref / item.distance);
        }
        if (ratios.size() < MinimumScaleOverlapSamples) {
          ratios.clear();
          for (const auto& item : list) {
            float d_ref = 0.f;
            if (ref_depth(item.pixel, d_ref))
              ratios.push_back(d_ref / item.distance);
          }
        }
        if (ratios.size() >= MinimumScaleOverlapSamples) {
          const auto mid = ratios.begin() + ptrdiff_t(ratios.size() / 2);
          std::nth_element(ratios.begin(), mid, ratios.end());
          face_scale[f] = double(*mid);
        }
        merge_into(f, fallback_d_sum, fallback_d_w, fallback_n_sum);
      }
    }
    std::vector<std::vector<FacePixelSample>>().swap(face_samples);

    // Finalize internal coarse depth and dense normals: prefer LAS-aligned faces wherever they
    // cover a pixel, falling back to unaligned faces only where no aligned face overlaps.
    for (size_t i = 0; i < pixels; ++i) {
      const bool from_aligned = merged_weight[i] > 0.f;
      if (from_aligned) {
        merged[i] /= merged_weight[i];
      } else if (has_unaligned && fallback_d_w[i] > 0.f) {
        merged[i] = fallback_d_sum[i] / fallback_d_w[i];
        merged_weight[i] = fallback_d_w[i];
        if (allowed_ptr[i])
          blended_normals[i] = fallback_n_sum[i];
      } else {
        continue;
      }
      if (!allowed_ptr[i])
        continue;
      const Eigen::Vector3f& acc = blended_normals[i];
      const float n_norm = acc.norm();
      if (!(n_norm > 1e-6f) || !std::isfinite(n_norm)) {
        blended_normals[i].setZero();
        continue;
      }
      Eigen::Vector3f normal = acc * (1.f / n_norm);
      const float* r_cv = rays_ptr + 3 * i;
      const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);
      if (normal.dot(r_exp) > 0.f)
        normal = -normal;
      blended_normals[i] = normal;
      has_normal[i] = 1;
    }
  }

  // Pixel-wise verification of raw cleaned LAS depths (zero interpolation, zero bilateral fill).
  // On photometrically blind RGB pixels (underexposed black crush or overexposed highlight clip),
  // passive MoGe-2 loses visual signal and cannot veto active LiDAR; require strict 5x5 LiDAR
  // surface coherence instead.
  size_t candidate_las_pixels = 0;
  size_t verified_pixels = 0;
  size_t blind_bypass_pixels = 0;
  Image verified_las = Image::Create(w, h, 1, PixelType::F32, true);
  if (las_clean_ptr) {
    float* ver_ptr = verified_las.Data<float>();
    for (int y = 0; y < h; ++y) {
      const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * size_t(w) + size_t(x);
        if (!allowed_ptr[i])
          continue;
        const float d_las = las_clean_ptr[i];
        if (!(d_las >= 0.20f && d_las <= 60.0f) || !std::isfinite(d_las))
          continue;
        ++candidate_las_pixels;
        const bool is_blind = rgb_blind_ptr && rgb_blind_ptr[i] != 0;
        if (is_blind) {
          if (have_las_normals && decoded_las_n_valid[i]) {
            const float* r_cv = rays_ptr + 3 * i;
            const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);
            if (-(decoded_las_n[i].dot(r_exp)) < BlindLasMinIncidenceCos)
              continue;
          }
          const float tol = std::max(0.10f, 0.08f * d_las);
          const int x0 = std::max(0, x - 2), x1 = std::min(w - 1, x + 2);
          int n_coh = 0;
          for (int yy = y0; yy <= y1 && n_coh < BlindLasMinCoherentNeighbors; ++yy) {
            const size_t row = size_t(yy) * size_t(w);
            for (int xx = x0; xx <= x1 && n_coh < BlindLasMinCoherentNeighbors; ++xx) {
              const size_t q = row + size_t(xx);
              if (q == i)
                continue;
              const float d_q = las_clean_ptr[q];
              if (d_q > 0.f && std::abs(d_q - d_las) <= tol)
                ++n_coh;
            }
          }
          if (n_coh < BlindLasMinCoherentNeighbors)
            continue;
          ver_ptr[i] = d_las;
          ++verified_pixels;
          ++blind_bypass_pixels;
          continue;
        }
        // Without at least one MoGe-aligned face, non-blind pixels have no metric MoGe depth to
        // veto glass see-through or foreground ghosts; never leak them via blind_bypass_pixels.
        if (las_aligned_faces == 0)
          continue;
        if (have_las_normals && decoded_las_n_valid[i] && has_normal[i] &&
            decoded_las_n[i].dot(blended_normals[i]) < LasNormalAgreeMinCos)
          continue;
        if (las_aligned_faces >= 1 && merged_weight[i] > 0.f && std::isfinite(merged[i]) &&
            merged[i] > 0.05f) {
          const float log_r = std::log(d_las / merged[i]);
          if (log_r < LasVerifyMinLogRatio || log_r > LasVerifyMaxLogRatio)
            continue;
        }
        ver_ptr[i] = d_las;
        ++verified_pixels;
      }
    }
  }
  const double verified_ratio =
      candidate_las_pixels > 0 ? double(verified_pixels) / double(candidate_las_pixels) : 0.0;
  const bool frame_depth_valid =
      (las_aligned_faces >= 1 || blind_bypass_pixels >= MinFrameVerifiedLasPixels) &&
      verified_pixels >= MinFrameVerifiedLasPixels && verified_ratio >= MinFrameVerifiedLasRatio;
  if (!frame_depth_valid) {
    std::memset(verified_las.Data<float>(), 0, verified_las.ByteSize());
    verified_pixels = 0;
    blind_bypass_pixels = 0;
  }

  const float* verified_las_ptr = frame_depth_valid ? verified_las.Data<float>() : nullptr;
  const NormalFusionStats normal_fusion =
      FuseLasNormals(w, h, lens.rays, allowed_ptr, verified_las_ptr, rgb_blind_ptr, decoded_las_n,
                     decoded_las_n_valid, merged, merged_weight, has_normal, blended_normals);

  MogeSsiResult out;
  out.depth_u16 = Image::Create(w, h, 1, PixelType::U16, true);
  out.normal_rgb = Image::Create(w, h, 3, PixelType::U8, true);
  out.moge_invalid = std::move(moge_invalid);
  out.metric_depth = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    float* md_row = out.metric_depth.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (merged_weight[i] > 0.f && std::isfinite(merged[i]) && merged[i] > 0.f)
        md_row[x] = merged[i];
    }
  }
  out.verified_las_depth = std::move(verified_las);
  out.face_scales = face_scale;

  if (frame_depth_valid) {
    const float* vptr = out.verified_las_depth.Data<float>();
    std::vector<double> valid_depths;
    valid_depths.reserve(verified_pixels);
    for (size_t i = 0; i < pixels; ++i) {
      if (vptr[i] > 0.f && std::isfinite(vptr[i]))
        valid_depths.push_back(double(vptr[i]));
    }
    if (valid_depths.size() >= MinFrameVerifiedLasPixels) {
      const auto d_qs = QuantilesInPlace<2>(valid_depths, {0.001, 0.999});
      const double min_d = std::max(0.05, d_qs[0]);
      const double max_d = std::max(min_d + 1e-3, d_qs[1]);
      out.min_distance = min_d;
      out.max_distance = max_d;
      const double denom = std::max(max_d - min_d, 1e-6);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          const size_t i = size_t(y) * w + x;
          const float dv = vptr[i];
          if (!(dv > 0.f) || !std::isfinite(dv))
            continue;
          const double clamped = std::clamp(double(dv), min_d, max_d);
          const double normalized = 0.02 + 0.98 * ((clamped - min_d) / denom);
          out.depth_u16.At<uint16_t>(y, x) =
              uint16_t(std::clamp(std::lround(normalized * 65535.0), 1311L, 65535L));
        }
    }
  }

  // Encode dense OpenCV camera-frame normals independently of sparse LAS depth availability.
  const auto encode_norm = [](double v) -> uint8_t {
    return uint8_t(std::clamp(std::lround(127.5 * (v + 1.0)), 0L, 255L));
  };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      if (!allowed_ptr[i] || !has_normal[i])
        continue;
      const auto& n = blended_normals[i];
      uint8_t* rgb = &out.normal_rgb.At<uint8_t>(y, x, 0);
      rgb[0] = encode_norm(n[2]);
      rgb[1] = encode_norm(n[1]);
      rgb[2] = encode_norm(n[0]);
    }

  Json face_rows = Json::array();
  for (size_t f = 0; f < face_count; ++f) {
    face_rows.push_back({{"valid_pixels", faces[f].valid},
                         {"shift", faces[f].shift},
                         {"metric_scale", faces[f].metric_scale},
                         {"aligned_scale", face_scale[f]},
                         {"las_aligned", face_las_aligned[f] != 0}});
  }
  out.report = {{"min_distance_m", out.min_distance},
                {"max_distance_m", out.max_distance},
                {"face_scales", face_scale},
                {"faces", std::move(face_rows)},
                {"las_alignment",
                 {{"candidate_las_pixels", candidate_las_pixels},
                  {"verified_las_pixels", verified_pixels},
                  {"blind_bypass_las_pixels", blind_bypass_pixels},
                  {"verified_ratio", verified_ratio},
                  {"las_aligned_faces", las_aligned_faces},
                  {"frame_depth_valid", frame_depth_valid}}},
                {"las_normal_fusion",
                 {{"las_normal_pixels", normal_fusion.las_normal_pixels},
                  {"fused_pixels", normal_fusion.fused_pixels},
                  {"blind_fused_pixels", normal_fusion.blind_fused_pixels},
                  {"mean_weight", normal_fusion.mean_weight},
                  {"median_angle_before_deg", normal_fusion.median_angle_before_deg},
                  {"p90_angle_before_deg", normal_fusion.p90_angle_before_deg},
                  {"median_angle_after_deg", normal_fusion.median_angle_after_deg}}}};
  return out;
}
}  // namespace geosun
