#include "geometry/monocular.h"
#include "core/image_ops.h"
#include "gpu/supervision_kernels.h"
#include "io/scene_bundle.h"
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <queue>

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
void AddRing(std::vector<Eigen::Matrix3d>& rotations, int ring, double tilt) {
  for (int k = 0; k < ring; ++k) {
    const double azimuth = 2 * Pi * k / ring;
    // Rotates the optical axis towards azimuth; a face's rows stay close to the lens rows.
    const Eigen::Matrix3d face_to_camera =
        Eigen::AngleAxisd(tilt, Eigen::Vector3d(-std::sin(azimuth), std::cos(azimuth), 0))
            .toRotationMatrix();
    rotations.push_back(face_to_camera.transpose());
  }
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
    const double weight = std::pow(
        std::clamp((1 - std::max(std::abs(xn), std::abs(yn)) / half_width) / FeatherBand, 0., 1.),
        2);
    const double x = focal * xn + size / 2. - .5, y = focal * yn + size / 2. - .5;
    if (weight > 0 && x >= 0 && y >= 0 && x < size - 1 && y < size - 1 &&
        count < int(found.size()))
      found[size_t(count++)] = {float(x), float(y), float(weight), uint8_t(f)};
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
  size_t covered = 0;
  for (const auto count : counts)
    covered += count > 0;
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
                                double half_degrees) {
  if (size < 64)
    throw std::runtime_error("Monocular face size must be at least 64 pixels");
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
  std::vector<Eigen::Matrix3d> rotations{Eigen::Matrix3d::Identity()};
  if (!covered(rotations)) {
    // The rings overlap the front face and each other, and the last one reaches the lens edge.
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
        AddRing(rotations, int(std::ceil(2 * Pi * std::sin(tilt) / step)) + extra, tilt);
      if (covered(rotations))
        break;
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
  lens.samples.assign(rays.size(), {});
  lens.counts.assign(rays.size(), 0);
  lens.rays = Image::Create(w, h, 3, PixelType::F32, true);
  for (size_t i = 0; i < rays.size(); ++i) {
    if (rays[i].isZero())
      continue;
    float* rptr = &lens.rays.At<float>(int(i / w), int(i % w), 0);
    rptr[0] = float(rays[i].x());
    rptr[1] = float(rays[i].y());
    rptr[2] = float(rays[i].z());
    lens.counts[i] = uint8_t(lens.SamplesAtRay(rays[i], lens.samples[i]));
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
                                                       bool rolling) {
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
    auto* to_camera = static_cast<double*>(workspace_->h_to_camera->data);
    for (int f = 0; f < faces; ++f) {
      const Eigen::Matrix3d tc = lens.faces[f].rotation.transpose();
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
          to_camera[f * 9 + r * 3 + c] = tc(r, c);
    }
    CopyH2DAsync(workspace_->d_to_camera->data, to_camera, size_t(faces) * 9 * sizeof(double),
                 stream);
    CopyH2DAsync(workspace_->d_source_params->data, lens.source.params.data(), 8 * sizeof(double),
                 stream);
    workspace_->cached_lens = &lens;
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
                                   faces, size, static_cast<double*>(workspace_->d_shifts->data),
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

bool SampleFace(const FaceEstimate& face, const FaceSample& sample, float& distance,
                Eigen::Vector3f& normal) {
  const int x = int(sample.x), y = int(sample.y);
  const float fx = sample.x - float(x), fy = sample.y - float(y);
  const float corner[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy), (1.f - fx) * fy, fx * fy};
  const ImageView dview = face.DistanceView();
  const ImageView nview = face.NormalView();
  distance = 0.f;
  normal.setZero();
  for (int c = 0; c < 4; ++c) {
    const int sy = y + c / 2, sx = x + c % 2;
    const float d = dview.Row<float>(sy)[sx];
    if (!(d > 0.f) || !std::isfinite(d))
      return false;
    const float* value = nview.Row<float>(sy) + sx * 3;
    if (!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      return false;
    distance += corner[c] * d;
    normal[0] += corner[c] * value[0];
    normal[1] += corner[c] * value[1];
    normal[2] += corner[c] * value[2];
  }
  return std::isfinite(distance) && distance > 0.f;
}
struct FacePixelSample {
  uint32_t pixel = 0;
  float distance = 0.f;
  float weight = 0.f;
};
constexpr size_t MinimumFaceLasSamples = 256;
constexpr float MinimumFaceFitWeight = 0.1f;
constexpr size_t MinimumBilateralLasSamples = 256;
constexpr double BilateralPosLogGate = 0.45;
constexpr double BilateralNegLogGate = 0.85;
constexpr float BilateralNegGateMinConf = 0.25f;
constexpr double BilateralCauchyScalePass0 = 0.25;
constexpr double BilateralCauchyScalePass1 = 0.18;
constexpr double BilateralSigmaR = 0.25;
constexpr double BilateralDamping = 2.0;
constexpr double BilateralMaxPosLogShift = 0.45;
constexpr double BilateralMaxNegLogShift = 0.85;
constexpr double SfmBilateralMaxLogResidual = 0.35;
constexpr double SfmBilateralCellBoost = 16.0;
constexpr size_t MinimumBilateralSfmAnchors = 16;

Image CleanLasDepth(ImageView las_depth, ImageView allowed) {
  if (las_depth.Empty())
    return {};
  if (las_depth.type != PixelType::F32 || las_depth.channels != 1 ||
      las_depth.width != allowed.width || las_depth.height != allowed.height)
    throw std::runtime_error("LAS depth map differs from the supervision grid");
  const int h = las_depth.height, w = las_depth.width;
  Image las_inf = Image::Create(w, h, 1, PixelType::F32, false);
  for (int y = 0; y < h; ++y) {
    const float* src = las_depth.Row<float>(y);
    const uint8_t* allow = allowed.Row<uint8_t>(y);
    float* dst = las_inf.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      dst[x] = (allow[x] && std::isfinite(d) && d >= 0.20f && d <= 60.0f) ? d : 1e9f;
    }
  }
  const Image las_min = Erode(las_inf, 5, 5, MorphShape::Rect, BorderMode::Replicate, 1e9);
  Image las_clean = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    const float* src = las_inf.Row<float>(y);
    const float* mmin = las_min.Row<float>(y);
    float* dst = las_clean.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      if (d < 1e8f && d <= mmin[x] * 1.06f + 0.02f)
        dst[x] = d;
    }
  }
  return las_clean;
}

struct MetricAnchorPair {
  double d_face = 0.0;
  double d_anchor = 0.0;
  double conf = 1.0;
};

struct FaceOverlapPair {
  size_t f1 = 0;
  size_t f2 = 0;
  double d1 = 0.0;
  double d2 = 0.0;
  double weight = 0.0;
};

struct CoupledFaceFitResult {
  std::vector<double> face_a;
  std::vector<double> face_b;
  std::vector<uint8_t> face_metric_aligned;
  std::vector<uint8_t> face_anchored;
  size_t aligned_faces = 0;
  double overlap_median_rel_err = 0.0;
};

constexpr size_t MinimumComponentMetricAnchors = 32;
constexpr size_t MaxOverlapSamplesPerFacePair = 4096;
constexpr double CoupledOverlapWeight = 0.40;
constexpr double CoupledOverlapCauchyScale = 0.04;

CoupledFaceFitResult FitFacesCoupled(const std::vector<std::vector<FacePixelSample>>& face_samples,
                                     size_t pixels, const uint8_t* allowed_ptr,
                                     const float* las_clean_ptr, const float* las_conf_ptr,
                                     const std::vector<SfmDepthAnchor>* sfm_anchors,
                                     bool has_metric_source) {
  const size_t F = face_samples.size();
  CoupledFaceFitResult res;
  res.face_a.assign(F, 1.0);
  res.face_b.assign(F, 0.0);
  res.face_metric_aligned.assign(F, 0);
  res.face_anchored.assign(F, 1);
  if (F == 0)
    return res;

  std::vector<float> sfm_depth;
  std::vector<float> sfm_weight;
  std::vector<uint8_t> sfm_direct;
  if (sfm_anchors && !sfm_anchors->empty()) {
    sfm_depth.assign(pixels, 0.f);
    sfm_weight.assign(pixels, 0.f);
    sfm_direct.assign(pixels, 0);
    for (const auto& a : *sfm_anchors) {
      if (a.pixel < pixels && a.depth_m > 0.05f && std::isfinite(a.depth_m) && a.weight > 0.f &&
          allowed_ptr[a.pixel]) {
        const bool better =
            (sfm_depth[a.pixel] <= 0.f) ||
            (a.is_direct && !sfm_direct[a.pixel] && a.depth_m <= sfm_depth[a.pixel] * 1.06f + 0.02f) ||
            (a.depth_m < sfm_depth[a.pixel] && (a.is_direct || !sfm_direct[a.pixel]));
        if (better) {
          sfm_depth[a.pixel] = a.depth_m;
          sfm_weight[a.pixel] = a.weight;
          sfm_direct[a.pixel] = a.is_direct;
        }
      }
    }
  }

  // 1) Collect per-face metric anchor pairs & robust initial per-face scale estimates.
  std::vector<std::vector<MetricAnchorPair>> raw_pairs(F);
  std::vector<size_t> raw_high_conf(F, 0);
  std::vector<std::vector<MetricAnchorPair>> inliers(F);
  std::vector<double> a_scale_init(F, 1.0);
  std::vector<double> rel_scale_err(F, 0.0);
  std::vector<double> d_p50(F, 2.0);
  std::vector<double> df_p01(F, 0.2);
  std::vector<uint8_t> allow_shift(F, 0);
  std::vector<uint8_t> has_direct_scale(F, 0);

  if (has_metric_source) {
    for (size_t f = 0; f < F; ++f) {
      auto& pairs = raw_pairs[f];
      pairs.reserve(face_samples[f].size() / 4 + 16);
      size_t high_conf_pairs = 0;
      for (const auto& item : face_samples[f]) {
        if (!allowed_ptr[item.pixel] || item.weight < MinimumFaceFitWeight ||
            !(item.distance > 0.05f) || !std::isfinite(item.distance))
          continue;
        const float d_las = las_clean_ptr ? las_clean_ptr[item.pixel] : 0.f;
        const double las_c =
            (d_las > 0.f) ? (las_conf_ptr ? double(las_conf_ptr[item.pixel]) : 1.0) : 0.0;
        if (las_c > 0.0) {
          if (las_c >= 0.25)
            ++high_conf_pairs;
          pairs.push_back({double(item.distance), double(d_las), las_c});
        }
        if (!sfm_depth.empty() && sfm_depth[item.pixel] > 0.f &&
            (las_c <= 0.1 || sfm_direct[item.pixel])) {
          const double w_sfm = (las_c <= 0.1) ? (4.0 * double(sfm_weight[item.pixel]))
                                              : double(sfm_weight[item.pixel]);
          ++high_conf_pairs;
          pairs.push_back({double(item.distance), double(sfm_depth[item.pixel]), w_sfm});
        }
      }
      raw_high_conf[f] = high_conf_pairs;
      if (pairs.size() < MinimumComponentMetricAnchors)
        continue;

      const bool filter_init = high_conf_pairs >= MinimumComponentMetricAnchors;
      std::vector<double> buf;
      buf.reserve(pairs.size());
      for (const auto& p : pairs) {
        if (!filter_init || p.conf >= 0.25)
          buf.push_back(p.d_anchor / p.d_face);
      }
      if (buf.empty())
        continue;
      const double a0 = QuantileInPlace(buf, 0.5);
      if (!std::isfinite(a0) || a0 <= 0.05 || a0 >= 20.0)
        continue;

      size_t high_conf_inliers = 0;
      inliers[f].reserve(pairs.size());
      for (const auto& p : pairs) {
        const double r = p.d_anchor / p.d_face;
        if (r >= 0.35 * a0 && r <= 2.8 * a0) {
          if (p.conf >= 0.25)
            ++high_conf_inliers;
          inliers[f].push_back(p);
        }
      }
      if (inliers[f].size() < MinimumComponentMetricAnchors) {
        inliers[f].clear();
        continue;
      }

      const bool filter_scale = high_conf_inliers >= MinimumComponentMetricAnchors;
      std::vector<double> ratios;
      ratios.reserve(inliers[f].size());
      for (const auto& p : inliers[f]) {
        if (!filter_scale || p.conf >= 0.25)
          ratios.push_back(p.d_anchor / p.d_face);
      }
      const double asc = QuantileInPlace(ratios, 0.5);
      if (!std::isfinite(asc) || asc <= 0.05 || asc >= 20.0) {
        inliers[f].clear();
        continue;
      }
      a_scale_init[f] = asc;
      res.face_a[f] = asc;
      has_direct_scale[f] = 1;
      res.face_metric_aligned[f] = 1;

      std::vector<double> errs(inliers[f].size()), d_vals(inliers[f].size()),
          df_vals(inliers[f].size());
      for (size_t k = 0; k < inliers[f].size(); ++k) {
        errs[k] = std::abs(asc * inliers[f][k].d_face - inliers[f][k].d_anchor) /
                  inliers[f][k].d_anchor;
        d_vals[k] = inliers[f][k].d_anchor;
        df_vals[k] = inliers[f][k].d_face;
      }
      rel_scale_err[f] = QuantileInPlace(errs, 0.5);
      const auto qs = QuantilesInPlace<3>(d_vals, {0.10, 0.50, 0.90});
      d_p50[f] = qs[1];
      df_p01[f] = QuantileInPlace(df_vals, 0.01);
      if (inliers[f].size() >= MinimumFaceLasSamples &&
          qs[2] / std::max(qs[0], 0.1) >= 1.25 && (qs[2] - qs[0]) >= 0.40) {
        allow_shift[f] = 1;
      }
    }
  }

  // 2) Collect compact pairwise overlap samples across all shared allowed pixels.
  std::vector<std::vector<FaceOverlapPair>> pair_overlaps(F * F);
  if (F > 1) {
    constexpr uint8_t kEmpty = 255;
    std::vector<uint8_t> seen_f0(pixels, kEmpty), seen_f1(pixels, kEmpty);
    std::vector<float> seen_d0(pixels, 0.f), seen_d1(pixels, 0.f);
    std::vector<float> seen_w0(pixels, 0.f), seen_w1(pixels, 0.f);
    for (size_t f = 0; f < F; ++f) {
      for (const auto& item : face_samples[f]) {
        const size_t p = item.pixel;
        if (!allowed_ptr[p] || !(item.distance > 0.05f) || !std::isfinite(item.distance) ||
            !(item.weight > 0.f))
          continue;
        if (seen_f0[p] == kEmpty) {
          seen_f0[p] = uint8_t(f);
          seen_d0[p] = item.distance;
          seen_w0[p] = item.weight;
        } else {
          const size_t fa = size_t(seen_f0[p]);
          if (fa < f) {
            pair_overlaps[fa * F + f].push_back(
                {fa, f, double(seen_d0[p]), double(item.distance),
                 std::sqrt(double(seen_w0[p]) * double(item.weight))});
          }
          if (seen_f1[p] == kEmpty) {
            seen_f1[p] = uint8_t(f);
            seen_d1[p] = item.distance;
            seen_w1[p] = item.weight;
          } else {
            const size_t fb = size_t(seen_f1[p]);
            if (fb < f) {
              pair_overlaps[fb * F + f].push_back(
                  {fb, f, double(seen_d1[p]), double(item.distance),
                   std::sqrt(double(seen_w1[p]) * double(item.weight))});
            }
          }
        }
      }
    }
    // Deterministically cap samples per face pair to bound solve time.
    for (size_t f1 = 0; f1 < F; ++f1) {
      for (size_t f2 = f1 + 1; f2 < F; ++f2) {
        auto& ov = pair_overlaps[f1 * F + f2];
        if (ov.size() > MaxOverlapSamplesPerFacePair) {
          std::vector<FaceOverlapPair> sub;
          sub.reserve(MaxOverlapSamplesPerFacePair);
          const double step = double(ov.size()) / double(MaxOverlapSamplesPerFacePair);
          for (size_t k = 0; k < MaxOverlapSamplesPerFacePair; ++k) {
            const size_t idx = std::min(ov.size() - 1, size_t(double(k) * step));
            sub.push_back(ov[idx]);
          }
          ov.swap(sub);
        }
      }
    }
  }

  // 3) Build overlap connected components and propagate scale seeds via BFS.
  std::vector<std::vector<size_t>> adj(F);
  for (size_t f1 = 0; f1 < F; ++f1) {
    for (size_t f2 = f1 + 1; f2 < F; ++f2) {
      if (pair_overlaps[f1 * F + f2].size() >= MinimumScaleOverlapSamples) {
        adj[f1].push_back(f2);
        adj[f2].push_back(f1);
      }
    }
  }

  std::vector<uint8_t> visited(F, 0);
  for (size_t start = 0; start < F; ++start) {
    if (visited[start])
      continue;
    std::vector<size_t> comp;
    std::queue<size_t> q;
    visited[start] = 1;
    q.push(start);
    while (!q.empty()) {
      const size_t u = q.front();
      q.pop();
      comp.push_back(u);
      for (const size_t v : adj[u]) {
        if (!visited[v]) {
          visited[v] = 1;
          q.push(v);
        }
      }
    }
    std::sort(comp.begin(), comp.end());

    bool any_direct = false;
    size_t comp_raw_anchors = 0;
    size_t comp_raw_high_conf = 0;
    if (has_metric_source) {
      for (const size_t f : comp) {
        if (has_direct_scale[f])
          any_direct = true;
        comp_raw_anchors += raw_pairs[f].size();
        comp_raw_high_conf += raw_high_conf[f];
      }
      if (!any_direct && comp_raw_anchors < MinimumComponentMetricAnchors) {
        for (const size_t f : comp)
          res.face_anchored[f] = 0;
        continue;
      }
    }

    // Seed scales across the connected component via overlap median ratios.
    std::vector<uint8_t> seeded(F, 0);
    std::queue<size_t> sq;
    if (has_metric_source && any_direct) {
      for (const size_t f : comp) {
        if (has_direct_scale[f]) {
          seeded[f] = 1;
          sq.push(f);
        }
      }
    } else {
      const size_t f0 = comp.front();
      res.face_a[f0] = 1.0;
      a_scale_init[f0] = 1.0;
      seeded[f0] = 1;
      sq.push(f0);
    }
    while (!sq.empty()) {
      const size_t u = sq.front();
      sq.pop();
      for (const size_t v : adj[u]) {
        if (seeded[v])
          continue;
        const size_t f1 = std::min(u, v), f2 = std::max(u, v);
        const auto& ov = pair_overlaps[f1 * F + f2];
        std::vector<double> ratios;
        ratios.reserve(ov.size());
        for (const auto& s : ov) {
          const double du = (u == f1) ? s.d1 : s.d2;
          const double dv = (u == f1) ? s.d2 : s.d1;
          if (du > 0.05 && dv > 0.05)
            ratios.push_back((res.face_a[u] * du) / dv);
        }
        if (!ratios.empty()) {
          const double a_prop = QuantileInPlace(ratios, 0.5);
          if (std::isfinite(a_prop) && a_prop > 0.05 && a_prop < 20.0) {
            res.face_a[v] = a_prop;
            a_scale_init[v] = a_prop;
          }
        }
        seeded[v] = 1;
        sq.push(v);
      }
    }

    if (has_metric_source) {
      if (any_direct) {
        // Retain metric anchors on partially-anchored faces (< 32 anchors individually) using
        // their overlap-propagated scale seed so they contribute to the coupled IRLS solve.
        for (const size_t f : comp) {
          if (has_direct_scale[f] || raw_pairs[f].empty())
            continue;
          const double a0 = a_scale_init[f];
          if (!std::isfinite(a0) || a0 <= 0.05 || a0 >= 20.0)
            continue;
          for (const auto& p : raw_pairs[f]) {
            const double r = p.d_anchor / p.d_face;
            if (r >= 0.35 * a0 && r <= 2.8 * a0)
              inliers[f].push_back(p);
          }
          if (!inliers[f].empty())
            res.face_metric_aligned[f] = 1;
        }
      } else {
        // No individual face had >= 32 anchors, but the connected component has >= 32 pooled raw
        // anchors: fit a single component-wide metric scale on top of the relative overlap scales.
        const bool filter_init = comp_raw_high_conf >= MinimumComponentMetricAnchors;
        std::vector<double> buf;
        buf.reserve(comp_raw_anchors);
        for (const size_t f : comp) {
          const double rel_a = a_scale_init[f];
          if (!(rel_a > 0.0) || !std::isfinite(rel_a))
            continue;
          for (const auto& p : raw_pairs[f]) {
            if (!filter_init || p.conf >= 0.25)
              buf.push_back(p.d_anchor / (rel_a * p.d_face));
          }
        }
        const double g0 = buf.empty() ? 0.0 : QuantileInPlace(buf, 0.5);
        size_t pooled_high_conf_inliers = 0;
        if (std::isfinite(g0) && g0 > 0.05 && g0 < 20.0) {
          for (const size_t f : comp) {
            const double rel_a = a_scale_init[f];
            if (!(rel_a > 0.0) || !std::isfinite(rel_a))
              continue;
            for (const auto& p : raw_pairs[f]) {
              const double r = p.d_anchor / (rel_a * p.d_face);
              if (r >= 0.35 * g0 && r <= 2.8 * g0) {
                if (p.conf >= 0.25)
                  ++pooled_high_conf_inliers;
                inliers[f].push_back(p);
              }
            }
          }
        }
        size_t pooled_inliers = 0;
        for (const size_t f : comp)
          pooled_inliers += inliers[f].size();
        double g_sc = 0.0;
        if (pooled_inliers >= MinimumComponentMetricAnchors) {
          const bool filter_scale = pooled_high_conf_inliers >= MinimumComponentMetricAnchors;
          std::vector<double> ratios;
          ratios.reserve(pooled_inliers);
          for (const size_t f : comp) {
            const double rel_a = a_scale_init[f];
            for (const auto& p : inliers[f]) {
              if (!filter_scale || p.conf >= 0.25)
                ratios.push_back(p.d_anchor / (rel_a * p.d_face));
            }
          }
          if (!ratios.empty())
            g_sc = QuantileInPlace(ratios, 0.5);
        }
        bool scales_ok = std::isfinite(g_sc) && g_sc > 0.05 && g_sc < 20.0;
        if (scales_ok) {
          for (const size_t f : comp) {
            const double af = g_sc * a_scale_init[f];
            if (!std::isfinite(af) || af <= 0.05 || af >= 20.0) {
              scales_ok = false;
              break;
            }
          }
        }
        if (!scales_ok || pooled_inliers < MinimumComponentMetricAnchors) {
          for (const size_t f : comp) {
            inliers[f].clear();
            res.face_anchored[f] = 0;
          }
          continue;
        }
        for (const size_t f : comp) {
          a_scale_init[f] *= g_sc;
          res.face_a[f] = a_scale_init[f];
          if (!inliers[f].empty())
            res.face_metric_aligned[f] = 1;
        }
      }
      size_t comp_anchors = 0;
      for (const size_t f : comp)
        comp_anchors += inliers[f].size();
      if (comp_anchors < MinimumComponentMetricAnchors) {
        for (const size_t f : comp)
          res.face_anchored[f] = 0;
        continue;
      }
    }

    // 4) Joint 2*C x 2*C Cauchy IRLS over this connected component (re-solving if shift
    // guardrails trip on any face).
    const size_t C = comp.size();

    std::vector<double> face_conf_sum(C, 0.0);
    for (size_t ci = 0; ci < C; ++ci) {
      const size_t f = comp[ci];
      double s = 0.0;
      for (const auto& p : inliers[f])
        s += p.conf;
      face_conf_sum[ci] = s;
    }

    std::vector<double> cur_a(C), cur_b(C, 0.0);
    std::vector<uint8_t> comp_allow_shift(C, 0);
    for (size_t ci = 0; ci < C; ++ci) {
      cur_a[ci] = res.face_a[comp[ci]];
      comp_allow_shift[ci] = has_metric_source ? allow_shift[comp[ci]] : 0;
    }

    auto run_irls = [&]() -> bool {
      std::vector<double> a = cur_a;
      std::vector<double> b = cur_b;
      std::vector<double> all_data_err;
      for (int iter = 0; iter < 8; ++iter) {
        double data_scale = 0.04;
        if (has_metric_source) {
          all_data_err.clear();
          for (size_t ci = 0; ci < C; ++ci) {
            const size_t f = comp[ci];
            for (const auto& p : inliers[f]) {
              all_data_err.push_back(std::abs(a[ci] * p.d_face + b[ci] - p.d_anchor) / p.d_anchor);
            }
          }
          if (!all_data_err.empty())
            data_scale = std::max(0.04, 2.0 * QuantileInPlace(all_data_err, 0.5));
        }
        const double inv_data_scale = 1.0 / data_scale;
        const double inv_ov_scale = 1.0 / CoupledOverlapCauchyScale;

        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(int(2 * C), int(2 * C));
        Eigen::VectorXd g = Eigen::VectorXd::Zero(int(2 * C));

        if (has_metric_source) {
          for (size_t ci = 0; ci < C; ++ci) {
            const size_t f = comp[ci];
            if (inliers[f].empty() || !(face_conf_sum[ci] > 0.0))
              continue;
            const double face_weight_cap =
                std::min(1.0, double(inliers[f].size()) / double(MinimumFaceLasSamples));
            const double norm_f = face_weight_cap / face_conf_sum[ci];
            const int ia = int(2 * ci), ib = ia + 1;
            double h_aa = 0.0, h_ab = 0.0, h_bb = 0.0, g_a = 0.0, g_b = 0.0;
            for (const auto& p : inliers[f]) {
              const double inv_y = 1.0 / p.d_anchor;
              const double err = std::abs(a[ci] * p.d_face + b[ci] - p.d_anchor) * inv_y;
              const double u = err * inv_data_scale;
              const double w = norm_f * p.conf / (1.0 + u * u);
              const double xn = p.d_face * inv_y;
              h_aa += w * xn * xn;
              h_ab += w * xn * inv_y;
              h_bb += w * inv_y * inv_y;
              g_a += w * xn;
              g_b += w * inv_y;
            }
            H(ia, ia) += h_aa;
            H(ia, ib) += h_ab;
            H(ib, ia) += h_ab;
            H(ib, ib) += h_bb;
            g(ia) += g_a;
            g(ib) += g_b;
          }
        }

        // Pairwise overlap continuity terms.
        for (size_t ci = 0; ci < C; ++ci) {
          for (size_t cj = ci + 1; cj < C; ++cj) {
            const size_t f1 = comp[ci], f2 = comp[cj];
            const auto& ov = pair_overlaps[f1 * F + f2];
            if (ov.size() < MinimumScaleOverlapSamples)
              continue;
            double w_sum = 0.0;
            for (const auto& s : ov)
              w_sum += s.weight;
            if (!(w_sum > 0.0))
              continue;
            const double ov_norm = CoupledOverlapWeight / w_sum;
            const int ia1 = int(2 * ci), ib1 = ia1 + 1;
            const int ia2 = int(2 * cj), ib2 = ia2 + 1;
            for (const auto& s : ov) {
              const double d1_hat = std::max(0.05, a[ci] * s.d1 + b[ci]);
              const double d2_hat = std::max(0.05, a[cj] * s.d2 + b[cj]);
              const double d_bar = std::max(0.20, 0.5 * (d1_hat + d2_hat));
              const double inv_db = 1.0 / d_bar;
              const double res_ov = std::abs(d1_hat - d2_hat) * inv_db;
              const double u = res_ov * inv_ov_scale;
              const double w = ov_norm * s.weight / (1.0 + u * u);
              const double j0 = s.d1 * inv_db;
              const double j1 = inv_db;
              const double j2 = -s.d2 * inv_db;
              const double j3 = -inv_db;
              const int idx[4] = {ia1, ib1, ia2, ib2};
              const double jac[4] = {j0, j1, j2, j3};
              for (int r = 0; r < 4; ++r) {
                for (int c = r; c < 4; ++c) {
                  const double v = w * jac[r] * jac[c];
                  H(idx[r], idx[c]) += v;
                  if (r != c)
                    H(idx[c], idx[r]) += v;
                }
              }
            }
          }
        }

        // Shift locking / mild shift regularization / metric-free gauge fix.
        for (size_t ci = 0; ci < C; ++ci) {
          const size_t f = comp[ci];
          const int ia = int(2 * ci), ib = ia + 1;
          H(ia, ia) += 1e-9;
          if (!comp_allow_shift[ci]) {
            H(ib, ib) += 1e9;
          } else {
            const double d_ref = std::max(0.5, d_p50[f]);
            H(ib, ib) += 1e-3 / (d_ref * d_ref);
          }
        }
        if (!has_metric_source) {
          H(0, 0) += 1e9;
          g(0) += 1e9 * 1.0;
        }

        const Eigen::LDLT<Eigen::MatrixXd> ldlt(H);
        if (ldlt.info() != Eigen::Success)
          return false;
        const Eigen::VectorXd sol = ldlt.solve(g);
        if (!sol.allFinite())
          return false;
        for (size_t ci = 0; ci < C; ++ci) {
          a[ci] = sol(int(2 * ci));
          b[ci] = comp_allow_shift[ci] ? sol(int(2 * ci + 1)) : 0.0;
        }
      }
      cur_a = std::move(a);
      cur_b = std::move(b);
      return true;
    };

    const bool any_shift_or_multi = (C > 1) || (comp_allow_shift[0] != 0);
    if (any_shift_or_multi && run_irls()) {
      for (size_t attempt = 0; attempt < C; ++attempt) {
        bool need_retry = false;
        for (size_t ci = 0; ci < C; ++ci) {
          const size_t f = comp[ci];
          if (!comp_allow_shift[ci])
            continue;
          bool ok = std::isfinite(cur_a[ci]) && std::isfinite(cur_b[ci]) &&
                    cur_a[ci] > 0.25 * a_scale_init[f] && cur_a[ci] < 2.5 * a_scale_init[f] &&
                    std::abs(cur_b[ci]) <= std::min(2.0, 0.85 * d_p50[f]) &&
                    (cur_a[ci] * df_p01[f] + cur_b[ci]) > 0.05;
          if (ok && C == 1 && !inliers[f].empty()) {
            std::vector<double> errs(inliers[f].size());
            for (size_t k = 0; k < inliers[f].size(); ++k)
              errs[k] = std::abs(cur_a[ci] * inliers[f][k].d_face + cur_b[ci] -
                                 inliers[f][k].d_anchor) /
                        inliers[f][k].d_anchor;
            if (!(QuantileInPlace(errs, 0.5) < 0.98 * rel_scale_err[f]))
              ok = false;
          }
          if (!ok) {
            comp_allow_shift[ci] = 0;
            need_retry = true;
          }
        }
        if (!need_retry)
          break;
        for (size_t ci = 0; ci < C; ++ci) {
          cur_a[ci] = a_scale_init[comp[ci]];
          cur_b[ci] = 0.0;
        }
        if (C > 1 || comp_allow_shift[0] != 0) {
          if (!run_irls()) {
            for (size_t ci = 0; ci < C; ++ci) {
              cur_a[ci] = a_scale_init[comp[ci]];
              cur_b[ci] = 0.0;
            }
            break;
          }
        } else {
          break;
        }
      }
      for (size_t ci = 0; ci < C; ++ci) {
        const size_t f = comp[ci];
        if (std::isfinite(cur_a[ci]) && cur_a[ci] > 0.05 && cur_a[ci] < 20.0 &&
            std::isfinite(cur_b[ci])) {
          res.face_a[f] = cur_a[ci];
          res.face_b[f] = comp_allow_shift[ci] ? cur_b[ci] : 0.0;
        } else {
          res.face_a[f] = a_scale_init[f];
          res.face_b[f] = 0.0;
        }
      }
    }
  }

  for (size_t f = 0; f < F; ++f) {
    if (res.face_metric_aligned[f] && res.face_anchored[f])
      ++res.aligned_faces;
  }

  // 5) Compute post-alignment overlap median relative discrepancy across anchored pairs.
  if (F > 1) {
    std::vector<double> ov_errs;
    for (size_t f1 = 0; f1 < F; ++f1) {
      if (!res.face_anchored[f1])
        continue;
      for (size_t f2 = f1 + 1; f2 < F; ++f2) {
        if (!res.face_anchored[f2])
          continue;
        for (const auto& s : pair_overlaps[f1 * F + f2]) {
          const double d1 = std::max(0.05, res.face_a[f1] * s.d1 + res.face_b[f1]);
          const double d2 = std::max(0.05, res.face_a[f2] * s.d2 + res.face_b[f2]);
          ov_errs.push_back(std::abs(d1 - d2) / std::max(0.20, 0.5 * (d1 + d2)));
        }
      }
    }
    if (!ov_errs.empty())
      res.overlap_median_rel_err = QuantileInPlace(ov_errs, 0.5);
  }
  return res;
}

void BlurGrid3D(std::vector<double>& grid, int gy, int gx, int gz, int passes) {
  std::vector<double> tmp(grid.size());
  const size_t stride_y = size_t(gx) * size_t(gz);
  const size_t stride_x = size_t(gz);
  for (int pass = 0; pass < passes; ++pass) {
    for (int y = 0; y < gy; ++y) {
      const int y0 = std::max(0, y - 1), y2 = std::min(gy - 1, y + 1);
      for (int x = 0; x < gx; ++x)
        for (int z = 0; z < gz; ++z) {
          const size_t off = size_t(x) * stride_x + size_t(z);
          tmp[size_t(y) * stride_y + off] = 0.25 * grid[size_t(y0) * stride_y + off] +
                                            0.50 * grid[size_t(y) * stride_y + off] +
                                            0.25 * grid[size_t(y2) * stride_y + off];
        }
    }
    for (int y = 0; y < gy; ++y)
      for (int x = 0; x < gx; ++x) {
        const int x0 = std::max(0, x - 1), x2 = std::min(gx - 1, x + 1);
        const size_t row = size_t(y) * stride_y;
        for (int z = 0; z < gz; ++z)
          grid[row + size_t(x) * stride_x + size_t(z)] =
              0.25 * tmp[row + size_t(x0) * stride_x + size_t(z)] +
              0.50 * tmp[row + size_t(x) * stride_x + size_t(z)] +
              0.25 * tmp[row + size_t(x2) * stride_x + size_t(z)];
      }
    for (int y = 0; y < gy; ++y)
      for (int x = 0; x < gx; ++x) {
        const size_t base = size_t(y) * stride_y + size_t(x) * stride_x;
        for (int z = 0; z < gz; ++z) {
          const int z0 = std::max(0, z - 1), z2 = std::min(gz - 1, z + 1);
          tmp[base + size_t(z)] = 0.25 * grid[base + size_t(z0)] +
                                  0.50 * grid[base + size_t(z)] +
                                  0.25 * grid[base + size_t(z2)];
        }
      }
    grid.swap(tmp);
  }
}

struct BilateralStats {
  size_t las_valid_pixels = 0;
  size_t las_inlier_pixels = 0;
  bool bilateral_applied = false;
  double las_median_abs_err_m = 0.0;
};

BilateralStats ApplyBilateralLasRefinement(int w, int h, const uint8_t* allowed_ptr,
                                           const float* las_clean_ptr, const float* las_conf_ptr,
                                           const std::vector<Eigen::Vector3f>& decoded_las_n,
                                           const std::vector<uint8_t>& decoded_las_n_valid,
                                           const std::vector<uint8_t>& has_normal,
                                           const std::vector<Eigen::Vector3f>& blended_normals,
                                           const std::vector<SfmDepthAnchor>* sfm_anchors,
                                           const std::vector<double>& merged_weight,
                                           std::vector<double>& merged) {
  BilateralStats stats;
  const bool have_sfm = sfm_anchors != nullptr && !sfm_anchors->empty();
  if (!las_clean_ptr && !have_sfm)
    return stats;

  const size_t pixels = size_t(w) * size_t(h);
  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;
  const double sigma_s = std::max(16.0, double(std::max(w, h)) / 32.0);
  const int gy = int(std::ceil(double(h) / sigma_s)) + 2;
  const int gx = int(std::ceil(double(w) / sigma_s)) + 2;

  struct PassConfig {
    double neg_gate;
    double cauchy_scale;
    double max_neg_shift;
    double max_pos_shift;
  };
  const std::array<PassConfig, 2> passes{{
      {BilateralNegLogGate, BilateralCauchyScalePass0, BilateralMaxNegLogShift,
       BilateralMaxPosLogShift},
      {BilateralPosLogGate, BilateralCauchyScalePass1, BilateralMaxPosLogShift,
       BilateralMaxPosLogShift},
  }};

  std::vector<double> log_merged(pixels, 0.0);
  std::vector<double> log_las(pixels, 0.0);
  std::vector<uint8_t> base_ok(pixels, 0);
  std::vector<uint8_t> las_has_val(pixels, 0);
  for (size_t i = 0; i < pixels; ++i) {
    if (allowed_ptr[i] && merged_weight[i] > 0.0 && std::isfinite(merged[i]) &&
        merged[i] > 0.05) {
      base_ok[i] = 1;
      log_merged[i] = std::log(merged[i]);
      if (las_clean_ptr && las_clean_ptr[i] > 0.f && (!las_conf_ptr || las_conf_ptr[i] > 0.f)) {
        las_has_val[i] = 1;
        log_las[i] = std::log(double(las_clean_ptr[i]));
      }
    }
  }

  struct SfmBilateralSample {
    size_t pixel = 0;
    double log_d = 0.0;
    double weight = 1.0;
    uint8_t is_direct = 1;
  };
  std::vector<SfmBilateralSample> sfm_samples;
  if (have_sfm) {
    sfm_samples.reserve(sfm_anchors->size());
    for (const auto& a : *sfm_anchors) {
      if (a.pixel < pixels && base_ok[a.pixel] && a.depth_m > 0.05f && std::isfinite(a.depth_m) &&
          a.weight > 0.f) {
        sfm_samples.push_back(
            {size_t(a.pixel), std::log(double(a.depth_m)), double(a.weight), a.is_direct});
      }
    }
  }

  std::vector<double> valid_log_d;
  std::vector<size_t> las_pixels;
  std::vector<size_t> last_inliers;
  for (const auto& pass : passes) {
    valid_log_d.clear();
    las_pixels.clear();
    valid_log_d.reserve(pixels);
    for (size_t i = 0; i < pixels; ++i) {
      if (!base_ok[i])
        continue;
      valid_log_d.push_back(log_merged[i]);
      if (las_has_val[i])
        las_pixels.push_back(i);
    }
    stats.las_valid_pixels = las_pixels.size();
    const bool enough_anchors = las_pixels.size() >= MinimumBilateralLasSamples ||
                                sfm_samples.size() >= MinimumBilateralSfmAnchors;
    if (!enough_anchors || valid_log_d.size() < 64)
      break;

    const auto ld_qs = QuantilesInPlace<2>(valid_log_d, {0.005, 0.995});
    const double ld_min = ld_qs[0];
    const double ld_max = std::max(ld_min + 0.25, ld_qs[1]);
    const int gz = std::clamp(int(std::ceil((ld_max - ld_min) / BilateralSigmaR)) + 3, 4, 48);
    const double sigma_r = (ld_max - ld_min) / double(std::max(1, gz - 3));
    const size_t stride_y = size_t(gx) * size_t(gz);
    const size_t stride_x = size_t(gz);

    std::vector<double> grid_num(size_t(gy) * stride_y, 0.0);
    std::vector<double> grid_den(size_t(gy) * stride_y, 0.0);
    std::vector<size_t> inlier_pixels;
    inlier_pixels.reserve(las_pixels.size());

    auto splat_residual = [&](size_t i, double lm, double r, double w_pix) {
      const int y = int(i / size_t(w)), x = int(i % size_t(w));
      const double fy = std::clamp(double(y) / sigma_s, 0.0, double(gy) - 1.001);
      const double fx = std::clamp(double(x) / sigma_s, 0.0, double(gx) - 1.001);
      const double fz = std::clamp((lm - ld_min) / sigma_r, 0.0, double(gz) - 1.001);
      const int iy = int(fy), ix = int(fx), iz = int(fz);
      const double dy = fy - iy, dx = fx - ix, dz = fz - iz;
      const double wy[2] = {1.0 - dy, dy};
      const double wx[2] = {1.0 - dx, dx};
      const double wz[2] = {1.0 - dz, dz};
      for (int oy = 0; oy < 2; ++oy)
        for (int ox = 0; ox < 2; ++ox) {
          const size_t base =
              size_t(iy + oy) * stride_y + size_t(ix + ox) * stride_x + size_t(iz);
          const double wxy = w_pix * wy[oy] * wx[ox];
          for (int oz = 0; oz < 2; ++oz) {
            const double ww = wxy * wz[oz];
            grid_num[base + size_t(oz)] += ww * r;
            grid_den[base + size_t(oz)] += ww;
          }
        }
    };

    for (const size_t i : las_pixels) {
      const double lm = log_merged[i];
      const double r = log_las[i] - lm;
      double c_pix = las_conf_ptr ? double(las_conf_ptr[i]) : 1.0;
      if (r > 0.05 && have_las_normals && decoded_las_n_valid[i] && has_normal[i]) {
        const float cos_ang = decoded_las_n[i].dot(blended_normals[i]);
        const float t = std::clamp((cos_ang - 0.55f) / (0.80f - 0.55f), 0.f, 1.f);
        const float w_n = t * t * (3.f - 2.f * t);
        c_pix *= double(w_n);
        if (!(c_pix > 0.0))
          continue;
      }
      const double neg_gate =
          c_pix >= double(BilateralNegGateMinConf) ? pass.neg_gate : BilateralPosLogGate;
      if (r > BilateralPosLogGate || r < -neg_gate)
        continue;
      inlier_pixels.push_back(i);
      const double u = r / pass.cauchy_scale;
      splat_residual(i, lm, r, c_pix / (1.0 + u * u));
    }
    stats.las_inlier_pixels = inlier_pixels.size();

    size_t sfm_inliers = 0;
    for (const auto& s : sfm_samples) {
      const double local_las_conf =
          (las_clean_ptr && las_clean_ptr[s.pixel] > 0.f)
              ? (las_conf_ptr ? double(las_conf_ptr[s.pixel]) : 1.0)
              : 0.0;
      // Guard against occluded covisible background SfM points overriding healthy foreground LAS.
      if (!s.is_direct && local_las_conf >= 0.25 && las_has_val[s.pixel] &&
          (s.log_d - log_las[s.pixel]) > 0.05)
        continue;
      const double lm = log_merged[s.pixel];
      const double r = s.log_d - lm;
      if (std::abs(r) > SfmBilateralMaxLogResidual)
        continue;
      ++sfm_inliers;
      const double u = r / pass.cauchy_scale;
      // Only apply strong SfM cell boost where LAS is absent or drift-suppressed; healthy 5 mm LAS
      // retains full authority when zero drift is detected.
      const double sfm_boost =
          1.0 + (SfmBilateralCellBoost - 1.0) * (1.0 - std::clamp(local_las_conf, 0.0, 1.0));
      splat_residual(s.pixel, lm, r, (sfm_boost * s.weight) / (1.0 + u * u));
    }

    if (inlier_pixels.size() >= MinimumBilateralLasSamples ||
        sfm_inliers >= MinimumBilateralSfmAnchors) {
      BlurGrid3D(grid_num, gy, gx, gz, 2);
      BlurGrid3D(grid_den, gy, gx, gz, 2);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          const size_t i = size_t(y) * size_t(w) + size_t(x);
          if (!base_ok[i])
            continue;
          const double fy = std::clamp(double(y) / sigma_s, 0.0, double(gy) - 1.001);
          const double fx = std::clamp(double(x) / sigma_s, 0.0, double(gx) - 1.001);
          const double fz =
              std::clamp((log_merged[i] - ld_min) / sigma_r, 0.0, double(gz) - 1.001);
          const int iy = int(fy), ix = int(fx), iz = int(fz);
          const double dy = fy - iy, dx = fx - ix, dz = fz - iz;
          const double wy[2] = {1.0 - dy, dy};
          const double wx[2] = {1.0 - dx, dx};
          const double wz[2] = {1.0 - dz, dz};
          double s_num = 0.0, s_den = 0.0;
          for (int oy = 0; oy < 2; ++oy)
            for (int ox = 0; ox < 2; ++ox) {
              const size_t base =
                  size_t(iy + oy) * stride_y + size_t(ix + ox) * stride_x + size_t(iz);
              const double wxy = wy[oy] * wx[ox];
              for (int oz = 0; oz < 2; ++oz) {
                const double ww = wxy * wz[oz];
                s_num += ww * grid_num[base + size_t(oz)];
                s_den += ww * grid_den[base + size_t(oz)];
              }
            }
          const double s =
              s_den > 1e-6
                  ? std::clamp(s_num / (s_den + BilateralDamping), -pass.max_neg_shift,
                               pass.max_pos_shift)
                  : 0.0;
          log_merged[i] += s;
        }
      stats.bilateral_applied = true;
    }
    last_inliers = std::move(inlier_pixels);
  }

  if (stats.bilateral_applied) {
    for (size_t i = 0; i < pixels; ++i)
      if (base_ok[i])
        merged[i] = std::exp(log_merged[i]);
  }

  if (las_clean_ptr && !last_inliers.empty()) {
    std::vector<double> abs_errs(last_inliers.size());
    for (size_t k = 0; k < last_inliers.size(); ++k) {
      const size_t i = last_inliers[k];
      abs_errs[k] = std::abs(merged[i] - double(las_clean_ptr[i]));
    }
    stats.las_median_abs_err_m = QuantileInPlace(abs_errs, 0.5);
  }
  return stats;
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

// Per-pixel geometric confidence for LAS depth alignment: attenuates isolated thin-structure
// stray hits, grazing surfaces, and see-through glass/specular mismatches against MoGe normals.
std::vector<float> ComputeLasDepthConfidence(int w, int h, const Image& rays,
                                             const uint8_t* allowed_ptr, const float* las_clean_ptr,
                                             const std::vector<Eigen::Vector3f>& decoded_las_n,
                                             const std::vector<uint8_t>& decoded_las_n_valid,
                                             const std::vector<uint8_t>& has_normal,
                                             const std::vector<Eigen::Vector3f>& blended_normals) {
  const size_t pixels = size_t(w) * size_t(h);
  if (!las_clean_ptr)
    return {};
  const float* rays_ptr = rays.Data<float>();
  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;
  std::vector<float> conf(pixels, 0.f);
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 1), y1 = std::min(h - 1, y + 1);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      const float d_i = las_clean_ptr[i];
      if (!allowed_ptr[i] || !(d_i > 0.f))
        continue;
      int n_coh = 0;
      const float tol = 0.08f * d_i + 0.05f;
      const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
      for (int yy = y0; yy <= y1; ++yy) {
        const size_t row = size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1; ++xx) {
          const size_t q = row + size_t(xx);
          if (q == i)
            continue;
          const float d_q = las_clean_ptr[q];
          if (d_q > 0.f && std::abs(d_q - d_i) <= tol)
            ++n_coh;
        }
      }
      const float w_coh = 0.15f + 0.85f * SmoothRamp(float(n_coh), 1.0f, 4.0f);
      float w_inc = 1.0f, w_norm = 1.0f;
      if (have_las_normals && decoded_las_n_valid[i]) {
        const Eigen::Vector3f& n_las = decoded_las_n[i];
        const float* rp = rays_ptr + 3 * i;
        const float cos_inc = -(n_las[0] * rp[0] + n_las[1] * rp[1] + n_las[2] * rp[2]);
        w_inc = 0.25f + 0.75f * SmoothRamp(cos_inc, 0.10f, 0.35f);
        if (has_normal[i]) {
          const float cos_ang = n_las.dot(blended_normals[i]);
          w_norm = SmoothRamp(cos_ang, 0.50f, 0.866f);
        }
      }
      conf[i] = (w_norm <= 0.f) ? 0.f : std::clamp(w_coh * w_inc * w_norm, 0.05f, 1.0f);
    }
  }
  return conf;
}

// Rejects background LAS hits penetrating through foreground LAS voids (including parallel back
// walls whose normals agree with the foreground) by propagating a Lipschitz lower envelope of
// r = log(d_las / d_moge) across MoGe-continuous surface edges.
size_t RejectLasHolePenetration(int w, int h, const uint8_t* allowed_ptr,
                                const std::vector<double>& merged,
                                const std::vector<double>& merged_weight,
                                const std::vector<uint8_t>& has_normal,
                                const std::vector<Eigen::Vector3f>& blended_normals,
                                const float* las_clean_ptr,
                                const std::vector<Eigen::Vector3f>& decoded_las_n,
                                const std::vector<uint8_t>& decoded_las_n_valid,
                                std::vector<float>& las_conf) {
  const size_t pixels = size_t(w) * size_t(h);
  if (!las_clean_ptr || las_conf.size() != pixels)
    return 0;

  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;
  std::vector<uint8_t> m_ok(pixels, 0);
  std::vector<float> log_m(pixels, 0.f);
  std::vector<float> r_val(pixels, 0.f);
  std::vector<uint8_t> l_ok(pixels, 0);
  for (size_t i = 0; i < pixels; ++i) {
    if (allowed_ptr[i] && merged_weight[i] > 0.0 && std::isfinite(merged[i]) && merged[i] > 0.05) {
      m_ok[i] = 1;
      log_m[i] = std::log(float(merged[i]));
      if (las_clean_ptr[i] > 0.05f && las_conf[i] > 0.f) {
        l_ok[i] = 1;
        r_val[i] = std::log(las_clean_ptr[i]) - log_m[i];
      }
    }
  }

  // 1) Seed r_seed only from locally 3x3-coherent on-surface LAS pixels (suppresses stray points
  // and thin foreground wires from seeding a negative basin).
  constexpr float kInf = 1e6f;
  std::vector<float> r_seed(pixels, kInf);
  std::array<float, 9> r_buf{};
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 1), y1 = std::min(h - 1, y + 1);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!l_ok[i])
        continue;
      if (have_las_normals && decoded_las_n_valid[i] && has_normal[i] &&
          decoded_las_n[i].dot(blended_normals[i]) < 0.75f)
        continue;
      const float d_i = las_clean_ptr[i];
      const float tol = 0.06f * d_i + 0.03f;
      const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
      int n_coh = 0;
      int n_buf = 0;
      for (int yy = y0; yy <= y1; ++yy) {
        const size_t row = size_t(yy) * size_t(w);
        for (int xx = x0; xx <= x1; ++xx) {
          const size_t q = row + size_t(xx);
          if (!l_ok[q])
            continue;
          const float d_q = las_clean_ptr[q];
          if (std::abs(d_q - d_i) <= tol) {
            if (q != i)
              ++n_coh;
            r_buf[size_t(n_buf++)] = r_val[q];
          }
        }
      }
      if (n_coh < 4 || n_buf == 0)
        continue;
      std::sort(r_buf.begin(), r_buf.begin() + n_buf);
      const float r_med = r_buf[size_t(n_buf / 2)];
      if (r_med >= -0.10f && r_med <= 0.35f)
        r_seed[i] = std::max(r_med, -0.03f);
    }
  }

  // 2) Four-axis opposite-ray bracketed geodesic envelopes along MoGe-continuous edges
  // (L<->R, U<->D, TL<->BR, TR<->BL). Requiring BOTH opposite rays of an axis to reach a closer
  // intact foreground rim mathematically prevents monotonic MoGe far-distance compression or
  // one-sided foreground edges from poisoning solid far walls, while catching enclosed voids
  // (including parallel back-wall hits) at any orientation.
  constexpr float kDepthStepBeta = 0.35f;
  const float alpha_step = 0.25f / float(std::max(1, std::max(w, h)));
  const int max_steps = std::max(48, std::max(w, h) / 8);

  std::vector<float> r_env(pixels, kInf);
  std::vector<float> ray_pos(pixels, kInf);
  std::vector<float> ray_neg(pixels, kInf);
  std::vector<int> step_cnt(pixels, 0);

  auto scan_ray = [&](int dy, int dx, std::vector<float>& out) {
    out = r_seed;
    for (size_t i = 0; i < pixels; ++i)
      step_cnt[i] = (r_seed[i] < 1e5f) ? 0 : max_steps;
    const bool diag = (dy != 0 && dx != 0);
    const float tau_d = diag ? 0.055f : 0.04f;
    const float tau_n = diag ? 0.88f : 0.90f;
    const float a_dir = diag ? (1.41421356f * alpha_step) : alpha_step;
    const int y_start = (dy > 0) ? 1 : (dy < 0 ? h - 2 : 0);
    const int y_end = (dy > 0) ? h : (dy < 0 ? -1 : h);
    const int y_inc = (dy < 0) ? -1 : 1;
    const int x_start = (dx > 0) ? 1 : (dx < 0 ? w - 2 : 0);
    const int x_end = (dx > 0) ? w : (dx < 0 ? -1 : w);
    const int x_inc = (dx < 0) ? -1 : 1;
    for (int y = y_start; y != y_end; y += y_inc) {
      const size_t row = size_t(y) * size_t(w);
      const size_t prow = size_t(y - dy) * size_t(w);
      for (int x = x_start; x != x_end; x += x_inc) {
        const size_t p = prow + size_t(x - dx);
        if (!(out[p] < 1e5f) || step_cnt[p] >= max_steps)
          continue;
        const size_t q = row + size_t(x);
        if (!m_ok[p] || !m_ok[q])
          continue;
        const float dlog = std::abs(log_m[q] - log_m[p]);
        if (!(dlog < tau_d))
          continue;
        if (has_normal[p] && has_normal[q] && !(blended_normals[p].dot(blended_normals[q]) > tau_n))
          continue;
        const float cand = out[p] + a_dir + kDepthStepBeta * dlog;
        if (cand < out[q]) {
          out[q] = cand;
          step_cnt[q] = (r_seed[q] < 1e5f) ? 0 : (step_cnt[p] + 1);
        }
      }
    }
  };

  constexpr std::array<std::pair<int, int>, 4> kAxes{{{0, 1}, {1, 0}, {1, 1}, {1, -1}}};
  for (const auto& [dy, dx] : kAxes) {
    scan_ray(dy, dx, ray_pos);
    scan_ray(-dy, -dx, ray_neg);
    for (size_t i = 0; i < pixels; ++i) {
      const float bracket = std::max(ray_pos[i], ray_neg[i]);
      if (bracket < r_env[i])
        r_env[i] = bracket;
    }
  }

  // 3) Zero out confidence for penetrating background hits strictly deeper than both MoGe and the
  // bracketed foreground rim envelope.
  size_t rejected = 0;
  for (size_t i = 0; i < pixels; ++i) {
    if (!l_ok[i] || !(r_env[i] < 1e5f))
      continue;
    const float thr = std::max(0.09f, 0.06f / std::max(float(merged[i]), 0.5f));
    if (r_val[i] > thr && (r_val[i] - r_env[i]) > thr) {
      las_conf[i] = 0.f;
      ++rejected;
    }
  }
  return rejected;
}

struct DriftSuppressionResult {
  size_t drift_suppressed_pixels = 0;
  size_t valid_sfm_anchors = 0;
};

// Detects spatially coherent local LAS drift relative to reliable camera-frame visual SfM anchors
// in the (x, y, log d_moge) 3D bilateral space, smoothly attenuating conflicting LAS weights while
// leaving zero-drift regions and glass/outdoor depth jumps untouched.
DriftSuppressionResult SuppressDriftedLas(int w, int h, const uint8_t* allowed_ptr,
                                          const std::vector<double>& merged,
                                          const std::vector<double>& merged_weight,
                                          const float* las_clean_ptr,
                                          const std::vector<SfmDepthAnchor>* sfm_anchors,
                                          std::vector<float>& las_conf) {
  DriftSuppressionResult out;
  const size_t pixels = size_t(w) * size_t(h);
  if (!sfm_anchors || sfm_anchors->empty())
    return out;

  std::vector<double> log_merged(pixels, 0.0);
  std::vector<uint8_t> m_ok(pixels, 0);
  std::vector<double> valid_log_d;
  valid_log_d.reserve(pixels / 2);
  for (size_t i = 0; i < pixels; ++i) {
    if (allowed_ptr[i] && merged_weight[i] > 0.0 && std::isfinite(merged[i]) && merged[i] > 0.05) {
      m_ok[i] = 1;
      const double lm = std::log(merged[i]);
      log_merged[i] = lm;
      valid_log_d.push_back(lm);
    }
  }
  if (valid_log_d.size() < 64)
    return out;

  struct DriftSample {
    int x = 0;
    int y = 0;
    double lm = 0.0;
    double delta = 0.0;
    double weight = 1.0;
  };
  std::vector<DriftSample> samples;
  samples.reserve(sfm_anchors->size());
  std::array<float, 25> las_buf{};
  const bool have_las = las_clean_ptr != nullptr && las_conf.size() == pixels;

  for (const auto& a : *sfm_anchors) {
    if (a.pixel >= pixels || !m_ok[a.pixel] || !(a.depth_m > 0.05f) || !std::isfinite(a.depth_m) ||
        !(a.weight > 0.f))
      continue;
    const double d_m = merged[a.pixel];
    const double d_s = double(a.depth_m);
    if (std::abs(std::log(d_s / d_m)) > SfmBilateralMaxLogResidual)
      continue;
    ++out.valid_sfm_anchors;

    // Only directly observed (physically unoccluded) SfM points may flag LAS drift; covisible
    // points can still project behind foreground pillars/corners and are used only after drift
    // suppression or in LAS voids.
    if (!have_las || !a.is_direct)
      continue;
    const int y = int(a.pixel / size_t(w));
    const int x = int(a.pixel % size_t(w));
    if (x < 2 || x >= w - 2 || y < 2 || y >= h - 2)
      continue;
    if (!(las_clean_ptr[a.pixel] > 0.05f) || !(las_conf[a.pixel] > 0.f))
      continue;

    // Require locally smooth MoGe 3x3 patch (exclude object depth silhouettes).
    double m_min = d_m, m_max = d_m;
    bool moge_smooth = true;
    for (int dy = -1; dy <= 1 && moge_smooth; ++dy) {
      const size_t row = size_t(y + dy) * size_t(w);
      for (int dx = -1; dx <= 1; ++dx) {
        const size_t q = row + size_t(x + dx);
        if (!m_ok[q]) {
          moge_smooth = false;
          break;
        }
        m_min = std::min(m_min, merged[q]);
        m_max = std::max(m_max, merged[q]);
      }
    }
    if (!moge_smooth || (m_max - m_min) > 0.08 * d_m)
      continue;

    // Require locally smooth LAS 5x5 patch (>= 4 valid pixels, tight p90 - p10).
    int n_las = 0;
    for (int dy = -2; dy <= 2; ++dy) {
      const size_t row = size_t(y + dy) * size_t(w);
      for (int dx = -2; dx <= 2; ++dx) {
        const size_t q = row + size_t(x + dx);
        const float dl = las_clean_ptr[q];
        if (dl > 0.05f && las_conf[q] > 0.f)
          las_buf[size_t(n_las++)] = dl;
      }
    }
    if (n_las < 4)
      continue;
    std::sort(las_buf.begin(), las_buf.begin() + n_las);
    const double d_las_med = double(las_buf[size_t(n_las / 2)]);
    const double d_las_p10 = double(las_buf[size_t((n_las - 1) / 10)]);
    const double d_las_p90 = double(las_buf[size_t((9 * (n_las - 1)) / 10)]);
    if ((d_las_p90 - d_las_p10) > 0.08 * d_las_med + 0.04)
      continue;

    const double delta = std::log(d_las_med / d_s);
    if (std::abs(delta) > SfmBilateralMaxLogResidual)
      continue;
    samples.push_back({x, y, log_merged[a.pixel], delta, double(a.weight)});
  }

  if (!have_las || samples.size() < 4)
    return out;

  const auto ld_qs = QuantilesInPlace<2>(valid_log_d, {0.005, 0.995});
  const double ld_min = ld_qs[0];
  const double ld_max = std::max(ld_min + 0.25, ld_qs[1]);
  const double sigma_s = std::max(24.0, double(std::max(w, h)) / 20.0);
  constexpr double kDriftSigmaR = 0.16;
  const int gy = int(std::ceil(double(h) / sigma_s)) + 2;
  const int gx = int(std::ceil(double(w) / sigma_s)) + 2;
  const int gz = std::clamp(int(std::ceil((ld_max - ld_min) / kDriftSigmaR)) + 3, 4, 32);
  const double sigma_r = (ld_max - ld_min) / double(std::max(1, gz - 3));
  const size_t stride_y = size_t(gx) * size_t(gz);
  const size_t stride_x = size_t(gz);
  const size_t grid_sz = size_t(gy) * stride_y;

  std::vector<double> g_signed(grid_sz, 0.0);
  std::vector<double> g_abs(grid_sz, 0.0);
  std::vector<double> g_cnt(grid_sz, 0.0);

  for (const auto& s : samples) {
    const double fy = std::clamp(double(s.y) / sigma_s, 0.0, double(gy) - 1.001);
    const double fx = std::clamp(double(s.x) / sigma_s, 0.0, double(gx) - 1.001);
    const double fz = std::clamp((s.lm - ld_min) / sigma_r, 0.0, double(gz) - 1.001);
    const int iy = int(fy), ix = int(fx), iz = int(fz);
    const double dy = fy - iy, dx = fx - ix, dz = fz - iz;
    const double wy[2] = {1.0 - dy, dy};
    const double wx[2] = {1.0 - dx, dx};
    const double wz[2] = {1.0 - dz, dz};
    const double abs_d = std::abs(s.delta);
    for (int oy = 0; oy < 2; ++oy)
      for (int ox = 0; ox < 2; ++ox) {
        const size_t base =
            size_t(iy + oy) * stride_y + size_t(ix + ox) * stride_x + size_t(iz);
        const double wxy = s.weight * wy[oy] * wx[ox];
        for (int oz = 0; oz < 2; ++oz) {
          const double ww = wxy * wz[oz];
          g_signed[base + size_t(oz)] += ww * s.delta;
          g_abs[base + size_t(oz)] += ww * abs_d;
          g_cnt[base + size_t(oz)] += ww;
        }
      }
  }
  BlurGrid3D(g_signed, gy, gx, gz, 1);
  BlurGrid3D(g_abs, gy, gx, gz, 1);
  BlurGrid3D(g_cnt, gy, gx, gz, 1);

  for (int y = 0; y < h; ++y) {
    const double fy = std::clamp(double(y) / sigma_s, 0.0, double(gy) - 1.001);
    const int iy = int(fy);
    const double dy = fy - iy;
    const double wy[2] = {1.0 - dy, dy};
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!m_ok[i] || !(las_clean_ptr[i] > 0.05f) || !(las_conf[i] > 0.f))
        continue;
      const double fx = std::clamp(double(x) / sigma_s, 0.0, double(gx) - 1.001);
      const double fz = std::clamp((log_merged[i] - ld_min) / sigma_r, 0.0, double(gz) - 1.001);
      const int ix = int(fx), iz = int(fz);
      const double dx = fx - ix, dz = fz - iz;
      const double wx[2] = {1.0 - dx, dx};
      const double wz[2] = {1.0 - dz, dz};
      double s_sig = 0.0, s_ab = 0.0, s_ct = 0.0;
      for (int oy = 0; oy < 2; ++oy)
        for (int ox = 0; ox < 2; ++ox) {
          const size_t base =
              size_t(iy + oy) * stride_y + size_t(ix + ox) * stride_x + size_t(iz);
          const double wxy = wy[oy] * wx[ox];
          for (int oz = 0; oz < 2; ++oz) {
            const double ww = wxy * wz[oz];
            s_sig += ww * g_signed[base + size_t(oz)];
            s_ab += ww * g_abs[base + size_t(oz)];
            s_ct += ww * g_cnt[base + size_t(oz)];
          }
        }
      if (!(s_ct > 0.75))
        continue;
      const double mu_s = s_sig / s_ct;
      const double mu_a = s_ab / s_ct;
      const double coh = std::abs(mu_s) / (mu_a + 1e-4);
      const double d_m = merged[i];
      const double d_err = std::abs(std::exp(mu_s) - 1.0) * d_m;
      const double t_lo = std::max(0.04, 0.025 * d_m);
      const double t_hi = std::max(0.08, 0.05 * d_m);
      const float sup = SmoothRamp(float(s_ct), 0.75f, 2.0f) *
                        SmoothRamp(float(coh), 0.72f, 0.88f) *
                        SmoothRamp(float(d_err), float(t_lo), float(t_hi));
      if (sup > 0.f) {
        las_conf[i] *= (1.0f - sup);
        if (sup >= 0.5f)
          ++out.drift_suppressed_pixels;
      }
    }
  }
  return out;
}

struct NormalFusionStats {
  size_t las_normal_pixels = 0;
  size_t fused_pixels = 0;
  double mean_weight = 0.0;
  double median_angle_before_deg = 0.0;
  double p90_angle_before_deg = 0.0;
  double median_angle_after_deg = 0.0;
};

NormalFusionStats FuseLasNormals(int w, int h, const Image& rays, const uint8_t* allowed_ptr,
                                 const float* las_clean_ptr, const float* las_conf_ptr,
                                 const std::vector<Eigen::Vector3f>& decoded_las_n,
                                 const std::vector<uint8_t>& decoded_las_n_valid,
                                 const std::vector<double>& merged,
                                 const std::vector<double>& merged_weight,
                                 const std::vector<uint8_t>& has_normal,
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
    if (!allowed_ptr[i] || !(d > 0.f) || !decoded_las_n_valid[i] ||
        (las_conf_ptr && las_conf_ptr[i] < 0.10f))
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
  constexpr float Cos55Deg = 0.57357644f;
  constexpr float ExpNeg016 = 0.85214378f;
  constexpr float ExpPos016 = 1.17351087f;
  double weight_sum = 0.0;
  std::vector<double> angles_before;
  std::vector<double> angles_after;
  angles_before.reserve(stats.las_normal_pixels / 8 + 16);
  angles_after.reserve(stats.las_normal_pixels / 8 + 16);

  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 2), y1 = std::min(h - 1, y + 2);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * size_t(w) + size_t(x);
      if (!allowed_ptr[i] || !has_normal[i] || !las_ok[i] || !(merged_weight[i] > 0.0) ||
          !(merged[i] > 0.05))
        continue;

      const float d_p = las_clean_ptr[i];
      if (!(d_p < 30.0f))
        continue;
      const float mf = float(merged[i]);
      if (d_p <= ExpNeg016 * mf || d_p >= ExpPos016 * mf)
        continue;
      const float w_dist = 1.f - SmoothRamp(d_p, 15.0f, 30.0f);

      const float log_d = std::abs(std::log(d_p / mf));
      if (!(log_d < 0.16f))
        continue;
      const float w_depth = 1.f - SmoothRamp(log_d, 0.05f, 0.16f);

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

      const Eigen::Vector3f nm = blended_normals[i];
      const float dot_before = nm.dot(ns);
      if (!(dot_before > Cos55Deg))
        continue;
      const float angle_before_deg = std::acos(std::clamp(dot_before, -1.f, 1.f)) * RadToDeg;
      if (!(angle_before_deg < 55.0f))
        continue;
      const float w_agree = 1.f - SmoothRamp(angle_before_deg, 30.0f, 55.0f);

      const float w_density = SmoothRamp(float(n_in), 12.0f, 20.0f);
      const float w_coherence = 1.f - SmoothRamp(disp_deg, 5.0f, 12.0f);
      const float w_blend = 0.85f * w_density * w_coherence * w_depth * w_inc * w_dist * w_agree;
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

MogeSsiResult EncodeMogeSsiMaps(const MonocularLens& lens,
                                const std::vector<FaceEstimate>& faces,
                                ImageView allowed,
                                const Eigen::Vector3d* omega,
                                int axis,
                                const Image* las_depth,
                                const std::vector<uint32_t>* las_normal_codes,
                                bool need_moge_invalid,
                                bool need_normal_rgb,
                                const std::vector<SfmDepthAnchor>* sfm_anchors) {
  const int w = lens.grid.width, h = lens.grid.height, fsize = lens.size;
  if (faces.size() != lens.faces.size() || allowed.Empty() || allowed.type != PixelType::U8 ||
      allowed.channels != 1 || allowed.width != w || allowed.height != h)
    throw std::runtime_error("Static mask or face count differs from the lens plan");

  const size_t face_count = faces.size();
  for (size_t f = 0; f < face_count; ++f) {
    const auto& face = faces[f];
    const ImageView dview = face.DistanceView();
    const ImageView nview = face.NormalView();
    if (dview.type != PixelType::F32 || dview.channels != 1 || nview.type != PixelType::F32 ||
        nview.channels != 3 || dview.height != fsize || dview.width != fsize ||
        nview.width != dview.width || nview.height != dview.height)
      throw std::runtime_error("Monocular face estimate differs from the lens plan");
  }

  const uint8_t* allowed_ptr = allowed.TypedData<uint8_t>();
  const Image las_clean =
      las_depth && !las_depth->Empty() ? CleanLasDepth(*las_depth, allowed) : Image{};
  const float* las_clean_ptr = las_clean.Empty() ? nullptr : las_clean.Data<float>();
  const size_t pixels = size_t(w) * h;
  const bool rolling = omega && !omega->isZero();

  std::vector<std::vector<FacePixelSample>> face_samples(face_count);
  for (auto& list : face_samples)
    list.reserve(pixels / std::max<size_t>(1, face_count / 2));

  std::vector<Eigen::Vector3f> blended_normals(pixels, Eigen::Vector3f::Zero());
  std::vector<uint8_t> has_normal(pixels, 0);
  Image moge_invalid = Image::Create(w, h, 1, PixelType::U8, true);

  std::vector<Eigen::Matrix3f> r_pos, face_rot_line;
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
        face_rot_line[size_t(c) * face_count + f] = (lens.faces[f].rotation * r_neg_c).cast<float>();
    }
  }
  const float half_width_f = float(std::tan(Radians(lens.half_degrees)));
  const float inv_half_width_f = 1.f / half_width_f;
  const float inv_feather_f = 1.f / float(FeatherBand);
  const float focal_f = float(lens.focal);
  const float half_fsize_f = 0.5f * float(fsize) - 0.5f;
  const float fsize_limit_f = float(fsize - 1);

  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      if (!need_moge_invalid && !allowed_ptr[i])
        continue;
      const float* r_cv = &lens.rays.At<float>(y, x, 0);
      if (r_cv[0] == 0.f && r_cv[1] == 0.f && r_cv[2] == 0.f)
        continue;
      const Eigen::Vector3f r_exp(r_cv[0], r_cv[1], r_cv[2]);

      std::array<FaceSample, MonocularLens::MaxSamples> samples;
      int count = 0;
      const int line = axis ? y : x;
      if (rolling) {
        const Eigen::Matrix3f* rots = face_rot_line.data() + size_t(line) * face_count;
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
          const float t =
              std::min(1.f, (1.f - std::max(std::abs(xn), std::abs(yn)) * inv_half_width_f) *
                                inv_feather_f);
          const float weight = t * t;
          if (!(weight > 0.f))
            continue;
          const float fx = focal_f * xn + half_fsize_f;
          const float fy = focal_f * yn + half_fsize_f;
          if (fx >= 0.f && fy >= 0.f && fx < fsize_limit_f && fy < fsize_limit_f) {
            if (count < MonocularLens::MaxSamples || weight > samples[MonocularLens::MaxSamples - 1].weight) {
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

      const bool pixel_allowed = allowed_ptr[i] != 0;
      float w_sum = 0.f;
      Eigen::Vector3f n_sum = Eigen::Vector3f::Zero();
      for (int k = 0; k < count; ++k) {
        const auto& sample = samples[k];
        float distance = 0.f;
        Eigen::Vector3f n;
        if (!SampleFace(faces[sample.face], sample, distance, n) || !(sample.weight > 0.f))
          continue;
        if (pixel_allowed)
          face_samples[sample.face].push_back({uint32_t(i), distance, sample.weight});
        w_sum += sample.weight;
        n_sum += sample.weight * n;
      }

      if (need_moge_invalid && count > 0 && !(w_sum > 0.f))
        moge_invalid.At<uint8_t>(y, x) = 255;

      if (!allowed_ptr[i] || !(w_sum > 0.f))
        continue;
      const float n_norm = n_sum.norm();
      if (!(n_norm > 1e-6f) || !std::isfinite(n_norm))
        continue;
      Eigen::Vector3f normal = n_sum * (1.f / n_norm);
      if (rolling) {
        normal = r_pos[size_t(line)] * normal;
        const float r_len = normal.norm();
        if (r_len > 1e-6f)
          normal *= (1.f / r_len);
      }
      if (normal.dot(r_exp) > 0.f)
        normal = -normal;
      blended_normals[i] = normal;
      has_normal[i] = 1;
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

  std::vector<float> las_conf = ComputeLasDepthConfidence(
      w, h, lens.rays, allowed_ptr, las_clean_ptr, decoded_las_n, decoded_las_n_valid, has_normal,
      blended_normals);
  const float* las_conf_ptr = las_conf.empty() ? nullptr : las_conf.data();
  size_t initial_las_conf_pixels = 0;
  for (const float c : las_conf)
    if (c > 0.f)
      ++initial_las_conf_pixels;

  const bool has_metric_source =
      (las_clean_ptr != nullptr) || (sfm_anchors != nullptr && !sfm_anchors->empty());

  // Jointly align all faces via overlap-coupled affine Cauchy IRLS to metric anchors.
  CoupledFaceFitResult fit = FitFacesCoupled(
      face_samples, pixels, allowed_ptr, las_clean_ptr, las_conf_ptr, sfm_anchors,
      has_metric_source);

  std::vector<double> merged(pixels, 0.0);
  std::vector<double> merged_weight(pixels, 0.0);
  auto rebuild_merged = [&]() {
    std::fill(merged.begin(), merged.end(), 0.0);
    std::fill(merged_weight.begin(), merged_weight.end(), 0.0);
    for (size_t f = 0; f < face_count; ++f) {
      if (!fit.face_anchored[f])
        continue;
      const double a = fit.face_a[f], b = fit.face_b[f];
      for (const auto& item : face_samples[f]) {
        if (!(item.distance > 0.f) || !std::isfinite(item.distance) || !(item.weight > 0.f))
          continue;
        const double d = std::max(0.05, a * double(item.distance) + b);
        const double total = merged_weight[item.pixel] + double(item.weight);
        merged[item.pixel] =
            (merged[item.pixel] * merged_weight[item.pixel] + d * double(item.weight)) / total;
        merged_weight[item.pixel] = total;
      }
    }
  };
  rebuild_merged();

  const size_t las_penetration_rejected_pixels = RejectLasHolePenetration(
      w, h, allowed_ptr, merged, merged_weight, has_normal, blended_normals, las_clean_ptr,
      decoded_las_n, decoded_las_n_valid, las_conf);
  const DriftSuppressionResult drift = SuppressDriftedLas(
      w, h, allowed_ptr, merged, merged_weight, las_clean_ptr, sfm_anchors, las_conf);
  if (initial_las_conf_pixels > 0 &&
      (las_penetration_rejected_pixels + drift.drift_suppressed_pixels) * 100 >=
          initial_las_conf_pixels) {
    fit = FitFacesCoupled(face_samples, pixels, allowed_ptr, las_clean_ptr, las_conf_ptr,
                          sfm_anchors, has_metric_source);
    rebuild_merged();
  }

  size_t unanchored_abstained_pixels = 0;
  for (size_t i = 0; i < pixels; ++i) {
    if (allowed_ptr[i] && has_normal[i] && !(merged_weight[i] > 0.0))
      ++unanchored_abstained_pixels;
  }

  const BilateralStats bilateral = ApplyBilateralLasRefinement(
      w, h, allowed_ptr, las_clean_ptr, las_conf_ptr, decoded_las_n, decoded_las_n_valid,
      has_normal, blended_normals, sfm_anchors, merged_weight, merged);
  const NormalFusionStats normal_fusion =
      FuseLasNormals(w, h, lens.rays, allowed_ptr, las_clean_ptr, las_conf_ptr, decoded_las_n,
                     decoded_las_n_valid, merged, merged_weight, has_normal, blended_normals);

  std::vector<double> valid_depths;
  valid_depths.reserve(pixels);
  for (size_t i = 0; i < pixels; ++i) {
    if (!allowed_ptr[i] || !(merged_weight[i] > 0.0) || !std::isfinite(merged[i]) ||
        !(merged[i] > 0.0))
      continue;
    valid_depths.push_back(merged[i]);
  }

  MogeSsiResult out;
  out.depth_u16 = Image::Create(w, h, 1, PixelType::U16, true);
  out.normal_oct16 = Image::Create(w, h, 1, PixelType::U16, true);
  if (need_normal_rgb)
    out.normal_rgb = Image::Create(w, h, 3, PixelType::U8, true);
  out.moge_invalid = std::move(moge_invalid);
  out.metric_depth = Image::Create(w, h, 1, PixelType::F32, true);
  for (int y = 0; y < h; ++y) {
    float* md_row = out.metric_depth.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      if (merged_weight[i] > 0.0 && std::isfinite(merged[i]) && merged[i] > 0.0)
        md_row[x] = float(merged[i]);
    }
  }
  out.face_scales = fit.face_a;

  const auto encode_norm = [](double v) -> uint8_t {
    return uint8_t(std::clamp(std::lround(127.5 * (v + 1.0)), 0L, 255L));
  };
  // Encode camera-space normals only where valid metric depth is emitted, preserving the
  // `has_normal => has_depth` contract enforced by supervision.pack verification and GeosunSplat.
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      if (!allowed_ptr[i] || !has_normal[i] || !(merged_weight[i] > 0.0) ||
          !std::isfinite(merged[i]) || !(merged[i] > 0.0))
        continue;
      const auto& n = blended_normals[i];
      out.normal_oct16.At<uint16_t>(y, x) = EncodeOct16Normal(n[0], n[1], n[2]);
      if (need_normal_rgb) {
        uint8_t* rgb = &out.normal_rgb.At<uint8_t>(y, x, 0);
        rgb[0] = encode_norm(n[2]);
        rgb[1] = encode_norm(n[1]);
        rgb[2] = encode_norm(n[0]);
      }
    }

  if (!valid_depths.empty()) {
    const auto d_qs = QuantilesInPlace<2>(valid_depths, {0.001, 0.999});
    const double min_d = std::max(0.05, d_qs[0]);
    const double max_d = std::max(min_d + 1e-3, d_qs[1]);
    out.min_distance = min_d;
    out.max_distance = max_d;
    const double denom = std::max(max_d - min_d, 1e-6);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        if (!allowed_ptr[i] || !(merged_weight[i] > 0.0) || !std::isfinite(merged[i]) ||
            !(merged[i] > 0.0))
          continue;
        const double clamped = std::clamp(merged[i], min_d, max_d);
        const double normalized = 0.02 + 0.98 * ((clamped - min_d) / denom);
        out.depth_u16.At<uint16_t>(y, x) =
            uint16_t(std::clamp(std::lround(normalized * 65535.0), 1311L, 65535L));
      }
  }

  Json face_rows = Json::array();
  for (size_t f = 0; f < face_count; ++f) {
    face_rows.push_back({{"valid_pixels", faces[f].valid},
                         {"shift", faces[f].shift},
                         {"metric_scale", faces[f].metric_scale},
                         {"aligned_scale", fit.face_a[f]},
                         {"aligned_shift", fit.face_b[f]},
                         {"las_aligned", fit.face_metric_aligned[f] != 0}});
  }
  out.report = {{"min_distance_m", out.min_distance},
                {"max_distance_m", out.max_distance},
                {"face_scales", fit.face_a},
                {"faces", std::move(face_rows)},
                {"las_alignment",
                 {{"las_valid_pixels", bilateral.las_valid_pixels},
                  {"las_inlier_pixels", bilateral.las_inlier_pixels},
                  {"las_aligned_faces", fit.aligned_faces},
                  {"bilateral_applied", bilateral.bilateral_applied},
                  {"las_median_abs_err_m", bilateral.las_median_abs_err_m},
                  {"las_penetration_rejected_pixels", las_penetration_rejected_pixels},
                  {"las_drift_suppressed_pixels", drift.drift_suppressed_pixels},
                  {"sfm_anchor_pixels", drift.valid_sfm_anchors},
                  {"face_overlap_median_rel_err", fit.overlap_median_rel_err},
                  {"unanchored_abstained_pixels", unanchored_abstained_pixels}}},
                {"las_normal_fusion",
                 {{"las_normal_pixels", normal_fusion.las_normal_pixels},
                  {"fused_pixels", normal_fusion.fused_pixels},
                  {"mean_weight", normal_fusion.mean_weight},
                  {"median_angle_before_deg", normal_fusion.median_angle_before_deg},
                  {"p90_angle_before_deg", normal_fusion.p90_angle_before_deg},
                  {"median_angle_after_deg", normal_fusion.median_angle_after_deg}}}};
  return out;
}
}  // namespace geosun
