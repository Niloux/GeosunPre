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
constexpr float BilateralNegGateMinConf = 0.50f;
constexpr float BilateralNegGateMinNormalCos = 0.70f;
constexpr float MissingLasNormalWeight = 0.35f;
constexpr double FaceScaleMin = 0.35;
constexpr double FaceScaleMax = 3.0;
constexpr double FaceFitMaxRelErr = 0.30;
constexpr double CrossFaceScaleMinRatio = 0.40;
constexpr double CrossFaceScaleMaxRatio = 2.50;
constexpr double BilateralCauchyScalePass0 = 0.25;
constexpr double BilateralCauchyScalePass1 = 0.18;
constexpr double BilateralSigmaR = 0.25;
constexpr double BilateralDamping = 2.0;
constexpr double BilateralMaxPosLogShift = 0.45;
constexpr double BilateralMaxNegLogShift = 0.85;

Image CleanLasDepth(ImageView las_depth, ImageView allowed, const Image* las_ignore_mask) {
  if (las_depth.Empty())
    return {};
  if (las_depth.type != PixelType::F32 || las_depth.channels != 1 ||
      las_depth.width != allowed.width || las_depth.height != allowed.height)
    throw std::runtime_error("LAS depth map differs from the supervision grid");
  const int h = las_depth.height, w = las_depth.width;
  const uint8_t* ignore_ptr =
      (las_ignore_mask && !las_ignore_mask->Empty()) ? las_ignore_mask->Data<uint8_t>() : nullptr;
  Image las_inf = Image::Create(w, h, 1, PixelType::F32, false);
  for (int y = 0; y < h; ++y) {
    const float* src = las_depth.Row<float>(y);
    const uint8_t* allow = allowed.Row<uint8_t>(y);
    const uint8_t* ign = ignore_ptr ? (ignore_ptr + size_t(y) * size_t(w)) : nullptr;
    float* dst = las_inf.Row<float>(y);
    for (int x = 0; x < w; ++x) {
      const float d = src[x];
      const bool ignored = ign && ign[x] != 0;
      dst[x] = (!ignored && allow[x] && std::isfinite(d) && d >= 0.20f && d <= 60.0f) ? d : 1e9f;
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

struct LasPair {
  double d_face = 0.0;
  double d_las = 0.0;
  double conf = 1.0;
};

void FitFaceToLas(const std::vector<FacePixelSample>& list, const uint8_t* allowed_ptr,
                  const float* las_clean_ptr, const float* las_conf_ptr, double& out_a,
                  double& out_b, double& out_scale, bool& out_aligned) {
  out_a = 1.0;
  out_b = 0.0;
  out_scale = 1.0;
  out_aligned = false;
  if (!las_clean_ptr)
    return;

  std::vector<LasPair> pairs;
  pairs.reserve(list.size() / 4);
  size_t high_conf_pairs = 0;
  for (const auto& item : list) {
    if (!allowed_ptr[item.pixel] || item.weight < MinimumFaceFitWeight ||
        !(item.distance > 0.05f) || !std::isfinite(item.distance))
      continue;
    const float d_las = las_clean_ptr[item.pixel];
    if (d_las > 0.f) {
      const double conf = las_conf_ptr ? double(las_conf_ptr[item.pixel]) : 1.0;
      if (conf <= 0.0)
        continue;
      if (conf >= 0.25)
        ++high_conf_pairs;
      pairs.push_back({double(item.distance), double(d_las), conf});
    }
  }
  if (pairs.size() < MinimumFaceLasSamples)
    return;

  const bool filter_init = high_conf_pairs >= MinimumFaceLasSamples;
  std::vector<double> buf;
  buf.reserve(pairs.size());
  for (const auto& p : pairs) {
    if (!filter_init || p.conf >= 0.25)
      buf.push_back(p.d_las / p.d_face);
  }
  const double a_init = QuantileInPlace(buf, 0.5);
  if (!std::isfinite(a_init) || a_init < FaceScaleMin || a_init > FaceScaleMax)
    return;

  std::vector<LasPair> inliers;
  inliers.reserve(pairs.size());
  size_t high_conf_inliers = 0;
  for (const auto& p : pairs) {
    const double r = p.d_las / p.d_face;
    if (r >= 0.35 * a_init && r <= 2.8 * a_init) {
      if (p.conf >= 0.25)
        ++high_conf_inliers;
      inliers.push_back(p);
    }
  }
  if (inliers.size() < MinimumFaceLasSamples)
    return;

  const bool filter_scale = high_conf_inliers >= MinimumFaceLasSamples;
  std::vector<double> ratios;
  ratios.reserve(inliers.size());
  for (const auto& p : inliers) {
    if (!filter_scale || p.conf >= 0.25)
      ratios.push_back(p.d_las / p.d_face);
  }
  const double a_scale = QuantileInPlace(ratios, 0.5);
  if (!std::isfinite(a_scale) || a_scale < FaceScaleMin || a_scale > FaceScaleMax)
    return;

  std::vector<double> errs(inliers.size()), las_vals(inliers.size()), df_vals(inliers.size());
  for (size_t k = 0; k < inliers.size(); ++k) {
    errs[k] = std::abs(a_scale * inliers[k].d_face - inliers[k].d_las) / inliers[k].d_las;
    las_vals[k] = inliers[k].d_las;
    df_vals[k] = inliers[k].d_face;
  }
  const double rel_scale = QuantileInPlace(errs, 0.5);
  if (!std::isfinite(rel_scale))
    return;

  double best_a = a_scale;
  double best_b = 0.0;
  double best_rel = rel_scale;

  const auto las_qs = QuantilesInPlace<3>(las_vals, {0.10, 0.50, 0.90});
  const double las_p10 = las_qs[0];
  const double las_p50 = las_qs[1];
  const double las_p90 = las_qs[2];
  const double df_p01 = QuantileInPlace(df_vals, 0.01);
  if (las_p90 / std::max(las_p10, 0.1) >= 1.25 && las_p90 - las_p10 >= 0.40) {
    double a = a_scale, b = 0.0;
    std::vector<double> rel_err(inliers.size());
    bool affine_valid = true;
    for (int iter = 0; iter < 8; ++iter) {
      for (size_t k = 0; k < inliers.size(); ++k)
        rel_err[k] = std::abs(a * inliers[k].d_face + b - inliers[k].d_las) / inliers[k].d_las;
      const double scale = std::max(0.04, 2.0 * QuantileInPlace(rel_err, 0.5));
      const double inv_scale = 1.0 / scale;
      double sxx = 0.0, sx1 = 0.0, s11 = 0.0, sxy = 0.0, sy = 0.0;
      for (size_t k = 0; k < inliers.size(); ++k) {
        const double inv_y = 1.0 / inliers[k].d_las;
        const double u =
            std::abs(a * inliers[k].d_face + b - inliers[k].d_las) * inv_y * inv_scale;
        const double w = inliers[k].conf / (1.0 + u * u);
        const double xn = inliers[k].d_face * inv_y;
        sxx += w * xn * xn;
        sx1 += w * xn * inv_y;
        s11 += w * inv_y * inv_y;
        sxy += w * xn;
        sy += w * inv_y;
      }
      const double det = sxx * s11 - sx1 * sx1;
      if (!(det > 1e-12)) {
        affine_valid = false;
        break;
      }
      a = (sxy * s11 - sy * sx1) / det;
      b = (sxx * sy - sx1 * sxy) / det;
    }

    if (affine_valid) {
      for (size_t k = 0; k < inliers.size(); ++k)
        errs[k] = std::abs(a * inliers[k].d_face + b - inliers[k].d_las) / inliers[k].d_las;
      const double rel_affine = QuantileInPlace(errs, 0.5);
      if (std::isfinite(a) && std::isfinite(b) && std::isfinite(rel_affine) &&
          a > 0.25 * a_scale && a < 2.5 * a_scale &&
          std::abs(b) <= std::min(2.0, 0.85 * las_p50) && (a * df_p01 + b) > 0.05 &&
          rel_affine < 0.98 * rel_scale) {
        best_a = a;
        best_b = b;
        best_rel = rel_affine;
      }
    }
  }

  if (!std::isfinite(best_rel) || !(best_rel <= FaceFitMaxRelErr))
    return;
  out_a = best_a;
  out_b = best_b;
  out_scale = a_scale;
  out_aligned = true;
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
                                           const uint8_t* las_normal_agreed_ptr,
                                           const std::vector<double>& merged_weight,
                                           std::vector<double>& merged) {
  BilateralStats stats;
  if (!las_clean_ptr)
    return stats;

  const size_t pixels = size_t(w) * size_t(h);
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
      if (las_clean_ptr[i] > 0.f && (!las_conf_ptr || las_conf_ptr[i] > 0.f)) {
        las_has_val[i] = 1;
        log_las[i] = std::log(double(las_clean_ptr[i]));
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
    if (las_pixels.size() < MinimumBilateralLasSamples ||
        valid_log_d.size() < MinimumBilateralLasSamples)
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

    for (const size_t i : las_pixels) {
      const double lm = log_merged[i];
      const double r = log_las[i] - lm;
      const double c_pix = las_conf_ptr ? double(las_conf_ptr[i]) : 1.0;
      const bool allow_wide_neg = c_pix >= double(BilateralNegGateMinConf) &&
                                  (!las_normal_agreed_ptr || las_normal_agreed_ptr[i] != 0);
      const double neg_gate = allow_wide_neg ? pass.neg_gate : BilateralPosLogGate;
      if (r > BilateralPosLogGate || r < -neg_gate)
        continue;
      inlier_pixels.push_back(i);
      const double u = r / pass.cauchy_scale;
      const double w_pix = c_pix / (1.0 + u * u);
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
    }
    stats.las_inlier_pixels = inlier_pixels.size();

    if (inlier_pixels.size() >= MinimumBilateralLasSamples) {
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

  if (!last_inliers.empty()) {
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

struct LasDepthConfidence {
  std::vector<float> conf;
  std::vector<uint8_t> normal_agreed;
};

// Per-pixel geometric confidence for LAS depth alignment: attenuates isolated thin-structure
// stray hits, non-planar missing-normal returns, grazing surfaces, and see-through glass/specular
// mismatches against MoGe normals.
LasDepthConfidence ComputeLasDepthConfidence(int w, int h, const Image& rays,
                                             const uint8_t* allowed_ptr, const float* las_clean_ptr,
                                             const std::vector<Eigen::Vector3f>& decoded_las_n,
                                             const std::vector<uint8_t>& decoded_las_n_valid,
                                             const std::vector<uint8_t>& has_normal,
                                             const std::vector<Eigen::Vector3f>& blended_normals) {
  LasDepthConfidence out;
  const size_t pixels = size_t(w) * size_t(h);
  if (!las_clean_ptr)
    return out;
  const float* rays_ptr = rays.Data<float>();
  const bool have_las_normals =
      decoded_las_n.size() == pixels && decoded_las_n_valid.size() == pixels;
  out.conf.assign(pixels, 0.f);
  if (have_las_normals)
    out.normal_agreed.assign(pixels, 0);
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
      if (have_las_normals) {
        if (decoded_las_n_valid[i]) {
          const Eigen::Vector3f& n_las = decoded_las_n[i];
          const float* rp = rays_ptr + 3 * i;
          const float cos_inc = -(n_las[0] * rp[0] + n_las[1] * rp[1] + n_las[2] * rp[2]);
          w_inc = 0.25f + 0.75f * SmoothRamp(cos_inc, 0.10f, 0.35f);
          if (has_normal[i]) {
            const float cos_ang = n_las.dot(blended_normals[i]);
            w_norm = 0.15f + 0.85f * SmoothRamp(cos_ang, 0.50f, 0.866f);
            if (cos_ang >= BilateralNegGateMinNormalCos)
              out.normal_agreed[i] = 1;
          }
        } else {
          w_norm = MissingLasNormalWeight;
        }
      }
      out.conf[i] = std::clamp(w_coh * w_inc * w_norm, 0.05f, 1.0f);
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
                                 const float* las_clean_ptr,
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
                                const Image* las_ignore_mask) {
  const int w = lens.grid.width, h = lens.grid.height, fsize = lens.size;
  if (faces.size() != lens.faces.size() || allowed.Empty() || allowed.type != PixelType::U8 ||
      allowed.channels != 1 || allowed.width != w || allowed.height != h)
    throw std::runtime_error("Static mask or face count differs from the lens plan");
  if (las_ignore_mask && !las_ignore_mask->Empty() &&
      (las_ignore_mask->type != PixelType::U8 || las_ignore_mask->channels != 1 ||
       las_ignore_mask->width != w || las_ignore_mask->height != h))
    throw std::runtime_error("LAS ignore mask differs from the supervision grid");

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
  const Image las_clean = las_depth && !las_depth->Empty()
                              ? CleanLasDepth(*las_depth, allowed, las_ignore_mask)
                              : Image{};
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

      float w_sum = 0.f;
      Eigen::Vector3f n_sum = Eigen::Vector3f::Zero();
      for (int k = 0; k < count; ++k) {
        const auto& sample = samples[k];
        float distance = 0.f;
        Eigen::Vector3f n;
        if (!SampleFace(faces[sample.face], sample, distance, n) || !(sample.weight > 0.f))
          continue;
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

  const LasDepthConfidence las_conf_data = ComputeLasDepthConfidence(
      w, h, lens.rays, allowed_ptr, las_clean_ptr, decoded_las_n, decoded_las_n_valid, has_normal,
      blended_normals);
  const float* las_conf_ptr = las_conf_data.conf.empty() ? nullptr : las_conf_data.conf.data();
  const uint8_t* las_normal_agreed_ptr =
      las_conf_data.normal_agreed.empty() ? nullptr : las_conf_data.normal_agreed.data();

  // Align each face to cleaned LAS metric ray distance when supported, then reject cross-face
  // scale outliers and merge remaining faces via overlapping median scale ratios.
  std::vector<double> face_a(face_count, 1.0);
  std::vector<double> face_b(face_count, 0.0);
  std::vector<double> face_scale(face_count, 1.0);
  std::vector<uint8_t> face_las_aligned(face_count, 0);
  size_t las_aligned_faces = 0;
  for (size_t f = 0; f < face_count; ++f) {
    bool aligned = false;
    FitFaceToLas(face_samples[f], allowed_ptr, las_clean_ptr, las_conf_ptr, face_a[f], face_b[f],
                 face_scale[f], aligned);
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
          face_a[f] = 1.0;
          face_b[f] = 0.0;
          face_scale[f] = 1.0;
          --las_aligned_faces;
        }
      }
    }
  }

  std::vector<double> merged(pixels, 0.0);
  std::vector<double> merged_weight(pixels, 0.0);
  auto merge_face = [&](size_t f, bool use_shift) {
    const double a = face_a[f], b = face_b[f];
    for (const auto& item : face_samples[f]) {
      if (!(item.distance > 0.f) || !std::isfinite(item.distance) || !(item.weight > 0.f))
        continue;
      const double d = use_shift ? std::max(0.05, a * double(item.distance) + b)
                                 : a * double(item.distance);
      const double total = merged_weight[item.pixel] + double(item.weight);
      merged[item.pixel] =
          (merged[item.pixel] * merged_weight[item.pixel] + d * double(item.weight)) / total;
      merged_weight[item.pixel] = total;
    }
  };

  for (size_t f = 0; f < face_count; ++f)
    if (face_las_aligned[f])
      merge_face(f, true);

  std::vector<float> ratios;
  for (size_t f = 0; f < face_count; ++f) {
    if (face_las_aligned[f])
      continue;
    const auto& list = face_samples[f];
    ratios.clear();
    for (const auto& item : list) {
      if (allowed_ptr[item.pixel] && merged_weight[item.pixel] > 0.0 && item.distance > 0.f &&
          std::isfinite(item.distance))
        ratios.push_back(float(merged[item.pixel] / double(item.distance)));
    }
    if (ratios.size() < MinimumScaleOverlapSamples) {
      ratios.clear();
      for (const auto& item : list) {
        if (merged_weight[item.pixel] > 0.0 && item.distance > 0.f &&
            std::isfinite(item.distance))
          ratios.push_back(float(merged[item.pixel] / double(item.distance)));
      }
    }
    if (ratios.size() >= MinimumScaleOverlapSamples) {
      const auto mid = ratios.begin() + ptrdiff_t(ratios.size() / 2);
      std::nth_element(ratios.begin(), mid, ratios.end());
      face_a[f] = double(*mid);
    }
    merge_face(f, false);
  }

  const BilateralStats bilateral =
      ApplyBilateralLasRefinement(w, h, allowed_ptr, las_clean_ptr, las_conf_ptr,
                                  las_normal_agreed_ptr, merged_weight, merged);
  const NormalFusionStats normal_fusion =
      FuseLasNormals(w, h, lens.rays, allowed_ptr, las_clean_ptr, decoded_las_n,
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
  out.face_scales = face_a;

  if (!valid_depths.empty()) {
    const auto d_qs = QuantilesInPlace<2>(valid_depths, {0.001, 0.999});
    const double min_d = std::max(0.05, d_qs[0]);
    const double max_d = std::max(min_d + 1e-3, d_qs[1]);
    out.min_distance = min_d;
    out.max_distance = max_d;
    const double denom = std::max(max_d - min_d, 1e-6);
    const auto encode_norm = [](double v) -> uint8_t {
      return uint8_t(std::clamp(std::lround(127.5 * (v + 1.0)), 0L, 255L));
    };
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
        if (has_normal[i]) {
          const auto& n = blended_normals[i];
          uint8_t* rgb = &out.normal_rgb.At<uint8_t>(y, x, 0);
          rgb[0] = encode_norm(n[2]);
          rgb[1] = encode_norm(n[1]);
          rgb[2] = encode_norm(n[0]);
        }
      }
  }

  Json face_rows = Json::array();
  for (size_t f = 0; f < face_count; ++f) {
    face_rows.push_back({{"valid_pixels", faces[f].valid},
                         {"shift", faces[f].shift},
                         {"metric_scale", faces[f].metric_scale},
                         {"aligned_scale", face_a[f]},
                         {"aligned_shift", face_b[f]},
                         {"las_aligned", face_las_aligned[f] != 0}});
  }
  out.report = {{"min_distance_m", out.min_distance},
                {"max_distance_m", out.max_distance},
                {"face_scales", face_a},
                {"faces", std::move(face_rows)},
                {"las_alignment",
                 {{"las_valid_pixels", bilateral.las_valid_pixels},
                  {"las_inlier_pixels", bilateral.las_inlier_pixels},
                  {"las_aligned_faces", las_aligned_faces},
                  {"bilateral_applied", bilateral.bilateral_applied},
                  {"las_median_abs_err_m", bilateral.las_median_abs_err_m}}},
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
