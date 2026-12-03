#include "gpu/inference.h"
#include "gpu/device_cuda.h"
#include "nn/models/dad.h"
#include "nn/models/dedode_g.h"
#include "nn/models/loma.h"
#include "nn/models/moge.h"
#include "nn/models/sam3.h"
#include "nn/tensor.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun {

size_t Tensor::Count() const {
  size_t n = 1;
  for (auto d : shape) {
    if (d < 0)
      throw std::runtime_error("Unresolved tensor shape");
    n *= size_t(d);
  }
  return n;
}

const float* Tensor::Floats() const {
  if (type != 0 || HostSize() != Count() * sizeof(float))
    throw std::runtime_error("Expected host float32 tensor");
  return reinterpret_cast<const float*>(HostData());
}

int64_t Tensor::Index(size_t i) const {
  if (i >= Count())
    throw std::runtime_error("Tensor index out of range");
  if (HostSize() != Count() * (type == 1 ? 8 : 4))
    throw std::runtime_error("Expected host integer tensor");
  if (type == 1)
    return reinterpret_cast<const int64_t*>(HostData())[i];
  if (type == 2)
    return reinterpret_cast<const int32_t*>(HostData())[i];
  throw std::runtime_error("Expected integer tensor");
}

Tensor Tensor::Float(std::vector<int64_t> dims, const float* data, size_t count) {
  Tensor t;
  t.shape = std::move(dims);
  if (t.Count() != count)
    throw std::runtime_error("Tensor data/shape differ");
  t.bytes.resize(count * sizeof(float));
  if (count)
    std::memcpy(t.bytes.data(), data, t.bytes.size());
  return t;
}

Tensor Tensor::Upload(std::vector<int64_t> dims, const float* data, size_t count) {
  Tensor t;
  t.shape = std::move(dims);
  if (count > t.Count())
    throw std::runtime_error("Tensor data exceeds shape");
  t.device = std::make_shared<DeviceBuffer>(t.Count() * sizeof(float));
  if (count < t.Count())
    MemsetDevice(t.device->data, 0, t.device->bytes);
  if (count)
    CopyH2D(t.device->data, data, count * sizeof(float));
  return t;
}

namespace {

struct Measurement {
  std::string model;
  cudaEvent_t begin = nullptr, end = nullptr;
  explicit Measurement(std::string name) : model(std::move(name)) {
    CudaCheck(cudaEventCreate(&begin));
    CudaCheck(cudaEventCreate(&end));
  }
  ~Measurement() {
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
  }
};

struct InferenceTiming {
  size_t calls = 0;
  double load_seconds = 0, host_seconds = 0, gpu_seconds = 0;
};

int TensorTypeCode(nn::DType dt, const std::string& label) {
  switch (dt) {
    case nn::DType::F32:
      return 0;
    case nn::DType::I64:
      return 1;
    case nn::DType::I32:
      return 2;
    default:
      throw std::runtime_error("Expected float32/integer model output: " + label);
  }
}

}  // namespace

struct Models::Implementation {
  fs::path root;
  Json manifest;
  cudaStream_t stream = nullptr;
  nn::ActivationArena arena;

  std::optional<nn::models::DadDetector> detector;
  std::optional<nn::models::DeDoDeGDescriptor> descriptor;
  std::optional<nn::models::LoMaMatcher> matcher;
  std::optional<nn::models::MoGeGeometry> geometry;
  std::optional<nn::models::Sam3Grounding> grounding;

  std::map<std::string, std::shared_ptr<DeviceBuffer>> device_outputs;
  std::map<std::string, std::vector<std::shared_ptr<HostBuffer>>> host_outputs;
  std::deque<std::unique_ptr<Measurement>> pending;
  std::map<std::string, InferenceTiming> timings;

  std::shared_ptr<DeviceBuffer> AcquireDeviceOutput(const std::string& key, size_t size) {
    auto& p = device_outputs[key];
    if (!p || p->bytes < size || p.use_count() > 1)
      p = std::make_shared<DeviceBuffer>(size);
    return p;
  }

  std::shared_ptr<HostBuffer> AcquireHostOutput(const std::string& key, size_t size) {
    auto& pool = host_outputs[key];
    for (auto& p : pool)
      if (p.use_count() == 1 && p->bytes >= size)
        return p;
    for (auto& p : pool)
      if (p.use_count() == 1) {
        p = std::make_shared<HostBuffer>(size);
        return p;
      }
    pool.push_back(std::make_shared<HostBuffer>(size));
    return pool.back();
  }

  void EnsureModelLoaded(const std::string& name) {
    const auto is_loaded = [&]() -> bool {
      if (name == "detector")
        return detector.has_value();
      if (name == "descriptor")
        return descriptor.has_value();
      if (name == "matcher")
        return matcher.has_value();
      if (name == "geometry")
        return geometry.has_value();
      if (name == "grounding")
        return grounding.has_value();
      throw std::runtime_error("Unknown model name: " + name);
    };
    if (is_loaded())
      return;

    const auto started = Clock::now();
    const fs::path path = root / "weights" / (name + ".gsw");
    if (!fs::is_regular_file(path))
      throw std::runtime_error("Missing model weights: " + path.u8string());

    const StreamHandle sh = FromCudaStream(stream);
    if (name == "detector")
      detector = nn::models::DadDetector::Load(path, sh);
    else if (name == "descriptor")
      descriptor = nn::models::DeDoDeGDescriptor::Load(path, sh);
    else if (name == "matcher")
      matcher = nn::models::LoMaMatcher::Load(path, sh);
    else if (name == "geometry")
      geometry = nn::models::MoGeGeometry::Load(path, sh);
    else if (name == "grounding")
      grounding = nn::models::Sam3Grounding::Load(path, sh);

    Log("Loaded " + name);
    timings[name].load_seconds += Seconds(started);
  }

  void Collect(bool wait) {
    while (!pending.empty()) {
      const auto& p = *pending.front();
      if (wait)
        CudaCheck(cudaEventSynchronize(p.end));
      else {
        const auto status = cudaEventQuery(p.end);
        if (status == cudaErrorNotReady)
          break;
        CudaCheck(status);
      }
      float milliseconds = 0.0f;
      CudaCheck(cudaEventElapsedTime(&milliseconds, p.begin, p.end));
      timings[p.model].gpu_seconds += milliseconds / 1000.0;
      pending.pop_front();
    }
  }

  ~Implementation() {
    if (stream)
      cudaStreamSynchronize(stream);
    pending.clear();
    device_outputs.clear();
    host_outputs.clear();
    detector.reset();
    descriptor.reset();
    matcher.reset();
    geometry.reset();
    grounding.reset();
    if (stream)
      cudaStreamDestroy(stream);
  }
};

Models::Models(const fs::path& root) : impl_(std::make_unique<Implementation>()) {
  impl_->root = root;
  impl_->manifest = ReadJson(root / "manifest.json");
  if (impl_->manifest.value("runtime", std::string()) != "native_cuda_gsw_v1")
    throw std::runtime_error("Models require native_cuda_gsw_v1 manifest (prepare with run.ps1 prepare-models)");
  CudaCheck(cudaSetDevice(0));
  const auto gpu = GpuInfo();
  if (gpu.at("compute_capability").get<std::array<int, 2>>() < std::array<int, 2>{8, 0})
    throw std::runtime_error("Native CUDA models require a GPU with compute capability >= 8.0");
  CudaCheck(cudaStreamCreate(&impl_->stream));
}

Models::~Models() = default;
const Json& Models::Manifest() const { return impl_->manifest; }

std::array<int, 2> Models::DetectorSize(int width, int height) const {
  const int longest = std::max(width, height);
  const std::array<int, 2> size{int(int64_t(width) * 1536 / longest) / 8 * 8,
                                int(int64_t(height) * 1536 / longest) / 8 * 8};
  const auto& profile = impl_->manifest.at("detector_profile");
  const auto minimum = profile.at("min").get<std::array<int, 2>>();
  const auto maximum = profile.at("max").get<std::array<int, 2>>();
  for (size_t axis = 0; axis < size.size(); ++axis) {
    if (size[axis] < minimum[axis] || size[axis] > maximum[axis]) {
      throw std::runtime_error("Resized detector input is outside the model profile: " +
                               std::to_string(size[0]) + "x" + std::to_string(size[1]));
    }
  }
  return size;
}

StreamHandle Models::Stream() const { return FromCudaStream(impl_->stream); }

Json Models::Profile() {
  impl_->Collect(true);
  Json result = Json::object();
  for (const auto& [name, t] : impl_->timings) {
    result[name] = {{"calls", t.calls},
                    {"load_seconds", t.load_seconds},
                    {"host_seconds", t.host_seconds},
                    {"gpu_seconds", t.gpu_seconds}};
  }
  return result;
}

int Models::MaxBatch(const std::string& name) {
  impl_->EnsureModelLoaded(name);
  if (name == "matcher")
    return impl_->manifest.value("matcher_max_batch", 8);
  if (name == "geometry")
    return impl_->manifest.value("geometry_max_batch", 8);
  return 1;
}

std::vector<Tensor> Models::Predict(const std::string& name, const std::vector<Tensor>& inputs,
                                    bool device_output) {
  const auto started = Clock::now();
  impl_->Collect(impl_->pending.size() >= 32);
  impl_->EnsureModelLoaded(name);
  const auto& spec = impl_->manifest.at("models").at(name);
  if (inputs.size() != spec.at("inputs").size())
    throw std::runtime_error("Wrong inference input count");

  const StreamHandle sh = FromCudaStream(impl_->stream);
  std::vector<Tensor> outputs;

  {
    nn::ArenaScope scope(impl_->arena);
    auto to_nn = [&](const Tensor& t, const std::string& key) -> nn::NnTensor {
      if (t.type != 0)
        throw std::runtime_error("Unsupported non-float32 model input: " + key);
      const size_t expected_bytes = t.Count() * sizeof(float);
      if (t.device) {
        if (t.device->bytes < expected_bytes)
          throw std::runtime_error("Device input buffer smaller than tensor shape: " + key);
        return nn::NnTensor{t.device->data, t.shape, nn::DType::F32};
      }
      if (t.bytes.size() != expected_bytes)
        throw std::runtime_error("Host input byte count differs from shape: " + key);
      nn::NnTensor dst = impl_->arena.Allocate(t.shape, nn::DType::F32);
      if (expected_bytes > 0)
        CopyH2DAsync(dst.data, t.bytes.data(), expected_bytes, sh);
      return dst;
    };

    std::vector<nn::NnTensor> nn_in;
    nn_in.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
      nn_in.push_back(to_nn(inputs[i], spec.at("inputs").at(i).get<std::string>()));

    auto measurement = std::make_unique<Measurement>(name);
    CudaCheck(cudaEventRecord(measurement->begin, impl_->stream));

    std::vector<nn::NnTensor> nn_out;
    if (name == "detector") {
      nn_out.push_back(impl_->detector->Forward(impl_->arena, sh, nn_in[0]));
    } else if (name == "descriptor") {
      nn_out.push_back(impl_->descriptor->Forward(impl_->arena, sh, nn_in[0], nn_in[1]));
    } else if (name == "matcher") {
      nn::NnTensor matches_i32, conf_f32;
      impl_->matcher->Forward(impl_->arena, sh, nn_in[0], nn_in[1], nn_in[2], nn_in[3], &nn_in[4],
                              &nn_in[5], matches_i32, conf_f32);
      nn_out.push_back(matches_i32);
      nn_out.push_back(conf_f32);
    } else if (name == "geometry") {
      const auto geo = impl_->geometry->Forward(impl_->arena, sh, nn_in[0]);
      nn_out = {geo.points, geo.normal, geo.mask, geo.metric_scale};
    } else if (name == "grounding") {
      const auto gnd = impl_->grounding->Forward(impl_->arena, sh, nn_in[0]);
      nn_out = {gnd.scores, gnd.boxes, gnd.masks, gnd.semantic};
    } else {
      throw std::runtime_error("Unsupported model name: " + name);
    }

    CudaCheck(cudaEventRecord(measurement->end, impl_->stream));
    impl_->pending.push_back(std::move(measurement));

    const auto& out_names = spec.at("outputs");
    if (nn_out.size() != out_names.size())
      throw std::runtime_error("Model output count mismatch for " + name);

    outputs.reserve(nn_out.size());
    for (size_t i = 0; i < nn_out.size(); ++i) {
      const std::string label = out_names.at(i).get<std::string>();
      const std::string pool_key = name + ":" + label;
      const nn::NnTensor& src = nn_out[i];

      Tensor t;
      t.shape = src.shape;
      t.type = TensorTypeCode(src.dtype, label);
      const size_t bytes = src.Bytes();
      if (device_output) {
        auto dev = impl_->AcquireDeviceOutput(pool_key, bytes);
        if (bytes > 0)
          CopyD2DAsync(dev->data, src.data, bytes, sh);
        t.device = std::move(dev);
      } else {
        auto host = impl_->AcquireHostOutput(pool_key, bytes);
        if (bytes > 0)
          CopyD2HAsync(host->data, src.data, bytes, sh);
        t.host = std::move(host);
        t.host_bytes = bytes;
      }
      outputs.push_back(std::move(t));
    }

    // Complete host readback before ArenaScope frees output device buffers.
    if (!device_output)
      CudaCheck(cudaStreamSynchronize(impl_->stream));
  }

  auto& timing = impl_->timings[name];
  ++timing.calls;
  timing.host_seconds += Seconds(started);
  return outputs;
}

}  // namespace geosun
