#include "gpu/inference.h"
#include "gpu/device_cuda.h"
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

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
class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity level, const char* message) noexcept override {
#ifdef GEOSUN_DELIVERY_MODE
    if (level <= Severity::kERROR)
      DeliveryLog(std::string("Runtime error: ") + (message ? message : ""));
#else
    if (level <= Severity::kWARNING)
      std::cerr << "TensorRT: " << message << std::endl;
#endif
  }
};
struct Engine {
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<DeviceBuffer> activation;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::vector<std::vector<int64_t>> activation_shapes;
  bool activation_ready = false;
  std::map<std::string, std::shared_ptr<DeviceBuffer>> buffers;
  // Host copies of the outputs by name. One still held by a caller is not reused, so an output
  // stays valid for as long as its tensor lives.
  std::map<std::string, std::vector<std::shared_ptr<HostBuffer>>> host_outputs;
  std::shared_ptr<HostBuffer> HostOutput(const std::string& name, size_t size) {
    auto& pool = host_outputs[name];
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
  void* Buffer(const std::string& name, size_t size) {
    auto& p = buffers[name];
    if (!p || p->bytes < size || p.use_count() > 1)
      p = std::make_shared<DeviceBuffer>(size);
    return p->data;
  }
};
struct Measurement {
  std::string model;
  cudaEvent_t begin = nullptr, end = nullptr;
  Measurement(std::string name, cudaEvent_t b, cudaEvent_t e)
      : model(std::move(name)), begin(b), end(e) {}
  ~Measurement() {
    if (begin)
      cudaEventDestroy(begin);
    if (end)
      cudaEventDestroy(end);
  }
};
struct InferenceTiming {
  size_t calls = 0;
  double load_seconds = 0, host_seconds = 0, gpu_seconds = 0;
};
}  // namespace
fs::path ModelEnginePath(const fs::path& root, const std::string& name) {
#ifdef GEOSUN_DELIVERY_MODE
  static const std::map<std::string, const char*> kMap = {
      {"detector", "m0.bin"},
      {"descriptor", "m1.bin"},
      {"matcher", "m2.bin"},
      {"grounding", "m3.bin"},
      {"geometry", "m4.bin"},
  };
  const auto it = kMap.find(name);
  if (it != kMap.end())
    return root / "engines" / it->second;
  throw std::runtime_error("Unknown model slot");
#else
  return root / "engines" / (name + ".engine");
#endif
}

Json ReadModelManifest(const fs::path& root) {
#ifdef GEOSUN_DELIVERY_MODE
  const fs::path path = root / "index.dat";
  std::error_code ec;
  if (!fs::is_regular_file(path, ec))
    throw std::runtime_error("Missing model index");
  const uint64_t size = fs::file_size(path, ec);
  if (ec || size < 20 || size > (16ULL << 20))
    throw std::runtime_error("Invalid model index");
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open model index");
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size())))
    throw std::runtime_error("Truncated model index");
  const size_t payload_end = buf.size() - sizeof(uint64_t);
  uint64_t stored_hash = 0;
  std::memcpy(&stored_hash, buf.data() + payload_end, sizeof(uint64_t));
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < payload_end; ++i) {
    h ^= static_cast<uint64_t>(buf[i]);
    h *= 1099511628211ULL;
  }
  if (h != stored_hash)
    throw std::runtime_error("Model index checksum mismatch");
  uint32_t magic = 0, version = 0, json_len = 0;
  std::memcpy(&magic, buf.data(), 4);
  std::memcpy(&version, buf.data() + 4, 4);
  std::memcpy(&json_len, buf.data() + 8, 4);
  if (magic != 0x314D5347u || version != 1u || 12u + size_t(json_len) != payload_end)
    throw std::runtime_error("Corrupt model index");
  static constexpr uint8_t kKey[16] = {
      0x47, 0x91, 0x2c, 0xd4, 0x83, 0x1e, 0xa9, 0x55,
      0x72, 0xf0, 0x3b, 0x68, 0xc6, 0x0a, 0xe2, 0x9d};
  std::string text(json_len, '\0');
  for (uint32_t i = 0; i < json_len; ++i)
    text[i] = static_cast<char>(buf[12u + i] ^ kKey[i % 16u]);
  return Json::parse(text);
#else
  return ReadJson(root / "manifest.json");
#endif
}

struct Models::Implementation {
  fs::path root;
  Json manifest;
  Logger logger;
  DynamicLibrary library;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::map<std::string, Engine> engines;
  cudaStream_t stream = nullptr;
  std::deque<std::unique_ptr<Measurement>> pending;
  std::vector<std::pair<cudaEvent_t, cudaEvent_t>> free_events;
  std::map<std::string, InferenceTiming> timings;
  std::unique_ptr<Measurement> AcquireMeasurement(const std::string& name) {
    if (!free_events.empty()) {
      auto [b, e] = free_events.back();
      free_events.pop_back();
      return std::make_unique<Measurement>(name, b, e);
    }
    cudaEvent_t b = nullptr, e = nullptr;
    CudaCheck(cudaEventCreate(&b));
    try {
      CudaCheck(cudaEventCreate(&e));
      return std::make_unique<Measurement>(name, b, e);
    } catch (...) {
      if (e)
        cudaEventDestroy(e);
      if (b)
        cudaEventDestroy(b);
      throw;
    }
  }
  Engine& EnsureEngine(const std::string& name) {
    EnsureCudaDeviceOnCurrentThread();
    auto found = engines.find(name);
    if (found != engines.end())
      return found->second;
    const auto started = Clock::now();
    const auto path = ModelEnginePath(root, name);
    std::ifstream file(path, std::ios::binary);
    if (!file)
#ifdef GEOSUN_DELIVERY_MODE
      throw std::runtime_error("Missing model engine");
#else
      throw std::runtime_error("Missing model engine: " + path.u8string());
#endif
    std::vector<uint8_t> data(fs::file_size(path));
    if (!file.read(reinterpret_cast<char*>(data.data()), data.size()))
      throw std::runtime_error("Truncated model engine");
    Engine e;
    e.engine.reset(runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!e.engine)
      throw std::runtime_error("Inference engine incompatible with runtime/GPU");
    e.context.reset(e.engine->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if (!e.context)
      throw std::runtime_error("Cannot allocate inference context");
    found = engines.emplace(name, std::move(e)).first;
    Log("Loaded " + name);
    timings[name].load_seconds += Seconds(started);
    return found->second;
  }
  void Collect(bool wait) {
    while (!pending.empty()) {
      auto& p = *pending.front();
      if (wait)
        CudaCheck(cudaEventSynchronize(p.end));
      else {
        const auto status = cudaEventQuery(p.end);
        if (status == cudaErrorNotReady)
          break;
        CudaCheck(status);
      }
      float milliseconds;
      CudaCheck(cudaEventElapsedTime(&milliseconds, p.begin, p.end));
      timings[p.model].gpu_seconds += milliseconds / 1000.;
      free_events.emplace_back(p.begin, p.end);
      p.begin = nullptr;
      p.end = nullptr;
      pending.pop_front();
    }
  }
  ~Implementation() {
    if (stream)
      cudaStreamSynchronize(stream);
    pending.clear();
    for (auto& [b, e] : free_events) {
      cudaEventDestroy(b);
      cudaEventDestroy(e);
    }
    free_events.clear();
    engines.clear();
    runtime.reset();
    if (stream)
      cudaStreamDestroy(stream);
  }
};
Models::Models(const fs::path& root) : impl_(std::make_unique<Implementation>()) {
  impl_->root = root;
  impl_->manifest = ReadModelManifest(root);
#ifndef GEOSUN_DELIVERY_MODE
  if (impl_->manifest.at("tensorrt") != "10.13.3.9")
    throw std::runtime_error("Models require the pinned TensorRT 10.13.3.9 runtime");
#endif
  EnsureCudaDeviceOnCurrentThread();
  const auto gpu = GpuInfo();
  const auto hardware = impl_->manifest.at("hardware_compatibility").get<std::string>();
  if (hardware == "ampere_plus") {
    if (gpu.at("compute_capability").get<std::array<int, 2>>() < std::array<int, 2>{8, 0})
      throw std::runtime_error("Requires an NVIDIA GPU with compute capability >= 8.0");
  }
#ifndef GEOSUN_DELIVERY_MODE
  else if (hardware != "none") {
    throw std::runtime_error("Unknown model hardware compatibility: " + hardware);
  } else if (impl_->manifest.at("gpu") != gpu.at("name")) {
    throw std::runtime_error("Model GPU differs; prepare a new model package for this GPU");
  }
#else
  else {
    throw std::runtime_error("Unsupported model compatibility");
  }
#endif
  EnsureCudaDeviceOnCurrentThread();
  CudaCheck(cudaStreamCreate(&impl_->stream));
  using Create = void* (*)(void*, int32_t);
  const auto library_path =
      PlatformLibraryPath(root / "runtime", "nvinfer_10.dll", "libnvinfer.so.10");
  impl_->library = DynamicLibrary(library_path);
  const auto create = reinterpret_cast<Create>(impl_->library.Symbol("createInferRuntime_INTERNAL"));
  if (!create)
    throw std::runtime_error("Cannot load inference runtime");
  impl_->runtime.reset(
      static_cast<nvinfer1::IRuntime*>(create(&impl_->logger, NV_TENSORRT_VERSION)));
  if (!impl_->runtime)
    throw std::runtime_error("Cannot create inference runtime");
}
Models::~Models() = default;
const Json& Models::Manifest() const { return impl_->manifest; }
std::array<int, 2> Models::DetectorSize(int width, int height) const {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("DetectorSize requires positive image dimensions");
  const int longest = std::max(width, height);
  const std::array<int, 2> size{int(int64_t(width) * 1536 / longest) / 8 * 8,
                                int(int64_t(height) * 1536 / longest) / 8 * 8};
  const auto& profile = impl_->manifest.at("detector_profile");
  const auto minimum = profile.at("min").get<std::array<int, 2>>(),
             maximum = profile.at("max").get<std::array<int, 2>>();
  for (size_t axis = 0; axis < size.size(); ++axis)
    if (size[axis] < minimum[axis] || size[axis] > maximum[axis])
      throw std::runtime_error("Resized detector input is outside the model profile: " +
                               std::to_string(size[0]) + "x" + std::to_string(size[1]));
  return size;
}
StreamHandle Models::Stream() const { return FromCudaStream(impl_->stream); }
Json Models::Profile() {
  EnsureCudaDeviceOnCurrentThread();
  impl_->Collect(true);
  Json result = Json::object();
  for (const auto& [name, t] : impl_->timings)
    result[name] = {{"calls", t.calls},
                    {"load_seconds", t.load_seconds},
                    {"host_seconds", t.host_seconds},
                    {"gpu_seconds", t.gpu_seconds}};
  return result;
}
int Models::MaxBatch(const std::string& name) {
  auto& e = impl_->EnsureEngine(name);
  const auto& spec = impl_->manifest.at("models").at(name);
  const auto key = spec.at("inputs").at(0).get<std::string>();
  const auto dims = e.engine->getTensorShape(key.c_str());
  if (dims.nbDims > 0 && dims.d[0] == -1) {
    const auto max_dims =
        e.engine->getProfileShape(key.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
    return max_dims.nbDims > 0 && max_dims.d[0] > 0 ? int(max_dims.d[0]) : 1;
  }
  return 1;
}
std::vector<Tensor> Models::Predict(const std::string& name, const std::vector<Tensor>& inputs,
                                    bool device_output, ComputeEvent* async_done) {
  EnsureCudaDeviceOnCurrentThread();
  const auto started = Clock::now();
  impl_->Collect(impl_->pending.size() >= 32);
  auto& e = impl_->EnsureEngine(name);
  const auto& spec = impl_->manifest.at("models").at(name);
  if (inputs.size() != spec.at("inputs").size())
    throw std::runtime_error("Wrong inference input count");
  std::vector<std::vector<int64_t>> input_shapes;
  input_shapes.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto key = spec.at("inputs")[i].get<std::string>();
    const auto& t = inputs[i];
    if (t.type != 0 || t.shape.empty() || t.shape.size() > size_t(nvinfer1::Dims::MAX_DIMS))
#ifdef GEOSUN_DELIVERY_MODE
      throw std::runtime_error("Unsupported model input");
#else
      throw std::runtime_error("Unsupported model input rank/type: " + key);
#endif
    nvinfer1::Dims dims{};
    dims.nbDims = int32_t(t.shape.size());
    size_t elem_count = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      if (t.shape[size_t(d)] < 0)
#ifdef GEOSUN_DELIVERY_MODE
        throw std::runtime_error("Unsupported model input");
#else
        throw std::runtime_error("Negative model input dimension: " + key);
#endif
      dims.d[d] = t.shape[size_t(d)];
      const size_t dim_u = size_t(t.shape[size_t(d)]);
      if (dim_u > 0 && elem_count > (std::numeric_limits<size_t>::max() / sizeof(float)) / dim_u)
        throw std::runtime_error("Model input byte size overflow");
      elem_count *= dim_u;
    }
    const size_t needed_bytes = elem_count * sizeof(float);
    if (!e.context->setInputShape(key.c_str(), dims) ||
        e.engine->getTensorDataType(key.c_str()) != nvinfer1::DataType::kFLOAT)
#ifdef GEOSUN_DELIVERY_MODE
      throw std::runtime_error("Unsupported model input");
#else
      throw std::runtime_error("Unsupported model input: " + key);
#endif
    input_shapes.push_back(t.shape);
    void* pointer = nullptr;
    if (t.device) {
      if (t.device->bytes < needed_bytes)
        throw std::runtime_error("Model input device buffer smaller than tensor shape");
      pointer = t.device->data;
    } else {
      const void* host_ptr = t.HostData();
      const size_t host_bytes = t.HostSize();
      if (host_bytes < needed_bytes || (needed_bytes > 0 && !host_ptr))
        throw std::runtime_error("Model input host buffer smaller than tensor shape");
      pointer = e.Buffer(key, needed_bytes);
      if (needed_bytes > 0)
        CudaCheck(cudaMemcpyAsync(pointer, host_ptr, needed_bytes, cudaMemcpyHostToDevice,
                                  impl_->stream));
    }
    if (!e.context->setTensorAddress(key.c_str(), pointer))
      throw std::runtime_error("Cannot bind model input");
  }
  if (!e.activation_ready || e.activation_shapes != input_shapes) {
    CudaCheck(cudaStreamSynchronize(impl_->stream));
    const size_t needed = e.context->updateDeviceMemorySizeForShapes();
    if (needed == 0 && e.engine->getDeviceMemorySizeV2() > 0)
#ifdef GEOSUN_DELIVERY_MODE
      throw std::runtime_error("Cannot compute inference workspace size");
#else
      throw std::runtime_error("Cannot compute inference workspace size: " + name);
#endif
    if (needed > (e.activation ? e.activation->bytes : size_t(0))) {
      e.activation_ready = false;
      e.activation_shapes.clear();
      e.activation.reset();
      e.activation = std::make_unique<DeviceBuffer>(needed);
    }
    e.context->setDeviceMemoryV2(
        e.activation ? e.activation->data : nullptr,
        e.activation ? static_cast<int64_t>(e.activation->bytes) : int64_t(0));
    e.activation_shapes = std::move(input_shapes);
    e.activation_ready = true;
  }
  std::vector<Tensor> outputs;
  for (const auto& key : spec.at("outputs")) {
    const auto label = key.get<std::string>();
    const auto dims = e.context->getTensorShape(label.c_str());
    Tensor t;
    for (int i = 0; i < dims.nbDims; ++i)
      t.shape.push_back(dims.d[i]);
    const auto type = e.engine->getTensorDataType(label.c_str());
    if (type == nvinfer1::DataType::kFLOAT)
      t.type = 0;
    else if (type == nvinfer1::DataType::kINT64)
      t.type = 1;
    else if (type == nvinfer1::DataType::kINT32)
      t.type = 2;
    else
#ifdef GEOSUN_DELIVERY_MODE
      throw std::runtime_error("Unsupported model output type");
#else
      throw std::runtime_error("Expected float32/integer model output: " + label);
#endif
    const size_t bytes = t.Count() * (t.type == 1 ? 8 : 4);
    if (!e.context->setTensorAddress(label.c_str(), e.Buffer(label, bytes)))
      throw std::runtime_error("Cannot bind model output");
    if (device_output)
      t.device = e.buffers.at(label);
    else {
      t.host = e.HostOutput(label, bytes);
      t.host_bytes = bytes;
    }
    outputs.push_back(std::move(t));
  }
  auto measurement = impl_->AcquireMeasurement(name);
  CudaCheck(cudaEventRecord(measurement->begin, impl_->stream));
  if (!e.context->enqueueV3(impl_->stream))
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Model inference failed");
#else
    throw std::runtime_error("TensorRT inference failed: " + name);
#endif
  CudaCheck(cudaEventRecord(measurement->end, impl_->stream));
  impl_->pending.push_back(std::move(measurement));
  if (!device_output) {
    struct StreamSyncOnUnwind {
      cudaStream_t stream = nullptr;
      bool armed = true;
      ~StreamSyncOnUnwind() {
        if (armed)
          (void)cudaStreamSynchronize(stream);
      }
    } d2h_guard{impl_->stream, true};
    for (size_t i = 0; i < outputs.size(); ++i) {
      const auto label = spec.at("outputs")[i].get<std::string>();
      auto& t = outputs[i];
      CudaCheck(cudaMemcpyAsync(t.host->data, e.buffers.at(label)->data, t.host_bytes,
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (async_done) {
      async_done->Record(FromCudaStream(impl_->stream));
      d2h_guard.armed = false;
    } else {
      d2h_guard.armed = false;
      CudaCheck(cudaStreamSynchronize(impl_->stream));
    }
  }
  auto& timing = impl_->timings[name];
  ++timing.calls;
  timing.host_seconds += Seconds(started);
  return outputs;
}
}  // namespace geosun
