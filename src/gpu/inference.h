#pragma once
#include "core/runtime.h"
#include "gpu/device.h"
#include <array>
#include <memory>
#include <vector>

namespace geosun {
struct Tensor {
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;        // host inputs made by Float
  std::shared_ptr<HostBuffer> host;  // host outputs of Predict, valid for host_bytes
  size_t host_bytes = 0;
  std::shared_ptr<DeviceBuffer> device;
  int type = 0;  // 0=float32, 1=int64, 2=int32

  size_t Count() const;
  const uint8_t* HostData() const {
    return host ? static_cast<const uint8_t*>(host->data) : bytes.data();
  }
  size_t HostSize() const { return host ? host_bytes : bytes.size(); }
  const float* Floats() const;
  int64_t Index(size_t i) const;
  static Tensor Float(std::vector<int64_t> shape, const float* data, size_t count);
  static Tensor Upload(std::vector<int64_t> shape, const float* data, size_t count);
};

class KeypointDetector {
  struct Implementation;
  std::unique_ptr<Implementation> impl_;

 public:
  KeypointDetector();
  ~KeypointDetector();
  KeypointDetector(const KeypointDetector&) = delete;
  KeypointDetector& operator=(const KeypointDetector&) = delete;
  std::vector<std::array<float, 3>> Detect(const Tensor& logits, int width, int height,
                                           size_t maximum, StreamHandle stream = {},
                                           const uint8_t* valid_mask = nullptr);
};

std::vector<std::array<float, 3>> DetectKeypoints(const Tensor& logits, int width, int height,
                                                  size_t maximum, StreamHandle stream = {});

Json ReadModelManifest(const fs::path& root);
fs::path ModelEnginePath(const fs::path& root, const std::string& name);

class Models {
  struct Implementation;
  std::unique_ptr<Implementation> impl_;

 public:
  explicit Models(const fs::path& root);
  ~Models();
  const Json& Manifest() const;
  std::array<int, 2> DetectorSize(int width, int height) const;
  int MaxBatch(const std::string& model);
  std::vector<Tensor> Predict(const std::string& model, const std::vector<Tensor>& inputs,
                              bool device_output = false, ComputeEvent* async_done = nullptr);
  StreamHandle Stream() const;
  Json Profile();
};
}  // namespace geosun
