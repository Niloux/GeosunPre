#pragma once
#include "gpu/device.h"
#include <cuda_runtime_api.h>

namespace geosun {
void CudaCheck(cudaError_t error);
bool IsFatalCudaError(cudaError_t error) noexcept;

inline cudaStream_t ToCudaStream(StreamHandle stream) {
  return static_cast<cudaStream_t>(stream.native);
}
inline StreamHandle FromCudaStream(cudaStream_t stream) { return {static_cast<void*>(stream)}; }
inline cudaEvent_t ToCudaEvent(const ComputeEvent& event) {
  return static_cast<cudaEvent_t>(event.Native());
}
}  // namespace geosun
