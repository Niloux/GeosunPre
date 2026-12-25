#include "sfm/gpu_ba_cuda.h"
#include <cuda_runtime.h>

namespace geosun {
int ActiveCudaDevice();
void EnsureCudaDeviceOnCurrentThread();

bool GpuBaCudaRuntimeReady() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
    return false;
  EnsureCudaDeviceOnCurrentThread();
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, ActiveCudaDevice()) != cudaSuccess)
    return false;
  return prop.major >= 8;
}

}  // namespace geosun
