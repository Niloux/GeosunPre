#pragma once
#include "core/runtime.h"
#include <cstdint>

namespace geosun {

struct HardwareProfile {
  int logical_cores = 4;
  int physical_cores = 4;
  uint64_t total_ram_bytes = 0;
  uint64_t avail_ram_bytes = 0;
  int gpu_index = 0;
  int gpu_sm_count = 0;
  int gpu_sm_arch = 80;
  uint64_t gpu_total_vram_bytes = 0;
  uint64_t gpu_free_vram_bytes = 0;

  int AutoWorkers() const;
  int AutoBaWorkers() const;
  int AutoIoWorkers() const;
  int NvJpegStreams() const;
  int SkyRefineStreams() const;
  uint64_t HostCacheBudgetBytes() const;
  uint64_t PinnedBudgetBytes() const;
  uint64_t GpuCacheBudgetBytes(uint64_t reserve_bytes) const;
  Json ToJson() const;
};

HardwareProfile ActiveHardwareProfile();
HardwareProfile RefreshHardwareProfile();
int ResolveWorkers(int configured, const HardwareProfile& profile);
int ResolveBaWorkers(int configured, const HardwareProfile& profile);
#ifdef _WIN32
bool ParseWin32ProcessorCoreBuffer(const uint8_t* data, uint32_t len, int& out_logical,
                                   int& out_physical);
#endif

}  // namespace geosun
