#include "core/hardware_profile.h"
#include "gpu/device.h"
#include <algorithm>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <unistd.h>
#endif

namespace geosun {
namespace {

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;
constexpr uint64_t k512MiB = 512ULL * kMiB;
constexpr uint64_t k2GiB = 2ULL * kGiB;
constexpr uint64_t k32GiB = 32ULL * kGiB;

int PopcountMask(uint64_t mask) {
  int count = 0;
  while (mask != 0) {
    mask &= (mask - 1);
    ++count;
  }
  return count;
}

void ProbeCpuTopology(int& logical_cores, int& physical_cores) {
  const unsigned hw = std::thread::hardware_concurrency();
  logical_cores = hw > 0 ? static_cast<int>(hw) : 4;
  physical_cores = std::max(1, logical_cores / 2);

#ifdef _WIN32
  DWORD len = 0;
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len) &&
      GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0) {
    std::vector<uint8_t> buffer(len);
    if (GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &len)) {
      int parsed_log = 0;
      int parsed_phys = 0;
      if (ParseWin32ProcessorCoreBuffer(buffer.data(), len, parsed_log, parsed_phys)) {
        physical_cores = parsed_phys;
        logical_cores = parsed_log;
      }
    }
  }
#else
  const long online = sysconf(_SC_NPROCESSORS_ONLN);
  if (online > 0) {
    logical_cores = static_cast<int>(online);
    physical_cores = std::max(1, logical_cores / 2);
  }
#endif
  logical_cores = std::max(1, logical_cores);
  physical_cores = std::clamp(physical_cores, 1, logical_cores);
}

void ProbeHostMemory(uint64_t& total_bytes, uint64_t& avail_bytes) {
  total_bytes = 0;
  avail_bytes = 0;
#ifdef _WIN32
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
    avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
  }
#else
  const long page_size = sysconf(_SC_PAGESIZE);
  const long phys_pages = sysconf(_SC_PHYS_PAGES);
  const long avail_pages = sysconf(_SC_AVPHYS_PAGES);
  if (page_size > 0 && phys_pages > 0)
    total_bytes = static_cast<uint64_t>(phys_pages) * static_cast<uint64_t>(page_size);
  if (page_size > 0 && avail_pages > 0)
    avail_bytes = static_cast<uint64_t>(avail_pages) * static_cast<uint64_t>(page_size);
#endif
}

HardwareProfile ProbeHardwareProfile() {
  HardwareProfile p;
  ProbeCpuTopology(p.logical_cores, p.physical_cores);
  ProbeHostMemory(p.total_ram_bytes, p.avail_ram_bytes);

  DeviceMemoryInfo mem{};
  if (TryQueryDeviceMemory(mem)) {
    p.gpu_index = ActiveCudaDevice();
    p.gpu_total_vram_bytes = static_cast<uint64_t>(mem.total_bytes);
    p.gpu_free_vram_bytes = static_cast<uint64_t>(mem.free_bytes);
  }
  int sm_count = 0;
  int sm_arch = p.gpu_sm_arch;
  if (TryQueryDeviceComputeInfo(sm_count, sm_arch)) {
    p.gpu_sm_count = sm_count;
    p.gpu_sm_arch = sm_arch;
  }
  return p;
}

std::mutex g_profile_mutex;
HardwareProfile g_active_profile;
bool g_profile_initialized = false;

}  // namespace

int HardwareProfile::AutoWorkers() const { return std::clamp(logical_cores, 4, 64); }

int HardwareProfile::AutoBaWorkers() const { return std::clamp(physical_cores, 4, 32); }

int HardwareProfile::AutoIoWorkers() const { return std::clamp(logical_cores, 4, 48); }

int HardwareProfile::NvJpegStreams() const {
  const double free_gib = static_cast<double>(gpu_free_vram_bytes) / static_cast<double>(kGiB);
  const int by_sm = std::max(0, gpu_sm_count) / 12;
  const int by_vram = static_cast<int>(std::clamp(free_gib / 1.5, 0.0, 1024.0));
  return std::clamp(std::min(by_sm, by_vram), 2, 12);
}

int HardwareProfile::SkyRefineStreams() const {
  const double free_gib = static_cast<double>(gpu_free_vram_bytes) / static_cast<double>(kGiB);
  const int by_sm = std::max(0, gpu_sm_count) / 16;
  const int by_vram = static_cast<int>(std::clamp(free_gib / 2.0, 0.0, 1024.0));
  return std::clamp(std::min(by_sm, by_vram), 2, 10);
}

uint64_t HardwareProfile::HostCacheBudgetBytes() const {
  const uint64_t avail_half = avail_ram_bytes / 2;
  const uint64_t total_sixty = (total_ram_bytes / 5) * 3 + ((total_ram_bytes % 5) * 3) / 5;
  return std::max<uint64_t>(k2GiB, std::min(avail_half, total_sixty));
}

uint64_t HardwareProfile::PinnedBudgetBytes() const {
  if (total_ram_bytes <= k32GiB)
    return k512MiB;
  const uint64_t four_pct = (total_ram_bytes / 100) * 4 + ((total_ram_bytes % 100) * 4) / 100;
  return std::clamp(four_pct, k512MiB, k2GiB);
}

uint64_t HardwareProfile::GpuCacheBudgetBytes(uint64_t reserve_bytes) const {
  if (gpu_free_vram_bytes <= reserve_bytes)
    return 0;
  const uint64_t usable = gpu_free_vram_bytes - reserve_bytes;
  return (usable / 4) * 3 + ((usable % 4) * 3) / 4;
}

Json HardwareProfile::ToJson() const {
  return {
      {"logical_cores", logical_cores},
      {"physical_cores", physical_cores},
      {"total_ram_bytes", total_ram_bytes},
      {"avail_ram_bytes", avail_ram_bytes},
      {"gpu_index", gpu_index},
      {"gpu_sm_count", gpu_sm_count},
      {"gpu_sm_arch", gpu_sm_arch},
      {"gpu_total_vram_bytes", gpu_total_vram_bytes},
      {"gpu_free_vram_bytes", gpu_free_vram_bytes},
      {"auto_workers", AutoWorkers()},
      {"auto_ba_workers", AutoBaWorkers()},
      {"auto_io_workers", AutoIoWorkers()},
      {"nvjpeg_streams", NvJpegStreams()},
      {"sky_refine_streams", SkyRefineStreams()},
      {"host_cache_budget_bytes", HostCacheBudgetBytes()},
      {"pinned_budget_bytes", PinnedBudgetBytes()},
  };
}

HardwareProfile RefreshHardwareProfile() {
  const HardwareProfile probed = ProbeHardwareProfile();
  std::lock_guard<std::mutex> lock(g_profile_mutex);
  g_active_profile = probed;
  g_profile_initialized = true;
  return probed;
}

HardwareProfile ActiveHardwareProfile() {
  {
    std::lock_guard<std::mutex> lock(g_profile_mutex);
    if (g_profile_initialized)
      return g_active_profile;
  }
  const HardwareProfile probed = ProbeHardwareProfile();
  std::lock_guard<std::mutex> lock(g_profile_mutex);
  if (!g_profile_initialized) {
    g_active_profile = probed;
    g_profile_initialized = true;
  }
  return g_active_profile;
}

#ifdef _WIN32
bool ParseWin32ProcessorCoreBuffer(const uint8_t* data, uint32_t len, int& out_logical,
                                   int& out_physical) {
  if (!data || len == 0)
    return false;
  constexpr size_t kHeaderSize = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
  constexpr size_t kGroupMaskOffset = offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
  int phys = 0;
  int log = 0;
  size_t offset = 0;
  while (offset + kHeaderSize <= size_t(len)) {
    const auto* info =
        reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(data + offset);
    if (info->Size < kHeaderSize || offset + size_t(info->Size) > size_t(len))
      break;
    if (info->Relationship == RelationProcessorCore) {
      const size_t min_core_size =
          kHeaderSize + kGroupMaskOffset + size_t(info->Processor.GroupCount) * sizeof(GROUP_AFFINITY);
      if (size_t(info->Size) < min_core_size)
        break;
      ++phys;
      for (WORD g = 0; g < info->Processor.GroupCount; ++g)
        log += PopcountMask(static_cast<uint64_t>(info->Processor.GroupMask[g].Mask));
    }
    offset += size_t(info->Size);
  }
  if (phys <= 0 || log <= 0)
    return false;
  out_physical = phys;
  out_logical = std::max(log, phys);
  return true;
}
#endif

int ResolveWorkers(int configured, const HardwareProfile& profile) {
  if (configured <= 0)
    return profile.AutoWorkers();
  return std::clamp(configured, 1, 128);
}

int ResolveBaWorkers(int configured, const HardwareProfile& profile) {
  if (configured <= 0)
    return profile.AutoBaWorkers();
  return std::clamp(configured, 1, 128);
}

}  // namespace geosun
