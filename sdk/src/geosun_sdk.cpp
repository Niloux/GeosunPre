#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "geosun_sdk.h"
#include "io/scene_bundle.h"
#include "io/trainer_schedule.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

constexpr const char* kSdkVersion = "1.2.1";
std::atomic<uint64_t> g_unique_seq{0};

template <size_t N>
void CopyStringToFixed(char (&dst)[N], std::string_view src) noexcept {
  size_t n = std::min(src.size(), N - 1);
  if (src.size() > n && n > 0 && (static_cast<unsigned char>(src[n]) & 0xC0u) == 0x80u) {
    while (n > 0 && (static_cast<unsigned char>(src[n]) & 0xC0u) == 0x80u)
      --n;
  }
  if (n > 0)
    std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

std::string PathToUtf8(const fs::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

fs::path Utf8ToPath(const char* s) {
  if (!s || *s == '\0')
    return {};
  return fs::u8path(s);
}

std::wstring Utf8ToWide(std::string_view s) {
  if (s.empty())
    return {};
  const int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (len <= 0)
    return {};
  std::wstring out(static_cast<size_t>(len), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), len);
  return out;
}

std::string WideToUtf8(const std::wstring& s) {
  if (s.empty())
    return {};
  const int len = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0,
                                      nullptr, nullptr);
  if (len <= 0)
    return {};
  std::string out(static_cast<size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), len, nullptr,
                      nullptr);
  return out;
}

std::string Timestamp() {
  SYSTEMTIME st{};
  GetLocalTime(&st);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "[%04u-%02u-%02u %02u:%02u:%02u.%03u]",
                static_cast<unsigned>(st.wYear), static_cast<unsigned>(st.wMonth),
                static_cast<unsigned>(st.wDay), static_cast<unsigned>(st.wHour),
                static_cast<unsigned>(st.wMinute), static_cast<unsigned>(st.wSecond),
                static_cast<unsigned>(st.wMilliseconds));
  return std::string(buf);
}

struct UniqueHandle {
  HANDLE h = INVALID_HANDLE_VALUE;
  UniqueHandle() = default;
  explicit UniqueHandle(HANDLE v) : h(v) {}
  UniqueHandle(const UniqueHandle&) = delete;
  UniqueHandle& operator=(const UniqueHandle&) = delete;
  UniqueHandle(UniqueHandle&& o) noexcept : h(o.h) { o.h = INVALID_HANDLE_VALUE; }
  UniqueHandle& operator=(UniqueHandle&& o) noexcept {
    if (this != &o) {
      Close();
      h = o.h;
      o.h = INVALID_HANDLE_VALUE;
    }
    return *this;
  }
  ~UniqueHandle() { Close(); }
  void Close() noexcept {
    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
      CloseHandle(h);
      h = INVALID_HANDLE_VALUE;
    }
  }
  bool Valid() const noexcept { return h != INVALID_HANDLE_VALUE && h != nullptr; }
};

class LogFile {
 public:
  explicit LogFile(const fs::path& path) {
    std::error_code ec;
    if (const auto parent = path.parent_path(); !parent.empty())
      fs::create_directories(parent, ec);
    handle_.h = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  }
  bool Valid() const noexcept { return handle_.Valid(); }
  void WriteLine(const std::string& msg) const {
    if (!handle_.Valid())
      return;
    const std::string line = Timestamp() + " " + msg + "\n";
    DWORD written = 0;
    WriteFile(handle_.h, line.data(), static_cast<DWORD>(line.size()), &written, nullptr);
  }
  void WriteRawLine(const std::string& msg) const { WriteLine(msg); }

 private:
  UniqueHandle handle_;
};

std::wstring QuoteArg(const std::wstring& value) {
  std::wstring quoted = L"\"";
  size_t slashes = 0;
  for (const wchar_t ch : value) {
    if (ch == L'\\') {
      ++slashes;
      continue;
    }
    quoted.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
    quoted += ch;
    slashes = 0;
  }
  quoted.append(2 * slashes, L'\\');
  return quoted + L'"';
}

std::wstring BuildCommandLine(const fs::path& program, const std::vector<std::wstring>& args) {
  std::wstring cmd = QuoteArg(program.native());
  for (const auto& arg : args)
    cmd += L" " + QuoteArg(arg);
  return cmd;
}

bool PathContains(const fs::path& parent, const fs::path& child) {
  auto resolve = [](const fs::path& p) {
    std::error_code ec;
    fs::path r = fs::weakly_canonical(p, ec);
    if (!ec && !r.empty())
      return r;
    ec.clear();
    r = fs::absolute(p, ec);
    return ec ? p.lexically_normal() : r.lexically_normal();
  };
  const fs::path a = resolve(parent);
  const fs::path b = resolve(child);
  if (a.empty() || b.empty())
    return false;
  auto ia = a.begin(), ib = b.begin();
  for (; ia != a.end() && !ia->empty(); ++ia, ++ib) {
    if (ib == b.end())
      return false;
    if (_wcsicmp(ia->c_str(), ib->c_str()) != 0)
      return false;
  }
  return true;
}

fs::path ExistingAncestor(fs::path path) {
  std::error_code ec;
  while (!path.empty() && !fs::exists(path, ec)) {
    const auto parent = path.parent_path();
    if (parent == path)
      break;
    path = parent;
  }
  return path.empty() ? fs::current_path(ec) : path;
}

uint64_t PhotoDirectoryBytes(const fs::path& folder) {
  uint64_t total = 0;
  std::error_code ec;
  fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec);
  const fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code entry_ec;
    if (!it->is_regular_file(entry_ec) || entry_ec)
      continue;
    const auto u8_ext = it->path().extension().u8string();
    std::string ext(reinterpret_cast<const char*>(u8_ext.data()), u8_ext.size());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".jpg" || ext == ".jpeg") {
      const uint64_t sz = it->file_size(entry_ec);
      if (!entry_ec)
        total += sz;
    }
  }
  return total;
}

bool HasEnoughDiskSpace(const fs::path& output_dir, uint64_t required_bytes,
                        std::string& out_error) {
  if (required_bytes == 0)
    return true;
  std::error_code ec;
  const fs::path probe = ExistingAncestor(output_dir);
  const auto info = fs::space(probe, ec);
  if (ec) {
    out_error = "Failed to query disk space for " + PathToUtf8(probe) + ": " + ec.message();
    return false;
  }
  if (static_cast<uint64_t>(info.available) < required_bytes) {
    auto fmt_gib = [](uint64_t b) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(1) << (static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
      return oss.str();
    };
    out_error = "Insufficient free disk space on " + PathToUtf8(probe) + ": " +
                fmt_gib(info.available) + " GiB available, at least " + fmt_gib(required_bytes) +
                " GiB required";
    return false;
  }
  return true;
}

Json ReadJsonFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open JSON file: " + PathToUtf8(path));
  return Json::parse(in);
}

void WriteJsonFile(const fs::path& path, const Json& value) {
  if (const auto parent = path.parent_path(); !parent.empty())
    fs::create_directories(parent);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("Cannot write JSON file: " + PathToUtf8(path));
  const std::string text = value.dump(2) + "\n";
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  if (!out)
    throw std::runtime_error("Failed writing JSON file: " + PathToUtf8(path));
}

std::vector<wchar_t> BuildChildEnvironment(const fs::path& gsplat_log_dir) {
  wchar_t* raw_env = GetEnvironmentStringsW();
  std::vector<std::wstring> entries;
  if (raw_env) {
    for (const wchar_t* p = raw_env; *p != L'\0'; p += wcslen(p) + 1) {
      std::wstring entry(p);
      if (_wcsnicmp(entry.c_str(), L"GSPLAT_LOG_DIR=", 15) == 0)
        continue;
      entries.push_back(std::move(entry));
    }
    FreeEnvironmentStringsW(raw_env);
  }
  if (!gsplat_log_dir.empty())
    entries.push_back(L"GSPLAT_LOG_DIR=" + gsplat_log_dir.native());
  std::sort(entries.begin(), entries.end(), [](const std::wstring& a, const std::wstring& b) {
    const size_t ea = a.find(L'=');
    const size_t eb = b.find(L'=');
    const std::wstring na = (ea == std::wstring::npos) ? a : a.substr(0, ea);
    const std::wstring nb = (eb == std::wstring::npos) ? b : b.substr(0, eb);
    return _wcsicmp(na.c_str(), nb.c_str()) < 0;
  });
  std::vector<wchar_t> block;
  for (const auto& e : entries) {
    block.insert(block.end(), e.begin(), e.end());
    block.push_back(L'\0');
  }
  block.push_back(L'\0');
  return block;
}

std::optional<uint64_t> VerifyPlyFileHeader(const fs::path& path, std::string& out_error) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) {
    out_error = "Missing PLY file: " + PathToUtf8(path);
    return std::nullopt;
  }
  const uint64_t file_size = fs::file_size(path, ec);
  if (ec || file_size == 0) {
    out_error = "Empty PLY file: " + PathToUtf8(path);
    return std::nullopt;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open PLY file: " + PathToUtf8(path);
    return std::nullopt;
  }
  std::string line;
  if (!std::getline(in, line)) {
    out_error = "Invalid PLY header: " + PathToUtf8(path);
    return std::nullopt;
  }
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  if (line != "ply") {
    out_error = "Not a PLY file: " + PathToUtf8(path);
    return std::nullopt;
  }
  std::optional<uint64_t> vertex_count;
  bool found_end_header = false;
  for (int i = 0; i < 256 && std::getline(in, line); ++i) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.rfind("element vertex ", 0) == 0) {
      try {
        vertex_count = std::stoull(line.substr(15));
      } catch (...) {
        out_error = "Invalid PLY vertex count in: " + PathToUtf8(path);
        return std::nullopt;
      }
    } else if (line == "end_header") {
      found_end_header = true;
      break;
    }
  }
  if (!found_end_header || !vertex_count.has_value() || *vertex_count == 0) {
    out_error = "PLY file missing valid vertex count or end_header: " + PathToUtf8(path);
    return std::nullopt;
  }
  return vertex_count;
}

bool ValidateCameraCalib(const GeosunCameraCalibration& c, const char* side,
                         std::string& out_error) {
  if (c.photo_width <= 0 || c.photo_height <= 0) {
    out_error = std::string(side) + " photo_width and photo_height must be positive";
    return false;
  }
  if (!std::isfinite(c.pixel_size) || c.pixel_size <= 0.0 || !std::isfinite(c.focal_length) ||
      c.focal_length <= 0.0) {
    out_error = std::string(side) + " pixel_size and focal_length must be positive finite numbers";
    return false;
  }
  for (const double v : {c.principal_x, c.principal_y, c.k1, c.k2, c.k3, c.p3}) {
    if (!std::isfinite(v)) {
      out_error = std::string(side) + " distortion/principal parameters must be finite";
      return false;
    }
  }
  return true;
}

Json CameraCalibToJson(const GeosunCameraCalibration& c) {
  return {{"photo_width", c.photo_width},
          {"photo_height", c.photo_height},
          {"pixel_size", c.pixel_size},
          {"focal_length", c.focal_length},
          {"principal_x", c.principal_x},
          {"principal_y", c.principal_y},
          {"k1", c.k1},
          {"k2", c.k2},
          {"k3", c.k3},
          {"p3", c.p3}};
}

bool ValidatePreprocessInputPaths(const GeosunPreprocessInput* input, const fs::path& output_dir,
                                  std::vector<fs::path>& out_image_dirs, fs::path& out_cam_pos,
                                  fs::path& out_pos, fs::path& out_pos_enh, fs::path& out_las,
                                  std::string& out_error) {
  if (!input || input->struct_size != sizeof(GeosunPreprocessInput)) {
    out_error = "Invalid GeosunPreprocessInput struct_size";
    return false;
  }
  if (!ValidateCameraCalib(input->left_camera, "left_camera", out_error) ||
      !ValidateCameraCalib(input->right_camera, "right_camera", out_error)) {
    return false;
  }
  if (!input->image_dirs_utf8 || input->image_dir_count == 0) {
    out_error = "At least one image directory is required";
    return false;
  }
  out_image_dirs.clear();
  std::error_code ec;
  auto canonical_or_abs = [](const fs::path& p) {
    std::error_code c_ec;
    fs::path r = fs::weakly_canonical(p, c_ec);
    if (!c_ec && !r.empty())
      return r;
    c_ec.clear();
    r = fs::absolute(p, c_ec);
    return c_ec ? p.lexically_normal() : r.lexically_normal();
  };
  for (uint32_t i = 0; i < input->image_dir_count; ++i) {
    const fs::path dir = Utf8ToPath(input->image_dirs_utf8[i]);
    if (dir.empty() || !fs::is_directory(dir, ec) || ec) {
      out_error = "Missing image directory: " + PathToUtf8(dir);
      return false;
    }
    if (PathContains(output_dir, dir) || PathContains(dir, output_dir)) {
      out_error = "output_dir must not overlap image directory: " + PathToUtf8(dir);
      return false;
    }
    out_image_dirs.push_back(canonical_or_abs(dir));
  }
  auto check_file = [&](const char* raw, const char* name, fs::path& dst) {
    dst = Utf8ToPath(raw);
    std::error_code f_ec;
    if (dst.empty() || !fs::is_regular_file(dst, f_ec) || f_ec) {
      out_error = std::string("Missing ") + name + ": " + PathToUtf8(dst);
      return false;
    }
    dst = canonical_or_abs(dst);
    if (PathContains(output_dir, dst)) {
      out_error = std::string("output_dir must not contain ") + name + ": " + PathToUtf8(dst);
      return false;
    }
    return true;
  };
  return check_file(input->camera_pos_path_utf8, "camera_pos", out_cam_pos) &&
         check_file(input->pos_path_utf8, "pos", out_pos) &&
         check_file(input->pos_enh_path_utf8, "pos_enh", out_pos_enh) &&
         check_file(input->las_path_utf8, "las", out_las);
}

bool ValidateTrainOptions(const GeosunTrainOptions* opt, uint32_t& out_iters, uint32_t& out_cap_max,
                          GeosunExportFormat& out_fmt, std::string& out_error) {
  out_iters = 0;
  out_cap_max = 0;
  out_fmt = GEOSUN_EXPORT_PLY;
  if (!opt)
    return true;
  if (opt->struct_size != sizeof(GeosunTrainOptions)) {
    out_error = "Invalid GeosunTrainOptions struct_size";
    return false;
  }
  if (opt->export_format != GEOSUN_EXPORT_PLY && opt->export_format != GEOSUN_EXPORT_SOG &&
      opt->export_format != GEOSUN_EXPORT_PLY_AND_SOG) {
    out_error = "Invalid export_format";
    return false;
  }
  constexpr uint32_t kMaxSignedInt = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (opt->iterations > kMaxSignedInt || opt->cap_max > kMaxSignedInt) {
    out_error = "iterations and cap_max must fit in signed 32-bit integer";
    return false;
  }
  out_iters = opt->iterations;
  out_cap_max = opt->cap_max;
  out_fmt = static_cast<GeosunExportFormat>(opt->export_format);
  return true;
}

bool HasAnyExistingFile(const fs::path& dir, const std::initializer_list<const char*> names,
                        std::string& found) {
  std::error_code ec;
  for (const char* rel : names) {
    const fs::path p = dir / fs::u8path(rel);
    if (fs::exists(p, ec)) {
      found = PathToUtf8(p);
      return true;
    }
  }
  return false;
}

bool ValidateGeosunPreDataset(const fs::path& dataset_dir, std::string& out_error,
                              uint32_t* out_recommended_iterations = nullptr) {
  std::error_code ec;
  if (dataset_dir.empty() || !fs::is_directory(dataset_dir, ec)) {
    out_error = "Dataset directory does not exist: " + PathToUtf8(dataset_dir);
    return false;
  }
#ifdef GEOSUN_DELIVERY_MODE
  geosun::SceneBundle bundle;
  if (!geosun::TryReadSceneBundle(dataset_dir / "scene.dat", bundle, out_error)) {
    return false;
  }
  if (bundle.images.empty() || bundle.registered_images == 0 || bundle.recommended_iterations == 0) {
    out_error = "Invalid dataset metadata";
    return false;
  }
  if (!fs::is_regular_file(dataset_dir / "sparse/0/cameras.bin", ec)) {
    out_error = "Dataset missing sparse/0/cameras.bin";
    return false;
  }
  if (out_recommended_iterations)
    *out_recommended_iterations = bundle.recommended_iterations;
  return true;
#else
  const fs::path manifest_path = dataset_dir / "manifest.json";
  if (!fs::is_regular_file(manifest_path, ec)) {
    out_error = "Dataset is not a GeosunPre delivery (missing manifest.json): " +
                PathToUtf8(dataset_dir);
    return false;
  }
  try {
    const Json manifest = ReadJsonFile(manifest_path);
    if (!manifest.is_object() || !manifest.contains("images") || !manifest.contains("model_files") ||
        !manifest.contains("registration")) {
      out_error = "Invalid GeosunPre manifest.json in " + PathToUtf8(dataset_dir);
      return false;
    }
  } catch (const std::exception& e) {
    out_error = std::string("Cannot parse dataset manifest.json: ") + e.what();
    return false;
  }
  if (!fs::is_regular_file(dataset_dir / "sparse/0/cameras.bin", ec)) {
    out_error = "Dataset missing sparse/0/cameras.bin: " + PathToUtf8(dataset_dir);
    return false;
  }
  (void)out_recommended_iterations;
  return true;
#endif
}

fs::path ResolveDllDirectory() {
  HMODULE hm = nullptr;
  if (!GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&ResolveDllDirectory), &hm) ||
      !hm) {
    return {};
  }
  std::wstring buf(32768, L'\0');
  const DWORD len = GetModuleFileNameW(hm, buf.data(), static_cast<DWORD>(buf.size()));
  if (!len || len >= buf.size())
    return {};
  buf.resize(len);
  return fs::path(buf).parent_path();
}

struct RuntimePaths {
  fs::path root;
  fs::path geosunpre_exe;
  fs::path trainer_exe;
  fs::path default_trainer_config;
};

bool ResolveRuntimePaths(const fs::path& requested_root, RuntimePaths& out,
                         std::string& out_error) {
  std::vector<fs::path> candidates;
  if (!requested_root.empty()) {
    std::error_code abs_ec;
    const fs::path abs_req = fs::absolute(requested_root, abs_ec);
    candidates.push_back((abs_ec ? requested_root : abs_req).lexically_normal());
  } else {
    const fs::path dll_dir = ResolveDllDirectory();
    if (!dll_dir.empty()) {
      candidates.push_back((dll_dir.parent_path() / "runtime").lexically_normal());
      candidates.push_back((dll_dir / "runtime").lexically_normal());
    }
  }
  std::error_code ec;
  for (const auto& cand : candidates) {
#ifdef GEOSUN_DELIVERY_MODE
    const fs::path pre = cand / "preprocess/gs_pre.exe";
    const fs::path trn = cand / "trainer/bin/gs_train.exe";
    if (fs::is_regular_file(pre, ec) && fs::is_regular_file(trn, ec)) {
      out.root = cand;
      out.geosunpre_exe = pre;
      out.trainer_exe = trn;
      out.default_trainer_config.clear();
      return true;
    }
#else
    const fs::path pre = cand / "preprocess/geosunpre.exe";
    const fs::path trn = cand / "trainer/bin/GeosunSplat.exe";
    if (fs::is_regular_file(pre, ec) && fs::is_regular_file(trn, ec)) {
      out.root = cand;
      out.geosunpre_exe = pre;
      out.trainer_exe = trn;
      out.default_trainer_config = cand / "trainer/config/trainer.json";
      return true;
    }
#endif
  }
#ifdef GEOSUN_DELIVERY_MODE
  out_error = "Cannot locate runtime executables";
#else
  out_error = "Cannot locate runtime/preprocess/geosunpre.exe and "
              "runtime/trainer/bin/GeosunSplat.exe";
#endif
  return false;
}

struct ParsedTrainComplete {
  bool received = false;
  uint32_t completed_iterations = 0;
  bool has_background = false;
  struct FileInfo {
    std::string format;
    bool with_background = false;
    fs::path path;
    uint64_t gaussians = 0;
  };
  std::vector<FileInfo> files;
};

struct ProgressTailReader {
  fs::path path;
  uint64_t offset = 0;
  std::string remainder;

  void Poll(const std::function<void(const Json&)>& on_event) {
    if (path.empty())
      return;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec)
      return;
    const uint64_t size = fs::file_size(path, ec);
    if (ec || size <= offset)
      return;
    std::ifstream in(path, std::ios::binary);
    if (!in)
      return;
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::string chunk(static_cast<size_t>(size - offset), '\0');
    in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const size_t n = static_cast<size_t>(in.gcount());
    offset += n;
    remainder.append(chunk.data(), n);

    size_t pos = 0;
    while (true) {
      const size_t nl = remainder.find('\n', pos);
      if (nl == std::string::npos)
        break;
      std::string line = remainder.substr(pos, nl - pos);
      pos = nl + 1;
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.empty())
        continue;
      try {
        on_event(Json::parse(line));
      } catch (...) {
      }
    }
    if (pos > 0)
      remainder.erase(0, pos);
  }
};

enum class TaskKind { Pipeline, Preprocess, Training };

struct TaskSpec {
  TaskKind kind = TaskKind::Pipeline;
  fs::path output_dir;
  fs::path dataset_dir;  // used when kind == Training
  fs::path log_dir;
  fs::path sdk_log_path;
  fs::path preprocess_log_path;
  fs::path train_log_path;
  // Preprocess inputs
  GeosunCameraCalibration left_camera{};
  GeosunCameraCalibration right_camera{};
  std::vector<fs::path> image_dirs;
  fs::path camera_pos;
  fs::path pos;
  fs::path pos_enh;
  fs::path las;
  // Train options
  uint32_t iterations = 0;
  uint32_t cap_max = 0;
  GeosunExportFormat export_format = GEOSUN_EXPORT_PLY;
  // Lock handle held for task duration
  fs::path lock_path;
  UniqueHandle lock_handle;
};

#ifdef GEOSUN_DELIVERY_MODE
struct ScopedTempDir {
  fs::path path;
  explicit ScopedTempDir(const fs::path& fallback_parent) {
    std::error_code ec;
    fs::path base = fs::temp_directory_path(ec);
    if (ec || base.empty())
      base = fallback_parent;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t seq = g_unique_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tag =
        std::to_string(GetCurrentProcessId()) + "_" + std::to_string(tick) + "_" + std::to_string(seq);
    path = base / ("gs_sdk_" + tag);
    fs::create_directories(path, ec);
    if (ec) {
      path = fallback_parent / (".tmp_" + tag);
      fs::create_directories(path, ec);
    }
  }
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};
#endif

bool MoveFileRetry(const fs::path& src, const fs::path& dst, DWORD& out_err) noexcept {
  out_err = ERROR_SUCCESS;
  for (int attempt = 0; attempt < 50; ++attempt) {
    if (MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING))
      return true;
    out_err = GetLastError();
    if (out_err != ERROR_ACCESS_DENIED && out_err != ERROR_SHARING_VIOLATION &&
        out_err != ERROR_LOCK_VIOLATION) {
      break;
    }
    Sleep(100);
  }
  return false;
}

void CleanupPreprocessScratch(const fs::path& pre_out, bool remove_pre_out) noexcept {
  std::error_code ec;
  fs::path work_dir = pre_out;
  work_dir += ".work";
  fs::path pend_dir = pre_out;
  pend_dir += ".pending";
  fs::remove_all(work_dir, ec);
  fs::remove_all(pend_dir, ec);
  if (remove_pre_out)
    fs::remove_all(pre_out, ec);
}

}  // namespace

struct GeosunSdkInstance {
  RuntimePaths runtime;
  mutable std::mutex mutex;
  GeosunTaskStatus status{};
  GeosunTaskResult result{};
  std::atomic<bool> cancel_requested{false};
  UniqueHandle active_cancel_event;
  std::thread worker;

  ~GeosunSdkInstance() {
    cancel_requested.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (active_cancel_event.Valid())
        SetEvent(active_cancel_event.h);
    }
    if (worker.joinable())
      worker.join();
  }

  void SetStatus(GeosunTaskState state, GeosunTaskStage stage, uint32_t stage_idx,
                 uint32_t stage_cnt, uint32_t cur_iter, uint32_t tot_iter,
                 std::string_view stage_name, std::string_view msg) {
    std::lock_guard<std::mutex> lock(mutex);
    status.state = static_cast<int32_t>(state);
    status.stage = static_cast<int32_t>(stage);
    status.stage_index = stage_idx;
    status.stage_count = stage_cnt;
    status.current_iteration = cur_iter;
    status.total_iterations = tot_iter;
    CopyStringToFixed(status.stage_name, stage_name);
    CopyStringToFixed(status.message, msg);
  }

  struct ProcessResult {
    DWORD exit_code = 1;
    bool cancelled = false;
    std::string last_error;
  };

  ProcessResult RunManagedProcess(const fs::path& exe, const std::vector<std::wstring>& args,
                                  const fs::path& stage_log_path, const fs::path& progress_path,
                                  const fs::path& gsplat_log_dir, HANDLE cancel_event,
                                  bool graceful_cancel, const LogFile& sdk_log,
                                  const std::function<void(const Json&)>& on_event) {
    ProcessResult proc_res;
    LogFile stage_log(stage_log_path);
    std::wstring cmd = BuildCommandLine(exe, args);
#ifdef GEOSUN_DELIVERY_MODE
    sdk_log.WriteLine("Worker process started");
#else
    sdk_log.WriteLine("Launch: " + WideToUtf8(cmd));
#endif

    UniqueHandle job(CreateJobObjectW(nullptr, nullptr));
    if (job.Valid()) {
      JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
      jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
      SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE raw_read = INVALID_HANDLE_VALUE, raw_write = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&raw_read, &raw_write, &sa, 0)) {
      proc_res.last_error = "Cannot create process output pipe";
      return proc_res;
    }
    UniqueHandle read_pipe(raw_read);
    UniqueHandle write_pipe(raw_write);
    SetHandleInformation(read_pipe.h, HANDLE_FLAG_INHERIT, 0);

    std::vector<wchar_t> env_block = BuildChildEnvironment(gsplat_log_dir);
    struct AttrListGuard {
      std::vector<uint8_t> storage;
      LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
      bool initialized = false;
      ~AttrListGuard() {
        if (initialized && list)
          DeleteProcThreadAttributeList(list);
      }
    } attr_guard;

    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    if (attr_size > 0) {
      attr_guard.storage.resize(attr_size);
      attr_guard.list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_guard.storage.data());
      if (!InitializeProcThreadAttributeList(attr_guard.list, 1, 0, &attr_size)) {
        proc_res.last_error = "InitializeProcThreadAttributeList failed (win32=" +
                              std::to_string(GetLastError()) + ")";
        return proc_res;
      }
      attr_guard.initialized = true;
    }

    HANDLE inherit_handles[1] = {write_pipe.h};
    if (attr_guard.initialized &&
        !UpdateProcThreadAttribute(attr_guard.list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherit_handles, sizeof(inherit_handles), nullptr, nullptr)) {
      proc_res.last_error = "UpdateProcThreadAttribute failed (win32=" +
                            std::to_string(GetLastError()) + ")";
      return proc_res;
    }

    STARTUPINFOEXW siex{};
    siex.StartupInfo.cb = attr_guard.initialized ? sizeof(STARTUPINFOEXW) : sizeof(STARTUPINFOW);
    siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    siex.StartupInfo.hStdOutput = write_pipe.h;
    siex.StartupInfo.hStdError = write_pipe.h;
    siex.lpAttributeList = attr_guard.initialized ? attr_guard.list : nullptr;

    const DWORD creation_flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT |
                                 (attr_guard.initialized ? EXTENDED_STARTUPINFO_PRESENT : 0);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, creation_flags,
                        env_block.data(), nullptr, &siex.StartupInfo, &pi)) {
      proc_res.last_error =
          "CreateProcessW failed for " + PathToUtf8(exe) + " (win32=" + std::to_string(GetLastError()) + ")";
      return proc_res;
    }
    UniqueHandle hThread(pi.hThread);
    UniqueHandle hProcess(pi.hProcess);
    write_pipe.Close();
    const bool in_job = job.Valid() && AssignProcessToJobObject(job.h, hProcess.h) != FALSE;
    if (!in_job)
      job.Close();

    std::string last_line;
    std::mutex line_mutex;
    std::thread reader;
    struct ProcessCleanup {
      UniqueHandle& job;
      UniqueHandle& proc;
      bool in_job;
      std::thread& reader;
      bool completed = false;
      ~ProcessCleanup() {
        if (!completed) {
          if (in_job && job.Valid())
            TerminateJobObject(job.h, 1);
          else if (proc.Valid())
            TerminateProcess(proc.h, 1);
          if (proc.Valid())
            WaitForSingleObject(proc.h, 5000);
          proc.Close();
          job.Close();
        }
        if (reader.joinable())
          reader.join();
      }
    } proc_cleanup{job, hProcess, in_job, reader};

    reader = std::thread([&] {
      char buf[4096];
      DWORD n = 0;
      std::string pending;
      while (ReadFile(read_pipe.h, buf, sizeof(buf), &n, nullptr) && n > 0) {
        for (DWORD i = 0; i < n; ++i) {
          const char ch = buf[i];
          if (ch == '\r')
            continue;
          if (ch == '\n') {
            stage_log.WriteRawLine(pending);
            if (!pending.empty()) {
              std::lock_guard<std::mutex> lk(line_mutex);
              last_line = pending;
            }
            pending.clear();
          } else {
            pending.push_back(ch);
          }
        }
      }
      if (!pending.empty()) {
        stage_log.WriteRawLine(pending);
        std::lock_guard<std::mutex> lk(line_mutex);
        last_line = pending;
      }
    });
    ResumeThread(hThread.h);
    hThread.Close();

    ProgressTailReader tail{progress_path};
    bool cancel_sent = false;
    std::chrono::steady_clock::time_point cancel_sent_at{};
    for (;;) {
      const DWORD wait = WaitForSingleObject(hProcess.h, 100);
      tail.Poll(on_event);
      if (wait != WAIT_TIMEOUT)
        break;
      if (cancel_requested.load(std::memory_order_acquire)) {
        proc_res.cancelled = true;
        if (graceful_cancel && cancel_event != nullptr) {
          if (!cancel_sent) {
            sdk_log.WriteLine("Signaling graceful training cancellation");
            SetEvent(cancel_event);
            cancel_sent = true;
            cancel_sent_at = std::chrono::steady_clock::now();
          } else if (std::chrono::steady_clock::now() - cancel_sent_at >
                     std::chrono::seconds(15)) {
            sdk_log.WriteLine("Graceful cancellation timed out; terminating process job");
            if (in_job)
              TerminateJobObject(job.h, 1);
            else
              TerminateProcess(hProcess.h, 1);
            break;
          }
        } else {
          sdk_log.WriteLine("Terminating preprocess job on cancellation");
          if (in_job)
            TerminateJobObject(job.h, 1);
          else
            TerminateProcess(hProcess.h, 1);
          break;
        }
      }
    }

    WaitForSingleObject(hProcess.h, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(hProcess.h, &exit_code);
    proc_res.exit_code = exit_code;
    hProcess.Close();
    job.Close();
    proc_cleanup.completed = true;
    if (reader.joinable())
      reader.join();
    tail.Poll(on_event);
    {
      std::lock_guard<std::mutex> lk(line_mutex);
      if (!last_line.empty())
        proc_res.last_error = last_line;
    }
    sdk_log.WriteLine("Process finished with exit code " + std::to_string(exit_code));
    return proc_res;
  }

  void ExecuteTask(TaskSpec spec) {
    struct LockCleanup {
      UniqueHandle handle;
      fs::path lock_path;
      ~LockCleanup() {
        handle.Close();
#ifdef GEOSUN_DELIVERY_MODE
        if (!lock_path.empty()) {
          std::error_code ec;
          fs::remove(lock_path, ec);
        }
#endif
      }
    } lock_guard{std::move(spec.lock_handle), spec.lock_path};
#ifdef GEOSUN_DELIVERY_MODE
    ScopedTempDir temp_dir(spec.log_dir);
#endif
    LogFile sdk_log(spec.sdk_log_path);
    sdk_log.WriteLine("Task started");

    auto finish_failed = [&](GeosunErrorCode code, GeosunTaskStage stage,
                             const std::string& stage_name, const std::string& msg) {
      sdk_log.WriteLine("Task failed [" + stage_name + "]: " + msg);
      {
        std::lock_guard<std::mutex> lock(mutex);
        active_cancel_event.Close();
        status.state = GEOSUN_STATE_FAILED;
        status.stage = static_cast<int32_t>(stage);
        CopyStringToFixed(status.stage_name, stage_name);
        CopyStringToFixed(status.message, msg);

        result.state = GEOSUN_STATE_FAILED;
        result.error_code = static_cast<int32_t>(code);
        result.failed_stage = static_cast<int32_t>(stage);
        CopyStringToFixed(result.failed_stage_name, stage_name);
        CopyStringToFixed(result.error_message, msg);
      }
    };

    auto finish_cancelled = [&](GeosunTaskStage stage, const std::string& stage_name,
                                const std::string& msg) {
      sdk_log.WriteLine("Task cancelled [" + stage_name + "]: " + msg);
      {
        std::lock_guard<std::mutex> lock(mutex);
        active_cancel_event.Close();
        status.state = GEOSUN_STATE_CANCELLED;
        status.stage = static_cast<int32_t>(stage);
        CopyStringToFixed(status.stage_name, stage_name);
        CopyStringToFixed(status.message, msg);

        result.state = GEOSUN_STATE_CANCELLED;
        result.error_code = GEOSUN_ERR_CANCELLED;
        result.failed_stage = static_cast<int32_t>(stage);
        CopyStringToFixed(result.failed_stage_name, stage_name);
        CopyStringToFixed(result.error_message, msg);
      }
    };

    try {

    // 1. Preprocessing phase (for Preprocess or Pipeline)
    fs::path active_dataset_dir = spec.dataset_dir;
    if (spec.kind == TaskKind::Preprocess || spec.kind == TaskKind::Pipeline) {
      const fs::path pre_final =
          (spec.kind == TaskKind::Pipeline) ? (spec.output_dir / "dataset") : spec.output_dir;
      const fs::path pre_out = (spec.kind == TaskKind::Preprocess)
                                   ? (spec.output_dir / ".preprocess.pending")
                                   : pre_final;
      active_dataset_dir = pre_final;
#ifdef GEOSUN_DELIVERY_MODE
      const fs::path calib_path = temp_dir.path / "calib.json";
      const fs::path pre_progress = temp_dir.path / "p_prog.jsonl";
      const std::string init_stage_name = "step_1";
#else
      const fs::path calib_path = spec.log_dir / "camera_calib.json";
      const fs::path pre_progress = spec.log_dir / "preprocess_progress.jsonl";
      const std::string init_stage_name = "prepare";
#endif
      std::error_code ec;
      fs::remove(pre_progress, ec);
      CleanupPreprocessScratch(pre_out, spec.kind == TaskKind::Preprocess);

      try {
        WriteJsonFile(calib_path, {{"left", CameraCalibToJson(spec.left_camera)},
                                   {"right", CameraCalibToJson(spec.right_camera)}});
      } catch (const std::exception& e) {
        finish_failed(GEOSUN_ERR_IO, GEOSUN_STAGE_PREPROCESS, init_stage_name, e.what());
        return;
      }

      std::vector<std::wstring> args;
      args.push_back(L"run");
      args.push_back(L"--camera-calib");
      args.push_back(calib_path.native());
      for (const auto& dir : spec.image_dirs) {
        args.push_back(L"--images");
        args.push_back(dir.native());
      }
      args.push_back(L"--camera-pos");
      args.push_back(spec.camera_pos.native());
      args.push_back(L"--pos");
      args.push_back(spec.pos.native());
      args.push_back(L"--pos-enh");
      args.push_back(spec.pos_enh.native());
      args.push_back(L"--las");
      args.push_back(spec.las.native());
      args.push_back(L"--output");
      args.push_back(pre_out.native());
      if (fs::is_directory(runtime.root / "preprocess/models", ec)) {
        args.push_back(L"--models");
        args.push_back((runtime.root / "preprocess/models").native());
      }
      args.push_back(L"--progress-file");
      args.push_back(pre_progress.native());

      std::string last_pre_stage = init_stage_name;
      std::string last_pre_err;
      uint32_t stage_idx = 0, stage_cnt = 0;

      const auto pre_res = RunManagedProcess(
          runtime.geosunpre_exe, args, spec.preprocess_log_path, pre_progress, {}, nullptr, false,
          sdk_log, [&](const Json& ev) {
            const std::string type = ev.value("type", "");
            if (type == "plan") {
              stage_cnt = ev.value("stage_count", uint32_t(0));
              SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_PREPROCESS, 0, stage_cnt, 0, 0,
                        init_stage_name, "Planned preprocessing steps");
            } else if (type == "stage_start") {
              last_pre_stage = ev.value("stage", last_pre_stage);
              stage_idx = ev.value("stage_index", stage_idx);
              stage_cnt = ev.value("stage_count", stage_cnt);
              SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_PREPROCESS, stage_idx, stage_cnt, 0, 0,
                        last_pre_stage, "Running " + last_pre_stage);
            } else if (type == "stage_done") {
              last_pre_stage = ev.value("stage", last_pre_stage);
              stage_idx = ev.value("stage_index", stage_idx);
              stage_cnt = ev.value("stage_count", stage_cnt);
              SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_PREPROCESS, stage_idx, stage_cnt, 0, 0,
                        last_pre_stage, "Completed " + last_pre_stage);
            } else if (type == "failed") {
              if (!ev.value("stage", std::string()).empty())
                last_pre_stage = ev.value("stage", last_pre_stage);
              last_pre_err = ev.value("error", std::string());
            }
          });

      if (pre_res.cancelled || cancel_requested.load(std::memory_order_acquire)) {
        CleanupPreprocessScratch(pre_out, spec.kind == TaskKind::Preprocess);
        finish_cancelled(GEOSUN_STAGE_PREPROCESS, last_pre_stage, "Preprocessing cancelled");
        return;
      }
      if (pre_res.exit_code != 0) {
        CleanupPreprocessScratch(pre_out, spec.kind == TaskKind::Preprocess);
#ifdef GEOSUN_DELIVERY_MODE
        const std::string fallback_err =
            "Preprocessing failed (code=" + std::to_string(pre_res.exit_code) + ")";
#else
        const std::string fallback_err =
            "geosunpre exited with code " + std::to_string(pre_res.exit_code);
#endif
        const std::string msg =
            !last_pre_err.empty()
                ? last_pre_err
                : (!pre_res.last_error.empty() ? (fallback_err + " (" + pre_res.last_error + ")")
                                               : fallback_err);
        finish_failed(GEOSUN_ERR_PREPROCESS_FAILED, GEOSUN_STAGE_PREPROCESS, last_pre_stage, msg);
        return;
      }
      std::string ds_err;
      if (!ValidateGeosunPreDataset(pre_out, ds_err)) {
        CleanupPreprocessScratch(pre_out, spec.kind == TaskKind::Preprocess);
        finish_failed(GEOSUN_ERR_PREPROCESS_FAILED, GEOSUN_STAGE_PREPROCESS, "export", ds_err);
        return;
      }
      if (spec.kind == TaskKind::Preprocess) {
        std::vector<fs::path> moved_entries;
        std::error_code iter_ec;
        fs::directory_iterator it(pre_out, iter_ec);
        const fs::directory_iterator end;
        for (; !iter_ec && it != end; it.increment(iter_ec)) {
          const fs::path dst = pre_final / it->path().filename();
          DWORD err = ERROR_SUCCESS;
          if (!MoveFileRetry(it->path(), dst, err)) {
            for (const auto& m : moved_entries)
              fs::remove_all(m, ec);
            CleanupPreprocessScratch(pre_out, true);
            finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_PUBLISH, "publish",
                          "Failed to publish preprocessed dataset entry (win32=" +
                              std::to_string(err) + ")");
            return;
          }
          moved_entries.push_back(dst);
        }
        if (iter_ec || moved_entries.empty()) {
          for (const auto& m : moved_entries)
            fs::remove_all(m, ec);
          CleanupPreprocessScratch(pre_out, true);
          finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_PUBLISH, "publish",
                        iter_ec ? ("Failed to enumerate preprocessed output: " + iter_ec.message())
                                : "Preprocessed output directory was empty");
          return;
        }
        CleanupPreprocessScratch(pre_out, true);
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        CopyStringToFixed(result.dataset_dir, PathToUtf8(pre_final));
      }
      if (spec.kind == TaskKind::Preprocess) {
        std::lock_guard<std::mutex> lock(mutex);
        status.state = GEOSUN_STATE_SUCCEEDED;
        status.stage = GEOSUN_STAGE_PUBLISH;
        CopyStringToFixed(status.stage_name, "completed");
        CopyStringToFixed(status.message, "Preprocessing completed");
        result.state = GEOSUN_STATE_SUCCEEDED;
        result.error_code = GEOSUN_OK;
        sdk_log.WriteLine("Preprocess task succeeded");
        return;
      }
    }

    // 2. Training phase (for Training or Pipeline)
#ifdef GEOSUN_DELIVERY_MODE
    const fs::path train_progress = temp_dir.path / "t_prog.jsonl";
    const fs::path train_pending = spec.output_dir / ".train.pending";
    const fs::path gsplat_log_dir;
    std::error_code ec;
    fs::remove(train_progress, ec);
    fs::remove_all(train_pending, ec);
    fs::create_directories(train_pending, ec);

    uint32_t expected_iters = spec.iterations;
    if (expected_iters == 0) {
      std::string ds_err;
      uint32_t rec_iters = 0;
      if (!ValidateGeosunPreDataset(active_dataset_dir, ds_err, &rec_iters)) {
        fs::remove_all(train_pending, ec);
        finish_failed(GEOSUN_ERR_INVALID_DATASET, GEOSUN_STAGE_TRAIN_LOADING, "loading", ds_err);
        return;
      }
      expected_iters = rec_iters;
    }
#else
    const fs::path effective_cfg_path = spec.log_dir / "effective_trainer.json";
    const fs::path train_progress = spec.log_dir / "train_progress.jsonl";
    const fs::path train_pending = spec.output_dir / ".train.pending";
    const fs::path gsplat_log_dir = spec.log_dir / "runtime";
    std::error_code ec;
    fs::remove(train_progress, ec);
    fs::remove_all(train_pending, ec);
    fs::create_directories(train_pending, ec);
    fs::create_directories(gsplat_log_dir, ec);

    uint32_t expected_iters = 0;
    try {
      const fs::path ds_cfg = active_dataset_dir / "trainer.json";
      const fs::path cfg_src =
          fs::is_regular_file(ds_cfg, ec) ? ds_cfg : runtime.default_trainer_config;
      if (!fs::is_regular_file(cfg_src, ec)) {
        throw std::runtime_error("Missing trainer config: " + PathToUtf8(cfg_src));
      }
      Json cfg = ReadJsonFile(cfg_src);
      if (spec.iterations > 0)
        geosun::ScaleTrainerSchedule(cfg, spec.iterations);
      if (spec.cap_max > 0)
        cfg["optimization"]["max_cap"] = spec.cap_max;
      cfg["optimization"]["headless"] = true;
      expected_iters = cfg.at("optimization").at("iterations").get<uint32_t>();
      WriteJsonFile(effective_cfg_path, cfg);
    } catch (const std::exception& e) {
      fs::remove_all(train_pending, ec);
      finish_failed(GEOSUN_ERR_TRAIN_FAILED, GEOSUN_STAGE_TRAIN_LOADING, "loading", e.what());
      return;
    }
#endif

    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t seq = g_unique_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string event_name = "Local\\geosun_sdk_cancel_" +
                                   std::to_string(GetCurrentProcessId()) + "_" +
                                   std::to_string(tick) + "_" + std::to_string(seq);
    const std::wstring wide_event = Utf8ToWide(event_name);
    UniqueHandle cancel_evt(CreateEventW(nullptr, TRUE, FALSE, wide_event.c_str()));
    if (!cancel_evt.Valid()) {
      fs::remove_all(train_pending, ec);
      finish_failed(GEOSUN_ERR_INTERNAL, GEOSUN_STAGE_TRAIN_LOADING, "loading",
                    "Failed to create Win32 cancel event");
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      HANDLE dup = INVALID_HANDLE_VALUE;
      if (DuplicateHandle(GetCurrentProcess(), cancel_evt.h, GetCurrentProcess(), &dup, 0, FALSE,
                          DUPLICATE_SAME_ACCESS)) {
        active_cancel_event = UniqueHandle(dup);
      } else {
        active_cancel_event.Close();
      }
    }

    if (cancel_requested.load(std::memory_order_acquire)) {
      fs::remove_all(train_pending, ec);
      finish_cancelled(GEOSUN_STAGE_TRAIN_LOADING, "loading", "Training cancelled before launch");
      return;
    }

    const wchar_t* fmt_arg = L"ply";
    if (spec.export_format == GEOSUN_EXPORT_SOG)
      fmt_arg = L"sog";
    else if (spec.export_format == GEOSUN_EXPORT_PLY_AND_SOG)
      fmt_arg = L"ply,sog";

    std::vector<std::wstring> train_args{
        L"--headless",
#ifndef GEOSUN_DELIVERY_MODE
        L"--config",
        effective_cfg_path.native(),
#endif
        L"-d",
        active_dataset_dir.native(),
        L"-o",
        train_pending.native(),
        L"--output-name",
        L"splats",
        L"--export",
        fmt_arg,
        L"--export-background-variants",
        L"--skip-export-on-cancel",
        L"--cancel-event",
        wide_event,
        L"--progress-file",
        train_progress.native(),
    };
#ifdef GEOSUN_DELIVERY_MODE
    if (spec.iterations > 0) {
      train_args.push_back(L"--iter");
      train_args.push_back(std::to_wstring(spec.iterations));
    }
    if (spec.cap_max > 0) {
      train_args.push_back(L"--max-cap");
      train_args.push_back(std::to_wstring(spec.cap_max));
    }
#endif

    GeosunTaskStage last_train_stage = GEOSUN_STAGE_TRAIN_LOADING;
    std::string last_train_stage_name = "loading";
    std::string last_train_err;
    uint32_t cur_iter = 0, tot_iter = expected_iters;
    bool cancelled_event_seen = false;
    ParsedTrainComplete completed_info;

    SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_TRAIN_LOADING, 0, 0, 0, tot_iter, "loading",
              "Loading training dataset");

    const auto train_res = RunManagedProcess(
        runtime.trainer_exe, train_args, spec.train_log_path, train_progress, gsplat_log_dir,
        cancel_evt.h, true, sdk_log, [&](const Json& ev) {
          const std::string type = ev.value("type", "");
          if (type == "stage") {
            const std::string st = ev.value("stage", "");
            last_train_stage_name = st;
            cur_iter = ev.value("current_iteration", cur_iter);
            tot_iter = ev.value("total_iterations", tot_iter);
            if (st == "loading")
              last_train_stage = GEOSUN_STAGE_TRAIN_LOADING;
            else if (st == "training")
              last_train_stage = GEOSUN_STAGE_TRAIN_TRAINING;
            else if (st == "exporting")
              last_train_stage = GEOSUN_STAGE_TRAIN_EXPORTING;
            SetStatus(GEOSUN_STATE_RUNNING, last_train_stage, 0, 0, cur_iter, tot_iter, st,
                      "Stage: " + st);
          } else if (type == "progress") {
            cur_iter = ev.value("current_iteration", cur_iter);
            tot_iter = ev.value("total_iterations", tot_iter);
            last_train_stage = GEOSUN_STAGE_TRAIN_TRAINING;
            last_train_stage_name = "training";
            SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_TRAIN_TRAINING, 0, 0, cur_iter, tot_iter,
                      "training",
                      "Training iteration " + std::to_string(cur_iter) + "/" +
                          std::to_string(tot_iter));
          } else if (type == "cancelled") {
            cancelled_event_seen = true;
            cur_iter = ev.value("current_iteration", cur_iter);
            tot_iter = ev.value("total_iterations", tot_iter);
          } else if (type == "failed") {
            const std::string st = ev.value("stage", "");
            if (!st.empty()) {
              last_train_stage_name = st;
              if (st == "exporting")
                last_train_stage = GEOSUN_STAGE_TRAIN_EXPORTING;
              else if (st == "training")
                last_train_stage = GEOSUN_STAGE_TRAIN_TRAINING;
              else
                last_train_stage = GEOSUN_STAGE_TRAIN_LOADING;
            }
            last_train_err = ev.value("error", std::string());
          } else if (type == "completed") {
            completed_info.received = true;
            completed_info.completed_iterations = ev.value("completed_iterations", uint32_t(0));
            completed_info.has_background = ev.value("has_background", false);
            if (ev.contains("files") && ev.at("files").is_array()) {
              for (const auto& f : ev.at("files")) {
                ParsedTrainComplete::FileInfo info;
                info.format = f.value("format", "");
                info.with_background = f.value("with_background", false);
                info.path = fs::u8path(f.value("path", ""));
                info.gaussians = f.value("gaussians", uint64_t(0));
                completed_info.files.push_back(std::move(info));
              }
            }
          }
        });

    if (train_res.cancelled || cancelled_event_seen ||
        cancel_requested.load(std::memory_order_acquire)) {
      fs::remove_all(train_pending, ec);
      finish_cancelled(last_train_stage, last_train_stage_name, "Training cancelled");
      return;
    }

    if (train_res.exit_code != 0) {
      fs::remove_all(train_pending, ec);
      const GeosunErrorCode err_code = (last_train_stage == GEOSUN_STAGE_TRAIN_EXPORTING)
                                           ? GEOSUN_ERR_EXPORT_FAILED
                                           : GEOSUN_ERR_TRAIN_FAILED;
#ifdef GEOSUN_DELIVERY_MODE
      const std::string fallback_err =
          "Training failed (code=" + std::to_string(train_res.exit_code) + ")";
#else
      const std::string fallback_err =
          "GeosunSplat exited with code " + std::to_string(train_res.exit_code);
#endif
      const std::string msg =
          !last_train_err.empty()
              ? last_train_err
              : (!train_res.last_error.empty() ? (fallback_err + " (" + train_res.last_error + ")")
                                               : fallback_err);
      finish_failed(err_code, last_train_stage, last_train_stage_name, msg);
      return;
    }

    // 3. Verify and atomically publish exported splats
    SetStatus(GEOSUN_STATE_RUNNING, GEOSUN_STAGE_PUBLISH, 0, 0, completed_info.completed_iterations,
              tot_iter, "publish", "Verifying and publishing outputs");
    if (!completed_info.received || completed_info.files.empty()) {
      fs::remove_all(train_pending, ec);
      finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_TRAIN_EXPORTING, "exporting",
                    "Trainer completed without reporting exported splat files");
      return;
    }

    const bool need_ply = (spec.export_format == GEOSUN_EXPORT_PLY ||
                           spec.export_format == GEOSUN_EXPORT_PLY_AND_SOG);
    const bool need_sog = (spec.export_format == GEOSUN_EXPORT_SOG ||
                           spec.export_format == GEOSUN_EXPORT_PLY_AND_SOG);

    bool has_fg_ply = false, has_fg_sog = false;
    struct PendingPublish {
      fs::path src;
      fs::path dst;
      std::string format;
      bool with_background = false;
      uint64_t gaussians = 0;
    };
    std::vector<PendingPublish> publishes;
    for (const auto& f : completed_info.files) {
      if (f.format == "ply") {
        std::string ply_err;
        const auto count = VerifyPlyFileHeader(f.path, ply_err);
        if (!count) {
          fs::remove_all(train_pending, ec);
          finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_TRAIN_EXPORTING, "exporting",
                        ply_err);
          return;
        }
        if (!f.with_background)
          has_fg_ply = true;
        publishes.push_back({f.path, spec.output_dir / f.path.filename(), f.format,
                             f.with_background, *count});
      } else if (f.format == "sog") {
        std::error_code sz_ec;
        const uint64_t sog_bytes = fs::file_size(f.path, sz_ec);
        if (!fs::is_regular_file(f.path, ec) || ec || sz_ec || sog_bytes == 0 || f.gaussians == 0) {
          fs::remove_all(train_pending, ec);
          finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_TRAIN_EXPORTING, "exporting",
                        "Invalid or empty SOG file: " + PathToUtf8(f.path));
          return;
        }
        if (!f.with_background)
          has_fg_sog = true;
        publishes.push_back({f.path, spec.output_dir / f.path.filename(), f.format,
                             f.with_background, f.gaussians});
      }
    }

    if ((need_ply && !has_fg_ply) || (need_sog && !has_fg_sog)) {
      fs::remove_all(train_pending, ec);
      finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_TRAIN_EXPORTING, "exporting",
                    "Missing required foreground splat output file");
      return;
    }

    std::vector<fs::path> moved_dsts;
    for (const auto& p : publishes) {
      DWORD err = ERROR_SUCCESS;
      if (!MoveFileRetry(p.src, p.dst, err)) {
        for (const auto& m : moved_dsts)
          fs::remove(m, ec);
        fs::remove_all(train_pending, ec);
        finish_failed(GEOSUN_ERR_EXPORT_FAILED, GEOSUN_STAGE_PUBLISH, "publish",
                      "Failed to publish " + PathToUtf8(p.dst) + " (win32=" + std::to_string(err) +
                          ")");
        return;
      }
      moved_dsts.push_back(p.dst);
    }
    fs::remove_all(train_pending, ec);

    {
      std::lock_guard<std::mutex> lock(mutex);
      active_cancel_event.Close();
      status.state = GEOSUN_STATE_SUCCEEDED;
      status.stage = GEOSUN_STAGE_PUBLISH;
      status.current_iteration = completed_info.completed_iterations;
      status.total_iterations = tot_iter;
      CopyStringToFixed(status.stage_name, "completed");
      CopyStringToFixed(status.message, "Completed successfully");

      result.state = GEOSUN_STATE_SUCCEEDED;
      result.error_code = GEOSUN_OK;
      result.completed_iterations = completed_info.completed_iterations;
      result.has_background = completed_info.has_background ? 1 : 0;
      for (const auto& p : publishes) {
        if (p.format == "ply" && !p.with_background) {
          CopyStringToFixed(result.foreground_ply_path, PathToUtf8(p.dst));
          result.foreground_ply_gaussians = p.gaussians;
        } else if (p.format == "ply" && p.with_background) {
          CopyStringToFixed(result.background_ply_path, PathToUtf8(p.dst));
          result.background_ply_gaussians = p.gaussians;
        } else if (p.format == "sog" && !p.with_background) {
          CopyStringToFixed(result.foreground_sog_path, PathToUtf8(p.dst));
          result.foreground_sog_gaussians = p.gaussians;
        } else if (p.format == "sog" && p.with_background) {
          CopyStringToFixed(result.background_sog_path, PathToUtf8(p.dst));
          result.background_sog_gaussians = p.gaussians;
        }
      }
    }
    sdk_log.WriteLine("Task completed successfully");
    } catch (const std::exception& e) {
      finish_failed(GEOSUN_ERR_INTERNAL, GEOSUN_STAGE_NONE, "internal", e.what());
    } catch (...) {
      finish_failed(GEOSUN_ERR_INTERNAL, GEOSUN_STAGE_NONE, "internal", "Internal SDK error");
    }
  }
};

namespace {

int32_t LaunchTask(GeosunSdkInstance* instance, TaskSpec spec) {
  std::lock_guard<std::mutex> lock(instance->mutex);
  if (instance->status.state == GEOSUN_STATE_RUNNING)
    return GEOSUN_ERR_BUSY;
  if (instance->worker.joinable())
    instance->worker.join();

  std::error_code ec;
  fs::create_directories(spec.log_dir, ec);
  if (ec)
    return GEOSUN_ERR_IO;

  const fs::path lock_path = spec.log_dir / "geosun_sdk.lock";
  UniqueHandle lock_handle(CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                       OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
  if (!lock_handle.Valid())
    return GEOSUN_ERR_BUSY;
  spec.lock_path = lock_path;
  spec.lock_handle = std::move(lock_handle);

  // Inline InitTaskState under the already-held lock:
  instance->cancel_requested.store(false, std::memory_order_release);
  instance->active_cancel_event.Close();
  instance->status = {};
  instance->status.struct_size = sizeof(GeosunTaskStatus);
  instance->status.state = GEOSUN_STATE_RUNNING;
  instance->status.stage = spec.kind == TaskKind::Training ? GEOSUN_STAGE_TRAIN_LOADING
                                                           : GEOSUN_STAGE_PREPROCESS;
#ifdef GEOSUN_DELIVERY_MODE
  CopyStringToFixed(instance->status.stage_name,
                    spec.kind == TaskKind::Training ? "loading" : "step_1");
#else
  CopyStringToFixed(instance->status.stage_name,
                    spec.kind == TaskKind::Training ? "loading" : "prepare");
#endif
  CopyStringToFixed(instance->status.message, "Starting task");

  instance->result = {};
  instance->result.struct_size = sizeof(GeosunTaskResult);
  instance->result.state = GEOSUN_STATE_RUNNING;
  instance->result.error_code = GEOSUN_OK;
  instance->result.failed_stage = GEOSUN_STAGE_NONE;
  CopyStringToFixed(instance->result.log_dir, PathToUtf8(spec.log_dir));
  CopyStringToFixed(instance->result.sdk_log_path, PathToUtf8(spec.sdk_log_path));
  if (!spec.preprocess_log_path.empty())
    CopyStringToFixed(instance->result.preprocess_log_path, PathToUtf8(spec.preprocess_log_path));
  if (!spec.train_log_path.empty())
    CopyStringToFixed(instance->result.train_log_path, PathToUtf8(spec.train_log_path));
  if (!spec.dataset_dir.empty())
    CopyStringToFixed(instance->result.dataset_dir, PathToUtf8(spec.dataset_dir));

  try {
    instance->worker = std::thread(
        [instance, s = std::move(spec)]() mutable { instance->ExecuteTask(std::move(s)); });
  } catch (...) {
    instance->status.state = GEOSUN_STATE_IDLE;
    instance->status.stage = GEOSUN_STAGE_NONE;
    instance->status.stage_name[0] = '\0';
    instance->status.message[0] = '\0';
    instance->result.state = GEOSUN_STATE_IDLE;
    instance->result.error_code = GEOSUN_OK;
    return GEOSUN_ERR_INTERNAL;
  }
  return GEOSUN_OK;
}

}  // namespace

extern "C" {

GEOSUN_SDK_API uint32_t geosun_sdk_abi_version(void) { return GEOSUN_SDK_ABI_VERSION; }

GEOSUN_SDK_API const char* geosun_sdk_version(void) { return kSdkVersion; }

GEOSUN_SDK_API int32_t geosun_sdk_create(const GeosunSdkConfig* config,
                                         GeosunSdkInstance** out_instance) {
  try {
    if (!out_instance)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    *out_instance = nullptr;
    fs::path requested_root;
    if (config) {
      if (config->struct_size != sizeof(GeosunSdkConfig))
        return GEOSUN_ERR_INVALID_ARGUMENT;
      requested_root = Utf8ToPath(config->runtime_root_utf8);
    }
    RuntimePaths paths;
    std::string err;
    if (!ResolveRuntimePaths(requested_root, paths, err))
      return GEOSUN_ERR_NOT_FOUND;

    auto* inst = new (std::nothrow) GeosunSdkInstance();
    if (!inst)
      return GEOSUN_ERR_INTERNAL;
    inst->runtime = std::move(paths);
    inst->status.struct_size = sizeof(GeosunTaskStatus);
    inst->status.state = GEOSUN_STATE_IDLE;
    inst->result.struct_size = sizeof(GeosunTaskResult);
    inst->result.state = GEOSUN_STATE_IDLE;
    *out_instance = inst;
    return GEOSUN_OK;
  } catch (...) {
    if (out_instance)
      *out_instance = nullptr;
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API void geosun_sdk_destroy(GeosunSdkInstance* instance) {
  try {
    delete instance;
  } catch (...) {
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_start_pipeline(GeosunSdkInstance* instance,
                                                 const GeosunPreprocessInput* input,
                                                 const char* output_dir_utf8,
                                                 const GeosunTrainOptions* train_options) {
  try {
    if (!instance || !output_dir_utf8 || *output_dir_utf8 == '\0')
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::error_code abs_ec;
    const fs::path raw_output = Utf8ToPath(output_dir_utf8);
    const fs::path abs_output = fs::absolute(raw_output, abs_ec);
    if (abs_ec || abs_output.empty())
      return GEOSUN_ERR_INVALID_ARGUMENT;
    const fs::path output_dir = abs_output.lexically_normal();

    std::vector<fs::path> img_dirs;
    fs::path cam_pos, pos, pos_enh, las;
    std::string err;
    if (!ValidatePreprocessInputPaths(input, output_dir, img_dirs, cam_pos, pos, pos_enh, las, err))
      return GEOSUN_ERR_INVALID_ARGUMENT;

    uint32_t iters = 0, cap_max = 0;
    GeosunExportFormat fmt = GEOSUN_EXPORT_PLY;
    if (!ValidateTrainOptions(train_options, iters, cap_max, fmt, err))
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::string existing;
    if (HasAnyExistingFile(output_dir,
#ifdef GEOSUN_DELIVERY_MODE
                           {"dataset/scene.dat", "scene.dat", "splats.ply", "splats.sog",
                            "splats_with_background.ply", "splats_with_background.sog"},
#else
                           {"dataset/manifest.json", "manifest.json", "splats.ply", "splats.sog",
                            "splats_with_background.ply", "splats_with_background.sog"},
#endif
                           existing)) {
      return GEOSUN_ERR_OUTPUT_EXISTS;
    }

    std::error_code ec;
    uint64_t input_bytes = 0;
    if (fs::is_regular_file(las, ec) && !ec) {
      const uint64_t las_sz = fs::file_size(las, ec);
      if (!ec)
        input_bytes += las_sz;
    }
    for (const auto& d : img_dirs)
      input_bytes += PhotoDirectoryBytes(d);
    const uint64_t required = std::max<uint64_t>(8ULL << 30, input_bytes * 3 / 2) + (6ULL << 30);
    if (!HasEnoughDiskSpace(output_dir, required, err))
      return GEOSUN_ERR_INSUFFICIENT_DISK_SPACE;

    TaskSpec spec;
    spec.kind = TaskKind::Pipeline;
    spec.output_dir = output_dir;
    spec.dataset_dir = output_dir / "dataset";
    spec.log_dir = output_dir / "logs";
    spec.sdk_log_path = spec.log_dir / "sdk.log";
    spec.preprocess_log_path = spec.log_dir / "preprocess.log";
    spec.train_log_path = spec.log_dir / "train.log";
    spec.left_camera = input->left_camera;
    spec.right_camera = input->right_camera;
    spec.image_dirs = std::move(img_dirs);
    spec.camera_pos = std::move(cam_pos);
    spec.pos = std::move(pos);
    spec.pos_enh = std::move(pos_enh);
    spec.las = std::move(las);
    spec.iterations = iters;
    spec.cap_max = cap_max;
    spec.export_format = fmt;
    return LaunchTask(instance, std::move(spec));
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_start_preprocess(GeosunSdkInstance* instance,
                                                   const GeosunPreprocessInput* input,
                                                   const char* output_dir_utf8) {
  try {
    if (!instance || !output_dir_utf8 || *output_dir_utf8 == '\0')
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::error_code abs_ec;
    const fs::path raw_output = Utf8ToPath(output_dir_utf8);
    const fs::path abs_output = fs::absolute(raw_output, abs_ec);
    if (abs_ec || abs_output.empty())
      return GEOSUN_ERR_INVALID_ARGUMENT;
    const fs::path output_dir = abs_output.lexically_normal();

    std::vector<fs::path> img_dirs;
    fs::path cam_pos, pos, pos_enh, las;
    std::string err;
    if (!ValidatePreprocessInputPaths(input, output_dir, img_dirs, cam_pos, pos, pos_enh, las, err))
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::string existing;
    if (HasAnyExistingFile(output_dir,
#ifdef GEOSUN_DELIVERY_MODE
                           {"scene.dat", "sparse/0/cameras.bin", "splats.ply", "splats.sog"},
#else
                           {"manifest.json", "sparse/0/cameras.bin", "splats.ply", "splats.sog"},
#endif
                           existing)) {
      return GEOSUN_ERR_OUTPUT_EXISTS;
    }

    std::error_code ec;
    uint64_t input_bytes = 0;
    if (fs::is_regular_file(las, ec) && !ec) {
      const uint64_t las_sz = fs::file_size(las, ec);
      if (!ec)
        input_bytes += las_sz;
    }
    for (const auto& d : img_dirs)
      input_bytes += PhotoDirectoryBytes(d);
    const uint64_t required = std::max<uint64_t>(8ULL << 30, input_bytes * 3 / 2);
    if (!HasEnoughDiskSpace(output_dir, required, err))
      return GEOSUN_ERR_INSUFFICIENT_DISK_SPACE;

    TaskSpec spec;
    spec.kind = TaskKind::Preprocess;
    spec.output_dir = output_dir;
    spec.dataset_dir = output_dir;
    spec.log_dir = output_dir / "logs";
    spec.sdk_log_path = spec.log_dir / "sdk.log";
    spec.preprocess_log_path = spec.log_dir / "preprocess.log";
    spec.left_camera = input->left_camera;
    spec.right_camera = input->right_camera;
    spec.image_dirs = std::move(img_dirs);
    spec.camera_pos = std::move(cam_pos);
    spec.pos = std::move(pos);
    spec.pos_enh = std::move(pos_enh);
    spec.las = std::move(las);
    return LaunchTask(instance, std::move(spec));
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_start_training(GeosunSdkInstance* instance,
                                                 const char* dataset_dir_utf8,
                                                 const char* output_dir_utf8,
                                                 const GeosunTrainOptions* train_options) {
  try {
    if (!instance || !dataset_dir_utf8 || *dataset_dir_utf8 == '\0' || !output_dir_utf8 ||
        *output_dir_utf8 == '\0') {
      return GEOSUN_ERR_INVALID_ARGUMENT;
    }

    std::error_code abs_ec1, abs_ec2;
    const fs::path abs_ds = fs::absolute(Utf8ToPath(dataset_dir_utf8), abs_ec1);
    const fs::path abs_out = fs::absolute(Utf8ToPath(output_dir_utf8), abs_ec2);
    if (abs_ec1 || abs_ec2 || abs_ds.empty() || abs_out.empty())
      return GEOSUN_ERR_INVALID_ARGUMENT;
    const fs::path dataset_dir = abs_ds.lexically_normal();
    const fs::path output_dir = abs_out.lexically_normal();
    if (PathContains(dataset_dir, output_dir) || PathContains(output_dir, dataset_dir))
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::string err;
    if (!ValidateGeosunPreDataset(dataset_dir, err))
      return GEOSUN_ERR_INVALID_DATASET;

    uint32_t iters = 0, cap_max = 0;
    GeosunExportFormat fmt = GEOSUN_EXPORT_PLY;
    if (!ValidateTrainOptions(train_options, iters, cap_max, fmt, err))
      return GEOSUN_ERR_INVALID_ARGUMENT;

    std::string existing;
    if (HasAnyExistingFile(output_dir,
#ifdef GEOSUN_DELIVERY_MODE
                           {"scene.dat", "splats.ply", "splats.sog",
                            "splats_with_background.ply", "splats_with_background.sog"},
#else
                           {"manifest.json", "splats.ply", "splats.sog",
                            "splats_with_background.ply", "splats_with_background.sog"},
#endif
                           existing)) {
      return GEOSUN_ERR_OUTPUT_EXISTS;
    }

    if (!HasEnoughDiskSpace(output_dir, 6ULL << 30, err))
      return GEOSUN_ERR_INSUFFICIENT_DISK_SPACE;

    TaskSpec spec;
    spec.kind = TaskKind::Training;
    spec.output_dir = output_dir;
    spec.dataset_dir = dataset_dir;
    spec.log_dir = output_dir / "logs";
    spec.sdk_log_path = spec.log_dir / "sdk.log";
    spec.train_log_path = spec.log_dir / "train.log";
    spec.iterations = iters;
    spec.cap_max = cap_max;
    spec.export_format = fmt;
    return LaunchTask(instance, std::move(spec));
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_get_status(GeosunSdkInstance* instance,
                                             GeosunTaskStatus* out_status) {
  try {
    if (!instance || !out_status || out_status->struct_size != sizeof(GeosunTaskStatus))
      return GEOSUN_ERR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(instance->mutex);
    *out_status = instance->status;
    return GEOSUN_OK;
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_cancel(GeosunSdkInstance* instance) {
  try {
    if (!instance)
      return GEOSUN_ERR_INVALID_ARGUMENT;
    instance->cancel_requested.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(instance->mutex);
    if (instance->active_cancel_event.Valid())
      SetEvent(instance->active_cancel_event.h);
    return GEOSUN_OK;
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

GEOSUN_SDK_API int32_t geosun_sdk_get_result(GeosunSdkInstance* instance,
                                             GeosunTaskResult* out_result) {
  try {
    if (!instance || !out_result || out_result->struct_size != sizeof(GeosunTaskResult))
      return GEOSUN_ERR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(instance->mutex);
    *out_result = instance->result;
    return GEOSUN_OK;
  } catch (...) {
    return GEOSUN_ERR_INTERNAL;
  }
}

}  // extern "C"
