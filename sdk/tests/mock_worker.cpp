#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "../../src/io/scene_bundle.h"
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

std::string GetEnvStr(const char* name, const std::string& fallback = "") {
  char* raw = nullptr;
  size_t len = 0;
  if (_dupenv_s(&raw, &len, name) == 0 && raw) {
    std::string val(raw);
    std::free(raw);
    return val;
  }
  return fallback;
}

std::string WideToUtf8(const wchar_t* s) {
  if (!s || *s == L'\0')
    return {};
  const int wlen = static_cast<int>(wcslen(s));
  const int len = WideCharToMultiByte(CP_UTF8, 0, s, wlen, nullptr, 0, nullptr, nullptr);
  if (len <= 0)
    return {};
  std::string out(static_cast<size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s, wlen, out.data(), len, nullptr, nullptr);
  return out;
}

std::string PathToUtf8(const fs::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

void AppendJsonLine(const fs::path& path, const Json& j) {
  if (path.empty())
    return;
  if (const auto parent = path.parent_path(); !parent.empty())
    fs::create_directories(parent);
  std::ofstream out(path, std::ios::binary | std::ios::app);
  const std::string line = j.dump() + "\n";
  out.write(line.data(), static_cast<std::streamsize>(line.size()));
  out.flush();
}

void WriteMinimalPly(const fs::path& path, uint64_t vertices) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << vertices << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "end_header\n";
  const float zero[3] = {0.f, 0.f, 0.f};
  for (uint64_t i = 0; i < vertices; ++i)
    out.write(reinterpret_cast<const char*>(zero), sizeof(zero));
}

void WriteMinimalDataset(const fs::path& dir) {
  fs::create_directories(dir / "sparse/0");
  fs::create_directories(dir / "images/L");
  {
    std::ofstream cam(dir / "sparse/0/cameras.bin", std::ios::binary);
    cam << "mock_cameras";
  }
  {
    std::ofstream img(dir / "images/L/0001.jpg", std::ios::binary);
    img << "mock_jpg";
  }
  geosun::SceneBundle b;
  b.geom_point_count = 1000;
  b.registered_images = 1;
  b.selected_images = 1;
  geosun::SceneBundle::ImageRecord rec;
  rec.name = "L/0001.jpg";
  rec.camera_id = 1;
  rec.image_id = 1;
  b.images.push_back(rec);
  geosun::WriteSceneBundle(dir / "scene.dat", b);
}

int RunPreprocessMock(const std::vector<std::wstring>& args) {
  fs::path output_dir, progress_file;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i] == L"--output" && i + 1 < args.size())
      output_dir = fs::path(args[++i]);
    else if (args[i] == L"--progress-file" && i + 1 < args.size())
      progress_file = fs::path(args[++i]);
  }
  const std::string mode = GetEnvStr("GEOSUN_MOCK_PRE_MODE", "ok");
  AppendJsonLine(progress_file, {{"type", "plan"}, {"stage_count", 2}});
  AppendJsonLine(progress_file,
                 {{"type", "stage_start"}, {"stage", "step_1"}, {"stage_index", 1}, {"stage_count", 2}});

  // Exercise bare '\r' progress spam bounding in RunManagedProcess reader thread.
  for (int i = 0; i < 200; ++i)
    std::cout << "Scanning " << i << "% " << std::string(120, '#') << "\r";
  std::cout << "Preprocess line done\n" << std::flush;

  if (mode == "hang") {
    for (int i = 0; i < 300; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return 0;
  }
  if (mode == "hold_lock") {
    std::this_thread::sleep_for(std::chrono::milliseconds(900));
  }
  if (mode == "fail") {
    AppendJsonLine(progress_file,
                   {{"type", "failed"}, {"stage", "step_1"}, {"error", "Mock preprocess failure"}});
    std::cerr << "Mock preprocess failure\n" << std::flush;
    return 1;
  }

  AppendJsonLine(progress_file,
                 {{"type", "stage_done"}, {"stage", "step_1"}, {"stage_index", 1}, {"stage_count", 2}});
  AppendJsonLine(progress_file,
                 {{"type", "stage_start"}, {"stage", "step_2"}, {"stage_index", 2}, {"stage_count", 2}});
  WriteMinimalDataset(output_dir);
  AppendJsonLine(progress_file,
                 {{"type", "stage_done"}, {"stage", "step_2"}, {"stage_index", 2}, {"stage_count", 2}});
  AppendJsonLine(progress_file, {{"type", "completed"}, {"output", PathToUtf8(output_dir)}});
  return 0;
}

int RunTrainerMock(const std::vector<std::wstring>& args) {
  fs::path output_dir, progress_file;
  std::wstring cancel_event_name;
  for (size_t i = 1; i < args.size(); ++i) {
    if (args[i] == L"-o" && i + 1 < args.size())
      output_dir = fs::path(args[++i]);
    else if (args[i] == L"--progress-file" && i + 1 < args.size())
      progress_file = fs::path(args[++i]);
    else if (args[i] == L"--cancel-event" && i + 1 < args.size())
      cancel_event_name = args[++i];
  }
  const std::string mode = GetEnvStr("GEOSUN_MOCK_TRAIN_MODE", "ok");
  const bool with_bg = GetEnvStr("GEOSUN_MOCK_BG", "0") == "1";

  AppendJsonLine(progress_file, {{"type", "stage"},
                                 {"stage", "loading"},
                                 {"current_iteration", 0},
                                 {"total_iterations", 20}});
  AppendJsonLine(progress_file, {{"type", "stage"},
                                 {"stage", "training"},
                                 {"current_iteration", 0},
                                 {"total_iterations", 20}});
  AppendJsonLine(progress_file, {{"type", "progress"},
                                 {"current_iteration", 10},
                                 {"total_iterations", 20}});

  if (mode == "graceful_cancel") {
    HANDLE evt = OpenEventW(SYNCHRONIZE, FALSE, cancel_event_name.c_str());
    if (evt) {
      const DWORD w = WaitForSingleObject(evt, 10000);
      CloseHandle(evt);
      if (w == WAIT_OBJECT_0) {
        AppendJsonLine(progress_file, {{"type", "cancelled"},
                                       {"current_iteration", 10},
                                       {"total_iterations", 20}});
        return 0;
      }
    }
    return 3;
  }

  if (mode == "fail") {
    AppendJsonLine(progress_file, {{"type", "failed"},
                                   {"stage", "training"},
                                   {"error", "Mock trainer failure"}});
    std::cerr << "Mock trainer failure\n" << std::flush;
    return 2;
  }

  AppendJsonLine(progress_file, {{"type", "progress"},
                                 {"current_iteration", 20},
                                 {"total_iterations", 20}});
  AppendJsonLine(progress_file, {{"type", "stage"},
                                 {"stage", "exporting"},
                                 {"current_iteration", 20},
                                 {"total_iterations", 20}});

  const fs::path fg_ply = output_dir / "splats.ply";
  WriteMinimalPly(fg_ply, 12);
  Json files = Json::array();
  files.push_back({{"format", "ply"},
                   {"with_background", false},
                   {"path", PathToUtf8(fg_ply)},
                   {"gaussians", 12}});

  if (mode == "missing_bg") {
    AppendJsonLine(progress_file, {{"type", "completed"},
                                   {"completed_iterations", 20},
                                   {"has_background", true},
                                   {"files", files}});
    return 0;
  }

  if (with_bg) {
    const fs::path bg_ply = output_dir / "splats_with_background.ply";
    WriteMinimalPly(bg_ply, 24);
    files.push_back({{"format", "ply"},
                     {"with_background", true},
                     {"path", PathToUtf8(bg_ply)},
                     {"gaussians", 24}});
  }

  AppendJsonLine(progress_file, {{"type", "completed"},
                                 {"completed_iterations", 20},
                                 {"has_background", with_bg},
                                 {"files", files}});
  return 0;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  std::vector<std::wstring> args;
  args.reserve(static_cast<size_t>(argc));
  for (int i = 0; i < argc; ++i)
    args.emplace_back(argv[i]);
  if (args.size() >= 2 && args[1] == L"run")
    return RunPreprocessMock(args);
  if (args.size() >= 2 && args[1] == L"--headless")
    return RunTrainerMock(args);
  std::cerr << "Unknown mock invocation: "
            << (args.size() >= 2 ? WideToUtf8(args[1].c_str()) : std::string("<none>")) << "\n";
  return 99;
}
