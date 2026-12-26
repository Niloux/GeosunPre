#include "geosun_sdk.hpp"
#include "../../src/io/scene_bundle.h"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace fs = std::filesystem;

namespace {

void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void WriteStubFile(const fs::path& path, const std::string& content = "stub") {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

fs::path CurrentExeDir() {
  std::wstring buf(32768, L'\0');
  const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
  Require(len > 0 && len < buf.size(), "GetModuleFileNameW failed");
  buf.resize(len);
  return fs::path(buf).parent_path();
}

struct ScopedEnvVar {
  std::string name;
  ScopedEnvVar(std::string n, const std::string& v) : name(std::move(n)) {
    _putenv_s(name.c_str(), v.c_str());
  }
  ~ScopedEnvVar() { _putenv_s(name.c_str(), ""); }
};

geosun::sdk::TaskResult WaitForCompletion(geosun::sdk::Client& client, int timeout_ms = 15000) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  geosun::sdk::TaskStatus st;
  while (std::chrono::steady_clock::now() < deadline) {
    Require(client.GetStatus(st) == GEOSUN_OK, "GetStatus failed while waiting");
    if (st.state != GEOSUN_STATE_RUNNING && st.state != GEOSUN_STATE_IDLE)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  geosun::sdk::TaskResult res;
  Require(client.GetResult(res) == GEOSUN_OK, "GetResult failed after wait");
  Require(res.state != GEOSUN_STATE_RUNNING, "Timed out waiting for mock SDK task");
  return res;
}

void RunSdkMockSubprocessTests() {
  const fs::path mock_exe = CurrentExeDir() / "geosun_sdk_mock_worker.exe";
  Require(fs::is_regular_file(mock_exe), "Missing geosun_sdk_mock_worker.exe");

  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp = fs::temp_directory_path() / ("geosun_sdk_e2e_" + std::to_string(tick));
  struct TmpGuard {
    fs::path dir;
    ~TmpGuard() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } tmp_guard{tmp};

  const fs::path runtime = tmp / "runtime";
#ifdef GEOSUN_DELIVERY_MODE
  const fs::path pre_exe = runtime / "preprocess/gs_pre.exe";
  const fs::path trn_exe = runtime / "trainer/bin/gs_train.exe";
#else
  const fs::path pre_exe = runtime / "preprocess/geosunpre.exe";
  const fs::path trn_exe = runtime / "trainer/bin/GeosunSplat.exe";
#endif
  fs::create_directories(pre_exe.parent_path());
  fs::create_directories(trn_exe.parent_path());
  fs::copy_file(mock_exe, pre_exe, fs::copy_options::overwrite_existing);
  fs::copy_file(mock_exe, trn_exe, fs::copy_options::overwrite_existing);

  // Common valid preprocess inputs
  const fs::path imgs = tmp / "imgs";
  fs::create_directories(imgs);
  const fs::path cam_pos = tmp / "cam.txt";
  const fs::path pos = tmp / "pos.txt";
  const fs::path pos_enh = tmp / "enh.txt";
  const fs::path las = tmp / "cloud.las";
  WriteStubFile(cam_pos);
  WriteStubFile(pos);
  WriteStubFile(pos_enh);
  WriteStubFile(las);

  geosun::sdk::PreprocessInput pre_in;
  pre_in.left_camera = {3600, 3600, 0.0024, 2.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  pre_in.right_camera = {3600, 3600, 0.0024, 2.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  pre_in.image_dirs = {imgs};
  pre_in.camera_pos_path = cam_pos;
  pre_in.pos_path = pos;
  pre_in.pos_enh_path = pos_enh;
  pre_in.las_path = las;

  geosun::sdk::Client client;
  Require(geosun::sdk::Client::Create(client, runtime) == GEOSUN_OK,
          "Client::Create with mock runtime failed");

  // 1) Invalid UTF-8 path must be rejected cleanly (SDK-P3-1 MB_ERR_INVALID_CHARS).
  {
    const char bad_utf8[] = {'C', ':', '\\', static_cast<char>(0xFF), static_cast<char>(0xFE), '\0'};
    GeosunSdkConfig bad_rt_cfg{sizeof(GeosunSdkConfig), bad_utf8, 0, 0};
    GeosunSdkInstance* bad_rt_inst = nullptr;
    Require(geosun_sdk_create(&bad_rt_cfg, &bad_rt_inst) == GEOSUN_ERR_INVALID_ARGUMENT &&
                bad_rt_inst == nullptr,
            "Invalid UTF-8 runtime_root_utf8 must fail with GEOSUN_ERR_INVALID_ARGUMENT");

    const std::string rt_utf8 = geosun::sdk::PathToUtf8(runtime);
    GeosunSdkConfig raw_cfg{sizeof(GeosunSdkConfig), rt_utf8.c_str(), 0, 0};
    GeosunSdkInstance* raw_inst = nullptr;
    Require(geosun_sdk_create(&raw_cfg, &raw_inst) == GEOSUN_OK && raw_inst != nullptr,
            "Raw geosun_sdk_create failed");
    Require(geosun_sdk_start_training(raw_inst, bad_utf8, "C:\\out_invalid_utf8", nullptr) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "Invalid UTF-8 path must fail with GEOSUN_ERR_INVALID_ARGUMENT");
    geosun_sdk_destroy(raw_inst);
  }

  // 2) Full StartPreprocess success + pipe '\r' flood + post-SUCCEEDED sync error state reset.
  const fs::path pre_out = tmp / "pre_ok";
  {
    ScopedEnvVar env_pre("GEOSUN_MOCK_PRE_MODE", "ok");
    Require(client.StartPreprocess(pre_in, pre_out) == GEOSUN_OK,
            "Mock StartPreprocess failed to launch");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_SUCCEEDED && res.error_code == GEOSUN_OK,
            "Mock StartPreprocess did not succeed: " + res.error_message);
    Require(fs::is_regular_file(pre_out / "scene.dat"), "Published scene.dat missing");
    Require(!fs::exists(pre_out / ".preprocess.pending"),
            "Stray .preprocess.pending after successful preprocess");

    // SDK-P2-1: subsequent sync validation failure must NOT leave state=SUCCEEDED with error_code!=0.
    Require(client.StartTraining(tmp / "nonexistent_ds", tmp / "bad_out") ==
                GEOSUN_ERR_INVALID_DATASET,
            "Expected sync error after SUCCEEDED");
    geosun::sdk::TaskResult after_sync;
    Require(client.GetResult(after_sync) == GEOSUN_OK, "GetResult after post-SUCCEEDED sync error");
    Require(after_sync.state == GEOSUN_STATE_FAILED &&
                after_sync.error_code == GEOSUN_ERR_INVALID_DATASET &&
                after_sync.dataset_dir.empty(),
            "Post-SUCCEEDED sync error must reset stale SUCCEEDED state and paths");
  }

  // 3) Full StartTraining with foreground + background PLY (has_background == true).
  {
    ScopedEnvVar env_trn("GEOSUN_MOCK_TRAIN_MODE", "ok");
    ScopedEnvVar env_bg("GEOSUN_MOCK_BG", "1");
    const fs::path trn_out = tmp / "trn_ok_bg";
    geosun::sdk::TrainOptions opts{20, 0, GEOSUN_EXPORT_PLY};
    Require(client.StartTraining(pre_out, trn_out, opts) == GEOSUN_OK,
            "Mock StartTraining failed to launch");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_SUCCEEDED && res.error_code == GEOSUN_OK &&
                res.has_background && res.foreground_ply_gaussians == 12 &&
                res.background_ply_gaussians == 24 &&
                fs::is_regular_file(trn_out / "splats.ply") &&
                fs::is_regular_file(trn_out / "splats_with_background.ply") &&
                !fs::exists(trn_out / ".train.pending"),
            "Mock StartTraining with background failed: " + res.error_message);
  }

  // 4) SDK-P2-2: Missing background PLY when has_background=true must fail and clean .train.pending.
  {
    ScopedEnvVar env_trn("GEOSUN_MOCK_TRAIN_MODE", "missing_bg");
    const fs::path trn_out = tmp / "trn_missing_bg";
    geosun::sdk::TrainOptions opts{20, 0, GEOSUN_EXPORT_PLY};
    Require(client.StartTraining(pre_out, trn_out, opts) == GEOSUN_OK,
            "Mock missing_bg StartTraining failed to launch");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_FAILED && res.error_code == GEOSUN_ERR_EXPORT_FAILED &&
                !fs::exists(trn_out / ".train.pending"),
            "Missing background splat must fail with GEOSUN_ERR_EXPORT_FAILED and clean pending");
  }

  // 5) Graceful training cancellation via Win32 named event.
  {
    ScopedEnvVar env_trn("GEOSUN_MOCK_TRAIN_MODE", "graceful_cancel");
    const fs::path trn_out = tmp / "trn_cancel";
    geosun::sdk::TrainOptions opts{20, 0, GEOSUN_EXPORT_PLY};
    Require(client.StartTraining(pre_out, trn_out, opts) == GEOSUN_OK,
            "Mock graceful_cancel StartTraining failed to launch");
    // Wait briefly for training stage then cancel.
    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < wait_deadline) {
      geosun::sdk::TaskStatus st;
      Require(client.GetStatus(st) == GEOSUN_OK, "GetStatus during cancel wait");
      if (st.stage == GEOSUN_STAGE_TRAIN_TRAINING)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    Require(client.Cancel() == GEOSUN_OK, "Cancel failed");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_CANCELLED && res.error_code == GEOSUN_ERR_CANCELLED &&
                !fs::exists(trn_out / ".train.pending"),
            "Graceful training cancel must end in GEOSUN_STATE_CANCELLED and clean pending");
  }

  // 6) Forceful preprocess cancellation via Job Object + pending cleanup.
  {
    ScopedEnvVar env_pre("GEOSUN_MOCK_PRE_MODE", "hang");
    const fs::path pre_cancel = tmp / "pre_cancel";
    Require(client.StartPreprocess(pre_in, pre_cancel) == GEOSUN_OK,
            "Mock hang StartPreprocess failed to launch");
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    Require(client.Cancel() == GEOSUN_OK, "Preprocess Cancel failed");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_CANCELLED && res.error_code == GEOSUN_ERR_CANCELLED &&
                !fs::exists(pre_cancel / ".preprocess.pending"),
            "Forceful preprocess cancel must terminate job and clean .preprocess.pending");
  }

  // 7) Full StartPipeline end-to-end success AND failure rollback of BOTH pending dirs.
  {
    ScopedEnvVar env_pre("GEOSUN_MOCK_PRE_MODE", "ok");
    ScopedEnvVar env_trn("GEOSUN_MOCK_TRAIN_MODE", "ok");
    ScopedEnvVar env_bg("GEOSUN_MOCK_BG", "0");
    const fs::path pipe_ok = tmp / "pipe_ok";
    geosun::sdk::TrainOptions opts{20, 0, GEOSUN_EXPORT_PLY};
    Require(client.StartPipeline(pre_in, pipe_ok, opts) == GEOSUN_OK,
            "Mock StartPipeline failed to launch");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_SUCCEEDED && res.error_code == GEOSUN_OK &&
                fs::is_regular_file(pipe_ok / "dataset/scene.dat") &&
                fs::is_regular_file(pipe_ok / "splats.ply") &&
                !fs::exists(pipe_ok / ".dataset.pending") &&
                !fs::exists(pipe_ok / ".train.pending"),
            "Mock StartPipeline success check failed: " + res.error_message);
  }
  {
    ScopedEnvVar env_pre("GEOSUN_MOCK_PRE_MODE", "ok");
    ScopedEnvVar env_trn("GEOSUN_MOCK_TRAIN_MODE", "fail");
    const fs::path pipe_fail = tmp / "pipe_fail";
    geosun::sdk::TrainOptions opts{20, 0, GEOSUN_EXPORT_PLY};
    Require(client.StartPipeline(pre_in, pipe_fail, opts) == GEOSUN_OK,
            "Mock failing StartPipeline failed to launch");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_FAILED && res.error_code == GEOSUN_ERR_TRAIN_FAILED &&
                !fs::exists(pipe_fail / ".dataset.pending") &&
                !fs::exists(pipe_fail / ".train.pending") &&
                !fs::exists(pipe_fail / "dataset"),
            "Mock failing StartPipeline must clean both .dataset.pending and .train.pending");
  }

  // 8) Concurrent BUSY checks: same instance (before disk checks!) and cross-instance file lock.
  {
    ScopedEnvVar env_pre("GEOSUN_MOCK_PRE_MODE", "hold_lock");
    const fs::path busy_out = tmp / "busy_out";
    Require(client.StartPreprocess(pre_in, busy_out) == GEOSUN_OK,
            "Mock hold_lock StartPreprocess failed to launch");
    // Same instance must immediately return GEOSUN_ERR_BUSY even with bad dataset path (SDK-P2-1).
    Require(client.StartTraining(tmp / "no_such_ds", tmp / "unused_out") == GEOSUN_ERR_BUSY,
            "Running instance must return GEOSUN_ERR_BUSY before input validation");

    // Both regular and delivery modes lock <output>/logs/geosun_sdk.lock.
    geosun::sdk::Client client2;
    Require(geosun::sdk::Client::Create(client2, runtime) == GEOSUN_OK,
            "Second Client::Create failed");
    Require(client2.StartPreprocess(pre_in, busy_out) == GEOSUN_ERR_BUSY,
            "Second instance targeting same output_dir must fail with GEOSUN_ERR_BUSY via lock");
    geosun::sdk::TaskResult lock_res;
    Require(client2.GetResult(lock_res) == GEOSUN_OK &&
                lock_res.error_code == GEOSUN_ERR_BUSY && !lock_res.error_message.empty(),
            "Lock contention must populate GEOSUN_ERR_BUSY and error_message in GetResult");
    const auto res = WaitForCompletion(client);
    Require(res.state == GEOSUN_STATE_SUCCEEDED, "hold_lock preprocess should complete cleanly");
  }
}

int RunSdkTests() {
  Require(geosun_sdk_abi_version() == GEOSUN_SDK_ABI_VERSION, "ABI version mismatch");
  Require(std::string(geosun_sdk_version()) == GEOSUN_SDK_VERSION, "SDK version mismatch");

  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp = fs::temp_directory_path() / ("geosun_sdk_test_" + std::to_string(tick));
  const fs::path runtime = tmp / "runtime";
#ifdef GEOSUN_DELIVERY_MODE
  WriteStubFile(runtime / "preprocess/gs_pre.exe", "stub");
  WriteStubFile(runtime / "trainer/bin/gs_train.exe", "stub");
#else
  WriteStubFile(runtime / "preprocess/geosunpre.exe", "stub");
  WriteStubFile(runtime / "trainer/bin/GeosunSplat.exe", "stub");
#endif

  // Missing runtime should fail cleanly.
  {
    GeosunSdkConfig bad_cfg{sizeof(GeosunSdkConfig), "Z:/nonexistent_geosun_runtime_dir"};
    GeosunSdkInstance* bad_inst = nullptr;
    Require(geosun_sdk_create(&bad_cfg, &bad_inst) == GEOSUN_ERR_NOT_FOUND,
            "Expected GEOSUN_ERR_NOT_FOUND for invalid runtime root");
    Require(bad_inst == nullptr, "Expected null instance on failed create");
  }

  // Bad struct_size should fail cleanly.
  {
    GeosunSdkConfig bad_size{1, nullptr, 0, 0};
    GeosunSdkInstance* bad_inst = nullptr;
    Require(geosun_sdk_create(&bad_size, &bad_inst) == GEOSUN_ERR_INVALID_ARGUMENT,
            "Expected GEOSUN_ERR_INVALID_ARGUMENT for bad struct_size");
  }

  // Backward-compatible legacy 2-field struct_size must succeed.
  {
    GeosunSdkConfig legacy_cfg{};
    legacy_cfg.struct_size = static_cast<uint32_t>(offsetof(GeosunSdkConfig, flags));
    const std::string runtime_utf8 = geosun::sdk::PathToUtf8(runtime);
    legacy_cfg.runtime_root_utf8 = runtime_utf8.c_str();
    GeosunSdkInstance* legacy_inst = nullptr;
    Require(geosun_sdk_create(&legacy_cfg, &legacy_inst) == GEOSUN_OK && legacy_inst != nullptr,
            "Legacy 2-field GeosunSdkConfig struct_size should remain accepted");
    geosun_sdk_destroy(legacy_inst);
  }

  // Explicit GPU flag validation & C++ Client::Create(runtime, gpu_device).
  {
    const std::string runtime_utf8 = geosun::sdk::PathToUtf8(runtime);
    GeosunSdkConfig neg_gpu{sizeof(GeosunSdkConfig), runtime_utf8.c_str(),
                            GEOSUN_SDK_FLAG_EXPLICIT_GPU, -1};
    GeosunSdkInstance* inst = nullptr;
    Require(geosun_sdk_create(&neg_gpu, &inst) == GEOSUN_ERR_INVALID_ARGUMENT && inst == nullptr,
            "Expected GEOSUN_ERR_INVALID_ARGUMENT for negative explicit gpu_device_index");

    GeosunSdkConfig bad_flags{sizeof(GeosunSdkConfig), runtime_utf8.c_str(), 0x80000000u, 0};
    Require(geosun_sdk_create(&bad_flags, &inst) == GEOSUN_ERR_INVALID_ARGUMENT && inst == nullptr,
            "Expected GEOSUN_ERR_INVALID_ARGUMENT for unknown GeosunSdkConfig flags");

    GeosunSdkConfig valid_gpu{sizeof(GeosunSdkConfig), runtime_utf8.c_str(),
                              GEOSUN_SDK_FLAG_EXPLICIT_GPU, 0};
    Require(geosun_sdk_create(&valid_gpu, &inst) == GEOSUN_OK && inst != nullptr,
            "Expected explicit gpu_device_index=0 to succeed in C API");
    geosun_sdk_destroy(inst);

    geosun::sdk::Client gpu_client;
    Require(geosun::sdk::Client::Create(gpu_client, runtime, 0) == GEOSUN_OK && gpu_client.Valid(),
            "Client::Create with explicit gpu_device=0 should succeed");
  }

  geosun::sdk::Client client;
  Require(geosun::sdk::Client::Create(client, runtime) == GEOSUN_OK,
          "Client::Create with stub runtime should succeed");

  // Validate GEOSUN_ERR_INVALID_DATASET for StartTraining on empty/non-bundle folder.
  const fs::path plain_colmap = tmp / "plain_colmap";
  WriteStubFile(plain_colmap / "sparse/0/cameras.bin", "123");
  Require(client.StartTraining(plain_colmap, tmp / "out1") == GEOSUN_ERR_INVALID_DATASET,
          "StartTraining should reject datasets without required metadata");
  {
    geosun::sdk::TaskResult sync_res;
    Require(client.GetResult(sync_res) == GEOSUN_OK, "GetResult after sync error should succeed");
    Require(sync_res.error_code == GEOSUN_ERR_INVALID_DATASET,
            "Synchronous failure should record GEOSUN_ERR_INVALID_DATASET in result");
    Require(!sync_res.error_message.empty(),
            "Synchronous failure should populate error_message in result");
  }

  // Valid dataset stub.
  const fs::path valid_ds = tmp / "valid_ds";
  WriteStubFile(valid_ds / "sparse/0/cameras.bin", "123");
  {
    geosun::SceneBundle bundle;
    bundle.geom_point_count = 100000;
    bundle.registered_images = 1;
    bundle.selected_images = 1;
    geosun::SceneBundle::ImageRecord rec;
    rec.name = "L/0001.JPG";
    rec.camera_id = 1;
    rec.image_id = 1;
    bundle.images.push_back(rec);
    geosun::WriteSceneBundle(valid_ds / "scene.dat", bundle);
  }

  // Overlapping output_dir / dataset_dir rejected (including trailing-slash paths).
  Require(client.StartTraining(valid_ds, valid_ds / "sub") == GEOSUN_ERR_INVALID_ARGUMENT,
          "StartTraining should reject output_dir inside dataset_dir");
  Require(geosun_sdk_start_training(nullptr, nullptr, nullptr, nullptr) == GEOSUN_ERR_INVALID_ARGUMENT,
          "geosun_sdk_start_training should reject null pointers");
  {
    const std::string ds_slash = geosun::sdk::PathToUtf8(valid_ds) + "\\";
    const std::string sub_out = geosun::sdk::PathToUtf8(valid_ds / "sub_slash") + "\\";
    geosun::sdk::Client raw_chk;
    Require(geosun::sdk::Client::Create(raw_chk, runtime) == GEOSUN_OK,
            "Client::Create for trailing-slash check should succeed");
    Require(raw_chk.StartTraining(fs::u8path(ds_slash), fs::u8path(sub_out)) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartTraining should reject output_dir inside trailing-slash dataset_dir");
  }

  // iterations / cap_max > INT32_MAX must fail synchronously without throwing across C ABI.
  {
    geosun::sdk::TrainOptions bad_iters;
    bad_iters.iterations = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1u;
    Require(client.StartTraining(valid_ds, tmp / "out_bad_iter", bad_iters) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartTraining should reject iterations > INT32_MAX");

    geosun::sdk::TrainOptions bad_cap;
    bad_cap.cap_max = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1u;
    Require(client.StartTraining(valid_ds, tmp / "out_bad_cap", bad_cap) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartTraining should reject cap_max > INT32_MAX");
  }

  // Invalid path characters must fail cleanly with error code (no C++ exception crossing extern "C").
  Require(client.StartTraining("C:\\bad<path>?", tmp / "out_bad_path") ==
              GEOSUN_ERR_INVALID_DATASET,
          "StartTraining should handle invalid path characters cleanly");
  Require(client.StartTraining(valid_ds, "C:\\bad<out>?") != GEOSUN_OK,
          "StartTraining should reject invalid output path characters cleanly");

  // Existing output rejected with GEOSUN_ERR_OUTPUT_EXISTS.
  const fs::path existing_out = tmp / "existing_out";
  WriteStubFile(existing_out / "splats.ply", "ply\n");
  Require(client.StartTraining(valid_ds, existing_out) == GEOSUN_ERR_OUTPUT_EXISTS,
          "StartTraining should reject output_dir containing splats.ply");
  {
    geosun::sdk::TaskResult sync_res;
    Require(client.GetResult(sync_res) == GEOSUN_OK, "GetResult after output_exists should succeed");
    Require(sync_res.error_code == GEOSUN_ERR_OUTPUT_EXISTS,
            "GEOSUN_ERR_OUTPUT_EXISTS should be recorded in result");
    Require(!sync_res.error_message.empty(),
            "GEOSUN_ERR_OUTPUT_EXISTS should populate error_message");
  }

  // Overlong UTF-8 output_dir (ASCII and multi-byte Chinese) exceeding 511-byte fixed path budget
  // must be rejected synchronously rather than silently truncating published paths.
  {
    const fs::path long_ascii_out = tmp / std::string(490, 'a');
    Require(client.StartTraining(valid_ds, long_ascii_out) == GEOSUN_ERR_INVALID_ARGUMENT,
            "StartTraining should reject overlong ASCII output_dir");
    geosun::sdk::TaskResult sync_res;
    Require(client.GetResult(sync_res) == GEOSUN_OK, "GetResult after overlong ASCII should succeed");
    Require(sync_res.error_code == GEOSUN_ERR_INVALID_ARGUMENT && !sync_res.error_message.empty(),
            "Overlong ASCII output_dir should record GEOSUN_ERR_INVALID_ARGUMENT and error_message");

    std::string zh_dir;
    for (int i = 0; i < 165; ++i)
      zh_dir += "\xe6\xb5\x8b"; // U+6D4B ('测'), 3 UTF-8 bytes * 165 = 495 bytes
    const fs::path long_zh_out = tmp / geosun::sdk::Utf8ToPath(zh_dir.c_str());
    Require(client.StartTraining(valid_ds, long_zh_out) == GEOSUN_ERR_INVALID_ARGUMENT,
            "StartTraining should reject overlong multi-byte UTF-8 output_dir");
    Require(client.GetResult(sync_res) == GEOSUN_OK, "GetResult after overlong UTF-8 should succeed");
    Require(sync_res.error_code == GEOSUN_ERR_INVALID_ARGUMENT && !sync_res.error_message.empty(),
            "Overlong UTF-8 output_dir should record error_message");
  }

  // Invalid calibration rejected.
  const fs::path imgs = tmp / "imgs";
  fs::create_directories(imgs);
  const fs::path cam_pos = tmp / "cam.txt";
  const fs::path pos = tmp / "pos.txt";
  const fs::path pos_enh = tmp / "enh.txt";
  const fs::path las = tmp / "cloud.las";
  WriteStubFile(cam_pos);
  WriteStubFile(pos);
  WriteStubFile(pos_enh);
  WriteStubFile(las);

  geosun::sdk::PreprocessInput bad_in;
  bad_in.left_camera = {3600, 3600, 0.0024, 2.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  bad_in.right_camera = {0, 3600, 0.0024, 2.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  bad_in.image_dirs = {imgs};
  bad_in.camera_pos_path = cam_pos;
  bad_in.pos_path = pos;
  bad_in.pos_enh_path = pos_enh;
  bad_in.las_path = las;
  Require(client.StartPreprocess(bad_in, tmp / "pre_out") == GEOSUN_ERR_INVALID_ARGUMENT,
          "StartPreprocess should reject invalid right_camera dimensions");

  // Pipeline existing dataset metadata rejected with GEOSUN_ERR_OUTPUT_EXISTS.
  bad_in.right_camera.photo_width = 3600;
  const fs::path existing_pipe = tmp / "existing_pipe";
  WriteStubFile(existing_pipe / "dataset/scene.dat", "stub");
  Require(client.StartPipeline(bad_in, existing_pipe) == GEOSUN_ERR_OUTPUT_EXISTS,
          "StartPipeline should reject output_dir containing existing dataset");

  // SDK-P1-2: Pre-existing empty target subdirectories must be rejected synchronously with
  // GEOSUN_ERR_OUTPUT_EXISTS before running multi-hour work.
  {
    const fs::path empty_ds_pipe = tmp / "empty_ds_pipe";
    fs::create_directories(empty_ds_pipe / "dataset");
    Require(client.StartPipeline(bad_in, empty_ds_pipe) == GEOSUN_ERR_OUTPUT_EXISTS,
            "StartPipeline must reject pre-existing empty dataset/ directory");

    for (const char* sub : {"images", "sparse", ".gs", "masks", "depths", "normals"}) {
      const fs::path pre_dir = tmp / (std::string("empty_pre_") + sub);
      fs::create_directories(pre_dir / sub);
      Require(client.StartPreprocess(bad_in, pre_dir) == GEOSUN_ERR_OUTPUT_EXISTS,
              std::string("StartPreprocess must reject pre-existing empty ") + sub + "/ directory");
    }
  }

  client.Reset();
  std::error_code ec;
  fs::remove_all(tmp, ec);
  return 0;
}

}  // namespace

int main() {
  try {
    const int rc = RunSdkTests();
    std::cout << "[PASS] GeosunSdk_ValidationAndLifecycle\n";
    RunSdkMockSubprocessTests();
    std::cout << "[PASS] GeosunSdk_MockSubprocessEndToEnd\n";
    return rc;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] GeosunSdkTests: " << e.what() << "\n";
    return 1;
  }
}
