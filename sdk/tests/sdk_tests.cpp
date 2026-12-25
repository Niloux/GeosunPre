#include "geosun_sdk.hpp"
#include "../../src/io/scene_bundle.h"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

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

  // Mesh entry rejects a missing model, a non-splat PLY and a bad option struct without launching.
  Require(geosun_sdk_start_mesh(nullptr, nullptr, nullptr, nullptr, nullptr) ==
              GEOSUN_ERR_INVALID_ARGUMENT,
          "geosun_sdk_start_mesh should reject null pointers");
  Require(client.StartMesh(tmp / "missing_model.ply", valid_ds, tmp / "mesh_out") ==
              GEOSUN_ERR_NOT_FOUND,
          "StartMesh should reject a missing model file");
  {
    const fs::path plain_ply = tmp / "plain.ply";
    WriteStubFile(plain_ply,
                  "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n"
                  "property float y\nproperty float z\nend_header\n");
    Require(client.StartMesh(plain_ply, valid_ds, tmp / "mesh_out") ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartMesh should reject a point-cloud or mesh PLY as the trained model");
    const fs::path splat_ply = tmp / "splat.ply";
    WriteStubFile(splat_ply,
                  "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n"
                  "property float y\nproperty float z\nproperty float opacity\n"
                  "property float scale_0\nproperty float rot_0\nend_header\n");
    geosun::sdk::MeshOptions bad_opts;
    bad_opts.texture_size = 64;
    Require(client.StartMesh(splat_ply, valid_ds, tmp / "mesh_out", bad_opts) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartMesh should reject an out-of-range texture_size");
  }

  // Pipeline with mesh shares the pipeline validation and rejects a bad mesh option struct.
  {
    geosun::sdk::MeshOptions bad_mesh;
    bad_mesh.lod_levels = 9;
    Require(client.StartPipelineWithMesh(bad_in, tmp / "pipe_mesh_out", std::nullopt, bad_mesh) ==
                GEOSUN_ERR_INVALID_ARGUMENT,
            "StartPipelineWithMesh should reject an out-of-range lod_levels");
    Require(client.StartPipelineWithMesh(bad_in, existing_pipe, std::nullopt, std::nullopt) ==
                GEOSUN_ERR_OUTPUT_EXISTS,
            "StartPipelineWithMesh should reject output_dir containing existing dataset");
    const fs::path existing_osgb = tmp / "existing_osgb";
    WriteStubFile(existing_osgb / "osgb/Model.osgb", "stub");
    Require(client.StartPipelineWithMesh(bad_in, existing_osgb, std::nullopt, std::nullopt) ==
                GEOSUN_ERR_OUTPUT_EXISTS,
            "StartPipelineWithMesh should reject an output_dir that already holds an OSGB model");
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
    return rc;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] GeosunSdk_ValidationAndLifecycle: " << e.what() << "\n";
    return 1;
  }
}
