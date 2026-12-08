#include "geosun_sdk.hpp"
#ifdef GEOSUN_DELIVERY_MODE
#include "../../src/io/scene_bundle.h"
#endif

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
  Require(std::string(geosun_sdk_version()) == "1.2.1", "SDK version mismatch");

  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp = fs::temp_directory_path() / ("geosun_sdk_test_" + std::to_string(tick));
  const fs::path runtime = tmp / "runtime";
#ifdef GEOSUN_DELIVERY_MODE
  WriteStubFile(runtime / "preprocess/gs_pre.exe", "stub");
  WriteStubFile(runtime / "trainer/bin/gs_train.exe", "stub");
#else
  WriteStubFile(runtime / "preprocess/geosunpre.exe", "stub");
  WriteStubFile(runtime / "trainer/bin/GeosunSplat.exe", "stub");
  WriteStubFile(runtime / "trainer/config/trainer.json", "{}");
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
    GeosunSdkConfig bad_size{1, nullptr};
    GeosunSdkInstance* bad_inst = nullptr;
    Require(geosun_sdk_create(&bad_size, &bad_inst) == GEOSUN_ERR_INVALID_ARGUMENT,
            "Expected GEOSUN_ERR_INVALID_ARGUMENT for bad struct_size");
  }

  geosun::sdk::Client client;
  Require(geosun::sdk::Client::Create(client, runtime) == GEOSUN_OK,
          "Client::Create with stub runtime should succeed");

  // Validate GEOSUN_ERR_INVALID_DATASET for StartTraining on empty/non-bundle folder.
  const fs::path plain_colmap = tmp / "plain_colmap";
  WriteStubFile(plain_colmap / "sparse/0/cameras.bin", "123");
  Require(client.StartTraining(plain_colmap, tmp / "out1") == GEOSUN_ERR_INVALID_DATASET,
          "StartTraining should reject datasets without required metadata");

  // Valid dataset stub.
  const fs::path valid_ds = tmp / "valid_ds";
  WriteStubFile(valid_ds / "sparse/0/cameras.bin", "123");
#ifdef GEOSUN_DELIVERY_MODE
  {
    geosun::SceneBundle bundle;
    bundle.recommended_iterations = 30000;
    bundle.recommended_max_cap = 2600000;
    bundle.registered_images = 1;
    bundle.selected_images = 1;
    geosun::SceneBundle::ImageRecord rec;
    rec.name = "L/0001.JPG";
    rec.camera_id = 1;
    rec.image_id = 1;
    bundle.images.push_back(rec);
    geosun::WriteSceneBundle(valid_ds / "scene.dat", bundle);
  }
#else
  WriteStubFile(valid_ds / "manifest.json",
                R"({"images":[],"model_files":{},"registration":{"registered_images":1}})");
#endif

  // Overlapping output_dir / dataset_dir rejected.
  Require(client.StartTraining(valid_ds, valid_ds / "sub") == GEOSUN_ERR_INVALID_ARGUMENT,
          "StartTraining should reject output_dir inside dataset_dir");

  // Existing output rejected with GEOSUN_ERR_OUTPUT_EXISTS.
  const fs::path existing_out = tmp / "existing_out";
  WriteStubFile(existing_out / "splats.ply", "ply\n");
  Require(client.StartTraining(valid_ds, existing_out) == GEOSUN_ERR_OUTPUT_EXISTS,
          "StartTraining should reject output_dir containing splats.ply");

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
#ifdef GEOSUN_DELIVERY_MODE
  WriteStubFile(existing_pipe / "dataset/scene.dat", "stub");
#else
  WriteStubFile(existing_pipe / "dataset/manifest.json", "{}");
#endif
  Require(client.StartPipeline(bad_in, existing_pipe) == GEOSUN_ERR_OUTPUT_EXISTS,
          "StartPipeline should reject output_dir containing existing dataset");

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
