#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "geosun_sdk.hpp"

#include <chrono>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
std::string WideToUtf8(const wchar_t* s) {
  if (!s || *s == L'\0')
    return {};
  const int len = WideCharToMultiByte(CP_UTF8, 0, s, -1, nullptr, 0, nullptr, nullptr);
  if (len <= 1)
    return {};
  std::string out(static_cast<size_t>(len - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, s, -1, out.data(), len, nullptr, nullptr);
  return out;
}
#endif

std::string ReadTextFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open file: " + geosun::sdk::PathToUtf8(path));
  std::ostringstream oss;
  oss << in.rdbuf();
  return oss.str();
}

double ExtractNumberAfterKey(const std::string& scope, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const size_t kpos = scope.find(needle);
  if (kpos == std::string::npos)
    throw std::runtime_error("Missing key in .pro: " + key);
  const size_t colon = scope.find(':', kpos + needle.size());
  if (colon == std::string::npos)
    throw std::runtime_error("Malformed key in .pro: " + key);
  const char* start = scope.c_str() + colon + 1;
  char* end = nullptr;
  const double val = std::strtod(start, &end);
  if (end == start)
    throw std::runtime_error("Non-numeric value for key in .pro: " + key);
  return val;
}

std::string FindDeviceObjectInPro(const std::string& text, const std::string& device_id) {
  const size_t cam_dev = text.find("\"cameraDevices\"");
  const size_t dev_arr = text.find("\"devices\"", cam_dev == std::string::npos ? 0 : cam_dev);
  const size_t bracket = text.find('[', dev_arr == std::string::npos ? 0 : dev_arr);
  if (bracket == std::string::npos)
    throw std::runtime_error("Missing cameraDevices.devices in .pro");

  const std::string tag = "\"" + device_id + "\"";
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  size_t obj_start = std::string::npos;
  for (size_t i = bracket + 1; i < text.size(); ++i) {
    const char ch = text[i];
    if (in_str) {
      if (esc)
        esc = false;
      else if (ch == '\\')
        esc = true;
      else if (ch == '"')
        in_str = false;
      continue;
    }
    if (ch == '"') {
      in_str = true;
      continue;
    }
    if (ch == '{') {
      if (depth == 0)
        obj_start = i;
      ++depth;
    } else if (ch == '}') {
      --depth;
      if (depth == 0 && obj_start != std::string::npos) {
        const std::string obj = text.substr(obj_start, i - obj_start + 1);
        if (obj.find(tag) != std::string::npos)
          return obj;
        obj_start = std::string::npos;
      }
    } else if (ch == ']' && depth == 0) {
      break;
    }
  }
  throw std::runtime_error("Missing device in .pro: " + device_id);
}

geosun::sdk::CameraCalibration ParseProCamera(const std::string& text, const std::string& device_id) {
  const std::string scope = FindDeviceObjectInPro(text, device_id);

  geosun::sdk::CameraCalibration c;
  c.photo_width = static_cast<int32_t>(ExtractNumberAfterKey(scope, "photoWidth"));
  c.photo_height = static_cast<int32_t>(ExtractNumberAfterKey(scope, "photoHeight"));
  c.pixel_size = ExtractNumberAfterKey(scope, "pixelSize");
  c.focal_length = ExtractNumberAfterKey(scope, "focalLength");
  c.principal_x = ExtractNumberAfterKey(scope, "principalX");
  c.principal_y = ExtractNumberAfterKey(scope, "principalY");
  c.k1 = ExtractNumberAfterKey(scope, "k1");
  c.k2 = ExtractNumberAfterKey(scope, "k2");
  c.k3 = ExtractNumberAfterKey(scope, "k3");
  c.p3 = ExtractNumberAfterKey(scope, "p3");
  return c;
}

void LoadCalibFromPro(const fs::path& pro_path, geosun::sdk::PreprocessInput& input) {
  const std::string text = ReadTextFile(pro_path);
  input.left_camera = ParseProCamera(text, "camera_L");
  input.right_camera = ParseProCamera(text, "camera_R");
}

GeosunExportFormat ParseExportFormat(const std::string& s) {
  if (s == "ply")
    return GEOSUN_EXPORT_PLY;
  if (s == "sog")
    return GEOSUN_EXPORT_SOG;
  if (s == "both" || s == "ply,sog")
    return GEOSUN_EXPORT_PLY_AND_SOG;
  throw std::runtime_error("Invalid --format: " + s);
}

int WaitAndPrintResult(geosun::sdk::Client& client, uint32_t cancel_after_iter,
                       const std::string& cancel_after_stage) {
  bool cancel_sent = false;
  std::string last_printed;
  for (;;) {
    geosun::sdk::TaskStatus st;
    if (const auto rc = client.GetStatus(st); rc != GEOSUN_OK) {
      std::cerr << "GetStatus failed: " << rc << "\n";
      return 1;
    }
    const std::string summary =
        std::to_string(st.state) + ":" + st.stage_name + ":" + std::to_string(st.stage_index) +
        "/" + std::to_string(st.stage_count) + ":" + std::to_string(st.current_iteration) + "/" +
        std::to_string(st.total_iterations);
    if (summary != last_printed) {
      std::cout << "[status] state=" << st.state << " stage=" << st.stage_name;
      if (st.stage_count > 0)
        std::cout << " (" << st.stage_index << "/" << st.stage_count << ")";
      if (st.total_iterations > 0)
        std::cout << " iter=" << st.current_iteration << "/" << st.total_iterations;
      std::cout << " - " << st.message << "\n";
      last_printed = summary;
    }
    if (!cancel_sent && cancel_after_iter > 0 && st.stage == GEOSUN_STAGE_TRAIN_TRAINING &&
        st.current_iteration >= cancel_after_iter) {
      std::cout << "[action] Cancelling training at iter " << st.current_iteration << "\n";
      client.Cancel();
      cancel_sent = true;
    }
    if (!cancel_sent && !cancel_after_stage.empty() &&
        (st.stage == GEOSUN_STAGE_PREPROCESS || st.stage == GEOSUN_STAGE_MESH)) {
      const bool stage_matched =
          (st.stage_name == cancel_after_stage) ||
          (cancel_after_stage == "__default__" &&
           (st.stage_name == "masks" || st.stage_name == "step_2" ||
            st.stage_name == "Coloring"));
      if (stage_matched) {
        std::cout << "[action] Cancelling task at stage " << st.stage_name << "\n";
        client.Cancel();
        cancel_sent = true;
      }
    }
    if (st.state != GEOSUN_STATE_RUNNING && st.state != GEOSUN_STATE_IDLE)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }

  geosun::sdk::TaskResult res;
  if (const auto rc = client.GetResult(res); rc != GEOSUN_OK) {
    std::cerr << "GetResult failed: " << rc << "\n";
    return 1;
  }
  std::cout << "[result] state=" << res.state << " error_code=" << res.error_code
            << " completed_iterations=" << res.completed_iterations
            << " has_background=" << (res.has_background ? "true" : "false") << "\n";
  std::cout << "  log_dir=" << geosun::sdk::PathToUtf8(res.log_dir) << "\n";
  if (!res.dataset_dir.empty())
    std::cout << "  dataset_dir=" << geosun::sdk::PathToUtf8(res.dataset_dir) << "\n";
  if (!res.foreground_ply_path.empty())
    std::cout << "  foreground_ply=" << geosun::sdk::PathToUtf8(res.foreground_ply_path)
              << " (" << res.foreground_ply_gaussians << " gaussians)\n";
  if (!res.background_ply_path.empty())
    std::cout << "  background_ply=" << geosun::sdk::PathToUtf8(res.background_ply_path)
              << " (" << res.background_ply_gaussians << " gaussians)\n";
  if (!res.foreground_sog_path.empty())
    std::cout << "  foreground_sog=" << geosun::sdk::PathToUtf8(res.foreground_sog_path)
              << " (" << res.foreground_sog_gaussians << " gaussians)\n";
  if (!res.background_sog_path.empty())
    std::cout << "  background_sog=" << geosun::sdk::PathToUtf8(res.background_sog_path)
              << " (" << res.background_sog_gaussians << " gaussians)\n";
  if (res.state == GEOSUN_STATE_FAILED) {
    std::cerr << "  failed_stage=" << res.failed_stage_name << " error=" << res.error_message
              << "\n";
    return 1;
  }
  if (res.state == GEOSUN_STATE_CANCELLED) {
    std::cout << "  cancelled_stage=" << res.failed_stage_name << "\n";
    return cancel_sent ? 0 : 2;
  }
  return 0;
}

int RunSmoke(const fs::path& runtime_root) {
  std::cout << "Geosun SDK v" << geosun_sdk_version() << " ABI=" << geosun_sdk_abi_version()
            << "\n";
  geosun::sdk::Client client;
  const auto rc = geosun::sdk::Client::Create(client, runtime_root);
  if (rc != GEOSUN_OK) {
    std::cerr << "Client::Create failed: " << rc << "\n";
    return 1;
  }
  geosun::sdk::TaskStatus st;
  if (client.GetStatus(st) != GEOSUN_OK || st.state != GEOSUN_STATE_IDLE) {
    std::cerr << "Unexpected initial status\n";
    return 1;
  }
  const auto bad_ds =
      client.StartTraining(fs::temp_directory_path() / "nonexistent_geosun_ds",
                           fs::temp_directory_path() / "nonexistent_geosun_out");
  if (bad_ds != GEOSUN_ERR_INVALID_DATASET) {
    std::cerr << "Expected GEOSUN_ERR_INVALID_DATASET, got " << bad_ds << "\n";
    return 1;
  }
  std::cout << "Smoke check passed.\n";
  return 0;
}

}  // namespace

int RunMain(const std::vector<std::string>& args) {
  if (args.size() < 2) {
    std::cout << "Usage:\n"
              << "  geosun_sdk_example smoke [--runtime-root DIR]\n"
              << "  geosun_sdk_example pipeline --pro FILE.pro --images DIR --camera-pos FILE "
                 "--pos FILE --pos-enh FILE --las FILE --output DIR [--runtime-root DIR] "
                 "[--iter N] [--cap-max N] [--format ply|sog|both]\n"
              << "  geosun_sdk_example preprocess --pro FILE.pro --images DIR --camera-pos FILE "
                 "--pos FILE --pos-enh FILE --las FILE --output DIR [--runtime-root DIR]\n"
              << "  geosun_sdk_example train --dataset DIR --output DIR [--runtime-root DIR] "
                 "[--iter N] [--cap-max N] [--format ply|sog|both]\n"
              << "  geosun_sdk_example cancel-train --dataset DIR --output DIR [--runtime-root DIR] "
                 "[--iter N] [--cap-max N] [--cancel-after-iter N]\n"
              << "  geosun_sdk_example mesh --model FILE --dataset DIR --output DIR "
                 "[--runtime-root DIR] [--texel-size V] [--texture-size N] [--lod-levels N] "
                 "[--texture-sharpen V]\n"
              << "  geosun_sdk_example cancel-mesh --model FILE --dataset DIR --output DIR "
                 "[--runtime-root DIR] [--cancel-after-stage NAME]\n"
              << "  geosun_sdk_example pipeline-mesh --pro FILE.pro --images DIR --camera-pos FILE "
                 "--pos FILE --pos-enh FILE --las FILE --output DIR [--runtime-root DIR] "
                 "[--iter N] [--cap-max N] [--format ply|sog|both] [--texel-size V] "
                 "[--texture-size N] [--lod-levels N]\n"
              << "  geosun_sdk_example cancel-preprocess --pro FILE.pro --images DIR --camera-pos FILE "
                 "--pos FILE --pos-enh FILE --las FILE --output DIR [--runtime-root DIR] "
                 "[--cancel-after-stage NAME]\n";
    return 1;
  }

  try {
    const std::string mode = args[1];
    fs::path runtime_root, pro, camera_pos, pos, pos_enh, las, dataset, output, model;
    std::vector<fs::path> image_dirs;
    uint32_t iterations = 0, cap_max = 0, cancel_after_iter = 50;
    uint32_t texture_size = 0, lod_levels = 0;
    float texel_size = 0.0f, texture_sharpen = 0.5f;
    std::string cancel_after_stage = "__default__";
    GeosunExportFormat format = GEOSUN_EXPORT_PLY;

    for (size_t i = 2; i < args.size(); ++i) {
      const std::string& arg = args[i];
      auto next_val = [&]() -> const std::string& {
        if (++i >= args.size())
          throw std::runtime_error("Missing value for " + arg);
        return args[i];
      };
      if (arg == "--runtime-root")
        runtime_root = fs::u8path(next_val());
      else if (arg == "--pro")
        pro = fs::u8path(next_val());
      else if (arg == "--images")
        image_dirs.push_back(fs::u8path(next_val()));
      else if (arg == "--camera-pos")
        camera_pos = fs::u8path(next_val());
      else if (arg == "--pos")
        pos = fs::u8path(next_val());
      else if (arg == "--pos-enh")
        pos_enh = fs::u8path(next_val());
      else if (arg == "--las")
        las = fs::u8path(next_val());
      else if (arg == "--dataset")
        dataset = fs::u8path(next_val());
      else if (arg == "--model")
        model = fs::u8path(next_val());
      else if (arg == "--texel-size")
        texel_size = std::stof(next_val());
      else if (arg == "--texture-size")
        texture_size = static_cast<uint32_t>(std::stoul(next_val()));
      else if (arg == "--lod-levels")
        lod_levels = static_cast<uint32_t>(std::stoul(next_val()));
      else if (arg == "--texture-sharpen")
        texture_sharpen = std::stof(next_val());
      else if (arg == "--output")
        output = fs::u8path(next_val());
      else if (arg == "--iter")
        iterations = static_cast<uint32_t>(std::stoul(next_val()));
      else if (arg == "--cap-max")
        cap_max = static_cast<uint32_t>(std::stoul(next_val()));
      else if (arg == "--format")
        format = ParseExportFormat(next_val());
      else if (arg == "--cancel-after-iter")
        cancel_after_iter = static_cast<uint32_t>(std::stoul(next_val()));
      else if (arg == "--cancel-after-stage")
        cancel_after_stage = next_val();
      else
        throw std::runtime_error("Unknown option: " + arg);
    }

    if (mode == "smoke")
      return RunSmoke(runtime_root);

    geosun::sdk::Client client;
    if (const auto rc = geosun::sdk::Client::Create(client, runtime_root); rc != GEOSUN_OK) {
      std::cerr << "Client::Create failed: " << rc << "\n";
      return 1;
    }

    if (mode == "train" || mode == "cancel-train") {
      geosun::sdk::TrainOptions opts{iterations, cap_max, format};
      const auto rc = client.StartTraining(dataset, output, opts);
      if (rc != GEOSUN_OK) {
        std::cerr << "StartTraining failed synchronously: " << rc << "\n";
        return 1;
      }
      return WaitAndPrintResult(client, mode == "cancel-train" ? cancel_after_iter : 0, "");
    }

    if (mode == "mesh" || mode == "cancel-mesh") {
      geosun::sdk::MeshOptions opts;
      opts.texel_size = texel_size;
      opts.texture_size = texture_size;
      opts.lod_levels = lod_levels;
      opts.texture_sharpen = texture_sharpen;
      const auto rc = client.StartMesh(model, dataset, output, opts);
      if (rc != GEOSUN_OK) {
        std::cerr << "StartMesh failed synchronously: " << rc << "\n";
        return 1;
      }
      const int code =
          WaitAndPrintResult(client, 0, mode == "cancel-mesh" ? cancel_after_stage : "");
      if (code == 0) {
        geosun::sdk::OsgbResult osgb;
        if (client.GetOsgbResult(osgb) == GEOSUN_OK) {
          std::cout << "  osgb_dir=" << geosun::sdk::PathToUtf8(osgb.osgb_dir) << " (" << osgb.tiles
                    << " tiles, " << osgb.level_files << " level files)\n";
          std::cout << "  mesh=" << osgb.mesh_vertices << " vertices, " << osgb.mesh_faces
                    << " faces from " << osgb.views << " views\n";
        }
      }
      return code;
    }

    geosun::sdk::PreprocessInput input;
    LoadCalibFromPro(pro, input);
    input.image_dirs = std::move(image_dirs);
    input.camera_pos_path = camera_pos;
    input.pos_path = pos;
    input.pos_enh_path = pos_enh;
    input.las_path = las;

    if (mode == "preprocess" || mode == "cancel-preprocess") {
      const auto rc = client.StartPreprocess(input, output);
      if (rc != GEOSUN_OK) {
        std::cerr << "StartPreprocess failed synchronously: " << rc << "\n";
        return 1;
      }
      return WaitAndPrintResult(client, 0, mode == "cancel-preprocess" ? cancel_after_stage : "");
    }

    if (mode == "pipeline") {
      geosun::sdk::TrainOptions opts{iterations, cap_max, format};
      const auto rc = client.StartPipeline(input, output, opts);
      if (rc != GEOSUN_OK) {
        std::cerr << "StartPipeline failed synchronously: " << rc << "\n";
        return 1;
      }
      return WaitAndPrintResult(client, 0, "");
    }

    if (mode == "pipeline-mesh") {
      geosun::sdk::TrainOptions opts{iterations, cap_max, format};
      geosun::sdk::MeshOptions mesh_opts;
      mesh_opts.texel_size = texel_size;
      mesh_opts.texture_size = texture_size;
      mesh_opts.lod_levels = lod_levels;
      mesh_opts.texture_sharpen = texture_sharpen;
      const auto rc = client.StartPipelineWithMesh(input, output, opts, mesh_opts);
      if (rc != GEOSUN_OK) {
        std::cerr << "StartPipelineWithMesh failed synchronously: " << rc << "\n";
        return 1;
      }
      const int code = WaitAndPrintResult(client, 0, "");
      if (code == 0) {
        geosun::sdk::OsgbResult osgb;
        if (client.GetOsgbResult(osgb) == GEOSUN_OK) {
          std::cout << "  osgb_dir=" << geosun::sdk::PathToUtf8(osgb.osgb_dir) << " (" << osgb.tiles
                    << " tiles, " << osgb.level_files << " level files)\n";
          std::cout << "  mesh=" << osgb.mesh_vertices << " vertices, " << osgb.mesh_faces
                    << " faces from " << osgb.views << " views\n";
        }
      }
      return code;
    }

    throw std::runtime_error("Unknown mode: " + mode);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
  std::vector<std::string> args;
  args.reserve(static_cast<size_t>(argc));
  for (int i = 0; i < argc; ++i)
    args.push_back(WideToUtf8(argv[i]));
  return RunMain(args);
}
#else
int main(int argc, char** argv) {
  std::vector<std::string> args(argv, argv + argc);
  return RunMain(args);
}
#endif
