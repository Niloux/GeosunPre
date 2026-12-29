#include "app/pipeline.h"
#include "core/hardware_profile.h"
#include "io/scene.h"
#include "io/las.h"
#include "export/bundle_export.h"
#include "io/cache.h"
#include "io/raw_jpeg_cache.h"
#include "frontend/frontend.h"
#include "gpu/inference.h"
#include "sfm/reconstruction.h"
#include "sfm/structure.h"
#include "sfm/shutter.h"
#include "alignment/alignment.h"
#include <set>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>

namespace geosun {
// Compiled from configs/default.json.
std::string DefaultSettingsJson();
namespace {
#ifdef GEOSUN_DELIVERY_MODE
std::string FormatSec1(double sec) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", sec);
  return std::string(buf);
}
#endif
fs::path NormalizeDirectory(const fs::path& path) {
  auto normalized = path.lexically_normal();
  if (!normalized.has_filename() && normalized.has_relative_path())
    normalized = normalized.parent_path();
  return normalized;
}
// Work and delivery folders stay apart from every source photo directory and input file.
void ValidateSourcePaths(const SceneInputs& inputs, const fs::path& folder, const char* what) {
  for (const auto& photos : inputs.photos)
    if (PathContains(folder, photos) || PathContains(photos, folder))
      throw std::runtime_error(std::string("Use a separate ") + what +
                               " directory outside the photo directory " + photos.u8string());
  for (const auto& file : {inputs.project, inputs.camera_calib, inputs.camera_positions,
                           inputs.navigation, inputs.enh, inputs.las})
    if (!file.empty() && PathContains(folder, file))
      throw std::runtime_error(std::string("The ") + what + " directory must not contain input " +
                               file.u8string());
}
void ValidateDeliveryPaths(const SceneInputs& inputs, const fs::path& work, const fs::path& output) {
  auto pending = output;
  pending += ".pending";
  ValidateSourcePaths(inputs, work, "work");
  for (const auto& folder : {output, pending}) {
    ValidateSourcePaths(inputs, folder, "output");
    if (PathContains(work, folder) || PathContains(folder, work))
      throw std::runtime_error("Output and work directories must be separate");
  }
}
// All source paths, or none to reuse those recorded in an existing work directory.
std::optional<SceneInputs> ParseInputs(const Arguments& args) {
  static const char* const options[] = {"--images", "--camera-pos", "--pos", "--pos-enh", "--las"};
  const bool has_project = !args.Get("--project").empty();
  const bool has_calib = !args.Get("--camera-calib").empty();
  std::string missing;
  int given = (has_project ? 1 : 0) + (has_calib ? 1 : 0);
  if (!has_project && !has_calib)
    missing += " --project/--camera-calib";
  for (const auto* option : options) {
    if (args.Get(option).empty())
      missing += std::string(" ") + option;
    else
      ++given;
  }
  if (!given)
    return std::nullopt;
  if (has_project && has_calib)
    throw std::invalid_argument("Specify either --project or --camera-calib, not both");
  if (!missing.empty())
    throw std::invalid_argument("Missing input option(s):" + missing);
  SceneInputs inputs;
  if (has_project)
    inputs.project = args.Path("--project");
  else
    inputs.camera_calib = args.Path("--camera-calib");
  inputs.photos = args.Paths("--images");
  inputs.camera_positions = args.Path("--camera-pos");
  inputs.navigation = args.Path("--pos");
  inputs.enh = args.Path("--pos-enh");
  inputs.las = args.Path("--las");
  return inputs;
}
void WriteProgressLine(const fs::path& file, const Json& payload) {
  if (file.empty())
    return;
  try {
    std::error_code ec;
    if (const auto parent = file.parent_path(); !parent.empty())
      fs::create_directories(parent, ec);
    std::ofstream out(file, std::ios::app | std::ios::binary);
    if (!out)
      return;
    const std::string line = payload.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n";
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
    out.flush();
  } catch (...) {
  }
}
Json Settings(const fs::path& file) {
  Json result = Json::parse(DefaultSettingsJson());
  if (!file.empty()) {
    const auto configured = ReadJson(file);
    if (!configured.is_object())
      throw std::runtime_error("Configuration must be a JSON object");
    for (const auto& [key, value] : configured.items()) {
      if (!result.contains(key))
        throw std::runtime_error("Unknown setting: " + key);
      result[key] = value;
    }
  }
  enum class Kind { Integer, Boolean, Positive, Choice };
  static constexpr struct {
    const char* key;
    Kind kind;
    int min = 0, max = 0;
    const char* first = nullptr;
    const char* second = nullptr;
  } schema[] = {
      {"workers", Kind::Integer, 0, 128},
      {"ba_workers", Kind::Integer, 0, 128},
      {"sfm_repair_rounds", Kind::Integer, 0, 2},
      {"rolling_shutter", Kind::Boolean},
      {"quality_median_px", Kind::Positive},
      {"quality_p90_px", Kind::Positive},
      {"las_support_fraction", Kind::Positive},
      {"las_median_m", Kind::Positive},
      {"las_p90_m", Kind::Positive},
      {"calibration_tracks", Kind::Choice, 0, 0, "all", "stable"},
  };
  if (result.size() != std::size(schema))
    throw std::logic_error("Configuration defaults do not match the settings schema");
  for (const auto& rule : schema) {
    const auto& value = result.at(rule.key);
    const std::string key = rule.key;
    switch (rule.kind) {
      case Kind::Integer:
        if (!value.is_number_integer() || value.get<double>() < rule.min ||
            value.get<double>() > rule.max)
          throw std::runtime_error(key + " must be an integer from " +
                                   std::to_string(rule.min) + " to " + std::to_string(rule.max));
        break;
      case Kind::Boolean:
        if (!value.is_boolean())
          throw std::runtime_error(key + " must be a boolean");
        break;
      case Kind::Positive:
        if (!value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() <= 0)
          throw std::runtime_error("Expected positive numeric setting: " + key);
        break;
      case Kind::Choice:
        if (value != rule.first && value != rule.second)
          throw std::runtime_error(key + " must be " + rule.first + " or " + rule.second);
        break;
    }
  }
  if (result.at("las_support_fraction").get<double>() > 1 ||
      result.at("quality_median_px").get<double>() > result.at("quality_p90_px").get<double>() ||
      result.at("las_median_m").get<double>() > result.at("las_p90_m").get<double>())
    throw std::runtime_error("Invalid quality limit ordering");
  return result;
}
AlignmentLimits Limits(const Json& settings) {
  return {settings.at("las_support_fraction"), settings.at("las_median_m"),
          settings.at("las_p90_m"), settings.at("quality_median_px"),
          settings.at("quality_p90_px")};
}
// Delivery options shared by run and export.
struct Delivery {
  double voxel;
  SupervisionOptions supervision;
  uint64_t ply_max_points;
};
// The options ParseDelivery reads, accepted by every command that writes a delivery.
std::vector<std::string> WithDeliveryOptions(std::vector<std::string> options) {
  for (const auto* option :
       {"--ply-voxel", "--ply-max-points", "--supervision-max-size", "--supervision-boundary",
        "--supervision-mask-dir", "--supervision-cache-mb", "--supervision-models"})
    options.push_back(option);
  return options;
}
Delivery ParseDelivery(const Arguments& args) {
  uint64_t ply_max_points = 2500000ULL;
  if (!args.Get("--ply-max-points").empty()) {
    const int64_t raw = args.Integer("--ply-max-points", 2500000);
    if (raw < 1)
      throw std::invalid_argument("--ply-max-points must be >= 1");
    ply_max_points = static_cast<uint64_t>(raw);
  }
  return {args.Number("--ply-voxel", .05), ParseSupervisionOptions(args), ply_max_points};
}
// Key of a product: relative to the work directory, or absolute when no relative path exists
// (another drive). Verify resolves both, since work / absolute is the absolute path.
std::string InventoryKey(const fs::path& work, const fs::path& path) {
  const auto relative = fs::relative(path, work);
  return (relative.empty() ? path : relative).generic_u8string();
}
Json Inventory(const fs::path& work, const std::vector<fs::path>& products) {
  Json result = Json::object();
  for (const auto& path : products) {
    if (fs::is_directory(path)) {
      for (const auto& row : fs::recursive_directory_iterator(path))
        if (row.is_regular_file())
          result[InventoryKey(work, row.path())] = FileMetadata(row.path());
    } else
      result[InventoryKey(work, path)] = FileMetadata(path);
  }
  return result;
}
void Verify(const fs::path& work, const Json& files) {
  for (const auto& [name, metadata] : files.items())
    if (FileMetadata(work / fs::u8path(name)) != metadata)
      throw std::runtime_error("Completed stage artifact changed: " + name);
}
Json PostprocessResult(const Scene& scene, const Reconstruction& selected, const Json& original,
                       const std::string& selected_model, const ShutterMotion* motion = nullptr) {
  std::vector<double> navigation_errors;
  const auto navigation = NavigationPositions(scene);
  for (uint32_t image = 0; image < selected.images.size(); ++image)
    if (selected.images[image].registered)
      navigation_errors.push_back(
          (selected.images[image].pose.Center() - navigation[image]).norm());
  Json result = original;
  result["quality"] =
      ModelQuality(selected, scene, original.at("quality").at("limits").at("median_px"),
                   original.at("quality").at("limits").at("p90_px"), motion);
  result["selected_model"] = selected_model;
  result["navigation_error_m"] = Statistics(navigation_errors);
#ifndef GEOSUN_DELIVERY_MODE
  result["build"] = BuildInfo();
#endif
  return result;
}
// state.json of a work directory. It is saved after every change so an interruption keeps the
// completed stages.
struct WorkState {
  fs::path path;
  Json value;
  void Save() const { WriteJson(path, value); }
};
// Bind the work directory to one model package; a different package needs a new work directory.
void RecordModels(WorkState& state, const fs::path& root) {
#ifdef GEOSUN_DELIVERY_MODE
  Json identity = {{"manifest", FileMetadata(root / "index.dat")}};
#else
  Json identity = {{"manifest", FileMetadata(root / "manifest.json")}};
#endif
  const auto manifest = ReadModelManifest(root);
  for (const auto& [key, value] : manifest.at("models").items()) {
    (void)value;
    identity[key] = FileMetadata(ModelEnginePath(root, key));
  }
  if (state.value.contains("model_identity") && state.value.at("model_identity") != identity)
    throw std::runtime_error("Models changed; choose a new work directory");
  state.value["model_identity"] = identity;
  state.value["models"] = root.u8string();
  state.Save();
}
Json RuntimeJson(const HardwareProfile& hw, int resolved_workers, int resolved_ba_workers) {
  Json rt = {
      {"hardware_profile", hw.ToJson()},
      {"resolved_workers", resolved_workers},
      {"resolved_ba_workers", resolved_ba_workers},
  };
#ifndef GEOSUN_DELIVERY_MODE
  rt["engine"] = "C++/CUDA/TensorRT";
#endif
  return rt;
}
Json ExportSelected(const Scene& scene, const fs::path& work, const fs::path& output,
                    const Delivery& delivery, int workers) {
  const auto result = ReadJson(work / "result.json");
  return ExportBundle(scene, ReadModel(SelectedModelPath(work, result)), work, output,
                      delivery.voxel, result, delivery.supervision, delivery.ply_max_points,
                      workers);
}
std::vector<fs::path> ReconstructVisual(const Scene& scene, const fs::path& work,
                                        const fs::path& root, const Json& settings,
                                        WorkState& state, int resolved_workers,
                                        int resolved_ba_workers) {
  Json report;
  Json quality;
  Reconstruction model;
  const auto profile_path = work / "cache/matches_profile.json";
  const int completed_repairs =
      int(ReadJson(profile_path).value("repairs", Json::array()).size());
  const int max_repairs = settings.at("sfm_repair_rounds");
  for (int repair = completed_repairs;; ++repair) {
    std::set<uint32_t> deficient;
    try {
      model = Reconstruct(scene, work, resolved_workers, report,
                          settings.at("calibration_tracks") == "stable", repair >= max_repairs,
                          resolved_ba_workers);
      quality =
          ModelQuality(model, scene, settings.at("quality_median_px"), settings.at("quality_p90_px"));
      if (quality.at("passed").get<bool>())
        break;
      for (uint32_t id = 0; id < model.images.size(); ++id) {
        if (!model.images[id].registered)
          continue;
        const auto& row = quality.at("images")[id];
        if (row.at("observations").get<size_t>() < MinimumImageObservations ||
            row.at("occupied_cells").get<size_t>() < MinimumImageCells)
          deficient.insert(id);
      }
      if (deficient.empty() || repair >= max_repairs)
        throw std::runtime_error("Visual acceptance rejected: " + quality.at("failures").dump());
    } catch (const RegistrationIncomplete& missing) {
      if (repair >= max_repairs)
        throw;
      deficient.insert(missing.images.begin(), missing.images.end());
    }
    Log("Repair matching support for " + std::to_string(deficient.size()) + " images");
    state.value["stages"]["matches"]["repair_in_progress"] = true;
    state.Save();
    auto profile = ReadJson(profile_path);
    profile["repairs"].push_back(MakeMatches(scene, work, root, deficient));
    WriteJson(profile_path, profile);
    state.value["stages"]["matches"]["files"] =
        Inventory(work, {MatchesPath(work), work / "cache/pairs.json", profile_path});
    state.value["stages"]["matches"].erase("repair_in_progress");
    state.Save();
  }
  WriteModel(work / "cache/visual.bin", model);
  report["quality"] = quality;
  WriteJson(work / "cache/sfm.json", report);
  state.value["registration"] = quality.at("registration");
  if (model.Registered() != model.images.size())
    Log("Partial reconstruction accepted: " + std::to_string(model.Registered()) + "/" +
        std::to_string(model.images.size()) + "; see quality.registration for missing images");
  return {work / "cache/visual.bin", work / "cache/sfm.json"};
}
std::vector<fs::path> AlignVisual(const Scene& scene, const fs::path& work, const Json& settings,
                                  const HardwareProfile& hw, int resolved_workers,
                                  int resolved_ba_workers) {
  auto model = ReadModel(work / "cache/visual.bin");
  auto result = Align(scene, model, resolved_workers, Limits(settings), resolved_ba_workers,
                      work / "cache/las_sample.bin");
  result["sfm"] = ReadJson(work / "cache/sfm.json");
  for (const auto& name : {"masks", "features", "matches"})
    result["frontend"][name] = ReadJson(work / "cache" / (std::string(name) + "_profile.json"));
  result["runtime"] = RuntimeJson(hw, resolved_workers, resolved_ba_workers);
#ifndef GEOSUN_DELIVERY_MODE
  result["build"] = BuildInfo();
#endif
  result["inputs"] = scene.SceneInputs::ToJson();
  WriteModel(work / "cache/aligned.bin", model);
  WriteJson(work / "cache/alignment.json", result);
  return {work / "cache/aligned.bin", work / "cache/alignment.json"};
}
std::vector<fs::path> CorrectShutter(const Scene& scene, const fs::path& work,
                                     const Json& settings, int resolved_workers,
                                     int resolved_ba_workers) {
  const auto original = ReadJson(work / "cache/alignment.json");
  const auto model = ReadModel(SelectedModelPath(work, original));
  auto correction = CorrectRollingShutter(scene, model, work, resolved_workers, Limits(settings),
                                          resolved_ba_workers);
  auto& report = correction.report;
  report["enabled"] = true;
  report["source_model"] = original.value("selected_model", std::string("aligned"));
  std::vector<fs::path> products{work / "cache/shutter.bin", work / "cache/shutter.json",
                                 work / "cache/shutter_result.json"};
  const auto& selected =
      (correction.accepted || correction.rig_refined) ? correction.candidate : model;
  auto result = PostprocessResult(scene, selected, original, "shutter",
                                  correction.accepted ? &correction.motion : nullptr);
  result["shutter"] = report;
  auto saved = report;
  saved["motion"] = MotionToJson(correction.motion, correction.candidate);
  WriteModel(work / "cache/shutter.bin", selected);
  WriteJson(work / "cache/shutter.json", saved);
  WriteJson(work / "cache/shutter_result.json", result);
  Log("Rolling-shutter correction " + report.at("reason").get<std::string>());
  return products;
}
std::vector<fs::path> CleanSelected(const Scene& scene, const fs::path& work, const Json& settings,
                                    WorkState& state, int resolved_workers) {
  auto original = settings.at("rolling_shutter").get<bool>()
                      ? ReadJson(work / "cache/shutter_result.json")
                      : ReadJson(work / "cache/alignment.json");
  if (!original.contains("shutter"))
    original["shutter"] = {{"enabled", false}, {"used", false},
                           {"reason", "disabled by configuration"}};
  const auto model = ReadModel(SelectedModelPath(work, original));
  const bool rolling = original.at("shutter").value("used", false);
  ShutterMotion motion;
  if (rolling)
    motion = MotionFromJson(ReadJson(work / "cache/shutter.json").at("motion"), model.images.size());
  const ShutterMotion* active_motion = rolling ? &motion : nullptr;
  auto cleanup = CleanSparseStructure(scene, model, resolved_workers, Limits(settings),
                                      work / "cache/las_sample.bin", active_motion,
                                      MatchesPath(work));
  cleanup.report["source_model"] = original.value("selected_model", std::string("aligned"));
  const auto& selected = cleanup.accepted ? cleanup.candidate : model;
  auto result = PostprocessResult(scene, selected, original, "cleaned", active_motion);
  const char* seam_key = cleanup.accepted ? "visual_seams_after" : "visual_seams_before";
  if (cleanup.report.contains(seam_key)) {
    const auto& seam_audit = cleanup.report.at(seam_key);
    result["quality"]["visual_seams"] = seam_audit;
    if (!seam_audit.at("passed").get<bool>()) {
      result["quality"]["passed"] = false;
      result["quality"]["failures"].push_back("Unresolved visual trajectory seam tear");
      Log("WARNING: Selected model has " +
          std::to_string(seam_audit.at("severe_seams").get<size_t>()) +
          " unresolved visual seam(s), max gap " +
          std::to_string(seam_audit.at("max_gap_m").get<double>()) + " m");
    }
  }
  result["cleanup"] = cleanup.report;
  WriteModel(work / "cache/cleaned.bin", selected);
  WriteJson(work / "cache/cleanup.json", cleanup.report);
  WriteJson(work / "result.json", result);
  state.value["registration"] = result.at("quality").at("registration");
  Log("Sparse structure cleanup " + cleanup.report.at("reason").get<std::string>());
  return {work / "cache/cleaned.bin", work / "cache/cleanup.json", work / "result.json"};
}
// Runs one stage and returns the files that make up its result.
std::vector<fs::path> RunStage(const std::string& stage, const Scene& scene, const fs::path& work,
                               const fs::path& root, const Json& settings, const fs::path& output,
                               const Delivery& delivery, WorkState& state,
                               const HardwareProfile& hw, int resolved_workers,
                               int resolved_ba_workers) {
  if (stage == "prepare") {
    NavigationPositions(scene);
    return {work / "scene.json"};
  }
  if (stage == "masks") {
    WriteJson(work / "cache/masks_profile.json",
              MakeMasks(scene, work, root, resolved_workers));
    return {work / "cache/masks", work / "cache/masks_profile.json"};
  }
  if (stage == "features") {
    WriteJson(work / "cache/features_profile.json", MakeFeatures(scene, work, root));
    return {work / "cache/features", work / "cache/features_profile.json"};
  }
  if (stage == "matches") {
    WriteJson(work / "cache/matches_profile.json", MakeMatches(scene, work, root));
    return {MatchesPath(work), work / "cache/pairs.json", work / "cache/matches_profile.json"};
  }
  if (stage == "sfm")
    return ReconstructVisual(scene, work, root, settings, state, resolved_workers,
                             resolved_ba_workers);
  if (stage == "align")
    return AlignVisual(scene, work, settings, hw, resolved_workers, resolved_ba_workers);
  if (stage == "shutter")
    return CorrectShutter(scene, work, settings, resolved_workers, resolved_ba_workers);
  if (stage == "cleanup")
    return CleanSelected(scene, work, settings, state, resolved_workers);
  ExportSelected(scene, work, output, delivery, resolved_workers);
  return {output / "scene.dat"};
}
std::vector<std::string> Stages(const Json& settings, const std::string& requested) {
  std::vector<std::string> stages = {"prepare", "masks", "features", "matches", "sfm", "align"};
  if (settings.at("rolling_shutter").get<bool>())
    stages.push_back("shutter");
  else if (requested == "shutter")
    throw std::runtime_error("Rolling-shutter correction is disabled by configuration");
  stages.push_back("cleanup");
  stages.push_back("export");
  if (requested != "all" && std::find(stages.begin(), stages.end(), requested) == stages.end())
    throw std::runtime_error("Unknown stage: " + requested);
  return stages;
}
// The model package a work directory was reconstructed with, else the default package.
fs::path RecordedModels(const Json& state) {
  return state.contains("models") ? fs::u8path(state.at("models").get<std::string>())
                                  : DefaultModels();
}
// Production runs keep only the delivery: their work directory sits beside it and is removed
// once the delivery is published. --debug keeps the work directory and its cache.
fs::path ProductionWork(const fs::path& output) {
  auto work = output;
  work += ".work";
  return work;
}
}  // namespace
void Run(const Arguments& args) {
#ifdef GEOSUN_DELIVERY_MODE
  args.Validate({"--models", "--output", "--camera-calib", "--images", "--camera-pos",
                 "--pos", "--pos-enh", "--las", "--progress-file", "--gpu"});
  SelectCudaDeviceFromArgs(args, 80);
  const fs::path progress_file =
      args.Get("--progress-file").empty() ? fs::path() : args.Path("--progress-file");
  Delivery delivery{.05, SupervisionOptions{}, 2500000ULL};
  auto inputs = ParseInputs(args);
  if (!inputs || !inputs->project.empty())
    throw std::invalid_argument("Invalid input options");
  if (args.Get("--output").empty())
    throw std::invalid_argument("Missing --output");
  auto output = NormalizeDirectory(args.Path("--output"));
  fs::path work = ProductionWork(output);
  const bool auto_work = true;
#else
  args.Validate(WithDeliveryOptions({"--work", "--models", "--config", "--stage", "--output",
                                     "--project", "--camera-calib", "--images", "--camera-pos",
                                     "--pos", "--pos-enh", "--las", "--debug", "--progress-file",
                                     "--gpu"}));
  SelectCudaDeviceFromArgs(args, 80);
  const fs::path progress_file =
      args.Get("--progress-file").empty() ? fs::path() : args.Path("--progress-file");
  auto delivery = ParseDelivery(args);
  auto inputs = ParseInputs(args);
  // Without inputs, an existing work directory supplies the inputs and output.
  auto output = args.Get("--output").empty() ? fs::path()
                                             : NormalizeDirectory(args.Path("--output"));
  fs::path work;
  bool auto_work = false;
  if (!args.Get("--work").empty())
    work = args.Path("--work");
  else {
    if (output.empty())
      throw std::invalid_argument("Missing --output");
    if (args.Get("--debug") == "true") {
      work = fs::absolute(fs::path("work") / output.filename());
    } else {
      work = ProductionWork(output);
      auto_work = true;
    }
  }
#endif
  const HardwareProfile hw = RefreshHardwareProfile();
  const auto state_path = work / "state.json";
  const bool fresh = !fs::exists(state_path);
#ifdef GEOSUN_DELIVERY_MODE
  fs::path delivery_pending = output;
  delivery_pending += ".pending";
  if (!fresh || fs::exists(output))
    throw std::runtime_error("Output already exists; choose a new output directory");
  if (fs::exists(delivery_pending))
    throw std::runtime_error("Pending output directory already exists; choose a new output directory");
#else
  if (fresh && !inputs)
    throw std::invalid_argument(
        "A new run needs --project or --camera-calib, --images, --camera-pos, --pos, --pos-enh "
        "and --las");
  if (fresh && output.empty())
    throw std::invalid_argument("Missing --output");
  const auto saved = fresh ? Json() : ReadJson(state_path);
  if (!inputs)
    inputs = SceneInputs::FromJson(saved.at("scene").at("inputs"));
  if (output.empty()) {
    if (!saved.contains("output"))
      throw std::runtime_error("Work directory has no recorded output; specify --output");
    output = NormalizeDirectory(fs::u8path(saved.at("output").get<std::string>()));
  }
#endif
  ValidateDeliveryPaths(*inputs, work, output);
  auto verify_fresh_work_dir = [&]() {
    if (fs::is_directory(work)) {
      for (const auto& entry : fs::directory_iterator(work)) {
        const auto name = entry.path().filename();
        if (name != ".lock" && name != "state.json.writing")
          throw std::runtime_error(
              "Work directory contains existing files. Choose a new directory.");
      }
    }
  };
  // A finished production run leaves no work directory; do not repeat it over its delivery.
  if (fresh && fs::exists(output))
    throw std::runtime_error("Output already exists; choose a new output directory");
  // A production run will remove its work directory. Do not adopt existing files as fresh work.
  if (fresh)
    verify_fresh_work_dir();
  bool debug = false, finished = false;
#ifdef GEOSUN_DELIVERY_MODE
  struct DeliveryScratchCleanup {
    const fs::path& work;
    const fs::path& pending;
    bool& finished;
    bool armed = false;
    ~DeliveryScratchCleanup() {
      if (armed && !finished) {
        std::error_code ec;
        fs::remove_all(work, ec);
        fs::remove_all(pending, ec);
      }
    }
  } delivery_cleanup{work, delivery_pending, finished, false};
#endif
  Json summary;
  const auto started = Clock::now();
#ifdef GEOSUN_DELIVERY_MODE
  DeliveryLog("Preprocessing started");
#endif
  {
    fs::create_directories(work);
    WorkLock lock(work);
#ifdef GEOSUN_DELIVERY_MODE
    if (fs::exists(state_path) || fs::exists(output))
      throw std::runtime_error("Output already exists; choose a new output directory");
    if (fs::exists(delivery_pending))
      throw std::runtime_error(
          "Pending output directory already exists; choose a new output directory");
    verify_fresh_work_dir();
    delivery_cleanup.armed = true;
#else
    if (fresh) {
      if (fs::exists(state_path) || fs::exists(output))
        throw std::runtime_error("Output already exists; choose a new output directory");
      verify_fresh_work_dir();
    }
#endif
    WorkState state{state_path, Json::object()};
    if (fs::exists(state.path))
      state.value = ReadJson(state.path);
#ifdef GEOSUN_DELIVERY_MODE
    auto settings = Settings({});
    const std::string requested = "all";
#else
    auto settings = args.Get("--config").empty()
                        ? (state.value.empty() ? Settings({}) : state.value.at("settings"))
                        : Settings(args.Path("--config"));
    const auto requested = args.Get("--stage", args.command == "prepare" ? "prepare" : "all");
#endif
    const Scene scene = ReadScene(*inputs);
    ReadSceneLas(scene);
    const auto prepared = scene.ToJson();
    if (state.value.empty()) {
      state.value = {{"settings", settings}, {"scene", prepared}, {"stages", Json::object()}};
    } else if (state.value.at("scene") != prepared || state.value.at("settings") != settings)
      throw std::runtime_error("Inputs/settings changed; choose a new work directory");
    const int resolved_workers = ResolveWorkers(settings.at("workers").get<int>(), hw);
    const int resolved_ba_workers = ResolveBaWorkers(settings.at("ba_workers").get<int>(), hw);
    Log("HardwareProfile: cpu=" + std::to_string(hw.physical_cores) + "C/" +
        std::to_string(hw.logical_cores) + "T, ram=" +
        std::to_string(hw.avail_ram_bytes >> 20) + "/" +
        std::to_string(hw.total_ram_bytes >> 20) + " MiB, gpu[" +
        std::to_string(hw.gpu_index) + "]=" + std::to_string(hw.gpu_sm_count) + " SMs (sm_" +
        std::to_string(hw.gpu_sm_arch) + "), vram=" +
        std::to_string(hw.gpu_free_vram_bytes >> 20) + "/" +
        std::to_string(hw.gpu_total_vram_bytes >> 20) + " MiB, workers=" +
        std::to_string(resolved_workers) + ", ba_workers=" +
        std::to_string(resolved_ba_workers));
    const auto root = args.Get("--models").empty()
                          ? (state.value.contains("models")
                                 ? fs::u8path(state.value.at("models").get<std::string>())
                                 : DefaultModels())
                          : args.Path("--models");
    const auto stages = Stages(settings, requested);
    // Only runs that reach the export need the geometry engine; fail before reconstruction.
    if (requested == "all" || requested == "export")
      ResolveSupervisionModels(delivery.supervision, root);
#ifdef GEOSUN_DELIVERY_MODE
    debug = false;
#else
    debug = args.Get("--debug") == "true" || state.value.value("debug", false);
#endif
    const bool output_changed =
        !state.value.empty() && state.value.contains("output") &&
        state.value.at("output").is_string() &&
        !PathEqualIgnoreCase(
            NormalizeDirectory(fs::u8path(state.value.at("output").get<std::string>())), output);
    if (output_changed && state.value.contains("stages") && state.value.at("stages").is_object())
      state.value["stages"].erase("export");
    state.value["debug"] = debug;
    state.value["output"] = output.u8string();
    state.value["status"] = "running";
    state.value["runtime"] = RuntimeJson(hw, resolved_workers, resolved_ba_workers);
#ifndef GEOSUN_DELIVERY_MODE
    state.value["build"] = BuildInfo();
#endif
    state.value["error"] = nullptr;
    state.Save();
    std::string active_stage;
    try {
      if (!state.value.at("stages").contains("prepare"))
        WriteJson(work / "scene.json", prepared);
      std::vector<std::string> run_stages;
      for (const auto& stage : stages) {
        if (requested == "all" || stage == requested)
          run_stages.push_back(stage);
      }
      const size_t total_stages = run_stages.size();
#ifdef GEOSUN_DELIVERY_MODE
      std::vector<std::string> step_labels;
      step_labels.reserve(total_stages);
      for (size_t i = 0; i < total_stages; ++i)
        step_labels.push_back("step_" + std::to_string(i + 1));
      WriteProgressLine(progress_file,
                        {{"type", "plan"}, {"stages", step_labels}, {"stage_count", total_stages}});
#else
      WriteProgressLine(progress_file,
                        {{"type", "plan"}, {"stages", run_stages}, {"stage_count", total_stages}});
#endif
      uint64_t total_scene_jpeg_bytes = 0;
      if (requested == "all") {
        for (const auto& img : scene.images) {
          if (img.source_file.is_object() && img.source_file.contains("size_bytes") &&
              img.source_file.at("size_bytes").is_number_unsigned()) {
            total_scene_jpeg_bytes += img.source_file.at("size_bytes").get<uint64_t>();
          }
        }
      }
      const uint64_t raw_jpeg_budget = hw.HostCacheBudgetBytes() / 2;
      const bool enable_raw_jpeg_cache =
          requested == "all" && total_scene_jpeg_bytes > 0 &&
          total_scene_jpeg_bytes <= raw_jpeg_budget;
      std::unique_ptr<ScopedRawJpegCache> scoped_jpeg_cache;
      if (enable_raw_jpeg_cache) {
        scoped_jpeg_cache = std::make_unique<ScopedRawJpegCache>(raw_jpeg_budget);
        Log("Raw JPEG byte cache enabled: scene=" +
            std::to_string(total_scene_jpeg_bytes >> 20) + " MiB, budget=" +
            std::to_string(raw_jpeg_budget >> 20) + " MiB");
      }
      size_t stage_idx = 0;
      for (const auto& stage : stages) {
        if (requested != "all" && stage != requested)
          continue;
        ++stage_idx;
#ifdef GEOSUN_DELIVERY_MODE
        const std::string reported_stage = "step_" + std::to_string(stage_idx);
        active_stage = reported_stage;
#else
        const std::string& reported_stage = stage;
        active_stage = stage;
#endif
        auto& completed = state.value.at("stages");
        if (stage != "prepare") {
          const auto& previous = *(std::find(stages.begin(), stages.end(), stage) - 1);
          if (!completed.contains(previous))
            throw std::runtime_error("Run prerequisite stage");
          Verify(work, completed.at(previous).at("files"));
          // SfM repair rounds run the matcher again with the recorded models.
          if (stage == "masks" || stage == "features" || stage == "matches" ||
              (stage == "sfm" && settings.at("sfm_repair_rounds").get<int>() > 0))
            RecordModels(state, root);
        }
#ifdef GEOSUN_DELIVERY_MODE
        DeliveryLog("Step " + std::to_string(stage_idx) + "/" + std::to_string(total_stages) +
                    " started");
#else
        Log("Stage: " + stage);
#endif
        state.value["active_stage"] = stage;
        state.Save();
        WriteProgressLine(progress_file, {{"type", "stage_start"},
                                          {"stage", reported_stage},
                                          {"stage_index", stage_idx},
                                          {"stage_count", total_stages}});
        const auto begin = Clock::now();
        if ((stage == "matches" || stage == "sfm") && completed.contains("matches") &&
            completed.at("matches").value("repair_in_progress", false)) {
          Log("Recovering interrupted match repair archive");
          (void)IndexMatchArchive(MatchesPath(work), true);
          const auto profile_path = work / "cache/matches_profile.json";
          completed["matches"]["files"] =
              Inventory(work, {MatchesPath(work), work / "cache/pairs.json", profile_path});
          completed["matches"].erase("repair_in_progress");
          state.Save();
        }
        if (completed.contains(stage) && !(stage == "export" && output_changed)) {
          Verify(work, completed.at(stage).at("files"));
          if (stage == "export")
            ExportSelected(scene, work, output, delivery, resolved_workers);
          Log("Reused " + stage);
          WriteProgressLine(progress_file, {{"type", "stage_done"},
                                            {"stage", reported_stage},
                                            {"stage_index", stage_idx},
                                            {"stage_count", total_stages},
                                            {"reused", true},
                                            {"seconds", Seconds(begin)}});
          continue;
        }
        const auto products = RunStage(stage, scene, work, root, settings, output, delivery, state,
                                       hw, resolved_workers, resolved_ba_workers);
        const double elapsed = Seconds(begin);
        state.value["stages"][stage] = {{"seconds", elapsed},
                                        {"files", Inventory(work, products)}};
        state.Save();
#ifdef GEOSUN_DELIVERY_MODE
        DeliveryLog("Step " + std::to_string(stage_idx) + "/" + std::to_string(total_stages) +
                    " completed (" + FormatSec1(elapsed) + " s)");
#else
        Log(stage + ": completed in " + std::to_string(elapsed) + " s");
#endif
        WriteProgressLine(progress_file, {{"type", "stage_done"},
                                          {"stage", reported_stage},
                                          {"stage_index", stage_idx},
                                          {"stage_count", total_stages},
                                          {"reused", false},
                                          {"seconds", elapsed}});
      }
      state.value["status"] = state.value.at("stages").contains("export") ? "completed" : "ready";
      state.value["active_stage"] = nullptr;
      state.value["last_invocation_seconds"] = Seconds(started);
      state.value["resources"] = Resources();
      state.Save();
      WriteProgressLine(progress_file,
                        {{"type", "completed"}, {"output", output.u8string()}});
    } catch (const std::exception& e) {
      WriteProgressLine(progress_file,
                        {{"type", "failed"}, {"stage", active_stage}, {"error", e.what()}});
      state.value["status"] = "failed";
      state.value["error"] = e.what();
      state.Save();
      throw;
    }
    finished = state.value.at("status") == "completed";
    summary = {{"status", state.value.at("status")},
               {"registration", state.value.value("registration", Json(nullptr))}};
  }
  // The lock is released; only an auto-created production work directory is removed on completion.
  if (finished && !debug && auto_work) {
    RemoveAll(work);
    Log("Removed work directory " + work.u8string());
  }
#ifdef GEOSUN_DELIVERY_MODE
  DeliveryLog("Preprocessing completed (" + FormatSec1(Seconds(started)) + " s)");
  (void)summary;
#else
  summary["output"] = output.u8string();
  summary["work"] = debug || !finished ? Json(work.u8string()) : Json(nullptr);
  summary["seconds"] = Seconds(started);
  std::cout << summary.dump() << '\n';
#endif
}
void Export(const Arguments& args) {
  args.Validate(WithDeliveryOptions({"--work", "--output", "--gpu"}));
  SelectCudaDeviceFromArgs(args, 80);
  const HardwareProfile hw = RefreshHardwareProfile();
  auto delivery = ParseDelivery(args);
  const auto work = args.Path("--work");
  if (!fs::is_regular_file(work / "scene.json"))
    throw std::runtime_error("Not a work directory (no scene.json): " + work.u8string());
  WorkLock lock(work);
  const auto state = ReadJson(work / "state.json");
  const int configured_workers =
      state.contains("settings") && state.at("settings").contains("workers")
          ? state.at("settings").at("workers").get<int>()
          : 0;
  const int resolved_workers = ResolveWorkers(configured_workers, hw);
  ResolveSupervisionModels(delivery.supervision, RecordedModels(state));
  if (!state.at("stages").contains("cleanup"))
    throw std::runtime_error("Run prerequisite stage: cleanup");
  Verify(work, state.at("stages").at("cleanup").at("files"));
  const auto scene = Scene::FromJson(ReadJson(work / "scene.json"));
  const auto output = NormalizeDirectory(args.Path("--output"));
  ValidateDeliveryPaths(scene, work, output);
  // The ECEF frame conversion is refitted from the navigation file: it must be the one reconstructed.
  if (ReadScene(scene).ToJson() != scene.ToJson())
    throw std::runtime_error("Source inputs changed; reconstruct in a new work directory");
  std::cout << ExportSelected(scene, work, output, delivery, resolved_workers).dump() << '\n';
}
}  // namespace geosun
