#include "export/bundle_export.h"
#include "core/image_ops.h"
#include "io/cache.h"
#include "io/colmap.h"
#include "io/crop.h"
#include "io/las.h"
#include "io/scene.h"
#include "io/scene_bundle.h"
#include "geometry/photometric.h"
#include "geometry/static_masks.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>

namespace geosun {
namespace {
void ApplyRoiCropBoxToBundle(const Json& init, SceneBundle& bundle) {
  if (!init.is_object() || !init.contains("roi_cropbox") || !init.at("roi_cropbox").is_object())
    return;
  const auto& roi = init.at("roi_cropbox");
  if (!roi.contains("min") || !roi.contains("max") || !roi.at("min").is_array() ||
      !roi.at("max").is_array() || roi.at("min").size() != 3 || roi.at("max").size() != 3)
    return;
  for (size_t i = 0; i < 3; ++i) {
    bundle.cropbox[i] = roi.at("min")[i].get<double>();
    bundle.cropbox[i + 3] = roi.at("max")[i].get<double>();
  }
  bundle.flags |= SceneBundle::kFlagHasCropbox;
  if (roi.contains("rotation_deg") && roi.at("rotation_deg").is_array() &&
      roi.at("rotation_deg").size() == 3) {
    std::array<double, 3> rot{};
    for (size_t i = 0; i < 3; ++i)
      rot[i] = roi.at("rotation_deg")[i].get<double>();
    if (std::abs(rot[0]) > 1e-4 || std::abs(rot[1]) > 1e-4 || std::abs(rot[2]) > 1e-4) {
      bundle.cropbox_rotation = rot;
      bundle.flags |= SceneBundle::kFlagHasCropboxRotation;
    }
  }
}

// Masks with the people that are persistent in the scene made static again (see StaticMasks),
// cached in the work directory beside the masks they come from. When keep_cache is non-null and
// a fresh cache had to be built, transfers ownership to keep_cache for supervision projection.
fs::path BuildStaticMasks(const Scene& scene, const Reconstruction& selected,
                          const ShutterMotion* motion, const fs::path& work, const Json& report,
                          int cache_mb, std::unique_ptr<LasSurfelCache>* keep_cache = nullptr,
                          bool save_rgb = false,
                          std::promise<std::shared_ptr<const LasReachData>>* reach_promise = nullptr) {
  const auto source = work / "cache/masks", target = work / "cache/static_masks";
  Json inputs = Json::object();
  for (const auto& image : scene.images)
    if (selected.images[image.id].registered)
      inputs[image.name] = FileMetadata(source / (std::to_string(image.id) + ".png"));
  Json request = {{"las_file", FileMetadata(scene.las)},
                  {"model_file", FileMetadata(SelectedModelPath(work, report))},
                  {"rules", StaticMaskRules()},
                  {"masks", inputs}};
  if (motion)
    request["motion_file"] = FileMetadata(work / "cache/shutter.json");
  if (fs::is_regular_file(target / "static_masks.json") &&
      ReadJson(target / "static_masks.json").at("request") == request)
    return target;
  if (FileMetadata(scene.las) != scene.sources.at("las"))
    throw std::runtime_error("LAS changed since reconstruction; choose a new work directory");
  auto pending = target;
  pending += ".pending";
  ArchiveInterrupted(pending);
  fs::create_directories(pending);
  const auto header = ReadSceneLas(scene);
  auto surfel_cache = std::make_unique<LasSurfelCache>(
      scene.las, header, work / "cache", cache_mb, &selected, save_rgb, reach_promise);
  const auto result =
      StaticMasks(scene, selected, motion, header, *surfel_cache,
                  [&](uint32_t id) { return source / (std::to_string(id) + ".png"); },
                  [&](uint32_t id) { return pending / (std::to_string(id) + ".png"); });
  if (keep_cache)
    *keep_cache = std::move(surfel_cache);
  else
    surfel_cache->Finish();
  WriteJson(pending / "static_masks.json", {{"request", request}, {"result", result}});
  RemoveAll(target);
  PublishDirectory(pending, target);
  return target;
}
}  // namespace

Json ExportBundle(const Scene& scene, const Reconstruction& selected, const fs::path& work,
                  const fs::path& output, bool include_ply, double voxel, const Json& report,
                  const SupervisionOptions& supervision_options, bool crop,
                  uint64_t ply_max_points) {
  if (ply_max_points < 1)
    throw std::invalid_argument("ply_max_points must be >= 1");
  // A rolling-shutter corrected model describes photos at its reference poses; they are delivered
  // original, with the readout motion beside the model.
  const bool rolling = report.contains("shutter") && report.at("shutter").value("used", false);
  auto masks = work / "cache/masks";
  auto step = Clock::now();
  const auto timed = [&](const char* name) {
    (void)name;
    Log(std::string("Export ") + name + ": " + std::to_string(Seconds(step)) + " s");
    step = Clock::now();
  };
  ShutterMotion motion;
  if (rolling)
    motion =
        MotionFromJson(ReadJson(work / "cache/shutter.json").at("motion"), selected.images.size());
  // A cropped delivery keeps each lens's valid domain: photos are cut losslessly on the JPEG MCU
  // grid and the readout motion is rescaled to the cropped readout axis.
  auto options = supervision_options;
  std::unique_ptr<LasSurfelCache> surfel_cache;
  std::promise<std::shared_ptr<const LasReachData>> reach_promise;
  std::future<std::shared_ptr<const LasReachData>> reach_future = reach_promise.get_future();
  std::promise<std::optional<RoiCropBox>> roi_promise;
  std::shared_future<std::optional<RoiCropBox>> roi_future = roi_promise.get_future().share();
  // Static masks use the LAS nearest-depth surfel projection; keep the cache to also project
  // supervision LAS depths before MoGe-2 loads on the GPU, and hand off kept reach points to
  // ExportLasPly so the LAS file is read once on disk.
  Json static_request = nullptr;
  Json static_summary;
  struct CalibratedPhoto {
    double ev = 0.0;
    double pixel_ev_shift = 0.0;
    double residual_ev = 0.0;
    std::array<double, 3> wb_gains{1.0, 1.0, 1.0};
    double blur_weight = 1.0;
  };
  bool photometric_calibrated = false;
  bool wb_calibrated = false;
  double exposure_ref_ev = 0.0;
  std::string homog_mode = "safe_bounded";
  std::array<std::array<std::array<double, 3>, 3>, 2> vig_coeffs_rgb{};
  std::unordered_map<uint32_t, CalibratedPhoto> calibrated_photos;
  std::unordered_map<uint32_t, double> blur_weights;
  if (options.enabled && options.static_masks) {
    masks = BuildStaticMasks(scene, selected, rolling ? &motion : nullptr, work, report,
                             options.cache_mb, &surfel_cache, include_ply,
                             include_ply ? &reach_promise : nullptr);
    static_request = {{"rules", StaticMaskRules()},
                      {"file", FileMetadata(masks / "static_masks.json")}};
    static_summary = ReadJson(masks / "static_masks.json").at("result");
    if (static_summary.contains("photometric") &&
        static_summary.at("photometric").contains("exposure") &&
        static_summary.at("photometric").at("exposure").value("calibrated", false) &&
        static_summary.contains("exposure_ev")) {
      const auto& pm = static_summary.at("photometric");
      photometric_calibrated = true;
      exposure_ref_ev = pm.at("exposure").value("reference_ev", 0.0);
      if (pm.contains("white_balance"))
        wb_calibrated = pm.at("white_balance").value("calibrated", false);
      if (pm.contains("homogenization"))
        homog_mode = pm.at("homogenization").value("mode", std::string("safe_bounded"));
      if (pm.contains("vignetting_coeffs_rgb") && pm.at("vignetting_coeffs_rgb").size() == 2) {
        for (size_t c = 0; c < 2; ++c)
          for (size_t ch = 0; ch < 3; ++ch)
            for (size_t k = 0; k < 3; ++k)
              vig_coeffs_rgb[c][ch][k] = pm.at("vignetting_coeffs_rgb")[c][ch][k].get<double>();
      }
      if (static_summary.contains("blur_weights")) {
        for (const auto& bw_item : static_summary.at("blur_weights")) {
          blur_weights.emplace(bw_item.at("image_index").get<uint32_t>(),
                               bw_item.at("blur_weight").get<double>());
        }
      }
      for (const auto& item : static_summary.at("exposure_ev")) {
        CalibratedPhoto cp;
        const uint32_t img_idx = item.at("image_index").get<uint32_t>();
        cp.ev = item.at("ev").get<double>();
        cp.pixel_ev_shift = item.value("pixel_ev_shift", 0.0);
        cp.residual_ev = item.value("residual_ev", cp.ev);
        if (item.contains("wb_gains") && item.at("wb_gains").size() == 3) {
          for (int ch = 0; ch < 3; ++ch)
            cp.wb_gains[size_t(ch)] = item.at("wb_gains")[size_t(ch)].get<double>();
        }
        cp.blur_weight = item.value("blur_weight", 1.0);
        if (const auto bw_it = blur_weights.find(img_idx); bw_it != blur_weights.end())
          cp.blur_weight = bw_it->second;
        calibrated_photos.emplace(img_idx, cp);
      }
    }
    static_summary.erase("component_rows");
    static_summary.erase("exposure_ev");
    static_summary.erase("blur_weights");
    options.fuse_moge_sky = options.enabled && options.static_masks &&
                            static_summary.contains("sky") &&
                            static_summary.at("sky").value("kept", false);
    options.ignore_out_of_box = options.enabled && options.static_masks && include_ply;
    timed("static masks");
  }
  // Photos and masks are independent files; cap at 16 so concurrent LAS PLY export is not starved.
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  std::vector<const Exposure*> registered;
  for (const auto& e : scene.images)
    if (selected.images[e.id].registered)
      registered.push_back(&e);
  std::optional<std::array<CropWindow, 2>> windows;
  if (crop) {
    std::vector<int> mcus(registered.size());
    ParallelFor(registered.size(), workers, 8,
                [&](size_t i) { mcus[i] = JpegMcuSize(registered[i]->source); });
    int mcu = 0;
    for (const int size : mcus)
      mcu = std::max(mcu, size);
    windows = ValidDomainCrop(scene, selected, masks, rolling ? motion.axis : 1, mcu, workers,
                              static_summary.is_null() ? nullptr : &static_summary);
    options.crop = windows;
    timed("crop windows");
  }
  Json request = {{"static_masks", static_request},
                  {"scene_file", FileMetadata(work / "scene.json")},
                  {"model_file", FileMetadata(SelectedModelPath(work, report))},
                  {"include_ply", include_ply},
                  {"voxel", voxel}};
  if (rolling)
    request["rolling_shutter"] = {{"motion_file", FileMetadata(work / "cache/shutter.json")},
                                  {"photos", "original"}};
  if (windows)
    request["crop"] = {{"mode", "valid_domain"},
                       {"windows", {(*windows)[0].ToJson(), (*windows)[1].ToJson()}}};
  if (photometric_calibrated)
    request["photometric_normalization"] = {{"enabled", true},
                                            {"version", 7},
                                            {"mode", homog_mode},
                                            {"jpeg_quality", 97},
                                            {"vignetting_corrected", true},
                                            {"vignetting_rgb", true},
                                            {"soft_highlight_knee", 0.92},
                                            {"white_balance_corrected", wb_calibrated},
                                            {"reference_ev", exposure_ref_ev},
                                            {"photometric_weights",
                                             {{"enabled", true},
                                              {"storage", "manifest_scalar"}}}};
  if (include_ply)
    request["ply_filter"] = {{"max_range_m", 50.0},
                             {"max_points", ply_max_points},
                             {"adaptive_near_voxel", true},
                             {"importance_subsampling", true}};
  if (options.enabled)
    request["supervision"] = SupervisionRequest(scene, selected, masks, options, rolling);
  if (options.debug_png)
    request["debug_png"] = true;
  timed("request");
  if (fs::exists(output)) {
#ifdef GEOSUN_DELIVERY_MODE
    throw std::runtime_error("Output directory already exists; choose a new output");
#else
    if (!fs::is_regular_file(output / "manifest.json") ||
        ReadJson(output / "manifest.json").at("request") != request)
      throw std::runtime_error("Output exists with different inputs; choose a new output");
    return CheckBundle(output);
#endif
  }
  // Delivery copies the original files, so they must still be the ones reconstructed.
  for (const auto& e : scene.images)
    if (selected.images[e.id].registered && FileMetadata(e.source) != e.source_file)
      throw std::runtime_error("Source image changed since reconstruction: " + e.name);
  if ((include_ply || options.enabled) && FileMetadata(scene.las) != scene.sources.at("las"))
    throw std::runtime_error("LAS changed since reconstruction; choose a new work directory");
  auto pending = output;
  pending += ".pending";
  ArchiveInterrupted(pending);
  fs::create_directories(pending / "sparse/0");
  timed("source checks");
  const auto original = rolling ? OriginalPhotoObservations(selected, motion, 8) : selected;
  const ShutterMotion uncropped_motion = motion;
  if (windows && rolling)
    motion = CropMotion(motion, original, *windows);
  const auto model = windows ? CropModel(original, *windows, rolling ? &motion : nullptr) : original;
  WriteColmap(pending / "sparse/0", scene, model);
  timed("model");
  const bool supervision_writes_masks =
      options.enabled && (options.fuse_moge_sky || options.ignore_out_of_box);
  const size_t registered_count = registered.size();
  const auto cap_resolver = [registered_count, ply_max_points](uint64_t geom_points) -> uint64_t {
    const uint64_t cap_geom =
        geom_points > 0 ? static_cast<uint64_t>(std::llround(3.0 * static_cast<double>(geom_points)))
                        : ply_max_points;
    const uint64_t cap_views =
        static_cast<uint64_t>(std::max<size_t>(1, registered_count)) * 12000ULL;
    const uint64_t demand = std::min(cap_geom, cap_views);
    const uint64_t scaled =
        static_cast<uint64_t>(std::llround(0.75 * static_cast<double>(demand)));
    return std::clamp<uint64_t>(scaled, std::min<uint64_t>(100000ULL, ply_max_points),
                                ply_max_points);
  };
  const int ply_workers =
      include_ply ? std::clamp(int(std::thread::hardware_concurrency()) / 3, 4, 8) : 1;
  const fs::path diffuse_views_path = masks / "diffuse_views.bin";
  const bool run_recolor =
      include_ply && photometric_calibrated && fs::is_regular_file(diffuse_views_path);
  struct RoiPromiseGuard {
    std::promise<std::optional<RoiCropBox>>& promise;
    bool fulfilled = false;
    void Fulfill(std::optional<RoiCropBox> value) {
      if (!fulfilled) {
        fulfilled = true;
        promise.set_value(std::move(value));
      }
    }
    ~RoiPromiseGuard() { Fulfill(std::nullopt); }
  };
  struct LasInitResult {
    Json init = nullptr;
    std::vector<uint8_t> vertices_buf;
  };
  // Declare initialization_job before las_proj_job so las_proj_job unwinds (and fulfills
  // reach_promise) before initialization_job joins.
  std::future<LasInitResult> initialization_job;
  struct JoinInitialization {
    std::future<LasInitResult>& job;
    ~JoinInitialization() {
      if (job.valid())
        job.wait();
    }
  } join_initialization{initialization_job};
  std::future<SupervisionLasProjections> las_proj_job;
  struct JoinLasProj {
    std::future<SupervisionLasProjections>& job;
    ~JoinLasProj() {
      if (job.valid())
        job.wait();
    }
  } join_las_proj{las_proj_job};
  const bool need_reach_from_proj = include_ply && !surfel_cache;
  if (!options.enabled || !include_ply)
    reach_promise.set_value(nullptr);
  if (options.enabled)
    las_proj_job = std::async(std::launch::async, [&] {
      struct ReachPromiseGuard {
        std::promise<std::shared_ptr<const LasReachData>>& promise;
        bool active = false;
        ~ReachPromiseGuard() {
          if (active) {
            try {
              promise.set_value(nullptr);
            } catch (...) {
            }
          }
        }
      } reach_guard{reach_promise, need_reach_from_proj};
      auto res = PrepareSupervisionLasProjections(
          scene, model, pending, options, rolling ? &motion : nullptr, surfel_cache.get(),
          need_reach_from_proj, need_reach_from_proj ? &reach_promise : nullptr);
      reach_guard.active = false;
      return res;
    });
  if (include_ply)
    initialization_job = std::async(std::launch::async, [&] {
      RoiPromiseGuard roi_guard{roi_promise};
      LasInitResult res;
      {
        const auto reach_data = reach_future.get();
        res.init = ExportLasPly(
            scene.las, ReadSceneLas(scene), pending / "sparse/0/points3D.ply", voxel, &model,
            cap_resolver, [&](const RoiCropBox& box) { roi_guard.Fulfill(box); },
            reach_data.get(), ply_workers, run_recolor ? &res.vertices_buf : nullptr);
      }
      roi_guard.Fulfill(std::nullopt);
      return res;
    });
  else
    roi_promise.set_value(std::nullopt);
  const bool debug_png = options.debug_png;
  for (const auto* e : registered) {
    fs::create_directories((pending / "images" / fs::u8path(e->name)).parent_path());
    if (debug_png)
      fs::create_directories((pending / "masks" / fs::u8path(e->name + ".png")).parent_path());
  }
  std::array<VignettingLut, 2> vig_luts;
  std::array<VignettingMap, 2> vig_maps;
  if (photometric_calibrated) {
    for (int c = 0; c < 2; ++c) {
      vig_luts[size_t(c)] = BuildVignettingLut(selected.cameras[c], vig_coeffs_rgb[size_t(c)]);
      const std::optional<CropWindow> win =
          windows ? std::optional<CropWindow>((*windows)[c]) : std::nullopt;
      vig_maps[size_t(c)] = BuildVignettingMap(selected.cameras[c], vig_coeffs_rgb[size_t(c)], win,
                                               &vig_luts[size_t(c)]);
    }
  }
  const int photo_workers =
      (include_ply || options.enabled) ? std::max(1, std::min(workers - 4, 10)) : workers;
  std::vector<Json> rows(registered.size());
  ParallelFor(registered.size(), photo_workers, 1, [&](size_t i) {
    const auto& e = *registered[i];
    const auto destination = pending / "images" / fs::u8path(e.name);
    const auto mask = pending / "masks" / fs::u8path(e.name + ".png");
    const auto source_mask = masks / (std::to_string(e.id) + ".png");
    const auto cal_it = calibrated_photos.find(e.id);
    if (cal_it != calibrated_photos.end()) {
      const auto& cp = cal_it->second;
      PhotometricCorrection corr;
      corr.source_camera = selected.cameras[e.camera];
      corr.vig_coeffs_rgb = vig_coeffs_rgb[e.camera];
      corr.wb_gains = cp.wb_gains;
      corr.pixel_ev_shift = cp.pixel_ev_shift;
      const std::optional<CropWindow> win =
          windows ? std::optional<CropWindow>((*windows)[e.camera]) : std::nullopt;
      ExportNormalizedJpeg(e.source, destination, win, corr, 97, &vig_luts[e.camera],
                           &vig_maps[e.camera]);
      if (debug_png && !supervision_writes_masks) {
        if (win)
          CropMask(source_mask, mask, *win);
        else
          fs::copy_file(source_mask, mask);
      }
      if (FileMetadata(e.source) != e.source_file)
        throw std::runtime_error("Source image changed while normalizing: " + e.name);
    } else if (windows) {
      CropJpeg(e.source, destination, (*windows)[e.camera]);
      if (debug_png && !supervision_writes_masks)
        CropMask(source_mask, mask, (*windows)[e.camera]);
      if (FileMetadata(e.source) != e.source_file)
        throw std::runtime_error("Source image changed while cropping: " + e.name);
    } else {
      fs::copy_file(e.source, destination);
      if (fs::file_size(destination) != e.source_file.at("size_bytes").get<uint64_t>())
        throw std::runtime_error("Source image changed while copying: " + e.name);
      if (debug_png && !supervision_writes_masks)
        fs::copy_file(source_mask, mask);
    }
    rows[i] = {{"image_index", e.id},
               {"name", e.name},
               {"camera", e.camera},
               {"mask_size", (debug_png && !supervision_writes_masks) ? fs::file_size(mask) : uint64_t(0)},
               {"image_size", fs::file_size(destination)}};
    if (photometric_calibrated) {
      double bw = 1.0;
      if (const auto bw_it = blur_weights.find(e.id); bw_it != blur_weights.end())
        bw = bw_it->second;
      else if (cal_it != calibrated_photos.end())
        bw = cal_it->second.blur_weight;
      rows[i]["blur_weight"] = bw;
    }
    if (cal_it != calibrated_photos.end()) {
      const auto& cp = cal_it->second;
      rows[i]["residual_ev"] = cp.residual_ev;
      rows[i]["raw_relative_ev"] = cp.ev;
      rows[i]["pixel_ev_shift"] = cp.pixel_ev_shift;
      rows[i]["wb_gains"] = {cp.wb_gains[0], cp.wb_gains[1], cp.wb_gains[2]};
    }
  });
  Json photos = Json::array();
  for (auto& row : rows)
    photos.push_back(std::move(row));
  timed("photos and masks");
  Json supervision = nullptr;
  std::optional<SupervisionLasProjections> precomputed_las;
  std::unordered_map<uint32_t, std::pair<uint64_t, uint32_t>> pack_index;
  std::atomic<uint64_t> mask_only_four_band_pixels{0};
  std::optional<MonoDepth320Cache> mono_depth_cache;
  if (options.enabled) {
    precomputed_las.emplace(las_proj_job.get());
    surfel_cache.reset();
    std::optional<Reconstruction> visual_sfm_model;
    if (report.value("selected_model", std::string()) == "cleaned" &&
        report.contains("cleanup") && report.at("cleanup").is_object() &&
        report.at("cleanup").value("used", true)) {
      const std::string src = report.at("cleanup").value("source_model", std::string());
      if (src == "shutter" || src == "aligned") {
        const fs::path src_path = work / "cache" / (src + ".bin");
        if (fs::is_regular_file(src_path)) {
          visual_sfm_model.emplace(ReadModel(src_path));
        } else {
#ifndef GEOSUN_DELIVERY_MODE
          Log("Warning: pre-cleanup model cache missing (" + src_path.string() +
              "); falling back to delivered model for visual SfM depth anchors");
#endif
        }
      }
    }
    if (run_recolor)
      mono_depth_cache.emplace();
    supervision = ExportSupervision(
        scene, model, masks, pending, options, rolling ? &motion : nullptr, nullptr,
        [roi_future]() { return roi_future.get(); }, &*precomputed_las,
        std::move(visual_sfm_model), mono_depth_cache ? &*mono_depth_cache : nullptr);
    supervision["photometric_weights"] = {{"enabled", photometric_calibrated},
                                          {"storage", "manifest_scalar"}};
    for (const auto& row : supervision.at("images")) {
      pack_index.emplace(row.at("image_index").get<uint32_t>(),
                         std::make_pair(row.at("pack_offset").get<uint64_t>(),
                                        row.at("pack_bytes").get<uint32_t>()));
    }
#ifndef GEOSUN_DELIVERY_MODE
    WriteJson(pending / "supervision.json", supervision);
#endif
  } else {
    SupervisionPackWriter pack_writer(pending / "supervision.pack",
                                      static_cast<uint32_t>(registered.size()));
    constexpr size_t kMaskPackBatch = 32;
    for (size_t batch_start = 0; batch_start < registered.size(); batch_start += kMaskPackBatch) {
      const size_t batch_count = std::min(kMaskPackBatch, registered.size() - batch_start);
      std::vector<std::vector<uint8_t>> encoded(batch_count);
      ParallelFor(batch_count, workers, 1, [&](size_t j) {
        const size_t idx = batch_start + j;
        const auto& e = *registered[idx];
        Image raw = ReadImage(masks / (std::to_string(e.id) + ".png"), ImageReadMode::Gray);
        if (windows) {
          const auto& w = (*windows)[e.camera];
          raw = Crop(raw, Rect{w.x, w.y, w.width, w.height});
        }
        const auto& cam = model.cameras[e.camera];
        if (raw.Empty() || raw.type != PixelType::U8 || raw.channels != 1 ||
            raw.width != cam.width || raw.height != cam.height)
          throw std::runtime_error("Mask dimensions differ from camera for " + e.name);
        SupervisionChunkData chunk;
        chunk.image_id = static_cast<uint32_t>(idx + 1);
        chunk.mask_w = static_cast<uint16_t>(cam.width);
        chunk.mask_h = static_cast<uint16_t>(cam.height);
        chunk.channels = kPackChannelMask;
        const uint8_t* mptr = raw.Data<uint8_t>();
        const size_t mn = raw.Pixels();
        uint64_t local_four_band = 0;
        for (size_t k = 0; k < mn; ++k) {
          const MaskBand band = MaskByteToBand(mptr[k], true);
          if (band == kMaskSky || band == kMaskTransition)
            ++local_four_band;
        }
        if (local_four_band > 0)
          mask_only_four_band_pixels.fetch_add(local_four_band, std::memory_order_relaxed);
        chunk.mask_packed = PackMaskBands2Bit(mptr, mn, true);
        encoded[j] = EncodeSupervisionChunk(chunk, kPackCodecByteShuffleZlib1);
      });
      for (size_t j = 0; j < batch_count; ++j) {
        const size_t idx = batch_start + j;
        uint64_t off = 0;
        uint32_t bytes = 0;
        pack_writer.WriteChunkBytes(encoded[j].data(), encoded[j].size(), off, bytes);
        pack_index.emplace(registered[idx]->id, std::make_pair(off, bytes));
      }
    }
    pack_writer.Finalize();
  }
  surfel_cache.reset();
  precomputed_las.reset();
  Json initialization = nullptr;
  if (include_ply) {
    LasInitResult las_init = initialization_job.get();
    initialization = std::move(las_init.init);
    if (run_recolor) {
      const auto roi_opt = roi_future.get();
      uint64_t vertex_count = initialization.at("points").get<uint64_t>();
      const Json clean_and_recolor = CleanMergeAndRecolorPlyBuffer(
          las_init.vertices_buf, vertex_count, pending / "sparse/0/points3D.ply", selected,
          rolling ? &uncropped_motion : nullptr, diffuse_views_path,
          mono_depth_cache ? &*mono_depth_cache : nullptr,
          (roi_opt && roi_opt->valid) ? &*roi_opt : nullptr, workers);
      initialization["points"] = vertex_count;
      initialization["color"] = "calibrated_multi_view_diffuse_srgb";
      initialization["diffuse_recoloring"] = clean_and_recolor.at("diffuse_recoloring");
      initialization["las_visibility_cleaning"] = clean_and_recolor.at("las_visibility_cleaning");
      initialization["ply_size_bytes"] = fs::file_size(pending / "sparse/0/points3D.ply");
    }
  }
  mono_depth_cache.reset();
  if (debug_png && supervision_writes_masks) {
    for (size_t i = 0; i < registered.size(); ++i) {
      const auto mask = pending / "masks" / fs::u8path(registered[i]->name + ".png");
      photos[i]["mask_size"] = fs::file_size(mask);
    }
  }
  timed("PLY and supervision");
  const auto registration = ModelRegistration(model, scene);
  auto quality = report.at("quality");
  if (rolling) {
    const double median = quality.at("limits").at("median_px"),
                 p90 = quality.at("limits").at("p90_px");
    quality = ModelQuality(model, windows ? CropScene(scene, *windows) : scene, median, p90,
                           &motion);
  }
  if (!quality.at("passed").get<bool>())
    throw std::runtime_error("Bundle geometry failed acceptance");

  SceneBundle bundle;
  bundle.flags = SceneBundle::kFlagHasMasks | SceneBundle::kFlagHasSupervisionPack |
                 SceneBundle::kFlagMasksBand2Bit;
  if (!initialization.is_null()) {
    ApplyRoiCropBoxToBundle(initialization, bundle);
    bundle.init_point_count = initialization.at("points").get<uint64_t>();
    bundle.geom_point_count = initialization.at("voxel_points_before_cap").get<uint64_t>();
  }
  bundle.registered_images = static_cast<uint32_t>(registration.at("registered_images").get<size_t>());
  bundle.selected_images = static_cast<uint32_t>(registration.at("selected_images").get<size_t>());
  std::unordered_map<uint32_t, std::pair<float, float>> depth_ranges;
  if (options.enabled) {
    bundle.flags |= SceneBundle::kFlagHasSupervision | SceneBundle::kFlagHasDepths |
                    SceneBundle::kFlagHasNormals | SceneBundle::kFlagAnchoredMonoDepth |
                    SceneBundle::kFlagHasRayDistance | SceneBundle::kFlagHasNormalsCameraOpenCV |
                    SceneBundle::kFlagHasMetricDepthRanges | SceneBundle::kFlagNormalsOct16;
    if (options.fuse_moge_sky ||
        (!options.static_masks && supervision.value("four_band_mask_pixels", uint64_t(0)) > 0))
      bundle.flags |= SceneBundle::kFlagHasSolidMaskBand;
    for (const auto& row : supervision.at("images")) {
      const uint32_t idx = row.at("image_index").get<uint32_t>();
      const auto& mono = row.at("monocular");
      depth_ranges.emplace(idx, std::make_pair(
                                    static_cast<float>(mono.at("min_distance_m").get<double>()),
                                    static_cast<float>(mono.at("max_distance_m").get<double>())));
    }
  } else if (mask_only_four_band_pixels.load(std::memory_order_relaxed) > 0) {
    bundle.flags |= SceneBundle::kFlagHasSolidMaskBand;
  }
  if (photometric_calibrated)
    bundle.flags |= SceneBundle::kFlagHasBlurWeights;
  if (rolling) {
    bundle.flags |= SceneBundle::kFlagHasRollingShutter;
    if (motion.axis)
      bundle.flags |= SceneBundle::kFlagRsReadoutRows;
  }
  bundle.cameras.resize(2);
  for (int c = 0; c < 2; ++c) {
    auto& cam = bundle.cameras[size_t(c)];
    cam.camera_id = c + 1;
    cam.model_id = SceneBundle::kModelOpenCvFisheye;
    cam.image_width = static_cast<uint32_t>(model.cameras[c].width);
    cam.image_height = static_cast<uint32_t>(model.cameras[c].height);
    if (options.enabled) {
      const Camera sup_cam = MapCamera(model.cameras[c], options.max_size);
      cam.sup_width = static_cast<uint32_t>(sup_cam.width);
      cam.sup_height = static_cast<uint32_t>(sup_cam.height);
    }
    cam.readout_s = rolling ? motion.readout[c] : 0.0;
    cam.params = model.cameras[c].params;
  }
  bundle.images.resize(registered.size());
  for (size_t i = 0; i < registered.size(); ++i) {
    const auto& e = *registered[i];
    auto& rec = bundle.images[i];
    rec.name = e.name;
    rec.camera_id = static_cast<int32_t>(e.camera + 1);
    rec.image_id = static_cast<uint32_t>(i + 1);
    rec.blur_weight = photometric_calibrated
                          ? static_cast<float>(photos[i].at("blur_weight").get<double>())
                          : 1.0f;
    if (const auto dit = depth_ranges.find(e.id); dit != depth_ranges.end()) {
      rec.depth_min_m = dit->second.first;
      rec.depth_max_m = dit->second.second;
    }
    if (rolling) {
      const auto& w = motion.rotation[e.id];
      const auto& v = motion.velocity[e.id];
      const Eigen::Vector3d moved = motion.readout[e.camera] * v;
      rec.rs_rotation = {w.x(), w.y(), w.z()};
      rec.rs_velocity = {v.x(), v.y(), v.z()};
      rec.rs_translation = {moved.x(), moved.y(), moved.z()};
    }
    const auto pit = pack_index.find(e.id);
    if (pit == pack_index.end())
      throw std::runtime_error("Missing supervision.pack index for " + e.name);
    rec.pack_offset = pit->second.first;
    rec.pack_bytes = pit->second.second;
  }
  WriteSceneBundle(pending / "scene.dat", bundle);

#ifndef GEOSUN_DELIVERY_MODE
  if (rolling)
    WriteJson(pending / "rolling_shutter.json", DeliveryShutterJson(scene, model, motion));
  quality["registration"] = registration;
  WriteJson(pending / "quality.json", quality);
  // Stage reports travel with the delivery; production runs remove the work directory.
  WriteJson(pending / "result.json", report);
  if (include_ply)
    WriteJson(pending / "initialization.json", initialization);
  Json sizes = Json::object();
  for (const auto* file : {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"})
    sizes[file] = fs::file_size(pending / "sparse/0" / file);
  Json manifest = {{"project", scene.project.empty() ? std::string() : scene.project.filename().u8string()},
                   {"request", request},
                   {"registration", registration},
                   {"images", photos},
                   {"model_files", sizes},
                   {"supervision_pack",
                    {{"file", "supervision.pack"},
                     {"size_bytes", fs::file_size(pending / "supervision.pack")}}},
                   {"initialization", initialization}};
  if (options.enabled) {
    manifest["supervision"] = supervision;
    if (!static_summary.is_null())
      manifest["static_masks"] = static_summary;
  }
  if (rolling)
    manifest["rolling_shutter"] = {{"file", "rolling_shutter.json"},
                                   {"size_bytes", fs::file_size(pending / "rolling_shutter.json")}};
  WriteJson(pending / "manifest.json", manifest);
#endif

  timed("reports");
  Json checked = CheckBundle(pending);
  if (!checked.at("passed").get<bool>())
    throw std::runtime_error("Bundle geometry failed acceptance");
  timed("readback");
  PublishDirectory(pending, output);
  return checked;
}

Json CheckBundle(const fs::path& output, const std::string& project) {
  const SceneBundle bundle = ReadSceneBundle(output / "scene.dat");
  const bool has_manifest = fs::is_regular_file(output / "manifest.json");
  const Json manifest = has_manifest ? ReadJson(output / "manifest.json") : Json(nullptr);
  if (!project.empty()) {
    if (!has_manifest)
      throw std::runtime_error("Delivery has no manifest.json to verify project match");
    const auto recorded = manifest.value("project", "");
    if (recorded.empty())
      throw std::runtime_error("Existing delivery has no recorded PCC project. Choose a new output.");
    const auto name = fs::u8path(project).filename();
    if (_wcsicmp(fs::u8path(recorded).c_str(), name.c_str()) != 0)
      throw std::runtime_error("Existing delivery was made from " + recorded +
                               ". Choose a new output for " + name.u8string() + ".");
  }

  const auto sparse = output / "sparse/0";
  for (const auto* file : {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"})
    if (!fs::is_regular_file(sparse / file) || fs::file_size(sparse / file) == 0)
      throw std::runtime_error("Model file is missing: " + std::string(file));
  if (has_manifest && manifest.contains("model_files")) {
    for (const auto& [name, size] : manifest.at("model_files").items())
      if (fs::file_size(sparse / fs::u8path(name)) != size.get<uint64_t>())
        throw std::runtime_error("Model file size differs");
  }

  const bool rolling = (bundle.flags & SceneBundle::kFlagHasRollingShutter) != 0;
  const bool has_supervision = (bundle.flags & SceneBundle::kFlagHasSupervision) != 0;
  const bool photometric_calibrated = (bundle.flags & SceneBundle::kFlagHasBlurWeights) != 0;

  if ((bundle.flags & SceneBundle::kFlagHasSupervisionPack) == 0u ||
      (bundle.flags & SceneBundle::kFlagMasksBand2Bit) == 0u)
    throw std::runtime_error("scene.dat v4 missing required supervision pack flags");
  if (has_supervision && ((bundle.flags & SceneBundle::kFlagNormalsOct16) == 0u ||
                          (bundle.flags & SceneBundle::kFlagAnchoredMonoDepth) == 0u))
    throw std::runtime_error("scene.dat v4 missing kFlagNormalsOct16 or kFlagAnchoredMonoDepth");
  if (bundle.cameras.size() != 2)
    throw std::runtime_error("Invalid scene.dat camera table size");

  Scene scene;
  ShutterMotion motion;
  if (rolling) {
    if (bundle.cameras[0].camera_id != 1 || bundle.cameras[1].camera_id != 2)
      throw std::runtime_error("Invalid motion camera table");
    motion.axis = (bundle.flags & SceneBundle::kFlagRsReadoutRows) != 0;
    motion.readout = {bundle.cameras[0].readout_s, bundle.cameras[1].readout_s};
    motion.rotation.reserve(bundle.images.size());
    motion.velocity.reserve(bundle.images.size());
    for (const auto& rec : bundle.images) {
      motion.rotation.emplace_back(rec.rs_rotation[0], rec.rs_rotation[1], rec.rs_rotation[2]);
      motion.velocity.emplace_back(rec.rs_velocity[0], rec.rs_velocity[1], rec.rs_velocity[2]);
    }
  }
  const auto model =
      ReadColmap(sparse, scene, nullptr, motion, rolling ? &motion : nullptr);
  if (bundle.images.size() != scene.images.size() ||
      bundle.registered_images != model.Registered())
    throw std::runtime_error("Bundle registration summary differs");

  for (int c = 0; c < 2; ++c) {
    const auto& bcam = bundle.cameras[size_t(c)];
    const auto& mcam = model.cameras[c];
    if (bcam.camera_id != c + 1 || bcam.model_id != SceneBundle::kModelOpenCvFisheye ||
        bcam.image_width != static_cast<uint32_t>(mcam.width) ||
        bcam.image_height != static_cast<uint32_t>(mcam.height) || bcam.params != mcam.params)
      throw std::runtime_error("scene.dat CameraRecord differs from COLMAP cameras.bin");
    if (has_supervision) {
      if (bcam.sup_width == 0u || bcam.sup_height == 0u)
        throw std::runtime_error("scene.dat CameraRecord missing supervision dimensions");
      if (has_manifest && manifest.contains("supervision")) {
        const auto sup_cam =
            MapCamera(mcam, manifest.at("supervision").at("request").at("max_size"));
        if (bcam.sup_width != static_cast<uint32_t>(sup_cam.width) ||
            bcam.sup_height != static_cast<uint32_t>(sup_cam.height))
          throw std::runtime_error("scene.dat CameraRecord supervision dimensions differ");
      }
    } else if (bcam.sup_width != 0u || bcam.sup_height != 0u) {
      throw std::runtime_error("Unexpected supervision dimensions in mask-only scene.dat");
    }
  }

  SupervisionPackStats pack_stats;
  std::string pack_err;
  if (!TryVerifySupervisionPack(output / "supervision.pack", bundle, &pack_stats, pack_err))
    throw std::runtime_error(pack_err);

  if (has_manifest) {
    if (manifest.at("images").size() != scene.images.size())
      throw std::runtime_error("Bundle exposure count differs");
    if (rolling != fs::exists(output / "rolling_shutter.json"))
      throw std::runtime_error("Rolling-shutter sidecar presence disagrees with scene.dat");
    if (rolling && manifest.contains("rolling_shutter") &&
        fs::file_size(output / "rolling_shutter.json") !=
            manifest.at("rolling_shutter").at("size_bytes").get<uint64_t>())
      throw std::runtime_error("Rolling-shutter file size differs");
    if (manifest.contains("supervision_pack") &&
        fs::file_size(output / "supervision.pack") !=
            manifest.at("supervision_pack").at("size_bytes").get<uint64_t>())
      throw std::runtime_error("supervision.pack size differs from manifest");
  }

  bool has_debug_masks = fs::is_directory(output / "masks");
  if (has_manifest && !manifest.at("images").empty() &&
      manifest.at("images")[0].value("mask_size", uint64_t(0)) > 0)
    has_debug_masks = true;

  const int check_workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  ParallelFor(scene.images.size(), check_workers, 4, [&](size_t idx) {
    const auto& e = scene.images[idx];
    const auto& rec = bundle.images[idx];
    if (rec.name != e.name || rec.camera_id != int32_t(e.camera + 1) ||
        rec.image_id != static_cast<uint32_t>(idx + 1))
      throw std::runtime_error("Bundle image identity differs");
    const auto image = output / "images" / fs::u8path(e.name);
    if (has_manifest) {
      const auto& saved = manifest.at("images")[idx];
      if (saved.at("name") != e.name || saved.at("camera") != e.camera)
        throw std::runtime_error("Manifest image identity differs");
      if (fs::file_size(image) != saved.at("image_size").get<uint64_t>())
        throw std::runtime_error("Image size differs");
    }
    const auto ih = ImageHeader(image);
    const auto& camera = model.cameras[e.camera];
    if (ih.at("width") != camera.width || ih.at("height") != camera.height ||
        ih.at("orientation") != 1)
      throw std::runtime_error("Image geometry differs");
    if (has_debug_masks) {
      const auto mask = output / "masks" / fs::u8path(e.name + ".png");
      if (has_manifest) {
        const auto& saved = manifest.at("images")[idx];
        if (fs::file_size(mask) != saved.at("mask_size").get<uint64_t>())
          throw std::runtime_error("Debug mask size differs");
      }
      const auto mh = ImageHeader(mask);
      if (mh.at("width") != camera.width || mh.at("height") != camera.height ||
          mh.at("mode") != "L")
        throw std::runtime_error("Debug mask geometry differs");
    }
    if (photometric_calibrated) {
      if (!std::isfinite(rec.blur_weight) || rec.blur_weight <= 0.0f || rec.blur_weight > 1.0f)
        throw std::runtime_error("Photometric blur_weight out of range for " + e.name);
      if (ReadJpegExifEv(image).has_value())
        throw std::runtime_error("Normalized JPEG unexpectedly contains EXIF exposure tags: " + e.name);
    }
  });

  if (bundle.init_point_count > 0)
    VerifyInitializationPly(sparse / "points3D.ply", bundle.init_point_count);

  if (has_supervision && has_manifest && fs::is_regular_file(output / "supervision.json")) {
    const auto& msup = manifest.at("supervision");
    if (ReadJson(output / "supervision.json") != msup ||
        msup.at("request") != manifest.at("request").at("supervision"))
      throw std::runtime_error("Supervision manifest differs");
    if (pack_stats.total_depth_pixels != msup.at("depth_pixels").get<uint64_t>() ||
        pack_stats.total_normal_pixels != msup.at("normal_pixels").get<uint64_t>())
      throw std::runtime_error("supervision.pack totals differ from manifest");
    for (size_t i = 0; i < bundle.images.size(); ++i) {
      const auto& row = msup.at("images")[i];
      if (pack_stats.image_depth_pixels[i] != row.at("depth_pixels").get<uint64_t>() ||
          pack_stats.image_normal_pixels[i] != row.at("normal_pixels").get<uint64_t>())
        throw std::runtime_error("supervision.pack per-image counts differ from manifest");
    }
    const bool has_debug_sup = fs::is_directory(output / "depths") ||
                               fs::is_directory(output / "normals") ||
                               (!msup.at("images").empty() &&
                                msup.at("images")[0].value("depth_size", uint64_t(0)) > 0);
    if (has_debug_sup)
      CheckSupervision(output, model, manifest.at("images"), msup);
  }

  Json checked = {{"passed", true},
                  {"images", model.Registered()},
                  {"registered_images", bundle.registered_images},
                  {"selected_images", bundle.selected_images},
                  {"supervision_pack",
                   {{"chunks", bundle.images.size()},
                    {"size_bytes", fs::file_size(output / "supervision.pack")},
                    {"depth_pixels", pack_stats.total_depth_pixels},
                    {"normal_pixels", pack_stats.total_normal_pixels}}}};
  if (has_manifest && fs::is_regular_file(output / "quality.json")) {
    const auto saved = ReadJson(output / "quality.json");
    const auto registration = manifest.at("registration");
    if (registration != saved.at("registration") ||
        registration.at("registered_images") != model.Registered() ||
        registration.at("selected_images").get<size_t>() !=
            model.Registered() + registration.at("unregistered_images").size() ||
        registration.at("complete") != registration.at("unregistered_images").empty())
      throw std::runtime_error("Bundle registration summary differs");
    const auto quality =
        ModelQuality(model, scene, saved.at("limits").at("median_px"),
                     saved.at("limits").at("p90_px"), rolling ? &motion : nullptr);
    if (!saved.at("passed").get<bool>() || !quality.at("passed").get<bool>())
      throw std::runtime_error("Bundle geometry failed acceptance");
    checked["registration"] = registration;
    checked["points"] = quality.at("points");
    checked["observations"] = quality.at("observations");
    if (manifest.contains("supervision")) {
      const auto& supervision = manifest.at("supervision");
      checked["supervision"] = {{"images", supervision.at("images").size()},
                                {"depth_pixels", supervision.at("depth_pixels")},
                                {"normal_pixels", supervision.at("normal_pixels")}};
    }
  }
  return checked;
}
}  // namespace geosun
