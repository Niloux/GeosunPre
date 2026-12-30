#include "export/bundle_export.h"
#include "core/hardware_profile.h"
#include "core/image_ops.h"
#include "gpu/device.h"
#include "gpu/nvjpeg_codec.h"
#include "gpu/photometric_norm_cuda.h"
#include "io/cache.h"
#include "io/colmap.h"
#include "io/crop.h"
#include "io/init_shards.h"
#include "io/las.h"
#include "io/raw_jpeg_cache.h"
#include "io/scene.h"
#include "io/scene_bundle.h"
#include "io/supervision_map.h"
#include "geometry/dynamic_las_filter.h"
#include "geometry/las_warp.h"
#include "geometry/photometric.h"
#include "geometry/static_masks.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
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

struct StaticMasksBuildResult {
  fs::path masks_dir;
  std::unique_ptr<LasSurfelCache> surfel_cache;
};

// Masks with the people that are persistent in the scene made static again (see StaticMasks),
// cached in the work directory beside the masks they come from. On a cache miss, keeps the
// already-built LasSurfelCache (with optional reach RGB + relative GPS timestamps) alive so
// ExportBundle reuses it directly for ExportLasPly and Supervision LAS projection without a
// second full-file LAS scan, dedup, or surfel normal estimation.
StaticMasksBuildResult BuildStaticMasks(const Scene& scene, const Reconstruction& selected,
                                        const ShutterMotion* motion, const fs::path& work,
                                        const Json& report, int cache_mb,
                                        const LasDriftWarp* drift_warp, bool save_rgb,
                                        int workers) {
  const auto source = work / "cache/masks", target = work / "cache/static_masks";
  Json inputs = Json::object();
  for (const auto& image : scene.images)
    if (selected.images[image.id].registered)
      inputs[image.name] = FileMetadata(MaskCacheFile(source, image.id));
  Json request = {{"las_file", FileMetadata(scene.las)},
                  {"model_file", FileMetadata(SelectedModelPath(work, report))},
                  {"rules", StaticMaskRules()},
                  {"las_drift_warp",
                   {{"version", LasDriftWarp::kVersion},
                    {"active", drift_warp && drift_warp->Active()}}},
                  {"masks", inputs}};
  if (motion)
    request["motion_file"] = FileMetadata(work / "cache/shutter.json");
  if (fs::is_regular_file(target / "static_masks.json") &&
      ReadJson(target / "static_masks.json").at("request") == request)
    return {target, nullptr};
  if (FileMetadata(scene.las) != scene.sources.at("las"))
    throw std::runtime_error("LAS changed since reconstruction; choose a new work directory");
  auto pending = target;
  pending += ".pending";
  ArchiveInterrupted(pending);
  fs::create_directories(pending);
  const auto las_scratch = work / "cache/.las_shared_scratch";
  RemoveAll(las_scratch);
  const auto header = ReadSceneLas(scene);
  auto surfel_cache = std::make_unique<LasSurfelCache>(
      scene.las, header, las_scratch, cache_mb, &selected, save_rgb, nullptr, nullptr, drift_warp,
      /*retain_gps_for_dynamic_filter=*/true);
  const auto result =
      StaticMasks(scene, selected, motion, header, *surfel_cache,
                  [&](uint32_t id) { return MaskCacheFile(source, id); },
                  [&](uint32_t id) { return MaskCacheFile(pending, id); }, workers);
  WriteJson(pending / "static_masks.json", {{"request", request}, {"result", result}});
  RemoveAll(target);
  PublishDirectory(pending, target);
  return {target, std::move(surfel_cache)};
}

bool HasPngExtension(const fs::path& path) {
  std::string ext = path.extension().u8string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return ext == ".png";
}
}  // namespace

Json ExportBundle(const Scene& scene, const Reconstruction& selected, const fs::path& work,
                  const fs::path& output, double voxel, const Json& report,
                  const SupervisionOptions& supervision_options, uint64_t ply_max_points,
                  int workers) {
  if (ply_max_points < 1)
    throw std::invalid_argument("ply_max_points must be >= 1");
  // A rolling-shutter corrected model retains original photo observations at its reference poses,
  // delivered alongside the readout motion.
  const bool rolling = report.contains("shutter") && report.at("shutter").value("used", false);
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
  // Each lens's valid domain is preserved: photos are cut losslessly on the JPEG MCU grid and the
  // readout motion is rescaled to the cropped readout axis.
  auto options = supervision_options;
  std::promise<std::shared_ptr<const LasReachData>> reach_promise;
  std::future<std::shared_ptr<const LasReachData>> reach_future = reach_promise.get_future();
  std::promise<std::optional<RoiCropBox>> roi_promise;
  std::shared_future<std::optional<RoiCropBox>> roi_future = roi_promise.get_future().share();
  // PrepareSupervisionLasProjections filters dynamic LAS points with finalized static masks
  // and hands off clean reach points to ExportLasPly in a single LAS read.
  struct CalibratedPhoto {
    double ev = 0.0;
    double pixel_ev_shift = 0.0;
    double residual_ev = 0.0;
    std::array<double, 3> wb_gains{1.0, 1.0, 1.0};
    double blur_weight = 1.0;
  };
  bool photometric_calibrated = false;
  bool active_light_scene = false;
  bool wb_calibrated = false;
  double exposure_ref_ev = 0.0;
  std::string homog_mode = "safe_bounded";
  std::array<std::array<std::array<double, 3>, 3>, 2> vig_coeffs_rgb{};
  double imu_time_offset = 0.0;
  if (report.contains("shutter") && report.at("shutter").is_object() &&
      report.at("shutter").contains("imu_attitude") &&
      report.at("shutter").at("imu_attitude").is_object() &&
      report.at("shutter").at("imu_attitude").contains("time_offset")) {
    const auto& to = report.at("shutter").at("imu_attitude").at("time_offset");
    if (to.is_number())
      imu_time_offset = to.get<double>();
    else if (to.is_object() && to.contains("offset_s") && to.at("offset_s").is_number())
      imu_time_offset = to.at("offset_s").get<double>();
  }
  const LasDriftWarp las_drift_warp =
      LasDriftWarp::Build(scene, selected, ReadSceneLas(scene), imu_time_offset);
  {
    [[maybe_unused]] const auto& ws = las_drift_warp.Stats();
    Log("LAS drift warp (" + ws.reason + "): active=" + std::string(ws.active ? "true" : "false") +
        " mode=" + ws.mode + " clock=" + ws.clock_mode +
        " smooth_p90=" + std::to_string(ws.smooth_drift_p90_m * 1e3) + "mm max=" +
        std::to_string(ws.smooth_drift_max_m * 1e3) + "mm" +
        (ws.rotation_available
             ? (" rot_p90=" + std::to_string(ws.smooth_rot_p90_deg) + "deg max=" +
                std::to_string(ws.smooth_rot_max_deg) + "deg" +
                (ws.boresight_chord_refined
                     ? (" boresight_refine=" + std::to_string(ws.boresight_refine_deg) + "deg")
                     : std::string()))
             : std::string()) +
        (ws.planar_valid_before > 0
             ? (" p2p_p90=" + std::to_string(ws.p2p_p90_before_m * 1e3) + "->" +
                std::to_string(ws.p2p_p90_after_m * 1e3) + "mm nn_p90=" +
                std::to_string(ws.nn_p90_before_m * 1e3) + "->" +
                std::to_string(ws.nn_p90_after_m * 1e3) + "mm")
             : std::string()));
    timed("LAS drift warp");
  }
  const LasDriftWarp* active_las_warp = las_drift_warp.Active() ? &las_drift_warp : nullptr;
  std::unordered_map<uint32_t, CalibratedPhoto> calibrated_photos;
  std::unordered_map<uint32_t, double> blur_weights;
  const int eff_workers =
      workers > 0 ? std::clamp(workers, 1, 128) : ActiveHardwareProfile().AutoWorkers();
  auto built = BuildStaticMasks(scene, selected, rolling ? &motion : nullptr, work, report,
                                options.cache_mb, active_las_warp, true, eff_workers);
  const fs::path masks = std::move(built.masks_dir);
  std::unique_ptr<LasSurfelCache> shared_surfel_cache = std::move(built.surfel_cache);
  Json static_request = {{"rules", StaticMaskRules()},
                         {"file", FileMetadata(masks / "static_masks.json")}};
  Json static_summary = ReadJson(masks / "static_masks.json").at("result");
  if (static_summary.contains("blur_weights")) {
    for (const auto& bw_item : static_summary.at("blur_weights")) {
      blur_weights.emplace(bw_item.at("image_index").get<uint32_t>(),
                           bw_item.at("blur_weight").get<double>());
    }
  }
  if (static_summary.contains("photometric") &&
      static_summary.at("photometric").contains("exposure") &&
      static_summary.at("photometric").at("exposure").value("calibrated", false) &&
      static_summary.contains("exposure_ev")) {
    const auto& pm = static_summary.at("photometric");
    photometric_calibrated = true;
    active_light_scene = pm.contains("active_light") && pm.at("active_light").value("active", false);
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
  options.fuse_geo_sky = static_summary.contains("sky") &&
                         static_summary.at("sky").value("kept", false);
  options.ignore_out_of_box = true;
  timed("static masks");
  std::vector<const Exposure*> registered;
  for (const auto& e : scene.images)
    if (selected.images[e.id].registered)
      registered.push_back(&e);
  std::vector<int> mcus(registered.size());
  ParallelFor(registered.size(), eff_workers, 8,
              [&](size_t i) { mcus[i] = JpegMcuSize(registered[i]->source); });
  int mcu = 0;
  for (const int size : mcus)
    mcu = std::max(mcu, size);
  const std::array<CropWindow, 2> windows =
      ValidDomainCrop(scene, selected, masks, rolling ? motion.axis : 1, mcu, eff_workers,
                      &static_summary);
  options.crop = windows;
  timed("crop windows");
  Json request = {{"static_masks", static_request},
                  {"scene_file", FileMetadata(work / "scene.json")},
                  {"model_file", FileMetadata(SelectedModelPath(work, report))},
                  {"mask_format", kBundleMaskFormat},
                  {"voxel", voxel},
                  {"crop",
                   {{"mode", "valid_domain"},
                    {"windows", {windows[0].ToJson(), windows[1].ToJson()}}}}};
  if (rolling)
    request["rolling_shutter"] = {{"motion_file", FileMetadata(work / "cache/shutter.json")},
                                  {"photos", "original"}};
  const bool normalize_delivered_jpegs = photometric_calibrated && !active_light_scene;
  if (photometric_calibrated)
    request["photometric_normalization"] = {{"enabled", true},
                                            {"version", 9},
                                            {"mode", homog_mode},
                                            {"images_normalized", normalize_delivered_jpegs},
                                            {"active_light_passthrough", active_light_scene},
                                            {"jpeg_quality", 95},
                                            {"chroma_subsampling", "source_matched"},
                                            {"vignetting_corrected", normalize_delivered_jpegs},
                                            {"vignetting_rgb", normalize_delivered_jpegs},
                                            {"soft_highlight_knee", 0.92},
                                            {"highlight_safe_wb", normalize_delivered_jpegs},
                                            {"white_balance_corrected",
                                             normalize_delivered_jpegs && wb_calibrated},
                                            {"reference_ev", exposure_ref_ev},
                                            {"photometric_weights",
                                             {{"enabled", true},
                                              {"storage", "manifest_scalar"}}}};
  request["ply_filter"] = {{"max_range_m", 50.0},
                           {"max_points", ply_max_points},
                           {"adaptive_near_voxel", true},
                           {"coverage_first", true},
                           {"importance_subsampling", true}};
  request["supervision"] = SupervisionRequest(scene, selected, masks, options, rolling);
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
  if (FileMetadata(scene.las) != scene.sources.at("las"))
    throw std::runtime_error("LAS changed since reconstruction; choose a new work directory");
  auto pending = output;
  pending += ".pending";
  ArchiveInterrupted(pending);
  fs::create_directories(pending / "sparse/0");
  timed("source checks");
  const ShutterMotion uncropped_motion = motion;
  if (rolling)
    motion = CropMotion(motion, selected, windows);
  Reconstruction model = CropModel(selected, windows, rolling ? &motion : nullptr);
  WriteColmap(pending / "sparse/0", scene, model);
  timed("model");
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
  const int ply_workers = std::clamp(eff_workers / 2, 4, 24);
  const fs::path diffuse_views_path = masks / "diffuse_views.bin";
  const bool run_recolor = photometric_calibrated && fs::is_regular_file(diffuse_views_path);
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
  struct InitJobResult {
    Json init = nullptr;
    std::vector<uint8_t> ply_vertices_buf;
  };
  // Declare initialization_job before las_proj_job so las_proj_job (reach_promise) unwinds and
  // unblocks initialization_job before it joins.
  std::future<InitJobResult> initialization_job;
  struct JoinInitialization {
    std::future<InitJobResult>& job;
    ~JoinInitialization() {
      if (job.valid())
        job.wait();
    }
  } join_initialization{initialization_job};
  auto dynamic_las_filter =
      std::make_shared<DynamicLasFilter>(scene, selected, masks, imu_time_offset);
  const bool reuse_shared_surfels = shared_surfel_cache != nullptr;
  const bool need_reach_from_proj = !reuse_shared_surfels;
  const bool ply_needs_dynamic_filter = reuse_shared_surfels;
  LasHeader shared_las_header;
  if (reuse_shared_surfels) {
    shared_las_header = ReadSceneLas(scene);
    shared_surfel_cache->PrimeDynamicFilterClock(shared_las_header, *dynamic_las_filter);
    reach_promise.set_value(shared_surfel_cache->ReachData());
  }
  std::future<SupervisionLasProjections> las_proj_job;
  struct JoinLasProj {
    std::future<SupervisionLasProjections>& job;
    ~JoinLasProj() {
      if (job.valid())
        job.wait();
    }
  } join_las_proj{las_proj_job};
  fs::create_directories(pending / ".las_scratch");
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
    if (reuse_shared_surfels) {
      const int dyn_workers = std::clamp(eff_workers / 2, 2, 16);
      shared_surfel_cache->ApplyDynamicFilter(shared_las_header, *dynamic_las_filter, true,
                                              dyn_workers);
    }
    auto res = PrepareSupervisionLasProjections(
        scene, model, pending, options, rolling ? &motion : nullptr,
        reuse_shared_surfels ? shared_surfel_cache.get() : nullptr, need_reach_from_proj,
        need_reach_from_proj ? &reach_promise : nullptr, dynamic_las_filter.get(),
        active_las_warp);
    reach_guard.active = false;
    return res;
  });
  initialization_job = std::async(
      std::launch::async,
      [&, ply_filter = std::shared_ptr<const DynamicLasFilter>(
              ply_needs_dynamic_filter ? dynamic_las_filter : nullptr)] {
        RoiPromiseGuard roi_guard{roi_promise};
        InitJobResult out;
        {
          const auto reach_data = reach_future.get();
          std::function<void(const LasHeader&, const std::vector<LasPoint>&,
                             std::vector<uint8_t>&)>
              reach_filter;
          if (ply_filter) {
            reach_filter = [ply_filter, ply_workers](const LasHeader& fh,
                                                     const std::vector<LasPoint>& pts,
                                                     std::vector<uint8_t>& drop) {
              uint64_t near_c = 0;
              uint64_t sync_c = 0;
              ply_filter->FilterPointsConst(fh, pts, drop, near_c, sync_c, ply_workers);
            };
          }
          out.init = ExportLasPly(
              scene.las, ReadSceneLas(scene), pending / "sparse/0/points3D.ply", voxel, &model,
              cap_resolver, [&](const RoiCropBox& box) { roi_guard.Fulfill(box); },
              reach_data.get(), ply_workers, run_recolor ? &out.ply_vertices_buf : nullptr,
              reach_filter, pending / "sparse/0/init_shards", 50.0, false);
        }
        roi_guard.Fulfill(std::nullopt);
        return out;
      });
  for (const auto* e : registered) {
    fs::create_directories((pending / "images" / fs::u8path(e->name)).parent_path());
    fs::create_directories(
        (pending / kBundleMaskDir / fs::u8path(e->name + kBundleMaskExt)).parent_path());
  }
  struct ExportNormScratch {
    std::unique_ptr<DeviceBuffer> d_norm_rgb;
    std::unique_ptr<DeviceBuffer> d_prepared_rgb;
    std::unique_ptr<DeviceBuffer> d_grid_rgb;
    std::unique_ptr<DeviceBuffer> d_packed_blind;
    std::vector<uint8_t> h_prepared_rgb;
    std::vector<uint8_t> h_packed_blind;
    std::vector<uint8_t> out_jpeg;
    void Ensure(std::unique_ptr<DeviceBuffer>& buf, size_t bytes) {
      if (!buf || buf->bytes < bytes)
        buf = std::make_unique<DeviceBuffer>(bytes);
    }
  };
  // Declare free_scratch before nvjpeg_pool so nvjpeg_pool tears down first during unwinding.
  std::mutex scratch_mu;
  std::deque<std::unique_ptr<ExportNormScratch>> free_scratch;
  auto acquire_scratch = [&]() {
    std::lock_guard<std::mutex> lock(scratch_mu);
    if (!free_scratch.empty()) {
      auto s = std::move(free_scratch.back());
      free_scratch.pop_back();
      return s;
    }
    return std::make_unique<ExportNormScratch>();
  };
  auto release_scratch = [&](std::unique_ptr<ExportNormScratch> s) {
    if (!s)
      return;
    std::lock_guard<std::mutex> lock(scratch_mu);
    free_scratch.push_back(std::move(s));
  };

  std::array<VignettingLut, 2> vig_luts;
  std::array<GpuVignettingData, 2> gpu_vig;
  std::unique_ptr<PhotometricNormTables> norm_tables;
  std::unique_ptr<NvJpegPool> nvjpeg_pool;
  std::unique_ptr<SupervisionPhotoSink> photo_sink;
  const std::array<Camera, 2> sup_cams{MapCamera(model.cameras[0], options.max_size),
                                       MapCamera(model.cameras[1], options.max_size)};
  int geo_input_size = 0;
  bool use_gpu_export = false;
  if (normalize_delivered_jpegs) {
    const HardwareProfile hw = RefreshHardwareProfile();
    nvjpeg_pool = std::make_unique<NvJpegPool>(hw.NvJpegStreams());
    use_gpu_export = nvjpeg_pool->GpuAvailable();
    for (int c = 0; c < 2; ++c)
      vig_luts[size_t(c)] = BuildVignettingLut(selected.cameras[c], vig_coeffs_rgb[size_t(c)]);
    if (use_gpu_export) {
      norm_tables = std::make_unique<PhotometricNormTables>();
      const size_t map0_bytes =
          size_t(windows[0].width) * size_t(windows[0].height) * 3u * sizeof(float);
      const size_t map1_bytes =
          size_t(windows[1].width) * size_t(windows[1].height) * 3u * sizeof(float);
      // Account for lazy per-slot nvJPEG + ExportNormScratch buffers (~96 MiB/slot) and reserve
      // conservative headroom while las_proj_job allocates VRAM concurrently.
      const uint64_t nvjpeg_slot_reserve = uint64_t(nvjpeg_pool->SlotCount()) * (96ULL << 20);
      const uint64_t las_proj_reserve = las_proj_job.valid() ? (2ULL << 30) : (1ULL << 30);
      const uint64_t required_bytes =
          uint64_t(map0_bytes) + uint64_t(map1_bytes) + nvjpeg_slot_reserve + las_proj_reserve;
      const DeviceMemoryInfo mem = QueryDeviceMemory();
      const bool use_gpu_vig_map = mem.free_bytes > required_bytes;
      for (int c = 0; c < 2; ++c) {
        if (use_gpu_vig_map) {
          VignettingMap host_map = BuildVignettingMap(selected.cameras[c], vig_coeffs_rgb[size_t(c)],
                                                      windows[c], &vig_luts[size_t(c)]);
          gpu_vig[size_t(c)] =
              BuildGpuVignettingData(selected.cameras[c], vig_luts[size_t(c)], &host_map);
        } else {
          gpu_vig[size_t(c)] =
              BuildGpuVignettingData(selected.cameras[c], vig_luts[size_t(c)], nullptr);
        }
      }
      Log("Export photometric GPU pipeline: streams=" + std::to_string(nvjpeg_pool->SlotCount()) +
          ", vignetting=" + (use_gpu_vig_map ? "map" : "lut"));
      (void)use_gpu_vig_map;
    }
    geo_input_size = SupervisionGeometryInputSize(options.geometry_models);
    photo_sink = std::make_unique<SupervisionPhotoSink>(
        pending / ".las_scratch/sup_photos.bin", geo_input_size, sup_cams, model.images.size());
  }

  // Fallback CPU vignetting maps (only built when nvJPEG GPU export is unavailable).
  std::array<VignettingMap, 2> cpu_vig_maps;
  if (normalize_delivered_jpegs && !use_gpu_export) {
    for (int c = 0; c < 2; ++c)
      cpu_vig_maps[size_t(c)] = BuildVignettingMap(selected.cameras[c], vig_coeffs_rgb[size_t(c)],
                                                   windows[c], &vig_luts[size_t(c)]);
  }

  class AsyncPhotoWriter {
    std::deque<std::function<void()>> queue_;
    std::mutex mu_;
    std::condition_variable cv_push_, cv_pop_;
    std::vector<std::thread> workers_;
    std::exception_ptr err_;
    size_t max_queue_ = 16;
    bool stop_ = false;
    void Loop() {
      for (;;) {
        std::function<void()> fn;
        {
          std::unique_lock<std::mutex> lock(mu_);
          cv_pop_.wait(lock, [&] { return !queue_.empty() || stop_; });
          if (queue_.empty() && stop_)
            return;
          fn = std::move(queue_.front());
          queue_.pop_front();
        }
        cv_push_.notify_one();
        try {
          fn();
        } catch (...) {
          std::lock_guard<std::mutex> lock(mu_);
          if (!err_)
            err_ = std::current_exception();
          stop_ = true;
          cv_push_.notify_all();
          cv_pop_.notify_all();
          return;
        }
      }
    }

   public:
    explicit AsyncPhotoWriter(int threads) {
      const int n = std::clamp(threads, 1, 32);
      max_queue_ = std::max<size_t>(8, size_t(n) * 2);
      workers_.reserve(size_t(n));
      for (int i = 0; i < n; ++i)
        workers_.emplace_back([this] { Loop(); });
    }
    ~AsyncPhotoWriter() {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
      }
      cv_push_.notify_all();
      cv_pop_.notify_all();
      for (auto& w : workers_)
        if (w.joinable())
          w.join();
    }
    void Submit(std::function<void()> fn) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_push_.wait(lock, [&] { return queue_.size() < max_queue_ || err_ != nullptr || stop_; });
      if (err_)
        std::rethrow_exception(err_);
      queue_.push_back(std::move(fn));
      cv_pop_.notify_one();
    }
    void Finish() {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
      }
      cv_pop_.notify_all();
      for (auto& w : workers_)
        if (w.joinable())
          w.join();
      if (err_)
        std::rethrow_exception(err_);
    }
  };

  const int io_writer_workers = std::clamp(eff_workers, 2, 32);
  const int photo_workers = use_gpu_export
                                ? std::clamp(int(nvjpeg_pool->SlotCount()), 1, 32)
                                : io_writer_workers;

  std::vector<Json> rows(registered.size());
  uint64_t export_nvjpeg_decoded = 0, export_cpu_decoded = 0;
  uint64_t export_nvjpeg_encoded = 0, export_cpu_encoded = 0;
  {
    std::optional<AsyncPhotoWriter> photo_writer;
    if (normalize_delivered_jpegs && use_gpu_export)
      photo_writer.emplace(io_writer_workers);
    ParallelFor(registered.size(), photo_workers, 1, [&](size_t i) {
      const auto& e = *registered[i];
      const auto destination = pending / "images" / fs::u8path(e.name);
      const auto cal_it = calibrated_photos.find(e.id);
      uint64_t out_image_size = 0;
      if (normalize_delivered_jpegs && use_gpu_export) {
        const auto raw_bytes = ReadImageBytesCachedShared(e.source);
        const JpegHeaderScan hdr = ScanJpegHeaderAndMarkers(raw_bytes->data(), raw_bytes->size());
        const CropWindow& win = windows[e.camera];
        const auto& sc = sup_cams[e.camera];
        std::array<double, 3> wb_gains{1.0, 1.0, 1.0};
        double pixel_ev_shift = 0.0;
        if (cal_it != calibrated_photos.end()) {
          wb_gains = cal_it->second.wb_gains;
          pixel_ev_shift = cal_it->second.pixel_ev_shift;
        }
        std::vector<uint8_t> jpeg_to_write;
        {
          auto slot = nvjpeg_pool->AcquireSlot();
          auto scratch = acquire_scratch();
          struct ScratchGuard {
            decltype(release_scratch)& rel;
            std::unique_ptr<ExportNormScratch> s;
            StreamHandle stream{};
            bool completed = false;
            ~ScratchGuard() {
              if (!s)
                return;
              bool sync_ok = true;
              if (!completed) {
                try {
                  SynchronizeStream(stream);
                } catch (...) {
                  sync_ok = false;
                }
              }
              if (sync_ok && !HasFatalCudaError())
                rel(std::move(s));
            }
          } scratch_guard{release_scratch, std::move(scratch), slot.Stream(), false};
          auto& s = *scratch_guard.s;
          int src_w = 0, src_h = 0;
          uint8_t* d_src_rgb = nullptr;
          nvjpeg_pool->DecodeToDeviceRgb(*slot, raw_bytes->data(), raw_bytes->size(), src_w, src_h,
                                         d_src_rgb);
          const auto& cam = selected.cameras[e.camera];
          if (src_w != cam.width || src_h != cam.height)
            throw std::runtime_error("Unexpected image geometry in " + e.source.u8string());
          if (win.x < 0 || win.y < 0 || win.width <= 0 || win.height <= 0 ||
              win.x + win.width > src_w || win.y + win.height > src_h)
            throw std::runtime_error("Crop window lies outside " + e.source.u8string());

          const size_t norm_bytes = size_t(win.width) * size_t(win.height) * 3u;
          const size_t prep_bytes = size_t(geo_input_size) * size_t(geo_input_size) * 3u;
          const size_t grid_px = size_t(sc.width) * size_t(sc.height);
          const size_t blind_bytes = (grid_px + 7u) / 8u;
          s.Ensure(s.d_norm_rgb, norm_bytes);
          s.Ensure(s.d_prepared_rgb, prep_bytes);
          s.Ensure(s.d_packed_blind, blind_bytes);

          LaunchPhotometricNormalizeCuda(
              d_src_rgb, src_w, src_h, win.x, win.y, win.width, win.height, gpu_vig[e.camera],
              *norm_tables, wb_gains, pixel_ev_shift,
              static_cast<uint8_t*>(s.d_norm_rgb->data), slot.Stream());

          const SquareInputTransform tr =
              PlanSquareInputTransform(win.width, win.height, geo_input_size);
          LaunchCropResizeAreaRgbCuda(
              static_cast<const uint8_t*>(s.d_norm_rgb->data), win.width, win.height, 0, 0,
              win.width, win.height, geo_input_size, geo_input_size, tr.pad_x, tr.pad_y,
              tr.content_w, tr.content_h, tr.letterboxed, false,
              static_cast<uint8_t*>(s.d_prepared_rgb->data), slot.Stream());

          const uint8_t* d_grid_ptr = static_cast<const uint8_t*>(s.d_norm_rgb->data);
          if (win.width != sc.width || win.height != sc.height) {
            s.Ensure(s.d_grid_rgb, grid_px * 3u);
            LaunchCropResizeAreaRgbCuda(
                static_cast<const uint8_t*>(s.d_norm_rgb->data), win.width, win.height, 0, 0,
                win.width, win.height, sc.width, sc.height, 0, 0, sc.width, sc.height, false, false,
                static_cast<uint8_t*>(s.d_grid_rgb->data), slot.Stream());
            d_grid_ptr = static_cast<const uint8_t*>(s.d_grid_rgb->data);
          }
          LaunchBuildPhotometricBlindMaskPackedCuda(
              d_grid_ptr, sc.width, sc.height, static_cast<uint8_t*>(s.d_packed_blind->data),
              slot.Stream());

          s.h_prepared_rgb.resize(prep_bytes);
          s.h_packed_blind.resize(blind_bytes);
          CopyD2HAsync(s.h_prepared_rgb.data(), s.d_prepared_rgb->data, prep_bytes, slot.Stream());
          CopyD2HAsync(s.h_packed_blind.data(), s.d_packed_blind->data, blind_bytes, slot.Stream());

          nvjpeg_pool->EncodeFromDeviceRgb(*slot, static_cast<const uint8_t*>(s.d_norm_rgb->data),
                                           win.width, win.height, 95, hdr, s.out_jpeg);
          SynchronizeStream(slot.Stream());
          scratch_guard.completed = true;
          photo_sink->RecordPrecomputed(
              e.id, tr,
              ImageView{s.h_prepared_rgb.data(), geo_input_size, geo_input_size, 3, PixelType::U8},
              s.h_packed_blind, sc.width, sc.height);
          jpeg_to_write = std::move(s.out_jpeg);
        }
        out_image_size = uint64_t(jpeg_to_write.size());
        photo_writer->Submit([destination, bytes = std::move(jpeg_to_write)]() {
          std::ofstream out(destination, std::ios::binary | std::ios::trunc);
          if (!out)
            throw std::runtime_error("Cannot write normalized image: " + destination.u8string());
          if (!bytes.empty())
            out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
          out.close();
          if (!out)
            throw std::runtime_error("Incomplete image write: " + destination.u8string());
        });
        if (FileMetadata(e.source) != e.source_file)
          throw std::runtime_error("Source image changed while normalizing: " + e.name);
      } else if (normalize_delivered_jpegs) {
        PhotometricCorrection corr;
        corr.source_camera = selected.cameras[e.camera];
        corr.vig_coeffs_rgb = vig_coeffs_rgb[e.camera];
        if (cal_it != calibrated_photos.end()) {
          const auto& cp = cal_it->second;
          corr.wb_gains = cp.wb_gains;
          corr.pixel_ev_shift = cp.pixel_ev_shift;
        } else {
          corr.wb_gains = {1.0, 1.0, 1.0};
          corr.pixel_ev_shift = 0.0;
        }
        std::function<void(ImageView)> on_rgb;
        if (photo_sink) {
          on_rgb = [&, id = e.id, cam = e.camera](ImageView rgb) {
            photo_sink->RecordNormalizedRgb(id, cam, rgb);
          };
        }
        ExportNormalizedJpeg(e.source, destination, windows[e.camera], corr, 95,
                             &vig_luts[e.camera], &cpu_vig_maps[e.camera], on_rgb);
        if (FileMetadata(e.source) != e.source_file)
          throw std::runtime_error("Source image changed while normalizing: " + e.name);
        out_image_size = fs::file_size(destination);
      } else {
        CropJpeg(e.source, destination, windows[e.camera]);
        if (FileMetadata(e.source) != e.source_file)
          throw std::runtime_error("Source image changed while cropping: " + e.name);
        out_image_size = fs::file_size(destination);
      }
      rows[i] = {{"image_index", e.id},
                 {"name", e.name},
                 {"camera", e.camera},
                 {"mask_size", uint64_t(0)},
                 {"image_size", out_image_size}};
      const bool has_blur_weights = !blur_weights.empty();
      if (has_blur_weights || photometric_calibrated) {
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
    if (photo_writer)
      photo_writer->Finish();
  }
  if (nvjpeg_pool) {
    export_nvjpeg_decoded = nvjpeg_pool->GpuDecoded();
    export_cpu_decoded = nvjpeg_pool->CpuFallbackDecoded();
    export_nvjpeg_encoded = nvjpeg_pool->GpuEncoded();
    export_cpu_encoded = nvjpeg_pool->CpuFallbackEncoded();
    Log("Export image codec: gpu_dec=" + std::to_string(export_nvjpeg_decoded) +
        ", cpu_dec=" + std::to_string(export_cpu_decoded) +
        ", gpu_enc=" + std::to_string(export_nvjpeg_encoded) +
        ", cpu_enc=" + std::to_string(export_cpu_encoded));
  }
  (void)export_nvjpeg_decoded;
  (void)export_cpu_decoded;
  (void)export_nvjpeg_encoded;
  (void)export_cpu_encoded;
  // Explicitly release all GPU codec/vignetting buffers and raw JPEG pageable cache BEFORE
  // ExportSupervision (TRT geometry inference) and DiffuseRecolorer run so VRAM/RAM never stack.
  free_scratch.clear();
  gpu_vig[0] = {};
  gpu_vig[1] = {};
  norm_tables.reset();
  nvjpeg_pool.reset();
  ClearActiveRawJpegCache();

  std::optional<SupervisionPrecomputedPhotos> precomputed_photos;
  if (photo_sink) {
    precomputed_photos.emplace(photo_sink->Finish());
    photo_sink.reset();
  }
  Json photos = Json::array();
  for (auto& row : rows)
    photos.push_back(std::move(row));
  timed("photos and masks");
  std::optional<SupervisionLasProjections> precomputed_las;
  precomputed_las.emplace(las_proj_job.get());
  shared_surfel_cache.reset();
  Json supervision = ExportSupervision(
      scene, model, masks, pending, options, rolling ? &motion : nullptr, nullptr,
      [roi_future]() { return roi_future.get(); }, &*precomputed_las,
      precomputed_photos ? &*precomputed_photos : nullptr, eff_workers, dynamic_las_filter.get());
  dynamic_las_filter.reset();
  precomputed_photos.reset();
  supervision["photometric_weights"] = {{"enabled", !blur_weights.empty() || photometric_calibrated},
                                        {"storage", "manifest_scalar"}};
  if (!precomputed_las->dynamic_las_filter.is_null())
    supervision["dynamic_las_filter"] = precomputed_las->dynamic_las_filter;
  supervision["las_drift_warp"] = las_drift_warp.Stats().ToJson();
#ifndef GEOSUN_DELIVERY_MODE
  WriteJson(pending / "supervision.json", supervision);
#endif
  precomputed_las.reset();
  InitJobResult init_result = initialization_job.get();
  Json initialization = std::move(init_result.init);
  if (run_recolor) {
    // Run GPU-accelerated diffuse recoloring once ExportSupervision has released TRT/CUDA VRAM,
    // loading diffuse_views.bin a single time for both points3D.ply and init_shards.
    DiffuseRecolorer recolorer(selected, rolling ? &uncropped_motion : nullptr, diffuse_views_path,
                               eff_workers);
    const uint64_t total_ply_pts = initialization.at("points").get<uint64_t>();
    const Json diffuse_ply = recolorer.RecolorPlyBuffer(
        init_result.ply_vertices_buf, total_ply_pts, pending / "sparse/0/points3D.ply");
    std::vector<uint8_t>().swap(init_result.ply_vertices_buf);
    initialization["color"] = "calibrated_multi_view_diffuse_srgb";
    initialization["diffuse_recoloring"] = diffuse_ply;
    initialization["ply_size_bytes"] = fs::file_size(pending / "sparse/0/points3D.ply");
    if (initialization.contains("init_shards") && initialization.at("init_shards").is_object()) {
      const Json diffuse_shards = recolorer.RecolorInitShards(pending / "sparse/0/init_shards");
      initialization["init_shards"]["diffuse_recolored"] = true;
      initialization["init_shards"]["diffuse_recoloring"] = diffuse_shards;
    }
  }
  for (size_t i = 0; i < registered.size(); ++i) {
    const auto mask = pending / kBundleMaskDir / fs::u8path(registered[i]->name + kBundleMaskExt);
    photos[i]["mask_size"] = fs::file_size(mask);
  }
  timed("PLY and supervision");
  const auto registration = ModelRegistration(model, scene);
  const auto& report_quality = report.at("quality");
  auto quality = ModelQuality(model, CropScene(scene, windows),
                              report_quality.at("limits").at("median_px"),
                              report_quality.at("limits").at("p90_px"),
                              rolling ? &motion : nullptr);
  if (report_quality.contains("visual_seams")) {
    const auto& seam_audit = report_quality.at("visual_seams");
    quality["visual_seams"] = seam_audit;
    if (!seam_audit.at("passed").get<bool>()) {
      quality["passed"] = false;
      quality["failures"].push_back("Unresolved visual trajectory seam tear");
    }
  }
  if (!quality.at("passed").get<bool>())
    throw std::runtime_error("Bundle geometry failed acceptance");

  SceneBundle bundle;
  bundle.flags = SceneBundle::kFlagHasMasks | SceneBundle::kFlagHasSupervision |
                 SceneBundle::kFlagHasDepths | SceneBundle::kFlagHasNormals |
                 SceneBundle::kFlagHasSsiDepth | SceneBundle::kFlagHasRayDistance |
                 SceneBundle::kFlagHasNormalsCameraOpenCV | SceneBundle::kFlagHasMetricDepthRanges;
  if (options.fuse_geo_sky)
    bundle.flags |= SceneBundle::kFlagHasSolidMaskBand;
  if (!initialization.is_null()) {
    ApplyRoiCropBoxToBundle(initialization, bundle);
    bundle.init_point_count = initialization.at("points").get<uint64_t>();
    bundle.geom_point_count = initialization.at("voxel_points_before_cap").get<uint64_t>();
    if (initialization.contains("init_shards") && initialization.at("init_shards").is_object())
      bundle.flags |= SceneBundle::kFlagHasInitShards;
  }
  bundle.registered_images = static_cast<uint32_t>(registration.at("registered_images").get<size_t>());
  bundle.selected_images = static_cast<uint32_t>(registration.at("selected_images").get<size_t>());
  std::unordered_map<uint32_t, std::pair<float, float>> depth_ranges;
  for (const auto& row : supervision.at("images")) {
    const uint32_t idx = row.at("image_index").get<uint32_t>();
    const auto& mono = row.at("monocular");
    const double min_d = mono.at("min_distance_m").get<double>();
    const double max_d = mono.at("max_distance_m").get<double>();
    if (std::isfinite(min_d) && std::isfinite(max_d) && min_d > 0.0 && max_d > min_d) {
      depth_ranges.emplace(idx, std::make_pair(static_cast<float>(min_d),
                                               static_cast<float>(max_d)));
    }
  }
  const bool emit_blur_weights = !blur_weights.empty() || photometric_calibrated;
  if (emit_blur_weights)
    bundle.flags |= SceneBundle::kFlagHasBlurWeights;
  if (photometric_calibrated) {
    bundle.flags |= SceneBundle::kFlagHasPhotometricInfo;
    if (active_light_scene)
      bundle.flags |= SceneBundle::kFlagActiveLight;
  }
  if (rolling) {
    bundle.flags |= SceneBundle::kFlagHasRollingShutter;
    if (motion.axis)
      bundle.flags |= SceneBundle::kFlagRsReadoutRows;
    bundle.rs_cameras = {{1, motion.readout[0]}, {2, motion.readout[1]}};
  }
  bundle.images.resize(registered.size());
  for (size_t i = 0; i < registered.size(); ++i) {
    const auto& e = *registered[i];
    auto& rec = bundle.images[i];
    rec.name = e.name;
    rec.camera_id = static_cast<int32_t>(e.camera + 1);
    rec.image_id = static_cast<uint32_t>(i + 1);
    rec.blur_weight = emit_blur_weights
                          ? static_cast<float>(photos[i].at("blur_weight").get<double>())
                          : 1.0f;
    if (const auto dit = depth_ranges.find(e.id); dit != depth_ranges.end()) {
      rec.depth_min_m = dit->second.first;
      rec.depth_max_m = dit->second.second;
    }
    if (const auto cit = calibrated_photos.find(e.id);
        cit != calibrated_photos.end() && std::isfinite(cit->second.residual_ev)) {
      rec.residual_ev = static_cast<float>(cit->second.residual_ev);
    } else {
      rec.residual_ev = std::numeric_limits<float>::quiet_NaN();
    }
    if (rolling) {
      const auto& w = motion.rotation[e.id];
      const auto& v = motion.velocity[e.id];
      const Eigen::Vector3d moved = motion.readout[e.camera] * v;
      rec.rs_rotation = {w.x(), w.y(), w.z()};
      rec.rs_velocity = {v.x(), v.y(), v.z()};
      rec.rs_translation = {moved.x(), moved.y(), moved.z()};
    }
  }
  WriteSceneBundle(pending / "scene.dat", bundle);

#ifndef GEOSUN_DELIVERY_MODE
  if (rolling)
    WriteJson(pending / "rolling_shutter.json", DeliveryShutterJson(scene, model, motion));
  quality["registration"] = registration;
  WriteJson(pending / "quality.json", quality);
  // Stage reports travel with the delivery; production runs remove the work directory.
  WriteJson(pending / "result.json", report);
  WriteJson(pending / "initialization.json", initialization);
  Json sizes = Json::object();
  for (const auto* file : {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"})
    sizes[file] = fs::file_size(pending / "sparse/0" / file);
  Json manifest = {{"project", scene.project.empty() ? std::string() : scene.project.filename().u8string()},
                   {"mask_format", kBundleMaskFormat},
                   {"request", request},
                   {"registration", registration},
                   {"images", photos},
                   {"model_files", sizes},
                   {"initialization", initialization},
                   {"supervision", supervision},
                   {"static_masks", static_summary}};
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
    if (!PathEqualIgnoreCase(fs::u8path(recorded), name))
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
  const bool has_blur_weights = (bundle.flags & SceneBundle::kFlagHasBlurWeights) != 0;
  const bool photometric_images_normalized =
      has_manifest && manifest.contains("request") &&
      manifest.at("request").contains("photometric_normalization") &&
      manifest.at("request").at("photometric_normalization").value("images_normalized", true);

  if ((bundle.flags & SceneBundle::kFlagActiveLight) != 0 &&
      (bundle.flags & SceneBundle::kFlagHasPhotometricInfo) == 0)
    throw std::runtime_error("scene.dat has active light flag without photometric info");
  if ((bundle.flags & SceneBundle::kFlagHasPhotometricInfo) != 0 && has_manifest &&
      manifest.contains("request") && manifest.at("request").contains("photometric_normalization")) {
    const bool manifest_active =
        manifest.at("request").at("photometric_normalization").value("active_light_passthrough", false);
    const bool bundle_active = (bundle.flags & SceneBundle::kFlagActiveLight) != 0;
    if (manifest_active != bundle_active)
      throw std::runtime_error("scene.dat active light flag disagrees with manifest.json");
  }
  if ((bundle.flags & SceneBundle::kFlagHasCropboxRotation) != 0 &&
      (bundle.flags & SceneBundle::kFlagHasCropbox) == 0)
    throw std::runtime_error("scene.dat has cropbox rotation flag without cropbox");
  if ((bundle.flags & SceneBundle::kFlagHasCropbox) != 0) {
    for (double v : bundle.cropbox)
      if (!std::isfinite(v))
        throw std::runtime_error("Nonfinite cropbox in scene.dat");
    for (double v : bundle.cropbox_rotation)
      if (!std::isfinite(v))
        throw std::runtime_error("Nonfinite cropbox rotation in scene.dat");
    if (!(bundle.cropbox[0] < bundle.cropbox[3] && bundle.cropbox[1] < bundle.cropbox[4] &&
          bundle.cropbox[2] < bundle.cropbox[5]))
      throw std::runtime_error("Invalid cropbox min/max ordering in scene.dat");
  }

  Scene scene;
  ShutterMotion motion;
  if (rolling) {
    if (bundle.rs_cameras.size() != 2 || bundle.rs_cameras[0].camera_id != 1 ||
        bundle.rs_cameras[1].camera_id != 2)
      throw std::runtime_error("Invalid motion camera table");
    motion.axis = (bundle.flags & SceneBundle::kFlagRsReadoutRows) != 0;
    motion.readout = {bundle.rs_cameras[0].readout_s, bundle.rs_cameras[1].readout_s};
    for (int c = 0; c < 2; ++c) {
      if (!std::isfinite(motion.readout[c]) ||
          std::abs(motion.readout[c]) > ShutterReadoutBound)
        throw std::runtime_error("Rolling-shutter readout_s exceeds downstream bound");
    }
    motion.rotation.reserve(bundle.images.size());
    motion.velocity.reserve(bundle.images.size());
    for (const auto& rec : bundle.images) {
      if (rec.camera_id < 1 || rec.camera_id > 2)
        throw std::runtime_error("Invalid rolling-shutter camera_id in scene.dat");
      const double readout_s = motion.readout[size_t(rec.camera_id - 1)];
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(rec.rs_rotation[k]) || !std::isfinite(rec.rs_velocity[k]) ||
            !std::isfinite(rec.rs_translation[k]))
          throw std::runtime_error("Nonfinite rolling-shutter motion in scene.dat for " + rec.name);
        if (std::abs(rec.rs_rotation[k]) > ShutterRotationBound)
          throw std::runtime_error("Rolling-shutter rotation exceeds downstream bound for " +
                                   rec.name);
        if (std::abs(rec.rs_translation[k] - readout_s * rec.rs_velocity[k]) > 1e-8)
          throw std::runtime_error(
              "Rolling-shutter translation disagrees with readout_s * velocity for " + rec.name);
      }
      motion.rotation.emplace_back(rec.rs_rotation[0], rec.rs_rotation[1], rec.rs_rotation[2]);
      motion.velocity.emplace_back(rec.rs_velocity[0], rec.rs_velocity[1], rec.rs_velocity[2]);
    }
  }
  const auto model =
      ReadColmap(sparse, scene, nullptr, motion, rolling ? &motion : nullptr);
  if (bundle.images.size() != scene.images.size() ||
      bundle.registered_images != model.Registered())
    throw std::runtime_error("Bundle registration summary differs");

  const char* mask_dir = fs::is_directory(output / ".gs/c0") ? ".gs/c0" : "masks";
  const char* depth_dir = fs::is_directory(output / ".gs/c1") ? ".gs/c1" : "depths";
  const char* normal_dir = fs::is_directory(output / ".gs/c2") ? ".gs/c2" : "normals";
  const bool has_solid_mask_band = (bundle.flags & SceneBundle::kFlagHasSolidMaskBand) != 0;

  if (has_manifest) {
    if (!manifest.contains("mask_format") || !manifest.at("mask_format").is_string() ||
        manifest.at("mask_format").get<std::string>() != kBundleMaskFormat)
      throw std::runtime_error("Invalid or unsupported mask_format in manifest.json");
    if (manifest.at("images").size() != scene.images.size())
      throw std::runtime_error("Bundle exposure count differs");
    if (rolling != fs::exists(output / "rolling_shutter.json"))
      throw std::runtime_error("Rolling-shutter sidecar presence disagrees with scene.dat");
    if (rolling && manifest.contains("rolling_shutter") &&
        fs::file_size(output / "rolling_shutter.json") !=
            manifest.at("rolling_shutter").at("size_bytes").get<uint64_t>())
      throw std::runtime_error("Rolling-shutter file size differs");
  }

  const fs::path mask_root = output / mask_dir;
  if (!fs::is_directory(mask_root))
    throw std::runtime_error("Missing bundle mask directory");
  for (const auto& entry : fs::recursive_directory_iterator(mask_root)) {
    if (entry.is_regular_file() && HasPngExtension(entry.path()))
      throw std::runtime_error("Unexpected PNG mask in bundle mask directory: " +
                               entry.path().filename().u8string());
  }

  std::array<uint8_t, 256> allowed_mask_values{};
  allowed_mask_values[0] = 1;
  allowed_mask_values[255] = 1;
  if (has_solid_mask_band) {
    allowed_mask_values[128] = 1;
    allowed_mask_values[kMaskExteriorTransition] = 1;
    allowed_mask_values[192] = 1;
  }

  const int check_workers = ActiveHardwareProfile().AutoIoWorkers();
  ParallelFor(scene.images.size(), check_workers, 4, [&](size_t idx) {
    const auto& e = scene.images[idx];
    const auto& rec = bundle.images[idx];
    if (rec.name != e.name || rec.camera_id != int32_t(e.camera + 1))
      throw std::runtime_error("Bundle image identity differs");
    const auto image = output / "images" / fs::u8path(e.name);
    const auto mask = mask_root / fs::u8path(e.name + kBundleMaskExt);
    if (!fs::is_regular_file(mask))
      throw std::runtime_error("Missing mask file: " + e.name);
    if (has_manifest) {
      const auto& saved = manifest.at("images")[idx];
      if (saved.at("name") != e.name || saved.at("camera") != e.camera)
        throw std::runtime_error("Manifest image identity differs");
      if (fs::file_size(image) != saved.at("image_size").get<uint64_t>() ||
          fs::file_size(mask) != saved.at("mask_size").get<uint64_t>())
        throw std::runtime_error("Image/mask size differs");
    }
    const auto ih = ImageHeader(image), mh = ImageHeader(mask);
    const auto& camera = model.cameras[e.camera];
    if (ih.at("width") != camera.width || ih.at("height") != camera.height ||
        ih.at("orientation") != 1 || mh.at("width") != camera.width ||
        mh.at("height") != camera.height || mh.at("mode") != "L")
      throw std::runtime_error("Image/mask geometry differs");
    const Image decoded_mask = ReadImage(mask, ImageReadMode::Gray);
    if (decoded_mask.width != camera.width || decoded_mask.height != camera.height ||
        decoded_mask.channels != 1 || decoded_mask.type != PixelType::U8)
      throw std::runtime_error("Decoded mask geometry differs: " + e.name);
    for (uint8_t v : decoded_mask.bytes) {
      if (!allowed_mask_values[v])
        throw std::runtime_error("Invalid mask semantic value " + std::to_string(v) + " in " +
                                 e.name);
    }
    if (has_blur_weights) {
      if (!std::isfinite(rec.blur_weight) || rec.blur_weight <= 0.0f || rec.blur_weight > 1.0f)
        throw std::runtime_error("Photometric blur_weight out of range for " + e.name);
    }
    if (std::isinf(rec.residual_ev))
      throw std::runtime_error("Photometric residual_ev is infinite for " + e.name);
    if (std::isfinite(rec.residual_ev)) {
      if ((bundle.flags & SceneBundle::kFlagHasPhotometricInfo) == 0)
        throw std::runtime_error("scene.dat has finite residual_ev without photometric info for " +
                                 e.name);
      if (std::abs(rec.residual_ev) > 16.0f)
        throw std::runtime_error("Photometric residual_ev out of range for " + e.name);
    }
    if (has_manifest) {
      const auto& saved = manifest.at("images")[idx];
      if (saved.contains("residual_ev") && saved.at("residual_ev").is_number()) {
        const double man_res = saved.at("residual_ev").get<double>();
        if (!std::isfinite(rec.residual_ev) || std::abs(double(rec.residual_ev) - man_res) > 1e-4)
          throw std::runtime_error("scene.dat residual_ev disagrees with manifest.json for " +
                                   e.name);
      } else if (std::isfinite(rec.residual_ev)) {
        throw std::runtime_error("scene.dat has residual_ev missing from manifest.json for " +
                                 e.name);
      }
    }
    if (photometric_images_normalized && ReadJpegExifEv(image).has_value())
      throw std::runtime_error("Normalized JPEG unexpectedly contains EXIF exposure tags: " + e.name);
    if (has_supervision && !(has_manifest && fs::is_regular_file(output / "supervision.json"))) {
      const auto dp = output / depth_dir / fs::u8path(e.name + kSupervisionDepthExt);
      const auto np = output / normal_dir / fs::u8path(e.name + kSupervisionNormalExt);
      if (!fs::is_regular_file(dp) || fs::file_size(dp) == 0 ||
          !fs::is_regular_file(np) || fs::file_size(np) == 0)
        throw std::runtime_error("Missing or empty supervision map for " + e.name);
    }
  });

  if (bundle.init_point_count > 0)
    VerifyInitializationPly(sparse / "points3D.ply", bundle.init_point_count);
  if ((bundle.flags & SceneBundle::kFlagHasInitShards) != 0)
    (void)VerifyInitShards(sparse / "init_shards");

  Json delivery_supervision = nullptr;
  if (has_supervision && has_manifest && fs::is_regular_file(output / "supervision.json")) {
    if (ReadJson(output / "supervision.json") != manifest.at("supervision") ||
        manifest.at("supervision").at("request") != manifest.at("request").at("supervision"))
      throw std::runtime_error("Supervision manifest differs");
    CheckSupervision(output, model, manifest.at("images"), manifest.at("supervision"), depth_dir,
                     normal_dir);
  } else if (has_supervision) {
    delivery_supervision = CheckSupervisionBundle(output, model, bundle, depth_dir, normal_dir);
  }

  Json checked = {{"passed", true},
                  {"images", model.Registered()},
                  {"registered_images", bundle.registered_images},
                  {"selected_images", bundle.selected_images}};
  if (!delivery_supervision.is_null())
    checked["supervision"] = std::move(delivery_supervision);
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
