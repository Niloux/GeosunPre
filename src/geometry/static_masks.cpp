#include "geometry/static_masks_internal.h"
#include "geometry/supervision.h"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

namespace geosun {
using namespace static_masks_internal;

namespace {
struct Labelled {
  Image mask, transient_map;
  ConnectedComponents cc;
};

class BoundedTaskPool {
 public:
  BoundedTaskPool(int workers, size_t max_pending)
      : max_pending_(std::max<size_t>(1, max_pending)) {
    const int n = std::max(1, workers);
    threads_.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
      threads_.emplace_back([this] { WorkerLoop(); });
  }
  ~BoundedTaskPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : threads_)
      if (t.joinable())
        t.join();
  }
  template <class Fn>
  void Enqueue(Fn&& fn) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_space_.wait(lock, [&] { return pending_ < max_pending_ || err_ != nullptr; });
    if (err_)
      std::rethrow_exception(err_);
    queue_.emplace_back(std::forward<Fn>(fn));
    ++pending_;
    lock.unlock();
    cv_work_.notify_one();
  }
  void Wait() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [&] { return pending_ == 0; });
    if (err_) {
      auto ex = err_;
      err_ = nullptr;
      std::rethrow_exception(ex);
    }
  }

 private:
  void WorkerLoop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty())
          return;
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      try {
        task();
      } catch (...) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!err_)
          err_ = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        --pending_;
      }
      cv_space_.notify_all();
      cv_done_.notify_all();
    }
  }
  size_t max_pending_;
  std::mutex mu_;
  std::condition_variable cv_work_, cv_space_, cv_done_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::thread> threads_;
  size_t pending_ = 0;
  bool stopping_ = false;
  std::exception_ptr err_;
};

// Transient components of an image's mask, on the given grid.
Labelled Label(const Context& context, uint32_t id, Point2i grid) {
  const auto& name = context.scene.images[id].name;
  const auto& camera = context.model.cameras[context.model.images[id].camera];
  Labelled out;
  out.mask = ReadImage(context.source(id), ImageReadMode::Gray);
  if (out.mask.width != camera.width || out.mask.height != camera.height)
    throw std::runtime_error("Mask size differs from its camera: " + name);
  const Image& domain = context.domains[context.model.images[id].camera];
  out.transient_map = Resize(AndU8(EqU8(out.mask, 0), domain), grid.x, grid.y, ResizeMode::Nearest);
  out.cc = ConnectedComponentsWithStats(out.transient_map, 8);
  return out;
}

// Pass 1, per image: where each transient candidate is in the world (median LAS point of it).
void Collect(Context& context, uint32_t id, const Image& depth) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto labelled = Label(context, id, {depth.width, depth.height});
  BuildPhotoView(context, id, labelled.mask, depth);
  const double scale_x = double(camera.width) / depth.width, scale_y = double(camera.height) / depth.height;
  const Image& domain = context.domains[model.images[id].camera];
  const Image transient =
      Resize(AndU8(EqU8(labelled.mask, 0), domain), camera.width / ThumbScale,
             camera.height / ThumbScale, ResizeMode::Area);
  context.thumbs[id] = GeU8(transient, 80);
  std::vector<Candidate> found;
  for (int k = 1; k < labelled.cc.count; ++k) {
    const auto& st = labelled.cc.stats[size_t(k)];
    Candidate c;
    c.image = id;
    c.label = k;
    c.area = st.area;
    if (c.area < MinArea)
      continue;
    c.x = st.cx;
    c.y = st.cy;
    const Rect box{st.left, st.top, st.width, st.height};
    const uint32_t cid = model.images[id].camera;
    if (context.grid_rim_bands[cid].width != labelled.cc.width ||
        context.grid_rim_bands[cid].height != labelled.cc.height)
      throw std::runtime_error("Static masks rim band size differs from label grid");
    const Image comp_patch = CropLabelEq(labelled.cc, box, k);
    if (double(c.area) >= OperatorRimMinShare * double(context.full_domain_grid_pixels[cid])) {
      const Image rim_patch = Crop(context.grid_rim_bands[cid], box);
      if (CountNonZero(AndU8(comp_patch, rim_patch)) > 0) {
        c.reason = "operator_rim";
        found.push_back(std::move(c));
        continue;
      }
    }
    const auto pixels = FindNonZero(comp_patch);
    std::array<std::vector<double>, 3> coordinates;
    for (const auto& p : pixels) {
      const double d = depth.At<float>(p.y + box.y, p.x + box.x);
      if (d <= 0)
        continue;
      const Eigen::Vector2d pixel{(p.x + box.x + .5) * scale_x, (p.y + box.y + .5) * scale_y};
      const auto ray = camera.Ray(pixel);
      const Eigen::Vector3d moved = ray * d;
      const Eigen::Vector3d cam_point =
          context.motion ? context.motion->Reference(
                               id, model.images[id].camera,
                               context.motion->Fraction(camera, pixel), moved)
                         : moved;
      const Eigen::Vector3d world =
          context.rotations[id].transpose() * (cam_point - context.translations[id]);
      for (int a = 0; a < 3; ++a)
        coordinates[a].push_back(world[a]);
    }
    if (coordinates[0].size() < size_t(MinSamples) || coordinates[0].size() < pixels.size() * 3 / 10) {
      c.reason = "no_las";
    } else {
      for (int a = 0; a < 3; ++a) {
        auto& values = coordinates[a];
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        c.place[a] = values[values.size() / 2];
      }
      c.located = true;
    }
    found.push_back(std::move(c));
  }
  context.candidates[id] = std::move(found);
  const Image raw_sky = EqU8(labelled.mask, 128);
  if (CountNonZero(raw_sky) > 0) {
    SkyImage sky_info;
    sky_info.has_raw_sky = true;
    sky_info.valid_grid_pixels = context.full_domain_grid_pixels[model.images[id].camera];
    const Image sky_down = Resize(raw_sky, depth.width, depth.height, ResizeMode::Area);
    const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
    const int k_sky = 2 * SkyCoreErosion + 1;
    const Image valid_las = GtF32(depth, 0.f);
    context.las_interior[id] =
        Erode(valid_las, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    for (int k = 1; k < sky_cc.count; ++k) {
      const auto& st = sky_cc.stats[size_t(k)];
      SkyComponent comp;
      comp.label = k;
      comp.area = st.area;
      const Rect box{st.left, st.top, st.width, st.height};
      if (comp.area >= MinArea && box.width > 2 * SkyCoreErosion &&
          box.height > 2 * SkyCoreErosion) {
        const Image patch = CropLabelEq(sky_cc, box, k);
        const Image core =
            Erode(patch, k_sky, k_sky, MorphShape::Ellipse, BorderMode::Constant, 0.0);
        comp.core_area = int(CountNonZero(core));
        if (comp.core_area >= MinArea) {
          const auto core_pixels = FindNonZero(core);
          for (const auto& p : core_pixels)
            if (depth.At<float>(p.y + box.y, p.x + box.x) > 0.f)
              ++comp.core_las;
          if (comp.core_las >= MinSamples &&
              double(comp.core_las) >= SkyLasShare * double(comp.core_area))
            comp.surface = true;
        }
      }
      if (!comp.surface)
        sky_info.open_sky_grid_pixels += comp.area;
      sky_info.components.push_back(comp);
    }
    context.skies[id] = std::move(sky_info);
  }
}

// Pass 2: how many spatially distinct 0.5 m viewpoint cells that see a candidate's place flagged it.
void Judge(Context& context, Candidate& c) {
  const auto& model = context.model;
  struct CellStat {
    int total = 0;
    int flagged = 0;
    double min_t = 1e30;
    double max_t = -1e30;
    Eigen::Vector3d flagged_pos_sum = Eigen::Vector3d::Zero();
  };
  std::map<std::tuple<int, int, int>, CellStat> cells;
  for (uint32_t b = 0; b < model.images.size(); ++b) {
    if (b == c.image || !model.images[b].registered)
      continue;
    if ((context.centers[b] - context.centers[c.image]).norm() < JudgeMinSelfDistM)
      continue;
    const Eigen::Vector3d seen = context.rotations[b] * c.place + context.translations[b];
    const auto& other = model.cameras[model.images[b].camera];
    if (seen.z() <= .3 || seen.norm() < .8 || seen.norm() > MaxRange)
      continue;
    const auto pixel = other.Project(seen);
    const double dx = (pixel.x() - other.params[2]) / other.params[0],
                 dy = (pixel.y() - other.params[3]) / other.params[1];
    if (dx * dx + dy * dy > std::pow(other.Radius(), 2) * ValidShare * ValidShare || pixel.x() < 0 ||
        pixel.y() < 0 || pixel.x() >= other.width || pixel.y() >= other.height)
      continue;
    const Image& thumb = context.thumbs[b];
    const int tx = int(pixel.x() / ThumbScale), ty = int(pixel.y() / ThumbScale);
    bool flagged = false;
    for (int y = std::max(0, ty - 1); y <= std::min(thumb.height - 1, ty + 1) && !flagged; ++y)
      for (int x = std::max(0, tx - 1); x <= std::min(thumb.width - 1, tx + 1); ++x)
        if (thumb.At<uint8_t>(y, x)) {
          flagged = true;
          break;
        }
    const Eigen::Vector3d& cam_pos = context.centers[b];
    const std::tuple<int, int, int> cell_key{int(std::floor(cam_pos.x() / JudgeCellSizeM)),
                                             int(std::floor(cam_pos.y() / JudgeCellSizeM)),
                                             int(std::floor(cam_pos.z() / JudgeCellSizeM))};
    auto& stat = cells[cell_key];
    ++stat.total;
    if (flagged) {
      ++stat.flagged;
      stat.min_t = std::min(stat.min_t, context.seconds[b]);
      stat.max_t = std::max(stat.max_t, context.seconds[b]);
      stat.flagged_pos_sum += cam_pos;
    }
  }
  c.seen = cells.size();
  double first = context.seconds[c.image], last = first;
  Eigen::Vector3d bb_min(1e30, 1e30, 1e30), bb_max(-1e30, -1e30, -1e30);
  for (const auto& [key, stat] : cells) {
    (void)key;
    if (stat.flagged > 0 && 2 * stat.flagged >= stat.total) {
      ++c.flagged;
      first = std::min(first, stat.min_t);
      last = std::max(last, stat.max_t);
      const Eigen::Vector3d mean_p = stat.flagged_pos_sum / double(stat.flagged);
      bb_min = bb_min.cwiseMin(mean_p);
      bb_max = bb_max.cwiseMax(mean_p);
    }
  }
  const double flagged_spread_m = c.flagged >= 2 ? (bb_max - bb_min).norm() : 0.0;
  c.span = last - first;
  if (c.seen < size_t(MinSeen))
    c.reason = "few_views";
  else if (double(c.flagged) / double(c.seen) >= MinRatio && c.span >= MinSpan &&
           flagged_spread_m >= JudgeMinFlaggedSpreadM)
    c.reason = "static";
  else
    c.reason = "dynamic";
}

// Pass 3, per image: static candidates become static in the mask, unless a candidate that stays
// masked is next to them; false-positive sky components and indoor skies become static too.
ApplyCounts Apply(Context& context, uint32_t id, Point2i grid) {
  const auto& model = context.model;
  const auto& camera = model.cameras[model.images[id].camera];
  auto& found = context.candidates[id];
  auto labelled = Label(context, id, grid);
  ApplyCounts counts;
  const bool any = std::any_of(found.begin(), found.end(),
                               [](const Candidate& c) { return c.reason == "static"; });
  if (any) {
    Image stays = labelled.transient_map;
    for (const auto& c : found)
      if (c.reason == "static")
        SetMaskWhere(stays, LabelEq(labelled.cc, c.label), 0);
    const int reach = int(ShadowReach * grid.x);
    stays = Dilate(stays, 2 * reach + 1, 2 * reach + 1, MorphShape::Ellipse);
    Image restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
    for (auto& c : found) {
      if (c.reason != "static")
        continue;
      const Image region = LabelEq(labelled.cc, c.label);
      if (CountNonZero(AndU8(stays, region)))
        c.reason = "static_near_masked";
      else
        SetMaskWhere(restored, region, 255);
    }
    if (CountNonZero(restored)) {
      Image region = Resize(restored, camera.width, camera.height, ResizeMode::Nearest);
      region = Dilate(region, 5, 5, MorphShape::Rect);
      const Image change =
          AndU8(AndU8(region, EqU8(labelled.mask, 0)), context.domains[model.images[id].camera]);
      counts.person_unmasked = uint64_t(CountNonZero(change));
      SetMaskWhere(labelled.mask, change, 255);
    }
  }
  const auto& sky_info = context.skies[id];
  if (sky_info.has_raw_sky) {
    const Image raw_sky = EqU8(labelled.mask, 128);
    if (!context.keep_sky) {
      counts.sky_cleared = uint64_t(CountNonZero(raw_sky));
      SetMaskWhere(labelled.mask, raw_sky, 255);
    } else if (std::any_of(sky_info.components.begin(), sky_info.components.end(),
                           [](const SkyComponent& c) { return c.surface; })) {
      const Image sky_down = Resize(raw_sky, grid.x, grid.y, ResizeMode::Area);
      const ConnectedComponents sky_cc = ConnectedComponentsWithStats(GtU8(sky_down, 0), 8);
      Image sky_restored = Image::Create(grid.x, grid.y, 1, PixelType::U8, true);
      for (const auto& comp : sky_info.components)
        if (comp.surface)
          SetMaskWhere(sky_restored, LabelEq(sky_cc, comp.label), 255);
      sky_restored = Dilate(sky_restored, 3, 3, MorphShape::Rect);
      const Image full_sky_restored =
          Resize(sky_restored, camera.width, camera.height, ResizeMode::Nearest);
      const Image sky_change = AndU8(full_sky_restored, raw_sky);
      counts.sky_cleared = uint64_t(CountNonZero(sky_change));
      SetMaskWhere(labelled.mask, sky_change, 255);
    }
  }
  const uint32_t cam_idx = model.images[id].camera;
  if (!context.rig_masks[cam_idx].Empty()) {
    const Image rig_up =
        Resize(context.rig_masks[cam_idx], camera.width, camera.height, ResizeMode::Linear);
    const Image rig_change =
        AndU8(AndU8(GeU8(rig_up, 128), context.full_domains[cam_idx]), NeqU8(labelled.mask, 0));
    counts.rig_masked = uint64_t(CountNonZero(rig_change));
    SetMaskWhere(labelled.mask, rig_change, 0);
  }
  if (context.keep_sky && CountNonZero(EqU8(labelled.mask, 128)) > 0)
    RefineOutdoorSkyBoundary(context, id, labelled.mask, counts);
  const auto cols_max = ReduceMaxCols(labelled.mask);
  const auto rows_max = ReduceMaxRows(labelled.mask);
  for (int x = 0; x < labelled.mask.width; ++x)
    if (cols_max[size_t(x)]) {
      counts.x0 = std::min(counts.x0, x);
      counts.x1 = x + 1;
    }
  for (int y = 0; y < labelled.mask.height; ++y)
    if (rows_max[size_t(y)]) {
      counts.y0 = std::min(counts.y0, y);
      counts.y1 = y + 1;
    }
  const auto path = context.destination(id);
  fs::create_directories(path.parent_path());
  WriteImage(path, labelled.mask, 1);
  auto& diffuse_w = context.photo_views[id].diffuse_weight;
  if (!diffuse_w.Empty()) {
    const Image non_keep_small =
        Resize(NeqU8(labelled.mask, 255), diffuse_w.width, diffuse_w.height, ResizeMode::Area);
    SetMaskWhere(diffuse_w, GeU8(non_keep_small, DiffuseNonKeepMaxArea), 0);
  }
  return counts;
}
}  // namespace

Json StaticMaskRules() {
  return {{"flagged_share_minimum", MinRatio},
          {"span_seconds_minimum", MinSpan},
          {"views_seeing_minimum", MinSeen},
          {"max_range_m", MaxRange},
          {"shadow_reach", ShadowReach},
          {"operator_rim_min_share", OperatorRimMinShare},
          {"judge_min_self_dist_m", JudgeMinSelfDistM},
          {"judge_cell_size_m", JudgeCellSizeM},
          {"judge_min_flagged_spread_m", JudgeMinFlaggedSpreadM},
          {"rig_min_move_dist_m", RigMinMoveDistM},
          {"rig_fallback_move_dist_m", RigFallbackMoveDistM},
          {"rig_min_frames", RigMinFrames},
          {"rig_max_frames", RigMaxFrames},
          {"rig_min_grad_coherence", RigMinGradCoh},
          {"rig_min_grad_norm", RigMinGradNorm},
          {"rig_min_comp_area", RigMinCompArea},
          {"rig_dilate_radius", RigDilateRadius},
          {"rig_max_comp_share", RigMaxCompShare},
          {"rig_max_total_share", RigMaxTotalShare},
          {"sky_core_erosion_pixels", SkyCoreErosion},
          {"sky_las_share_minimum", SkyLasShare},
          {"sky_image_share_minimum", SkyImageMinShare},
          {"sky_scene_image_share_minimum", SkySceneMinImageShare},
          {"sky_scene_images_minimum", SkySceneMinImages},
          {"sky_edge_guided_filter_radius_4k", SkyEdgeGuidedRadius4k},
          {"sky_edge_alpha_threshold", SkyEdgeAlphaThreshold},
          {"sky_canopy_pore_max_area_4k", SkyCanopyPoreMaxArea4k},
          {"sky_canopy_foliage_border_share", SkyCanopyFoliageBorderShare},
          {"photo_grid_size", PhotoGridSize},
          {"photo_min_depth_m", PhotoMinDepthM},
          {"photo_max_depth_m", PhotoMaxDepthM},
          {"photo_max_depth_grad", PhotoMaxDepthGrad},
          {"diffuse_non_keep_max_area", DiffuseNonKeepMaxArea},
          {"blur_min_edges", BlurMinEdges},
          {"blur_min_images_per_lens", BlurMinImagesPerLens},
          {"blur_min_motion_deg_s", BlurMinMotionDegS},
          {"blur_motion_start_rel", BlurMotionStartRel},
          {"blur_motion_full_rel", BlurMotionFullRel},
          {"blur_motion_min_weight", BlurMotionMinWeight},
          {"blur_severe_start_rel", BlurSevereStartRel},
          {"blur_severe_full_rel", BlurSevereFullRel},
          {"blur_severe_min_weight", BlurSevereMinWeight},
          {"photometric_calibration", PhotometricRules()}};
}

Json StaticMasks(const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
                 const LasHeader& header, LasSurfelCache& cache,
                 const std::function<fs::path(uint32_t)>& source,
                 const std::function<fs::path(uint32_t)>& destination) {
  const auto started = Clock::now();
  Context context{scene, model, motion, source, destination};
  context.thumbs.resize(model.images.size());
  context.las_interior.resize(model.images.size());
  context.candidates.resize(model.images.size());
  context.skies.resize(model.images.size());
  context.photo_data.resize(model.images.size());
  context.photo_views.resize(model.images.size());
  for (int c = 0; c < 2; ++c) {
    Image domain = model.cameras[c].Mask();
    context.full_domains[c] = domain;
    const auto grid_cam = MapCamera(model.cameras[c], MapSize);
    const Image grid_domain = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    context.full_domain_grid_pixels[c] = int(CountNonZero(grid_domain));
    domain = Erode(domain, 31, 31, MorphShape::Ellipse);
    context.domains[c] = domain;
    const Image eroded_grid = Resize(domain, grid_cam.width, grid_cam.height, ResizeMode::Nearest);
    const Image inner_grid =
        Erode(eroded_grid, 9, 9, MorphShape::Ellipse, BorderMode::Constant, 0.0);
    context.grid_rim_bands[c] = AndU8(GtU8(eroded_grid, 0), EqU8(inner_grid, 0));

    auto& pg = context.photo_grids[c];
    pg.grid_cam = MapCamera(model.cameras[c], PhotoGridSize);
    pg.width = pg.grid_cam.width;
    pg.height = pg.grid_cam.height;
    pg.scale_x = double(pg.width) / double(model.cameras[c].width);
    pg.scale_y = double(pg.height) / double(model.cameras[c].height);
    pg.domain = pg.grid_cam.Mask();
    pg.rays.resize(size_t(pg.width) * size_t(pg.height));
    pg.rho.resize(size_t(pg.width) * size_t(pg.height), 0.f);
    for (int y = 0; y < pg.height; ++y) {
      const uint8_t* dp = pg.domain.Row<uint8_t>(y);
      for (int x = 0; x < pg.width; ++x) {
        if (!dp[x])
          continue;
        const size_t gidx = size_t(y) * size_t(pg.width) + size_t(x);
        const Eigen::Vector3d ray = model.cameras[c].Ray(
            {(x + 0.5) / pg.scale_x, (y + 0.5) / pg.scale_y});
        pg.rays[gidx] = ray;
        const double theta = std::acos(std::clamp(ray.z(), -1.0, 1.0));
        pg.rho[gidx] = float(theta / (80.0 * Pi / 180.0));
      }
    }
  }
  for (const auto& image : model.images) {
    context.rotations.push_back(image.pose.Rotation().toRotationMatrix());
    context.translations.push_back(image.pose.Translation());
    context.centers.push_back(image.pose.Center());
  }
  // Exposure times from the names: week-second-millisecond_frame-lens.
  for (const auto& image : scene.images) {
    const auto file = fs::u8path(image.name).filename().u8string();
    int week, second, millisecond;
    if (std::sscanf(file.c_str(), "%d-%d-%d_", &week, &second, &millisecond) != 3)
      throw std::runtime_error("Cannot read the exposure time from " + image.name);
    context.seconds.push_back(week * 604800. + second + millisecond / 1000.);
  }
  // Pass 1: every image's candidates and their places, while the LAS is projected.
  const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  const int pool_workers = std::clamp(workers, 1, 12);
  size_t images = 0;
  {
    BoundedTaskPool pool(pool_workers, size_t(pool_workers) * 2);
    ProjectLasDepths(cache, header, model, motion, MapSize,
                     [&](uint32_t id, Image&& depth) {
                       pool.Enqueue([&context, id, depth = std::move(depth)]() {
                         Collect(context, id, depth);
                       });
                       if (++images % 64 == 0)
                         Log("Static masks: located " + std::to_string(images) + "/" +
                             std::to_string(model.Registered()));
                     });
    pool.Wait();
  }
  // Pass 2: judge every candidate against all views.
  std::vector<std::pair<uint32_t, size_t>> work;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    for (size_t k = 0; k < context.candidates[i].size(); ++k)
      if (context.candidates[i][k].located)
        work.emplace_back(i, k);
  ParallelFor(work.size(), workers, 4, [&](size_t i) {
    Judge(context, context.candidates[work[i].first][work[i].second]);
  });
  // Scene-level sky decision before Pass 2.5 and Pass 3.
  std::vector<uint32_t> written;
  for (uint32_t i = 0; i < model.images.size(); ++i)
    if (model.images[i].registered)
      written.push_back(i);
  size_t raw_sky_images = 0, open_sky_images = 0, surface_sky_components = 0;
  for (const auto id : written) {
    const auto& s = context.skies[id];
    if (!s.has_raw_sky)
      continue;
    ++raw_sky_images;
    for (const auto& comp : s.components)
      surface_sky_components += comp.surface ? 1 : 0;
    if (s.valid_grid_pixels > 0 &&
        double(s.open_sky_grid_pixels) >= SkyImageMinShare * double(s.valid_grid_pixels))
      ++open_sky_images;
  }
  const size_t min_open_images = std::min<size_t>(SkySceneMinImages, (written.size() + 1) / 2);
  context.keep_sky =
      open_sky_images >= min_open_images &&
      double(open_sky_images) >= SkySceneMinImageShare * double(written.size());
  // Pass 2.25: per-lens fixed rig self-occlusion detection before photometric calibration.
  DetectFixedRigOccluders(context, written);
  // Pass 2.5: multi-view photometric outlier detection (moving shadows and specular glare).
  DetectPhotometricTransients(context, written, workers);
  // Pass 3: the new masks, on the same grid as pass 1.
  const auto map_camera = [&](uint32_t id) { return MapCamera(model.cameras[model.images[id].camera], MapSize); };
  std::vector<ApplyCounts> applied(model.images.size());
  ParallelFor(written.size(), workers, 1, [&](size_t i) {
    const auto grid = map_camera(written[i]);
    applied[written[i]] = Apply(context, written[i], {grid.width, grid.height});
  });
  if (context.photo_cal.calibrated && !written.empty()) {
    std::vector<DiffuseViewRecord> records;
    records.reserve(written.size());
    for (const uint32_t id : written) {
      auto& data = context.photo_data[id];
      auto& view = context.photo_views[id];
      if (!data.depth.Empty() && !view.diffuse_weight.Empty() && !view.srgb_cal.Empty()) {
        records.push_back({id, model.images[id].camera, std::move(data.depth),
                           std::move(view.diffuse_weight), std::move(view.srgb_cal)});
      }
    }
    if (!records.empty()) {
      WriteDiffuseViewsArchive(context.destination(written.front()).parent_path() / "diffuse_views.bin",
                               context.photo_grids, records);
    }
  }
  Json rows = Json::array();
  std::map<std::string, size_t> reasons;
  uint64_t pixels = 0, rig_pixels = 0, sky_pixels = 0, sky_edge_to_sky = 0, sky_edge_to_static = 0;
  uint64_t static_grid_px = 0;
  double weight_sum = 0.0;
  size_t changed = 0, rig_changed = 0, sky_changed = 0, sky_edge_refined = 0;
  std::array<std::array<int, 4>, 2> camera_extents{
      {{INT_MAX, INT_MAX, 0, 0}, {INT_MAX, INT_MAX, 0, 0}}};
  for (const auto id : written) {
    if (applied[id].x1 > applied[id].x0 && applied[id].y1 > applied[id].y0) {
      auto& ext = camera_extents[model.images[id].camera];
      ext[0] = std::min(ext[0], applied[id].x0);
      ext[1] = std::min(ext[1], applied[id].y0);
      ext[2] = std::max(ext[2], applied[id].x1);
      ext[3] = std::max(ext[3], applied[id].y1);
    }
    pixels += applied[id].person_unmasked;
    changed += applied[id].person_unmasked > 0;
    rig_pixels += applied[id].rig_masked;
    rig_changed += applied[id].rig_masked > 0;
    sky_pixels += applied[id].sky_cleared;
    sky_changed += applied[id].sky_cleared > 0;
    sky_edge_to_sky += applied[id].sky_edge_to_sky;
    sky_edge_to_static += applied[id].sky_edge_to_static;
    sky_edge_refined += (applied[id].sky_edge_to_sky > 0 || applied[id].sky_edge_to_static > 0);
    static_grid_px += context.photo_views[id].static_grid_px;
    weight_sum += context.photo_views[id].weight_sum;
    for (const auto& c : context.candidates[id]) {
      ++reasons[c.reason];
      Json row = {{"image_index", id},
                  {"name", scene.images[id].name},
                  {"area", c.area},
                  {"x", c.x},
                  {"y", c.y},
                  {"reason", c.reason}};
      if (c.located)
        row["place"] = {c.place.x(), c.place.y(), c.place.z()};
      if (c.seen) {
        row["seen"] = c.seen;
        row["flagged"] = c.flagged;
        row["ratio"] = double(c.flagged) / double(c.seen);
        row["span_seconds"] = c.span;
      }
      rows.push_back(std::move(row));
    }
  }
  Json exposure_ev = Json::array();
  Json blur_weights = Json::array();
  if (context.photo_cal.calibrated) {
    for (const auto id : written) {
      const double bw = double(context.photo_views[id].blur_weight);
      blur_weights.push_back({{"image_index", id}, {"blur_weight", bw}});
      if (context.photo_cal.exposure_valid[id]) {
        const auto& wb = context.photo_cal.wb_gains[id];
        exposure_ev.push_back({{"image_index", id},
                               {"ev", context.photo_cal.exposure_ev[id]},
                               {"pixel_ev_shift", context.photo_cal.pixel_ev_shift[id]},
                               {"residual_ev", context.photo_cal.residual_ev[id]},
                               {"wb_gains", {wb[0], wb[1], wb[2]}},
                               {"blur_weight", bw}});
      }
    }
  }
  const auto& pm = context.photo_cal.report;
  const double holdout_p50 =
      pm.contains("holdout") ? pm.at("holdout").value("lum_after_p50_ev", 0.0) : 0.0;
  const double new_clip_pct =
      100.0 * (pm.contains("homogenization") ? pm.at("homogenization").value("new_clip_rate", 0.0)
                                             : 0.0);
  const double mean_static_weight =
      static_grid_px > 0 ? weight_sum / double(static_grid_px) : 1.0;
  const size_t blur_attenuated =
      pm.contains("motion_blur") ? pm.at("motion_blur").value("attenuated_images", size_t(0)) : 0;
  (void)holdout_p50;
  (void)new_clip_pct;
  (void)blur_attenuated;
  Log("Static masks: unmasked " + std::to_string(pixels) + " person pixels (" +
      std::to_string(changed) + " images), rig masked " + std::to_string(rig_pixels) + " px (" +
      std::to_string(rig_changed) + " images, shares=[" +
      std::to_string(100.0 * context.rig_mask_share[0]) + "%, " +
      std::to_string(100.0 * context.rig_mask_share[1]) + "%]), sky " +
      std::string(context.keep_sky ? "kept" : "cleared (indoor)") + ", cleared " +
      std::to_string(sky_pixels) + " sky pixels (" + std::to_string(sky_changed) +
      " images), edge refined " + std::to_string(sky_edge_refined) + " images (+" +
      std::to_string(sky_edge_to_sky) + " sky, +" + std::to_string(sky_edge_to_static) +
      " static), photometric " +
      std::string(context.photo_cal.calibrated ? "calibrated" : "uncalibrated") +
      " (holdout_p50=" + std::to_string(holdout_p50) + " EV, new_clip=" +
      std::to_string(new_clip_pct) + "%, wb=" +
      std::string(context.photo_cal.wb_calibrated ? "calibrated" : "off") +
      ", mean_blur_w=" + std::to_string(mean_static_weight) + ", blur_atten=" +
      std::to_string(blur_attenuated) + ") in " +
      std::to_string(context.photo_seconds) + " s");
  Json photometric_report = context.photo_cal.report;
  photometric_report["diffuse_weights"] = {{"static_grid_pixels", static_grid_px},
                                           {"mean_static_weight", mean_static_weight}};
  photometric_report["seconds"] = context.photo_seconds;
  Json camera_extents_json = Json::array();
  for (int c = 0; c < 2; ++c)
    camera_extents_json.push_back(
        {camera_extents[c][0], camera_extents[c][1], camera_extents[c][2], camera_extents[c][3]});
  return {{"images", written.size()},
          {"images_changed", changed},
          {"components", rows.size()},
          {"unmasked_pixels", pixels},
          {"rig_occluder",
           {{"selected_frames", {context.rig_selected_frames[0], context.rig_selected_frames[1]}},
            {"mask_share", {context.rig_mask_share[0], context.rig_mask_share[1]}},
            {"masked_images", rig_changed},
            {"masked_pixels", rig_pixels}}},
          {"reasons", reasons},
          {"camera_nonzero_extents", std::move(camera_extents_json)},
          {"sky",
           {{"kept", context.keep_sky},
            {"images_with_raw_sky", raw_sky_images},
            {"images_with_open_sky", open_sky_images},
            {"surface_components", surface_sky_components},
            {"images_changed", sky_changed},
            {"cleared_pixels", sky_pixels},
            {"edge_refined_images", sky_edge_refined},
            {"edge_to_sky_pixels", sky_edge_to_sky},
            {"edge_to_static_pixels", sky_edge_to_static}}},
          {"photometric", std::move(photometric_report)},
          {"rules", StaticMaskRules()},
          {"seconds", Seconds(started)},
          {"exposure_ev", exposure_ev},
          {"blur_weights", blur_weights},
          {"component_rows", rows}};
}
}  // namespace geosun
