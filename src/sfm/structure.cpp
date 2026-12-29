#include "sfm/structure.h"
#include "alignment/alignment.h"
#include "io/cache.h"
#include "sfm/sfm_internal.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

namespace geosun {
namespace {

constexpr double kSeamPointReprojGatePx = 4.5;
constexpr double kSeamCurrProjectGatePx = 6.0;
constexpr double kSeamTightProjectGatePx = 3.5;
constexpr double kSeamMaxTranslationM = 30.0;

struct SeamRecord {
  uint32_t a = 0;
  uint32_t b = 0;
  size_t pair_inliers = 0;
  size_t shared_good_points = 0;
  bool has_ba = false;
  bool has_ab = false;
  size_t inliers_ba = 0, inliers_ab = 0;
  double median_px_ba = 0.0, median_px_ab = 0.0;
  double gap_m = 0.0;
  double rotation_gap_deg = 0.0;
};

struct DirectionalSeamPnP {
  bool ok = false;
  Pose pose;
  size_t inliers = 0;
  size_t cells = 0;
  double median_px = INFINITY;
  double gap_m = 0.0;
  double rot_gap_deg = 0.0;
};

bool ValidLocalPoint(const Reconstruction& model, uint32_t img_id, uint32_t feat_id,
                     size_t min_track_len, Eigen::Vector3d& out_xyz,
                     const ShutterMotion* motion = nullptr) {
  const auto& img = model.images[img_id];
  if (feat_id >= img.points.size())
    return false;
  const uint64_t pid = img.points[feat_id];
  if (pid == NoPoint || pid >= model.points.size())
    return false;
  const auto& pt = model.points[pid];
  if (pt.track.size() < min_track_len || !pt.xyz.allFinite())
    return false;
  const auto& cam = model.cameras[img.camera];
  Eigen::Vector3d v = img.pose.Apply(pt.xyz);
  if (v.z() <= 1e-4 || !v.allFinite())
    return false;
  if (motion) {
    v = motion->Apply(img_id, img.camera, motion->Fraction(cam, img.pixels[feat_id]), v);
    if (v.z() <= 1e-4 || !v.allFinite())
      return false;
  }
  const double err = (cam.Project(v) - img.pixels[feat_id]).norm();
  if (!std::isfinite(err) || err > kSeamPointReprojGatePx)
    return false;
  out_xyz = pt.xyz;
  return true;
}

DirectionalSeamPnP RunDirectionalSeamPnP(
    const Reconstruction& model, uint32_t source_id, uint32_t target_id,
    const std::vector<Eigen::Vector3d>& pts_src, const std::vector<uint32_t>& feats_tgt,
    const Eigen::Matrix3d& R_pred_tgt, size_t curr_inliers, size_t curr_tight_inliers,
    double curr_median_px, double max_median_px, const ShutterMotion* motion) {
  DirectionalSeamPnP out;
  if (pts_src.size() < 24 || pts_src.size() != feats_tgt.size())
    return out;
  if (!std::isfinite(curr_median_px) || curr_median_px < 6.0)
    return out;
  const auto& tgt_img = model.images[target_id];
  const auto& tgt_cam = model.cameras[tgt_img.camera];
  Pose est;
  size_t inl = 0, cells = 0;
  if (motion) {
    ModelImage comp_img;
    comp_img.camera = tgt_img.camera;
    comp_img.pixels.reserve(pts_src.size());
    std::vector<Eigen::Vector3d> comp_pts;
    std::vector<uint32_t> comp_feats;
    comp_pts.reserve(pts_src.size());
    comp_feats.reserve(pts_src.size());
    const Eigen::Matrix3d R_pred_t = R_pred_tgt.transpose();
    const double dt = motion->readout[tgt_img.camera];
    const Eigen::Vector3d vel = motion->velocity[target_id];
    for (size_t k = 0; k < pts_src.size(); ++k) {
      const Eigen::Vector2d px = tgt_img.pixels[feats_tgt[k]];
      const double s = motion->Fraction(tgt_cam, px);
      Eigen::Vector3d ray_obs;
      try {
        ray_obs = tgt_cam.Ray(px);
      } catch (const std::runtime_error&) {
        continue;
      }
      const Eigen::Vector3d ray_ref =
          RodriguesMatrix(-s * motion->rotation[target_id]) * ray_obs;
      if (ray_ref.z() <= 1e-4)
        continue;
      const Eigen::Vector2d comp_px = tgt_cam.Project(ray_ref);
      if (!comp_px.allFinite())
        continue;
      comp_feats.push_back(uint32_t(comp_img.pixels.size()));
      comp_img.pixels.push_back(comp_px);
      comp_pts.push_back(pts_src[k] - R_pred_t * (s * dt * vel));
    }
    if (comp_pts.size() < 24)
      return out;
    if (!SolvePnPKnownRotation(tgt_cam, comp_img, comp_pts, comp_feats, R_pred_tgt, nullptr,
                               target_id, est, &inl, &cells))
      return out;
  } else {
    if (!SolvePnPKnownRotation(tgt_cam, tgt_img, pts_src, feats_tgt, R_pred_tgt, nullptr, target_id,
                               est, &inl, &cells))
      return out;
  }
  if (inl < 40 || cells < MinimumImageCells || double(inl) < double(pts_src.size()) * 0.25)
    return out;

  const Eigen::Matrix3d R_est = est.Rotation().toRotationMatrix();
  if (RotationAngleDeg(R_est * R_pred_tgt.transpose()) > 3.5)
    return out;

  std::vector<double> errs;
  errs.reserve(inl);
  size_t est_tight_inliers = 0;
  for (size_t k = 0; k < pts_src.size(); ++k) {
    Eigen::Vector3d v = est.Apply(pts_src[k]);
    if (motion) {
      const double s = motion->Fraction(tgt_cam, tgt_img.pixels[feats_tgt[k]]);
      v = motion->Apply(target_id, tgt_img.camera, s, v);
    }
    if (v.z() <= 1e-4)
      continue;
    const double e = (tgt_cam.Project(v) - tgt_img.pixels[feats_tgt[k]]).norm();
    if (std::isfinite(e) && e <= kSeamCurrProjectGatePx) {
      errs.push_back(e);
      if (e <= kSeamTightProjectGatePx)
        ++est_tight_inliers;
    }
  }
  if (errs.size() < 40)
    return out;
  const bool improves_loose = (inl > curr_inliers + 12 && inl * 20 >= curr_inliers * 23);
  const bool improves_tight =
      (est_tight_inliers > curr_tight_inliers + 16 && est_tight_inliers * 4 >= curr_tight_inliers * 5);
  if (!improves_loose && !improves_tight)
    return out;
  const double med = Quantile(errs, 0.5);
  if (!std::isfinite(med) || med > max_median_px || curr_median_px < 2.5 * med)
    return out;

  const Eigen::Vector3d step_est = est.Center() - model.images[source_id].pose.Center();
  if (!step_est.allFinite() || step_est.norm() > kSeamMaxTranslationM)
    return out;

  out.ok = true;
  out.pose = est;
  out.inliers = inl;
  out.cells = cells;
  out.median_px = med;
  out.gap_m = (est.Center() - tgt_img.pose.Center()).norm();
  out.rot_gap_deg = RotationAngleDeg(R_est * tgt_img.pose.Rotation().toRotationMatrix().transpose());
  return out;
}

bool EvaluateBidirectionalSeamPair(const Reconstruction& model, uint32_t a, uint32_t b,
                                   const std::vector<Match>& matches, bool swapped,
                                   size_t min_track_len, size_t max_shared_gate,
                                   const Eigen::Matrix3d& R_pred_b,
                                   const Eigen::Matrix3d& R_pred_a,
                                   const ShutterMotion* motion, double max_median_px,
                                   double severe_gap_m, SeamRecord& out) {
  if (matches.size() < 48)
    return false;
  const auto& img_a = model.images[a];
  const auto& img_b = model.images[b];
  if (!img_a.registered || !img_b.registered)
    return false;
  const auto& cam_a = model.cameras[img_a.camera];
  const auto& cam_b = model.cameras[img_b.camera];

  size_t shared_good = 0;
  size_t curr_inl_ba = 0, curr_inl_ab = 0;
  size_t curr_tight_ba = 0, curr_tight_ab = 0;
  std::vector<double> curr_errs_ba, curr_errs_ab;
  std::vector<Eigen::Vector3d> pts_a, pts_b;
  std::vector<uint32_t> feats_b_for_a, feats_a_for_b;
  pts_a.reserve(matches.size());
  pts_b.reserve(matches.size());
  feats_b_for_a.reserve(matches.size());
  feats_a_for_b.reserve(matches.size());
  curr_errs_ba.reserve(matches.size());
  curr_errs_ab.reserve(matches.size());

  for (const auto& m : matches) {
    const uint32_t fa = swapped ? m.b : m.a;
    const uint32_t fb = swapped ? m.a : m.b;
    Eigen::Vector3d xa, xb;
    const bool va = ValidLocalPoint(model, a, fa, min_track_len, xa, motion);
    const bool vb = ValidLocalPoint(model, b, fb, min_track_len, xb, motion);
    if (va && vb && img_a.points[fa] == img_b.points[fb])
      ++shared_good;
    if (va) {
      pts_a.push_back(xa);
      feats_b_for_a.push_back(fb);
      const Eigen::Vector3d v =
          motion ? Exposed(model, *motion, {b, fb}, xa) : img_b.pose.Apply(xa);
      if (v.z() > 1e-4) {
        const double e = (cam_b.Project(v) - img_b.pixels[fb]).norm();
        curr_errs_ba.push_back(std::isfinite(e) ? e : 1e4);
        if (e <= kSeamCurrProjectGatePx) {
          ++curr_inl_ba;
          if (e <= kSeamTightProjectGatePx)
            ++curr_tight_ba;
        }
      } else {
        curr_errs_ba.push_back(1e4);
      }
    }
    if (vb) {
      pts_b.push_back(xb);
      feats_a_for_b.push_back(fa);
      const Eigen::Vector3d v =
          motion ? Exposed(model, *motion, {a, fa}, xb) : img_a.pose.Apply(xb);
      if (v.z() > 1e-4) {
        const double e = (cam_a.Project(v) - img_a.pixels[fa]).norm();
        curr_errs_ab.push_back(std::isfinite(e) ? e : 1e4);
        if (e <= kSeamCurrProjectGatePx) {
          ++curr_inl_ab;
          if (e <= kSeamTightProjectGatePx)
            ++curr_tight_ab;
        }
      } else {
        curr_errs_ab.push_back(1e4);
      }
    }
  }
  if (shared_good >= max_shared_gate)
    return false;
  if (pts_a.size() < 24 && pts_b.size() < 24)
    return false;
  const double curr_med_ba = curr_errs_ba.empty() ? 0.0 : Quantile(curr_errs_ba, 0.5);
  const double curr_med_ab = curr_errs_ab.empty() ? 0.0 : Quantile(curr_errs_ab, 0.5);
  if (curr_med_ba < 6.0 && curr_med_ab < 6.0)
    return false;

  const auto res_ba = RunDirectionalSeamPnP(model, a, b, pts_a, feats_b_for_a, R_pred_b,
                                            curr_inl_ba, curr_tight_ba, curr_med_ba, max_median_px,
                                            motion);
  const auto res_ab = RunDirectionalSeamPnP(model, b, a, pts_b, feats_a_for_b, R_pred_a,
                                            curr_inl_ab, curr_tight_ab, curr_med_ab, max_median_px,
                                            motion);
  if (!res_ba.ok && !res_ab.ok)
    return false;
  if (pts_a.size() >= 24 && pts_b.size() >= 24 && !(res_ba.ok && res_ab.ok))
    return false;

  SeamRecord s;
  s.a = a;
  s.b = b;
  s.pair_inliers = matches.size();
  s.shared_good_points = shared_good;
  if (res_ba.ok && res_ab.ok) {
    const Eigen::Vector3d d_ba = res_ba.pose.Center() - img_a.pose.Center();
    const Eigen::Vector3d d_ab = img_b.pose.Center() - res_ab.pose.Center();
    if ((d_ba - d_ab).norm() > std::max(0.35, 0.35 * std::max(d_ba.norm(), d_ab.norm())))
      return false;
    s.has_ba = true;
    s.has_ab = true;
    s.inliers_ba = res_ba.inliers;
    s.inliers_ab = res_ab.inliers;
    s.median_px_ba = res_ba.median_px;
    s.median_px_ab = res_ab.median_px;
    s.gap_m = 0.5 * (res_ba.gap_m + res_ab.gap_m);
    s.rotation_gap_deg = 0.5 * (res_ba.rot_gap_deg + res_ab.rot_gap_deg);
  } else {
    const auto& one = res_ba.ok ? res_ba : res_ab;
    if (one.inliers < 64 || one.cells < 10 || one.median_px > 2.5)
      return false;
    if (res_ba.ok) {
      s.has_ba = true;
      s.inliers_ba = one.inliers;
      s.median_px_ba = one.median_px;
    } else {
      s.has_ab = true;
      s.inliers_ab = one.inliers;
      s.median_px_ab = one.median_px;
    }
    s.gap_m = one.gap_m;
    s.rotation_gap_deg = one.rot_gap_deg;
  }
  if (s.gap_m < severe_gap_m)
    return false;
  out = s;
  return true;
}

Json SeamToJson(const Scene& scene, const SeamRecord& s) {
  return {{"image_a", s.a},
          {"image_b", s.b},
          {"name_a", s.a < scene.images.size() ? scene.images[s.a].name : ""},
          {"name_b", s.b < scene.images.size() ? scene.images[s.b].name : ""},
          {"pair_inliers", s.pair_inliers},
          {"shared_good_points", s.shared_good_points},
          {"bidirectional", s.has_ba && s.has_ab},
          {"inliers_ba", s.inliers_ba},
          {"inliers_ab", s.inliers_ab},
          {"median_px_ba", s.median_px_ba},
          {"median_px_ab", s.median_px_ab},
          {"gap_m", s.gap_m},
          {"rotation_gap_deg", s.rotation_gap_deg}};
}

Json StructureCoverage(const Reconstruction& before, const Reconstruction& after,
                       const std::vector<PlaneConstraint>& planes) {
  std::array<size_t, 2> previous{}, next{};
  for (size_t id = 0; id < before.images.size(); ++id) {
    previous[before.images[id].camera] += before.images[id].registered;
    next[after.images[id].camera] += after.images[id].registered;
  }
  // Match FilterSparseStructure's minimum_track_length (2) and CleanSparseStructure's
  // retained_planes definition: trimming a single outlier observation from a 3-view LAS plane
  // point leaves a clean LAS-supported 2-view point rather than losing surface support.
  size_t retained = 0;
  for (const auto& plane : planes)
    retained += after.points[plane.point].track.size() >= 2;
  std::vector<uint32_t> parent(after.images.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](uint32_t id) {
    while (parent[id] != id) {
      parent[id] = parent[parent[id]];
      id = parent[id];
    }
    return id;
  };
  for (const auto& point : after.points)
    for (size_t i = 1; i < point.track.size(); ++i)
      parent[root(point.track[i].image)] = root(point.track[0].image);
  std::set<uint32_t> components;
  for (uint32_t id = 0; id < after.images.size(); ++id)
    if (after.images[id].registered)
      components.insert(root(id));
  const bool camera_coverage = next[0] >= .98 * previous[0] && next[1] >= .98 * previous[1];
  return {{"checks",
           {{"registered_image_retention", after.Registered() >= .99 * before.Registered()},
            {"per_camera_image_retention", camera_coverage},
            {"image_graph_connected", components.size() == 1},
            {"las_supported_track_retention", retained >= .9 * planes.size()}}},
          {"registered_images_before", before.Registered()},
          {"registered_images_after", after.Registered()},
          {"camera_images_before", previous},
          {"camera_images_after", next},
          {"las_supported_tracks_before", planes.size()},
          {"las_supported_tracks_after", retained},
          {"limits",
           {{"minimum_image_retention", .99},
            {"minimum_per_camera_retention", .98},
            {"minimum_las_supported_track_retention", .9}}}};
}

}  // namespace

Json AuditVerifiedPairSeams(const Scene& scene, const Reconstruction& model,
                            const std::vector<Pair>& pairs, int workers, double severe_gap_m) {
  const auto started = Clock::now();
  const size_t n_pairs = pairs.size();
  std::vector<uint8_t> is_seam(n_pairs, 0);
  std::vector<SeamRecord> seam_out(n_pairs);
  const int threads = std::clamp(workers, 1, std::max(1, int(std::thread::hardware_concurrency())));

  ParallelFor(n_pairs, threads, 64, [&](size_t idx) {
    const auto& p = pairs[idx];
    if (p.a >= model.images.size() || p.b >= model.images.size())
      return;
    const auto& img_a = model.images[p.a];
    const auto& img_b = model.images[p.b];
    if (!img_a.registered || !img_b.registered)
      return;
    const Eigen::Matrix3d R_a = img_a.pose.Rotation().toRotationMatrix();
    const Eigen::Matrix3d R_b = img_b.pose.Rotation().toRotationMatrix();
    const Eigen::Matrix3d R_rel = p.relative.Rotation().toRotationMatrix();
    SeamRecord rec;
    if (EvaluateBidirectionalSeamPair(model, p.a, p.b, p.inliers, false, 3, 32, R_rel * R_a,
                                      R_rel.transpose() * R_b, nullptr, 2.5, severe_gap_m, rec)) {
      is_seam[idx] = 1;
      seam_out[idx] = rec;
    }
  });

  std::vector<SeamRecord> severe_list;
  double max_gap = 0.0;
  for (size_t i = 0; i < n_pairs; ++i)
    if (is_seam[i]) {
      max_gap = std::max(max_gap, seam_out[i].gap_m);
      severe_list.push_back(seam_out[i]);
    }
  std::sort(severe_list.begin(), severe_list.end(), [](const SeamRecord& x, const SeamRecord& y) {
    if (x.gap_m != y.gap_m)
      return x.gap_m > y.gap_m;
    return std::tie(x.a, x.b) < std::tie(y.a, y.b);
  });
  Json rows = Json::array();
  for (size_t i = 0; i < std::min<size_t>(32, severe_list.size()); ++i)
    rows.push_back(SeamToJson(scene, severe_list[i]));

  return {{"checked", true},
          {"passed", severe_list.empty()},
          {"checked_verified_pairs", n_pairs},
          {"severe_seams", severe_list.size()},
          {"max_gap_m", max_gap},
          {"severe_gap_limit_m", severe_gap_m},
          {"seconds", Seconds(started)},
          {"seams", std::move(rows)}};
}

Json AuditConsecutiveVisualSeams(const Scene& scene, const Reconstruction& model,
                                 const fs::path& matches_path, const ShutterMotion* motion,
                                 int workers, double severe_gap_m) {
  const auto started = Clock::now();
  if (matches_path.empty() || !fs::exists(matches_path) || model.images.size() < 2) {
    return {{"checked", false},
            {"passed", true},
            {"checked_consecutive_pairs", 0},
            {"low_shared_pairs", 0},
            {"severe_seams", 0},
            {"max_gap_m", 0.0},
            {"severe_gap_limit_m", severe_gap_m},
            {"seconds", Seconds(started)},
            {"seams", Json::array()}};
  }

  constexpr double kMaxDtS = 5.0;
  constexpr size_t kLowSharedPoints = 24;
  std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
  for (uint32_t id = 0; id < model.images.size() && id < scene.images.size(); ++id) {
    if (!model.images[id].registered)
      continue;
    const uint32_t cid = model.images[id].camera;
    if (cid < 2)
      by_lens[cid].emplace_back(ExposureTime(scene.images[id]), id);
  }

  struct ConsecCand {
    uint32_t a = 0, b = 0;
  };
  std::vector<ConsecCand> low_shared;
  size_t checked_pairs = 0;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    auto& seq = by_lens[cid];
    std::sort(seq.begin(), seq.end());
    for (size_t i = 1; i < seq.size(); ++i) {
      const double dt = seq[i].first - seq[i - 1].first;
      if (!(dt > 0.0) || dt > kMaxDtS)
        continue;
      ++checked_pairs;
      const uint32_t a = seq[i - 1].second, b = seq[i].second;
      std::set<uint64_t> pts_a;
      for (uint64_t pid : model.images[a].points)
        if (pid != NoPoint && pid < model.points.size() && !model.points[pid].track.empty())
          pts_a.insert(pid);
      size_t shared = 0;
      for (uint64_t pid : model.images[b].points)
        if (pid != NoPoint && pts_a.count(pid))
          ++shared;
      if (shared < kLowSharedPoints)
        low_shared.push_back({a, b});
    }
  }

  if (low_shared.empty()) {
    return {{"checked", true},
            {"passed", true},
            {"checked_consecutive_pairs", checked_pairs},
            {"low_shared_pairs", 0},
            {"severe_seams", 0},
            {"max_gap_m", 0.0},
            {"severe_gap_limit_m", severe_gap_m},
            {"seconds", Seconds(started)},
            {"seams", Json::array()}};
  }

  const auto match_index = IndexMatchArchive(matches_path, false);
  const double max_med_px = motion ? 3.2 : 2.5;
  const int threads = std::clamp(workers, 1, std::max(1, int(std::thread::hardware_concurrency())));
  std::vector<uint8_t> is_seam(low_shared.size(), 0);
  std::vector<SeamRecord> seam_out(low_shared.size());

  ParallelFor(low_shared.size(), threads, 1, [&](size_t idx) {
    const uint32_t a = low_shared[idx].a, b = low_shared[idx].b;
    const uint32_t lo = std::min(a, b), hi = std::max(a, b);
    const auto it = match_index.find({lo, hi});
    if (it == match_index.end())
      return;
    std::ifstream stream(matches_path, std::ios::binary);
    if (!stream)
      return;
    const MatchSet ms = ReadMatchRecord(stream, it->second, lo, hi);
    const Eigen::Matrix3d R_a = model.images[a].pose.Rotation().toRotationMatrix();
    const Eigen::Matrix3d R_b = model.images[b].pose.Rotation().toRotationMatrix();
    SeamRecord rec;
    if (EvaluateBidirectionalSeamPair(model, a, b, ms.matches, a > b, 2, kLowSharedPoints, R_b,
                                      R_a, motion, max_med_px, severe_gap_m, rec)) {
      is_seam[idx] = 1;
      seam_out[idx] = rec;
    }
  });

  std::vector<SeamRecord> severe_list;
  double max_gap = 0.0;
  for (size_t i = 0; i < low_shared.size(); ++i)
    if (is_seam[i]) {
      max_gap = std::max(max_gap, seam_out[i].gap_m);
      severe_list.push_back(seam_out[i]);
    }
  std::sort(severe_list.begin(), severe_list.end(), [](const SeamRecord& x, const SeamRecord& y) {
    if (x.gap_m != y.gap_m)
      return x.gap_m > y.gap_m;
    return std::tie(x.a, x.b) < std::tie(y.a, y.b);
  });
  Json rows = Json::array();
  for (size_t i = 0; i < std::min<size_t>(32, severe_list.size()); ++i)
    rows.push_back(SeamToJson(scene, severe_list[i]));

  return {{"checked", true},
          {"passed", severe_list.empty()},
          {"checked_consecutive_pairs", checked_pairs},
          {"low_shared_pairs", low_shared.size()},
          {"severe_seams", severe_list.size()},
          {"max_gap_m", max_gap},
          {"severe_gap_limit_m", severe_gap_m},
          {"seconds", Seconds(started)},
          {"seams", std::move(rows)}};
}

StructureCleanup CleanSparseStructure(const Scene& scene, const Reconstruction& source, int workers,
                                      const AlignmentLimits& limits,
                                      const fs::path& las_sample_cache,
                                      const ShutterMotion* motion,
                                      const fs::path& matches_path) {
  const auto started = Clock::now();
  const auto source_quality =
      ModelQuality(source, scene, limits.median_px, limits.p90_px, motion, workers);
  if (!source_quality.at("passed").get<bool>())
    throw std::runtime_error("Cleanup source reconstruction failed visual acceptance");
  StructureCleanup cleanup;
  cleanup.candidate = source;
  auto& report = cleanup.report;
  const auto planes = LasPlaneConstraints(scene, source, workers, las_sample_cache, .1);
  if (planes.size() < 200) {
    report = {{"used", false},
              {"reason", "insufficient reliable LAS support for pruning"},
              {"surface_constraints", planes.size()},
              {"seconds", Seconds(started)}};
    if (!matches_path.empty() && fs::exists(matches_path))
      report["visual_seams_before"] =
          AuditConsecutiveVisualSeams(scene, source, matches_path, motion, workers);
    return cleanup;
  }
  const Json seams_before =
      (!matches_path.empty() && fs::exists(matches_path))
          ? AuditConsecutiveVisualSeams(scene, source, matches_path, motion, workers)
          : Json(nullptr);
  report = FilterSparseStructure(scene, cleanup.candidate, limits, las_sample_cache, motion);
  const auto quality =
      ModelQuality(cleanup.candidate, scene, limits.median_px, limits.p90_px, motion, workers);
  report["coverage"] = StructureCoverage(source, cleanup.candidate, planes);
  std::vector<PlaneConstraint> retained_planes;
  for (const auto& plane : planes)
    if (!cleanup.candidate.points[plane.point].track.empty())
      retained_planes.push_back(plane);
  report["plane_before_m"] = PlaneErrors(source, retained_planes, workers);
  report["plane_after_m"] = PlaneErrors(cleanup.candidate, retained_planes, workers);
  auto checks = report.at("coverage").at("checks");
  checks["visual_acceptance"] = quality.at("passed");
  checks["full_reprojection"] =
      quality.at("reprojection_px").at("p90").is_number() &&
      quality.at("reprojection_px").at("p90").get<double>() <=
          source_quality.at("reprojection_px").at("p90").get<double>() * 1.05 + .05;
  checks["surface_fit"] = !retained_planes.empty() &&
                          report.at("plane_after_m").at("p90").get<double>() <=
                              report.at("plane_before_m").at("p90").get<double>() * 1.25 + .01;
  if (!seams_before.is_null()) {
    const Json seams_after =
        AuditConsecutiveVisualSeams(scene, cleanup.candidate, matches_path, motion, workers);
    report["visual_seams_before"] = seams_before;
    report["visual_seams_after"] = seams_after;
    checks["visual_seam_continuity"] =
        seams_after.at("severe_seams").get<size_t>() <=
        seams_before.at("severe_seams").get<size_t>();
  }
  report["checks"] = checks;
  report["failed_checks"] = FailedChecks(checks);
  cleanup.accepted = report.at("failed_checks").empty();
  report["used"] = cleanup.accepted;
  report["reason"] =
      cleanup.accepted ? "accepted" : "pruning candidate failed coverage or geometry acceptance";
  report["candidate_quality"] = quality;
  report["surface_constraints"] = planes.size();
  report["seconds"] = Seconds(started);
  return cleanup;
}

}  // namespace geosun
