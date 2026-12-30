#include "geometry/photometric_internal.h"
#include "io/crop.h"

namespace geosun {
using namespace photometric_internal;

double EvaluateVignettingGain(const std::array<double, 3>& coeffs, int order, double rho) {
  if (order <= 0)
    return 1.0;
  const double r2 = rho * rho;
  double lg = coeffs[0] * r2 + coeffs[1] * r2 * r2;
  if (order >= 3)
    lg += coeffs[2] * r2 * r2 * r2;
  return std::clamp(std::exp2(lg), kVigMinGain, kVigMaxGain);
}

PhotometricCalibration SolvePhotometricCalibration(
    const Scene& scene, const Reconstruction& model, const ShutterMotion* motion,
    const std::vector<uint32_t>& written, const std::vector<Eigen::Matrix3d>& rotations,
    const std::vector<Eigen::Vector3d>& translations, const std::vector<Eigen::Vector3d>& centers,
    const std::vector<double>& seconds, const std::array<PhotometricCamGrid, 2>& grids,
    const std::vector<PhotometricViewData>& views, int workers) {
  PhotometricCalibration cal;
  const size_t n_total = model.images.size();
  const size_t n = written.size();
  cal.exposure_ev.assign(n_total, 0.0);
  cal.pixel_ev_shift.assign(n_total, 0.0);
  cal.residual_ev.assign(n_total, 0.0);
  cal.active_light_gamma.assign(n_total, 0.0);
  cal.exposure_valid.assign(n_total, 0);
  cal.wb_gains.assign(n_total, {1.0, 1.0, 1.0});
  cal.report = {{"calibrated", false},
                {"vignetting_order", {0, 0}},
                {"vignetting_coeffs_rgb", Json::array()},
                {"vignetting_edge_gain", Json::array()},
                {"active_light", {{"detected", false}, {"active", false}}},
                {"exposure", {{"calibrated", false}}},
                {"white_balance", {{"calibrated", false}}},
                {"holdout", Json::object()},
                {"connectivity", Json::object()}};
  if (n < 2)
    return cal;

  std::vector<int> slot_of_image(n_total, -1);
  for (size_t s = 0; s < n; ++s)
    slot_of_image[written[s]] = int(s);

  size_t las_track_count = 0, sfm_track_count = 0;
  std::vector<PhotometricTrack> tracks =
      BuildPhotometricTracks(model, motion, written, slot_of_image, rotations, translations,
                             centers, grids, views, workers, las_track_count, sfm_track_count);

  // Count train/holdout, per-camera radial coverage, and build connectivity graph on train tracks.
  std::array<std::array<int, 3>, 2> radial_counts{};
  size_t train_track_count = 0, holdout_track_count = 0;
  for (const auto& tr : tracks) {
    if (tr.holdout) {
      ++holdout_track_count;
      continue;
    }
    ++train_track_count;
    for (const auto& oa : tr.obs) {
      const int band = oa.rho < 0.5f ? 0 : (oa.rho < 0.8f ? 1 : 2);
      ++radial_counts[oa.cam][band];
    }
  }

  std::vector<int> train_obs_per_img, comp_id, comp_anchors;
  std::vector<std::vector<int>> components;
  size_t largest_idx = 0;
  ComputeExposureComponents(n, tracks, nullptr, train_obs_per_img, comp_id, components, largest_idx,
                            comp_anchors);

  cal.report["connectivity"] = {{"total_images", n},
                                {"components", components.size()},
                                {"largest_component_images", components[largest_idx].size()},
                                {"las_tracks", las_track_count},
                                {"sfm_tracks", sfm_track_count},
                                {"train_tracks", train_track_count},
                                {"holdout_tracks", holdout_track_count},
                                {"radial_counts",
                                 {{radial_counts[0][0], radial_counts[0][1], radial_counts[0][2]},
                                  {radial_counts[1][0], radial_counts[1][1], radial_counts[1][2]}}}};

  const size_t min_comp_images = size_t(std::ceil(kMinComponentShare * double(n)));
  if (train_track_count < 16 || components[largest_idx].size() < min_comp_images) {
    Log("Photometric calibration skipped: insufficient connected tracks (" +
        std::to_string(components[largest_idx].size()) + "/" + std::to_string(n) + " images)");
    return cal;
  }

  std::array<int, 2> vig_order{3, 3};
  for (int c = 0; c < 2; ++c) {
    if (radial_counts[c][2] < kMinOuterObsOrder2)
      vig_order[c] = 0;
    else if (radial_counts[c][2] < kMinOuterObsOrder3)
      vig_order[c] = 2;
    else
      vig_order[c] = 3;
  }

  const std::array<int, 2> base_vig_order = vig_order;

  std::vector<double> train_log2_dists;
  train_log2_dists.reserve(train_track_count * 4);
  for (const auto& tr : tracks) {
    if (tr.holdout)
      continue;
    for (const auto& o : tr.obs)
      if (std::isfinite(o.log2_eff_dist))
        train_log2_dists.push_back(double(o.log2_eff_dist));
  }
  const double ref_log2_dist =
      train_log2_dists.empty() ? 1.0 : MedianOf(std::move(train_log2_dists));

  std::vector<uint8_t> cam_of_slot(n, 0);
  for (size_t s = 0; s < n; ++s)
    cam_of_slot[s] = uint8_t(model.images[written[s]].camera);
  const std::vector<std::pair<int, int>> temporal_edges =
      BuildTemporalExposureEdges(model, written, seconds);

  std::vector<double> exif_ev(n, 0.0);
  std::vector<uint8_t> exif_valid(n, 0);
  ParallelFor(n, workers, 1, [&](size_t s) {
    if (const auto ev = ReadJpegExifEv(scene.images[written[s]].source)) {
      exif_ev[s] = *ev;
      exif_valid[s] = 1;
    }
  });
  std::vector<double> valid_exif_vals;
  valid_exif_vals.reserve(n);
  for (size_t s = 0; s < n; ++s)
    if (exif_valid[s])
      valid_exif_vals.push_back(exif_ev[s]);
  const size_t valid_exif_cnt = valid_exif_vals.size();
  const double exif_span =
      valid_exif_cnt >= 2 ? PercentileOf(valid_exif_vals, 0.95) - PercentileOf(valid_exif_vals, 0.05)
                          : 0.0;

  // Include temporal edges in initial solver connectivity so Pass 1 matches the actual graph.
  std::vector<int> pass_obs_per_img, pass_comp_id, pass_comp_anchors;
  std::vector<std::vector<int>> pass_components;
  size_t pass_largest_idx = 0;
  ComputeExposureComponents(n, tracks, &temporal_edges, pass_obs_per_img, pass_comp_id,
                            pass_components, pass_largest_idx, pass_comp_anchors);

  struct PipelineResult {
    bool ok = false;
    std::array<int, 2> vig_order{0, 0};
    std::array<ChannelSolution, 3> ch_sol;
    std::vector<double> ev_slot, rg_slot, bg_slot;
    std::vector<std::array<double, 3>> wb_slot;
    std::vector<int> post_obs_per_img;
    std::vector<int> post_comp_id;
    size_t post_largest_idx = 0;
    std::vector<uint8_t> exif_prior_valid;
    size_t trimmed_obs = 0;
    HoldoutMetrics holdout;
    Json exif_report;
  };

  auto run_pipeline = [&](const std::vector<double>* active_gamma,
                          const std::vector<double>* active_weight) -> PipelineResult {
    PipelineResult res;
    res.vig_order = base_vig_order;
    const bool use_gamma = active_gamma && active_gamma->size() == n;
    const bool use_beam = active_weight && active_weight->size() == n;
    for (auto& tr : tracks)
      for (auto& o : tr.obs)
        o.active = true;

    // Verify EXIF independently per lens so a copied/uncalibrated second-lens EXIF never vetoes or
    // corrupts a valid primary lens, and estimate linear-brightness vs EXIF slope per lens.
    std::array<bool, 2> exif_prior_cam{false, false};
    std::array<double, 2> exif_med_cam{0.0, 0.0};
    std::array<double, 2> exif_alpha_cam{1.0, 1.0};
    std::array<size_t, 2> exif_verify_tracks_cam{0, 0};
    std::array<double, 2> exif_raw_p50_cam{0.0, 0.0};
    std::array<double, 2> exif_cor_p50_cam{0.0, 0.0};
    std::vector<double> all_raw_errs, all_exif_errs;
    for (int c = 0; c < 2; ++c) {
      size_t total_c = 0;
      std::vector<double> vals_c;
      for (size_t s = 0; s < n; ++s) {
        if (cam_of_slot[s] != uint8_t(c))
          continue;
        ++total_c;
        if (exif_valid[s])
          vals_c.push_back(exif_ev[s]);
      }
      if (total_c == 0 || vals_c.size() < size_t(std::ceil(kExifMinValidShare * double(total_c))))
        continue;
      const double span_c =
          vals_c.size() >= 2 ? PercentileOf(vals_c, 0.95) - PercentileOf(vals_c, 0.05) : 0.0;
      if (span_c < kExifMinSpanEv)
        continue;
      exif_med_cam[c] = MedianOf(vals_c);

      std::vector<double> pair_slopes;
      struct CamVerifySample {
        std::vector<double> ry;
        std::vector<double> ex;
      };
      std::vector<CamVerifySample> samples_c;
      for (const auto& tr : tracks) {
        if (tr.holdout || tr.obs.size() < 2)
          continue;
        CamVerifySample smp;
        double mn = 1e30, mx = -1e30;
        for (const auto& o : tr.obs) {
          if (o.cam != uint8_t(c) || !exif_valid[o.slot])
            continue;
          const double lr = std::exp2(double(o.log2_rgb[0]));
          const double lg = std::exp2(double(o.log2_rgb[1]));
          const double lb = std::exp2(double(o.log2_rgb[2]));
          double ry = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
          if (use_gamma)
            ry += (*active_gamma)[o.slot] * (double(o.log2_eff_dist) - ref_log2_dist);
          const double ex = exif_ev[o.slot] - exif_med_cam[c];
          smp.ry.push_back(ry);
          smp.ex.push_back(ex);
          mn = std::min(mn, ex);
          mx = std::max(mx, ex);
        }
        if (smp.ry.size() < 2 || mx - mn < kExifVerifyTrackMinSpanEv)
          continue;
        for (size_t a = 0; a < smp.ry.size(); ++a) {
          for (size_t b = a + 1; b < smp.ry.size(); ++b) {
            const double dex = smp.ex[b] - smp.ex[a];
            if (std::abs(dex) >= kExifVerifyTrackMinSpanEv)
              pair_slopes.push_back((smp.ry[b] - smp.ry[a]) / dex);
          }
        }
        samples_c.push_back(std::move(smp));
      }
      if (!pair_slopes.empty()) {
        exif_alpha_cam[c] = std::clamp(MedianOf(std::move(pair_slopes)), kExifResponseAlphaMin,
                                       kExifResponseAlphaMax);
      }
      exif_verify_tracks_cam[c] = samples_c.size();
      if (samples_c.empty())
        continue;
      std::vector<double> raw_errs_c, exif_errs_c;
      for (const auto& smp : samples_c) {
        std::vector<double> exif_y(smp.ry.size());
        for (size_t k = 0; k < smp.ry.size(); ++k)
          exif_y[k] = smp.ry[k] - exif_alpha_cam[c] * smp.ex[k];
        const double rm = MedianOf(smp.ry), em = MedianOf(exif_y);
        for (size_t k = 0; k < smp.ry.size(); ++k) {
          const double re = std::abs(smp.ry[k] - rm);
          const double ee = std::abs(exif_y[k] - em);
          raw_errs_c.push_back(re);
          exif_errs_c.push_back(ee);
          all_raw_errs.push_back(re);
          all_exif_errs.push_back(ee);
        }
      }
      exif_raw_p50_cam[c] = PercentileOf(raw_errs_c, 0.50);
      exif_cor_p50_cam[c] = PercentileOf(exif_errs_c, 0.50);
      exif_prior_cam[c] = (exif_verify_tracks_cam[c] >= kExifVerifyMinTracks &&
                           exif_cor_p50_cam[c] < kExifPriorMinImproveRatio * exif_raw_p50_cam[c]);
    }

    std::vector<double> exif_prior_rel(n, 0.0);
    res.exif_prior_valid.assign(n, 0);
    for (size_t s = 0; s < n; ++s) {
      const uint8_t c = cam_of_slot[s];
      if (c < 2 && exif_valid[s] && exif_prior_cam[c]) {
        exif_prior_rel[s] = exif_alpha_cam[c] * (exif_ev[s] - exif_med_cam[c]);
        res.exif_prior_valid[s] = 1;
      }
    }
    const bool exif_prior_active = exif_prior_cam[0] || exif_prior_cam[1];
    const size_t exif_verify_tracks = exif_verify_tracks_cam[0] + exif_verify_tracks_cam[1];
    const double exif_raw_p50 = all_raw_errs.empty() ? 0.0 : PercentileOf(all_raw_errs, 0.50);
    const double exif_cor_p50 = all_exif_errs.empty() ? 0.0 : PercentileOf(all_exif_errs, 0.50);
    const std::vector<int> active_comp_anchors = FilterComponentAnchorsForExif(
        pass_components, pass_comp_anchors, exif_prior_active, res.exif_prior_valid);
    res.exif_report = {
        {"valid_images", valid_exif_cnt},
        {"span_p5_p95_ev", exif_span},
        {"verify_tracks", exif_verify_tracks},
        {"raw_p50_ev", exif_raw_p50},
        {"exif_p50_ev", exif_cor_p50},
        {"active", exif_prior_active},
        {"weight", kExifPriorWeight},
        {"per_camera_active", {exif_prior_cam[0], exif_prior_cam[1]}},
        {"per_camera_alpha", {exif_alpha_cam[0], exif_alpha_cam[1]}},
        {"per_camera_verify_tracks", {exif_verify_tracks_cam[0], exif_verify_tracks_cam[1]}},
        {"per_camera_raw_p50_ev", {exif_raw_p50_cam[0], exif_raw_p50_cam[1]}},
        {"per_camera_exif_p50_ev", {exif_cor_p50_cam[0], exif_cor_p50_cam[1]}}};

    for (int ch = 0; ch < 3; ++ch) {
      if (!SolveChannelSchur(ch, n, tracks, temporal_edges, active_comp_anchors,
                             pass_components[pass_largest_idx], res.vig_order, exif_prior_active,
                             exif_prior_rel, res.exif_prior_valid, kPass1Iters, kPass1HuberEv,
                             res.ch_sol[ch], active_gamma, active_weight, ref_log2_dist)) {
        Log("Photometric calibration Pass 1 failed on channel " + std::to_string(ch));
        return res;
      }
    }

    // Pass 1 outlier trimming across all 3 channels jointly.
    const bool shared_active_vig = use_gamma && res.vig_order[0] > 0 && res.vig_order[1] > 0;
    auto trim_rad_lg = [&](int ch, const TrackObs& o) -> double {
      if (res.vig_order[o.cam] <= 0)
        return 0.0;
      const double r2 = double(o.rho) * double(o.rho);
      const double r4 = r2 * r2;
      const double p0 = r2 - kDiskMeanR2;
      const double p1 = r4 - kDiskMeanR4;
      const int ord =
          shared_active_vig ? std::min(res.vig_order[0], res.vig_order[1]) : res.vig_order[o.cam];
      double v_lg = res.ch_sol[ch].vig[o.cam][0] * r2 + res.ch_sol[ch].vig[o.cam][1] * r4 +
                    (ord >= 3 ? res.ch_sol[ch].vig[o.cam][2] * r4 * r2 : 0.0);
      if (shared_active_vig) {
        const double sc = (o.cam == 0) ? -1.0 : 1.0;
        v_lg += sc * (res.ch_sol[ch].asym[0] * p0 + res.ch_sol[ch].asym[1] * p1);
      }
      if (use_beam) {
        v_lg += (*active_weight)[o.slot] *
                (res.ch_sol[ch].beam[o.cam][0] * p0 + res.ch_sol[ch].beam[o.cam][1] * p1);
      }
      return v_lg;
    };
    size_t trimmed_obs = 0;
    for (auto& tr : tracks) {
      if (tr.holdout)
        continue;
      for (int ch = 0; ch < 3; ++ch) {
        double sum_y = 0.0;
        int cnt = 0;
        for (const auto& o : tr.obs) {
          if (!o.active)
            continue;
          const double v_lg = trim_rad_lg(ch, o);
          double y = double(o.log2_rgb[ch]);
          if (use_gamma)
            y += (*active_gamma)[o.slot] * (double(o.log2_eff_dist) - ref_log2_dist);
          sum_y += y - res.ch_sol[ch].e[o.slot] - v_lg;
          ++cnt;
        }
        if (cnt < 2)
          continue;
        const double L_t = sum_y / double(cnt);
        for (auto& o : tr.obs) {
          if (!o.active)
            continue;
          const double v_lg = trim_rad_lg(ch, o);
          double y = double(o.log2_rgb[ch]);
          if (use_gamma)
            y += (*active_gamma)[o.slot] * (double(o.log2_eff_dist) - ref_log2_dist);
          const double r_abs = std::abs(y - res.ch_sol[ch].e[o.slot] - v_lg - L_t);
          if (r_abs > kOutlierTrimEv) {
            o.active = false;
            ++trimmed_obs;
          }
        }
      }
    }
    res.trimmed_obs = trimmed_obs;

    std::vector<int> post_comp_anchors;
    std::vector<std::vector<int>> post_components;
    ComputeExposureComponents(n, tracks, &temporal_edges, res.post_obs_per_img, res.post_comp_id,
                              post_components, res.post_largest_idx, post_comp_anchors);
    const std::vector<int> post_active_anchors = FilterComponentAnchorsForExif(
        post_components, post_comp_anchors, exif_prior_active, res.exif_prior_valid);

    auto run_pass2 = [&](const std::array<int, 2>& orders,
                         std::array<ChannelSolution, 3>& out_sol) {
      for (int ch = 0; ch < 3; ++ch) {
        if (!SolveChannelSchur(ch, n, tracks, temporal_edges, post_active_anchors,
                               post_components[res.post_largest_idx], orders, exif_prior_active,
                               exif_prior_rel, res.exif_prior_valid, kPass2Iters, kPass2HuberEv,
                               out_sol[ch], active_gamma, active_weight, ref_log2_dist))
          return false;
      }
      return true;
    };

    if (!run_pass2(res.vig_order, res.ch_sol)) {
      Log("Photometric calibration Pass 2 failed");
      return res;
    }

    auto build_ev_wb = [&](const std::array<ChannelSolution, 3>& sol,
                           std::vector<double>& out_ev_slot,
                           std::vector<std::array<double, 3>>& out_wb_slot,
                           std::vector<double>& out_rg_slot, std::vector<double>& out_bg_slot) {
      out_ev_slot.assign(n, 0.0);
      std::vector<double> raw_rg(n, 0.0), raw_bg(n, 0.0);
      for (size_t s = 0; s < n; ++s) {
        out_ev_slot[s] = 0.2126 * sol[0].e[s] + 0.7152 * sol[1].e[s] + 0.0722 * sol[2].e[s];
        raw_rg[s] = sol[0].e[s] - sol[1].e[s];
        raw_bg[s] = sol[2].e[s] - sol[1].e[s];
      }
      const double med_ev = MedianOf(out_ev_slot);
      const double med_rg = MedianOf(raw_rg);
      const double med_bg = MedianOf(raw_bg);
      for (size_t s = 0; s < n; ++s) {
        out_ev_slot[s] -= med_ev;
        raw_rg[s] -= med_rg;
        raw_bg[s] -= med_bg;
      }
      out_rg_slot = SmoothWbChannel(model, written, seconds, raw_rg, res.post_obs_per_img);
      out_bg_slot = SmoothWbChannel(model, written, seconds, raw_bg, res.post_obs_per_img);
      out_wb_slot.assign(n, {1.0, 1.0, 1.0});
      for (size_t s = 0; s < n; ++s) {
        const double gr = std::exp2(-out_rg_slot[s]);
        const double gg = 1.0;
        const double gb = std::exp2(-out_bg_slot[s]);
        const double norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
        out_wb_slot[s] = {gr / norm, gg / norm, gb / norm};
      }
    };

    build_ev_wb(res.ch_sol, res.ev_slot, res.wb_slot, res.rg_slot, res.bg_slot);
    res.holdout = EvaluateHoldout(tracks, res.ch_sol, res.ev_slot, res.wb_slot, res.vig_order,
                                  active_gamma, active_weight, ref_log2_dist);

    // Check physical vignetting bounds and holdout-guided downgrade from order 3 -> 2 if needed.
    std::array<bool, 2> bad_vig{false, false};
    for (int c = 0; c < 2; ++c)
      for (int ch = 0; ch < 3; ++ch)
        if (!VignettingInBounds(res.ch_sol[ch].vig[c], res.vig_order[c]))
          bad_vig[c] = true;
    if (res.vig_order[0] == 3 || res.vig_order[1] == 3) {
      std::array<int, 2> test_order = res.vig_order;
      bool try_downgrade = false;
      for (int c = 0; c < 2; ++c) {
        if (res.vig_order[c] == 3 && bad_vig[c]) {
          test_order[c] = 2;
          try_downgrade = true;
        }
      }
      if (!try_downgrade) {
        test_order = {res.vig_order[0] == 3 ? 2 : res.vig_order[0],
                      res.vig_order[1] == 3 ? 2 : res.vig_order[1]};
        try_downgrade = (test_order != res.vig_order);
      }
      if (try_downgrade) {
        std::array<ChannelSolution, 3> sol_o2 = res.ch_sol;
        if (run_pass2(test_order, sol_o2)) {
          std::vector<double> ev2, rg2, bg2;
          std::vector<std::array<double, 3>> wb2_slot;
          build_ev_wb(sol_o2, ev2, wb2_slot, rg2, bg2);
          const HoldoutMetrics h2 = EvaluateHoldout(tracks, sol_o2, ev2, wb2_slot, test_order,
                                                    active_gamma, active_weight, ref_log2_dist);
          const bool any_bad_now = bad_vig[0] || bad_vig[1];
          if (any_bad_now || (h2.lum_samples > 0 &&
                              h2.lum_after_p50 <= res.holdout.lum_after_p50 + kHoldoutOrderMarginEv)) {
            if (any_bad_now ||
                res.holdout.lum_after_p50 + kHoldoutOrderMarginEv > h2.lum_after_p50) {
              res.vig_order = test_order;
              res.ch_sol = std::move(sol_o2);
              res.ev_slot = std::move(ev2);
              res.wb_slot = std::move(wb2_slot);
              res.rg_slot = std::move(rg2);
              res.bg_slot = std::move(bg2);
              res.holdout = h2;
            }
          }
        }
      }
    }

    // If any lens still has out-of-bounds vignetting after order-2 downgrade, disable vignetting
    // on that lens and re-solve Pass 2 + EV/WB + holdout (up to 2 passes).
    for (int attempt = 0; attempt < 2; ++attempt) {
      std::array<int, 2> safe_order = res.vig_order;
      bool zeroed_any = false;
      for (int c = 0; c < 2; ++c) {
        if (safe_order[c] <= 0)
          continue;
        for (int ch = 0; ch < 3; ++ch) {
          if (!VignettingInBounds(res.ch_sol[ch].vig[c], safe_order[c])) {
            safe_order[c] = 0;
            zeroed_any = true;
            break;
          }
        }
      }
      if (!zeroed_any)
        break;
      std::array<ChannelSolution, 3> sol_safe = res.ch_sol;
      if (!run_pass2(safe_order, sol_safe)) {
        Log("Photometric calibration Pass 2 failed after vignetting bounds fallback");
        return res;
      }
      for (int c = 0; c < 2; ++c) {
        if (safe_order[c] == 0) {
          for (int ch = 0; ch < 3; ++ch) {
            sol_safe[ch].vig[c] = {0.0, 0.0, 0.0};
            sol_safe[ch].asym = {0.0, 0.0};
            sol_safe[ch].beam[c] = {0.0, 0.0};
          }
        }
      }
      std::vector<double> ev_s, rg_s, bg_s;
      std::vector<std::array<double, 3>> wb_s;
      build_ev_wb(sol_safe, ev_s, wb_s, rg_s, bg_s);
      res.holdout = EvaluateHoldout(tracks, sol_safe, ev_s, wb_s, safe_order, active_gamma,
                                    active_weight, ref_log2_dist);
      res.vig_order = safe_order;
      res.ch_sol = std::move(sol_safe);
      res.ev_slot = std::move(ev_s);
      res.wb_slot = std::move(wb_s);
      res.rg_slot = std::move(rg_s);
      res.bg_slot = std::move(bg_s);
    }

    res.ok = true;
    return res;
  };

  PipelineResult sol = run_pipeline(nullptr, nullptr);
  if (!sol.ok)
    return cal;

  // Physics probe for camera-mounted active illumination (inverse-square falloff I ~ d^-gamma).
  // Zero cost on ambient scenes where within-track residuals are uncorrelated with log2(d).
  size_t probe_tracks = 0;
  double probe_med_gamma = 0.0, probe_p75_gamma = 0.0;
  ProbeActiveLightSlope(tracks, sol.ch_sol, sol.vig_order, probe_tracks, probe_med_gamma,
                        probe_p75_gamma);
  const bool active_light_detected = probe_tracks >= kActiveLightMinProbeTracks &&
                                     probe_med_gamma >= kActiveLightProbeMinMedianGamma &&
                                     probe_p75_gamma >= kActiveLightProbeMinP75Gamma;
  Json active_light_report = {{"detected", active_light_detected},
                              {"active", false},
                              {"probe_tracks", probe_tracks},
                              {"probe_median_gamma", probe_med_gamma},
                              {"probe_p75_gamma", probe_p75_gamma},
                              {"ref_dist_m", std::exp2(ref_log2_dist)},
                              {"ambient_holdout_p50_ev", sol.holdout.lum_after_p50}};
  std::vector<double> active_gamma_slot;
  std::vector<double> active_rig_weight_slot;
  bool active_mixed_regime = false;
  if (active_light_detected) {
    for (auto& tr : tracks)
      for (auto& o : tr.obs)
        o.active = true;
    std::vector<double> cand_gamma;
    const std::array<int, 2> gamma_vig_order{std::min(base_vig_order[0], 2),
                                             std::min(base_vig_order[1], 2)};
    if (SolveActiveLightLuminanceSchur(n, tracks, temporal_edges, pass_comp_anchors,
                                       pass_components[pass_largest_idx], gamma_vig_order,
                                       ref_log2_dist, kPass2Iters, kPass1HuberEv, cand_gamma)) {
      // Compute a shared rig-level active-light fraction a_rig(t) in [0, 1] by pairing opposite
      // lenses at the same timestamp. Using a single rig-level state guarantees:
      // 1) directional beam separation a_rig * b_c(rho) is only enabled when both ambient (a~0)
      //    and active (a~1) frames exist (well-conditioned, zero collinearity on pure tunnels);
      // 2) macro daylight-vs-LED EV/WB regime decoupling subtracts the exact same shift from
      //    paired L/R frames, keeping cross-lens (L vs R) consistency strictly invariant.
      // Precompute nearest opposite-lens partner index within 0.5 s so both a_rig and ev_rig
      // are strictly symmetric across paired L/R frames.
      std::array<std::vector<std::pair<double, size_t>>, 2> by_time;
      for (size_t s = 0; s < n; ++s)
        by_time[cam_of_slot[s]].emplace_back(seconds[written[s]], s);
      for (int c = 0; c < 2; ++c)
        std::sort(by_time[c].begin(), by_time[c].end());
      std::vector<size_t> paired_other(n, n);
      for (size_t s = 0; s < n; ++s) {
        const int other = 1 - int(cam_of_slot[s]);
        const double t = seconds[written[s]];
        const auto& vec = by_time[size_t(other)];
        if (vec.empty())
          continue;
        auto it = std::lower_bound(
            vec.begin(), vec.end(), std::make_pair(t, size_t(0)),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        double best_dt = 0.500001;
        size_t best_s = n;
        if (it != vec.end() && std::abs(it->first - t) < best_dt) {
          best_dt = std::abs(it->first - t);
          best_s = it->second;
        }
        if (it != vec.begin()) {
          const auto prev = std::prev(it);
          if (std::abs(prev->first - t) < best_dt) {
            best_dt = std::abs(prev->first - t);
            best_s = prev->second;
          }
        }
        paired_other[s] = best_s;
      }

      auto compute_rig_weight = [&](const std::vector<double>& g_vec,
                                    std::vector<double>& out_rig, bool& out_mixed) {
        std::array<std::vector<double>, 2> gamma_by_cam;
        for (size_t s = 0; s < n; ++s)
          gamma_by_cam[cam_of_slot[s]].push_back(g_vec[s]);
        std::array<double, 2> gamma_scale{0.5, 0.5};
        for (int c = 0; c < 2; ++c)
          if (!gamma_by_cam[c].empty())
            gamma_scale[c] = std::max(0.5, PercentileOf(gamma_by_cam[c], 0.90));
        std::vector<double> a_cam(n, 0.0);
        for (size_t s = 0; s < n; ++s)
          a_cam[s] = std::clamp(g_vec[s] / gamma_scale[cam_of_slot[s]], 0.0, 1.0);

        std::vector<double> raw_rig(n, 0.0);
        for (size_t s = 0; s < n; ++s) {
          const double aw_other = paired_other[s] < n ? a_cam[paired_other[s]] : a_cam[s];
          raw_rig[s] = 0.5 * (a_cam[s] + aw_other);
        }
        const double rig_scale = std::max(0.35, PercentileOf(raw_rig, 0.90));
        out_rig.assign(n, 0.0);
        size_t amb_cnt = 0, act_cnt = 0;
        for (size_t s = 0; s < n; ++s) {
          out_rig[s] = std::clamp(raw_rig[s] / rig_scale, 0.0, 1.0);
          if (out_rig[s] <= kActiveLightAmbientMaxWeight)
            ++amb_cnt;
          else if (out_rig[s] >= kActiveLightActiveMinWeight)
            ++act_cnt;
        }
        const double rig_span = PercentileOf(out_rig, 0.90) - PercentileOf(out_rig, 0.10);
        out_mixed = amb_cnt >= kActiveLightRegimeMinFrames &&
                    act_cnt >= kActiveLightRegimeMinFrames &&
                    rig_span >= kActiveLightRegimeMinSpan;
      };

      std::vector<double> cand_rig_weight;
      bool cand_mixed_regime = false;
      compute_rig_weight(cand_gamma, cand_rig_weight, cand_mixed_regime);
      // In mixed ambient+active scenes, an asymmetric directional flashlight beam biases Pass 1
      // vignetting and leaks false positive gamma into ambient frames. Re-solving gamma jointly
      // with the directional beam a_rig * b_c(rho) removes this coupling completely.
      if (cand_mixed_regime) {
        std::vector<double> refined_gamma;
        if (SolveActiveLightLuminanceSchur(n, tracks, temporal_edges, pass_comp_anchors,
                                           pass_components[pass_largest_idx], gamma_vig_order,
                                           ref_log2_dist, kPass2Iters, kPass1HuberEv,
                                           refined_gamma, &cand_rig_weight)) {
          cand_gamma = std::move(refined_gamma);
          compute_rig_weight(cand_gamma, cand_rig_weight, cand_mixed_regime);
        }
      }

      PipelineResult active_sol =
          run_pipeline(&cand_gamma, cand_mixed_regime ? &cand_rig_weight : nullptr);
      const double amb_p50 = sol.holdout.lum_after_p50;
      const double act_p50 = active_sol.holdout.lum_after_p50;
      active_light_report["active_holdout_p50_ev"] = act_p50;
      active_light_report["active_holdout_p90_ev"] = active_sol.holdout.lum_after_p90;
      active_light_report["gamma_p10"] = PercentileOf(cand_gamma, 0.10);
      active_light_report["gamma_p50"] = PercentileOf(cand_gamma, 0.50);
      active_light_report["gamma_p90"] = PercentileOf(cand_gamma, 0.90);
      if (active_sol.ok && active_sol.holdout.lum_samples > 0 &&
          act_p50 <= amb_p50 - kActiveLightMinHoldoutDropEv &&
          act_p50 <= amb_p50 * (1.0 - kActiveLightMinHoldoutRelDrop)) {
        sol = std::move(active_sol);
        active_gamma_slot = std::move(cand_gamma);
        active_rig_weight_slot = std::move(cand_rig_weight);
        active_mixed_regime = cand_mixed_regime;
        cal.active_light = true;
        cal.active_light_ref_dist_m = std::exp2(ref_log2_dist);
        active_light_report["active"] = true;
        Json asym_edge = Json::array();
        for (int ch = 0; ch < 3; ++ch)
          asym_edge.push_back(std::exp2(sol.ch_sol[ch].asym[0] + sol.ch_sol[ch].asym[1]));
        active_light_report["asym_edge_gain"] = std::move(asym_edge);
        if (active_mixed_regime) {
          Json beam_edge = Json::array();
          for (int c = 0; c < 2; ++c) {
            Json cam_edge = Json::array();
            for (int ch = 0; ch < 3; ++ch)
              cam_edge.push_back(std::exp2(sol.ch_sol[ch].beam[c][0] + sol.ch_sol[ch].beam[c][1]));
            beam_edge.push_back(std::move(cam_edge));
          }
          active_light_report["beam_edge_gain"] = std::move(beam_edge);
        }
        Log("Photometric calibration: active-light inverse-square mode enabled (gamma p50=" +
            std::to_string(active_light_report.at("gamma_p50").get<double>()) + ", holdout p50 " +
            std::to_string(amb_p50) + " -> " + std::to_string(act_p50) + " EV)");
      }
    }
  }
  cal.report["exif_prior"] = std::move(sol.exif_report);

  vig_order = sol.vig_order;
  auto& ch_sol = sol.ch_sol;
  auto& ev_slot = sol.ev_slot;
  auto& wb_slot = sol.wb_slot;
  auto& rg_slot = sol.rg_slot;
  auto& bg_slot = sol.bg_slot;
  const auto& post_obs_per_img = sol.post_obs_per_img;
  const auto& post_comp_id = sol.post_comp_id;
  const size_t post_largest_idx = sol.post_largest_idx;
  const auto& exif_prior_valid = sol.exif_prior_valid;
  const size_t trimmed_obs = sol.trimmed_obs;
  const HoldoutMetrics holdout = sol.holdout;

  // Mixed ambient + active-light illuminant regime decoupling:
  // When a scene spans both ambient daylight (a_rig <= 0.18) and active-lit interior/tunnel
  // (a_rig >= 0.65), separate the macro illuminant step from delivered EV/WB normalization.
  // WB transitions smoothly with active-light mixing fraction a_rig, while EV tracks the symmetric
  // rig-average exposure across the narrow transition band to avoid phase-lag overshoot at tunnel
  // entrances. Holdout above already evaluated the full radiometric forward model.
  if (cal.active_light && active_mixed_regime && active_rig_weight_slot.size() == n) {
    const auto& a_rig = active_rig_weight_slot;
    std::array<std::vector<std::pair<double, size_t>>, 2> by_time;
    for (size_t s = 0; s < n; ++s)
      by_time[cam_of_slot[s]].emplace_back(seconds[written[s]], s);
    for (int c = 0; c < 2; ++c)
      std::sort(by_time[c].begin(), by_time[c].end());
    std::vector<double> ev_rig(n, 0.0);
    for (size_t s = 0; s < n; ++s) {
      const int other = 1 - int(cam_of_slot[s]);
      const double t = seconds[written[s]];
      const auto& vec = by_time[size_t(other)];
      double ev_other = ev_slot[s];
      if (!vec.empty()) {
        auto it = std::lower_bound(
            vec.begin(), vec.end(), std::make_pair(t, size_t(0)),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        double best_dt = 0.500001;
        size_t best_s = n;
        if (it != vec.end() && std::abs(it->first - t) < best_dt) {
          best_dt = std::abs(it->first - t);
          best_s = it->second;
        }
        if (it != vec.begin()) {
          const auto prev = std::prev(it);
          if (std::abs(prev->first - t) < best_dt) {
            best_dt = std::abs(prev->first - t);
            best_s = prev->second;
          }
        }
        if (best_s < n)
          ev_other = ev_slot[best_s];
      }
      ev_rig[s] = 0.5 * (ev_slot[s] + ev_other);
    }

    std::vector<double> amb_a, act_a, amb_ev, act_ev, amb_rg, act_rg, amb_bg, act_bg;
    for (size_t s = 0; s < n; ++s) {
      const bool tied =
          (post_comp_id[s] == int(post_largest_idx)) || (exif_prior_valid[s] != 0);
      if (!tied)
        continue;
      const double raw_rg = ch_sol[0].e[s] - ch_sol[1].e[s];
      const double raw_bg = ch_sol[2].e[s] - ch_sol[1].e[s];
      if (a_rig[s] <= kActiveLightAmbientMaxWeight) {
        amb_a.push_back(a_rig[s]);
        amb_ev.push_back(ev_slot[s]);
        amb_rg.push_back(raw_rg);
        amb_bg.push_back(raw_bg);
      } else if (a_rig[s] >= kActiveLightActiveMinWeight) {
        act_a.push_back(a_rig[s]);
        act_ev.push_back(ev_slot[s]);
        act_rg.push_back(raw_rg);
        act_bg.push_back(raw_bg);
      }
    }
    const double a_amb_med = MedianOf(amb_a);
    const double a_act_med = MedianOf(act_a);
    const double a_span = a_act_med - a_amb_med;
    const bool regime_decoupled = amb_a.size() >= kActiveLightRegimeMinFrames &&
                                  act_a.size() >= kActiveLightRegimeMinFrames &&
                                  a_span >= kActiveLightRegimeMinSpan;
    active_light_report["regime_decoupled"] = regime_decoupled;
    active_light_report["regime_ambient_images"] = amb_a.size();
    active_light_report["regime_active_images"] = act_a.size();
    if (regime_decoupled) {
      const double med_amb_ev = MedianOf(amb_ev);
      const double med_act_ev = MedianOf(act_ev);
      const double step_ev = med_act_ev - med_amb_ev;
      const double delta_rg = (MedianOf(act_rg) - MedianOf(amb_rg)) / a_span;
      const double delta_bg = (MedianOf(act_bg) - MedianOf(amb_bg)) / a_span;
      std::vector<double> raw_rg_deliv(n, 0.0), raw_bg_deliv(n, 0.0);
      for (size_t s = 0; s < n; ++s) {
        double w_ev = 0.0;
        if (a_rig[s] <= kActiveLightAmbientMaxWeight) {
          w_ev = 0.0;
        } else if (a_rig[s] >= kActiveLightActiveMinWeight) {
          w_ev = 1.0;
        } else if (std::abs(step_ev) >= 0.35) {
          w_ev = std::clamp((ev_rig[s] - med_amb_ev) / step_ev, 0.0, 1.0);
        } else {
          w_ev = std::clamp((a_rig[s] - a_amb_med) / a_span, 0.0, 1.0);
        }
        ev_slot[s] -= step_ev * w_ev;
        raw_rg_deliv[s] = (ch_sol[0].e[s] - ch_sol[1].e[s]) - delta_rg * a_rig[s];
        raw_bg_deliv[s] = (ch_sol[2].e[s] - ch_sol[1].e[s]) - delta_bg * a_rig[s];
      }
      const double med_rg_d = MedianOf(raw_rg_deliv);
      const double med_bg_d = MedianOf(raw_bg_deliv);
      for (size_t s = 0; s < n; ++s) {
        raw_rg_deliv[s] -= med_rg_d;
        raw_bg_deliv[s] -= med_bg_d;
      }
      rg_slot = SmoothWbChannel(model, written, seconds, raw_rg_deliv, post_obs_per_img);
      bg_slot = SmoothWbChannel(model, written, seconds, raw_bg_deliv, post_obs_per_img);
      for (size_t s = 0; s < n; ++s) {
        const double gr = std::exp2(-rg_slot[s]);
        const double gg = 1.0;
        const double gb = std::exp2(-bg_slot[s]);
        const double norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
        wb_slot[s] = {gr / norm, gg / norm, gb / norm};
      }
      active_light_report["regime_delta_ev"] = step_ev;
      active_light_report["regime_delta_rg_ev"] = delta_rg;
      active_light_report["regime_delta_bg_ev"] = delta_bg;
      Log("Photometric calibration: decoupled ambient/active illuminant regimes (ambient=" +
          std::to_string(amb_a.size()) + ", active=" + std::to_string(act_a.size()) +
          ", delta_ev=" + std::to_string(step_ev) + ", delta_rg=" + std::to_string(delta_rg) +
          ", delta_bg=" + std::to_string(delta_bg) + " EV)");
    }
  }
  cal.report["active_light"] = std::move(active_light_report);

  // Bridge any post-trim untied slots from same-lens temporal neighbors rather than keeping unanchored 0-med.
  std::vector<uint8_t> slot_tied(n, 0), slot_valid(n, 0);
  for (size_t s = 0; s < n; ++s) {
    const bool tied =
        (post_comp_id[s] == int(post_largest_idx)) || (exif_prior_valid[s] != 0);
    if (tied) {
      slot_tied[s] = 1;
      slot_valid[s] = 1;
    }
  }
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    for (size_t s = 0; s < n; ++s) {
      if (cam_of_slot[s] == uint8_t(cid))
        seq.push_back(s);
    }
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    for (size_t i = 0; i < seq.size(); ++i) {
      const size_t s = seq[i];
      if (slot_tied[s])
        continue;
      int left = -1, right = -1;
      for (size_t l = i; l-- > 0;) {
        if (slot_tied[seq[l]]) {
          left = int(seq[l]);
          break;
        }
      }
      for (size_t r = i + 1; r < seq.size(); ++r) {
        if (slot_tied[seq[r]]) {
          right = int(seq[r]);
          break;
        }
      }
      auto rebuild_wb = [&](size_t slot_idx) {
        const double gr = std::exp2(-rg_slot[slot_idx]);
        const double gg = 1.0;
        const double gb = std::exp2(-bg_slot[slot_idx]);
        const double norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
        wb_slot[slot_idx] = {gr / norm, gg / norm, gb / norm};
      };
      if (left >= 0 && right >= 0) {
        const double tl = seconds[written[size_t(left)]];
        const double tr = seconds[written[size_t(right)]];
        const double ts = seconds[written[s]];
        const double alpha = (tr > tl + 1e-6) ? std::clamp((ts - tl) / (tr - tl), 0.0, 1.0) : 0.5;
        ev_slot[s] = (1.0 - alpha) * ev_slot[size_t(left)] + alpha * ev_slot[size_t(right)];
        rg_slot[s] = (1.0 - alpha) * rg_slot[size_t(left)] + alpha * rg_slot[size_t(right)];
        bg_slot[s] = (1.0 - alpha) * bg_slot[size_t(left)] + alpha * bg_slot[size_t(right)];
        rebuild_wb(s);
        slot_valid[s] = 1;
      } else if (left >= 0) {
        ev_slot[s] = ev_slot[size_t(left)];
        rg_slot[s] = rg_slot[size_t(left)];
        bg_slot[s] = bg_slot[size_t(left)];
        rebuild_wb(s);
        slot_valid[s] = 1;
      } else if (right >= 0) {
        ev_slot[s] = ev_slot[size_t(right)];
        rg_slot[s] = rg_slot[size_t(right)];
        bg_slot[s] = bg_slot[size_t(right)];
        rebuild_wb(s);
        slot_valid[s] = 1;
      } else {
        ev_slot[s] = 0.0;
        rg_slot[s] = 0.0;
        bg_slot[s] = 0.0;
        wb_slot[s] = {1.0, 1.0, 1.0};
        slot_valid[s] = 0;
      }
    }
  }
  {
    std::vector<double> valid_center;
    valid_center.reserve(n);
    for (size_t s = 0; s < n; ++s) {
      if (slot_valid[s])
        valid_center.push_back(ev_slot[s]);
    }
    const double center_med = MedianOf(std::move(valid_center));
    for (size_t s = 0; s < n; ++s) {
      if (slot_valid[s])
        ev_slot[s] -= center_med;
    }
  }

  for (int c = 0; c < 2; ++c)
    for (int ch = 0; ch < 3; ++ch)
      for (int a = 0; a < vig_order[c]; ++a)
        cal.vig_coeffs_rgb[c][ch][a] = ch_sol[ch].vig[c][a];
  cal.vig_order = vig_order;

  std::vector<double> valid_evs;
  double ev_min = 0.0, ev_max = 0.0;
  double max_abs_rg = 0.0, max_abs_bg = 0.0;
  std::array<std::vector<double>, 2> rg_by_cam, bg_by_cam;
  for (size_t s = 0; s < n; ++s) {
    const uint32_t img_id = written[s];
    if (cal.active_light && s < active_gamma_slot.size())
      cal.active_light_gamma[img_id] = active_gamma_slot[s];
    if (!slot_valid[s])
      continue;
    cal.exposure_ev[img_id] = ev_slot[s];
    cal.exposure_valid[img_id] = 1;
    cal.wb_gains[img_id] = wb_slot[s];
    valid_evs.push_back(ev_slot[s]);
    if (valid_evs.size() == 1)
      ev_min = ev_max = ev_slot[s];
    else {
      ev_min = std::min(ev_min, ev_slot[s]);
      ev_max = std::max(ev_max, ev_slot[s]);
    }
    max_abs_rg = std::max(max_abs_rg, std::abs(rg_slot[s]));
    max_abs_bg = std::max(max_abs_bg, std::abs(bg_slot[s]));
    const int cam = model.images[img_id].camera;
    rg_by_cam[cam].push_back(rg_slot[s]);
    bg_by_cam[cam].push_back(bg_slot[s]);
  }
  cal.reference_ev =
      cal.active_light ? ComputeKdeMode(valid_evs) : ComputeBrightSideReferenceEv(valid_evs);

  const bool holdout_ok =
      holdout.lum_samples == 0 ||
      (holdout.lum_after_p50 <= kMaxHoldoutMedianEv &&
       (holdout.lum_after_p50 < holdout.lum_before_p50 ||
        (holdout.lum_before_p50 <= 0.02 &&
         holdout.lum_after_p50 <= holdout.lum_before_p50 + 0.005)));
  cal.calibrated = !valid_evs.empty() && holdout_ok;
  cal.wb_calibrated = cal.calibrated;

  Json vig_json = Json::array();
  Json vig_edge_json = Json::array();
  for (int c = 0; c < 2; ++c) {
    Json cam_ch = Json::array();
    Json cam_edge = Json::array();
    for (int ch = 0; ch < 3; ++ch) {
      cam_ch.push_back(
          {cal.vig_coeffs_rgb[c][ch][0], cal.vig_coeffs_rgb[c][ch][1], cal.vig_coeffs_rgb[c][ch][2]});
      cam_edge.push_back(EvaluateVignettingGain(cal.vig_coeffs_rgb[c][ch], vig_order[c], 1.0));
    }
    vig_json.push_back(std::move(cam_ch));
    vig_edge_json.push_back(std::move(cam_edge));
  }
  cal.report["calibrated"] = cal.calibrated;
  cal.report["trimmed_obs"] = trimmed_obs;
  cal.report["vignetting_order"] = {vig_order[0], vig_order[1]};
  cal.report["vignetting_coeffs_rgb"] = std::move(vig_json);
  cal.report["vignetting_edge_gain"] = std::move(vig_edge_json);
  cal.report["exposure"] = {{"calibrated", cal.calibrated},
                            {"valid_images", valid_evs.size()},
                            {"ev_min", ev_min},
                            {"ev_max", ev_max},
                            {"reference_ev", cal.reference_ev}};
  cal.report["white_balance"] = {{"calibrated", cal.wb_calibrated},
                                 {"max_abs_rg_ev", max_abs_rg},
                                 {"max_abs_bg_ev", max_abs_bg},
                                 {"cam_median_rg_ev", {MedianOf(rg_by_cam[0]), MedianOf(rg_by_cam[1])}},
                                 {"cam_median_bg_ev", {MedianOf(bg_by_cam[0]), MedianOf(bg_by_cam[1])}}};
  cal.report["holdout"] = {{"samples", holdout.lum_samples},
                           {"lum_before_p50_ev", holdout.lum_before_p50},
                           {"lum_before_p90_ev", holdout.lum_before_p90},
                           {"lum_after_p50_ev", holdout.lum_after_p50},
                           {"lum_after_p90_ev", holdout.lum_after_p90},
                           {"edge_after_p50_ev", holdout.edge_after_p50},
                           {"cross_lens_rg_p50_ev", holdout.cross_rg_after_p50},
                           {"cross_lens_bg_p50_ev", holdout.cross_bg_after_p50}};
  return cal;
}

void PlanSafeHomogenization(const Reconstruction& model, const std::vector<uint32_t>& written,
                            const std::array<PhotometricCamGrid, 2>& grids,
                            const std::vector<PhotometricViewData>& views,
                            PhotometricCalibration& cal) {
  if (!cal.calibrated)
    return;

  // Under camera-mounted active illumination (I_obs = V(rho) * L_scene(d, rho) + G_glare),
  // delivered JPEGs are passed through without destructive multiplicative 1/V / EV / WB baking
  // so additive veiling glare is never amplified and outdoor highlights are never clipped;
  // downstream CameraLightGrid + CameraVeilingGlare model the active field natively while
  // GeosunPre's calibrated radiometry drives inverse-square diffuse points3D.ply recoloring.
  if (cal.active_light) {
    size_t homog_cnt = 0;
    double res_min = 0.0, res_max = 0.0;
    bool first = true;
    for (const uint32_t id : written) {
      if (!cal.exposure_valid[id])
        continue;
      const double residual = cal.exposure_ev[id] - cal.reference_ev;
      cal.pixel_ev_shift[id] = 0.0;
      cal.residual_ev[id] = residual;
      ++homog_cnt;
      if (first) {
        res_min = res_max = residual;
        first = false;
      } else {
        res_min = std::min(res_min, residual);
        res_max = std::max(res_max, residual);
      }
    }
    cal.report["exposure"]["homogenized_images"] = homog_cnt;
    cal.report["exposure"]["exact_zero_residual_images"] = 0;
    cal.report["exposure"]["residual_ev_min"] = res_min;
    cal.report["exposure"]["residual_ev_max"] = res_max;
    cal.report["exposure"]["pixel_shift_min"] = 0.0;
    cal.report["exposure"]["pixel_shift_max"] = 0.0;
    cal.report["homogenization"] = {{"mode", "active_light_passthrough"},
                                    {"new_clip_rate", 0.0},
                                    {"worst_frame_new_clip_rate", 0.0},
                                    {"worst_frame_id", ""},
                                    {"darkened_sat_rate", 0.0}};
    return;
  }

  // Precompute per-camera RGB inverse vignetting maps on the 256 grid.
  std::array<std::array<Image, 3>, 2> inv_vig_maps;
  for (int c = 0; c < 2; ++c) {
    const auto& g = grids[c];
    for (int ch = 0; ch < 3; ++ch) {
      inv_vig_maps[c][ch] = Image::Create(g.width, g.height, 1, PixelType::F32, false);
      for (int y = 0; y < g.height; ++y) {
        float* vp = inv_vig_maps[c][ch].Row<float>(y);
        for (int x = 0; x < g.width; ++x) {
          const float rho = g.rho[size_t(y) * size_t(g.width) + size_t(x)];
          vp[x] = float(
              1.0 / EvaluateVignettingGain(cal.vig_coeffs_rgb[c][ch], cal.vig_order[c], rho));
        }
      }
    }
  }

  size_t homog_cnt = 0, exact_zero_cnt = 0;
  double res_min = 0.0, res_max = 0.0, shift_min = 0.0, shift_max = 0.0;
  bool first = true;
  uint64_t total_static_px = 0, total_new_clip_px = 0, total_dark_sat_px = 0;
  double worst_new_clip_rate = 0.0;
  std::string worst_new_clip_name;

  const auto& lin_lut = SrgbU16ToLinLut();
  std::vector<double> lum_vals, max_corr_vals;
  for (const uint32_t id : written) {
    if (!cal.exposure_valid[id])
      continue;
    const uint32_t cid = model.images[id].camera;
    const auto& g = grids[cid];
    const auto& view = views[id];
    const auto& wb = cal.wb_gains[id];

    lum_vals.clear();
    max_corr_vals.clear();
    size_t static_unmasked = 0, sat_unmasked = 0;
    for (int y = 0; y < g.height; ++y) {
      const uint8_t* fp = view.flags.Row<uint8_t>(y);
      const uint16_t* rp = view.rgb_srgb_u16.Row<uint16_t>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      for (int x = 0; x < g.width; ++x) {
        const uint8_t fl = fp[x];
        if (!(fl & kPhotoFlagStatic))
          continue;
        ++static_unmasked;
        const uint16_t* px = rp + 3 * x;
        const float sr = SrgbU16Luminance(px);
        lum_vals.push_back(double(sr));
        if (sr >= 0.94f && (fl & kPhotoFlagMaxSat)) {
          ++sat_unmasked;
        } else {
          const double mx_c = std::max({double(lin_lut[px[0]]) * iv0[x] * wb[0],
                                        double(lin_lut[px[1]]) * iv1[x] * wb[1],
                                        double(lin_lut[px[2]]) * iv2[x] * wb[2]});
          max_corr_vals.push_back(mx_c);
        }
      }
    }

    const double want = cal.exposure_ev[id] - cal.reference_ev;
    double shift = 0.0;
    if (static_unmasked > 0) {
      const double p50 = PercentileOf(lum_vals, 0.50);
      const double p10 = PercentileOf(lum_vals, 0.10);
      if (want < 0.0) {
        const double m98 = max_corr_vals.empty() ? 1.0 : PercentileOf(max_corr_vals, 0.98);
        const double max_brighten =
            m98 < kSafeBrightenTargetLin
                ? std::min(kSafeMaxBrightenEv, std::log2(kSafeBrightenTargetLin / std::max(m98, 1e-4)))
                : 0.0;
        shift = std::max(want, -max_brighten);
      } else if (want > 0.0) {
        const double md50 =
            p50 > kSafeMinP50Srgb
                ? std::log2(std::max<double>(SrgbToLin(float(p50)), 1e-6) /
                            std::max<double>(SrgbToLin(float(kSafeMinP50Srgb)), 1e-6))
                : 0.0;
        const double md10 =
            p10 > kSafeMinP10Srgb
                ? std::log2(std::max<double>(SrgbToLin(float(p10)), 1e-6) /
                            std::max<double>(SrgbToLin(float(kSafeMinP10Srgb)), 1e-6))
                : 0.0;
        const double sat_share = double(sat_unmasked) / double(static_unmasked);
        double sat_cap = kSafeMaxDarkenEv;
        if (sat_share >= kSafeSatHiShare)
          sat_cap = 0.0;
        else if (sat_share > kSafeSatLoShare)
          sat_cap = kSafeMaxDarkenEv * (kSafeSatHiShare - sat_share) /
                    (kSafeSatHiShare - kSafeSatLoShare);
        shift = std::min({want, kSafeMaxDarkenEv, std::max(0.0, md50), std::max(0.0, md10), sat_cap});
      }
    }

    const double residual = want - shift;
    cal.pixel_ev_shift[id] = shift;
    cal.residual_ev[id] = residual;
    ++homog_cnt;
    if (std::abs(residual) < 0.01)
      ++exact_zero_cnt;
    if (first) {
      res_min = res_max = residual;
      shift_min = shift_max = shift;
      first = false;
    } else {
      res_min = std::min(res_min, residual);
      res_max = std::max(res_max, residual);
      shift_min = std::min(shift_min, shift);
      shift_max = std::max(shift_max, shift);
    }

    // Closed-loop post-correction clipping & darkened-saturation audit on the 256 grid.
    const double exp_gain = std::exp2(-shift);
    const float g0 = float(exp_gain * wb[0]);
    const float g1 = float(exp_gain * wb[1]);
    const float g2 = float(exp_gain * wb[2]);
    uint64_t img_static = 0, img_new_clip = 0;
    for (int y = 0; y < g.height; ++y) {
      const uint8_t* fp = view.flags.Row<uint8_t>(y);
      const uint16_t* rp = view.rgb_srgb_u16.Row<uint16_t>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      for (int x = 0; x < g.width; ++x) {
        const uint8_t fl = fp[x];
        if (!(fl & kPhotoFlagStatic))
          continue;
        ++img_static;
        const uint16_t* px = rp + 3 * x;
        const float sr = SrgbU16Luminance(px);
        const bool orig_sat = (sr >= 0.94f && (fl & kPhotoFlagMaxSat));
        if (!orig_sat) {
          const float r_out = lin_lut[px[0]] * iv0[x] * g0;
          const float g_out = lin_lut[px[1]] * iv1[x] * g1;
          const float b_out = lin_lut[px[2]] * iv2[x] * g2;
          const float lum_clamped = 0.2126f * std::min(1.0f, r_out) +
                                    0.7152f * std::min(1.0f, g_out) +
                                    0.0722f * std::min(1.0f, b_out);
          if (lum_clamped >= float(kPostClipLinThresh))
            ++img_new_clip;
        } else if (shift > kPostDarkSatShiftEv) {
          ++total_dark_sat_px;
        }
      }
    }
    total_static_px += img_static;
    total_new_clip_px += img_new_clip;
    if (img_static > 0) {
      const double rate = double(img_new_clip) / double(img_static);
      if (rate > worst_new_clip_rate) {
        worst_new_clip_rate = rate;
        worst_new_clip_name = std::to_string(id);
      }
    }
  }

  cal.report["exposure"]["homogenized_images"] = homog_cnt;
  cal.report["exposure"]["exact_zero_residual_images"] = exact_zero_cnt;
  cal.report["exposure"]["residual_ev_min"] = res_min;
  cal.report["exposure"]["residual_ev_max"] = res_max;
  cal.report["exposure"]["pixel_shift_min"] = shift_min;
  cal.report["exposure"]["pixel_shift_max"] = shift_max;
  cal.report["homogenization"] = {
      {"mode", "safe_bounded"},
      {"new_clip_rate", total_static_px ? double(total_new_clip_px) / double(total_static_px) : 0.0},
      {"worst_frame_new_clip_rate", worst_new_clip_rate},
      {"worst_frame_id", worst_new_clip_name},
      {"darkened_sat_rate", total_static_px ? double(total_dark_sat_px) / double(total_static_px) : 0.0}};
}

Json PhotometricRules() {
  return {{"photometric_version", 9},
          {"min_srgb", kMinSrgb},
          {"max_srgb", kMaxSrgb},
          {"max_seed_grad", kMaxSeedGrad},
          {"max_track_grad", kMaxTrackGrad},
          {"min_view_cos", kMinViewCos},
          {"las_voxel_size_m", kLasVoxelSizeM},
          {"las_max_project_dist_m", kLasMaxProjectDistM},
          {"las_max_view_angle_cos", kLasMaxViewAngleCos},
          {"max_las_seeds_total", kMaxLasSeedsTotal},
          {"max_sfm_tracks", kMaxSfmTracks},
          {"sfm_max_reproj_px", kSfmMaxReprojPx},
          {"holdout_block_m", kHoldoutBlockM},
          {"vig_min_gain", kVigMinGain},
          {"vig_max_gain", kVigMaxGain},
          {"pass1_huber_ev", kPass1HuberEv},
          {"pass2_huber_ev", kPass2HuberEv},
          {"outlier_trim_ev", kOutlierTrimEv},
          {"active_light_min_probe_tracks", kActiveLightMinProbeTracks},
          {"active_light_min_dist_span_log2", kActiveLightMinDistSpanLog2},
          {"active_light_probe_min_median_gamma", kActiveLightProbeMinMedianGamma},
          {"active_light_probe_min_p75_gamma", kActiveLightProbeMinP75Gamma},
          {"active_light_max_gamma", kActiveLightMaxGamma},
          {"active_light_smooth_weight", kActiveLightSmoothWeight},
          {"active_light_zero_prior", kActiveLightZeroPrior},
          {"active_light_beam_reg0", kActiveLightBeamReg0},
          {"active_light_beam_reg1", kActiveLightBeamReg1},
          {"active_light_ambient_max_weight", kActiveLightAmbientMaxWeight},
          {"active_light_active_min_weight", kActiveLightActiveMinWeight},
          {"active_light_regime_min_frames", kActiveLightRegimeMinFrames},
          {"active_light_regime_min_span", kActiveLightRegimeMinSpan},
          {"active_light_min_holdout_drop_ev", kActiveLightMinHoldoutDropEv},
          {"active_light_min_holdout_rel_drop", kActiveLightMinHoldoutRelDrop},
          {"exif_prior_weight", kExifPriorWeight},
          {"exif_min_valid_share", kExifMinValidShare},
          {"exif_min_span_ev", kExifMinSpanEv},
          {"exif_verify_track_min_span_ev", kExifVerifyTrackMinSpanEv},
          {"exif_verify_min_tracks", kExifVerifyMinTracks},
          {"exif_prior_min_improve_ratio", kExifPriorMinImproveRatio},
          {"exif_response_alpha_min", kExifResponseAlphaMin},
          {"exif_response_alpha_max", kExifResponseAlphaMax},
          {"exp_smooth_max_dt_s", kExpSmoothMaxDtS},
          {"exp_smooth_weight", kExpSmoothWeight},
          {"exp_smooth_huber_ev", kExpSmoothHuberEv},
          {"exp_global_prior", kExpGlobalPrior},
          {"wb_smooth_max_dt_s", kWbSmoothMaxDtS},
          {"wb_smooth_weight", kWbSmoothWeight},
          {"wb_max_abs_ev", kWbMaxAbsEv},
          {"kde_bandwidth_ev", kKdeBandwidthEv},
          {"ref_bright_mode_min_height_ratio", kRefBrightModeMinHeightRatio},
          {"ref_max_above_p10_ev", kRefMaxAboveP10Ev},
          {"safe_max_brighten_ev", kSafeMaxBrightenEv},
          {"safe_brighten_target_lin", kSafeBrightenTargetLin},
          {"safe_max_darken_ev", kSafeMaxDarkenEv},
          {"safe_min_p50_srgb", kSafeMinP50Srgb},
          {"safe_min_p10_srgb", kSafeMinP10Srgb},
          {"safe_sat_lo_share", kSafeSatLoShare},
          {"safe_sat_hi_share", kSafeSatHiShare},
          {"post_clip_lin_thresh", kPostClipLinThresh},
          {"post_dark_sat_shift_ev", kPostDarkSatShiftEv}};
}
}  // namespace geosun
