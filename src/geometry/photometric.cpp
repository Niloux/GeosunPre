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
  cal.exposure_valid.assign(n_total, 0);
  cal.wb_gains.assign(n_total, {1.0, 1.0, 1.0});
  cal.report = {{"calibrated", false},
                {"vignetting_order", {0, 0}},
                {"vignetting_coeffs_rgb", Json::array()},
                {"vignetting_edge_gain", Json::array()},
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
        const double ry = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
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
      exif_alpha_cam[c] =
          std::clamp(MedianOf(std::move(pair_slopes)), kExifResponseAlphaMin, kExifResponseAlphaMax);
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
  std::vector<uint8_t> exif_prior_valid(n, 0);
  for (size_t s = 0; s < n; ++s) {
    const uint8_t c = cam_of_slot[s];
    if (c < 2 && exif_valid[s] && exif_prior_cam[c]) {
      exif_prior_rel[s] = exif_alpha_cam[c] * (exif_ev[s] - exif_med_cam[c]);
      exif_prior_valid[s] = 1;
    }
  }
  const bool exif_prior_active = exif_prior_cam[0] || exif_prior_cam[1];
  const size_t exif_verify_tracks = exif_verify_tracks_cam[0] + exif_verify_tracks_cam[1];
  const double exif_raw_p50 = all_raw_errs.empty() ? 0.0 : PercentileOf(all_raw_errs, 0.50);
  const double exif_cor_p50 = all_exif_errs.empty() ? 0.0 : PercentileOf(all_exif_errs, 0.50);

  // Include temporal edges in solver connectivity so Pass 1/2 match the actual graph.
  std::vector<int> pass_obs_per_img, pass_comp_id, pass_comp_anchors;
  std::vector<std::vector<int>> pass_components;
  size_t pass_largest_idx = 0;
  ComputeExposureComponents(n, tracks, &temporal_edges, pass_obs_per_img, pass_comp_id,
                            pass_components, pass_largest_idx, pass_comp_anchors);
  std::vector<int> active_comp_anchors = FilterComponentAnchorsForExif(
      pass_components, pass_comp_anchors, exif_prior_active, exif_prior_valid);
  cal.report["exif_prior"] = {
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

  std::array<ChannelSolution, 3> ch_sol;
  for (int ch = 0; ch < 3; ++ch) {
    if (!SolveChannelSchur(ch, n, tracks, temporal_edges, active_comp_anchors,
                           pass_components[pass_largest_idx], vig_order, exif_prior_active,
                           exif_prior_rel, exif_prior_valid, kPass1Iters, kPass1HuberEv,
                           ch_sol[ch])) {
      Log("Photometric calibration Pass 1 failed on channel " + std::to_string(ch));
      return cal;
    }
  }

  // Pass 1 outlier trimming across all 3 channels jointly.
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
        double v_lg = 0.0;
        if (vig_order[o.cam] > 0) {
          const double r2 = double(o.rho) * double(o.rho);
          v_lg = ch_sol[ch].vig[o.cam][0] * r2 + ch_sol[ch].vig[o.cam][1] * r2 * r2 +
                 (vig_order[o.cam] >= 3 ? ch_sol[ch].vig[o.cam][2] * r2 * r2 * r2 : 0.0);
        }
        sum_y += double(o.log2_rgb[ch]) - ch_sol[ch].e[o.slot] - v_lg;
        ++cnt;
      }
      if (cnt < 2)
        continue;
      const double L_t = sum_y / double(cnt);
      for (auto& o : tr.obs) {
        if (!o.active)
          continue;
        double v_lg = 0.0;
        if (vig_order[o.cam] > 0) {
          const double r2 = double(o.rho) * double(o.rho);
          v_lg = ch_sol[ch].vig[o.cam][0] * r2 + ch_sol[ch].vig[o.cam][1] * r2 * r2 +
                 (vig_order[o.cam] >= 3 ? ch_sol[ch].vig[o.cam][2] * r2 * r2 * r2 : 0.0);
        }
        const double res = std::abs(double(o.log2_rgb[ch]) - ch_sol[ch].e[o.slot] - v_lg - L_t);
        if (res > kOutlierTrimEv) {
          o.active = false;
          ++trimmed_obs;
        }
      }
    }
  }

  std::vector<int> post_obs_per_img, post_comp_id, post_comp_anchors;
  std::vector<std::vector<int>> post_components;
  size_t post_largest_idx = 0;
  ComputeExposureComponents(n, tracks, &temporal_edges, post_obs_per_img, post_comp_id,
                            post_components, post_largest_idx, post_comp_anchors);
  const std::vector<int> post_active_anchors = FilterComponentAnchorsForExif(
      post_components, post_comp_anchors, exif_prior_active, exif_prior_valid);

  auto run_pass2 = [&](const std::array<int, 2>& orders, std::array<ChannelSolution, 3>& out_sol) {
    for (int ch = 0; ch < 3; ++ch) {
      if (!SolveChannelSchur(ch, n, tracks, temporal_edges, post_active_anchors,
                             post_components[post_largest_idx], orders, exif_prior_active,
                             exif_prior_rel, exif_prior_valid, kPass2Iters, kPass2HuberEv,
                             out_sol[ch]))
        return false;
    }
    return true;
  };

  if (!run_pass2(vig_order, ch_sol)) {
    Log("Photometric calibration Pass 2 failed");
    return cal;
  }

  auto build_ev_wb = [&](const std::array<ChannelSolution, 3>& sol,
                         std::vector<double>& out_ev_slot,
                         std::vector<std::array<double, 3>>& out_wb_slot,
                         std::vector<double>& out_rg_slot,
                         std::vector<double>& out_bg_slot) {
    out_ev_slot.assign(n, 0.0);
    std::vector<double> raw_rg(n, 0.0), raw_bg(n, 0.0);
    for (size_t s = 0; s < n; ++s) {
      out_ev_slot[s] =
          0.2126 * sol[0].e[s] + 0.7152 * sol[1].e[s] + 0.0722 * sol[2].e[s];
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
    out_rg_slot = SmoothWbChannel(model, written, seconds, raw_rg, post_obs_per_img);
    out_bg_slot = SmoothWbChannel(model, written, seconds, raw_bg, post_obs_per_img);
    out_wb_slot.assign(n, {1.0, 1.0, 1.0});
    for (size_t s = 0; s < n; ++s) {
      const double gr = std::exp2(-out_rg_slot[s]);
      const double gg = 1.0;
      const double gb = std::exp2(-out_bg_slot[s]);
      const double norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
      out_wb_slot[s] = {gr / norm, gg / norm, gb / norm};
    }
  };

  std::vector<double> ev_slot, rg_slot, bg_slot;
  std::vector<std::array<double, 3>> wb_slot;
  build_ev_wb(ch_sol, ev_slot, wb_slot, rg_slot, bg_slot);

  HoldoutMetrics holdout = EvaluateHoldout(tracks, ch_sol, ev_slot, wb_slot, vig_order);

  // Check physical vignetting bounds and holdout-guided downgrade from order 3 -> 2 if needed.
  std::array<bool, 2> bad_vig{false, false};
  for (int c = 0; c < 2; ++c) {
    for (int ch = 0; ch < 3; ++ch) {
      if (!VignettingInBounds(ch_sol[ch].vig[c], vig_order[c]))
        bad_vig[c] = true;
    }
  }
  if (vig_order[0] == 3 || vig_order[1] == 3) {
    std::array<int, 2> test_order = vig_order;
    bool try_downgrade = false;
    for (int c = 0; c < 2; ++c) {
      if (vig_order[c] == 3 && bad_vig[c]) {
        test_order[c] = 2;
        try_downgrade = true;
      }
    }
    if (!try_downgrade) {
      // Also test order-2 globally on holdout to ensure 6th-order terms actually help or don't hurt.
      test_order = {vig_order[0] == 3 ? 2 : vig_order[0], vig_order[1] == 3 ? 2 : vig_order[1]};
      try_downgrade = (test_order != vig_order);
    }
    if (try_downgrade) {
      std::array<ChannelSolution, 3> sol_o2 = ch_sol;
      if (run_pass2(test_order, sol_o2)) {
        std::vector<double> ev2, rg2, bg2;
        std::vector<std::array<double, 3>> wb2_slot;
        build_ev_wb(sol_o2, ev2, wb2_slot, rg2, bg2);
        const HoldoutMetrics h2 = EvaluateHoldout(tracks, sol_o2, ev2, wb2_slot, test_order);
        const bool any_bad_now = bad_vig[0] || bad_vig[1];
        if (any_bad_now || (h2.lum_samples > 0 &&
                            h2.lum_after_p50 <= holdout.lum_after_p50 + kHoldoutOrderMarginEv)) {
          // Only keep order 3 if it improved holdout by more than margin and stayed in bounds.
          if (any_bad_now || holdout.lum_after_p50 + kHoldoutOrderMarginEv > h2.lum_after_p50) {
            vig_order = test_order;
            ch_sol = std::move(sol_o2);
            ev_slot = std::move(ev2);
            wb_slot = std::move(wb2_slot);
            rg_slot = std::move(rg2);
            bg_slot = std::move(bg2);
            holdout = h2;
          }
        }
      }
    }
  }

  // If any lens still has out-of-bounds vignetting after order-2 downgrade, disable vignetting on
  // that lens and re-solve Pass 2 + EV/WB + holdout (up to 2 passes in case zeroing one lens
  // pushes the companion lens out of bounds via shared cross-lens tracks).
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::array<int, 2> safe_order = vig_order;
    bool zeroed_any = false;
    for (int c = 0; c < 2; ++c) {
      if (safe_order[c] <= 0)
        continue;
      for (int ch = 0; ch < 3; ++ch) {
        if (!VignettingInBounds(ch_sol[ch].vig[c], safe_order[c])) {
          safe_order[c] = 0;
          zeroed_any = true;
          break;
        }
      }
    }
    if (!zeroed_any)
      break;
    std::array<ChannelSolution, 3> sol_safe = ch_sol;
    if (!run_pass2(safe_order, sol_safe)) {
      Log("Photometric calibration Pass 2 failed after vignetting bounds fallback");
      return cal;
    }
    for (int c = 0; c < 2; ++c) {
      if (safe_order[c] == 0) {
        for (int ch = 0; ch < 3; ++ch)
          sol_safe[ch].vig[c] = {0.0, 0.0, 0.0};
      }
    }
    std::vector<double> ev_s, rg_s, bg_s;
    std::vector<std::array<double, 3>> wb_s;
    build_ev_wb(sol_safe, ev_s, wb_s, rg_s, bg_s);
    holdout = EvaluateHoldout(tracks, sol_safe, ev_s, wb_s, safe_order);
    vig_order = safe_order;
    ch_sol = std::move(sol_safe);
    ev_slot = std::move(ev_s);
    wb_slot = std::move(wb_s);
    rg_slot = std::move(rg_s);
    bg_slot = std::move(bg_s);
  }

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
  cal.reference_ev = ComputeKdeMode(valid_evs);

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
      const uint8_t* mp = view.static_mask.Row<uint8_t>(y);
      const float* sr = view.lum_srgb.Row<float>(y);
      const float* mr = view.max_srgb.Row<float>(y);
      const float* rp = view.rgb_lin.Row<float>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      for (int x = 0; x < g.width; ++x) {
        if (!mp[x])
          continue;
        ++static_unmasked;
        lum_vals.push_back(double(sr[x]));
        if (sr[x] >= 0.94f && mr[x] >= 0.975f) {
          ++sat_unmasked;
        } else {
          const double mx_c = std::max({double(rp[3 * x]) * iv0[x] * wb[0],
                                        double(rp[3 * x + 1]) * iv1[x] * wb[1],
                                        double(rp[3 * x + 2]) * iv2[x] * wb[2]});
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
      const uint8_t* mp = view.static_mask.Row<uint8_t>(y);
      const float* sr = view.lum_srgb.Row<float>(y);
      const float* mr = view.max_srgb.Row<float>(y);
      const float* rp = view.rgb_lin.Row<float>(y);
      const float* iv0 = inv_vig_maps[cid][0].Row<float>(y);
      const float* iv1 = inv_vig_maps[cid][1].Row<float>(y);
      const float* iv2 = inv_vig_maps[cid][2].Row<float>(y);
      for (int x = 0; x < g.width; ++x) {
        if (!mp[x])
          continue;
        ++img_static;
        const bool orig_sat = (sr[x] >= 0.94f && mr[x] >= 0.975f);
        if (!orig_sat) {
          const float r_out = rp[3 * x] * iv0[x] * g0;
          const float g_out = rp[3 * x + 1] * iv1[x] * g1;
          const float b_out = rp[3 * x + 2] * iv2[x] * g2;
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
  return {{"photometric_version", 7},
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
