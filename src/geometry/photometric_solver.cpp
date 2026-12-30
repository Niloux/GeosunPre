#include "geometry/photometric_internal.h"
#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

namespace geosun::photometric_internal {

std::vector<std::pair<int, int>> BuildTemporalExposureEdges(const Reconstruction& model,
                                                            const std::vector<uint32_t>& written,
                                                            const std::vector<double>& seconds) {
  const size_t n = written.size();
  std::vector<std::pair<int, int>> edges;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    seq.reserve(n);
    for (size_t s = 0; s < n; ++s) {
      if (model.images[written[s]].camera == cid)
        seq.push_back(s);
    }
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
      const double dt = std::abs(seconds[written[seq[i + 1]]] - seconds[written[seq[i]]]);
      if (dt <= kExpSmoothMaxDtS)
        edges.emplace_back(int(seq[i]), int(seq[i + 1]));
    }
  }
  return edges;
}

void ComputeExposureComponents(size_t n, const std::vector<PhotometricTrack>& tracks,
                               const std::vector<std::pair<int, int>>* temporal_edges,
                               std::vector<int>& out_obs_per_img,
                               std::vector<int>& out_comp_id,
                               std::vector<std::vector<int>>& out_components,
                               size_t& out_largest_idx,
                               std::vector<int>& out_comp_anchors) {
  std::vector<std::vector<int>> adj(n);
  out_obs_per_img.assign(n, 0);
  for (const auto& tr : tracks) {
    if (tr.holdout)
      continue;
    std::vector<uint32_t> active_slots;
    active_slots.reserve(tr.obs.size());
    for (const auto& o : tr.obs) {
      if (o.active)
        active_slots.push_back(o.slot);
    }
    if (active_slots.size() < 2)
      continue;
    for (size_t a = 0; a < active_slots.size(); ++a) {
      const uint32_t sa = active_slots[a];
      ++out_obs_per_img[sa];
      for (size_t b = a + 1; b < active_slots.size(); ++b) {
        const uint32_t sb = active_slots[b];
        if (sa != sb) {
          adj[sa].push_back(int(sb));
          adj[sb].push_back(int(sa));
        }
      }
    }
  }
  if (temporal_edges) {
    for (const auto& [u, v] : *temporal_edges) {
      adj[size_t(u)].push_back(v);
      adj[size_t(v)].push_back(u);
    }
  }

  out_comp_id.assign(n, -1);
  out_components.clear();
  std::vector<int> queue;
  for (size_t s = 0; s < n; ++s) {
    if (out_comp_id[s] >= 0)
      continue;
    const int cid = int(out_components.size());
    out_comp_id[s] = cid;
    queue.clear();
    queue.push_back(int(s));
    for (size_t head = 0; head < queue.size(); ++head) {
      const int u = queue[head];
      for (const int v : adj[size_t(u)]) {
        if (out_comp_id[size_t(v)] < 0) {
          out_comp_id[size_t(v)] = cid;
          queue.push_back(v);
        }
      }
    }
    out_components.push_back(queue);
  }
  out_largest_idx = 0;
  for (size_t c = 1; c < out_components.size(); ++c) {
    if (out_components[c].size() > out_components[out_largest_idx].size())
      out_largest_idx = c;
  }
  out_comp_anchors.clear();
  out_comp_anchors.reserve(out_components.size());
  for (const auto& comp : out_components) {
    int best = comp[0];
    for (const int s : comp) {
      if (out_obs_per_img[size_t(s)] > out_obs_per_img[size_t(best)])
        best = s;
    }
    out_comp_anchors.push_back(best);
  }
}

std::vector<int> FilterComponentAnchorsForExif(const std::vector<std::vector<int>>& components,
                                               const std::vector<int>& comp_anchors,
                                               bool exif_prior_active,
                                               const std::vector<uint8_t>& exif_valid) {
  std::vector<int> active_anchors;
  active_anchors.reserve(comp_anchors.size());
  for (size_t c = 0; c < components.size(); ++c) {
    const bool comp_has_exif =
        exif_prior_active &&
        std::any_of(components[c].begin(), components[c].end(),
                    [&](int s) { return exif_valid[size_t(s)] != 0; });
    if (!comp_has_exif)
      active_anchors.push_back(comp_anchors[c]);
  }
  return active_anchors;
}

bool SolveChannelSchur(int ch, size_t n_imgs, const std::vector<PhotometricTrack>& tracks,
                       const std::vector<std::pair<int, int>>& temporal_edges,
                       const std::vector<int>& comp_anchors, const std::vector<int>& largest_comp,
                       const std::array<int, 2>& vig_order, bool exif_prior_active,
                       const std::vector<double>& exif_rel,
                       const std::vector<uint8_t>& exif_valid, int iters, double huber_delta,
                       ChannelSolution& sol, const std::vector<double>* active_gamma,
                       const std::vector<double>* active_weight, double ref_log2_dist) {
  const bool use_active_gamma = active_gamma && active_gamma->size() == n_imgs;
  const bool use_active_beam = active_weight && active_weight->size() == n_imgs;
  // Under active illumination, tie optical vignetting identically across the two identical
  // fisheye lenses and absorb any L/R directional lamp or lens-flare asymmetry into an
  // orthogonal zero-disk-mean nuisance term that is never inverted on delivered JPEGs.
  const bool shared_active_vig = use_active_gamma && vig_order[0] > 0 && vig_order[1] > 0;
  const int shared_ord = shared_active_vig ? std::min(vig_order[0], vig_order[1]) : 0;
  const std::array<int, 2> v_base =
      shared_active_vig ? std::array<int, 2>{int(n_imgs), int(n_imgs)}
                        : std::array<int, 2>{int(n_imgs), int(n_imgs) + vig_order[0]};
  const int asym_base =
      shared_active_vig ? int(n_imgs) + shared_ord : int(n_imgs) + vig_order[0] + vig_order[1];
  const int asym_dim = shared_active_vig ? 2 : 0;
  const std::array<int, 2> b_order{
      (use_active_beam && vig_order[0] > 0) ? 2 : 0,
      (use_active_beam && vig_order[1] > 0) ? 2 : 0};
  const std::array<int, 2> b_base{asym_base + asym_dim, asym_base + asym_dim + b_order[0]};
  const int p_dim = b_base[1] + b_order[1];
  if (sol.e.size() != n_imgs)
    sol.e.assign(n_imgs, 0.0);

  auto obs_y = [&](const TrackObs& o) -> double {
    double y = double(o.log2_rgb[ch]);
    if (use_active_gamma)
      y += (*active_gamma)[o.slot] * (double(o.log2_eff_dist) - ref_log2_dist);
    return y;
  };

  const bool use_dense = (p_dim <= 1200);
  Eigen::MatrixXd H_dense;
  Eigen::VectorXd rhs_dense;
  std::vector<Eigen::Triplet<double>> triplets;
  std::vector<std::vector<double>> obs_weights(tracks.size());
  for (size_t ti = 0; ti < tracks.size(); ++ti)
    obs_weights[ti].assign(tracks[ti].obs.size(), 1.0);
  std::vector<double> temp_weights(temporal_edges.size(), 1.0);

  auto rad_eval = [&](uint8_t cam, uint32_t slot, float rho) -> double {
    const int ord = shared_active_vig ? shared_ord : vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    const double r4 = r2 * r2;
    const double p0 = r2 - kDiskMeanR2;
    const double p1 = r4 - kDiskMeanR4;
    double v = sol.vig[cam][0] * r2 + sol.vig[cam][1] * r4;
    if (ord >= 3)
      v += sol.vig[cam][2] * r4 * r2;
    if (shared_active_vig) {
      const double sc = (cam == 0) ? -1.0 : 1.0;
      v += sc * (sol.asym[0] * p0 + sol.asym[1] * p1);
    }
    if (b_order[cam] > 0)
      v += (*active_weight)[slot] * (sol.beam[cam][0] * p0 + sol.beam[cam][1] * p1);
    return v;
  };

  auto init_weights_from_state = [&]() {
    for (size_t ti = 0; ti < tracks.size(); ++ti) {
      const auto& tr = tracks[ti];
      if (tr.holdout)
        continue;
      int active_cnt = 0;
      for (const auto& o : tr.obs)
        if (o.active)
          ++active_cnt;
      if (active_cnt < 2)
        continue;
      double sum_wy = 0.0, sum_w = 0.0;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double w = obs_weights[ti][oi];
        sum_w += w;
        sum_wy += w * (obs_y(o) - sol.e[o.slot] - rad_eval(o.cam, o.slot, o.rho));
      }
      if (sum_w <= 1e-12)
        continue;
      const double L_t = sum_wy / sum_w;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double res =
            std::abs(obs_y(o) - sol.e[o.slot] - rad_eval(o.cam, o.slot, o.rho) - L_t);
        obs_weights[ti][oi] = res < huber_delta ? 1.0 : huber_delta / std::max(res, 1e-6);
      }
    }
    for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
      const auto [u, v] = temporal_edges[ei];
      const double diff = std::abs(sol.e[size_t(u)] - sol.e[size_t(v)]);
      temp_weights[ei] =
          diff < kExpSmoothHuberEv ? 1.0 : kExpSmoothHuberEv / std::max(diff, 1e-6);
    }
  };
  // If we already have a warm start (e.g., Pass 2), initialize Huber weights from it.
  bool warm = false;
  for (double ev : sol.e)
    if (ev != 0.0) {
      warm = true;
      break;
    }
  if (warm)
    init_weights_from_state();

  struct Entry {
    int col = 0;
    double val = 0.0;
  };
  std::vector<Entry> g_vec;
  g_vec.reserve(64);
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(p_dim);

  for (int iter = 0; iter < iters; ++iter) {
    if (use_dense) {
      H_dense.setZero(p_dim, p_dim);
      rhs_dense.setZero(p_dim);
    } else {
      triplets.clear();
      triplets.reserve(tracks.size() * 64 + temporal_edges.size() * 4);
      rhs_dense.setZero(p_dim);
    }

    for (size_t ti = 0; ti < tracks.size(); ++ti) {
      const auto& tr = tracks[ti];
      if (tr.holdout)
        continue;
      double W_t = 0.0, Y_t = 0.0;
      int active_cnt = 0;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        ++active_cnt;
        const double w = obs_weights[ti][oi];
        W_t += w;
        Y_t += w * obs_y(o);
      }
      if (active_cnt < 2 || W_t <= 1e-12)
        continue;

      g_vec.clear();
      auto add_g = [&](int col, double v) {
        for (auto& e : g_vec) {
          if (e.col == col) {
            e.val += v;
            return;
          }
        }
        g_vec.push_back({col, v});
      };

      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double w = obs_weights[ti][oi];
        const double y = obs_y(o);
        const int ord = shared_active_vig ? shared_ord : vig_order[o.cam];
        const double r2 = double(o.rho) * double(o.rho);
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double p0 = r2 - kDiskMeanR2;
        const double p1 = r4 - kDiskMeanR4;
        int cols[8] = {int(o.slot), 0, 0, 0, 0, 0, 0, 0};
        double vals[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int k_dim = 1;
        if (ord >= 1) {
          cols[k_dim] = v_base[o.cam] + 0;
          vals[k_dim++] = r2;
        }
        if (ord >= 2) {
          cols[k_dim] = v_base[o.cam] + 1;
          vals[k_dim++] = r4;
        }
        if (ord >= 3) {
          cols[k_dim] = v_base[o.cam] + 2;
          vals[k_dim++] = r6;
        }
        if (shared_active_vig) {
          const double sc = (o.cam == 0) ? -1.0 : 1.0;
          cols[k_dim] = asym_base + 0;
          vals[k_dim++] = sc * p0;
          cols[k_dim] = asym_base + 1;
          vals[k_dim++] = sc * p1;
        }
        if (b_order[o.cam] > 0) {
          const double aw = (*active_weight)[o.slot];
          cols[k_dim] = b_base[o.cam] + 0;
          vals[k_dim++] = aw * p0;
          cols[k_dim] = b_base[o.cam] + 1;
          vals[k_dim++] = aw * p1;
        }

        for (int a = 0; a < k_dim; ++a) {
          add_g(cols[a], w * vals[a]);
          rhs_dense[cols[a]] += w * vals[a] * y;
          for (int b = 0; b < k_dim; ++b) {
            const double vv = w * vals[a] * vals[b];
            if (use_dense)
              H_dense(cols[a], cols[b]) += vv;
            else
              triplets.emplace_back(cols[a], cols[b], vv);
          }
        }
      }

      const double inv_W = 1.0 / W_t;
      const double y_over_w = Y_t * inv_W;
      for (const auto& ga : g_vec) {
        rhs_dense[ga.col] -= ga.val * y_over_w;
        for (const auto& gb : g_vec) {
          const double vv = -inv_W * ga.val * gb.val;
          if (use_dense)
            H_dense(ga.col, gb.col) += vv;
          else
            triplets.emplace_back(ga.col, gb.col, vv);
        }
      }
    }

    auto add_entry = [&](int r, int c, double v) {
      if (use_dense)
        H_dense(r, c) += v;
      else
        triplets.emplace_back(r, c, v);
    };
    auto add_diag = [&](int col, double v) { add_entry(col, col, v); };
    for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
      const double sw = kExpSmoothWeight * temp_weights[ei];
      const int u = temporal_edges[ei].first;
      const int v = temporal_edges[ei].second;
      add_entry(u, u, sw);
      add_entry(v, v, sw);
      add_entry(u, v, -sw);
      add_entry(v, u, -sw);
    }
    for (const int anchor : comp_anchors)
      add_diag(anchor, 1.0);
    for (size_t s = 0; s < n_imgs; ++s) {
      if (exif_prior_active && exif_valid[s]) {
        add_diag(int(s), kExifPriorWeight);
        rhs_dense[int(s)] += kExifPriorWeight * exif_rel[s];
      } else {
        add_diag(int(s), kExpGlobalPrior);
      }
    }
    for (int d = 0; d < p_dim; ++d)
      add_diag(d, 1e-6);
    if (shared_active_vig) {
      if (shared_ord >= 2)
        add_diag(v_base[0] + 1, kVigRegOrder2);
      if (shared_ord >= 3)
        add_diag(v_base[0] + 2, kVigRegOrder3);
      add_diag(asym_base + 0, kActiveLightBeamReg0);
      add_diag(asym_base + 1, kActiveLightBeamReg1);
    } else {
      for (int c = 0; c < 2; ++c) {
        if (vig_order[c] >= 2)
          add_diag(v_base[c] + 1, kVigRegOrder2);
        if (vig_order[c] >= 3)
          add_diag(v_base[c] + 2, kVigRegOrder3);
      }
    }
    for (int c = 0; c < 2; ++c) {
      if (b_order[c] > 0) {
        add_diag(b_base[c] + 0, kActiveLightBeamReg0);
        add_diag(b_base[c] + 1, kActiveLightBeamReg1);
      }
    }

    if (use_dense) {
      Eigen::LDLT<Eigen::MatrixXd> ldlt(H_dense);
      if (ldlt.info() != Eigen::Success)
        return false;
      theta = ldlt.solve(rhs_dense);
      if (!theta.allFinite())
        return false;
    } else {
      Eigen::SparseMatrix<double> mat(p_dim, p_dim);
      mat.setFromTriplets(triplets.begin(), triplets.end());
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(mat);
      if (solver.info() != Eigen::Success)
        return false;
      theta = solver.solve(rhs_dense);
      if (solver.info() != Eigen::Success || !theta.allFinite())
        return false;
    }

    std::vector<double> lc_vals;
    lc_vals.reserve(largest_comp.size());
    for (const int s : largest_comp)
      lc_vals.push_back(theta[s]);
    const double med = MedianOf(std::move(lc_vals));
    for (size_t s = 0; s < n_imgs; ++s)
      sol.e[s] = std::clamp(theta[int(s)] - med, -12.0, 12.0);
    sol.asym = {0.0, 0.0};
    if (shared_active_vig) {
      sol.asym[0] = theta[asym_base + 0];
      sol.asym[1] = theta[asym_base + 1];
    }
    for (int c = 0; c < 2; ++c) {
      sol.vig[c] = {0.0, 0.0, 0.0};
      const int ord = shared_active_vig ? shared_ord : vig_order[c];
      for (int a = 0; a < ord; ++a)
        sol.vig[c][size_t(a)] = theta[v_base[c] + a];
      sol.beam[c] = {0.0, 0.0};
      for (int a = 0; a < b_order[c]; ++a)
        sol.beam[c][size_t(a)] = theta[b_base[c] + a];
    }

    if (iter + 1 < iters)
      init_weights_from_state();
  }
  return true;
}

void ProbeActiveLightSlope(const std::vector<PhotometricTrack>& tracks,
                           const std::array<ChannelSolution, 3>& ch_sol,
                           const std::array<int, 2>& vig_order, size_t& out_probe_tracks,
                           double& out_median_gamma, double& out_p75_gamma) {
  out_probe_tracks = 0;
  out_median_gamma = 0.0;
  out_p75_gamma = 0.0;
  auto vig_log2 = [&](uint8_t cam, int ch, float rho) -> double {
    const int ord = vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    double v = ch_sol[ch].vig[cam][0] * r2 + ch_sol[ch].vig[cam][1] * r2 * r2;
    if (ord >= 3)
      v += ch_sol[ch].vig[cam][2] * r2 * r2 * r2;
    return v;
  };
  std::vector<double> slopes_post, slopes_pre;
  slopes_post.reserve(tracks.size() / 2);
  slopes_pre.reserve(tracks.size() / 2);
  std::vector<double> us, rs_post, rs_pre;
  for (const auto& tr : tracks) {
    if (tr.holdout || tr.obs.size() < 2)
      continue;
    us.clear();
    rs_post.clear();
    rs_pre.clear();
    double u_min = 1e30, u_max = -1e30;
    for (const auto& o : tr.obs) {
      // Probe raw untrimmed observations: ambient Pass 1 trimming discards high-leverage near/far
      // observations precisely when inverse-square active lighting is present.
      const double u = double(o.log2_eff_dist);
      if (!std::isfinite(u))
        continue;
      const double y0 = double(o.log2_rgb[0]) - ch_sol[0].e[o.slot];
      const double y1 = double(o.log2_rgb[1]) - ch_sol[1].e[o.slot];
      const double y2 = double(o.log2_rgb[2]) - ch_sol[2].e[o.slot];
      const double r0 = y0 - vig_log2(o.cam, 0, o.rho);
      const double r1 = y1 - vig_log2(o.cam, 1, o.rho);
      const double r2 = y2 - vig_log2(o.cam, 2, o.rho);
      us.push_back(u);
      rs_pre.push_back(0.2126 * y0 + 0.7152 * y1 + 0.0722 * y2);
      rs_post.push_back(0.2126 * r0 + 0.7152 * r1 + 0.0722 * r2);
      u_min = std::min(u_min, u);
      u_max = std::max(u_max, u);
    }
    if (us.size() < 2 || u_max - u_min < kActiveLightMinDistSpanLog2)
      continue;
    double mean_u = 0.0, mean_post = 0.0, mean_pre = 0.0;
    for (size_t k = 0; k < us.size(); ++k) {
      mean_u += us[k];
      mean_post += rs_post[k];
      mean_pre += rs_pre[k];
    }
    const double inv_k = 1.0 / double(us.size());
    mean_u *= inv_k;
    mean_post *= inv_k;
    mean_pre *= inv_k;
    double cov_post = 0.0, cov_pre = 0.0, var = 0.0;
    for (size_t k = 0; k < us.size(); ++k) {
      const double du = us[k] - mean_u;
      cov_post += du * (rs_post[k] - mean_post);
      cov_pre += du * (rs_pre[k] - mean_pre);
      var += du * du;
    }
    if (var > 1e-4) {
      slopes_post.push_back(std::clamp(-cov_post / var, -4.0, 4.0));
      slopes_pre.push_back(std::clamp(-cov_pre / var, -4.0, 4.0));
    }
  }
  out_probe_tracks = slopes_post.size();
  if (!slopes_post.empty()) {
    out_median_gamma =
        std::max(PercentileOf(slopes_post, 0.50), PercentileOf(slopes_pre, 0.50));
    out_p75_gamma =
        std::max(PercentileOf(slopes_post, 0.75), PercentileOf(slopes_pre, 0.75));
  }
}

bool SolveActiveLightLuminanceSchur(size_t n_imgs, const std::vector<PhotometricTrack>& tracks,
                                    const std::vector<std::pair<int, int>>& temporal_edges,
                                    const std::vector<int>& comp_anchors,
                                    const std::vector<int>& largest_comp,
                                    const std::array<int, 2>& vig_order, double ref_log2_dist,
                                    int iters, double huber_delta,
                                    std::vector<double>& out_gamma,
                                    const std::vector<double>* active_weight) {
  const bool use_active_beam = active_weight && active_weight->size() == n_imgs;
  const std::array<int, 2> v_base{int(n_imgs), int(n_imgs) + vig_order[0]};
  const int g_base = int(n_imgs) + vig_order[0] + vig_order[1];
  const std::array<int, 2> b_order{
      (use_active_beam && vig_order[0] > 0) ? 2 : 0,
      (use_active_beam && vig_order[1] > 0) ? 2 : 0};
  const std::array<int, 2> b_base{g_base + int(n_imgs), g_base + int(n_imgs) + b_order[0]};
  const int p_dim = b_base[1] + b_order[1];
  if (n_imgs < 2 || iters <= 0)
    return false;

  std::vector<double> e(n_imgs, 0.0);
  std::array<std::array<double, 3>, 2> vig{};
  std::array<std::array<double, 2>, 2> beam{};
  std::vector<double> gamma(n_imgs, 0.0);
  std::vector<uint8_t> pinned_zero(n_imgs, 0);

  const bool use_dense = (p_dim <= 1200);
  Eigen::MatrixXd H_dense;
  Eigen::VectorXd rhs_dense;
  std::vector<Eigen::Triplet<double>> triplets;

  // Precompute track luminances once.
  std::vector<std::vector<double>> track_lum(tracks.size());
  std::vector<std::vector<double>> obs_weights(tracks.size());
  for (size_t ti = 0; ti < tracks.size(); ++ti) {
    const auto& tr = tracks[ti];
    track_lum[ti].resize(tr.obs.size(), 0.0);
    obs_weights[ti].assign(tr.obs.size(), 1.0);
    for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
      const auto& o = tr.obs[oi];
      const double lr = std::exp2(double(o.log2_rgb[0]));
      const double lg = std::exp2(double(o.log2_rgb[1]));
      const double lb = std::exp2(double(o.log2_rgb[2]));
      track_lum[ti][oi] = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
    }
  }
  std::vector<double> temp_weights(temporal_edges.size(), 1.0);
  std::vector<double> gamma_temp_weights(temporal_edges.size(), 1.0);

  auto rad_eval = [&](uint8_t cam, uint32_t slot, float rho) -> double {
    const int ord = vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    const double r4 = r2 * r2;
    double v = vig[cam][0] * r2 + vig[cam][1] * r4;
    if (ord >= 3)
      v += vig[cam][2] * r4 * r2;
    if (b_order[cam] > 0)
      v += (*active_weight)[slot] *
           (beam[cam][0] * (r2 - kDiskMeanR2) + beam[cam][1] * (r4 - kDiskMeanR4));
    return v;
  };

  struct Entry {
    int col = 0;
    double val = 0.0;
  };
  std::vector<Entry> g_vec;
  g_vec.reserve(96);
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(p_dim);
  const int pin_start_iter = std::max(2, iters / 2);

  for (int iter = 0; iter < iters; ++iter) {
    if (use_dense) {
      H_dense.setZero(p_dim, p_dim);
      rhs_dense.setZero(p_dim);
    } else {
      triplets.clear();
      triplets.reserve(tracks.size() * 96 + temporal_edges.size() * 8 + n_imgs * 4);
      rhs_dense.setZero(p_dim);
    }

    for (size_t ti = 0; ti < tracks.size(); ++ti) {
      const auto& tr = tracks[ti];
      if (tr.holdout)
        continue;
      double W_t = 0.0, Y_t = 0.0;
      int active_cnt = 0;
      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        if (!tr.obs[oi].active)
          continue;
        ++active_cnt;
        const double w = obs_weights[ti][oi];
        W_t += w;
        Y_t += w * track_lum[ti][oi];
      }
      if (active_cnt < 2 || W_t <= 1e-12)
        continue;

      g_vec.clear();
      auto add_g = [&](int col, double v) {
        for (auto& ent : g_vec) {
          if (ent.col == col) {
            ent.val += v;
            return;
          }
        }
        g_vec.push_back({col, v});
      };

      for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
        const auto& o = tr.obs[oi];
        if (!o.active)
          continue;
        const double w = obs_weights[ti][oi];
        const double y = track_lum[ti][oi];
        const int ord = vig_order[o.cam];
        const double r2 = double(o.rho) * double(o.rho);
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double neg_du = -(double(o.log2_eff_dist) - ref_log2_dist);
        int cols[7] = {int(o.slot), g_base + int(o.slot), 0, 0, 0, 0, 0};
        double vals[7] = {1.0, neg_du, 0.0, 0.0, 0.0, 0.0, 0.0};
        int k_dim = 2;
        if (ord >= 1) {
          cols[k_dim] = v_base[o.cam] + 0;
          vals[k_dim++] = r2;
        }
        if (ord >= 2) {
          cols[k_dim] = v_base[o.cam] + 1;
          vals[k_dim++] = r4;
        }
        if (ord >= 3) {
          cols[k_dim] = v_base[o.cam] + 2;
          vals[k_dim++] = r6;
        }
        if (b_order[o.cam] > 0) {
          const double aw = (*active_weight)[o.slot];
          cols[k_dim] = b_base[o.cam] + 0;
          vals[k_dim++] = aw * (r2 - kDiskMeanR2);
          cols[k_dim] = b_base[o.cam] + 1;
          vals[k_dim++] = aw * (r4 - kDiskMeanR4);
        }

        for (int a = 0; a < k_dim; ++a) {
          add_g(cols[a], w * vals[a]);
          rhs_dense[cols[a]] += w * vals[a] * y;
          for (int b = 0; b < k_dim; ++b) {
            const double vv = w * vals[a] * vals[b];
            if (use_dense)
              H_dense(cols[a], cols[b]) += vv;
            else
              triplets.emplace_back(cols[a], cols[b], vv);
          }
        }
      }

      const double inv_W = 1.0 / W_t;
      const double y_over_w = Y_t * inv_W;
      for (const auto& ga : g_vec) {
        rhs_dense[ga.col] -= ga.val * y_over_w;
        for (const auto& gb : g_vec) {
          const double vv = -inv_W * ga.val * gb.val;
          if (use_dense)
            H_dense(ga.col, gb.col) += vv;
          else
            triplets.emplace_back(ga.col, gb.col, vv);
        }
      }
    }

    auto add_entry = [&](int r, int c, double v) {
      if (use_dense)
        H_dense(r, c) += v;
      else
        triplets.emplace_back(r, c, v);
    };
    auto add_diag = [&](int col, double v) { add_entry(col, col, v); };
    for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
      const int u = temporal_edges[ei].first;
      const int v = temporal_edges[ei].second;
      const double sw = kExpSmoothWeight * temp_weights[ei];
      add_entry(u, u, sw);
      add_entry(v, v, sw);
      add_entry(u, v, -sw);
      add_entry(v, u, -sw);
      const double gw = kActiveLightSmoothWeight * gamma_temp_weights[ei];
      add_entry(g_base + u, g_base + u, gw);
      add_entry(g_base + v, g_base + v, gw);
      add_entry(g_base + u, g_base + v, -gw);
      add_entry(g_base + v, g_base + u, -gw);
    }
    for (const int anchor : comp_anchors)
      add_diag(anchor, 1.0);
    for (size_t s = 0; s < n_imgs; ++s) {
      add_diag(int(s), kExpGlobalPrior);
      add_diag(g_base + int(s), pinned_zero[s] ? 1e4 : kActiveLightZeroPrior);
    }
    for (int d = 0; d < p_dim; ++d)
      add_diag(d, 1e-6);
    for (int c = 0; c < 2; ++c) {
      if (vig_order[c] >= 2)
        add_diag(v_base[c] + 1, kVigRegOrder2);
      if (vig_order[c] >= 3)
        add_diag(v_base[c] + 2, kVigRegOrder3);
      if (b_order[c] > 0) {
        add_diag(b_base[c] + 0, kActiveLightBeamReg0);
        add_diag(b_base[c] + 1, kActiveLightBeamReg1);
      }
    }

    if (use_dense) {
      Eigen::LDLT<Eigen::MatrixXd> ldlt(H_dense);
      if (ldlt.info() != Eigen::Success)
        return false;
      theta = ldlt.solve(rhs_dense);
      if (!theta.allFinite())
        return false;
    } else {
      Eigen::SparseMatrix<double> mat(p_dim, p_dim);
      mat.setFromTriplets(triplets.begin(), triplets.end());
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
      solver.compute(mat);
      if (solver.info() != Eigen::Success)
        return false;
      theta = solver.solve(rhs_dense);
      if (solver.info() != Eigen::Success || !theta.allFinite())
        return false;
    }

    std::vector<double> lc_vals;
    lc_vals.reserve(largest_comp.size());
    for (const int s : largest_comp)
      lc_vals.push_back(theta[s]);
    const double med = MedianOf(std::move(lc_vals));
    for (size_t s = 0; s < n_imgs; ++s) {
      e[s] = std::clamp(theta[int(s)] - med, -12.0, 12.0);
      const double g_raw = theta[g_base + int(s)];
      if (iter + 1 >= pin_start_iter && g_raw <= 0.0)
        pinned_zero[s] = 1;
      gamma[s] = std::clamp(g_raw, 0.0, kActiveLightMaxGamma);
    }
    for (int c = 0; c < 2; ++c) {
      vig[c] = {0.0, 0.0, 0.0};
      for (int a = 0; a < vig_order[c]; ++a)
        vig[c][size_t(a)] = theta[v_base[c] + a];
      beam[c] = {0.0, 0.0};
      for (int a = 0; a < b_order[c]; ++a)
        beam[c][size_t(a)] = theta[b_base[c] + a];
    }

    if (iter + 1 < iters) {
      for (size_t ti = 0; ti < tracks.size(); ++ti) {
        const auto& tr = tracks[ti];
        if (tr.holdout)
          continue;
        double sum_w = 0.0, sum_wy = 0.0;
        int active_cnt = 0;
        for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
          const auto& o = tr.obs[oi];
          if (!o.active)
            continue;
          ++active_cnt;
          const double w = obs_weights[ti][oi];
          const double du = double(o.log2_eff_dist) - ref_log2_dist;
          sum_w += w;
          sum_wy += w * (track_lum[ti][oi] - e[o.slot] - rad_eval(o.cam, o.slot, o.rho) +
                         gamma[o.slot] * du);
        }
        if (active_cnt < 2 || sum_w <= 1e-12)
          continue;
        const double L_t = sum_wy / sum_w;
        for (size_t oi = 0; oi < tr.obs.size(); ++oi) {
          const auto& o = tr.obs[oi];
          if (!o.active)
            continue;
          const double du = double(o.log2_eff_dist) - ref_log2_dist;
          const double res = std::abs(track_lum[ti][oi] - e[o.slot] -
                                      rad_eval(o.cam, o.slot, o.rho) + gamma[o.slot] * du - L_t);
          obs_weights[ti][oi] = res < huber_delta ? 1.0 : huber_delta / std::max(res, 1e-6);
        }
      }
      for (size_t ei = 0; ei < temporal_edges.size(); ++ei) {
        const auto [u, v] = temporal_edges[ei];
        const double de = std::abs(e[size_t(u)] - e[size_t(v)]);
        temp_weights[ei] = de < kExpSmoothHuberEv ? 1.0 : kExpSmoothHuberEv / std::max(de, 1e-6);
        const double dg = std::abs(gamma[size_t(u)] - gamma[size_t(v)]);
        gamma_temp_weights[ei] = dg < 0.35 ? 1.0 : 0.35 / std::max(dg, 1e-6);
      }
    }
  }
  out_gamma = std::move(gamma);
  return true;
}

bool VignettingInBounds(const std::array<double, 3>& coeffs, int order) {
  if (order == 0)
    return true;
  for (int i = 0; i <= 40; ++i) {
    const double rho = double(i) / 40.0;
    const double r2 = rho * rho;
    double lg = coeffs[0] * r2 + coeffs[1] * r2 * r2;
    if (order >= 3)
      lg += coeffs[2] * r2 * r2 * r2;
    const double v = std::exp2(lg);
    if (!std::isfinite(v) || v < kVigMinGain || v > kVigMaxGain)
      return false;
  }
  return true;
}

HoldoutMetrics EvaluateHoldout(const std::vector<PhotometricTrack>& tracks,
                               const std::array<ChannelSolution, 3>& ch_sol,
                               const std::vector<double>& ev_slot,
                               const std::vector<std::array<double, 3>>& wb_slot,
                               const std::array<int, 2>& vig_order,
                               const std::vector<double>* active_gamma,
                               const std::vector<double>* active_weight,
                               double ref_log2_dist) {
  std::vector<double> lum_b, lum_a, edge_a, cross_rg, cross_bg;
  const bool use_active_gamma = active_gamma && active_gamma->size() == ev_slot.size();
  const bool use_active_beam = active_weight && active_weight->size() == ev_slot.size();
  const bool shared_active_vig = use_active_gamma && vig_order[0] > 0 && vig_order[1] > 0;
  auto vig_log2 = [&](uint8_t cam, int ch, float rho) {
    const int ord = vig_order[cam];
    if (ord == 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    double v = ch_sol[ch].vig[cam][0] * r2 + ch_sol[ch].vig[cam][1] * r2 * r2;
    if (ord >= 3)
      v += ch_sol[ch].vig[cam][2] * r2 * r2 * r2;
    return v;
  };
  auto nuisance_rad_log2 = [&](uint8_t cam, int ch, uint32_t slot, float rho) {
    if (vig_order[cam] <= 0)
      return 0.0;
    const double r2 = double(rho) * double(rho);
    const double p0 = r2 - kDiskMeanR2;
    const double p1 = r2 * r2 - kDiskMeanR4;
    double lg = 0.0;
    if (shared_active_vig) {
      const double sc = (cam == 0) ? -1.0 : 1.0;
      lg += sc * (ch_sol[ch].asym[0] * p0 + ch_sol[ch].asym[1] * p1);
    }
    if (use_active_beam) {
      lg += (*active_weight)[slot] *
            (ch_sol[ch].beam[cam][0] * p0 + ch_sol[ch].beam[cam][1] * p1);
    }
    return std::clamp(lg, -2.0, 2.0);
  };
  for (const auto& tr : tracks) {
    if (!tr.holdout || tr.obs.size() < 2)
      continue;
    std::vector<double> raw_y, cor_y;
    std::array<std::vector<double>, 2> rg_cam, bg_cam;
    std::vector<float> rhos;
    for (const auto& o : tr.obs) {
      const double lr = std::exp2(double(o.log2_rgb[0]));
      const double lg = std::exp2(double(o.log2_rgb[1]));
      const double lb = std::exp2(double(o.log2_rgb[2]));
      const double raw_lum = std::log2(std::max(0.2126 * lr + 0.7152 * lg + 0.0722 * lb, 1e-6));
      raw_y.push_back(raw_lum);

      const double b0 = nuisance_rad_log2(o.cam, 0, o.slot, o.rho);
      const double b1 = nuisance_rad_log2(o.cam, 1, o.slot, o.rho);
      const double b2 = nuisance_rad_log2(o.cam, 2, o.slot, o.rho);
      const double cr = lr / (EvaluateVignettingGain(ch_sol[0].vig[o.cam], vig_order[o.cam], o.rho) *
                              std::exp2(b0)) *
                        wb_slot[o.slot][0];
      const double cg = lg / (EvaluateVignettingGain(ch_sol[1].vig[o.cam], vig_order[o.cam], o.rho) *
                              std::exp2(b1)) *
                        wb_slot[o.slot][1];
      const double cb = lb / (EvaluateVignettingGain(ch_sol[2].vig[o.cam], vig_order[o.cam], o.rho) *
                              std::exp2(b2)) *
                        wb_slot[o.slot][2];
      const double active_ev =
          use_active_gamma ? (*active_gamma)[o.slot] * (double(o.log2_eff_dist) - ref_log2_dist)
                           : 0.0;
      const double cor_lum =
          std::log2(std::max(0.2126 * cr + 0.7152 * cg + 0.0722 * cb, 1e-6)) - ev_slot[o.slot] +
          active_ev;
      cor_y.push_back(cor_lum);
      rhos.push_back(o.rho);

      const double log_rg =
          (double(o.log2_rgb[0]) - vig_log2(o.cam, 0, o.rho) - b0) -
          (double(o.log2_rgb[1]) - vig_log2(o.cam, 1, o.rho) - b1) +
          std::log2(std::max(wb_slot[o.slot][0] / wb_slot[o.slot][1], 1e-6));
      const double log_bg =
          (double(o.log2_rgb[2]) - vig_log2(o.cam, 2, o.rho) - b2) -
          (double(o.log2_rgb[1]) - vig_log2(o.cam, 1, o.rho) - b1) +
          std::log2(std::max(wb_slot[o.slot][2] / wb_slot[o.slot][1], 1e-6));
      rg_cam[o.cam].push_back(log_rg);
      bg_cam[o.cam].push_back(log_bg);
    }
    const double med_b = MedianOf(raw_y);
    const double med_a = MedianOf(cor_y);
    for (size_t k = 0; k < cor_y.size(); ++k) {
      lum_b.push_back(std::abs(raw_y[k] - med_b));
      const double err = std::abs(cor_y[k] - med_a);
      lum_a.push_back(err);
      if (rhos[k] >= 0.75f)
        edge_a.push_back(err);
    }
    if (!rg_cam[0].empty() && !rg_cam[1].empty()) {
      cross_rg.push_back(std::abs(MedianOf(rg_cam[0]) - MedianOf(rg_cam[1])));
      cross_bg.push_back(std::abs(MedianOf(bg_cam[0]) - MedianOf(bg_cam[1])));
    }
  }
  HoldoutMetrics m;
  m.lum_samples = lum_a.size();
  m.lum_before_p50 = PercentileOf(lum_b, 0.50);
  m.lum_before_p90 = PercentileOf(lum_b, 0.90);
  m.lum_after_p50 = PercentileOf(lum_a, 0.50);
  m.lum_after_p90 = PercentileOf(lum_a, 0.90);
  m.edge_after_p50 = PercentileOf(edge_a, 0.50);
  m.cross_rg_after_p50 = PercentileOf(cross_rg, 0.50);
  m.cross_bg_after_p50 = PercentileOf(cross_bg, 0.50);
  return m;
}

std::vector<double> SmoothWbChannel(const Reconstruction& model, const std::vector<uint32_t>& written,
                                    const std::vector<double>& seconds,
                                    const std::vector<double>& raw_offset,
                                    const std::vector<int>& obs_counts) {
  const size_t n = written.size();
  std::vector<double> out = raw_offset;
  for (uint32_t cid = 0; cid < 2; ++cid) {
    std::vector<size_t> seq;
    seq.reserve(n);
    for (size_t s = 0; s < n; ++s)
      if (model.images[written[s]].camera == cid)
        seq.push_back(s);
    if (seq.empty())
      continue;
    std::sort(seq.begin(), seq.end(), [&](size_t a, size_t b) {
      const double sa = seconds[written[a]];
      const double sb = seconds[written[b]];
      if (sa != sb)
        return sa < sb;
      return written[a] != written[b] ? written[a] < written[b] : a < b;
    });
    const int k = int(seq.size());
    std::vector<double> hw(size_t(std::max(0, k - 1)), 1.0);
    std::vector<double> cur(k, 0.0);
    for (int i = 0; i < k; ++i)
      cur[i] = std::clamp(raw_offset[seq[i]], -kWbMaxAbsEv, kWbMaxAbsEv);

    std::vector<double> diag(size_t(k), 0.0);
    std::vector<double> off(size_t(std::max(0, k - 1)), 0.0);
    std::vector<double> rhs(size_t(k), 0.0);
    std::vector<double> sol(size_t(k), 0.0);
    for (int iter = 0; iter < kWbSmoothIters; ++iter) {
      std::fill(diag.begin(), diag.end(), 0.0);
      std::fill(off.begin(), off.end(), 0.0);
      std::fill(rhs.begin(), rhs.end(), 0.0);
      for (int i = 0; i < k; ++i) {
        const size_t s = seq[i];
        const double dw = std::min(double(obs_counts[s]), 100.0);
        diag[size_t(i)] += dw + kWbGlobalPrior;
        rhs[size_t(i)] += dw * raw_offset[s];
        if (i + 1 < k) {
          const double dt = std::abs(seconds[written[seq[i + 1]]] - seconds[written[s]]);
          if (dt <= kWbSmoothMaxDtS) {
            const double sw = kWbSmoothWeight * hw[size_t(i)];
            diag[size_t(i)] += sw;
            diag[size_t(i + 1)] += sw;
            off[size_t(i)] = -sw;
          }
        }
      }
      // Symmetric strictly diagonally dominant tridiagonal Thomas elimination (O(k)).
      bool finite = true;
      for (int i = 1; i < k; ++i) {
        const double prev = diag[size_t(i - 1)];
        if (!(prev > 0.0) || !std::isfinite(prev)) {
          finite = false;
          break;
        }
        const double e = off[size_t(i - 1)];
        const double factor = e / prev;
        diag[size_t(i)] -= factor * e;
        rhs[size_t(i)] -= factor * rhs[size_t(i - 1)];
      }
      if (finite) {
        const double last = diag[size_t(k - 1)];
        if (!(last > 0.0) || !std::isfinite(last)) {
          finite = false;
        } else {
          sol[size_t(k - 1)] = rhs[size_t(k - 1)] / last;
          for (int i = k - 2; i >= 0; --i)
            sol[size_t(i)] =
                (rhs[size_t(i)] - off[size_t(i)] * sol[size_t(i + 1)]) / diag[size_t(i)];
          for (double v : sol)
            if (!std::isfinite(v))
              finite = false;
        }
      }
      if (!finite)
        break;
      for (int i = 0; i < k; ++i)
        cur[i] = std::clamp(sol[size_t(i)], -kWbMaxAbsEv, kWbMaxAbsEv);
      for (int i = 0; i + 1 < k; ++i) {
        const double diff = std::abs(cur[i] - cur[i + 1]);
        hw[size_t(i)] =
            diff < kWbSmoothHuberEv ? 1.0 : kWbSmoothHuberEv / std::max(diff, 1e-6);
      }
    }
    for (int i = 0; i < k; ++i)
      out[seq[i]] = cur[i];
  }
  return out;
}

double ComputeKdeMode(const std::vector<double>& vals) {
  std::vector<double> clean;
  clean.reserve(vals.size());
  for (const double v : vals) {
    if (std::isfinite(v))
      clean.push_back(v);
  }
  if (clean.empty())
    return 0.0;
  auto [it_min, it_max] = std::minmax_element(clean.begin(), clean.end());
  const double vmin = *it_min, vmax = *it_max;
  if (vmax - vmin <= 1e-6 || clean.size() < 2)
    return vmin;
  constexpr int kBins = 400;
  const double inv_2bw2 = 0.5 / (kKdeBandwidthEv * kKdeBandwidthEv);
  double best_score = -1.0, best_val = vmin;
  for (int b = 0; b < kBins; ++b) {
    const double g = vmin + (vmax - vmin) * (double(b) / double(kBins - 1));
    double score = 0.0;
    for (const double v : clean) {
      const double d = g - v;
      score += std::exp(-d * d * inv_2bw2);
    }
    if (score > best_score) {
      best_score = score;
      best_val = g;
    }
  }
  return best_val;
}

}  // namespace geosun::photometric_internal

namespace geosun {

double ComputeBrightSideReferenceEv(const std::vector<double>& vals) {
  using namespace photometric_internal;
  std::vector<double> clean;
  clean.reserve(vals.size());
  for (const double v : vals) {
    if (std::isfinite(v))
      clean.push_back(v);
  }
  if (clean.empty())
    return 0.0;
  auto [it_min, it_max] = std::minmax_element(clean.begin(), clean.end());
  const double vmin = *it_min, vmax = *it_max;
  if (vmax - vmin <= 1e-6 || clean.size() < 2)
    return vmin;
  constexpr int kBins = 400;
  const double inv_2bw2 = 0.5 / (kKdeBandwidthEv * kKdeBandwidthEv);
  std::array<double, kBins> scores{};
  double max_score = -1.0;
  int best_bin = 0;
  for (int b = 0; b < kBins; ++b) {
    const double g = vmin + (vmax - vmin) * (double(b) / double(kBins - 1));
    double score = 0.0;
    for (const double v : clean) {
      const double d = g - v;
      score += std::exp(-d * d * inv_2bw2);
    }
    scores[size_t(b)] = score;
    if (score > max_score) {
      max_score = score;
      best_bin = b;
    }
  }
  const auto bin_ev = [&](double b_pos) {
    return vmin + (vmax - vmin) * (b_pos / double(kBins - 1));
  };
  double bright_mode = bin_ev(double(best_bin));
  const double min_mode_score = kRefBrightModeMinHeightRatio * max_score;
  for (int b = 0; b < kBins;) {
    const double sc = scores[size_t(b)];
    int r = b;
    while (r + 1 < kBins && scores[size_t(r + 1)] == sc)
      ++r;
    const bool left_ok = (b == 0) || (scores[size_t(b - 1)] < sc);
    const bool right_ok = (r == kBins - 1) || (scores[size_t(r + 1)] < sc);
    if (left_ok && right_ok && sc >= min_mode_score) {
      bright_mode = bin_ev(0.5 * double(b + r));
      break;
    }
    b = r + 1;
  }
  const double p10 = PercentileOf(clean, 0.10);
  return std::min(bright_mode, p10 + kRefMaxAboveP10Ev);
}

}  // namespace geosun
