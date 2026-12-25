#pragma once
// Strictly SPD Bordered Cluster-Jacobi preconditioner for explicit Schur complements:
//   S = [ S_PP   S_PG ]
//       [ S_PG^T S_GG ]
// where P are camera pose blocks partitioned into strong covisibility/temporal clusters C_1..C_K
// (each principal submatrix S_{C_k, C_k} is mathematically guaranteed SPD), and G are dense global
// blocks (camera intrinsics, rig extrinsics, total dim g <= 48).
//
// Preconditioner inverse in exact symmetric rank-g bordered form (zero row permutation needed):
//   M^{-1} = M_{diag,0}^{-1} + V * V^T
// where:
//   W = M_PP^{-1} S_PG,  H = S_PG^T W,
//   rho = lambda_max(S_GG^{-1/2} H S_GG^{-1/2}),
//   alpha = (rho <= 0.95) ? 1.0 : sqrt(0.95 / rho),
//   Sigma_G = S_GG - alpha^2 H = L_G L_G^T  (guaranteed SPD with lambda_min >= 0.05 lambda_min(S_GG)),
//   V = [ -alpha W ; I_g ] * L_G^{-T}  (N x g, column-major for direct cuBLAS dgemv).
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace geosun_ceres {

struct BlockEntry {
  int rb = 0;
  int cb = 0;
  Eigen::MatrixXd values;
};

class BorderedClusterJacobiCore {
 public:
  struct Cluster {
    std::vector<int> blocks;       // Sorted original block IDs in this cluster
    std::vector<int> local_pos;    // Row/col offset of each block within cluster dense matrix
    int dim = 0;                   // Total scalar dimension of cluster
  };

  int NumRows() const { return num_rows_; }
  int GlobalDim() const { return global_dim_; }
  int NumClusters() const { return static_cast<int>(clusters_.size()); }
  double LastAlpha() const { return last_alpha_; }
  double LastRho() const { return last_rho_; }

  const std::vector<int>& CsrRows() const { return csr_rows_; }
  const std::vector<int>& CsrCols() const { return csr_cols_; }
  const std::vector<double>& CsrValues() const { return csr_values_; }
  int CsrNnz() const { return static_cast<int>(csr_values_.size()); }
  // Column-major N x g matrix V (size num_rows_ * global_dim_).
  const std::vector<double>& BorderFactorV() const { return border_V_; }
  const std::vector<Cluster>& Clusters() const { return clusters_; }
  const std::vector<int>& GlobalBlocks() const { return global_blocks_; }

  // Convenience structure builder from dense BlockEntry upper-triangle list (unit tests).
  void BuildStructure(const std::vector<int>& block_sizes, const std::vector<int>& block_pos,
                      const std::vector<BlockEntry>& upper_entries, int max_cluster_dim = 192) {
    const int n_blocks = static_cast<int>(block_sizes.size());
    std::vector<double> diag_norm(n_blocks, 0.0);
    for (const auto& e : upper_entries) {
      if (e.rb == e.cb && e.rb >= 0 && e.rb < n_blocks)
        diag_norm[e.rb] = e.values.norm();
    }
    std::vector<std::tuple<int, int, double>> edges;
    edges.reserve(upper_entries.size());
    for (const auto& e : upper_entries) {
      if (e.rb >= 0 && e.cb > e.rb && e.cb < n_blocks) {
        const double denom = std::sqrt(std::max(diag_norm[e.rb] * diag_norm[e.cb], 1e-24));
        edges.emplace_back(e.rb, e.cb, e.values.norm() / denom);
      }
    }
    BuildStructureFromEdges(block_sizes, block_pos, edges, max_cluster_dim);
  }

  // Zero-copy structure builder from undirected upper-triangle block edges (rb < cb, weight).
  void BuildStructureFromEdges(const std::vector<int>& block_sizes,
                               const std::vector<int>& block_pos,
                               const std::vector<std::tuple<int, int, double>>& edges,
                               int max_cluster_dim = 192, int max_global_dim = 48) {
    block_sizes_ = block_sizes;
    block_pos_ = block_pos;
    const int n_blocks = static_cast<int>(block_sizes_.size());
    num_rows_ = 0;
    for (int i = 0; i < n_blocks; ++i)
      num_rows_ = std::max(num_rows_, block_pos_[i] + block_sizes_[i]);

    // 1. Identify dense global blocks G (degree >= 25% of blocks, total scalar dim <= max_global_dim).
    std::vector<int> deg(n_blocks, 0);
    for (const auto& [u, v, w] : edges) {
      (void)w;
      if (u >= 0 && v > u && v < n_blocks) {
        ++deg[u];
        ++deg[v];
      }
    }
    std::vector<int> cand_global;
    if (n_blocks >= 8) {
      for (int b = 0; b < n_blocks; ++b) {
        if (deg[b] * 4 >= n_blocks && block_sizes_[b] <= max_global_dim)
          cand_global.push_back(b);
      }
    }
    std::sort(cand_global.begin(), cand_global.end(), [&](int a, int b) {
      if (deg[a] != deg[b])
        return deg[a] > deg[b];
      return a < b;
    });
    is_global_.assign(n_blocks, 0);
    global_blocks_.clear();
    global_local_pos_.clear();
    global_dim_ = 0;
    for (int b : cand_global) {
      if (global_dim_ + block_sizes_[b] <= max_global_dim) {
        is_global_[b] = 1;
        global_blocks_.push_back(b);
        global_dim_ += block_sizes_[b];
      }
    }
    // Keep global_blocks_ sorted for deterministic upper-triangle lookups.
    std::sort(global_blocks_.begin(), global_blocks_.end());
    global_local_pos_.resize(global_blocks_.size());
    int gpos = 0;
    for (size_t i = 0; i < global_blocks_.size(); ++i) {
      global_local_pos_[i] = gpos;
      gpos += block_sizes_[global_blocks_[i]];
    }

    // 2. Kruskal-style normalized-coupling greedy clustering over pose blocks P.
    struct WeightedEdge {
      int u, v;
      double w;
    };
    std::vector<WeightedEdge> pose_edges;
    pose_edges.reserve(edges.size());
    for (const auto& [u, v, w] : edges) {
      if (u >= 0 && v > u && v < n_blocks && !is_global_[u] && !is_global_[v] && std::isfinite(w) &&
          w > 0.0) {
        pose_edges.push_back({u, v, w});
      }
    }
    std::sort(pose_edges.begin(), pose_edges.end(), [](const WeightedEdge& a, const WeightedEdge& b) {
      if (a.w != b.w)
        return a.w > b.w;
      return std::tie(a.u, a.v) < std::tie(b.u, b.v);
    });

    std::vector<int> parent(n_blocks);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int> comp_dim(n_blocks, 0);
    for (int b = 0; b < n_blocks; ++b)
      if (!is_global_[b])
        comp_dim[b] = block_sizes_[b];

    auto find_root = [&](int x) {
      int r = x;
      while (parent[r] != r)
        r = parent[r];
      while (parent[x] != r) {
        int nxt = parent[x];
        parent[x] = r;
        x = nxt;
      }
      return r;
    };

    for (const auto& e : pose_edges) {
      const int ra = find_root(e.u);
      const int rb = find_root(e.v);
      if (ra == rb)
        continue;
      if (comp_dim[ra] + comp_dim[rb] > max_cluster_dim)
        continue;
      if (ra < rb) {
        parent[rb] = ra;
        comp_dim[ra] += comp_dim[rb];
      } else {
        parent[ra] = rb;
        comp_dim[rb] += comp_dim[ra];
      }
    }

    std::vector<int> root_to_cluster(n_blocks, -1);
    clusters_.clear();
    for (int b = 0; b < n_blocks; ++b) {
      if (is_global_[b])
        continue;
      const int r = find_root(b);
      if (root_to_cluster[r] < 0) {
        root_to_cluster[r] = static_cast<int>(clusters_.size());
        clusters_.emplace_back();
      }
      clusters_[root_to_cluster[r]].blocks.push_back(b);
    }
    for (auto& c : clusters_) {
      std::sort(c.blocks.begin(), c.blocks.end());
      c.local_pos.resize(c.blocks.size());
      int off = 0;
      for (size_t i = 0; i < c.blocks.size(); ++i) {
        c.local_pos[i] = off;
        off += block_sizes_[c.blocks[i]];
      }
      c.dim = off;
    }

    // 3. Build fixed CSR sparsity structure for M_{diag,0}^{-1} (each cluster owns disjoint rows).
    std::vector<int> row_counts(num_rows_, 0);
    for (const auto& c : clusters_) {
      for (int bi : c.blocks) {
        const int r0 = block_pos_[bi];
        const int rsz = block_sizes_[bi];
        for (int r = 0; r < rsz; ++r)
          row_counts[r0 + r] = c.dim;
      }
    }
    csr_rows_.assign(num_rows_ + 1, 0);
    for (int i = 0; i < num_rows_; ++i)
      csr_rows_[i + 1] = csr_rows_[i] + row_counts[i];
    const int nnz = csr_rows_[num_rows_];
    csr_cols_.assign(nnz, 0);
    csr_values_.assign(nnz, 0.0);

    for (const auto& c : clusters_) {
      // Ordered column indices belonging to this cluster.
      std::vector<int> col_ids;
      col_ids.reserve(c.dim);
      for (int bj : c.blocks) {
        const int c0 = block_pos_[bj];
        const int csz = block_sizes_[bj];
        for (int col = 0; col < csz; ++col)
          col_ids.push_back(c0 + col);
      }
      for (int bi : c.blocks) {
        const int r0 = block_pos_[bi];
        const int rsz = block_sizes_[bi];
        for (int r = 0; r < rsz; ++r) {
          int dst = csr_rows_[r0 + r];
          for (int col : col_ids)
            csr_cols_[dst++] = col;
        }
      }
    }
    border_V_.assign(static_cast<size_t>(num_rows_) * static_cast<size_t>(global_dim_), 0.0);
  }

  // Convenience value updater from dense BlockEntry upper-triangle list (unit tests).
  void UpdateValues(const std::vector<BlockEntry>& upper_entries, int num_threads = 1) {
    const int n_blocks = static_cast<int>(block_sizes_.size());
    std::vector<std::vector<std::pair<int, const Eigen::MatrixXd*>>> adj(n_blocks);
    for (const auto& e : upper_entries)
      if (e.rb >= 0 && e.cb >= e.rb && e.cb < n_blocks)
        adj[e.rb].emplace_back(e.cb, &e.values);

    auto fetch_upper = [&](int rb, int cb, Eigen::Block<Eigen::MatrixXd> dst) -> bool {
      for (const auto& [col_b, ptr] : adj[rb]) {
        if (col_b == cb) {
          dst = *ptr;
          return true;
        }
      }
      return false;
    };
    auto parallel_runner = [&](int count, auto&& fn) {
      const int workers = std::clamp(num_threads, 1, std::max(1, count));
      if (workers <= 1 || count <= 1) {
        for (int i = 0; i < count; ++i)
          fn(i);
        return;
      }
      std::vector<std::thread> pool;
      pool.reserve(workers);
      for (int t = 0; t < workers; ++t) {
        pool.emplace_back([&, t]() {
          for (int i = t; i < count; i += workers)
            fn(i);
        });
      }
      for (auto& th : pool)
        th.join();
    };
    UpdateValuesFromCallback(fetch_upper, parallel_runner);
  }

  // High-speed numeric update directly from any upper-triangle block matrix accessor:
  //   fetch_upper(int rb, int cb, Eigen::Block<Eigen::MatrixXd> dst) -> bool (rb <= cb)
  //   parallel_for(int count, Func fn)
  template <class FetchUpper, class ParallelForFn>
  void UpdateValuesFromCallback(FetchUpper&& fetch_upper, ParallelForFn&& parallel_for) {
    const int K = static_cast<int>(clusters_.size());
    const int g = global_dim_;
    std::vector<Eigen::MatrixXd> W_clusters;
    std::vector<Eigen::MatrixXd> H_clusters;
    if (g > 0) {
      W_clusters.resize(K);
      H_clusters.resize(K);
    }

    parallel_for(K, [&](int k) {
      const auto& c = clusters_[k];
      const int m = c.dim;
      Eigen::MatrixXd S_cc = Eigen::MatrixXd::Zero(m, m);
      for (size_t i = 0; i < c.blocks.size(); ++i) {
        const int bi = c.blocks[i];
        const int li = c.local_pos[i];
        const int szi = block_sizes_[bi];
        for (size_t j = i; j < c.blocks.size(); ++j) {
          const int bj = c.blocks[j];
          const int lj = c.local_pos[j];
          const int szj = block_sizes_[bj];
          Eigen::Block<Eigen::MatrixXd> blk = S_cc.block(li, lj, szi, szj);
          if (fetch_upper(bi, bj, blk) && i != j)
            S_cc.block(lj, li, szj, szi) = blk.transpose();
        }
      }
      S_cc = 0.5 * (S_cc + S_cc.transpose());

      Eigen::MatrixXd inv_S_cc;
      Eigen::LLT<Eigen::MatrixXd> llt(S_cc);
      if (llt.info() == Eigen::Success) {
        inv_S_cc = llt.solve(Eigen::MatrixXd::Identity(m, m));
      } else {
        const double max_d = std::max(1.0, S_cc.diagonal().cwiseAbs().maxCoeff());
        Eigen::MatrixXd reg = S_cc;
        reg.diagonal().array() += 1e-8 * max_d;
        Eigen::LLT<Eigen::MatrixXd> llt_reg(reg);
        if (llt_reg.info() == Eigen::Success) {
          inv_S_cc = llt_reg.solve(Eigen::MatrixXd::Identity(m, m));
        } else {
          // Guaranteed-SPD block-diagonal fallback for this cluster (clamped eigendecomposition).
          inv_S_cc = Eigen::MatrixXd::Zero(m, m);
          for (size_t i = 0; i < c.blocks.size(); ++i) {
            const int li = c.local_pos[i];
            const int szi = block_sizes_[c.blocks[i]];
            inv_S_cc.block(li, li, szi, szi) = InvertSmallSpdSafe(S_cc.block(li, li, szi, szi));
          }
        }
      }
      inv_S_cc = 0.5 * (inv_S_cc + inv_S_cc.transpose());

      // Scatter inv_S_cc into this cluster's disjoint CSR rows.
      for (size_t i = 0; i < c.blocks.size(); ++i) {
        const int bi = c.blocks[i];
        const int r0 = block_pos_[bi];
        const int li = c.local_pos[i];
        const int szi = block_sizes_[bi];
        for (int r = 0; r < szi; ++r) {
          double* dst = csr_values_.data() + csr_rows_[r0 + r];
          for (int col = 0; col < m; ++col)
            dst[col] = inv_S_cc(li + r, col);
        }
      }

      if (g > 0) {
        Eigen::MatrixXd S_cg = Eigen::MatrixXd::Zero(m, g);
        for (size_t i = 0; i < c.blocks.size(); ++i) {
          const int bi = c.blocks[i];
          const int li = c.local_pos[i];
          const int szi = block_sizes_[bi];
          for (size_t gi = 0; gi < global_blocks_.size(); ++gi) {
            const int bg = global_blocks_[gi];
            const int lg = global_local_pos_[gi];
            const int szg = block_sizes_[bg];
            if (bi <= bg) {
              fetch_upper(bi, bg, S_cg.block(li, lg, szi, szg));
            } else {
              Eigen::MatrixXd tmp = Eigen::MatrixXd::Zero(szg, szi);
              if (fetch_upper(bg, bi, tmp.block(0, 0, szg, szi)))
                S_cg.block(li, lg, szi, szg) = tmp.transpose();
            }
          }
        }
        W_clusters[k].noalias() = inv_S_cc * S_cg;
        H_clusters[k].noalias() = S_cg.transpose() * W_clusters[k];
      }
    });

    last_alpha_ = 1.0;
    last_rho_ = 0.0;
    if (g == 0)
      return;

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(g, g);
    for (int k = 0; k < K; ++k)
      H += H_clusters[k];
    H = 0.5 * (H + H.transpose());

    Eigen::MatrixXd S_gg = Eigen::MatrixXd::Zero(g, g);
    for (size_t i = 0; i < global_blocks_.size(); ++i) {
      const int bi = global_blocks_[i];
      const int li = global_local_pos_[i];
      const int szi = block_sizes_[bi];
      for (size_t j = i; j < global_blocks_.size(); ++j) {
        const int bj = global_blocks_[j];
        const int lj = global_local_pos_[j];
        const int szj = block_sizes_[bj];
        Eigen::Block<Eigen::MatrixXd> blk = S_gg.block(li, lj, szi, szj);
        if (fetch_upper(bi, bj, blk) && i != j)
          S_gg.block(lj, li, szj, szi) = blk.transpose();
      }
    }
    S_gg = 0.5 * (S_gg + S_gg.transpose());

    // Guarantee strict SPD of S_gg before spectral damping (eigenvalue clamp on rare degeneracy).
    const Eigen::MatrixXd L_s = FactorSmallSpdSafe(S_gg);
    const Eigen::MatrixXd S_gg_spd = 0.5 * (L_s * L_s.transpose() + (L_s * L_s.transpose()).transpose());

    // Generalized spectral radius rho = lambda_max(L_S^{-1} H L_S^{-T}) guarantees strict SPD of
    // Sigma_G = S_GG_spd - alpha^2 H when alpha^2 * rho <= 0.95.
    Eigen::MatrixXd tmp_h = L_s.triangularView<Eigen::Lower>().solve(H);
    Eigen::MatrixXd A = L_s.triangularView<Eigen::Lower>().solve(tmp_h.transpose());
    A = 0.5 * (A + A.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(A, Eigen::EigenvaluesOnly);
    const double rho =
        (eig.info() == Eigen::Success) ? std::max(0.0, eig.eigenvalues().maxCoeff()) : 1e6;
    last_rho_ = rho;
    constexpr double kMaxSpectralRatio = 0.95;
    const double alpha =
        (rho <= kMaxSpectralRatio) ? 1.0 : std::sqrt(kMaxSpectralRatio / std::max(rho, 1e-12));
    last_alpha_ = alpha;

    Eigen::MatrixXd Sigma_g = S_gg_spd - (alpha * alpha) * H;
    Sigma_g = 0.5 * (Sigma_g + Sigma_g.transpose());
    const Eigen::MatrixXd L_sig = FactorSmallSpdSafe(Sigma_g);
    const Eigen::MatrixXd inv_Lt =
        L_sig.transpose().triangularView<Eigen::Upper>().solve(Eigen::MatrixXd::Identity(g, g));  // L_G^{-T}

    // Populate column-major N x g factor V = [-alpha W ; I_g] * L_G^{-T}.
    std::fill(border_V_.begin(), border_V_.end(), 0.0);
    parallel_for(K, [&](int k) {
      const auto& c = clusters_[k];
      const Eigen::MatrixXd Vk = (-alpha) * (W_clusters[k] * inv_Lt);
      for (size_t i = 0; i < c.blocks.size(); ++i) {
        const int bi = c.blocks[i];
        const int r0 = block_pos_[bi];
        const int li = c.local_pos[i];
        const int szi = block_sizes_[bi];
        for (int col = 0; col < g; ++col) {
          double* dst = border_V_.data() + static_cast<size_t>(col) * static_cast<size_t>(num_rows_) +
                        static_cast<size_t>(r0);
          for (int r = 0; r < szi; ++r)
            dst[r] = Vk(li + r, col);
        }
      }
    });
    for (size_t gi = 0; gi < global_blocks_.size(); ++gi) {
      const int bg = global_blocks_[gi];
      const int r0 = block_pos_[bg];
      const int lg = global_local_pos_[gi];
      const int szg = block_sizes_[bg];
      for (int col = 0; col < g; ++col) {
        double* dst = border_V_.data() + static_cast<size_t>(col) * static_cast<size_t>(num_rows_) +
                      static_cast<size_t>(r0);
        for (int r = 0; r < szg; ++r)
          dst[r] = inv_Lt(lg + r, col);
      }
    }
  }

  // Accumulates y += M^{-1} x = M_{diag,0}^{-1} x + V (V^T x).
  void ApplyCpu(const double* x, double* y) const {
    for (int i = 0; i < num_rows_; ++i) {
      double acc = 0.0;
      const int end = csr_rows_[i + 1];
      for (int k = csr_rows_[i]; k < end; ++k)
        acc += csr_values_[k] * x[csr_cols_[k]];
      y[i] += acc;
    }
    if (global_dim_ > 0) {
      const Eigen::Map<const Eigen::MatrixXd> V(border_V_.data(), num_rows_, global_dim_);
      const Eigen::Map<const Eigen::VectorXd> xv(x, num_rows_);
      Eigen::Map<Eigen::VectorXd> yv(y, num_rows_);
      const Eigen::VectorXd t = V.transpose() * xv;
      yv.noalias() += V * t;
    }
  }

 private:
  static Eigen::MatrixXd InvertSmallSpdSafe(const Eigen::MatrixXd& mat) {
    const int n = static_cast<int>(mat.rows());
    const Eigen::MatrixXd sym = 0.5 * (mat + mat.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(sym);
    if (es.info() != Eigen::Success)
      return Eigen::MatrixXd::Identity(n, n);
    const Eigen::VectorXd& ev = es.eigenvalues();
    const double floor_ev = 1e-8 * std::max(1.0, ev.cwiseAbs().maxCoeff());
    const Eigen::VectorXd inv_ev = ev.cwiseMax(floor_ev).cwiseInverse();
    Eigen::MatrixXd inv = es.eigenvectors() * inv_ev.asDiagonal() * es.eigenvectors().transpose();
    return 0.5 * (inv + inv.transpose());
  }

  static Eigen::MatrixXd FactorSmallSpdSafe(const Eigen::MatrixXd& mat) {
    const int n = static_cast<int>(mat.rows());
    const Eigen::MatrixXd sym = 0.5 * (mat + mat.transpose());
    Eigen::LLT<Eigen::MatrixXd> llt(sym);
    if (llt.info() == Eigen::Success)
      return llt.matrixL();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(sym);
    if (es.info() != Eigen::Success)
      return Eigen::MatrixXd::Identity(n, n);
    const Eigen::VectorXd& ev = es.eigenvalues();
    const double floor_ev = 1e-8 * std::max(1.0, ev.cwiseAbs().maxCoeff());
    const Eigen::VectorXd clamped = ev.cwiseMax(floor_ev);
    Eigen::MatrixXd spd = es.eigenvectors() * clamped.asDiagonal() * es.eigenvectors().transpose();
    spd = 0.5 * (spd + spd.transpose());
    Eigen::LLT<Eigen::MatrixXd> llt2(spd);
    if (llt2.info() == Eigen::Success)
      return llt2.matrixL();
    return Eigen::MatrixXd::Identity(n, n);
  }

  int num_rows_ = 0;
  int global_dim_ = 0;
  double last_alpha_ = 1.0;
  double last_rho_ = 0.0;
  std::vector<int> block_sizes_;
  std::vector<int> block_pos_;
  std::vector<uint8_t> is_global_;
  std::vector<int> global_blocks_;
  std::vector<int> global_local_pos_;
  std::vector<Cluster> clusters_;
  std::vector<int> csr_rows_;
  std::vector<int> csr_cols_;
  std::vector<double> csr_values_;
  std::vector<double> border_V_;
};

}  // namespace geosun_ceres
