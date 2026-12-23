# 1. Ceres 2.2 skips point back-substitution when explicit Schur CG reaches its
#    iteration limit. Complete that usable inexact step, as implicit Schur does.
# 2. Accelerate explicit Schur CG (ITERATIVE_SCHUR + use_explicit_schur_complement)
#    on CUDA via cuSPARSE FP64 SpMV + CudaVector, eliminating the single-threaded
#    CPU SpMV bottleneck on large-scale scenes (>2000 images) with minimal VRAM.
#    State is kept strictly inside schur_complement_solver.cc (no header/ABI edits)
#    and files are only written when modified so CMake reconfigures stay idempotent.
# 3. Parallelize Schur-Jacobi preconditioner diagonal copy in schur_complement_solver.cc
#    and optimize SchurEliminator::Eliminate in schur_eliminator_impl.h (exact per-chunk
#    buffer zeroing, flat CSR cell lookup, and lock-free TLS accumulation for hot
#    global blocks such as camera intrinsics and rig extrinsics).

set(_ceres_schur_cc "${ceres_SOURCE_DIR}/internal/ceres/schur_complement_solver.cc")
file(READ "${_ceres_schur_cc}" _ceres_schur_cc_src)
set(_ceres_cc_dirty FALSE)

# Patch 1: back-substitution on NO_CONVERGENCE
set(_ceres_schur_original [=[  if (summary.termination_type == LinearSolverTerminationType::SUCCESS) {
    eliminator_->BackSubstitute(]=])
set(_ceres_schur_fixed [=[  if (summary.termination_type == LinearSolverTerminationType::SUCCESS ||
      summary.termination_type == LinearSolverTerminationType::NO_CONVERGENCE) {
    eliminator_->BackSubstitute(]=])
string(FIND "${_ceres_schur_cc_src}" "${_ceres_schur_fixed}" _ceres_schur_patched)
if(_ceres_schur_patched EQUAL -1)
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_schur_original}" _ceres_schur_match)
  if(_ceres_schur_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply the Ceres Schur back-substitution fix: source changed")
  endif()
  string(REPLACE "${_ceres_schur_original}" "${_ceres_schur_fixed}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")
  set(_ceres_cc_dirty TRUE)
endif()

# Patch 2: CUDA explicit Schur CG (source-only, ABI-preserving)
set(_ceres_cc_marker "GEOSUN_CUDA_EXPLICIT_SCHUR_CG")
string(FIND "${_ceres_schur_cc_src}" "${_ceres_cc_marker}" _ceres_cc_patched)
if(_ceres_cc_patched EQUAL -1)
  set(_ceres_inc_target "#include \"ceres/wall_time.h\"")
  set(_ceres_inc_replacement "#include \"ceres/wall_time.h\"
#include \"ceres/parallel_for.h\"
#ifndef CERES_NO_CUDA
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include \"ceres/cuda_sparse_matrix.h\"
#include \"ceres/cuda_vector.h\"
#endif")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_inc_target}" _ceres_inc_match)
  if(_ceres_inc_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply CUDA explicit Schur CG include patch: source changed")
  endif()
  string(REPLACE "${_ceres_inc_target}" "${_ceres_inc_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_adapter_target "class BlockRandomAccessDiagonalMatrixAdapter final")
  set(_ceres_adapter_prefix "#ifndef CERES_NO_CUDA
// GEOSUN_CUDA_EXPLICIT_SCHUR_CG
class CudaExplicitSparseAdapter final
    : public ConjugateGradientsLinearOperator<CudaVector> {
 public:
  explicit CudaExplicitSparseAdapter(const CudaSparseMatrix& m) : m_(m) {}
  void RightMultiplyAndAccumulate(const CudaVector& x, CudaVector& y) final {
    m_.RightMultiplyAndAccumulate(x, &y);
  }
 private:
  const CudaSparseMatrix& m_;
};

struct CudaExplicitCgState {
  bool attempted = false;
  bool enabled = false;
  int cached_rows = 0;
  std::unique_ptr<CompressedRowSparseMatrix> full_crs;
  std::vector<int> src_offsets;
  std::unique_ptr<CudaSparseMatrix> gpu_lhs;
  std::unique_ptr<CudaSparseMatrix> gpu_precond;
  std::unique_ptr<CudaVector> gpu_rhs;
  std::unique_ptr<CudaVector> gpu_sol;
  CudaVector* gpu_scratch[4] = {nullptr, nullptr, nullptr, nullptr};

  ~CudaExplicitCgState() {
    for (int i = 0; i < 4; ++i) {
      delete gpu_scratch[i];
      gpu_scratch[i] = nullptr;
    }
  }
};

struct CudaExplicitCgRegistry {
  std::mutex mu;
  std::unordered_map<const SparseSchurComplementSolver*,
                     std::unique_ptr<CudaExplicitCgState>> map;

  CudaExplicitCgState& Get(const SparseSchurComplementSolver* key) {
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = map[key];
    if (!slot) {
      slot = std::make_unique<CudaExplicitCgState>();
    }
    return *slot;
  }

  void Erase(const SparseSchurComplementSolver* key) {
    std::lock_guard<std::mutex> lock(mu);
    map.erase(key);
  }
};

CudaExplicitCgRegistry& GetCudaExplicitCgRegistry() {
  static auto* registry = new CudaExplicitCgRegistry();
  return *registry;
}
#endif

class BlockRandomAccessDiagonalMatrixAdapter final")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_adapter_target}" _ceres_adapter_match)
  if(_ceres_adapter_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply CUDA explicit Schur CG adapter patch: source changed")
  endif()
  string(REPLACE "${_ceres_adapter_target}" "${_ceres_adapter_prefix}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_dtor_target "SparseSchurComplementSolver::~SparseSchurComplementSolver() {")
  set(_ceres_dtor_replacement "SparseSchurComplementSolver::~SparseSchurComplementSolver() {
#ifndef CERES_NO_CUDA
  GetCudaExplicitCgRegistry().Erase(this);
#endif")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_dtor_target}" _ceres_dtor_match)
  if(_ceres_dtor_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply CUDA explicit Schur CG destructor patch: source changed")
  endif()
  string(REPLACE "${_ceres_dtor_target}" "${_ceres_dtor_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_init_target "void SparseSchurComplementSolver::InitStorage(
    const CompressedRowBlockStructure* bs) {")
  set(_ceres_init_replacement "void SparseSchurComplementSolver::InitStorage(
    const CompressedRowBlockStructure* bs) {
#ifndef CERES_NO_CUDA
  GetCudaExplicitCgRegistry().Erase(this);
#endif")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_init_target}" _ceres_init_match)
  if(_ceres_init_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply CUDA explicit Schur CG InitStorage patch: source changed")
  endif()
  string(REPLACE "${_ceres_init_target}" "${_ceres_init_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_cg_target [=[  VectorRef(solution, num_rows).setZero();

  auto lhs = std::make_unique<BlockRandomAccessSparseMatrixAdapter>(*sc);]=])
  set(_ceres_cg_replacement [=[  VectorRef(solution, num_rows).setZero();

#ifndef CERES_NO_CUDA
  if (num_rows >= 512) {
    auto& st = GetCudaExplicitCgRegistry().Get(this);
    if (!st.attempted) {
      st.attempted = true;
      std::string cuda_error;
      if (options().context && options().context->InitCuda(&cuda_error)) {
        const BlockSparseMatrix* bsm = sc->matrix();
        const auto* bs = bsm->block_structure();
        const int num_blocks = static_cast<int>(blocks_.size());
        std::vector<int> row_counts(num_rows, 0);
        int64_t total_nnz = 0;
        for (int rb = 0; rb < num_blocks; ++rb) {
          const auto& row_block = bs->rows[rb];
          const int r_sz = row_block.block.size;
          const int r_pos = row_block.block.position;
          for (const auto& c : row_block.cells) {
            const int cb = c.block_id;
            const int c_sz = blocks_[cb].size;
            const int c_pos = blocks_[cb].position;
            for (int r = 0; r < r_sz; ++r) {
              row_counts[r_pos + r] += c_sz;
            }
            total_nnz += int64_t(r_sz) * int64_t(c_sz);
            if (cb != rb) {
              for (int k = 0; k < c_sz; ++k) {
                row_counts[c_pos + k] += r_sz;
              }
              total_nnz += int64_t(r_sz) * int64_t(c_sz);
            }
          }
        }
        // Conservative VRAM guard: CSR cols (4B) + vals (8B) + cuSPARSE SpMV non-transpose/
        // transpose workspace (up to ~16B/nnz) for both LHS and preconditioner + 384 MiB margin.
        const size_t approx_vram =
            size_t(total_nnz) * 32 +
            size_t(preconditioner_->matrix()->num_nonzeros()) * 32 +
            size_t(num_rows) * 128 + (size_t(384) << 20);
        if (total_nnz > 0 && total_nnz <= std::numeric_limits<int>::max() &&
            options().context->GpuMemoryAvailable() >= approx_vram) {
          st.full_crs = std::make_unique<CompressedRowSparseMatrix>(
              num_rows, num_rows, static_cast<int>(total_nnz));
          int* crs_rows = st.full_crs->mutable_rows();
          int* crs_cols = st.full_crs->mutable_cols();
          crs_rows[0] = 0;
          for (int i = 0; i < num_rows; ++i) {
            crs_rows[i + 1] = crs_rows[i] + row_counts[i];
          }
          std::vector<int> write_pos(crs_rows, crs_rows + num_rows);
          st.src_offsets.resize(static_cast<size_t>(total_nnz));
          for (int rb = 0; rb < num_blocks; ++rb) {
            const auto& row_block = bs->rows[rb];
            const int r_sz = row_block.block.size;
            const int r_pos = row_block.block.position;
            for (const auto& c : row_block.cells) {
              const int cb = c.block_id;
              const int c_sz = blocks_[cb].size;
              const int c_pos = blocks_[cb].position;
              for (int r = 0; r < r_sz; ++r) {
                int dst = write_pos[r_pos + r];
                for (int k = 0; k < c_sz; ++k) {
                  crs_cols[dst] = c_pos + k;
                  st.src_offsets[dst] = c.position + r * c_sz + k;
                  ++dst;
                }
                write_pos[r_pos + r] = dst;
              }
              if (cb != rb) {
                for (int k = 0; k < c_sz; ++k) {
                  int dst = write_pos[c_pos + k];
                  for (int r = 0; r < r_sz; ++r) {
                    crs_cols[dst] = r_pos + r;
                    st.src_offsets[dst] = c.position + r * c_sz + k;
                    ++dst;
                  }
                  write_pos[c_pos + k] = dst;
                }
              }
            }
          }
          const double* bsm_vals = bsm->values();
          double* crs_vals = st.full_crs->mutable_values();
          const int nnz_int = static_cast<int>(total_nnz);
          ParallelFor(options().context, 0, nnz_int, options().num_threads,
                      [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
          st.gpu_lhs = std::make_unique<CudaSparseMatrix>(options().context, *st.full_crs);
          st.gpu_precond = std::make_unique<CudaSparseMatrix>(
              options().context, *preconditioner_->matrix());
          st.gpu_rhs = std::make_unique<CudaVector>(options().context, num_rows);
          st.gpu_sol = std::make_unique<CudaVector>(options().context, num_rows);
          for (int i = 0; i < 4; ++i) {
            st.gpu_scratch[i] = new CudaVector(options().context, num_rows);
          }
          st.cached_rows = num_rows;
          st.enabled = true;
        }
      }
    } else if (st.enabled && st.cached_rows == num_rows) {
      const double* bsm_vals = sc->matrix()->values();
      double* crs_vals = st.full_crs->mutable_values();
      const int nnz_int = st.full_crs->num_nonzeros();
      ParallelFor(options().context, 0, nnz_int, options().num_threads,
                  [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
      st.gpu_lhs->CopyValuesFromCpu(*st.full_crs);
      st.gpu_precond->CopyValuesFromCpu(*preconditioner_->matrix());
    }
    if (st.enabled && st.cached_rows == num_rows) {
      ConjugateGradientsSolverOptions cg_options;
      cg_options.min_num_iterations = options().min_num_iterations;
      cg_options.max_num_iterations = options().max_num_iterations;
      cg_options.residual_reset_period = options().residual_reset_period;
      cg_options.q_tolerance = per_solve_options.q_tolerance;
      cg_options.r_tolerance = per_solve_options.r_tolerance;
      st.gpu_rhs->CopyFromCpu(rhs());
      st.gpu_sol->SetZero();
      CudaExplicitSparseAdapter gpu_lhs(*st.gpu_lhs);
      CudaExplicitSparseAdapter gpu_precond(*st.gpu_precond);
      auto summary = ConjugateGradientsSolver<CudaVector>(
          cg_options, gpu_lhs, *st.gpu_rhs, gpu_precond, st.gpu_scratch, *st.gpu_sol);
      st.gpu_sol->CopyTo(solution);
      return summary;
    }
  }
#endif

  auto lhs = std::make_unique<BlockRandomAccessSparseMatrixAdapter>(*sc);]=])
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_cg_target}" _ceres_cg_match)
  if(_ceres_cg_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply CUDA explicit Schur CG solve patch: source changed")
  endif()
  string(REPLACE "${_ceres_cg_target}" "${_ceres_cg_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")
  set(_ceres_cc_dirty TRUE)
endif()

if(_ceres_cc_dirty)
  file(WRITE "${_ceres_schur_cc}" "${_ceres_schur_cc_src}")
endif()

# Patch 3: Parallelize Schur-Jacobi preconditioner diagonal copy in schur_complement_solver.cc
file(READ "${_ceres_schur_cc}" _ceres_schur_cc_src)
set(_ceres_cc_precond_dirty FALSE)
set(_ceres_precond_marker "GEOSUN_PARALLEL_SCHUR_JACOBI_COPY")
string(FIND "${_ceres_schur_cc_src}" "${_ceres_precond_marker}" _ceres_precond_patched)
if(_ceres_precond_patched EQUAL -1)
  set(_ceres_precond_target [=[  // Extract block diagonal from the Schur complement to construct the
  // schur_jacobi preconditioner.
  for (int i = 0; i < blocks_.size(); ++i) {
    const int block_size = blocks_[i].size;

    int sc_r, sc_c, sc_row_stride, sc_col_stride;
    CellInfo* sc_cell_info =
        sc->GetCell(i, i, &sc_r, &sc_c, &sc_row_stride, &sc_col_stride);
    CHECK(sc_cell_info != nullptr);
    MatrixRef sc_m(sc_cell_info->values, sc_row_stride, sc_col_stride);

    int pre_r, pre_c, pre_row_stride, pre_col_stride;
    CellInfo* pre_cell_info = preconditioner_->GetCell(
        i, i, &pre_r, &pre_c, &pre_row_stride, &pre_col_stride);
    CHECK(pre_cell_info != nullptr);
    MatrixRef pre_m(pre_cell_info->values, pre_row_stride, pre_col_stride);

    pre_m.block(pre_r, pre_c, block_size, block_size) =
        sc_m.block(sc_r, sc_c, block_size, block_size);
  }]=])
  set(_ceres_precond_replacement [=[  // Extract block diagonal from the Schur complement to construct the
  // schur_jacobi preconditioner. (GEOSUN_PARALLEL_SCHUR_JACOBI_COPY)
  ParallelFor(
      options().context,
      0,
      static_cast<int>(blocks_.size()),
      options().num_threads,
      [&](int i) {
        const int block_size = blocks_[i].size;

        int sc_r, sc_c, sc_row_stride, sc_col_stride;
        CellInfo* sc_cell_info =
            sc->GetCell(i, i, &sc_r, &sc_c, &sc_row_stride, &sc_col_stride);
        CHECK(sc_cell_info != nullptr);
        MatrixRef sc_m(sc_cell_info->values, sc_row_stride, sc_col_stride);

        int pre_r, pre_c, pre_row_stride, pre_col_stride;
        CellInfo* pre_cell_info = preconditioner_->GetCell(
            i, i, &pre_r, &pre_c, &pre_row_stride, &pre_col_stride);
        CHECK(pre_cell_info != nullptr);
        MatrixRef pre_m(pre_cell_info->values, pre_row_stride, pre_col_stride);

        pre_m.block(pre_r, pre_c, block_size, block_size) =
            sc_m.block(sc_r, sc_c, block_size, block_size);
      });]=])
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_precond_target}" _ceres_precond_match)
  if(_ceres_precond_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply parallel Schur-Jacobi copy patch: source changed")
  endif()
  string(REPLACE "${_ceres_precond_target}" "${_ceres_precond_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")
  set(_ceres_cc_precond_dirty TRUE)
endif()
if(_ceres_cc_precond_dirty)
  file(WRITE "${_ceres_schur_cc}" "${_ceres_schur_cc_src}")
endif()

# Patch 4: Accelerate SchurEliminator::Eliminate in schur_eliminator_impl.h (ABI-preserving)
set(_ceres_elim_impl "${ceres_SOURCE_DIR}/internal/ceres/schur_eliminator_impl.h")
file(READ "${_ceres_elim_impl}" _ceres_elim_src)
set(_ceres_elim_dirty FALSE)
set(_ceres_elim_marker "GEOSUN_FAST_SCHUR_ELIMINATE")
string(FIND "${_ceres_elim_src}" "${_ceres_elim_marker}" _ceres_elim_patched)
if(_ceres_elim_patched EQUAL -1)
  set(_ceres_elim_inc_target "#include \"ceres/block_random_access_matrix.h\"")
  set(_ceres_elim_inc_replacement "#include <array>
#include <utility>
#include <vector>
#include \"ceres/block_random_access_matrix.h\"
#include \"ceres/block_random_access_sparse_matrix.h\"")
  string(FIND "${_ceres_elim_src}" "${_ceres_elim_inc_target}" _ceres_elim_inc_match)
  if(_ceres_elim_inc_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply SchurEliminator include patch: source changed")
  endif()
  string(REPLACE "${_ceres_elim_inc_target}" "${_ceres_elim_inc_replacement}"
    _ceres_elim_src "${_ceres_elim_src}")

  set(_ceres_elim_body_target [=[  ParallelFor(
      context_,
      0,
      int(chunks_.size()),
      num_threads_,
      [&](int thread_id, int i) {
        double* buffer = buffer_.get() + thread_id * buffer_size_;
        const Chunk& chunk = chunks_[i];
        const int e_block_id = bs->rows[chunk.start].cells.front().block_id;
        const int e_block_size = bs->cols[e_block_id].size;

        VectorRef(buffer, buffer_size_).setZero();

        typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix ete(e_block_size,
                                                                  e_block_size);

        if (D != nullptr) {
          const typename EigenTypes<kEBlockSize>::ConstVectorRef diag(
              D + bs->cols[e_block_id].position, e_block_size);
          ete = diag.array().square().matrix().asDiagonal();
        } else {
          ete.setZero();
        }

        FixedArray<double, 8> g(e_block_size);
        typename EigenTypes<kEBlockSize>::VectorRef gref(g.data(),
                                                         e_block_size);
        gref.setZero();

        // We are going to be computing
        //
        //   S += F'F - F'E(E'E)^{-1}E'F
        //
        // for each Chunk. The computation is broken down into a number of
        // function calls as below.

        // Compute the outer product of the e_blocks with themselves (ete
        // = E'E). Compute the product of the e_blocks with the
        // corresponding f_blocks (buffer = E'F), the gradient of the terms
        // in this chunk (g) and add the outer product of the f_blocks to
        // Schur complement (S += F'F).
        ChunkDiagonalBlockAndGradient(
            chunk, A, b, chunk.start, &ete, g.data(), buffer, lhs);

        // Normally one wouldn't compute the inverse explicitly, but
        // e_block_size will typically be a small number like 3, in
        // which case its much faster to compute the inverse once and
        // use it to multiply other matrices/vectors instead of doing a
        // Solve call over and over again.
        typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix inverse_ete =
            InvertPSDMatrix<kEBlockSize>(assume_full_rank_ete_, ete);

        // For the current chunk compute and update the rhs of the reduced
        // linear system.
        //
        //   rhs = F'b - F'E(E'E)^(-1) E'b

        if (rhs) {
          FixedArray<double, 8> inverse_ete_g(e_block_size);
          MatrixVectorMultiply<kEBlockSize, kEBlockSize, 0>(
              inverse_ete.data(),
              e_block_size,
              e_block_size,
              g.data(),
              inverse_ete_g.data());
          UpdateRhs(chunk, A, b, chunk.start, inverse_ete_g.data(), rhs);
        }

        // S -= F'E(E'E)^{-1}E'F
        ChunkOuterProduct(
            thread_id, bs, inverse_ete, buffer, chunk.buffer_layout, lhs);
      });]=])

  set(_ceres_elim_helper_prefix [=[namespace ceres::internal {
namespace schur_fast_detail {
// GEOSUN_FAST_SCHUR_ELIMINATE
struct FastCellEntry {
  int col;
  CellInfo* cell;
};

struct HotCellDesc {
  CellInfo* cell = nullptr;
  int r = 0;
  int c = 0;
  int row_stride = 0;
  int col_stride = 0;
  size_t tls_offset = 0;
};

struct FastEliminateCtx {
  static constexpr int kMaxHot = 8;
  int num_eliminate_blocks = 0;
  int num_threads = 1;
  const std::vector<int>* lhs_row_layout = nullptr;
  const std::vector<std::mutex*>* rhs_locks = nullptr;
  BlockRandomAccessMatrix* lhs = nullptr;

  bool use_flat_csr = false;
  std::vector<int> f_sizes;
  std::vector<int> row_offsets;
  std::vector<FastCellEntry> entries;

  int num_hot = 0;
  std::vector<int> hot_map;
  std::array<int, kMaxHot> hot_blocks{};
  std::array<int, kMaxHot> hot_sizes{};
  std::array<size_t, kMaxHot> hot_rhs_off{};
  size_t hot_rhs_stride = 0;
  std::vector<double> hot_rhs_tls;
  std::array<HotCellDesc, kMaxHot * kMaxHot> hot_cells{};
  size_t hot_lhs_stride = 0;
  std::vector<double> hot_lhs_tls;

  CellInfo* LookupCell(int b1, int b2, int* r, int* c, int* rs, int* cs) const {
    if (use_flat_csr) {
      const int begin = row_offsets[b1];
      const int end = row_offsets[b1 + 1];
      const int count = end - begin;
      const FastCellEntry* ptr = entries.data() + begin;
      CellInfo* found = nullptr;
      if (count <= 16) {
        for (int k = 0; k < count; ++k) {
          if (ptr[k].col == b2) {
            found = ptr[k].cell;
            break;
          }
        }
      } else {
        int lo = 0;
        int hi = count;
        while (lo < hi) {
          const int mid = lo + (hi - lo) / 2;
          if (ptr[mid].col < b2) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        if (lo < count && ptr[lo].col == b2) {
          found = ptr[lo].cell;
        }
      }
      if (found != nullptr) {
        *r = 0;
        *c = 0;
        *rs = f_sizes[b1];
        *cs = f_sizes[b2];
      }
      return found;
    }
    return lhs->GetCell(b1, b2, r, c, rs, cs);
  }
};

template <typename Fn>
inline void AccumulateLhsBlock(FastEliminateCtx& ctx,
                               int thread_id,
                               int block1,
                               int block2,
                               int block1_size,
                               int block2_size,
                               Fn&& fn) {
  if (ctx.num_hot > 0) {
    const int hi = ctx.hot_map[block1];
    if (hi >= 0) {
      const int hj = ctx.hot_map[block2];
      if (hj >= 0) {
        DCHECK_LE(hi, hj);
        const HotCellDesc& desc = ctx.hot_cells[hi * FastEliminateCtx::kMaxHot + hj];
        if (desc.cell != nullptr) {
          double* tls_ptr = ctx.hot_lhs_tls.data() +
                            static_cast<size_t>(thread_id) * ctx.hot_lhs_stride +
                            desc.tls_offset;
          fn(tls_ptr, 0, 0, block1_size, block2_size);
        }
        return;
      }
    }
  }
  int r, c, row_stride, col_stride;
  CellInfo* cell_info = ctx.LookupCell(block1, block2, &r, &c, &row_stride, &col_stride);
  if (cell_info != nullptr) {
    auto lock = MakeConditionalLock(ctx.num_threads, cell_info->m);
    fn(cell_info->values, r, c, row_stride, col_stride);
  }
}

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>
inline void EBlockRowOuterProductFast(FastEliminateCtx& ctx,
                                      int thread_id,
                                      const BlockSparseMatrixData& A,
                                      int row_block_index) {
  const CompressedRowBlockStructure* bs = A.block_structure();
  const double* values = A.values();
  const CompressedRow& row = bs->rows[row_block_index];
  for (int i = 1; i < static_cast<int>(row.cells.size()); ++i) {
    const int block1 = row.cells[i].block_id - ctx.num_eliminate_blocks;
    DCHECK_GE(block1, 0);
    const int block1_size = bs->cols[row.cells[i].block_id].size;
    AccumulateLhsBlock(ctx, thread_id, block1, block1, block1_size, block1_size,
                       [&](double* dst, int r, int c, int rs, int cs) {
                         MatrixTransposeMatrixMultiply
                             <kRowBlockSize, kFBlockSize, kRowBlockSize, kFBlockSize, 1>(
                                 values + row.cells[i].position, row.block.size, block1_size,
                                 values + row.cells[i].position, row.block.size, block1_size,
                                 dst, r, c, rs, cs);
                       });
    for (int j = i + 1; j < static_cast<int>(row.cells.size()); ++j) {
      const int block2 = row.cells[j].block_id - ctx.num_eliminate_blocks;
      DCHECK_GE(block2, 0);
      DCHECK_LT(block1, block2);
      const int block2_size = bs->cols[row.cells[j].block_id].size;
      AccumulateLhsBlock(ctx, thread_id, block1, block2, block1_size, block2_size,
                         [&](double* dst, int r, int c, int rs, int cs) {
                           MatrixTransposeMatrixMultiply
                               <kRowBlockSize, kFBlockSize, kRowBlockSize, kFBlockSize, 1>(
                                   values + row.cells[i].position, row.block.size, block1_size,
                                   values + row.cells[j].position, row.block.size, block2_size,
                                   dst, r, c, rs, cs);
                         });
    }
  }
}

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>
inline void ChunkDiagonalBlockAndGradientFast(
    FastEliminateCtx& ctx,
    int thread_id,
    int chunk_start,
    int chunk_size,
    const std::map<int, int>& buffer_layout,
    const BlockSparseMatrixData& A,
    const double* b,
    typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix* ete,
    double* g,
    double* buffer) {
  const CompressedRowBlockStructure* bs = A.block_structure();
  const double* values = A.values();
  int b_pos = bs->rows[chunk_start].block.position;
  const int e_block_size = ete->rows();
  for (int j = 0; j < chunk_size; ++j) {
    const CompressedRow& row = bs->rows[chunk_start + j];
    if (row.cells.size() > 1) {
      EBlockRowOuterProductFast<kRowBlockSize, kEBlockSize, kFBlockSize>(
          ctx, thread_id, A, chunk_start + j);
    }
    const Cell& e_cell = row.cells.front();
    MatrixTransposeMatrixMultiply
        <kRowBlockSize, kEBlockSize, kRowBlockSize, kEBlockSize, 1>(
            values + e_cell.position, row.block.size, e_block_size,
            values + e_cell.position, row.block.size, e_block_size,
            ete->data(), 0, 0, e_block_size, e_block_size);
    if (b) {
      MatrixTransposeVectorMultiply<kRowBlockSize, kEBlockSize, 1>(
          values + e_cell.position, row.block.size, e_block_size,
          b + b_pos, g);
    }
    for (int c = 1; c < static_cast<int>(row.cells.size()); ++c) {
      const int f_block_id = row.cells[c].block_id;
      const int f_block_size = bs->cols[f_block_id].size;
      double* buffer_ptr = buffer + FindOrDie(buffer_layout, f_block_id);
      MatrixTransposeMatrixMultiply
          <kRowBlockSize, kEBlockSize, kRowBlockSize, kFBlockSize, 1>(
              values + e_cell.position, row.block.size, e_block_size,
              values + row.cells[c].position, row.block.size, f_block_size,
              buffer_ptr, 0, 0, e_block_size, f_block_size);
    }
    b_pos += row.block.size;
  }
}

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>
inline void UpdateRhsFast(FastEliminateCtx& ctx,
                          int thread_id,
                          int chunk_start,
                          int chunk_size,
                          const BlockSparseMatrixData& A,
                          const double* b,
                          const double* inverse_ete_g,
                          double* rhs) {
  const CompressedRowBlockStructure* bs = A.block_structure();
  const double* values = A.values();
  const int e_block_id = bs->rows[chunk_start].cells.front().block_id;
  const int e_block_size = bs->cols[e_block_id].size;
  int b_pos = bs->rows[chunk_start].block.position;
  for (int j = 0; j < chunk_size; ++j) {
    const CompressedRow& row = bs->rows[chunk_start + j];
    const Cell& e_cell = row.cells.front();
    typename EigenTypes<kRowBlockSize>::Vector sj =
        typename EigenTypes<kRowBlockSize>::ConstVectorRef(b + b_pos, row.block.size);
    MatrixVectorMultiply<kRowBlockSize, kEBlockSize, -1>(
        values + e_cell.position, row.block.size, e_block_size, inverse_ete_g, sj.data());
    for (int c = 1; c < static_cast<int>(row.cells.size()); ++c) {
      const int block_id = row.cells[c].block_id;
      const int block_size = bs->cols[block_id].size;
      const int block = block_id - ctx.num_eliminate_blocks;
      const int hi = ctx.num_hot > 0 ? ctx.hot_map[block] : -1;
      if (hi >= 0) {
        double* dst = ctx.hot_rhs_tls.data() +
                      static_cast<size_t>(thread_id) * ctx.hot_rhs_stride +
                      ctx.hot_rhs_off[hi];
        MatrixTransposeVectorMultiply<kRowBlockSize, kFBlockSize, 1>(
            values + row.cells[c].position, row.block.size, block_size, sj.data(), dst);
      } else {
        auto lock = MakeConditionalLock(ctx.num_threads, *(*ctx.rhs_locks)[block]);
        MatrixTransposeVectorMultiply<kRowBlockSize, kFBlockSize, 1>(
            values + row.cells[c].position, row.block.size, block_size, sj.data(),
            rhs + (*ctx.lhs_row_layout)[block]);
      }
    }
    b_pos += row.block.size;
  }
}

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>
inline void ChunkOuterProductFast(
    FastEliminateCtx& ctx,
    int thread_id,
    const CompressedRowBlockStructure* bs,
    const typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix& inverse_ete,
    const double* buffer,
    const std::map<int, int>& buffer_layout,
    double* b1_transpose_inverse_ete) {
  const int e_block_size = inverse_ete.rows();
  for (auto it1 = buffer_layout.begin(); it1 != buffer_layout.end(); ++it1) {
    const int block1 = it1->first - ctx.num_eliminate_blocks;
    const int block1_size = bs->cols[it1->first].size;
    MatrixTransposeMatrixMultiply
        <kEBlockSize, kFBlockSize, kEBlockSize, kEBlockSize, 0>(
            buffer + it1->second, e_block_size, block1_size,
            inverse_ete.data(), e_block_size, e_block_size,
            b1_transpose_inverse_ete, 0, 0, block1_size, e_block_size);
    for (auto it2 = it1; it2 != buffer_layout.end(); ++it2) {
      const int block2 = it2->first - ctx.num_eliminate_blocks;
      const int block2_size = bs->cols[it2->first].size;
      AccumulateLhsBlock(ctx, thread_id, block1, block2, block1_size, block2_size,
                         [&](double* dst, int r, int c, int rs, int cs) {
                           MatrixMatrixMultiply
                               <kFBlockSize, kEBlockSize, kEBlockSize, kFBlockSize, -1>(
                                   b1_transpose_inverse_ete, block1_size, e_block_size,
                                   buffer + it2->second, e_block_size, block2_size,
                                   dst, r, c, rs, cs);
                         });
    }
  }
}
}  // namespace schur_fast_detail

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>]=])

  set(_ceres_elim_ns_target "namespace ceres::internal {

template <int kRowBlockSize, int kEBlockSize, int kFBlockSize>")
  string(FIND "${_ceres_elim_src}" "${_ceres_elim_ns_target}" _ceres_elim_ns_match)
  if(_ceres_elim_ns_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply SchurEliminator namespace patch: source changed")
  endif()
  string(REPLACE "${_ceres_elim_ns_target}" "${_ceres_elim_helper_prefix}"
    _ceres_elim_src "${_ceres_elim_src}")

  set(_ceres_elim_body_replacement [=[  schur_fast_detail::FastEliminateCtx fast_ctx;
  fast_ctx.num_eliminate_blocks = num_eliminate_blocks_;
  fast_ctx.num_threads = num_threads_;
  fast_ctx.lhs_row_layout = &lhs_row_layout_;
  fast_ctx.rhs_locks = &rhs_locks_;
  fast_ctx.lhs = lhs;
  const int num_f_blocks = num_col_blocks - num_eliminate_blocks_;
  if (auto* brasm = dynamic_cast<BlockRandomAccessSparseMatrix*>(lhs)) {
    if (chunks_.size() >= 1024 && num_f_blocks > 0) {
      const BlockSparseMatrix* bsm = brasm->matrix();
      const CompressedRowBlockStructure* lhs_bs = bsm->block_structure();
      if (lhs_bs && static_cast<int>(lhs_bs->rows.size()) == num_f_blocks) {
        fast_ctx.f_sizes.resize(num_f_blocks);
        fast_ctx.row_offsets.resize(num_f_blocks + 1);
        int total_cells = 0;
        for (int rb = 0; rb < num_f_blocks; ++rb) {
          fast_ctx.f_sizes[rb] = bs->cols[num_eliminate_blocks_ + rb].size;
          fast_ctx.row_offsets[rb] = total_cells;
          total_cells += static_cast<int>(lhs_bs->rows[rb].cells.size());
        }
        fast_ctx.row_offsets[num_f_blocks] = total_cells;
        fast_ctx.entries.resize(total_cells);
        for (int rb = 0; rb < num_f_blocks; ++rb) {
          int dst = fast_ctx.row_offsets[rb];
          for (const auto& cell : lhs_bs->rows[rb].cells) {
            int r_unused, c_unused, rs_unused, cs_unused;
            CellInfo* ci = brasm->GetCell(
                rb, cell.block_id, &r_unused, &c_unused, &rs_unused, &cs_unused);
            fast_ctx.entries[dst++] = {cell.block_id, ci};
          }
        }
        fast_ctx.use_flat_csr = true;
      }
    }
  }
  if (num_threads_ > 1 && chunks_.size() >= 1024 && num_f_blocks > 0 && lhs->num_rows() > 0) {
    const size_t n_chunks = chunks_.size();
    const size_t step = std::max<size_t>(1, n_chunks / 4096);
    std::vector<int> counts(num_f_blocks, 0);
    int sampled = 0;
    for (size_t ci = 0; ci < n_chunks; ci += step) {
      ++sampled;
      for (const auto& kv : chunks_[ci].buffer_layout) {
        const int fb = kv.first - num_eliminate_blocks_;
        if (fb >= 0 && fb < num_f_blocks) {
          ++counts[fb];
        }
      }
    }
    const int min_hits = std::max(2, sampled / 20);
    std::vector<std::pair<int, int>> candidates;
    for (int fb = 0; fb < num_f_blocks; ++fb) {
      if (counts[fb] >= min_hits) {
        candidates.emplace_back(counts[fb], fb);
      }
    }
    if (!candidates.empty()) {
      std::sort(candidates.begin(), candidates.end(),
                [](const auto& a, const auto& b) {
                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
      const int H = std::min<int>(schur_fast_detail::FastEliminateCtx::kMaxHot,
                                  static_cast<int>(candidates.size()));
      std::vector<int> picked;
      picked.reserve(H);
      for (int k = 0; k < H; ++k) {
        picked.push_back(candidates[k].second);
      }
      std::sort(picked.begin(), picked.end());
      fast_ctx.num_hot = H;
      fast_ctx.hot_map.assign(num_f_blocks, -1);
      size_t rhs_off = 0;
      for (int k = 0; k < H; ++k) {
        const int fb = picked[k];
        fast_ctx.hot_blocks[k] = fb;
        fast_ctx.hot_sizes[k] = bs->cols[num_eliminate_blocks_ + fb].size;
        fast_ctx.hot_map[fb] = k;
        fast_ctx.hot_rhs_off[k] = rhs_off;
        rhs_off += static_cast<size_t>(fast_ctx.hot_sizes[k]);
      }
      fast_ctx.hot_rhs_stride = rhs_off;
      if (rhs && fast_ctx.hot_rhs_stride > 0) {
        fast_ctx.hot_rhs_tls.assign(
            static_cast<size_t>(num_threads_) * fast_ctx.hot_rhs_stride, 0.0);
      }
      size_t lhs_off = 0;
      for (int i = 0; i < H; ++i) {
        for (int j = i; j < H; ++j) {
          schur_fast_detail::HotCellDesc desc;
          desc.cell = fast_ctx.LookupCell(fast_ctx.hot_blocks[i], fast_ctx.hot_blocks[j],
                                          &desc.r, &desc.c, &desc.row_stride, &desc.col_stride);
          if (desc.cell != nullptr) {
            desc.tls_offset = lhs_off;
            lhs_off += static_cast<size_t>(fast_ctx.hot_sizes[i]) *
                       static_cast<size_t>(fast_ctx.hot_sizes[j]);
          }
          fast_ctx.hot_cells[i * schur_fast_detail::FastEliminateCtx::kMaxHot + j] = desc;
        }
      }
      fast_ctx.hot_lhs_stride = lhs_off;
      if (fast_ctx.hot_lhs_stride > 0) {
        fast_ctx.hot_lhs_tls.assign(
            static_cast<size_t>(num_threads_) * fast_ctx.hot_lhs_stride, 0.0);
      }
    }
  }

  ParallelFor(
      context_,
      0,
      int(chunks_.size()),
      num_threads_,
      [&](int thread_id, int i) {
        double* buffer = buffer_.get() + thread_id * buffer_size_;
        const Chunk& chunk = chunks_[i];
        const int e_block_id = bs->rows[chunk.start].cells.front().block_id;
        const int e_block_size = bs->cols[e_block_id].size;

        int chunk_buf_size = 0;
        for (const auto& kv : chunk.buffer_layout) {
          const int end = kv.second + e_block_size * bs->cols[kv.first].size;
          if (end > chunk_buf_size) {
            chunk_buf_size = end;
          }
        }
        if (chunk_buf_size > 0) {
          VectorRef(buffer, chunk_buf_size).setZero();
        }

        typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix ete(e_block_size,
                                                                  e_block_size);

        if (D != nullptr) {
          const typename EigenTypes<kEBlockSize>::ConstVectorRef diag(
              D + bs->cols[e_block_id].position, e_block_size);
          ete = diag.array().square().matrix().asDiagonal();
        } else {
          ete.setZero();
        }

        FixedArray<double, 8> g(e_block_size);
        typename EigenTypes<kEBlockSize>::VectorRef gref(g.data(),
                                                         e_block_size);
        gref.setZero();

        schur_fast_detail::ChunkDiagonalBlockAndGradientFast<
            kRowBlockSize, kEBlockSize, kFBlockSize>(
            fast_ctx, thread_id, chunk.start, chunk.size, chunk.buffer_layout,
            A, b, &ete, g.data(), buffer);

        typename EigenTypes<kEBlockSize, kEBlockSize>::Matrix inverse_ete =
            InvertPSDMatrix<kEBlockSize>(assume_full_rank_ete_, ete);

        if (rhs) {
          FixedArray<double, 8> inverse_ete_g(e_block_size);
          MatrixVectorMultiply<kEBlockSize, kEBlockSize, 0>(
              inverse_ete.data(),
              e_block_size,
              e_block_size,
              g.data(),
              inverse_ete_g.data());
          schur_fast_detail::UpdateRhsFast<kRowBlockSize, kEBlockSize, kFBlockSize>(
              fast_ctx, thread_id, chunk.start, chunk.size, A, b, inverse_ete_g.data(), rhs);
        }

        double* b1_transpose_inverse_ete =
            chunk_outer_product_buffer_.get() + thread_id * buffer_size_;
        schur_fast_detail::ChunkOuterProductFast<kRowBlockSize, kEBlockSize, kFBlockSize>(
            fast_ctx, thread_id, bs, inverse_ete, buffer, chunk.buffer_layout,
            b1_transpose_inverse_ete);
      });

  if (fast_ctx.num_hot > 0) {
    if (rhs && fast_ctx.hot_rhs_stride > 0) {
      for (int t = 0; t < num_threads_; ++t) {
        const double* t_rhs =
            fast_ctx.hot_rhs_tls.data() + static_cast<size_t>(t) * fast_ctx.hot_rhs_stride;
        for (int k = 0; k < fast_ctx.num_hot; ++k) {
          const int fb = fast_ctx.hot_blocks[k];
          const int sz = fast_ctx.hot_sizes[k];
          VectorRef(rhs + lhs_row_layout_[fb], sz) +=
              ConstVectorRef(t_rhs + fast_ctx.hot_rhs_off[k], sz);
        }
      }
    }
    if (fast_ctx.hot_lhs_stride > 0) {
      for (int i = 0; i < fast_ctx.num_hot; ++i) {
        for (int j = i; j < fast_ctx.num_hot; ++j) {
          const auto& desc =
              fast_ctx.hot_cells[i * schur_fast_detail::FastEliminateCtx::kMaxHot + j];
          if (desc.cell == nullptr) {
            continue;
          }
          MatrixRef dst(desc.cell->values, desc.row_stride, desc.col_stride);
          for (int t = 0; t < num_threads_; ++t) {
            const double* t_lhs = fast_ctx.hot_lhs_tls.data() +
                                  static_cast<size_t>(t) * fast_ctx.hot_lhs_stride +
                                  desc.tls_offset;
            dst.block(desc.r, desc.c, fast_ctx.hot_sizes[i], fast_ctx.hot_sizes[j]) +=
                ConstMatrixRef(t_lhs, fast_ctx.hot_sizes[i], fast_ctx.hot_sizes[j]);
          }
        }
      }
    }
  }
]=])

  string(FIND "${_ceres_elim_src}" "${_ceres_elim_body_target}" _ceres_elim_body_match)
  if(_ceres_elim_body_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply SchurEliminator Eliminate body patch: source changed")
  endif()
  string(REPLACE "${_ceres_elim_body_target}" "${_ceres_elim_body_replacement}"
    _ceres_elim_src "${_ceres_elim_src}")
  set(_ceres_elim_dirty TRUE)
endif()

if(_ceres_elim_dirty)
  file(WRITE "${_ceres_elim_impl}" "${_ceres_elim_src}")
endif()

# Patch 5: Strictly SPD Bordered Cluster-Jacobi preconditioner for explicit Schur CG (CPU + GPU)
file(READ "${_ceres_schur_cc}" _ceres_schur_cc_src)
set(_ceres_bcj_dirty FALSE)
set(_ceres_bcj_marker "GEOSUN_BORDERED_CLUSTER_PRECOND")
string(FIND "${_ceres_schur_cc_src}" "${_ceres_bcj_marker}" _ceres_bcj_patched)
if(_ceres_bcj_patched EQUAL -1)
  set(_ceres_bcj_inc_target "#include \"ceres/parallel_for.h\"")
  set(_ceres_bcj_inc_replacement "#include \"ceres/parallel_for.h\"
#include <cstring>
#include \"${CMAKE_SOURCE_DIR}/dependencies/ceres_explicit_schur_precond.hpp\"")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_bcj_inc_target}" _ceres_bcj_inc_match)
  if(_ceres_bcj_inc_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply Bordered Cluster-Jacobi include patch: source changed")
  endif()
  string(REPLACE "${_ceres_bcj_inc_target}" "${_ceres_bcj_inc_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_bcj_adapter_target "class BlockRandomAccessDiagonalMatrixAdapter final")
  set(_ceres_bcj_adapter_prefix "// GEOSUN_BORDERED_CLUSTER_PRECOND
class CpuBorderedClusterAdapter final
    : public ConjugateGradientsLinearOperator<Vector> {
 public:
  explicit CpuBorderedClusterAdapter(
      const geosun_ceres::BorderedClusterJacobiCore& pc)
      : pc_(pc) {}
  void RightMultiplyAndAccumulate(const Vector& x, Vector& y) final {
    pc_.ApplyCpu(x.data(), y.data());
  }
 private:
  const geosun_ceres::BorderedClusterJacobiCore& pc_;
};

#ifndef CERES_NO_CUDA
class CudaBorderedClusterAdapter final
    : public ConjugateGradientsLinearOperator<CudaVector> {
 public:
  CudaBorderedClusterAdapter(ContextImpl* ctx,
                             const CudaSparseMatrix& diag_inv,
                             const double* V_gpu,
                             double* tmp_g_gpu,
                             int num_rows,
                             int global_dim)
      : ctx_(ctx),
        diag_inv_(diag_inv),
        V_gpu_(V_gpu),
        tmp_g_gpu_(tmp_g_gpu),
        num_rows_(num_rows),
        global_dim_(global_dim) {}

  void RightMultiplyAndAccumulate(const CudaVector& x, CudaVector& y) final {
    diag_inv_.RightMultiplyAndAccumulate(x, &y);
    if (global_dim_ > 0) {
      const double one = 1.0;
      const double zero = 0.0;
      CHECK_EQ(cublasDgemv(ctx_->cublas_handle_,
                           CUBLAS_OP_T,
                           num_rows_,
                           global_dim_,
                           &one,
                           V_gpu_,
                           num_rows_,
                           x.data(),
                           1,
                           &zero,
                           tmp_g_gpu_,
                           1),
               CUBLAS_STATUS_SUCCESS);
      CHECK_EQ(cublasDgemv(ctx_->cublas_handle_,
                           CUBLAS_OP_N,
                           num_rows_,
                           global_dim_,
                           &one,
                           V_gpu_,
                           num_rows_,
                           tmp_g_gpu_,
                           1,
                           &one,
                           y.mutable_data(),
                           1),
               CUBLAS_STATUS_SUCCESS);
    }
  }

 private:
  ContextImpl* ctx_;
  const CudaSparseMatrix& diag_inv_;
  const double* V_gpu_;
  double* tmp_g_gpu_;
  int num_rows_;
  int global_dim_;
};
#endif

struct BorderedClusterCgState {
  bool structure_built = false;
  int cached_rows = 0;
  geosun_ceres::BorderedClusterJacobiCore bcj;
  std::unique_ptr<CompressedRowSparseMatrix> bcj_crs;
#ifndef CERES_NO_CUDA
  bool gpu_enabled = false;
  std::unique_ptr<CudaSparseMatrix> gpu_bcj_diag;
  std::unique_ptr<CudaBuffer<double>> gpu_bcj_V;
  std::unique_ptr<CudaBuffer<double>> gpu_bcj_tmp_g;
#endif
};

struct BorderedClusterCgRegistry {
  std::mutex mu;
  std::unordered_map<const SparseSchurComplementSolver*,
                     std::unique_ptr<BorderedClusterCgState>> map;

  BorderedClusterCgState& Get(const SparseSchurComplementSolver* key) {
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = map[key];
    if (!slot) {
      slot = std::make_unique<BorderedClusterCgState>();
    }
    return *slot;
  }

  void Erase(const SparseSchurComplementSolver* key) {
    std::lock_guard<std::mutex> lock(mu);
    map.erase(key);
  }
};

BorderedClusterCgRegistry& GetBorderedClusterCgRegistry() {
  static auto* registry = new BorderedClusterCgRegistry();
  return *registry;
}

class BlockRandomAccessDiagonalMatrixAdapter final")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_bcj_adapter_target}" _ceres_bcj_adapter_match)
  if(_ceres_bcj_adapter_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply Bordered Cluster-Jacobi adapter patch: source changed")
  endif()
  string(REPLACE "${_ceres_bcj_adapter_target}" "${_ceres_bcj_adapter_prefix}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_bcj_dtor_target "#ifndef CERES_NO_CUDA
  GetCudaExplicitCgRegistry().Erase(this);
#endif")
  set(_ceres_bcj_dtor_replacement "#ifndef CERES_NO_CUDA
  GetCudaExplicitCgRegistry().Erase(this);
#endif
  GetBorderedClusterCgRegistry().Erase(this);")
  string(FIND "${_ceres_schur_cc_src}" "${_ceres_bcj_dtor_target}" _ceres_bcj_dtor_match)
  if(_ceres_bcj_dtor_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply Bordered Cluster-Jacobi dtor patch: source changed")
  endif()
  string(REPLACE "${_ceres_bcj_dtor_target}" "${_ceres_bcj_dtor_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")

  set(_ceres_bcj_solve_target [=[  if (preconditioner_ == nullptr) {
    preconditioner_ = std::make_unique<BlockRandomAccessDiagonalMatrix>(
        blocks_, options().context, options().num_threads);
  }

  auto* sc = down_cast<BlockRandomAccessSparseMatrix*>(mutable_lhs());

  // Extract block diagonal from the Schur complement to construct the
  // schur_jacobi preconditioner. (GEOSUN_PARALLEL_SCHUR_JACOBI_COPY)
  ParallelFor(
      options().context,
      0,
      static_cast<int>(blocks_.size()),
      options().num_threads,
      [&](int i) {
        const int block_size = blocks_[i].size;

        int sc_r, sc_c, sc_row_stride, sc_col_stride;
        CellInfo* sc_cell_info =
            sc->GetCell(i, i, &sc_r, &sc_c, &sc_row_stride, &sc_col_stride);
        CHECK(sc_cell_info != nullptr);
        MatrixRef sc_m(sc_cell_info->values, sc_row_stride, sc_col_stride);

        int pre_r, pre_c, pre_row_stride, pre_col_stride;
        CellInfo* pre_cell_info = preconditioner_->GetCell(
            i, i, &pre_r, &pre_c, &pre_row_stride, &pre_col_stride);
        CHECK(pre_cell_info != nullptr);
        MatrixRef pre_m(pre_cell_info->values, pre_row_stride, pre_col_stride);

        pre_m.block(pre_r, pre_c, block_size, block_size) =
            sc_m.block(sc_r, sc_c, block_size, block_size);
      });
  preconditioner_->Invert();

  VectorRef(solution, num_rows).setZero();

#ifndef CERES_NO_CUDA
  if (num_rows >= 512) {
    auto& st = GetCudaExplicitCgRegistry().Get(this);
    if (!st.attempted) {
      st.attempted = true;
      std::string cuda_error;
      if (options().context && options().context->InitCuda(&cuda_error)) {
        const BlockSparseMatrix* bsm = sc->matrix();
        const auto* bs = bsm->block_structure();
        const int num_blocks = static_cast<int>(blocks_.size());
        std::vector<int> row_counts(num_rows, 0);
        int64_t total_nnz = 0;
        for (int rb = 0; rb < num_blocks; ++rb) {
          const auto& row_block = bs->rows[rb];
          const int r_sz = row_block.block.size;
          const int r_pos = row_block.block.position;
          for (const auto& c : row_block.cells) {
            const int cb = c.block_id;
            const int c_sz = blocks_[cb].size;
            const int c_pos = blocks_[cb].position;
            for (int r = 0; r < r_sz; ++r) {
              row_counts[r_pos + r] += c_sz;
            }
            total_nnz += int64_t(r_sz) * int64_t(c_sz);
            if (cb != rb) {
              for (int k = 0; k < c_sz; ++k) {
                row_counts[c_pos + k] += r_sz;
              }
              total_nnz += int64_t(r_sz) * int64_t(c_sz);
            }
          }
        }
        // Conservative VRAM guard: CSR cols (4B) + vals (8B) + cuSPARSE SpMV non-transpose/
        // transpose workspace (up to ~16B/nnz) for both LHS and preconditioner + 384 MiB margin.
        const size_t approx_vram =
            size_t(total_nnz) * 32 +
            size_t(preconditioner_->matrix()->num_nonzeros()) * 32 +
            size_t(num_rows) * 128 + (size_t(384) << 20);
        if (total_nnz > 0 && total_nnz <= std::numeric_limits<int>::max() &&
            options().context->GpuMemoryAvailable() >= approx_vram) {
          st.full_crs = std::make_unique<CompressedRowSparseMatrix>(
              num_rows, num_rows, static_cast<int>(total_nnz));
          int* crs_rows = st.full_crs->mutable_rows();
          int* crs_cols = st.full_crs->mutable_cols();
          crs_rows[0] = 0;
          for (int i = 0; i < num_rows; ++i) {
            crs_rows[i + 1] = crs_rows[i] + row_counts[i];
          }
          std::vector<int> write_pos(crs_rows, crs_rows + num_rows);
          st.src_offsets.resize(static_cast<size_t>(total_nnz));
          for (int rb = 0; rb < num_blocks; ++rb) {
            const auto& row_block = bs->rows[rb];
            const int r_sz = row_block.block.size;
            const int r_pos = row_block.block.position;
            for (const auto& c : row_block.cells) {
              const int cb = c.block_id;
              const int c_sz = blocks_[cb].size;
              const int c_pos = blocks_[cb].position;
              for (int r = 0; r < r_sz; ++r) {
                int dst = write_pos[r_pos + r];
                for (int k = 0; k < c_sz; ++k) {
                  crs_cols[dst] = c_pos + k;
                  st.src_offsets[dst] = c.position + r * c_sz + k;
                  ++dst;
                }
                write_pos[r_pos + r] = dst;
              }
              if (cb != rb) {
                for (int k = 0; k < c_sz; ++k) {
                  int dst = write_pos[c_pos + k];
                  for (int r = 0; r < r_sz; ++r) {
                    crs_cols[dst] = r_pos + r;
                    st.src_offsets[dst] = c.position + r * c_sz + k;
                    ++dst;
                  }
                  write_pos[c_pos + k] = dst;
                }
              }
            }
          }
          const double* bsm_vals = bsm->values();
          double* crs_vals = st.full_crs->mutable_values();
          const int nnz_int = static_cast<int>(total_nnz);
          ParallelFor(options().context, 0, nnz_int, options().num_threads,
                      [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
          st.gpu_lhs = std::make_unique<CudaSparseMatrix>(options().context, *st.full_crs);
          st.gpu_precond = std::make_unique<CudaSparseMatrix>(
              options().context, *preconditioner_->matrix());
          st.gpu_rhs = std::make_unique<CudaVector>(options().context, num_rows);
          st.gpu_sol = std::make_unique<CudaVector>(options().context, num_rows);
          for (int i = 0; i < 4; ++i) {
            st.gpu_scratch[i] = new CudaVector(options().context, num_rows);
          }
          st.cached_rows = num_rows;
          st.enabled = true;
        }
      }
    } else if (st.enabled && st.cached_rows == num_rows) {
      const double* bsm_vals = sc->matrix()->values();
      double* crs_vals = st.full_crs->mutable_values();
      const int nnz_int = st.full_crs->num_nonzeros();
      ParallelFor(options().context, 0, nnz_int, options().num_threads,
                  [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
      st.gpu_lhs->CopyValuesFromCpu(*st.full_crs);
      st.gpu_precond->CopyValuesFromCpu(*preconditioner_->matrix());
    }
    if (st.enabled && st.cached_rows == num_rows) {
      ConjugateGradientsSolverOptions cg_options;
      cg_options.min_num_iterations = options().min_num_iterations;
      cg_options.max_num_iterations = options().max_num_iterations;
      cg_options.residual_reset_period = options().residual_reset_period;
      cg_options.q_tolerance = per_solve_options.q_tolerance;
      cg_options.r_tolerance = per_solve_options.r_tolerance;
      st.gpu_rhs->CopyFromCpu(rhs());
      st.gpu_sol->SetZero();
      CudaExplicitSparseAdapter gpu_lhs(*st.gpu_lhs);
      CudaExplicitSparseAdapter gpu_precond(*st.gpu_precond);
      auto summary = ConjugateGradientsSolver<CudaVector>(
          cg_options, gpu_lhs, *st.gpu_rhs, gpu_precond, st.gpu_scratch, *st.gpu_sol);
      st.gpu_sol->CopyTo(solution);
      return summary;
    }
  }
#endif

  auto lhs = std::make_unique<BlockRandomAccessSparseMatrixAdapter>(*sc);
  auto preconditioner =
      std::make_unique<BlockRandomAccessDiagonalMatrixAdapter>(
          *preconditioner_);]=])

  set(_ceres_bcj_solve_replacement [=[  auto* sc = down_cast<BlockRandomAccessSparseMatrix*>(mutable_lhs());
  const bool use_bcj = (num_rows >= 128 && blocks_.size() >= 8);
  BorderedClusterCgState* bcj_st = nullptr;
  if (use_bcj) {
    bcj_st = &GetBorderedClusterCgRegistry().Get(this);
    const BlockSparseMatrix* bsm = sc->matrix();
    const auto* bs = bsm->block_structure();
    const int num_blocks = static_cast<int>(blocks_.size());
    if (!bcj_st->structure_built || bcj_st->cached_rows != num_rows) {
      std::vector<int> blk_sizes(num_blocks), blk_pos(num_blocks);
      std::vector<double> diag_norm(num_blocks, 0.0);
      for (int rb = 0; rb < num_blocks; ++rb) {
        blk_sizes[rb] = blocks_[rb].size;
        blk_pos[rb] = blocks_[rb].position;
        int r, c, rs, cs;
        CellInfo* ci = sc->GetCell(rb, rb, &r, &c, &rs, &cs);
        if (ci) {
          ConstMatrixRef m(ci->values, rs, cs);
          diag_norm[rb] = m.block(r, c, blk_sizes[rb], blk_sizes[rb]).norm();
        }
      }
      std::vector<std::tuple<int, int, double>> edges;
      edges.reserve(static_cast<size_t>(num_blocks) * 8);
      for (int rb = 0; rb < num_blocks; ++rb) {
        for (const auto& cell : bs->rows[rb].cells) {
          const int cb = cell.block_id;
          if (cb <= rb)
            continue;
          int r, c, rs, cs;
          CellInfo* ci = sc->GetCell(rb, cb, &r, &c, &rs, &cs);
          if (!ci)
            continue;
          ConstMatrixRef m(ci->values, rs, cs);
          const double nrm = m.block(r, c, blk_sizes[rb], blk_sizes[cb]).norm();
          const double denom = std::sqrt(std::max(diag_norm[rb] * diag_norm[cb], 1e-24));
          edges.emplace_back(rb, cb, nrm / denom);
        }
      }
      bcj_st->bcj.BuildStructureFromEdges(blk_sizes, blk_pos, edges, 192, 48);
      bcj_st->bcj_crs = std::make_unique<CompressedRowSparseMatrix>(
          num_rows, num_rows, std::max(1, bcj_st->bcj.CsrNnz()));
      std::memcpy(bcj_st->bcj_crs->mutable_rows(), bcj_st->bcj.CsrRows().data(),
                  sizeof(int) * static_cast<size_t>(num_rows + 1));
      if (bcj_st->bcj.CsrNnz() > 0) {
        std::memcpy(bcj_st->bcj_crs->mutable_cols(), bcj_st->bcj.CsrCols().data(),
                    sizeof(int) * static_cast<size_t>(bcj_st->bcj.CsrNnz()));
      }
      bcj_st->cached_rows = num_rows;
      bcj_st->structure_built = true;
    }
    auto fetch_upper = [&](int rb, int cb, Eigen::Block<Eigen::MatrixXd> dst) -> bool {
      int r, c, rs, cs;
      CellInfo* ci = sc->GetCell(rb, cb, &r, &c, &rs, &cs);
      if (!ci)
        return false;
      ConstMatrixRef m(ci->values, rs, cs);
      dst = m.block(r, c, blocks_[rb].size, blocks_[cb].size);
      return true;
    };
    auto parallel_runner = [&](int count, auto&& fn) {
      ParallelFor(options().context, 0, count, options().num_threads, fn);
    };
    bcj_st->bcj.UpdateValuesFromCallback(fetch_upper, parallel_runner);
    if (bcj_st->bcj.CsrNnz() > 0) {
      std::memcpy(bcj_st->bcj_crs->mutable_values(), bcj_st->bcj.CsrValues().data(),
                  sizeof(double) * static_cast<size_t>(bcj_st->bcj.CsrNnz()));
    }
  } else {
    if (preconditioner_ == nullptr) {
      preconditioner_ = std::make_unique<BlockRandomAccessDiagonalMatrix>(
          blocks_, options().context, options().num_threads);
    }
    // Extract block diagonal from the Schur complement to construct the
    // schur_jacobi preconditioner. (GEOSUN_PARALLEL_SCHUR_JACOBI_COPY)
    ParallelFor(
        options().context,
        0,
        static_cast<int>(blocks_.size()),
        options().num_threads,
        [&](int i) {
          const int block_size = blocks_[i].size;

          int sc_r, sc_c, sc_row_stride, sc_col_stride;
          CellInfo* sc_cell_info =
              sc->GetCell(i, i, &sc_r, &sc_c, &sc_row_stride, &sc_col_stride);
          CHECK(sc_cell_info != nullptr);
          MatrixRef sc_m(sc_cell_info->values, sc_row_stride, sc_col_stride);

          int pre_r, pre_c, pre_row_stride, pre_col_stride;
          CellInfo* pre_cell_info = preconditioner_->GetCell(
              i, i, &pre_r, &pre_c, &pre_row_stride, &pre_col_stride);
          CHECK(pre_cell_info != nullptr);
          MatrixRef pre_m(pre_cell_info->values, pre_row_stride, pre_col_stride);

          pre_m.block(pre_r, pre_c, block_size, block_size) =
              sc_m.block(sc_r, sc_c, block_size, block_size);
        });
    preconditioner_->Invert();
  }

  VectorRef(solution, num_rows).setZero();

#ifndef CERES_NO_CUDA
  if (num_rows >= 512) {
    auto& st = GetCudaExplicitCgRegistry().Get(this);
    if (!st.attempted) {
      st.attempted = true;
      std::string cuda_error;
      if (options().context && options().context->InitCuda(&cuda_error)) {
        const BlockSparseMatrix* bsm = sc->matrix();
        const auto* bs = bsm->block_structure();
        const int num_blocks = static_cast<int>(blocks_.size());
        std::vector<int> row_counts(num_rows, 0);
        int64_t total_nnz = 0;
        for (int rb = 0; rb < num_blocks; ++rb) {
          const auto& row_block = bs->rows[rb];
          const int r_sz = row_block.block.size;
          const int r_pos = row_block.block.position;
          for (const auto& c : row_block.cells) {
            const int cb = c.block_id;
            const int c_sz = blocks_[cb].size;
            const int c_pos = blocks_[cb].position;
            for (int r = 0; r < r_sz; ++r) {
              row_counts[r_pos + r] += c_sz;
            }
            total_nnz += int64_t(r_sz) * int64_t(c_sz);
            if (cb != rb) {
              for (int k = 0; k < c_sz; ++k) {
                row_counts[c_pos + k] += r_sz;
              }
              total_nnz += int64_t(r_sz) * int64_t(c_sz);
            }
          }
        }
        const size_t precond_vram =
            use_bcj
                ? (size_t(bcj_st->bcj.CsrNnz()) * 32 +
                   size_t(bcj_st->bcj.BorderFactorV().size()) * sizeof(double))
                : size_t(preconditioner_->matrix()->num_nonzeros()) * 32;
        const size_t approx_vram =
            size_t(total_nnz) * 32 + precond_vram + size_t(num_rows) * 128 + (size_t(384) << 20);
        if (total_nnz > 0 && total_nnz <= std::numeric_limits<int>::max() &&
            options().context->GpuMemoryAvailable() >= approx_vram) {
          st.full_crs = std::make_unique<CompressedRowSparseMatrix>(
              num_rows, num_rows, static_cast<int>(total_nnz));
          int* crs_rows = st.full_crs->mutable_rows();
          int* crs_cols = st.full_crs->mutable_cols();
          crs_rows[0] = 0;
          for (int i = 0; i < num_rows; ++i) {
            crs_rows[i + 1] = crs_rows[i] + row_counts[i];
          }
          std::vector<int> write_pos(crs_rows, crs_rows + num_rows);
          st.src_offsets.resize(static_cast<size_t>(total_nnz));
          for (int rb = 0; rb < num_blocks; ++rb) {
            const auto& row_block = bs->rows[rb];
            const int r_sz = row_block.block.size;
            const int r_pos = row_block.block.position;
            for (const auto& c : row_block.cells) {
              const int cb = c.block_id;
              const int c_sz = blocks_[cb].size;
              const int c_pos = blocks_[cb].position;
              for (int r = 0; r < r_sz; ++r) {
                int dst = write_pos[r_pos + r];
                for (int k = 0; k < c_sz; ++k) {
                  crs_cols[dst] = c_pos + k;
                  st.src_offsets[dst] = c.position + r * c_sz + k;
                  ++dst;
                }
                write_pos[r_pos + r] = dst;
              }
              if (cb != rb) {
                for (int k = 0; k < c_sz; ++k) {
                  int dst = write_pos[c_pos + k];
                  for (int r = 0; r < r_sz; ++r) {
                    crs_cols[dst] = r_pos + r;
                    st.src_offsets[dst] = c.position + r * c_sz + k;
                    ++dst;
                  }
                  write_pos[c_pos + k] = dst;
                }
              }
            }
          }
          const double* bsm_vals = bsm->values();
          double* crs_vals = st.full_crs->mutable_values();
          const int nnz_int = static_cast<int>(total_nnz);
          ParallelFor(options().context, 0, nnz_int, options().num_threads,
                      [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
          st.gpu_lhs = std::make_unique<CudaSparseMatrix>(options().context, *st.full_crs);
          if (use_bcj) {
            bcj_st->gpu_bcj_diag =
                std::make_unique<CudaSparseMatrix>(options().context, *bcj_st->bcj_crs);
            if (bcj_st->bcj.GlobalDim() > 0) {
              bcj_st->gpu_bcj_V = std::make_unique<CudaBuffer<double>>(options().context);
              bcj_st->gpu_bcj_V->CopyFromCpu(bcj_st->bcj.BorderFactorV().data(),
                                             bcj_st->bcj.BorderFactorV().size());
              bcj_st->gpu_bcj_tmp_g = std::make_unique<CudaBuffer<double>>(
                  options().context, bcj_st->bcj.GlobalDim());
            }
            bcj_st->gpu_enabled = true;
          } else {
            st.gpu_precond = std::make_unique<CudaSparseMatrix>(
                options().context, *preconditioner_->matrix());
          }
          st.gpu_rhs = std::make_unique<CudaVector>(options().context, num_rows);
          st.gpu_sol = std::make_unique<CudaVector>(options().context, num_rows);
          for (int i = 0; i < 4; ++i) {
            st.gpu_scratch[i] = new CudaVector(options().context, num_rows);
          }
          st.cached_rows = num_rows;
          st.enabled = true;
        }
      }
    } else if (st.enabled && st.cached_rows == num_rows) {
      const double* bsm_vals = sc->matrix()->values();
      double* crs_vals = st.full_crs->mutable_values();
      const int nnz_int = st.full_crs->num_nonzeros();
      ParallelFor(options().context, 0, nnz_int, options().num_threads,
                  [&](int idx) { crs_vals[idx] = bsm_vals[st.src_offsets[idx]]; }, 4096);
      st.gpu_lhs->CopyValuesFromCpu(*st.full_crs);
      if (use_bcj && bcj_st->gpu_enabled) {
        bcj_st->gpu_bcj_diag->CopyValuesFromCpu(*bcj_st->bcj_crs);
        if (bcj_st->bcj.GlobalDim() > 0) {
          bcj_st->gpu_bcj_V->CopyFromCpu(bcj_st->bcj.BorderFactorV().data(),
                                         bcj_st->bcj.BorderFactorV().size());
        }
      } else {
        st.gpu_precond->CopyValuesFromCpu(*preconditioner_->matrix());
      }
    }
    if (st.enabled && st.cached_rows == num_rows) {
      ConjugateGradientsSolverOptions cg_options;
      cg_options.min_num_iterations = options().min_num_iterations;
      cg_options.max_num_iterations = options().max_num_iterations;
      cg_options.residual_reset_period = options().residual_reset_period;
      cg_options.q_tolerance = per_solve_options.q_tolerance;
      cg_options.r_tolerance = per_solve_options.r_tolerance;
      st.gpu_rhs->CopyFromCpu(rhs());
      st.gpu_sol->SetZero();
      CudaExplicitSparseAdapter gpu_lhs(*st.gpu_lhs);
      if (use_bcj && bcj_st->gpu_enabled) {
        CudaBorderedClusterAdapter gpu_precond(
            options().context,
            *bcj_st->gpu_bcj_diag,
            bcj_st->gpu_bcj_V ? bcj_st->gpu_bcj_V->data() : nullptr,
            bcj_st->gpu_bcj_tmp_g ? bcj_st->gpu_bcj_tmp_g->data() : nullptr,
            num_rows,
            bcj_st->bcj.GlobalDim());
        auto summary = ConjugateGradientsSolver<CudaVector>(
            cg_options, gpu_lhs, *st.gpu_rhs, gpu_precond, st.gpu_scratch, *st.gpu_sol);
        st.gpu_sol->CopyTo(solution);
        return summary;
      }
      CudaExplicitSparseAdapter gpu_precond(*st.gpu_precond);
      auto summary = ConjugateGradientsSolver<CudaVector>(
          cg_options, gpu_lhs, *st.gpu_rhs, gpu_precond, st.gpu_scratch, *st.gpu_sol);
      st.gpu_sol->CopyTo(solution);
      return summary;
    }
  }
#endif

  auto lhs = std::make_unique<BlockRandomAccessSparseMatrixAdapter>(*sc);
  std::unique_ptr<ConjugateGradientsLinearOperator<Vector>> preconditioner;
  if (use_bcj) {
    preconditioner = std::make_unique<CpuBorderedClusterAdapter>(bcj_st->bcj);
  } else {
    preconditioner =
        std::make_unique<BlockRandomAccessDiagonalMatrixAdapter>(*preconditioner_);
  }]=])

  string(FIND "${_ceres_schur_cc_src}" "${_ceres_bcj_solve_target}" _ceres_bcj_solve_match)
  if(_ceres_bcj_solve_match EQUAL -1)
    message(FATAL_ERROR "Cannot apply Bordered Cluster-Jacobi solve patch: source changed")
  endif()
  string(REPLACE "${_ceres_bcj_solve_target}" "${_ceres_bcj_solve_replacement}"
    _ceres_schur_cc_src "${_ceres_schur_cc_src}")
  set(_ceres_bcj_dirty TRUE)
endif()

if(_ceres_bcj_dirty)
  file(WRITE "${_ceres_schur_cc}" "${_ceres_schur_cc_src}")
endif()
