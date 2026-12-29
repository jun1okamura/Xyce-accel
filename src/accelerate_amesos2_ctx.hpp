// SPDX-License-Identifier: GPL-3.0-or-later
// Apple Accelerate.framework FP64 SparseFactorizationLU + MT-METIS backend context
// for Trilinos Amesos2 (double and std::complex<double>).
//
// Features (v2):
//   - Zero CUDA / Zero Metal GPU FP32 LU emulation.
//   - IEEE-754 FP64 SparseFactorizationLU (macOS 15.5+):
//     LU-Unpivoted -> LU-SPP -> LU-TPP auto-latch on singular/failure.
//   - Parallel SparseOrderMTMetis (macOS 26.0+, fallback METIS / AMD).
//   - Cached transposed handle fac_t_ = SparseGetTranspose(fac_) per refactor
//     (properly reference-count cleaned up in free_fac()).
//   - Tier L2-K: Exact matrix-free stale-LU Right-GMRES (CGS2) with adaptive
//     R_est gating and early stall abort (double, single-RHS, non-transposed).
//   - Column-by-column DenseVector solves for nrhs > 1 or transpose/adjoint,
//     avoiding macOS Accelerate's SparseGetTranspose multi-RHS bug.
#ifndef ZYCE_ACCEL_AMESOS2_CTX_HPP
#define ZYCE_ACCEL_AMESOS2_CTX_HPP

#if defined(__APPLE__)

#include <Accelerate/Accelerate.h>
#ifdef I
#undef I
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

namespace zyce_accel {

static constexpr int kMaxGmresM = 6;

inline double now_s() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

inline int env_int(const char* name, int def_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atoi(v);
}

inline double env_double(const char* name, double def_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def_val;
  return std::atof(v);
}

inline SparseFactorization_t pivot_enum(int lvl) {
  if (lvl <= 0) return SparseFactorizationLUUnpivoted;
  if (lvl == 1) return SparseFactorizationLUSPP;
  return SparseFactorizationLUTPP;
}

inline const char* pivot_name(int lvl) {
  if (lvl <= 0) return "LU-Unpivoted";
  if (lvl == 1) return "LU-SPP";
  return "LU-TPP";
}

inline const char* order_name(SparseOrder_t ord) {
  if (ord == SparseOrderAMD) return "AMD";
  if (ord == SparseOrderCOLAMD) return "COLAMD";
  if (ord == SparseOrderMetis) return "METIS";
#if defined(__MAC_26_0)
  if (ord == SparseOrderMTMetis) return "MT-METIS";
#endif
  return "Default";
}

inline int initial_pivot_lvl() {
  const char* v = std::getenv("XYCE_ACCEL_PIVOT");
  if (v && *v) {
    if (std::strcmp(v, "tpp") == 0 || std::strcmp(v, "TPP") == 0 || std::strcmp(v, "2") == 0) return 2;
    if (std::strcmp(v, "spp") == 0 || std::strcmp(v, "SPP") == 0 || std::strcmp(v, "1") == 0) return 1;
    return 0;
  }
  return 0;
}

inline SparseOrder_t pick_order(int n) {
  const char* v = std::getenv("XYCE_ACCEL_ORDER");
  if (v && *v) {
    if (std::strcmp(v, "amd") == 0 || std::strcmp(v, "AMD") == 0) return SparseOrderAMD;
    if (std::strcmp(v, "metis") == 0 || std::strcmp(v, "METIS") == 0) return SparseOrderMetis;
    if (std::strcmp(v, "default") == 0) return SparseOrderDefault;
#if defined(__MAC_26_0)
    if (std::strcmp(v, "mtmetis") == 0 || std::strcmp(v, "MTMETIS") == 0) return SparseOrderMTMetis;
#endif
  }
  if (n < 500) return SparseOrderAMD;
#if defined(__MAC_26_0)
  if (__builtin_available(macOS 26.0, *)) {
    return SparseOrderMTMetis;
  }
#endif
  return SparseOrderMetis;
}

template <typename Scalar>
class AccelerateLUCtx;

template <>
class AccelerateLUCtx<double> {
 public:
  AccelerateLUCtx()
      : n_(0),
        nz_(0),
        pivot_lvl_(initial_pivot_lvl()),
        ord_alg_(SparseOrderDefault),
        verbose_(env_int("XYCE_ACCEL_VERBOSE", 1) != 0),
        g_en_(env_int("XYCE_ACCEL_GMRES", 1) != 0),
        g_m_user_(env_int("XYCE_ACCEL_GMRES_MAX", 0)),
        g_rtol_(env_double("XYCE_ACCEL_GMRES_RTOL", 1e-8)),
        g_pending_(false),
        has_sym_(false),
        has_fac_(false),
        has_fac_t_(false),
        n_sym_(0),
        n_fac_(0),
        n_refac_(0),
        n_solve_(0),
        n_latches_(0),
        n_singular_(0),
        n_g_calls_(0),
        n_g_ok_(0),
        n_g_fallback_(0),
        n_g_solves_(0),
        t_sym_ms_(0.0),
        t_fac_ms_(0.0),
        t_refac_ms_(0.0),
        t_solve_ms_(0.0),
        t_g_ms_(0.0) {}

  ~AccelerateLUCtx() {
    if (verbose_ && (n_fac_ > 0 || n_refac_ > 0 || n_solve_ > 0 || n_g_calls_ > 0)) {
      const double avg_r = n_refac_ > 0 ? t_refac_ms_ / static_cast<double>(n_refac_) : 0.0;
      const double avg_s = n_solve_ > 0 ? t_solve_ms_ / static_cast<double>(n_solve_) : 0.0;
      std::fprintf(
          stderr,
          "[Amesos2-Accelerate] Destroy: N=%d, nnz=%d, pivot=%s, order=%s | "
          "sym=%lld (%.1fms), fac=%lld (%.1fms), refac=%lld (%.1fms, avg=%.2fms), "
          "solve=%lld (%.1fms, avg=%.2fms), R_est=%.2fx, latches=%lld, singular=%lld\n",
          n_, nz_, pivot_name(pivot_lvl_), order_name(ord_alg_),
          static_cast<long long>(n_sym_), t_sym_ms_,
          static_cast<long long>(n_fac_), t_fac_ms_,
          static_cast<long long>(n_refac_), t_refac_ms_, avg_r,
          static_cast<long long>(n_solve_), t_solve_ms_, avg_s,
          est_ratio(), static_cast<long long>(n_latches_), static_cast<long long>(n_singular_));
      if (g_en_) {
        const double pct = n_g_calls_ > 0 ? 100.0 * static_cast<double>(n_g_ok_) / static_cast<double>(n_g_calls_) : 0.0;
        const double avg_k = n_g_calls_ > 0 ? static_cast<double>(n_g_solves_) / static_cast<double>(n_g_calls_) : 0.0;
        std::fprintf(
            stderr,
            "[Amesos2-Accelerate L2-K] calls=%lld, ok=%lld (%.1f%%), fallback=%lld, "
            "extra_solves=%lld (avg=%.2f) | t=%.1fms\n",
            static_cast<long long>(n_g_calls_), static_cast<long long>(n_g_ok_), pct,
            static_cast<long long>(n_g_fallback_), static_cast<long long>(n_g_solves_), avg_k,
            t_g_ms_);
      }
    }
    free_sym();
  }

  void free_fac_t() {
    if (has_fac_t_) {
      SparseCleanup(fac_t_);
      has_fac_t_ = false;
    }
  }

  void free_fac() {
    free_fac_t();
    if (has_fac_) {
      SparseCleanup(fac_);
      has_fac_ = false;
    }
    g_pending_ = false;
  }

  void free_sym() {
    free_fac();
    if (has_sym_) {
      SparseCleanup(sym_);
      has_sym_ = false;
    }
  }

  int symbolic(int n, const int* col_starts, const int* row_indices) {
    if (__builtin_available(macOS 15.5, *)) {
      // Supported
    } else {
      throw std::runtime_error("Amesos2-Accelerate requires macOS 15.5+ for SparseFactorizationLU");
    }
    free_sym();
    n_ = n;
    nz_ = col_starts[n];
    col_starts_.resize(static_cast<size_t>(n) + 1);
    for (int j = 0; j <= n; ++j) col_starts_[static_cast<size_t>(j)] = static_cast<long>(col_starts[j]);
    row_indices_.assign(row_indices, row_indices + nz_);
    ord_alg_ = pick_order(n_);

    if (g_en_) {
      ax_cur_.resize(static_cast<size_t>(nz_));
      g_V_.resize(static_cast<size_t>(n_) * static_cast<size_t>(kMaxGmresM + 1));
      g_Z_.resize(static_cast<size_t>(n_) * static_cast<size_t>(kMaxGmresM));
      g_w_.resize(static_cast<size_t>(n_));
    }

    if (do_symbolic() != 0) {
      if (ord_alg_ != SparseOrderAMD) {
        ord_alg_ = SparseOrderAMD;
        if (do_symbolic() != 0) return -1;
      } else {
        return -1;
      }
    }
    if (verbose_) {
      const double fill_est = (nz_ > 0) ? (static_cast<double>(nnz_lu()) / static_cast<double>(nz_)) : 0.0;
      std::fprintf(
          stderr,
          "[Amesos2-Accelerate] Init: Apple Accelerate FP64 %s (%s) | N=%d, nnz=%d, fill_est=%.2fx | sym=%.1fms | L2K=%d\n",
          pivot_name(pivot_lvl_), order_name(ord_alg_), n_, nz_, fill_est, t_sym_ms_, g_en_ ? 1 : 0);
    }
    return 0;
  }

  int symbolic_csr(int n, const int* row_ptr, const int* col_ind) {
    nz_ = row_ptr[n];
    std::vector<int> col_counts(static_cast<size_t>(n), 0);
    for (int p = 0; p < nz_; ++p) col_counts[static_cast<size_t>(col_ind[p])]++;
    std::vector<int> csc_col_ptr(static_cast<size_t>(n) + 1, 0);
    for (int j = 0; j < n; ++j) csc_col_ptr[static_cast<size_t>(j) + 1] = csc_col_ptr[static_cast<size_t>(j)] + col_counts[static_cast<size_t>(j)];
    std::vector<int> cursor = csc_col_ptr;
    std::vector<int> csc_row_ind(static_cast<size_t>(nz_));
    csc_to_csr_.resize(static_cast<size_t>(nz_));
    for (int i = 0; i < n; ++i) {
      for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
        const int j = col_ind[p];
        const int dst = cursor[static_cast<size_t>(j)]++;
        csc_row_ind[static_cast<size_t>(dst)] = i;
        csc_to_csr_[static_cast<size_t>(dst)] = p;
      }
    }
    csc_vals_.resize(static_cast<size_t>(nz_));
    return symbolic(n, csc_col_ptr.data(), csc_row_ind.data());
  }

  int numeric_csr(const double* csr_values, bool force_full = false) {
    if (!has_sym_) return -1;
    const int nz = nz_;
    double* dst = csc_vals_.data();
    const int* map = csc_to_csr_.data();
    for (int k = 0; k < nz; ++k) dst[k] = csr_values[map[k]];
    return numeric(dst, force_full);
  }

  int numeric(const double* values, bool force_full = false) {
    if (!has_sym_) return -1;
    // Defer refactor to Stale-LU Right-GMRES when L2-K is enabled and justified by R_est.
    if (g_en_ && has_fac_ && !force_full && (n_fac_ + n_refac_) >= 2 && gmres_mmax() > 0) {
      std::memcpy(ax_cur_.data(), values, static_cast<size_t>(nz_) * sizeof(double));
      g_pending_ = true;
      return 0;
    }
    g_pending_ = false;
    return real_refactor_with_latch(values, force_full);
  }

  // Solves A * x = b (use_transpose=false, fast non-transposed path!) or A^T * x = b (use_transpose=true).
  int solve(int nrhs, const double* b, int ldb, double* x, int ldx, bool use_transpose) const {
    if (!has_fac_ || n_ == 0) return -1;

    // Fast path: attempt deferred Stale-LU Right-GMRES for single-RHS non-transposed solve.
    if (g_pending_) {
      g_pending_ = false;
      if (nrhs == 1 && !use_transpose && has_fac_) {
        const int mmax = gmres_mmax();
        if (mmax > 0) {
          n_g_calls_++;
          if (gmres_solve_csc(b, x, mmax)) {
            n_g_ok_++;
            return 0;
          }
          n_g_fallback_++;
        }
      }
      // Fallback: execute the deferred refactor using saved ax_cur_ values.
      if (const_cast<AccelerateLUCtx*>(this)->real_refactor_with_latch(ax_cur_.data(), false) != 0) {
        return -1;
      }
    }

    const double t0 = now_s();
    for (int rhs = 0; rhs < nrhs; ++rhs) {
      DenseVector_Double vb = {
          .count = n_,
          .data = const_cast<double*>(b + static_cast<size_t>(rhs) * static_cast<size_t>(ldb))
      };
      DenseVector_Double vx = {
          .count = n_,
          .data = x + static_cast<size_t>(rhs) * static_cast<size_t>(ldx)
      };
      if (use_transpose) {
        SparseSolve(fac_t_, vb, vx);
      } else {
        SparseSolve(fac_, vb, vx);
      }
    }
    t_solve_ms_ += (now_s() - t0) * 1000.0;
    n_solve_ += nrhs;
    return 0;
  }

  bool has_factor() const { return has_fac_; }
  int pivot_lvl() const { return pivot_lvl_; }
  size_t nnz_lu() const {
    if (!has_sym_) return 0;
    return static_cast<size_t>(sym_.factorSize_Double / sizeof(double));
  }

 private:
  double est_ratio() const {
    if (n_refac_ < 2 || n_solve_ < 2) {
      return (n_ >= 25000) ? 7.0 : ((n_ >= 10000) ? 3.5 : 2.5);
    }
    const double avg_r = t_refac_ms_ / static_cast<double>(n_refac_);
    const double avg_s = t_solve_ms_ / static_cast<double>(n_solve_);
    return (avg_s > 1e-6) ? (avg_r / avg_s) : 1.0;
  }

  int gmres_mmax() const {
    if (!g_en_) return 0;
    if (g_m_user_ > 0) return std::min(g_m_user_, kMaxGmresM);
    const double r = est_ratio();
    if (r < 5.5) return 0;
    if (r < 7.0) return 3;
    return 4;
  }

  int do_symbolic() {
    free_sym();
    SparseMatrixStructure st = {
        .rowCount = n_,
        .columnCount = n_,
        .columnStarts = col_starts_.data(),
        .rowIndices = row_indices_.data(),
        .attributes = {.kind = SparseOrdinary},
        .blockSize = 1
    };
    SparseSymbolicFactorOptions sfo = _SparseDefaultSymbolicFactorOptions;
    sfo.orderMethod = ord_alg_;
    const double t0 = now_s();
    sym_ = SparseFactor(pivot_enum(pivot_lvl_), st, sfo);
    t_sym_ms_ += (now_s() - t0) * 1000.0;
    n_sym_++;
    if (sym_.status != SparseStatusOK) {
      SparseCleanup(sym_);
      has_sym_ = false;
      return -1;
    }
    has_sym_ = true;
    return 0;
  }

  int factor_once(const double* values, bool force_full) {
    SparseMatrixStructure st = {
        .rowCount = n_,
        .columnCount = n_,
        .columnStarts = col_starts_.data(),
        .rowIndices = row_indices_.data(),
        .attributes = {.kind = SparseOrdinary},
        .blockSize = 1
    };
    SparseMatrix_Double A = {.structure = st, .data = const_cast<double*>(values)};
    SparseNumericFactorOptions nfo = _SparseDefaultNumericFactorOptions_Double;
    if (pivot_lvl_ == 2) nfo.pivotTolerance = 0.1;

    free_fac_t();
    const double t0 = now_s();
    if (!has_fac_ || force_full) {
      free_fac();
      fac_ = SparseFactor(sym_, A, nfo);
      has_fac_ = true;
      t_fac_ms_ += (now_s() - t0) * 1000.0;
      n_fac_++;
    } else {
      SparseRefactor(A, &fac_, nfo);
      t_refac_ms_ += (now_s() - t0) * 1000.0;
      n_refac_++;
    }
    if (fac_.status == SparseStatusOK) {
      fac_t_ = SparseGetTranspose(fac_);
      has_fac_t_ = true;
      return 0;
    }
    return -1;
  }

  int real_refactor_with_latch(const double* values, bool force_full) {
    while (true) {
      if (factor_once(values, force_full) == 0) {
        return 0;
      }
      if (pivot_lvl_ < 2) {
        pivot_lvl_++;
        n_latches_++;
        if (verbose_) {
          std::fprintf(stderr,
                       "[Amesos2-Accelerate] Auto-latching pivot strategy to %s (N=%d)\n",
                       pivot_name(pivot_lvl_), n_);
        }
        if (do_symbolic() != 0) return -1;
        force_full = true;
      } else {
        n_singular_++;
        return -1;
      }
    }
  }

  // CSC matvec y = A * x (col_starts_, row_indices_, ax_cur_ hold A in CSC)
  void csc_matvec(const double* x, double* y) const {
    const long* cp = col_starts_.data();
    const int* ri = row_indices_.data();
    const double* ax = ax_cur_.data();
    std::memset(y, 0, static_cast<size_t>(n_) * sizeof(double));
    for (int j = 0; j < n_; ++j) {
      const double xj = x[j];
      if (xj == 0.0) continue;
      const long p0 = cp[j];
      const long p1 = cp[j + 1];
      for (long p = p0; p < p1; ++p) {
        y[ri[p]] += ax[p] * xj;
      }
    }
  }

  // Matrix-free preconditioned Right-GMRES (CGS2) solving A * x = b using non-transposed fac_
  bool gmres_solve_csc(const double* b, double* x, int m_max) const {
    const double tg0 = now_s();
    const int n = n_;
    double* V = g_V_.data();
    double* Z = g_Z_.data();
    double* w = g_w_.data();

    double bn2 = 0.0;
    for (int i = 0; i < n; ++i) bn2 += b[i] * b[i];
    const double bn = std::sqrt(bn2);
    if (!std::isfinite(bn) || bn == 0.0) {
      std::memset(x, 0, static_cast<size_t>(n) * sizeof(double));
      t_g_ms_ += (now_s() - tg0) * 1000.0;
      return true;
    }

    const double inv_bn = 1.0 / bn;
    for (int i = 0; i < n; ++i) V[i] = b[i] * inv_bn;

    double H[kMaxGmresM + 1][kMaxGmresM] {};
    double cs[kMaxGmresM] {};
    double sn[kMaxGmresM] {};
    double g[kMaxGmresM + 1] {};
    g[0] = bn;

    int k_done = 0;
    bool converged = false;
    for (int k = 0; k < m_max; ++k) {
      double* vk = V + static_cast<size_t>(k) * static_cast<size_t>(n);
      double* zk = Z + static_cast<size_t>(k) * static_cast<size_t>(n);
      DenseVector_Double vb = {.count = n, .data = vk};
      DenseVector_Double vz = {.count = n, .data = zk};
      SparseSolve(fac_, vb, vz);
      n_g_solves_++;

      csc_matvec(zk, w);

      // CGS2 orthogonalization
      double* vnext = V + static_cast<size_t>(k + 1) * static_cast<size_t>(n);
      for (int j = 0; j <= k; ++j) {
        const double* vj = V + static_cast<size_t>(j) * static_cast<size_t>(n);
        double dot = 0.0;
        for (int i = 0; i < n; ++i) dot += vj[i] * w[i];
        H[j][k] = dot;
      }
      for (int j = 0; j <= k; ++j) {
        const double* vj = V + static_cast<size_t>(j) * static_cast<size_t>(n);
        const double hj = H[j][k];
        for (int i = 0; i < n; ++i) w[i] -= hj * vj[i];
      }
      double h2[kMaxGmresM];
      for (int j = 0; j <= k; ++j) {
        const double* vj = V + static_cast<size_t>(j) * static_cast<size_t>(n);
        double dot = 0.0;
        for (int i = 0; i < n; ++i) dot += vj[i] * w[i];
        h2[j] = dot;
        H[j][k] += dot;
      }
      for (int j = 0; j <= k; ++j) {
        const double* vj = V + static_cast<size_t>(j) * static_cast<size_t>(n);
        const double hj = h2[j];
        for (int i = 0; i < n; ++i) w[i] -= hj * vj[i];
      }

      double wn2 = 0.0;
      for (int i = 0; i < n; ++i) wn2 += w[i] * w[i];
      const double wn = std::sqrt(wn2);
      if (!std::isfinite(wn)) {
        converged = false;
        break;
      }
      H[k + 1][k] = wn;
      if (wn > 0.0) {
        const double inv_w = 1.0 / wn;
        for (int i = 0; i < n; ++i) vnext[i] = w[i] * inv_w;
      }

      // Apply previous Givens rotations
      for (int j = 0; j < k; ++j) {
        const double t = cs[j] * H[j][k] + sn[j] * H[j + 1][k];
        H[j + 1][k] = -sn[j] * H[j][k] + cs[j] * H[j + 1][k];
        H[j][k] = t;
      }
      const double denom = std::hypot(H[k][k], H[k + 1][k]);
      if (denom < 1e-300) {
        converged = false;
        break;
      }
      cs[k] = H[k][k] / denom;
      sn[k] = H[k + 1][k] / denom;
      H[k][k] = denom;
      H[k + 1][k] = 0.0;

      g[k + 1] = -sn[k] * g[k];
      g[k] = cs[k] * g[k];
      k_done = k + 1;

      if (std::fabs(g[k + 1]) <= g_rtol_ * bn) {
        converged = true;
        break;
      }
      // Early stall abort: if step 0/1 didn't contract sharply, refactor immediately
      if (k == 0 && std::fabs(g[1]) > 0.25 * bn) break;
      if (k == 1 && std::fabs(g[2]) > 0.01 * bn) break;
    }

    if (converged && k_done > 0) {
      double y[kMaxGmresM];
      for (int i = k_done - 1; i >= 0; --i) {
        double s = g[i];
        for (int j = i + 1; j < k_done; ++j) s -= H[i][j] * y[j];
        if (std::fabs(H[i][i]) < 1e-300) {
          converged = false;
          break;
        }
        y[i] = s / H[i][i];
      }
      if (converged) {
        std::memset(x, 0, static_cast<size_t>(n) * sizeof(double));
        for (int j = 0; j < k_done; ++j) {
          const double yj = y[j];
          const double* zj = Z + static_cast<size_t>(j) * static_cast<size_t>(n);
          for (int i = 0; i < n; ++i) x[i] += yj * zj[i];
        }
        for (int i = 0; i < n; ++i) {
          if (!std::isfinite(x[i])) {
            converged = false;
            break;
          }
        }
      }
    }

    t_g_ms_ += (now_s() - tg0) * 1000.0;
    return converged;
  }

  int n_;
  int nz_;
  int pivot_lvl_;
  SparseOrder_t ord_alg_;
  bool verbose_;
  bool g_en_;
  int g_m_user_;
  double g_rtol_;
  mutable bool g_pending_;
  bool has_sym_;
  bool has_fac_;
  bool has_fac_t_;

  std::vector<long> col_starts_;
  std::vector<int> row_indices_;
  std::vector<int> csc_to_csr_;
  std::vector<double> csc_vals_;
  std::vector<double> ax_cur_;
  mutable std::vector<double> g_V_;
  mutable std::vector<double> g_Z_;
  mutable std::vector<double> g_w_;

  SparseOpaqueSymbolicFactorization sym_{};
  SparseOpaqueFactorization_Double fac_{};
  SparseOpaqueFactorization_Double fac_t_{};

  mutable int64_t n_sym_;
  mutable int64_t n_fac_;
  mutable int64_t n_refac_;
  mutable int64_t n_solve_;
  mutable int64_t n_latches_;
  mutable int64_t n_singular_;
  mutable int64_t n_g_calls_;
  mutable int64_t n_g_ok_;
  mutable int64_t n_g_fallback_;
  mutable int64_t n_g_solves_;
  mutable double t_sym_ms_;
  mutable double t_fac_ms_;
  mutable double t_refac_ms_;
  mutable double t_solve_ms_;
  mutable double t_g_ms_;
};

#if defined(__MAC_15_5)
template <>
class AccelerateLUCtx<std::complex<double>> {
 public:
  AccelerateLUCtx()
      : n_(0),
        nz_(0),
        pivot_lvl_(initial_pivot_lvl()),
        ord_alg_(SparseOrderDefault),
        has_sym_(false),
        has_fac_(false),
        has_fac_t_(false) {}

  ~AccelerateLUCtx() { free_sym(); }

  void free_fac_t() {
    if (has_fac_t_) {
      SparseCleanup(fac_t_);
      has_fac_t_ = false;
    }
  }

  void free_fac() {
    free_fac_t();
    if (has_fac_) {
      SparseCleanup(fac_);
      has_fac_ = false;
    }
  }

  void free_sym() {
    free_fac();
    if (has_sym_) {
      SparseCleanup(sym_);
      has_sym_ = false;
    }
  }

  int symbolic(int n, const int* col_starts, const int* row_indices) {
    if (__builtin_available(macOS 15.5, *)) {
      // Supported
    } else {
      return -1;
    }
    free_sym();
    n_ = n;
    nz_ = col_starts[n];
    col_starts_.resize(static_cast<size_t>(n) + 1);
    for (int j = 0; j <= n; ++j) col_starts_[static_cast<size_t>(j)] = static_cast<long>(col_starts[j]);
    row_indices_.assign(row_indices, row_indices + nz_);
    ord_alg_ = pick_order(n_);
    if (do_symbolic() != 0) {
      if (ord_alg_ != SparseOrderAMD) {
        ord_alg_ = SparseOrderAMD;
        if (do_symbolic() != 0) return -1;
      } else {
        return -1;
      }
    }
    return 0;
  }

  int symbolic_csr(int n, const int* row_ptr, const int* col_ind) {
    nz_ = row_ptr[n];
    std::vector<int> col_counts(static_cast<size_t>(n), 0);
    for (int p = 0; p < nz_; ++p) col_counts[static_cast<size_t>(col_ind[p])]++;
    std::vector<int> csc_col_ptr(static_cast<size_t>(n) + 1, 0);
    for (int j = 0; j < n; ++j) csc_col_ptr[static_cast<size_t>(j) + 1] = csc_col_ptr[static_cast<size_t>(j)] + col_counts[static_cast<size_t>(j)];
    std::vector<int> cursor = csc_col_ptr;
    std::vector<int> csc_row_ind(static_cast<size_t>(nz_));
    csc_to_csr_.resize(static_cast<size_t>(nz_));
    for (int i = 0; i < n; ++i) {
      for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
        const int j = col_ind[p];
        const int dst = cursor[static_cast<size_t>(j)]++;
        csc_row_ind[static_cast<size_t>(dst)] = i;
        csc_to_csr_[static_cast<size_t>(dst)] = p;
      }
    }
    csc_vals_.resize(static_cast<size_t>(nz_));
    return symbolic(n, csc_col_ptr.data(), csc_row_ind.data());
  }

  int numeric_csr(const std::complex<double>* csr_values, bool force_full = false) {
    if (!has_sym_) return -1;
    const int nz = nz_;
    auto* dst = csc_vals_.data();
    const int* map = csc_to_csr_.data();
    for (int k = 0; k < nz; ++k) dst[k] = csr_values[map[k]];
    return numeric(dst, force_full);
  }

  int numeric(const std::complex<double>* values, bool force_full = false) {
    if (!has_sym_) return -1;
    while (true) {
      SparseMatrixStructureComplex st = {
          .rowCount = n_,
          .columnCount = n_,
          .columnStarts = col_starts_.data(),
          .rowIndices = row_indices_.data(),
          .attributes = {.kind = SparseOrdinary},
          .blockSize = 1
      };
      SparseMatrix_Complex_Double A = {
          .structure = st,
          .data = const_cast<__SPARSE_double_complex*>(reinterpret_cast<const __SPARSE_double_complex*>(values))
      };
      SparseNumericFactorOptions nfo = _SparseDefaultNumericFactorOptions_Complex_Double;
      if (pivot_lvl_ == 2) nfo.pivotTolerance = 0.1;
      free_fac_t();
      if (!has_fac_ || force_full) {
        free_fac();
        fac_ = SparseFactor(sym_, A, nfo);
        has_fac_ = true;
      } else {
        SparseRefactor(A, &fac_, nfo);
      }
      if (fac_.status == SparseStatusOK) {
        fac_t_ = SparseGetTranspose(fac_);
        has_fac_t_ = true;
        return 0;
      }
      if (pivot_lvl_ < 2) {
        pivot_lvl_++;
        if (do_symbolic() != 0) return -1;
        force_full = true;
      } else {
        return -1;
      }
    }
  }

  // Always solves column-by-column using DenseVector_Complex_Double to avoid
  // macOS Accelerate's SparseGetTranspose multi-RHS bug.
  int solve(int nrhs,
            const std::complex<double>* b,
            int ldb,
            std::complex<double>* x,
            int ldx,
            bool use_transpose) const {
    if (!has_fac_ || n_ == 0) return -1;
    for (int rhs = 0; rhs < nrhs; ++rhs) {
      DenseVector_Complex_Double vb = {
          .count = n_,
          .data = const_cast<__SPARSE_double_complex*>(reinterpret_cast<const __SPARSE_double_complex*>(
              b + static_cast<size_t>(rhs) * static_cast<size_t>(ldb)))
      };
      DenseVector_Complex_Double vx = {
          .count = n_,
          .data = reinterpret_cast<__SPARSE_double_complex*>(
              x + static_cast<size_t>(rhs) * static_cast<size_t>(ldx))
      };
      if (use_transpose) {
        SparseSolve(fac_t_, vb, vx);
      } else {
        SparseSolve(fac_, vb, vx);
      }
    }
    return 0;
  }

  bool has_factor() const { return has_fac_; }
  int pivot_lvl() const { return pivot_lvl_; }
  size_t nnz_lu() const {
    if (!has_sym_) return 0;
    return static_cast<size_t>(sym_.factorSize_Double / sizeof(double));
  }

 private:
  int do_symbolic() {
    free_sym();
    SparseMatrixStructureComplex st = {
        .rowCount = n_,
        .columnCount = n_,
        .columnStarts = col_starts_.data(),
        .rowIndices = row_indices_.data(),
        .attributes = {.kind = SparseOrdinary},
        .blockSize = 1
    };
    SparseSymbolicFactorOptions sfo = _SparseDefaultSymbolicFactorOptions;
    sfo.orderMethod = ord_alg_;
    sym_ = SparseFactor(pivot_enum(pivot_lvl_), st, sfo);
    if (sym_.status != SparseStatusOK) {
      SparseCleanup(sym_);
      has_sym_ = false;
      return -1;
    }
    has_sym_ = true;
    return 0;
  }

  int n_;
  int nz_;
  int pivot_lvl_;
  SparseOrder_t ord_alg_;
  bool has_sym_;
  bool has_fac_;
  bool has_fac_t_;
  std::vector<long> col_starts_;
  std::vector<int> row_indices_;
  std::vector<int> csc_to_csr_;
  std::vector<std::complex<double>> csc_vals_;
  SparseOpaqueSymbolicFactorization sym_{};
  SparseOpaqueFactorization_Complex_Double fac_{};
  SparseOpaqueFactorization_Complex_Double fac_t_{};
};
#endif

}  // namespace zyce_accel

#endif  // __APPLE__
#endif  // ZYCE_ACCEL_AMESOS2_CTX_HPP
