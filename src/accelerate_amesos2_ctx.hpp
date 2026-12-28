// SPDX-License-Identifier: GPL-3.0-or-later
// Apple Accelerate.framework FP64 SparseFactorizationLU + MT-METIS backend context
// for Trilinos Amesos2 (double and std::complex<double>).
//
// Zero CUDA / Zero Metal GPU FP32 LU emulation.
// Uses IEEE-754 FP64 SparseFactorizationLU (macOS 15.5+) and parallel
// SparseOrderMTMetis (macOS 26.0+, fallback METIS / AMD).
//
// Column-by-column DenseVector solves are used whenever nrhs > 1 or transpose/adjoint
// is requested, avoiding macOS Accelerate's SparseGetTranspose multi-RHS bug.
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
#include <type_traits>
#include <vector>

namespace zyce_accel {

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
        has_sym_(false),
        has_fac_(false),
        n_sym_(0),
        n_fac_(0),
        n_refac_(0),
        n_solve_(0),
        n_latches_(0),
        n_singular_(0),
        t_sym_ms_(0.0),
        t_fac_ms_(0.0),
        t_refac_ms_(0.0),
        t_solve_ms_(0.0) {}

  ~AccelerateLUCtx() {
    if (verbose_ && (n_fac_ > 0 || n_refac_ > 0 || n_solve_ > 0)) {
      const double avg_r = n_refac_ > 0 ? t_refac_ms_ / static_cast<double>(n_refac_) : 0.0;
      const double avg_s = n_solve_ > 0 ? t_solve_ms_ / static_cast<double>(n_solve_) : 0.0;
      std::fprintf(
          stderr,
          "[Amesos2-Accelerate] Destroy: N=%d, nnz=%d, pivot=%s, order=%s | "
          "sym=%lld (%.1fms), fac=%lld (%.1fms), refac=%lld (%.1fms, avg=%.2fms), "
          "solve=%lld (%.1fms, avg=%.2fms), latches=%lld, singular=%lld\n",
          n_, nz_, pivot_name(pivot_lvl_), order_name(ord_alg_),
          static_cast<long long>(n_sym_), t_sym_ms_,
          static_cast<long long>(n_fac_), t_fac_ms_,
          static_cast<long long>(n_refac_), t_refac_ms_, avg_r,
          static_cast<long long>(n_solve_), t_solve_ms_, avg_s,
          static_cast<long long>(n_latches_), static_cast<long long>(n_singular_));
    }
    free_sym();
  }

  void free_fac() {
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
      throw std::runtime_error("Amesos2-Accelerate requires macOS 15.5+ for SparseFactorizationLU");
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
    if (verbose_) {
      std::fprintf(stderr,
                   "[Amesos2-Accelerate] Init: Apple Accelerate FP64 %s (%s) | N=%d, nnz=%d | sym=%.1fms\n",
                   pivot_name(pivot_lvl_), order_name(ord_alg_), n_, nz_, t_sym_ms_);
    }
    return 0;
  }

  int numeric(const double* values, bool force_full = false) {
    if (!has_sym_) return -1;
    // Try current pivot level, auto-latching LU-Unpivoted -> LU-SPP -> LU-TPP if singular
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

  // Solves A * x = b (use_transpose=false) or A^T * x = b (use_transpose=true).
  // Note: When the stored structure is CSR interpreted as CSC (= A^T), the caller
  // simply flips use_transpose.
  int solve(int nrhs, const double* b, int ldb, double* x, int ldx, bool use_transpose) const {
    if (!has_fac_ || n_ == 0) return -1;
    const double t0 = now_s();
      SparseOpaqueFactorization_Double ft;
      if (use_transpose) ft = SparseGetTranspose(fac_);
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
          SparseSolve(ft, vb, vx);
        } else {
          SparseSolve(fac_, vb, vx);
        }
      }
      if (use_transpose) SparseCleanup(ft);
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
    return (fac_.status == SparseStatusOK) ? 0 : -1;
  }

  int n_;
  int nz_;
  int pivot_lvl_;
  SparseOrder_t ord_alg_;
  bool verbose_;
  bool has_sym_;
  bool has_fac_;
  std::vector<long> col_starts_;
  std::vector<int> row_indices_;
  SparseOpaqueSymbolicFactorization sym_{};
  SparseOpaqueFactorization_Double fac_{};

  mutable int64_t n_sym_;
  mutable int64_t n_fac_;
  mutable int64_t n_refac_;
  mutable int64_t n_solve_;
  mutable int64_t n_latches_;
  mutable int64_t n_singular_;
  mutable double t_sym_ms_;
  mutable double t_fac_ms_;
  mutable double t_refac_ms_;
  mutable double t_solve_ms_;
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
        has_fac_(false) {}

  ~AccelerateLUCtx() { free_sym(); }

  void free_fac() {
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
      if (!has_fac_ || force_full) {
        free_fac();
        fac_ = SparseFactor(sym_, A, nfo);
        has_fac_ = true;
      } else {
        SparseRefactor(A, &fac_, nfo);
      }
      if (fac_.status == SparseStatusOK) return 0;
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
    SparseOpaqueFactorization_Complex_Double ft;
    if (use_transpose) ft = SparseGetTranspose(fac_);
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
        SparseSolve(ft, vb, vx);
      } else {
        SparseSolve(fac_, vb, vx);
      }
    }
    if (use_transpose) SparseCleanup(ft);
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
  std::vector<long> col_starts_;
  std::vector<int> row_indices_;
  SparseOpaqueSymbolicFactorization sym_{};
  SparseOpaqueFactorization_Complex_Double fac_{};
};
#endif

}  // namespace zyce_accel

#endif  // __APPLE__
#endif  // ZYCE_ACCEL_AMESOS2_CTX_HPP
