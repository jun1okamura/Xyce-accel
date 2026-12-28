# Changelog

All notable changes to `zyce-accel` are documented in this file.

## [0.1.0] - 2026-12-28

### Added
- **Trilinos `16.1.0` & Xyce `7.10.0` macOS Apple Silicon build scripts** (`scripts/build_trilinos_macos.sh`, `scripts/build_xyce_macos.sh`):
  - Uses Apple `Accelerate.framework` (BLAS/LAPACK), SuiteSparse `AMD`, Homebrew keg-only `libomp` (Kokkos OpenMP), `bison`, `flex`, `FFTW`, OpenMPI (`Zoltan`, `Isorropia`), and `ADMS` (native `BSIM-CMG` `107`/`108`/`110`/`111`).
  - Captures macOS build fixes: `EpetraExt_BUILD_BTF` Fortran support via `mpifort` + `SDKROOT`, single-underscore `-DF77_FUNC_="(name,NAME) name ## _"` for GCC 16.2.0, `-lomp` link flags for `libtrilinosss`, and `patches/trilinos-16.1-aztecoo-fortran-disabled.patch`.
- **`Amesos2::Accelerate` sparse direct LU backend (`v3`)**:
  - Core FP64 context (`src/accelerate_amesos2_ctx.hpp`) supporting `double` and `std::complex<double>`.
  - `LU-Unpivoted -> LU-SPP -> LU-TPP` auto-latching and parallel `SparseOrderMTMetis` ordering (macOS 26.0+, fallback `METIS`/`AMD`).
  - Direct CSC non-transposed solve (`symbolic_csr` / `numeric_csr` via `csc_to_csr_` gather map), achieving `2.83×` faster triangular solve than transposed `SparseGetTranspose` on `large` (`0.92 ms` vs `2.60 ms`).
  - Cached reference-counted transpose handle (`fac_t_`) freed cleanly in `free_fac()`, plus column-by-column `DenseVector` solves avoiding Accelerate's multi-RHS transpose bug.
  - Matrix-free stale-LU Right-GMRES (`L2-K`, CGS2) with adaptive `R_est >= 5.5×` auto-gating and early stall abort.
  - Minimal Trilinos & Xyce glue patches (`patches/trilinos-16.1-amesos2-accelerate.patch`, `patches/xyce-7.10-amesos2-accelerate.patch`, `src/amesos2/`).
- **Pure-stdlib benchmark & verification suite** (`bench/bench_pex.py`) comparing `Xyce` (`KLU`, `KLU2`, `BASKER`, `SHYLU_BASKER`, `ACCELERATE`) against `ngspice-accel` and Homebrew `ngspice-47`.
- **Documentation & chart**: `docs/benchmark_speedup.svg`, `docs/step2_baseline_and_design.md`, `docs/step3_csc_gmres_and_validation.md`, `CONTRIBUTING.md`, and `.github/ISSUE_TEMPLATE/bug_report.yml`.

### Verified Results (Apple M5 Max, macOS 27.2.1)
- `medium` `.tran` (`N=14,118`): Xyce `KLU` `53.72 s` → **`ACCELERATE` `6.44 s`** (`8.3×` elapsed / `16.3×` LU, `vs KLU2 RMS = 3.63e-9 V`).
- `large` `.tran` (`N=35,574`): Xyce `KLU` `>240 s` (timeout) → **`ACCELERATE` `10.43 s`** (`>23.0×` elapsed, Linear Solve `5.27 s`, `-59.3%` refactors via `L2-K`).
- `.ac` (`LINSOL-AC TYPE=ACCELERATE`, 101 pts): `max|dVM| = 0.000e+00`, `max|dVP| = 0.000e+00 deg`.
- ASAP7 7nm FinFET (`BSIM-CMG LEVEL=107`) inverter chain: `RMS = 7.586e-18 V`, `max = 9.824e-17 V`.

### Known Issues
- Homebrew `open-mpi 5.0.11` / `pmix` segfaults inside `libpmix.2.dylib` on `MPI_Finalize` under `mpirun -np 2+` (reproduced with a 6-line C MPI test, unrelated to Xyce).
- `ShyLU_NodeBasker` asserts when `OMP_NUM_THREADS > 1` without METIS/Scotch.
