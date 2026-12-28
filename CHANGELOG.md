# Changelog

All notable changes to `Xyce-accel` are documented in this file.

## [0.2.1] - 2026-12-28

### Changed
- Renamed project and repository from `zyce-accel` to **`Xyce-accel`** (`github.com/jun1okamura/Xyce-accel`).
- Installed `Amesos2_Accelerate_ctx.hpp` as a self-contained Trilinos header instead of a hardcoded absolute `#include` path, and updated `patches/trilinos-16.1-amesos2-accelerate.patch` (`CMakeLists.txt` `HEADERS`) so `cmake --install` installs it cleanly.

### Updated
- Full original `Xyce KLU` baselines measured and verified (replacing earlier timeouts/estimates):
  - `CMOS large` (`N=35,574`): `KLU 403.48 s` (lin `397.26 s`) → **`ACCELERATE 10.43 s`** (lin `5.27 s`, **`38.7×` elapsed / `75.4×` LU**, `RMS = 1.18e-9 V`).
  - `CMOS xlarge` (`N=60,054`): `KLU 1,003.37 s` (lin `994.57 s`) → **`ACCELERATE 15.96 s`** (wall `16.27 s`, lin `9.45 s`, **`62.9×` elapsed / `105.3×` LU**, `RMS = 2.34e-10 V`, beating `ngspice-accel` `16.97 s` wall).
  - `ASAP7 large TT` (`N=35,866`): `KLU 833.34 s` (lin `822.22 s`) → **`ACCELERATE 16.43 s`** (lin `9.13 s`, **`50.7×` elapsed / `90.1×` LU**, `RMS = 6.80e-11 V`, StrongARM `64.9 ps` exact match).
  - `ASAP7 xlarge TT` (`N=60,434`): `KLU 1,851.97 s` (lin `1,836.96 s`) → **`ACCELERATE 30.69 s`** (lin `17.93 s`, **`60.4×` elapsed / `102.5×` LU**, `RMS = 1.87e-11 V`, StrongARM `65.3 ps` exact match).

## [0.2.0] - 2026-12-28

### Added
- **ASAP7 7nm FinFET (`BSIM-CMG LEVEL=107`) RC+CC PEX benchmark suite** (`bench/bench_asap7.py`, `docs/step4_asap7_benchmarks.md`):
  - Pure-stdlib on-the-fly conversion of ASAP7 `7nm_{TT,FF,SS}.pm` and `N -> M` instances to Xyce native `BSIM-CMG LEVEL=107` (no OSDI required).
  - Full `TT` scaling sweep (`schematic` `N=208` to `xlarge` `N=60,434`) plus `TT` / `FF` / `SS` corner sweep on `medium` and `xlarge`.
  - Updated `docs/benchmark_speedup.svg` and `README.md` with ASAP7 results.

### Verified Results (Apple M5 Max, macOS 27.2.1)
- ASAP7 `small` (`N=6,690`): Xyce `KLU` `28.76 s` → **`ACCELERATE` `5.82 s`** (`4.94×` elapsed / `7.88×` LU, **`RMS = 2.36e-16 V`**).
- ASAP7 `medium` (`N=14,178`): Xyce `KLU` `77.87 s` → **`ACCELERATE` `7.06 s`** (`11.0×` elapsed / `19.9×` LU, **`RMS = 2.15e-15 V`**).
- ASAP7 `large` (`N=35,866`): **`16.43 s`** (`R_est=7.74×`, `L2-K 65.5%`, StrongARM `64.9 ps`).
- ASAP7 `xlarge` (`N=60,434`): `TT 30.69 s` / `FF 33.20 s` / `SS 27.30 s` (`L2-K 62.5%–64.0%`, `latches=0`, `singular=0`, StrongARM `PASS` on all corners).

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
