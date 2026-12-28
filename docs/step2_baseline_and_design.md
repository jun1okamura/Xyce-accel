# Step 2 Report: Trilinos 16.1.0 / Xyce 7.10.0 Baseline Build & `Amesos2::Accelerate`

Date: 2026-12-28  
Host: Apple M5 Max (18 cores / 64 GB), macOS `27.2.1` (`arm64`), CommandLineTools SDK `26.2`, Apple clang `17.0.0`, GCC `16.2.0` (`gfortran` / `mpifort`), OpenMPI `5.0.11`, Homebrew `libomp 23.1.5` / `bison 3.8.2` / `flex 2.6.4_2` / `suite-sparse 7.14.1` / `fftw 3.3.11`.

## 1. Completed Builds & Artifacts
- **ngspice-accel**: Rebuilt with new prefix confirmed (`printf 'quit\n' | /Users/okamura/.local/bin/ngspice-accel -p` emits zero `spinit` warnings).
- **Trilinos `16.1.0`** (`/Users/okamura/Local_build/zyce-deps/install-trilinos`):
  - Script: [build_trilinos_macos.sh](file:///Users/okamura/Dropbox/EDA/zyce-accel/scripts/build_trilinos_macos.sh)
  - Shared libs (`BUILD_SHARED_LIBS=ON`), C++17, `Accelerate.framework` (BLAS/LAPACK), SuiteSparse `AMD`, `libomp` (Kokkos `OPENMP;SERIAL`), OpenMPI (`Zoltan`, `Isorropia`), `Amesos_KLU`, `Amesos2` (`KLU2`, `Basker`, `ShyLU_NodeBasker`, **`Accelerate`**).
  - Key macOS build fixes captured in script/patches:
    1. `Trilinos_ENABLE_Fortran=ON` with `mpifort`, `-fallow-argument-mismatch -std=legacy`, and `export SDKROOT="$(xcrun --show-sdk-path)"` (required by `EpetraExt_BUILD_BTF=ON` routines `genbtf.f` / `mattrans.f`).
    2. `-DF77_FUNC_="(name,NAME) name ## _"` to match Homebrew GCC 16.2.0 single-underscore mangling (`az_fnroot_` etc.) instead of TriBITS' legacy Apple double-underscore default.
    3. `-DCMAKE_SHARED_LINKER_FLAGS="-L/opt/homebrew/opt/libomp/lib -lomp"` / `-DCMAKE_EXE_LINKER_FLAGS=...` because `libtrilinosss` compiles with OpenMP flags without listing `OpenMP::OpenMP_C`.
    4. [trilinos-16.1-aztecoo-fortran-disabled.patch](file:///Users/okamura/Dropbox/EDA/zyce-accel/patches/trilinos-16.1-aztecoo-fortran-disabled.patch) (also fixes `FORTRAN_DISABLED` C builds if ever needed).
- **Xyce `7.10.0`** (`/Users/okamura/Local_build/zyce-deps/install-xyce`):
  - Script: [build_xyce_macos.sh](file:///Users/okamura/Dropbox/EDA/zyce-accel/scripts/build_xyce_macos.sh)
  - Capabilities verified: MPI, ADMS (`BSIM-CMG` levels `107`/`108`/`110`/`111`), FFTW, Reaction parser, C++17, `Amesos2` (`Basker`, `KLU2`, **`Accelerate`**).

## 2. `Amesos2::Accelerate` Backend Implementation (v1)
- Core FP64 context: [accelerate_amesos2_ctx.hpp](file:///Users/okamura/Dropbox/EDA/zyce-accel/src/accelerate_amesos2_ctx.hpp)
  - IEEE-754 **FP64** `SparseFactorizationLUUnpivoted -> LUSPP -> LUTPP` auto-latch + parallel `SparseOrderMTMetis` (macOS 26.0+, fallback `METIS`/`AMD`).
  - Supports both `double` and `std::complex<double>` (`SparseMatrixStructureComplex` / `__SPARSE_double_complex`).
  - Zero CUDA / Zero Metal GPU FP32 LU emulation.
  - Zero-copy CSR-as-CSC-transpose on single-proc (`single_proc_optimization()`), using `SparseGetTranspose` with explicit `SparseCleanup` and column-by-column `DenseVector` solves to avoid Accelerate's `nrhs > 1` transpose bug.
  - Env controls: `XYCE_ACCEL_ORDER=mtmetis|metis|amd|default`, `XYCE_ACCEL_PIVOT=unpiv|spp|tpp`, `XYCE_ACCEL_VERBOSE=0|1`.
- Glue files archived in `src/amesos2/` and patches:
  - [trilinos-16.1-amesos2-accelerate.patch](file:///Users/okamura/Dropbox/EDA/zyce-accel/patches/trilinos-16.1-amesos2-accelerate.patch)
  - [xyce-7.10-amesos2-accelerate.patch](file:///Users/okamura/Dropbox/EDA/zyce-accel/patches/xyce-7.10-amesos2-accelerate.patch)

## 3. Benchmark Results (Pure Python stdlib: `bench/bench_pex.py`)

### `medium` (`N = 14,118`, `MOS=64`, `R=27,368`, `C=29,503`, `tstop=2.0 ns`)
| Simulator / Solver | Wall / Elapsed | Linear Solve | % of Total | Accuracy / Notes |
|---|---:|---:|---:|---|
| `ngspice-47` (Homebrew KLU) | `61.805 s` | `59.323 s` | `96.0%` | reference (`57.985 s` fac, `1.338 s` solve) |
| `ngspice-accel` (Accelerate + L2W/L2K) | **`4.708 s`** | `3.561 s` | `75.6%` | `13.1x` vs `ngspice-47`, `rms=2.467e-3 V` vs `ngspice-47` |
| `Xyce 7.10.0` `KLU` | `53.914 s` (`53.717 s` elap.) | `51.141 s` | `95.2%` | `373` steps, `10` rej, `768` solves |
| `Xyce 7.10.0` `KLU2` | `54.677 s` (`54.470 s` elap.) | `51.790 s` | `95.0%` | `vs KLU rms=2.206e-9 V` |
| `Xyce 7.10.0` `SHYLU_BASKER` (1T) | `49.282 s` | `47.376 s` | `96.1%` | 8T asserts: needs METIS/Scotch |
| `Xyce 7.10.0` **`ACCELERATE`** | **`6.642 s`** elap. (`6.833 s` warm) | **`3.350 s`** | `50.2%` | **`8.1x` end-to-end / `15.3x` LU vs `KLU`**, `vs KLU2 rms=3.117e-9 V` |

`Amesos2-Accelerate` `medium` breakdown: `sym=47.4 ms`, `fac=4.0 ms`, `refac=767 (2159.4 ms, avg=2.82 ms)`, `solve=768 (630.7 ms, avg=0.82 ms)`, `latches=0`, `singular=0`.

### `large` (`N = 35,575`, `MOS=64`, `R=69,932`, `C=79,413`, `tstop=1.8 ns`)
| Simulator / Solver | Wall / Elapsed | Linear Solve | Speedup vs KLU |
|---|---:|---:|---:|
| `ngspice-47` (Homebrew KLU) | `> 240.0 s` (timeout) | — | `1x` |
| `ngspice-accel` (Accelerate + L2W/L2K) | **`8.338 s`** | `5.391 s` | `> 28.8x` |
| `Xyce 7.10.0` **`ACCELERATE`** | **`11.070 s`** (`10.835 s` elap., `33.5 s` CPU) | **`6.417 s`** | **`> 21.7x`** |
| `Xyce 7.10.0` `KLU` | `> 240.0 s` (timeout) | — | `1x` |

`Amesos2-Accelerate` `large` breakdown: `sym=112.2 ms`, `fac=9.6 ms`, `refac=639 (4308.6 ms, avg=6.74 ms)`, `solve=640 (1656.5 ms, avg=2.59 ms)`, `latches=0`, `singular=0`.  
`ngspice-accel` vs `Xyce ACCELERATE` waveform diff: `rms=4.676e-3 V` (expected due to BSIM4 `4.6.1` vs `4.8.2` + `pbswgs` clamp + different Gear timestep counts).

## 4. Known Issues & Next Optimizations (Step 3)
1. **Cache `fac_t_ = SparseGetTranspose(fac_)`** in `AccelerateLUCtx::numeric()` instead of creating/cleaning it on every `solve()` call (expected to cut `large` solve time from `~1.66 s` down toward `~0.6–0.7 s` — matching `ngspice-accel`'s `0.98 ms/solve`).
2. **Stale-LU Right-GMRES (`L2-K`) & Woodbury (`L2-W`)** in `Amesos2::Accelerate`: on `large`, `ngspice-accel` eliminated 72.5% of full refactors (`866 -> 238`), cutting total refactor time from `4.31 s` down to `1.80 s`.
3. **OpenMPI `5.0.11` PMIx segfault (`np > 1`)**: `mpirun -np 2 /bin/hostname` exits `0`, whereas `mpirun -np 2 Xyce -v` crashes in `libpmix.2.dylib` (`_iofdeliver` / `PMIx_Finalize`). Needs investigation (OpenMPI 5.0.11 PMIx/libomp/macOS 27 interaction or MPICH alternative).
4. **ASAP7 7nm FinFET comparison**: Convert `ngspice-accel/bench/asap7_osdi/asap7_env/models/7nm_{TT,FF,SS}.pm` to Xyce native `BSIM-CMG` (`LEVEL=107`) and benchmark device load + `ACCELERATE` LU.
5. **Complex Double validation**: Test `Amesos2::Accelerate` on `.ac` / `.hb` decks (verifying adjoint `SparseGetTranspose` `nrhs > 1` safety).
