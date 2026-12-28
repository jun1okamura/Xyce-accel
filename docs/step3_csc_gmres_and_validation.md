# Step 3 Report: Direct CSC Solve, `L2-K` Stale-LU Right-GMRES, AC & ASAP7 Validation

Date: 2026-12-28

## 1. Key Optimizations in `Amesos2::Accelerate` (v3)
File: [accelerate_amesos2_ctx.hpp](../src/accelerate_amesos2_ctx.hpp) & [Amesos2_Accelerate_def.hpp](../src/amesos2/Amesos2_Accelerate_def.hpp)

1. **Cached transposed handle (`fac_t_`)**: Allocated once per `factor_once()` / `numeric()` and freed in `free_fac()`.
2. **Direct CSC non-transposed solve (`symbolic_csr` / `numeric_csr`)**:
   - Profiling revealed Apple Accelerate's transposed triangular solve `SparseSolve(fac_t_, ...)` was **2.83× slower** than non-transposed `SparseSolve(fac_, ...)` on `large` (`2.60 ms` vs `0.92 ms`).
   - Building CSC once via a `csc_to_csr_` gather map during `symbolic_csr()` dropped `avg solve` to **`0.55 ms` (`medium`)** and **`0.92 ms` (`large`, beating `ngspice-accel`'s `0.98 ms`)**, raising `R_est` from `2.58×` to **`7.27×`**.
3. **Stale-LU Right-GMRES (`L2-K`, CGS2) with auto `R_est` gating**:
   - Defers `SparseRefactor` when `R_est >= 5.5×` (configurable via `XYCE_ACCEL_GMRES=0|1`, `XYCE_ACCEL_GMRES_MAX`, `XYCE_ACCEL_GMRES_RTOL=1e-8`).
   - Automatically keeps smaller/medium circuits (`medium`: `R_est=4.90×`) on direct LU and engages `L2-K` on `large` (`R_est=7.27×`), cutting refactors by **59.3%** (`639 -> 260`).

## 2. Benchmark Progression (Default Env, Zero Flags)

| Preset | Config | `avg solve` | `R_est` | `refac` | Linear Solve | Elapsed | vs Stock `KLU` |
|---|---|---:|---:|---:|---:|---:|---:|
| `medium` (`N=14.1k`) | `Xyce KLU` | — | — | `768` | `51.141 s` | `53.717 s` | `1.0x` |
| `medium` | `v1/v2` (`fac_t_`, `GMRES=0`) | `0.82 ms` | `3.44x` | `767` | `3.345 s` | `6.647 s` | `8.1x` |
| `medium` | **`v3` CSC (auto)** | **`0.57 ms`** | **`4.90x`** | `767` | **`3.132 s`** | **`6.442 s`** | **`8.3x` (`16.3x` LU)** |
| `large` (`N=35.6k`) | `Xyce KLU` | — | — | — | — | `>240.0 s` | `1.0x` |
| `large` | `ngspice-accel` | `0.98 ms` | `7.74x` | `238` | `5.391 s` | `8.338 s` | `>28.8x` |
| `large` | `v2` (`fac_t_`, `GMRES=0`) | `2.60 ms` | `2.58x` | `639` | `6.621 s` | `11.821 s` | `>20.3x` |
| `large` | `v3` CSC (`GMRES=0`) | `0.92 ms` | `7.31x` | `639` | `5.611 s` | `11.001 s` | `>21.8x` |
| `large` | **`v3` CSC (auto `L2-K`)** | **`0.92 ms`** | **`7.27x`** | **`260`** | **`5.268 s`** | **`10.426 s`** | **`>23.0x`** |

Note: On `large`, `Amesos2::Accelerate` linear solve (`5.268 s`) is **faster than `ngspice-accel` (`5.391 s`)**.

## 3. Correctness & Feature Validation
- **Waveform RMS (`medium` & `large`)**:
  - `medium v3 g0 vs KLU2`: `rms = 3.630e-09 V`, `max = 6.614e-08 V`
  - `medium v3 g1 vs KLU2`: `rms = 9.068e-09 V`, `max = 2.212e-07 V`
  - `large v3 g1 vs v1`: `rms = 1.195e-09 V`, `max = 2.118e-08 V`
- **AC Analysis (`LINSOL-AC TYPE=ACCELERATE`, 101 pts)**:
  - `GMRES=0`: `max|dVM| = 0.000e+00`, `max|dVP| = 0.000e+00 deg` (bit-exact vs `KLU`)
  - (With `R_est >= 5.5x` default threshold, small AC matrices automatically stay on direct LU.)
- **ASAP7 7nm FinFET Native `BSIM-CMG LEVEL=107`**:
  - Converted `7nm_TT.pm` `.model ... bsimcmg devtype={1,0}` -> `.model ... {nmos,pmos} level=107`.
  - Runs natively as `M level 107 (BSIM-CMG FINFET v107.0.0)` (`EOTACC=1e-10` range warning only).
  - Inverter chain (`ACCELERATE` vs `KLU`): **`rms = 7.586e-18 V`**, **`max = 9.824e-17 V`**.

## 4. OpenMPI `5.0.11` PMIx Root Cause Isolation
- Minimal 6-line C test (`MPI_Init` -> `printf` -> `MPI_Finalize`) under `/opt/homebrew/bin/mpirun -np 2` segfaults (`RC=139`) in `libpmix.2.dylib` (`_iofdeliver` / `PMIx_Finalize`), while `/opt/homebrew/bin/mpirun -np 2 /bin/hostname` exits `0`.
- Conclusion: Homebrew `open-mpi 5.0.11` / `pmix` runtime issue on macOS `27.2.1` (`arm64`), **independent of Xyce and `Amesos2::Accelerate`**.
- Mitigation options for Step 4: test Homebrew `mpich` or build OpenMPI without external PMIx / test outside sandbox.

## 5. Status of Follow-up Items
1. ~~Port full `gen_asap7_pex_bench.py` (`medium` / `large` StrongARM + 7nm RC+CC PEX) to Xyce native `BSIM-CMG LEVEL=107`~~ — **Done** in [`step4_asap7_benchmarks.md`](step4_asap7_benchmarks.md) (`v0.2.0`).
2. ~~Benchmark `xlarge` (`N ≈ 60k`) where `L2-K` speedup grows even further~~ — **Done** in [`step4_asap7_benchmarks.md`](step4_asap7_benchmarks.md) (`R_est = 10.75–11.30x`, `L2-K = 62.5–64.0%`).
3. Add `XYCE_ACCEL_MIN_N` automatic fallback to `KLU2` for tiny circuits (e.g., ASAP7 `schematic`, `N=208`).
4. Add `pimpl` encapsulation to `Amesos2_Accelerate_decl.hpp` so future internal edits never change ABI size across `libxyce.dylib`.
5. Evaluate `mpich` or updated `open-mpi`/`pmix` for multi-rank MPI scaling.
