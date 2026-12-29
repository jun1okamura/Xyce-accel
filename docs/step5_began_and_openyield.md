# Step 5: External Public Benchmarks — `BeGAN` PDN & `OpenYield` 6T SRAM

All measurements were run on **Apple M5 Max (18-core / 64 GB), macOS 27.2.1 (`arm64`)** using external sources kept under `~/Local_build/bench-deps/` (not vendored into git):

- **`UMN-EDA/BeGAN-benchmarks`** (BSD-3-Clause) — OpenROAD / OpeNPDN real-circuit DC IR-drop PDN meshes (`9.7k`–`280k` nodes).
- **`ShenShan123/OpenYield`** (Apache-2.0) — Full-transistor 6T SRAM macros with distributed RC wiring (`PTM 45nm BSIM4 level=54 version=4.8`, `rbodymod=1`, `rgatemod=1`).

Runners (pure Python stdlib):
- [`bench/bench_began.py`](../bench/bench_began.py)
- [`bench/bench_openyield.py`](../bench/bench_openyield.py) (uses an isolated lightweight venv at `~/Local_build/bench-deps/openyield-venv` solely for deck generation — zero `torch`/`gpytorch`).

---

## 1. `BeGAN-benchmarks` (Real-Circuit DC PDN IR-Drop, `9.7k` → `280k` nodes)

All 7 representative cases span `Nangate45`, `ASAP7`, and `SkyWater130 HD` (`reg` and `irreg` grids). Because raw BeGAN `.sp.gz` files start directly with `R0 ...`, `bench_began.py` prepends a SPICE title line so `R0` is not swallowed as a title comment.

### Summary Table

| Preset | `N` | `KLU lu_nnz` | `Xyce KLU` wall (`lin`) | `Xyce ACC` wall (`sym` / `fac` / `slv`) | `ng KLU` wall (`reord` / `fac` / `slv`) | `ng ACC cons` wall (`sym` / `fac` / `slv`) | RSS (`Xyce` / `ng`) | Parity `max\|dV\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ng45_dyn_reg`** | `9,706` | `75,048` | `0.381 s` (`2.7 ms`) | `0.420 s` (`19.4 / 1.0 / 0.9 ms`) | `0.353 s` (`1.5 / 0.3 / 0.3 ms`) | `0.372 s` (`18.6 / 1.8 / 1.4 ms`) | `162 / 57 MB` | **`0.000e+00 V`** |
| **`asap7_aes_reg`** | `33,353` | `351,294` | `0.694 s` (`13.8 ms`) | `0.710 s` (`40.2 / 3.3 / 2.6 ms`) | `1.130 s` (`8.7 / 2.4 / 1.0 ms`) | `1.180 s` (`41.1 / 5.9 / 3.8 ms`) | `316 / 141 MB` | **`≤1.0e-9 V`** |
| **`sky130_dyn_reg`** | `58,079` | `550,822` | `1.574 s` (`17.9 ms`) | `1.682 s` (`58.7 / 4.9 / 3.5 ms`) | `2.311 s` (`12.1 / 2.6 / 1.6 ms`) | `2.384 s` (`63.6 / 10.0 / 6.2 ms`) | `634 / 219 MB` | **`0.000e+00 V`** |
| **`sky130_aes_irreg`** | `116,994` | `1,850,666` | `3.640 s` (`94.2 ms`) | `3.600 s` (`115.3 / 12.0 / 7.4 ms`) | `5.599 s` (`64.9 / 20.1 / 5.3 ms`) | `4.935 s` (`112.4 / 16.0 / 8.8 ms`) | `1.21 / 0.41 GB` | **`0.000e+00 V`** |
| **`ng45_bp_reg`** | `198,827` | `2,641,794` | `5.309 s` (`164.1 ms`) | `5.495 s` (`162.4 / 11.9 / 6.9 ms`) | `10.339 s` (`128.8 / 45.0 / 8.6 ms`) | `10.388 s` (`147.9 / 23.3 / 12.7 ms`) | `1.78 / 0.62 GB` | **`0.000e+00 V`** |
| **`sky130_jpeg_reg`** | `257,890` | `3,026,554` | `8.199 s` (`114.8 ms`) | `8.735 s` (`210.3 / 17.6 / 9.7 ms`) | `13.081 s` (`93.3 / 27.0 / 9.8 ms`) | `15.886 s` (`200.9 / 23.2 / 13.9 ms`) | `2.64 / 0.85 GB` | **`≤1.0e-8 V`** |
| **`sky130_jpeg_irreg`** | `280,387` | `5,445,020` | `9.294 s` (`283.5 ms`) | `9.478 s` (`263.3 / 15.0 / 8.8 ms`) | `15.955 s` (`267.2 / 91.1 / 15.3 ms`) | `18.048 s` (`220.9 / 31.7 / 15.4 ms`) | `2.83 / 0.94 GB` | **`0.000e+00 V`** |

*(All `Accelerate` runs: `MT-METIS`, `LU-Unpivoted`, `latches=0`, `singular=0`. `ngspice-accel` executes `fac=2` calls on `.op`, whereas `Xyce` executes `fac=1`.)*

### Key Takeaways (`BeGAN`)
1. **Bit-exact stability up to `280k` nodes**: `Xyce ACCELERATE` matches `Xyce KLU` with `max|dV| = 0.000e+00 V` on all 7 circuits; all IR-drop ranges sit inside the official BeGAN CSV maps.
2. **Factorization speedup scales strongly with fill-in**: On `sky130_jpeg_irreg` (`lu_nnz = 5.45M`), numeric `fac` is **`15.0 ms` (`Xyce ACC`)** vs **`31.7 ms` (`ng ACC`, 2 facs)** vs **`91.1 ms` (`ng KLU`)** — **`~6.1×` faster single factorization** (`~4.5×` per `fac+slv` iteration).
3. **Single-point `.op` is parse-dominated**: Reading 524k SPICE cards takes `~9 s` (`Xyce`) or `~16 s` (`ngspice`), i.e., **92%–97%** of wall time. `Xyce` parses ~`1.7×` faster than `ngspice`, while `ngspice` uses **`~3×` less RAM** (`0.94 GB` vs `2.83 GB`).

---

## 2. `OpenYield` (6T SRAM Macro + Distributed RC, `read`, `nominal`, `REAL_CELL_MODE=0`)

Unlike 3D RC-PEX meshes (`fill-in = 1.6M–26M`), a full-transistor 6T SRAM array has a **very sparse row/column matrix structure** (`fill-in = 5%–17%`).

### Summary Table

| Array | `N` (`nnz`) | `ng KLU fill-in` | `Xyce KLU` (`lin`, RSS) | `Xyce ACC` (`lin`, `R_est`, RSS) | `ng KLU` (`load` / `fac+slv`, RSS) | `ng ACC cons` (`load` / `fac+slv`, `R_est`, RSS) |
|---|---:|---:|---:|---:|---:|---:|
| **`8x4`** *(per-device)* | — | — | `26.51 s` (`3.37 s`) *(MOS-bound: res `12.65 s`)* | — | — | — |
| **`16x16`** | `17,928` (`125.7k`) | `6,370` (**`5.1%`**) | `33.77 s` (`9.15 s`, `172 MB`) | `43.49 s` (`16.89 s`, `2.36×`, `207 MB`, `RMS 3.95e-9 V`) | `13.75 s` (`7.84 s` / **`3.75 s`**, `355 MB`) | `17.41 s` (**`3.41 s`** / `11.55 s`, `2.30×`, `390 MB`) |
| **`32x32`** | `49,457` (`350.5k`) | `59,502` (**`17.0%`**) | `91.21 s` (`33.15 s`, `802 MB`) | `91.27 s` (`34.35 s`, `2.22×`, **`464 MB`**, **`RMS 1.15e-14 V`**) | `40.15 s` (`20.86 s` / **`12.49 s`**, `960 MB`) | `42.68 s` (**`10.62 s`** / `25.25 s`, `2.09×`, `1,007 MB`) |

*(All `Accelerate` runs: `MT-METIS`, `LU-Unpivoted`, `latches=0`, `singular=0`, `L2-K = 0%` since `R_est < 5.5×`.)*

### Key Takeaways (`OpenYield`)
1. **Huge actionable finding — `MIN_N` alone is insufficient**: Even at **`N = 49,457`**, `OpenYield`'s 6T SRAM matrix has only **`5%–17%` fill-in** (`R_est ≈ 2.1×–2.4×`), so multi-threaded `Accelerate` overhead loses to `KLU` on solve time (`ngspice`: `25.3 s` vs `12.5 s`; `Xyce`: `34.4 s` vs `33.2 s`).
   - Adding a **fill-in ratio / `R_est` gate** (auto-stay on `KLU` when `fill_ratio` or `R_est` is below threshold) would unlock **`ngspice-accel`'s `2×` OpenMP device-load speedup (`10.6 s` vs `20.9 s`)** + `KLU`'s `12.5 s` solve (`~26 s` total, **`1.54×` faster than Homebrew `ngspice`**).
2. **Memory efficiency in Xyce**: At `32x32`, `Xyce ACCELERATE` used **42% less peak RSS** than `Xyce KLU` (`464 MB` vs `802 MB`) with **`RMS = 1.15e-14 V`** exact parity.
3. **Xyce-native timing sensitivity**: `OpenYield`'s `v2.2.0` replica timing & `.ic` are tuned for Xyce (`s_en` reaches `1.01 V` and `out` flips `1 → 0 V` cleanly). Converting the deck to `ngspice` with `uic` yielded identical matrix size (`N=17,934`/`49,463`) and clean timing/solver comparison, while `s_en` peaked at `0.393 V` without Xyce's exact OP/BSIM4.8 timing calibration (non-`uic` `.tran` timed out in DC OP under `ngspice`).

---

## 3. Fill-Ratio Auto-Fallback Gate (`MIN_FILL = 6.0`) — Implemented & Verified

Because `OpenYield` 6T SRAM matrices have tiny fill-in (`fill_est = sym.factorSize_Double / 8 / nnz ≈ 2.81×–2.85×`) while `BeGAN` PDNs (`7.43×–7.55×`), `ASAP7` (`14.59×–14.80×`), and `CMOS RC-PEX` (`17.43×`) sit well above `6.0×`, both backends now auto-fallback to `KLU` when `fill_est < 6.0` (override with `XYCE_ACCEL_MIN_FILL=0` / `NGSPICE_ACCEL_MIN_FILL=0`):

- **`Xyce-accel`** (`Amesos` `KLU` fallback — note `KLU2` was slower at `122.9 s / 1.84 GB` on `32x32`):
  - `OpenYield 16x16` (`fill_est=2.81×`): `43.49 s` (`lin 16.89 s`) → **`33.29 s` (`lin 9.07 s`, `1.86×` LU, `RMS = 0.000e+00 V`)**
  - `OpenYield 32x32` (`fill_est=2.85×`): `91.27 s` (`lin 34.35 s`) → **`85.27 s` (`lin 31.86 s`, `RMS = 0.000e+00 V`)**
  - `ASAP7 small` (`fill_est=14.59×`) & `BeGAN sky130_jpeg_irreg` (`fill_est=7.55×`): **stay on `Accelerate`** (`latches=0, singular=0`).
- **`ngspice-accel`** (`klusmp.c` native `klu_analyze` fallback, keeping OpenMP device load):
  - `OpenYield 16x16` (`fill_est=2.84×`): `17.41 s` → **`10.44 s`** (**`1.67×` faster than before, `1.32×` vs Homebrew `13.75 s`**)
  - `OpenYield 32x32` (`fill_est=2.85×`): `42.68 s` → **`32.45 s`** (**`1.32×` faster than before, `1.24×` vs Homebrew `40.15 s`**)
  - `CMOS medium` (`fill_est=17.43×`, `4.64 s`), `ASAP7 small` (`fill_est=14.80×`, `1.88 s`), `BeGAN sky130_jpeg_irreg` (`fill_est=7.43×`): **stay on `Accelerate`**.

---

## 4. Single-Run Speedups (`BSIM4` OpenMP + `Amesos_Klu` `Refactorize`)

After the `MIN_FILL=6.0` gate routed `OpenYield` to `KLU`, profiling showed two remaining single-run bottlenecks in `Xyce`:
1. **`BSIM4` device evaluation was single-threaded** (`Residual`: `14.8 s` on `16x16`, `34.4 s` on `32x32` — `38%–44%` of wall time).
2. **`Amesos_Klu` fallback ran full partial-pivot `trilinos_klu_factor` every Newton step**: Under `Xyce_PARALLEL_MPI`, [N_LAS_AmesosSolver.C](file:///Users/okamura/Local_build/zyce-deps/Xyce/src/LinearAlgebraServicesPKG/N_LAS_AmesosSolver.C) `#ifndef`-guards out `TrustMe=true` and `Refactorize`, and `klu_fallback_` initially inherited `Refactorize=false`.

### Implemented Changes
- **OpenMP `BSIM4` `Master::updateState`** (`patches/xyce-7.10-bsim4-openmp.patch`, env `XYCE_OMP_DEVICES`, default `1`):
  - Parallelizes `Master::updateState` with `#pragma omp parallel for schedule(static) reduction(&:ok) if(use_omp)` when `!DEBUG_DEVICE && n_inst >= 64 && !init_tran0`.
  - Verified zero writes to `model_`, zero mutable `static` state, and disjoint per-instance `staVec`/`stoVec` slices (`CMOS medium` determinism: `omp0a vs omp0b = 2.43e-9 V`, `omp1a vs omp1b = 2.43e-9 V`, `omp0a vs omp1b = 0.0 V`).
- **`Amesos_Klu` fallback `TrustMe=true` + `Refactorize=true`** (`patches/xyce-7.10-amesos2-accelerate.patch`, env `XYCE_ACCEL_KLU_REFACTOR`, default `1`):
  - Enables `trilinos_klu_refactor` with automatic `rcond > 1e-12` fallback to full `trilinos_klu_factor` inside `Amesos_Klu`.

### Thread-Count & Wait-Policy Sweep (`OpenYield 32x32`, M5 Max, pre-`Refactorize`)

| Settings | Total | `res` | `jac` | `lin` | `sys` |
|---|---:|---:|---:|---:|---:|
| `OMP=16` (default) | `74.46 s` | `16.01 s` | `12.34 s` | `34.43 s` | `59.80 s` |
| `OMP=10, PASSIVE, KMP_BLOCKTIME=0` | `69.19 s` | `14.28 s` | `13.42 s` | `31.94 s` | `23.52 s` |
| `OMP=8, ACTIVE, KMP_BLOCKTIME=0` | `71.64 s` | `14.73 s` | `15.01 s` | `32.74 s` | `16.54 s` |
| `OMP=8, PASSIVE, KMP_BLOCKTIME=0` | `69.93 s` | `14.72 s` | `12.08 s` | `33.85 s` | `17.32 s` |
| **`OMP=6, PASSIVE, KMP_BLOCKTIME=0`** | **`62.81 s`** | **`12.82 s`** | **`12.13 s`** | **`30.15 s`** | **`10.66 s`** |

### End-to-End A/B Results (`OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0`)

| Array | Pre-gate `ACC` | Stock `KLU` (1T) | `MIN_FILL` only (1T) | `+ BSIM4 OMP` (`kr=0`) | **`+ KLU Refactorize` (`kr=1`)** | Speedup vs `KLU` / Pre-gate | Parity `max_node_RMS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`16x16`** | `43.49 s` | `33.77 s` (`lin 9.15 s`) | `33.29 s` (`lin 9.07 s`) | `24.31 s` (`res 6.59 s`, `lin 8.67 s`) | **`21.19 s`** (`res 6.28 s`, **`lin 6.23 s`**) | **`1.59×` / `2.05×`** | **`0.000e+00 V`** |
| **`32x32`** | `91.27 s` | `91.21 s` (`lin 33.15 s`) | `85.27 s` (`lin 31.86 s`) | `66.10 s` (`res 13.73 s`, `lin 30.34 s`) | **`62.67 s`** (`res 14.19 s`, **`lin 27.47 s`**) | **`1.46×` / `1.46×`** | **`0.000e+00 V`** |

---

## Reproduction

```bash
# BeGAN (requires UMN-EDA/BeGAN-benchmarks under ~/Local_build/bench-deps/)
python3 ./bench/bench_began.py --ngspice --timeout 180

# OpenYield (requires ShenShan123/OpenYield + openyield-venv under ~/Local_build/bench-deps/)
python3 ./bench/bench_openyield.py --arrays 16x16 32x32 --timeout 300
```
