# Step 6 Summary: Single-Run Optimization Findings & Next Steps

Date: 2026-12-29  
Hardware: Apple M5 Max (18C / 64 GB), macOS 27.2.1 (`arm64`)

## 1. What Worked (Verified & Merged)

| Commit | Change | Result | Parity |
|---|---|---|---|
| `fefe4d2` | `XYCE_ACCEL_MIN_FILL=6.0` auto-fallback to Amesos `KLU` | `OpenYield 16x16`: `43.49 → 33.29 s`; `32x32`: `91.27 → 85.27 s`; `BeGAN`/`ASAP7` stay on Accelerate | `RMS = 0.000e+00 V` |
| `10c2caa` | OpenMP `BSIM4` `Master::updateState` (`XYCE_OMP_DEVICES=1`) + `Amesos_Klu` fallback `TrustMe=true` / `Refactorize=true` (`XYCE_ACCEL_KLU_REFACTOR=1`) | `OpenYield 16x16`: `33.29 → 21.19 s` (**`1.59×` vs KLU, `2.05×` vs pre-gate**); `32x32`: `85.27 → 62.67 s` (**`1.46×` vs KLU**) | `RMS = 0.000e+00 V` |
| `5fbd78b` | `XYCE_ACCEL_MIN_N=1000` auto-fallback to Amesos `KLU` (skips Accelerate init) | `ASAP7 schematic_tt` (`N=208`): `Linear Solve 0.724 → 0.123 s` (**`5.9×` LU**) | `rc=0` |

### Key Tuning Findings
- **M5 Max OpenMP sweet spot** (`OpenYield 32x32`, `BSIM4` `Master::updateState`): `OMP_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0` (`62.81 s`, `sys=10.66 s`) outperformed `8T` (`69.93 s`), `10T` (`69.19 s`), and default `16T` (`74.46 s`, `sys=59.80 s`).
- **Thread-safety proof**: `N_DEV_MOSFET_B4.C` has zero writes to `model_` and zero mutable `static` state; `CMOS medium` (`64` MOS) determinism matched baseline (`omp0a vs omp0b = 2.43e-9 V`, `omp0a vs omp1b = 0.0 V`).
- **Multi-domain solver selection**: `MIN_N=1000` + `MIN_FILL=6.0` cleanly separates tiny circuits (`schematic`), ultra-sparse 6T SRAM arrays (`OpenYield`, `fill_est ≈ 2.81×–2.85×`), and fill-heavy RC-PEX / PDN meshes (`BeGAN` `7.49×`, `ASAP7` `14.55×`, `CMOS` `17.0×`).

## 2. What Did Not Work / Was Rejected

- **Relaxing `Amesos_Klu` `RcondThreshold` (or setting `0.0`)**:
  - Profiling `Amesos_Klu` on `OpenYield 32x32` showed `storage_opt=1` (zero-copy already active), `refac=5,460 (13.80 s, fail=0)`, `rcond=5,460 (0.13 s, zero=0)`, `solve=5,461 (2.22 s)`, and **`piv_fac=1,383 (9.44 s, 35.9% of lin)`**.
  - `trilinos_klu_rcond` itself cost only `0.5%–0.8%` (`52–134 ms`).
  - Relaxing `RcondThreshold` from `1e-12` to `1e-16` barely moved `piv_fac` (`1,383 → 1,373`), and on `16x16` `1e-18` still triggered `1,163` (`19.8%`). Disabling `rcond` (`0.0`) failed with `rc=1`.
  - Root cause is real near-singular / extreme-value pivots (or `NaN` `rcond`) on `20%–25%` of steps, not `rcond` call overhead.
- **`KLU2` fallback**: On `OpenYield 32x32`, `KLU2` ran in `122.9 s / 1.84 GB` (slower and `2.3×` more RAM than Amesos1 `KLU`).

## 3. Recommended Next Steps (Open)

1. **Gather-by-destination parallel `BSIM4` `Master::loadDAEMatrices` (`12.74 s` on `OpenYield 32x32`)** — currently sequential scatter into `*mi.f_*Ptr`.
2. **Investigate `piv_fac` root cause (`9.44 s` on `OpenYield 32x32`)** — inspect actual failing `rcond` values (tiny vs `NaN`) and test `ScaleMethod_` / column-oriented `A` vs `A^T` (`trilinos_klu_tsolve`).
3. **MPICH build** to bypass Homebrew `open-mpi 5.0.11` PMIx exit crash (`np > 1`) and unlock distributed device evaluation.
4. **RCR condensation pre-pass** for RC-PEX workloads (`ASAP7 xlarge` `lin 17.93 s`) and **`L2-W` Woodbury** port to `Amesos2::Accelerate`.
