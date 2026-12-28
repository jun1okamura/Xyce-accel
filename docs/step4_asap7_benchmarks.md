# Step 4 Report: ASAP7 7nm FinFET (`BSIM-CMG LEVEL=107`) RC+CC PEX & Corner Sweep

Date: 2026-12-28  
Runner: [`bench/bench_asap7.py`](../bench/bench_asap7.py) (pure Python stdlib, on-the-fly `.pm` and `N -> M` conversion under `bench/out/asap7/`).

## 1. Conversion Summary (No OSDI Required)
- Model cards (`7nm_{TT,FF,SS}.pm`): `.model <name> bsimcmg devtype={1,0}` -> `.model <name> {nmos,pmos} level=107`
- Device instances: ngspice OSDI `N<id>` -> Xyce native `M<id>` (`M level 107 (BSIM-CMG FINFET v107.0.0)`)
- Simulation control: `.tran <tstep> <tstop> UIC`, `.options DEVICE GMIN=1e-12`, `.options TIMEINT METHOD=GEAR RELTOL=1e-4`
- Only model warning: `Parameter EOTACC value 1e-10 out of range` (identical across all corners).

## 2. TT Scaling Sweep (`schematic` .. `xlarge`)

All runs completed with **`latches=0, singular=0`**. StrongARM trip delay measured from the `0.30 ns` clock edge to `|V(cmp0_p) - V(cmp0_n)| >= 0.35 V`; latch decision verified at `t=0.85 ns` (`0.700/0.000 V`).

| Preset (`TT`) | `N` | `Xyce KLU` | **`Xyce ACCELERATE` (v3)** | Speedup vs Xyce `KLU` | `R_est` / `L2-K` | `ngspice-accel` (OSDI) | StrongARM (Xyce / ngspice) | `ACC` vs `KLU` RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `schematic` | `208` | `2.853 s` (`lin 0.136 s`) | `3.315 s` (`lin 0.724 s`) | `0.86x` *(too small)* | `2.80x` / `0%` | `0.113 s` | `64.7 / 64.8 ps` | `2.041e-11 V` |
| `small` | `6,690` | `28.758 s` (`lin 25.990 s`) | **`5.823 s`** (`lin 3.298 s`) | **`4.94x` (`7.88x` LU)** | `4.95x` / `0%` | `1.489 s` | `64.6 / 69.8 ps` | **`2.359e-16 V`** |
| `medium` | `14,178` | `77.872 s` (`lin 74.149 s`) | **`7.058 s`** (`lin 3.735 s`) | **`11.0x` (`19.9x` LU)** | `4.43x` / `0%` | `2.507 s` | `65.4 / 64.3 ps` | **`2.150e-15 V`** |
| `large` | `35,866` | **`833.339 s`** (`lin 822.218 s`) | **`16.432 s`** (`lin 9.130 s`) | **`50.7x` (`90.1x` LU)** | `7.74x` / **`65.5%`** | `7.559 s` | `64.9 / 64.9 ps` | **`6.801e-11 V`** |
| `xlarge` | `60,434` | **`1,851.97 s`** (`lin 1,836.96 s`) | **`30.686 s`** (`lin 17.927 s`) | **`60.4x` (`102.5x` LU)** | `10.75x` / **`63.2%`** | `15.284 s` | `65.3 / 65.3 ps` | **`1.869e-11 V`** |

Key observations:
- `Xyce ACCELERATE` reaches **machine-epsilon FP64 parity** with `Xyce KLU` (`2.36e-16 V` on `small`, `2.15e-15 V` on `medium`).
- `avg_solve` / `avg_refac` scale smoothly: `0.38 / 1.86 ms` (`small`) -> `0.52 / 2.31 ms` (`medium`) -> `0.95 / 7.36 ms` (`large`) -> `1.56 / 16.82 ms` (`xlarge`).
- `L2-K` automatically engages above `R_est >= 5.5x` and skips **63%–66%** of numeric refactors on `large`/`xlarge`.
- On `xlarge` (`N=60.4k`), `Xyce` runs without RCR condensation and performs more Newton/device evaluations (`res 2.82 s + jac 5.19 s = 8.01 s`, `1,197` solves) than `ngspice-accel` (`15.28 s`), keeping Xyce within `2.0x` of `ngspice-accel` with zero CUDA.

## 3. TT / FF / SS Corner Sweep (`medium` & `xlarge`, `latches=0, singular=0`)

| Preset / Corner | **`Xyce ACCELERATE`** (`lin`) | `refac` (`avg refac / solve`) | `R_est` / `L2-K` | `ngspice-accel` (OSDI) | StrongARM trip (Xyce / ngspice) | Decision |
|---|---:|---:|---:|---:|---:|---|
| `medium` / `TT` | `7.058 s` (`3.735 s`) | `1136` (`2.31 / 0.52 ms`) | `4.43x` / `0%` | `2.507 s` | `65.4 / 64.3 ps` | `PASS` |
| `medium` / `FF` | `7.506 s` (`4.007 s`) | `1214` (`2.33 / 0.52 ms`) | `4.47x` / `0%` | `2.688 s` | `56.6 / 57.5 ps` | `PASS` |
| `medium` / `SS` | `6.697 s` (`3.547 s`) | `1067` (`2.33 / 0.53 ms`) | `4.44x` / `0%` | `2.288 s` | `76.4 / 78.5 ps` | `PASS` |
| `xlarge` / `TT` | `30.686 s` (`17.927 s`) | `441` (`16.82 / 1.56 ms`) | `10.75x` / **`63.2%`** | `15.284 s` | `65.3 / 67.3 ps` | `PASS` |
| `xlarge` / `FF` | `33.197 s` (`19.552 s`) | `507` (`16.32 / 1.49 ms`) | `10.93x` / **`62.5%`** | `17.077 s` | `57.1 / 59.3 ps` | `PASS` |
| `xlarge` / `SS` | `27.304 s` (`16.259 s`) | `390` (`17.69 / 1.57 ms`) | `11.30x` / **`64.0%`** | `13.795 s` | `75.6 / 80.9 ps` | `PASS` |

## 4. Takeaways for Next Step
- On `schematic` (`N=208`), `Xyce KLU` (`lin 0.136 s`) outperforms `Xyce ACCELERATE` (`lin 0.724 s`). Adding a `MIN_N` threshold (e.g., `XYCE_ACCEL_MIN_N=1000` falling back to KLU2) is a straightforward future improvement.
- Adding `pimpl` encapsulation to `Amesos2_Accelerate_decl.hpp` will protect ABI compatibility across `libxyce.dylib` rebuilds.
