# Contributing to `zyce-accel`

Thank you for your interest in improving `zyce-accel`!

## Scope & License

- This repository focuses on **native macOS / Apple Silicon acceleration** for **Xyce `7.10.0` / Trilinos `16.1.0` (`Amesos2`)** using `Accelerate.framework` FP64 sparse solvers — with **zero CUDA** and **zero Metal GPU emulation**.
- Because Xyce is GPLv3, all code and patches in this repository are licensed under **GPL-3.0-or-later** (distinct from the BSD-3-Clause `ngspice-accel` repository).

## Local Build & Verification

```bash
# Build Trilinos 16.1.0 (with Amesos2::Accelerate) and Xyce 7.10.0
./scripts/build_trilinos_macos.sh
./scripts/build_xyce_macos.sh

# Pure-stdlib CMOS RC-PEX benchmark & RMS parity suite (no numpy required)
python3 ./bench/bench_pex.py --presets medium large --xyce-solvers KLU KLU2 ACCELERATE --mpi-ranks 1

# Pure-stdlib ASAP7 7nm FinFET (native BSIM-CMG LEVEL=107) PEX & corner sweep
python3 ./bench/bench_asap7.py --presets schematic small medium large xlarge --corners tt
python3 ./bench/bench_asap7.py --presets medium xlarge --corners tt ff ss --xyce-solvers ACCELERATE
```

## Guidelines

1. **Pure stdlib in benchmark/verification scripts**: Default macOS `python3` environments may lack `numpy`; avoid adding required Python dependencies.
2. **Verify accuracy alongside speed**: Always report waveform `RMS` / `max|dV|` (or `max|dVM|` / `max|dVP|` for `.ac`) against stock `KLU` / `KLU2`.
3. **Do not commit generated artifacts or proprietary PDKs**: Keep `.dat`, `.prn`, `.raw`, `.log`, `.cir`, `.pm`, `.dylib`, `build/`, and `bench/out/` out of git.
4. **Pull requests**: Include your macOS version, Apple Silicon chip, exact build flags, and before/after benchmark numbers.
