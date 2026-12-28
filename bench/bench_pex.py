#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-stdlib PEX benchmark runner comparing:
  - Homebrew ngspice-47 (CPU KLU)
  - ngspice-accel (Accelerate FP64 LU + MT-METIS)
  - Xyce 7.10.0 (KLU, KLU2, BASKER, SHYLU_BASKER, MPI ranks)

Generates identical circuits via ngspice-accel/bench/gen_pex_bench.py,
converts the control/options block to Xyce syntax, measures wall-clock time,
parses solver timing breakdowns, and computes per-node waveform RMS / max error
against the reference run using pure Python linear interpolation.
"""
import argparse
import importlib.util
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

NGSPICE_BENCH_GEN = Path(os.environ.get("NGSPICE_BENCH_GEN", Path(__file__).resolve().parents[2] / "ngspice-accel/bench/gen_pex_bench.py"))
NGSPICE_HOMEBREW = Path(os.environ.get("NGSPICE_HOMEBREW", "/opt/homebrew/bin/ngspice"))
NGSPICE_ACCEL = Path(os.environ.get("NGSPICE_ACCEL_BIN", Path.home() / ".local/bin/ngspice-accel"))
XYCE_BIN = Path(os.environ.get("XYCE_BIN", Path.home() / "Local_build/zyce-deps/install-xyce/bin/Xyce"))
MPIRUN_BIN = Path(os.environ.get("MPIRUN_BIN", "/opt/homebrew/bin/mpirun"))


def load_gen_module():
    spec = importlib.util.spec_from_file_location("gen_pex_bench", str(NGSPICE_BENCH_GEN))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def convert_to_xyce(ngspice_text: str, linsol_type: str, prn_name: str, bs4_version: str | None = "4.6.1") -> str:
    """Convert a gen_pex_bench.py ngspice deck into a Xyce-compatible deck."""
    out = []
    tstep = "0.1n"
    tstop = "1.8n"
    save_nodes = []
    in_control = False
    for line in ngspice_text.splitlines():
        s = line.strip()
        if s.lower().startswith(".control"):
            in_control = True
            continue
        if in_control:
            if s.lower().startswith("tran "):
                parts = s.split()
                if len(parts) >= 3:
                    tstep, tstop = parts[1], parts[2]
            if s.lower().startswith(".endc"):
                in_control = False
            continue
        if s.lower().startswith(".option "):
            continue
        if s.lower().startswith(".save "):
            save_nodes = s.split()[1:]
            continue
        if s.lower() == ".end":
            continue
        if s.lower().startswith(".model ") and bs4_version is not None:
            line = re.sub(r"\bversion=[0-9.]+", f"version={bs4_version}", line, flags=re.IGNORECASE)
        out.append(line)

    out.append("")
    out.append(f".options LINSOL TYPE={linsol_type}")
    out.append(".options DEVICE GMIN=1e-12")
    out.append(".options TIMEINT METHOD=GEAR RELTOL=1e-4")
    out.append(f".tran {tstep} {tstop}")
    if save_nodes:
        out.append(f".print TRAN FORMAT=NOINDEX FILE={prn_name} {' '.join(save_nodes)}")
    out.append(".end")
    return "\n".join(out) + "\n"


def rewrite_ngspice_out(ngspice_text: str, dat_name: str, num_threads: int = 8) -> str:
    text = ngspice_text.replace("pex_bench_out.dat", dat_name)
    text = re.sub(r"set num_threads=\d+", f"set num_threads={num_threads}", text)
    return text


def parse_ngspice_wrdata(path: Path, n_signals: int):
    """Parse ngspice wrdata output: [t, y0, t, y1, ...] per row."""
    ts = []
    cols = [[] for _ in range(n_signals)]
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("*"):
                continue
            vals = s.split()
            if len(vals) < 2 * n_signals:
                continue
            t = float(vals[0])
            ts.append(t)
            for i in range(n_signals):
                cols[i].append(float(vals[2 * i + 1]))
    return ts, cols


def parse_xyce_prn(path: Path, n_signals: int):
    """Parse Xyce FORMAT=NOINDEX .prn output: header line then [TIME, V(...), ...]."""
    ts = []
    cols = [[] for _ in range(n_signals)]
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("TIME") or s.startswith("End of Xyce"):
                continue
            vals = s.split()
            if len(vals) < 1 + n_signals:
                continue
            ts.append(float(vals[0]))
            for i in range(n_signals):
                cols[i].append(float(vals[1 + i]))
    return ts, cols


def interp_linear(ts, ys, t_query):
    """Monotonic linear interpolation on sorted ts."""
    res = []
    j = 0
    n = len(ts)
    for tq in t_query:
        while j + 1 < n and ts[j + 1] < tq:
            j += 1
        if tq <= ts[0]:
            res.append(ys[0])
        elif j + 1 >= n:
            res.append(ys[-1])
        else:
            t0, t1 = ts[j], ts[j + 1]
            alpha = (tq - t0) / (t1 - t0) if t1 > t0 else 0.0
            res.append(ys[j] + alpha * (ys[j + 1] - ys[j]))
    return res


def compare_waveforms(ref_ts, ref_cols, cand_ts, cand_cols, n_grid: int = 400):
    if not ref_ts or not cand_ts:
        return float("nan"), float("nan"), []
    t_min = max(ref_ts[0], cand_ts[0])
    t_max = min(ref_ts[-1], cand_ts[-1])
    if t_max <= t_min:
        return float("nan"), float("nan"), []
    grid = [t_min + (t_max - t_min) * i / (n_grid - 1) for i in range(n_grid)]
    per_sig = []
    sum_sq = 0.0
    count = 0
    max_abs = 0.0
    for rc, cc in zip(ref_cols, cand_cols):
        ri = interp_linear(ref_ts, rc, grid)
        ci = interp_linear(cand_ts, cc, grid)
        sig_sq = 0.0
        sig_max = 0.0
        for a, b in zip(ri, ci):
            d = abs(a - b)
            sig_sq += d * d
            if d > sig_max:
                sig_max = d
        per_sig.append((math.sqrt(sig_sq / n_grid), sig_max))
        sum_sq += sig_sq
        count += n_grid
        if sig_max > max_abs:
            max_abs = sig_max
    return math.sqrt(sum_sq / count), max_abs, per_sig


def extract_xyce_metrics(stdout: str):
    metrics = {}
    # Parse from Solution Summary onwards so we don't grab DCOP-only counts/times
    idx = stdout.find("***** Solution Summary *****")
    body = stdout[idx:] if idx != -1 else stdout
    patterns = {
        "total_time": r"Total Simulation Solvers Run Time:\s*([0-9.eE+-]+)\s*sec",
        "elapsed_time": r"Total Elapsed Run Time:\s*([0-9.eE+-]+)\s*sec",
        "res_time": r"Total Residual Load Time:\s*([0-9.eE+-]+)\s*sec",
        "jac_time": r"Total Jacobian Load Time:\s*([0-9.eE+-]+)\s*sec",
        "linsol_time": r"Total Linear Solution Time:\s*([0-9.eE+-]+)\s*sec",
        "num_steps": r"Number Successful Steps Taken:\s*(\d+)",
        "num_rej": r"Number Failed Steps Attempted:\s*(\d+)",
        "num_lu": r"Number Linear Solves:\s*(\d+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, body)
        if m:
            metrics[k] = m.group(1)
    return metrics


def extract_ngspice_metrics(stdout: str):
    metrics = {}
    patterns = {
        "tran_time": r"Transient analysis time\s*=\s*([0-9.eE+-]+)",
        "tran_load": r"Transient load time\s*=\s*([0-9.eE+-]+)",
        "tran_factor": r"Transient factor time\s*=\s*([0-9.eE+-]+)",
        "tran_solve": r"Transient solve time\s*=\s*([0-9.eE+-]+)",
        "matrix_reorder": r"Matrix reorder time\s*=\s*([0-9.eE+-]+)",
        "n_eqs": r"Circuit Equations\s*=\s*(\d+)",
        "iters": r"Total iterations\s*=\s*(\d+)",
        "accept": r"Accepted timepoints\s*=\s*(\d+)",
        "reject": r"Rejected timepoints\s*=\s*(\d+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, stdout)
        if m:
            metrics[k] = m.group(1)
    return metrics


def run_cmd(cmd, cwd: Path, env: dict, timeout: int | None = None):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        return wall, proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        wall = time.perf_counter() - t0
        return wall, -9, "", f"TIMEOUT after {timeout}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["medium", "large"])
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--omp-threads", type=int, default=8)
    ap.add_argument("--mpi-ranks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--skip-ngspice", action="store_true")
    ap.add_argument("--xyce-solvers", nargs="+", default=["KLU", "KLU2", "ACCELERATE"])
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--bs4-version", default="4.6.1")
    args = ap.parse_args()

    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)
    gen = load_gen_module()

    for preset in args.presets:
        cfg = gen.PRESETS[preset]
        raw_text, stats = gen.generate_deck(**cfg)
        n_signals = 4
        preset_dir = out_root / preset
        preset_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Preset: {preset} (MOS={stats['mos']}, R={stats['r']}, C={stats['c']}, tstop={cfg['tstop']}) ===")
        ref_wave = None
        ref_name = None

        if not args.skip_ngspice:
            for label, binary in [("ngspice-47", NGSPICE_HOMEBREW), ("ngspice-accel", NGSPICE_ACCEL)]:
                if not binary.exists():
                    print(f"  [SKIP] {label}: missing {binary}")
                    continue
                dat_name = f"{label}.dat"
                deck_path = preset_dir / f"{label}.cir"
                deck_path.write_text(rewrite_ngspice_out(raw_text, dat_name, args.omp_threads))
                env = os.environ.copy()
                wall, rc, so, se = run_cmd([str(binary), "-b", str(deck_path)], preset_dir, env, timeout=args.timeout)
                (preset_dir / f"{label}.log").write_text(so + "\n--- STDERR ---\n" + se)
                if rc != 0:
                    print(f"  [FAIL] {label} rc={rc} wall={wall:.3f}s")
                    continue
                metrics = extract_ngspice_metrics(so + "\n" + se)
                ts, cols = parse_ngspice_wrdata(preset_dir / dat_name, n_signals)
                if ref_wave is None:
                    ref_wave = (ts, cols)
                    ref_name = label
                    rms_str = "ref"
                else:
                    rms, mx, _ = compare_waveforms(ref_wave[0], ref_wave[1], ts, cols)
                    rms_str = f"rms={rms:.3e}V max={mx:.3e}V (vs {ref_name})"
                print(f"  {label:24s} wall={wall:7.3f}s  {rms_str}  {metrics}")

        for solver in args.xyce_solvers:
            ranks_list = args.mpi_ranks if solver in ("KLU", "KLU2") else [1]
            for np_ranks in ranks_list:
                label = f"xyce_{solver}_np{np_ranks}" if np_ranks > 1 else f"xyce_{solver}_omp{args.omp_threads}"
                prn_name = f"{label}.prn"
                deck_path = preset_dir / f"{label}.cir"
                deck_path.write_text(convert_to_xyce(raw_text, solver, prn_name, args.bs4_version))
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(args.omp_threads if np_ranks == 1 else 1)
                if np_ranks > 1:
                    cmd = [str(MPIRUN_BIN), "-np", str(np_ranks), str(XYCE_BIN), str(deck_path)]
                else:
                    cmd = [str(XYCE_BIN), str(deck_path)]
                wall, rc, so, se = run_cmd(cmd, preset_dir, env, timeout=args.timeout)
                (preset_dir / f"{label}.log").write_text(so + "\n--- STDERR ---\n" + se)
                if rc != 0:
                    print(f"  [FAIL] {label:24s} rc={rc} wall={wall:.3f}s (see {preset_dir}/{label}.log)")
                    continue
                metrics = extract_xyce_metrics(so + "\n" + se)
                prn_path = preset_dir / prn_name
                if prn_path.exists():
                    ts, cols = parse_xyce_prn(prn_path, n_signals)
                    if ref_wave is None:
                        ref_wave = (ts, cols)
                        ref_name = label
                        rms_str = "ref"
                    else:
                        rms, mx, _ = compare_waveforms(ref_wave[0], ref_wave[1], ts, cols)
                        rms_str = f"rms={rms:.3e}V max={mx:.3e}V (vs {ref_name})"
                else:
                    rms_str = "no .prn"
                print(f"  {label:24s} wall={wall:7.3f}s  {rms_str}  {metrics}")


if __name__ == "__main__":
    main()
