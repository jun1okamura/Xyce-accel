#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-stdlib ASAP7 7nm FinFET RC+CC PEX benchmark runner comparing:
  - Xyce 7.10.0 native BSIM-CMG LEVEL=107 (KLU vs Amesos2::Accelerate v3)
  - ngspice-accel OSDI bsimcmg107.osdi (reference)

Converts ASAP7 7nm_{TT,FF,SS}.pm on the fly into Xyce LEVEL=107 syntax under
the output directory (no external PDK/model files are committed to git).
"""
import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pex  # noqa: E402

NGSPICE_ASAP7_DIR = Path(
    os.environ.get(
        "ASAP7_DIR",
        Path(__file__).resolve().parents[2] / "ngspice-accel/bench/asap7_osdi/asap7_env",
    )
)
NGSPICE_ASAP7_GEN = Path(
    os.environ.get(
        "NGSPICE_ASAP7_GEN",
        Path(__file__).resolve().parents[2] / "ngspice-accel/bench/asap7_osdi/gen_asap7_pex_bench.py",
    )
)
NGSPICE_ACCEL = Path(os.environ.get("NGSPICE_ACCEL_BIN", Path.home() / ".local/bin/ngspice-accel"))
XYCE_BIN = Path(os.environ.get("XYCE_BIN", Path.home() / "Local_build/zyce-deps/install-xyce/bin/Xyce"))


def load_asap7_gen():
    spec = importlib.util.spec_from_file_location("gen_asap7_pex_bench", str(NGSPICE_ASAP7_GEN))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def convert_pm_for_xyce(src_pm: Path, dst_pm: Path) -> Path:
    lines = []
    for line in src_pm.read_text().splitlines():
        m = re.match(r"^\.model\s+(\S+)\s+bsimcmg\s+devtype=(\d+)", line, re.I)
        if m:
            name, dt = m.group(1), int(m.group(2))
            kind = "nmos" if dt == 1 else "pmos"
            line = f".model {name} {kind} level=107"
        lines.append(line)
    dst_pm.parent.mkdir(parents=True, exist_ok=True)
    dst_pm.write_text("\n".join(lines) + "\n")
    return dst_pm


def convert_asap7_to_xyce(ng_text: str, xyce_pm: Path, linsol_type: str, prn_name: str) -> str:
    out = []
    tstep, tstop = "50p", "1.5n"
    save_nodes = []
    in_control = False
    for line in ng_text.splitlines():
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
        if s.lower().startswith(".lib "):
            out.append(f'.include "{xyce_pm}"')
            continue
        if s.lower().startswith(".option "):
            continue
        if s.lower().startswith(".save "):
            save_nodes = s.split()[1:]
            continue
        if s.lower() == ".end":
            continue
        # ngspice OSDI uses N<name> for Verilog-A devices; Xyce native BSIM-CMG LEVEL=107 uses M<name>.
        if re.match(r"^N[A-Za-z0-9_]*\s+", line):
            line = "M" + line[1:]
        out.append(line)

    out.append("")
    out.append(f".options LINSOL TYPE={linsol_type}")
    out.append(".options DEVICE GMIN=1e-12")
    out.append(".options TIMEINT METHOD=GEAR RELTOL=1e-4")
    out.append(f".tran {tstep} {tstop} UIC")
    if save_nodes:
        out.append(f".print TRAN FORMAT=NOINDEX FILE={prn_name} {' '.join(save_nodes)}")
    out.append(".end")
    return "\n".join(out) + "\n"


def strongarm_metrics(ts, cols):
    """cols = [clk_src, cmp0_p, cmp0_n, out_0, out_mid, out_last].
    Evaluates decision state at t=0.85 ns (inside the 0.30..0.95 ns evaluate phase).
    """
    if not ts or len(cols) < 3:
        return "FAIL", float("nan"), float("nan"), float("nan")
    t_edge = 0.30e-9
    t_eval = 0.85e-9
    trip_ps = float("nan")
    fp, fn = cols[1][-1], cols[2][-1]
    for t, vp, vn in zip(ts, cols[1], cols[2]):
        if t >= t_edge and trip_ps != trip_ps and abs(vp - vn) >= 0.35:
            trip_ps = (t - t_edge) * 1e12
        if t <= t_eval:
            fp, fn = vp, vn
    ok = (fp > 0.60 and fn < 0.10) or (fn > 0.60 and fp < 0.10)
    return ("PASS" if ok else "FAIL"), trip_ps, fp, fn


def extract_accel_stats(stderr_text: str):
    out = {}
    m = re.search(
        r"\[Amesos2-Accelerate\] Destroy: N=(\d+), nnz=(\d+).*?refac=(\d+) \(([0-9.]+)ms, avg=([0-9.]+)ms\), solve=(\d+) \(([0-9.]+)ms, avg=([0-9.]+)ms\), R_est=([0-9.]+)x, latches=(\d+), singular=(\d+)",
        stderr_text,
    )
    if m:
        out["N"] = m.group(1)
        out["refac"] = m.group(3)
        out["avg_refac_ms"] = m.group(5)
        out["avg_solve_ms"] = m.group(8)
        out["R_est"] = m.group(9)
        out["latches"] = m.group(10)
        out["singular"] = m.group(11)
    m2 = re.search(r"\[Amesos2-Accelerate L2-K\] calls=(\d+), ok=(\d+) \(([0-9.]+)%\)", stderr_text)
    if m2:
        out["L2K"] = f"{m2.group(2)}/{m2.group(1)} ({m2.group(3)}%)"
    return out


def run_case(preset, corner, args, gen, out_root):
    cfg = gen.PRESETS[preset]
    osdi_path = NGSPICE_ASAP7_DIR / "bsimcmg107/bsimcmg107.osdi"
    lib_path = NGSPICE_ASAP7_DIR / "models/asap7_osdi.lib"
    raw_pm = NGSPICE_ASAP7_DIR / "models" / f"7nm_{corner.upper()}.pm"
    xyce_pm = convert_pm_for_xyce(raw_pm, out_root / "models" / f"7nm_{corner.upper()}_xyce.pm")

    ng_text, stats = gen.generate_deck(
        osdi_path=str(osdi_path), lib_path=str(lib_path), corner=corner, seed=42, **cfg
    )
    case_dir = out_root / f"{preset}_{corner}"
    case_dir.mkdir(parents=True, exist_ok=True)
    n_sig = 6
    print(
        f"\n=== ASAP7 {preset} / {corner.upper()} "
        f"(FinFETs={stats['finfets']}, cmp={stats['comparators']}, R={stats['r']}, C={stats['c']}) ==="
    )

    ref_wave = None
    ref_name = None

    if not args.skip_ngspice and NGSPICE_ACCEL.exists():
        dat_name = "ngspice_accel.dat"
        deck = case_dir / "ngspice_accel.cir"
        t = ng_text.replace("asap7_pex_out.dat", dat_name)
        t = re.sub(r"set num_threads=\d+", f"set num_threads={args.omp_threads}", t)
        deck.write_text(t)
        env = os.environ.copy()
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        wall, rc, so, se = bench_pex.run_cmd([str(NGSPICE_ACCEL), "-b", str(deck)], case_dir, env, timeout=args.timeout)
        (case_dir / "ngspice_accel.log").write_text(so + "\n--- STDERR ---\n" + se)
        if rc == 0 and (case_dir / dat_name).exists():
            m = bench_pex.extract_ngspice_metrics(so + "\n" + se)
            ts, cols = bench_pex.parse_ngspice_wrdata(case_dir / dat_name, n_sig)
            sa, trip, fp, fn = strongarm_metrics(ts, cols)
            ref_wave, ref_name = (ts, cols), "ngspice-accel"
            print(
                f"  {'ngspice-accel (OSDI)':24s} wall={wall:7.3f}s  tran={m.get('tran_time','?'):>7s}s  "
                f"solve={m.get('tran_solve','?'):>7s}s  SA={sa} ({trip:.1f}ps, {fp:.3f}/{fn:.3f}V)"
            )
        else:
            print(f"  [FAIL] ngspice-accel rc={rc} wall={wall:.3f}s")

    solvers = args.xyce_solvers
    for solver in solvers:
        if solver == "KLU" and preset in ("large", "xlarge") and not args.force_large_klu:
            print(f"  [SKIP] {'xyce_KLU':24s} (use --force-large-klu to run)")
            continue
        label = f"xyce_{solver}"
        prn_name = f"{label}.prn"
        deck = case_dir / f"{label}.cir"
        deck.write_text(convert_asap7_to_xyce(ng_text, xyce_pm, solver, prn_name))
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.omp_threads)
        wall, rc, so, se = bench_pex.run_cmd([str(XYCE_BIN), str(deck)], case_dir, env, timeout=args.timeout)
        (case_dir / f"{label}.log").write_text(so + "\n--- STDERR ---\n" + se)
        if rc != 0 or not (case_dir / prn_name).exists():
            print(f"  [FAIL] {label:24s} rc={rc} wall={wall:.3f}s")
            continue
        xm = bench_pex.extract_xyce_metrics(so)
        acc = extract_accel_stats(se) if solver == "ACCELERATE" else {}
        ts, cols = bench_pex.parse_xyce_prn(case_dir / prn_name, n_sig)
        sa, trip, fp, fn = strongarm_metrics(ts, cols)
        if ref_wave is None:
            ref_wave, ref_name = (ts, cols), label
            rms_s = "ref"
        else:
            rms, mx, _ = bench_pex.compare_waveforms(ref_wave[0], ref_wave[1], ts, cols)
            rms_s = f"rms={rms:.3e}V max={mx:.3e}V (vs {ref_name})"
        print(
            f"  {label:24s} elap={xm.get('elapsed_time','?'):>7s}s  lin={xm.get('linsol_time','?'):>7s}s  "
            f"res={xm.get('res_time','?'):>6s}s  jac={xm.get('jac_time','?'):>6s}s  "
            f"SA={sa} ({trip:.1f}ps, {fp:.3f}/{fn:.3f}V)  {rms_s}"
        )
        if acc:
            print(f"    -> accel: {acc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["schematic", "small", "medium", "large", "xlarge"])
    ap.add_argument("--corners", nargs="+", default=["tt"])
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "out/asap7"))
    ap.add_argument("--omp-threads", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--xyce-solvers", nargs="+", default=["ACCELERATE", "KLU"])
    ap.add_argument("--skip-ngspice", action="store_true")
    ap.add_argument("--force-large-klu", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)
    gen = load_asap7_gen()
    for preset in args.presets:
        for corner in args.corners:
            run_case(preset, corner, args, gen, out_root)


if __name__ == "__main__":
    main()
