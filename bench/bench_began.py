#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-stdlib BeGAN-benchmarks (OpenROAD / OpeNPDN real-circuit PDN) runner.

Compares Xyce 7.10.0 (KLU, ACCELERATE), ngspice-accel (Accelerate FP64 LU),
and Homebrew ngspice-47 (KLU) on identical DC IR-drop PDN meshes from
UMN-EDA/BeGAN-benchmarks (BSD-3-Clause), measuring:
  - End-to-end wall clock & peak RSS
  - Linear solve / factorization time & ordering stats
  - Node-for-node DC voltage parity (max|dV|, RMS) on 256 deterministic nodes
  - Sanity comparison of IR-drop range against the official BeGAN CSV map
"""
import argparse
import gzip
import math
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_BEGAN = Path.home() / "Local_build/bench-deps/BeGAN-benchmarks/real-circuit-benchmarks"
DEFAULT_OUT = Path(__file__).resolve().parent / "out/began"
XYCE_BIN = Path(os.environ.get("XYCE_BIN", Path.home() / ".local/bin/xyce-accel"))
NGSPICE_ACCEL = Path(os.environ.get("NGSPICE_ACCEL_BIN", Path.home() / ".local/bin/ngspice-accel"))
NGSPICE_HOMEBREW = Path(os.environ.get("NGSPICE_HOMEBREW", "/opt/homebrew/bin/ngspice"))

# Representative suite spanning 9.7k -> 280k nodes across all 3 PDKs (reg & irreg).
PRESETS = {
    "ng45_dyn_reg":    ("nangate45/data/dynamic_node_reg.sp.gz",      "nangate45/data/dynamic_node_ir_drop_reg.csv.gz",       1.1),
    "ng45_dyn_irreg":  ("nangate45/data/dynamic_node_irreg.sp.gz",    "nangate45/data/dynamic_node_ir_drop_irreg.csv.gz",     1.1),
    "ng45_aes_reg":    ("nangate45/data/aes_reg.sp.gz",               "nangate45/data/aes_ir_drop_reg.csv.gz",                1.1),
    "asap7_dyn_reg":   ("asap7/data/dynamic_node_reg_grid.sp.gz",     "asap7/data/dynamic_node_voltage_map_regular.csv.gz",   0.7),
    "asap7_aes_reg":   ("asap7/data/aes_reg_grid.sp.gz",              "asap7/data/aes_voltage_map_regular.csv.gz",            0.7),
    "sky130_dyn_reg":  ("sky130hd/data/dynamic_node_reg_grid.sp.gz",  "sky130hd/data/dynamic_node_voltage_map_regular.csv.gz",1.8),
    "sky130_dyn_irreg":("sky130hd/data/dynamic_node_irreg_grid.sp.gz","sky130hd/data/dynamic_node_voltage_map_irregular.csv.gz",1.8),
    "ng45_swerv_reg":  ("nangate45/data/swerv_reg.sp.gz",             "nangate45/data/swerv_ir_drop_reg.csv.gz",              1.1),
    "asap7_jpeg_reg":  ("asap7/data/jpeg_reg_grid.sp.gz",             "asap7/data/jpeg_voltage_map_regular.csv.gz",           0.7),
    "asap7_jpeg_irreg":("asap7/data/jpeg_irreg_grid.sp.gz",           "asap7/data/jpeg_voltage_map_irregular.csv.gz",         0.7),
    "ng45_bp_be_reg":  ("nangate45/data/bp_be_reg.sp.gz",             "nangate45/data/bp_be_ir_drop_reg.csv.gz",              1.1),
    "sky130_aes_reg":  ("sky130hd/data/aes_reg_grid.sp.gz",           "sky130hd/data/aes_voltage_map_regular.csv.gz",         1.8),
    "sky130_aes_irreg":("sky130hd/data/aes_irreg_grid.sp.gz",         "sky130hd/data/aes_voltage_map_irregular.csv.gz",       1.8),
    "ng45_bp_reg":     ("nangate45/data/bp_reg.sp.gz",                "nangate45/data/bp_ir_drop_reg.csv.gz",                 1.1),
    "ng45_bp_irreg":   ("nangate45/data/bp_irreg.sp.gz",              "nangate45/data/bp_ir_drop_irreg.csv.gz",               1.1),
    "sky130_jpeg_reg": ("sky130hd/data/jpeg_reg_grid.sp.gz",          "sky130hd/data/jpeg_voltage_map_regular.csv.gz",        1.8),
    "sky130_jpeg_irreg":("sky130hd/data/jpeg_irreg_grid.sp.gz",       "sky130hd/data/jpeg_voltage_map_irregular.csv.gz",      1.8),
}

DEFAULT_SUITE = [
    "ng45_dyn_reg",
    "asap7_aes_reg",
    "sky130_dyn_reg",
    "sky130_aes_irreg",
    "ng45_bp_reg",
    "sky130_jpeg_reg",
    "sky130_jpeg_irreg",
]


def load_began_netlist(sp_gz: Path, n_probe: int = 256):
    """Return (body_lines, probe_nodes, stats) with original .op/.end stripped."""
    body = []
    probe_candidates = []
    n_r = n_v = n_i = 0
    nodes = set()
    vdd_vals = []
    with gzip.open(sp_gz, "rt") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            low = s.lower()
            if low.startswith(".op") or low == ".end":
                continue
            ch = s[0].upper()
            parts = s.split()
            if ch == "R" and len(parts) >= 4:
                n_r += 1
                nodes.add(parts[1])
                nodes.add(parts[2])
            elif ch == "V" and len(parts) >= 4:
                n_v += 1
                nodes.add(parts[1])
                nodes.add(parts[2])
                try:
                    vdd_vals.append(float(parts[3]))
                except ValueError:
                    pass
            elif ch == "I" and len(parts) >= 4:
                n_i += 1
                nodes.add(parts[1])
                nodes.add(parts[2])
                probe_candidates.append(parts[1])
            body.append(s)
    # Deterministic evenly spaced sample of current-sink nodes
    probe_candidates = sorted(set(probe_candidates))
    if len(probe_candidates) <= n_probe:
        probes = probe_candidates
    else:
        step = (len(probe_candidates) - 1) / (n_probe - 1)
        probes = [probe_candidates[round(k * step)] for k in range(n_probe)]
    vdd = vdd_vals[0] if vdd_vals else 0.0
    return body, probes, {"nodes": len(nodes), "R": n_r, "V": n_v, "I": n_i, "vdd": vdd}


def csv_drop_summary(csv_gz: Path):
    mn = float("inf")
    mx = float("-inf")
    tot = 0.0
    cnt = 0
    with gzip.open(csv_gz, "rt") as f:
        for line in f:
            for tok in line.strip().split(","):
                if not tok:
                    continue
                v = float(tok)
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
                tot += v
                cnt += 1
    return (mn, mx, tot / cnt if cnt else 0.0)


def write_xyce_deck(path: Path, title: str, body: list[str], probes: list[str], solver: str, out_file: str):
    with path.open("w") as f:
        f.write(f"* {title}\n")
        for line in body:
            f.write(line + "\n")
        f.write(f".options LINSOL TYPE={solver}\n")
        f.write(".op\n")
        # Write DC OP probe voltages using a 1-point dummy DC sweep (or .print DC)
        # Note: Xyce prints .print DC on .op? Use single-point .print DC with .op verified below.
        probe_exprs = " ".join(f"v({n})" for n in probes)
        f.write(f".print DC FORMAT=NOINDEX FILE={out_file} {probe_exprs}\n")
        f.write(".end\n")


def write_ngspice_deck(path: Path, title: str, body: list[str], probes: list[str], out_file: str, num_threads: int = 8):
    with path.open("w") as f:
        f.write(f"* {title}\n")
        for line in body:
            f.write(line + "\n")
        f.write(".option klu\n")
        f.write(".control\n")
        f.write(f"set num_threads={num_threads}\n")
        f.write("set wr_singlescale\n")
        f.write("set wr_vecnames\n")
        f.write("op\n")
        probe_exprs = " ".join(f"v({n})" for n in probes)
        # Avoid huge single line in ngspice parser by splitting print into chunks of 32
        f.write(f"wrdata {out_file} {probe_exprs}\n")
        f.write("rusage all\n")
        f.write("quit\n")
        f.write(".endc\n")
        f.write(".end\n")


def run_with_rss(cmd: list[str], cwd: Path, env: dict, timeout: int):
    # Use /usr/bin/time -l on macOS to capture child peak RSS cleanly.
    t0 = time.monotonic()
    p = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    wall = time.monotonic() - t0
    txt = (p.stdout + "\n" + p.stderr).replace("\r", "\n")
    m_rss = re.search(r"(\d+)\s+maximum resident set size", txt)
    rss_mb = int(m_rss.group(1)) / (1024.0 * 1024.0) if m_rss else 0.0
    return p.returncode, wall, rss_mb, txt


def parse_xyce_stats(txt: str):
    def fval(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else 0.0

    m_acc = re.findall(
        r"\[Amesos2-Accelerate\] Destroy: N=(\d+), nnz=(\d+), pivot=([^,]+), order=([^|]+)\| "
        r"sym=\d+ \(([0-9.]+)ms\), fac=\d+ \(([0-9.]+)ms\), refac=\d+ \(([0-9.]+)ms.*?"
        r"solve=\d+ \(([0-9.]+)ms.*?latches=(\d+), singular=(\d+)",
        txt,
    )
    acc = None
    if m_acc:
        a = m_acc[-1]
        acc = {
            "N": int(a[0]), "nnz": int(a[1]), "pivot": a[2].strip(), "order": a[3].strip(),
            "sym_ms": float(a[4]), "fac_ms": float(a[5]), "refac_ms": float(a[6]),
            "solve_ms": float(a[7]), "latches": int(a[8]), "singular": int(a[9]),
        }
    return {
        "n_eq": int(fval(r"Number of Unknowns\s*=\s*(\d+)")),
        "setup_s": fval(r"Problem read in and set up time:\s*([0-9.eE+-]+)"),
        "solver_s": fval(r"Total Simulation Solvers Run Time:\s*([0-9.eE+-]+)"),
        "elapsed_s": fval(r"Total Elapsed Run Time:\s*([0-9.eE+-]+)"),
        "lin_s": fval(r"Total Linear Solution Time:\s*([0-9.eE+-]+)"),
        "acc": acc,
    }


def parse_ngspice_stats(txt: str):
    def fval(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else 0.0

    m_acc = re.findall(
        r"\[ngspice-Accelerate\] Destroy: N=(\d+), nnz=(\d+), pivot=([^,]+), order=([^|]+)\| "
        r"sym=\d+ \(([0-9.]+)ms\), fac=\d+ \(([0-9.]+)ms\), refac=\d+ \(([0-9.]+)ms.*?"
        r"solve=\d+ \(([0-9.]+)ms.*?latches=(\d+), singular=(\d+)",
        txt,
    )
    acc = None
    if m_acc:
        a = m_acc[-1]
        acc = {
            "N": int(a[0]), "nnz": int(a[1]), "pivot": a[2].strip(), "order": a[3].strip(),
            "sym_ms": float(a[4]), "fac_ms": float(a[5]), "refac_ms": float(a[6]),
            "solve_ms": float(a[7]), "latches": int(a[8]), "singular": int(a[9]),
        }
    return {
        "n_eq": int(fval(r"Circuit Equations\s*=\s*(\d+)")),
        "nz": int(fval(r"Circuit original non-zeroes\s*=\s*(\d+)")),
        "lu_nnz": int(fval(r"Circuit total non-zeroes\s*=\s*(\d+)")),
        "an_s": fval(r"Total analysis time \(seconds\)\s*=\s*([0-9.eE+-]+)"),
        "reord_s": fval(r"Matrix reorder time\s*=\s*([0-9.eE+-]+)"),
        "fac_s": fval(r"Matrix factor time\s*=\s*([0-9.eE+-]+)"),
        "slv_s": fval(r"Matrix solve time\s*=\s*([0-9.eE+-]+)"),
        "load_s": fval(r"Matrix load time\s*=\s*([0-9.eE+-]+)"),
        "elapsed_s": fval(r"Total elapsed time \(seconds\)\s*=\s*([0-9.eE+-]+)"),
        "acc": acc,
    }


def parse_xyce_op_prn(path: Path, n_probes: int):
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("Index") or s.startswith("End of Xyce") or s.startswith("TIME") or s.startswith("V("):
            continue
        vals = s.split()
        if len(vals) in (n_probes, n_probes + 1):
            try:
                nums = [float(v) for v in vals]
            except ValueError:
                continue
            return nums if len(nums) == n_probes else nums[1:]
    return None


def parse_ngspice_wrdata_op(path: Path, n_probes: int):
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals = s.split()
        if len(vals) in (n_probes, n_probes + 1):
            try:
                nums = [float(v) for v in vals]
            except ValueError:
                continue
            return nums if len(nums) == n_probes else nums[1:]
    return None


def vec_diff(ref: list[float], tst: list[float]):
    ds = [abs(a - b) for a, b in zip(ref, tst)]
    return max(ds), math.sqrt(sum(d * d for d in ds) / len(ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--began-dir", type=Path, default=DEFAULT_BEGAN)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--presets", nargs="+", default=DEFAULT_SUITE, choices=sorted(PRESETS.keys()))
    ap.add_argument("--xyce-solvers", nargs="+", default=["KLU", "ACCELERATE"])
    ap.add_argument("--ngspice", action="store_true", help="Also benchmark Homebrew ngspice (KLU) and ngspice-accel")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--probes", type=int, default=256)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for preset in args.presets:
        sp_rel, csv_rel, vdd_nom = PRESETS[preset]
        sp_gz = args.began_dir / sp_rel
        csv_gz = args.began_dir / csv_rel
        if not sp_gz.exists():
            print(f"[SKIP] {preset}: missing {sp_gz}", file=sys.stderr)
            continue
        pdir = args.out_dir / preset
        pdir.mkdir(parents=True, exist_ok=True)
        body, probes, info = load_began_netlist(sp_gz, args.probes)
        csv_mn, csv_mx, csv_avg = csv_drop_summary(csv_gz) if csv_gz.exists() else (0.0, 0.0, 0.0)
        print(f"\n=== {preset} ({sp_rel}) ===")
        print(f"  nodes={info['nodes']:,}  R={info['R']:,}  V={info['V']}  I={info['I']:,}  VDD={info['vdd']}V  probes={len(probes)}")
        if csv_gz.exists():
            print(f"  ref CSV IR-drop: min={csv_mn:.4e}V  max={csv_mx:.4e}V  avg={csv_avg:.4e}V")

        vecs = {}
        xyce_klu_lin = None
        for solver in args.xyce_solvers:
            prn = f"xyce_{solver}.prn"
            deck = pdir / f"xyce_{solver}.cir"
            write_xyce_deck(deck, f"BeGAN {preset} ({solver})", body, probes, solver, prn)
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "8")
            env["XYCE_ACCEL_VERBOSE"] = "1"
            try:
                rc, wall, rss_mb, txt = run_with_rss([str(XYCE_BIN), deck.name], pdir, env, args.timeout)
            except subprocess.TimeoutExpired:
                print(f"  Xyce {solver:10s}: TIMEOUT (>{args.timeout}s)")
                continue
            (pdir / f"xyce_{solver}.log").write_text(txt)
            if rc != 0:
                print(f"  Xyce {solver:10s}: FAIL rc={rc}")
                print("   ", "\n    ".join(txt.splitlines()[-8:]))
                continue
            st = parse_xyce_stats(txt)
            v = parse_xyce_op_prn(pdir / prn, len(probes))
            if v:
                vecs[f"xyce_{solver}"] = v
                drops = [info["vdd"] - x for x in v]
                drop_str = f"drop=[{min(drops):.4e},{max(drops):.4e}]V"
            else:
                drop_str = "no-prn"
            if solver == "KLU":
                xyce_klu_lin = st["lin_s"]
            extra = ""
            if st["acc"]:
                a = st["acc"]
                extra = f" | {a['order']} {a['pivot']} sym={a['sym_ms']:.1f}ms fac={a['fac_ms']:.1f}ms slv={a['solve_ms']:.1f}ms latches={a['latches']} sing={a['singular']}"
            sp = f" ({xyce_klu_lin/st['lin_s']:.2f}x LU)" if (xyce_klu_lin and st["lin_s"] > 0 and solver != "KLU") else ""
            print(f"  Xyce {solver:10s}: N={st['n_eq']:,} wall={wall:.3f}s setup={st['setup_s']:.3f}s lin={st['lin_s']:.4f}s{sp} rss={rss_mb:.0f}MB {drop_str}{extra}")

        if args.ngspice:
            for label, nbin, env_extra in [
                ("ng_KLU",   NGSPICE_HOMEBREW, {}),
                ("ng_ACC_c", NGSPICE_ACCEL,    {"NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_ACCEL_VERBOSE": "1"}),
                ("ng_ACC_m", NGSPICE_ACCEL,    {"NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "moderate",     "NGSPICE_ACCEL_VERBOSE": "1"}),
            ]:
                if not nbin.exists():
                    continue
                dat = f"{label}.dat"
                deck = pdir / f"{label}.cir"
                write_ngspice_deck(deck, f"BeGAN {preset} ({label})", body, probes, dat)
                env = os.environ.copy()
                env.setdefault("OMP_NUM_THREADS", "8")
                env.update(env_extra)
                try:
                    rc, wall, rss_mb, txt = run_with_rss([str(nbin), "-b", deck.name], pdir, env, args.timeout)
                except subprocess.TimeoutExpired:
                    print(f"  {label:15s}: TIMEOUT (>{args.timeout}s)")
                    continue
                (pdir / f"{label}.log").write_text(txt)
                if rc != 0:
                    print(f"  {label:15s}: FAIL rc={rc}")
                    print("   ", "\n    ".join(txt.splitlines()[-8:]))
                    continue
                st = parse_ngspice_stats(txt)
                v = parse_ngspice_wrdata_op(pdir / dat, len(probes))
                if v:
                    vecs[label] = v
                    drops = [info["vdd"] - x for x in v]
                    drop_str = f"drop=[{min(drops):.4e},{max(drops):.4e}]V"
                else:
                    drop_str = "no-dat"
                extra = ""
                if st["acc"]:
                    a = st["acc"]
                    extra = f" | {a['order']} {a['pivot']} sym={a['sym_ms']:.1f}ms fac={a['fac_ms']:.1f}ms slv={a['solve_ms']:.1f}ms latches={a['latches']} sing={a['singular']}"
                print(f"  {label:15s}: N={st['n_eq']:,} lu={st['lu_nnz']:,} wall={wall:.3f}s an={st['an_s']:.4f}s reord={st['reord_s']:.4f}s fac={st['fac_s']:.4f}s slv={st['slv_s']:.4f}s rss={rss_mb:.0f}MB {drop_str}{extra}")

        # Parity checks
        ref_key = "xyce_KLU" if "xyce_KLU" in vecs else ("ng_KLU" if "ng_KLU" in vecs else None)
        if ref_key:
            for k, v in vecs.items():
                if k == ref_key:
                    continue
                mx, rms = vec_diff(vecs[ref_key], v)
                print(f"  parity {k} vs {ref_key}: max|dV|={mx:.3e}V  RMS={rms:.3e}V")


if __name__ == "__main__":
    main()
