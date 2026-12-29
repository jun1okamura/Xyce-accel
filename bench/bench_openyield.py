#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-stdlib OpenYield (6T SRAM macro + distributed RC) benchmark runner.

Generates or consumes authentic OpenYield decks (from ShenShan123/OpenYield,
Apache-2.0) and benchmarks:
  - Xyce 7.10.0 KLU vs ACCELERATE (Amesos2::Accelerate FP64 LU + L2-K)
  - Optional ngspice-47 (Homebrew KLU) vs ngspice-accel (Accelerate + NEON)

External OpenYield sources stay under ~/Local_build/bench-deps/OpenYield.
Generated decks/logs stay under bench/out/openyield/ (gitignored).
"""
import argparse
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

OPENYIELD_ROOT = Path(os.environ.get("OPENYIELD_ROOT", Path.home() / "Local_build/bench-deps/OpenYield"))
OPENYIELD_PY = Path(os.environ.get("OPENYIELD_PY", Path.home() / "Local_build/bench-deps/openyield-venv/bin/python"))
DEFAULT_OUT = Path(__file__).resolve().parent / "out/openyield"
XYCE_BIN = Path(os.environ.get("XYCE_BIN", Path.home() / ".local/bin/xyce-accel"))
NGSPICE_ACCEL = Path(os.environ.get("NGSPICE_ACCEL_BIN", Path.home() / ".local/bin/ngspice-accel"))
NGSPICE_HOMEBREW = Path(os.environ.get("NGSPICE_HOMEBREW", "/opt/homebrew/bin/ngspice"))


def find_or_generate_deck(rows: int, cols: int, op: str, variation: str, out_base: Path) -> Path:
    pattern = f"{op}_{rows}x{cols}_r{rows-1}c{cols-1}_6t_mode0_{variation}_TT_*/deck.sp"
    matches = sorted(out_base.glob(f"*/{pattern}")) + sorted(out_base.glob(pattern))
    if matches:
        return matches[0]
    sub = out_base / f"{variation[:3]}_{rows}x{cols}"
    sub.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(OPENYIELD_PY), "-m", "sram_compiler.per_device_mc.run",
        "--rows", str(rows), "--cols", str(cols),
        "--target-row", str(rows - 1), "--target-col", str(cols - 1),
        "--operation", op, "--variation-mode", variation,
        "--mc-runs", "1", "--real-cell-mode", "0",
        "--output-dir", str(sub),
    ]
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(out_base / ".mplconfig"))
    p = subprocess.run(cmd, cwd=str(OPENYIELD_ROOT), env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"OpenYield deck generation failed:\n{p.stderr[-1000:]}")
    matches = sorted(sub.glob("*/deck.sp"))
    if not matches:
        raise RuntimeError(f"deck.sp not found under {sub}")
    return matches[0]


def make_xyce_deck(src_deck: Path, dst_deck: Path, solver: str, prn_name: str):
    """Copy OpenYield deck injecting LINSOL TYPE=<solver> and clean waveform print."""
    lines = []
    for raw in src_deck.read_text().splitlines():
        s = raw.strip()
        low = s.lower()
        # Drop existing LINSOL line if present
        if low.startswith(".options linsol"):
            continue
        if low == ".end":
            continue
        # Remove .SAMPLING/.options samples for nominal/single deterministic timing clarity?
        # Keep deck faithful; just inject LINSOL + single clean waveform file for parity.
        lines.append(raw)
    lines.append(f".options LINSOL TYPE={solver}")
    lines.append(f".print TRAN FORMAT=NOINDEX FILE={prn_name} V(CLK) V(WL_EN) V(S_EN) V(OUT)")
    lines.append(".end")
    dst_deck.write_text("\n".join(lines) + "\n")


def convert_openyield_to_ngspice(src_deck: Path, dst_deck: Path, dat_name: str, num_threads: int = 8):
    """Convert an OpenYield Xyce deck into an ngspice-compatible deck (nominal PTM45)."""
    out = []
    tstep, tstop = "1e-11", "1.9e-8"
    ic_parts = []
    # Inline model file with Xyce->ngspice safe tweak (preserve BSIM4.8)
    for raw in src_deck.read_text().splitlines():
        s = raw.strip()
        low = s.lower()
        if low.startswith(".title "):
            out.insert(0, "* " + s[7:])
            continue
        if low.startswith(".tran "):
            toks = s.split()
            if len(toks) >= 3:
                tstep, tstop = toks[1], toks[2]
            continue
        if low.startswith((".options ", ".option ", ".sampling", ".print ", ".meas ")):
            continue
        if low.startswith(".ic "):
            # Convert Xyce hierarchy separators ':' to ngspice '.' inside subcircuits
            # e.g. V(XSRAM_6T_CORE_16x16:XSRAM_6T_CELL_0_0:Q)=0V -> v(xsram_6t_core_16x16.xsram_6t_cell_0_0.q)=0
            def fix_ic_tok(m):
                node = m.group(1).replace(":", ".").lower()
                val = m.group(2).rstrip("vV")
                return f"v({node})={val}"
            ic_fixed = re.sub(r"[vV]\(([^)]+)\)=([0-9.eE+-]+[vV]?)", fix_ic_tok, s)
            ic_parts.append(ic_fixed)
            continue
        if low == ".end":
            continue
        # Xyce allows Vdd/temp style options already stripped.
        out.append(raw)

    out.extend(ic_parts)
    out.append(".option klu")
    out.append(".option gmin=1e-12 reltol=1e-3")
    out.append(".control")
    out.append(f"set num_threads={num_threads}")
    out.append("set ngbehavior=hsa")
    out.append(f"tran {tstep} {tstop} uic")
    out.append(f"wrdata {dat_name} v(clk) v(wl_en) v(s_en) v(out)")
    out.append("rusage all")
    out.append("quit")
    out.append(".endc")
    out.append(".end")
    if not out or not out[0].startswith("*"):
        out.insert(0, "* OpenYield SRAM ngspice conversion")
    dst_deck.write_text("\n".join(out) + "\n")


def run_with_rss(cmd: list[str], cwd: Path, env: dict, timeout: int):
    t0 = time.monotonic()
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], cwd=str(cwd), env=env,
                       capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - t0
    txt = (p.stdout + "\n" + p.stderr).replace("\r", "\n")
    m_rss = re.search(r"(\d+)\s+maximum resident set size", txt)
    rss_mb = int(m_rss.group(1)) / (1024.0 * 1024.0) if m_rss else 0.0
    return p.returncode, wall, rss_mb, txt


def parse_xyce(txt: str):
    def fval(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else 0.0
    m_acc = re.findall(
        r"\[Amesos2-Accelerate\] Destroy: N=(\d+), nnz=(\d+), pivot=([^,]+), order=([^|]+)\| "
        r"sym=\d+ \(([0-9.]+)ms\), fac=\d+ \(([0-9.]+)ms\), refac=\d+ \(([0-9.]+)ms.*?"
        r"solve=\d+ \(([0-9.]+)ms.*?R_est=([0-9.]+)x, latches=(\d+), singular=(\d+)",
        txt,
    )
    m_l2k = re.findall(r"\[Amesos2-Accelerate L2-K\] calls=(\d+), ok=(\d+) \(([0-9.]+)%\)", txt)
    acc = None
    if m_acc:
        a = m_acc[-1]
        acc = dict(N=int(a[0]), nnz=int(a[1]), pivot=a[2].strip(), order=a[3].strip(),
                   sym_ms=float(a[4]), fac_ms=float(a[5]), refac_ms=float(a[6]),
                   solve_ms=float(a[7]), r_est=float(a[8]), latches=int(a[9]), singular=int(a[10]),
                   l2k_pct=float(m_l2k[-1][2]) if m_l2k else 0.0)
    # Parse timing summary wall times
    def wtime(label):
        m = re.search(rf"^\s*{label}\s+\d+\s+[0-9.]+\s*\([^)]+\)\s+([0-9.]+)\s*\(", txt, re.M)
        return float(m.group(1)) if m else 0.0
    return dict(
        n_eq=int(fval(r"Number of Unknowns\s*=\s*(\d+)")),
        n_mos=int(fval(r"M level 54[^\n]*?\s(\d+)\s*$")) or int(fval(r"M level \d+\s+\([^)]+\)\s+(\d+)")),
        elapsed_s=fval(r"Total Elapsed Run Time:\s*([0-9.eE+-]+)"),
        res_s=wtime("Residual"),
        jac_s=wtime("Jacobian"),
        lin_s=wtime("Linear Solve"),
        steps=int(fval(r"Number Successful Steps Taken:\s*(\d+)")),
        acc=acc,
    )


def parse_xyce_prn(path: Path, n_sig: int = 4):
    ts, cols = [], [[] for _ in range(n_sig)]
    if not path.exists():
        return ts, cols
    for ln in path.read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith(("TIME", "End of Xyce", "Index")):
            continue
        vals = s.split()
        if len(vals) >= 1 + n_sig:
            try:
                ts.append(float(vals[0]))
                for i in range(n_sig):
                    cols[i].append(float(vals[1 + i]))
            except ValueError:
                pass
    return ts, cols


def interp(ts, ys, td):
    out, j, n = [], 0, len(ts)
    for t in td:
        while j + 1 < n and ts[j + 1] < t:
            j += 1
        if j + 1 >= n:
            out.append(ys[-1])
        elif t <= ts[0]:
            out.append(ys[0])
        else:
            dt = ts[j + 1] - ts[j]
            out.append(ys[j] + ((t - ts[j]) / dt if dt > 0 else 0.0) * (ys[j + 1] - ys[j]))
    return out


def wf_rms(ref, tst, dt=50e-12):
    t1, c1 = ref
    t2, c2 = tst
    if not t1 or not t2:
        return None
    te = min(t1[-1], t2[-1])
    grid = [k * dt for k in range(int(te / dt) + 1)]
    res = []
    for k in range(min(len(c1), len(c2))):
        y1, y2 = interp(t1, c1[k], grid), interp(t2, c2[k], grid)
        ds = [abs(a - b) for a, b in zip(y1, y2)]
        res.append(math.sqrt(sum(d * d for d in ds) / len(ds)))
    return max(res) if res else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", nargs="+", default=["8x4", "16x16", "32x32"], help="e.g. 8x4 16x16 32x32")
    ap.add_argument("--op", default="read")
    ap.add_argument("--variation", default="nominal", choices=["nominal", "per-device"])
    ap.add_argument("--xyce-solvers", nargs="+", default=["KLU", "ACCELERATE"])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    for arr in args.arrays:
        rows, cols = (int(x) for x in arr.lower().split("x"))
        src = find_or_generate_deck(rows, cols, args.op, args.variation, args.out_dir)
        rdir = args.out_dir / f"run_{args.variation[:3]}_{arr}"
        rdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== OpenYield 6T SRAM {arr} ({args.op}, {args.variation}) ===")
        print(f"  src: {src}")
        wfs = {}
        klu_t = klu_lin = None
        for solver in args.xyce_solvers:
            prn = f"xyce_{solver}.prn"
            deck = rdir / f"xyce_{solver}.cir"
            make_xyce_deck(src, deck, solver, prn)
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "8")
            env["XYCE_ACCEL_VERBOSE"] = "1"
            try:
                rc, wall, rss_mb, txt = run_with_rss([str(XYCE_BIN), deck.name], rdir, env, args.timeout)
            except subprocess.TimeoutExpired:
                print(f"  Xyce {solver:10s}: TIMEOUT (>{args.timeout}s)")
                continue
            (rdir / f"xyce_{solver}.log").write_text(txt)
            if rc != 0:
                print(f"  Xyce {solver:10s}: FAIL rc={rc}")
                print("   ", "\n    ".join(txt.splitlines()[-8:]))
                continue
            st = parse_xyce(txt)
            wfs[solver] = parse_xyce_prn(rdir / prn)
            if solver == "KLU":
                klu_t, klu_lin = st["elapsed_s"], st["lin_s"]
            sp = ""
            if klu_t and solver != "KLU" and st["elapsed_s"] > 0:
                sp = f" ({klu_t/st['elapsed_s']:.2f}x / {klu_lin/st['lin_s']:.2f}x LU)" if st["lin_s"] > 0 else f" ({klu_t/st['elapsed_s']:.2f}x)"
            extra = ""
            if st["acc"]:
                a = st["acc"]
                extra = f" | {a['order']} {a['pivot']} sym={a['sym_ms']:.1f}ms refac={a['refac_ms']:.1f}ms slv={a['solve_ms']:.1f}ms R={a['r_est']:.2f}x L2K={a['l2k_pct']:.1f}% latches={a['latches']} sing={a['singular']}"
            print(f"  Xyce {solver:10s}: N={st['n_eq']:,} elapsed={st['elapsed_s']:.3f}s wall={wall:.3f}s res={st['res_s']:.2f}s jac={st['jac_s']:.2f}s lin={st['lin_s']:.2f}s{sp} steps={st['steps']} rss={rss_mb:.0f}MB{extra}")
        if "KLU" in wfs and "ACCELERATE" in wfs:
            rms = wf_rms(wfs["KLU"], wfs["ACCELERATE"])
            if rms is not None:
                print(f"  parity ACCELERATE vs KLU: max_node_RMS={rms:.3e}V")


if __name__ == "__main__":
    main()
