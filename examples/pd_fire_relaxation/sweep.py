#!/usr/bin/env python3
"""1/2/4-rank MPI decomposition invariance gate and FIRE vs viscous-damped
QuickMin quasi-static convergence benchmark for `soil_peri_core::fire::FirePlugin`.

Problem: 3-D elastic cantilever bending bar modeled with ordinary state-based
peridynamics (`StateBasedDefaultPlugins`, nu = 0.30, discrete weighted volume,
energy surface correction), clamped at the root collar (`x < 0.0061 m`) and
loaded transversely along `-y` (`F_tip = 40 N`) over the tip collar
(`x > 0.0419 m`).

Part A — MPI decomposition invariance gate (steps = 800, FirePlugin):
  - n1: 1x1x1 (1 rank, serial reference)
  - n2: 2x1x1 (2 ranks, split along the bending span x)
  - n4: 2x2x1 (4 ranks, split along x and across the neutral axis y)
  Verifies exact atom/family/reset counts and machine-round-off identical
  trajectories and per-atom final positions, velocities, and forces.

Part B — Quasi-static convergence comparison (steps = 2000, 1 rank):
  Compares `FirePlugin` (both adaptive-dt and fixed-dt) against `QuickminPlugin`
  (undamped and with linear viscous damping gamma in {4000, 16000} 1/s) on the
  identical static-equilibrium force residual `|F_mech|_2 / |F_0|_2`.
"""

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from _common import host_label  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXAMPLE = "pd_fire_relaxation"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

MPI_STEPS = 1000
BENCH_STEPS = 2000
SAMPLE_EVERY = 25

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
]

RELAXER_CASES = [
    ("fire_adaptive", "fire", 0.0, True, 1.5),
    ("fire_fixed_dt", "fire", 0.0, False, 1.0),
    ("quickmin_undamped", "quickmin", 0.0, False, 1.0),
    ("quickmin_visc_4000", "quickmin", 4000.0, False, 1.0),
    ("quickmin_visc_16000", "quickmin", 16000.0, False, 1.0),
]

# Floating-point associativity floor gates.
# Note on dimensional scaling: a ~1e-15 m IEEE-754 f64 reduction-order
# perturbation in position maps to ~E*dx*1e-15 ~ 2e-9 N in internal PD force
# (~5e-10 relative to F0 = 4.62 N) and ~1e-15 / dt ~ 1e-9 m/s in velocity.
TOL = {
    "n_atoms": 0,
    "n_clamp": 0,
    "n_tip": 0,
    "n_free": 0,
    "family_entries": 0,
    "resets_diff": 0,
    "dt_rel": 1.0e-12,
    "alpha_rel": 1.0e-12,
    "f_mech_norm_rel": 1.0e-8,
    "tip_uy_rel": 1.0e-10,
    "ke_peak_rel": 1.0e-10,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_abs": 1.0e-9,
    "atom_force_norm_rel": 1.0e-10,
    "fire_final_rel_res_max": 1.0e-6,
    "min_speedup_vs_best_quickmin": 2.0,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) relaxer=(\w+) viscous_gamma=([-+0-9.eE]+) "
    r"n_atoms=(\d+) n_clamp=(\d+) n_tip=(\d+) n_free=(\d+) "
    r"family_entries=(\d+) dt_init=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) dt=([-+0-9.eE]+) alpha=([-+0-9.eE]+) resets=(\d+) "
    r"power=([-+0-9.eE]+) f_mech=([-+0-9.eE]+) ke=([-+0-9.eE]+) "
    r"tip_uy=([-+0-9.eE]+) max_disp=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(
    base_text,
    *,
    grid=(1, 1, 1),
    relaxer="fire",
    viscous_gamma=0.0,
    adaptive_dt=True,
    dt_max_factor=1.5,
    steps=800,
    sample_every=25,
    state_dir="",
):
    px, py, pz = grid
    text = base_text
    subs = [
        (r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}"),
        (r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}"),
        (r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}"),
        (r'(?m)^relaxer\s*=\s*"[^"]*"\s*$', f'relaxer = "{relaxer}"'),
        (r"(?m)^viscous_gamma\s*=\s*[-+0-9.eE]+\s*$", f"viscous_gamma = {viscous_gamma}"),
        (r"(?m)^adaptive_dt\s*=\s*(true|false)\s*$", f"adaptive_dt = {'true' if adaptive_dt else 'false'}"),
        (r"(?m)^dt_max_factor\s*=\s*[-+0-9.eE]+\s*$", f"dt_max_factor = {dt_max_factor}"),
        (r"(?m)^steps\s*=\s*\d+\s*$", f"steps = {steps}"),
        (r"(?m)^sample_every\s*=\s*\d+\s*$", f"sample_every = {sample_every}"),
        (
            r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
            f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        ),
    ]
    for pat, repl in subs:
        text, count = re.subn(pat, repl, text, count=1)
        if count != 1:
            raise RuntimeError(f"Failed to substitute pattern {pat!r} (matched {count})")
    return text


def parse_output(stdout):
    setup = None
    samples = []
    for line in stdout.splitlines():
        m = SETUP_RE.search(line)
        if m:
            setup = {
                "ranks": int(m.group(1)),
                "relaxer": m.group(2),
                "viscous_gamma": float(m.group(3)),
                "n_atoms": int(m.group(4)),
                "n_clamp": int(m.group(5)),
                "n_tip": int(m.group(6)),
                "n_free": int(m.group(7)),
                "family_entries": int(m.group(8)),
                "dt_init": float(m.group(9)),
                "steps": int(m.group(10)),
            }
            continue
        m = SAMPLE_RE.search(line)
        if m:
            samples.append(
                {
                    "step": int(m.group(1)),
                    "dt": float(m.group(2)),
                    "alpha": float(m.group(3)),
                    "resets": int(m.group(4)),
                    "power": float(m.group(5)),
                    "f_mech": float(m.group(6)),
                    "ke": float(m.group(7)),
                    "tip_uy": float(m.group(8)),
                    "max_disp": float(m.group(9)),
                    "all_finite": m.group(10) == "true",
                }
            )
    if setup is None:
        raise RuntimeError("Missing SETUP line in output")
    if not samples:
        raise RuntimeError("Missing SAMPLE lines in output")
    return setup, samples


def load_state_csvs(state_dir, ranks):
    atoms = {}
    for r in range(ranks):
        path = Path(state_dir) / f"state_r{r}.csv"
        if not path.exists():
            raise RuntimeError(f"Missing state file {path}")
        with path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tag = int(row["tag"])
                if tag in atoms:
                    raise RuntimeError(f"Duplicate tag {tag} across rank CSVs")
                atoms[tag] = (
                    (float(row["x"]), float(row["y"]), float(row["z"])),
                    (float(row["vx"]), float(row["vy"]), float(row["vz"])),
                    (float(row["fx"]), float(row["fy"]), float(row["fz"])),
                )
    return atoms


def rel_diff(a, b):
    denom = max(abs(a), abs(b), 1.0e-30)
    return abs(a - b) / denom


def run_case(binary, cfg_text, ranks, workdir, label):
    cfg_path = workdir / f"{label}.toml"
    cfg_path.write_text(cfg_text)
    t0 = time.perf_counter()
    cmd = ["mpirun", "--oversubscribe", "-np", str(ranks), str(binary), str(cfg_path)]
    proc = run_cmd(cmd)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Run {label} (np={ranks}) failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    setup, samples = parse_output(proc.stdout)
    return setup, samples, wall


def steps_to_threshold(samples, rel_tol):
    f0 = samples[0]["f_mech"]
    for s in samples:
        if s["f_mech"] / f0 <= rel_tol:
            return s["step"]
    return None


def make_plots(mpi_results, mpi_diffs, bench_results):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: matplotlib unavailable ({exc}); skipping plot generation")
        return []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    # Plot 1: FIRE vs QuickMin convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    styles = {
        "fire_adaptive": ("#1f77b4", "-", 2.2, "FIRE (adaptive dt, dt_max=1.5*dt0)"),
        "fire_fixed_dt": ("#2ca02c", "--", 2.0, "FIRE (fixed dt = dt0)"),
        "quickmin_undamped": ("#d62728", ":", 1.8, "QuickMin (gamma = 0)"),
        "quickmin_visc_4000": ("#ff7f0e", "-.", 1.8, "QuickMin + viscous (gamma = 4e3 1/s)"),
        "quickmin_visc_16000": ("#9467bd", (0, (3, 1, 1, 1)), 1.8, "QuickMin + viscous (gamma = 1.6e4 1/s)"),
    }
    for name, data in bench_results.items():
        samples = data["samples"]
        steps = [s["step"] for s in samples]
        f0 = samples[0]["f_mech"]
        rel_f = [max(s["f_mech"] / f0, 1.0e-16) for s in samples]
        tip_mm = [-s["tip_uy"] * 1.0e3 for s in samples]
        color, ls, lw, lbl = styles[name]
        ax1.semilogy(steps, rel_f, color=color, linestyle=ls, linewidth=lw, label=lbl)
        ax2.plot(steps, tip_mm, color=color, linestyle=ls, linewidth=lw, label=lbl)

    ax1.axhline(1.0e-4, color="0.4", linestyle="--", linewidth=0.9, label="1e-4 threshold")
    ax1.set_xlabel("Step")
    ax1.set_ylabel(r"Relative mechanical force residual $|F_{\mathrm{mech}}|_2 / |F_0|_2$")
    ax1.set_title("Cantilever Bending Relaxation: Force Residual")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8, loc="lower left")

    ax2.set_xlabel("Step")
    ax2.set_ylabel("Mean tip deflection $-u_y$ [mm]")
    ax2.set_title("Cantilever Bending Relaxation: Tip Deflection")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    p1 = PLOTS_DIR / "fire_vs_quickmin_convergence.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1.relative_to(REPO)))

    # Plot 2: 1/2/4-rank MPI decomposition invariance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for name, color, ls in [("n1", "#1f77b4", "-"), ("n2", "#ff7f0e", "--"), ("n4", "#2ca02c", ":")]:
        samples = mpi_results[name]["samples"]
        steps = [s["step"] for s in samples]
        f0 = samples[0]["f_mech"]
        rel_f = [max(s["f_mech"] / f0, 1.0e-16) for s in samples]
        ax1.semilogy(steps, rel_f, color=color, linestyle=ls, linewidth=2.0, label=f"{name}")

    ax1.set_xlabel("Step")
    ax1.set_ylabel(r"$|F_{\mathrm{mech}}|_2 / |F_0|_2$")
    ax1.set_title("FIRE 1/2/4-Rank Trajectory Overlay")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=9)

    for name, color, marker in [("n2", "#ff7f0e", "o"), ("n4", "#2ca02c", "s")]:
        series = mpi_diffs[name]["step_series"]
        steps = [x["step"] for x in series]
        f_err = [max(x["f_mech_norm_rel"], 1.0e-16) for x in series]
        u_err = [max(x["tip_uy_rel"], 1.0e-16) for x in series]
        ax2.semilogy(steps, f_err, color=color, marker=marker, markersize=3, linewidth=1.4, label=f"{name} vs n1: |ΔF_mech|/|F_0|")
        ax2.semilogy(steps, u_err, color=color, linestyle="--", linewidth=1.4, label=f"{name} vs n1: tip_uy rel")

    ax2.axhline(TOL["f_mech_norm_rel"], color="r", linestyle=":", linewidth=1.0, label=f"gate ({TOL['f_mech_norm_rel']:.0e})")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Relative difference vs n1 (1x1x1)")
    ax2.set_title("FIRE MPI Decomposition Error (f64 Associativity Floor)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    p2 = PLOTS_DIR / "fire_mpi_invariance.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2.relative_to(REPO)))

    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        report_path = HERE / "fire_relaxation_report.json"
        report = json.loads(report_path.read_text())
        mpi_results = {
            k: {"samples": v}
            for k, v in report["mpi_invariance"]["trajectories"].items()
        }
        mpi_diffs = report["mpi_invariance"]["diffs"]
        bench_results = {
            k: {"samples": v["trajectory"]}
            for k, v in report["convergence_comparison"].items()
        }
        plots = make_plots(mpi_results, mpi_diffs, bench_results)
        report["plots"] = plots
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Generated plots: {plots}")
        return

    if not args.skip_build:
        print(f"Building example {EXAMPLE} (release, default MPI features)...")
        proc = run_cmd(["cargo", "build", "--release", "--example", EXAMPLE])
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            sys.exit(proc.returncode)

    binary = REPO / "target" / "release" / "examples" / EXAMPLE
    base_text = BASE_CONFIG.read_text()

    host = host_label()
    arch = f"{platform.machine()}-{platform.system().lower()}"

    mpi_results = {}
    mpi_atoms = {}
    bench_results = {}
    failures = []

    with tempfile.TemporaryDirectory(prefix="pd_fire_relaxation_") as tmp:
        tmp_path = Path(tmp)

        print("=== Part A: 1/2/4-rank FIRE MPI decomposition invariance ===")
        for name, ranks, grid in DECOMPOSITIONS:
            state_dir = tmp_path / f"state_{name}"
            cfg = make_config(
                base_text,
                grid=grid,
                relaxer="fire",
                viscous_gamma=0.0,
                adaptive_dt=True,
                dt_max_factor=1.5,
                steps=MPI_STEPS,
                sample_every=SAMPLE_EVERY,
                state_dir=state_dir,
            )
            setup, samples, wall = run_case(binary, cfg, ranks, tmp_path, f"mpi_{name}")
            mpi_results[name] = {"setup": setup, "samples": samples, "wall_s": wall}
            mpi_atoms[name] = load_state_csvs(state_dir, ranks)
            f0 = samples[0]["f_mech"]
            f_end = samples[-1]["f_mech"]
            print(
                f"  {name} ({grid[0]}x{grid[1]}x{grid[2]}): wall={wall:.2f}s "
                f"atoms={setup['n_atoms']} bonds={setup['family_entries']} "
                f"resets={samples[-1]['resets']} f_rel={f_end / f0:.3e} "
                f"tip_uy={samples[-1]['tip_uy']:.6e}"
            )

        ref_setup = mpi_results["n1"]["setup"]
        ref_samples = mpi_results["n1"]["samples"]
        ref_atoms = mpi_atoms["n1"]
        f0_ref = ref_samples[0]["f_mech"]
        ke_peak_ref = max(s["ke"] for s in ref_samples)

        if ref_samples[-1]["f_mech"] / f0_ref > TOL["fire_final_rel_res_max"]:
            failures.append(
                f"n1 final relative force residual {ref_samples[-1]['f_mech'] / f0_ref:.3e} > {TOL['fire_final_rel_res_max']:.1e}"
            )
        for name in ("n1", "n2", "n4"):
            if not all(s["all_finite"] for s in mpi_results[name]["samples"]):
                failures.append(f"{name}: non-finite values observed")

        mpi_diffs = {}
        for name in ("n2", "n4"):
            st = mpi_results[name]["setup"]
            for key in ("n_atoms", "n_clamp", "n_tip", "n_free", "family_entries"):
                if st[key] != ref_setup[key]:
                    failures.append(f"{name} setup {key}={st[key]} != n1 {ref_setup[key]}")

            samps = mpi_results[name]["samples"]
            if len(samps) != len(ref_samples):
                failures.append(f"{name} sample count {len(samps)} != n1 {len(ref_samples)}")
            max_reset_diff = 0
            max_dt_rel = 0.0
            max_alpha_rel = 0.0
            max_f_norm_rel = 0.0
            max_tip_rel = 0.0
            max_ke_peak_rel = 0.0
            step_series = []
            for a, b in zip(ref_samples, samps):
                assert a["step"] == b["step"]
                r_diff = abs(a["resets"] - b["resets"])
                dt_r = rel_diff(a["dt"], b["dt"])
                al_r = rel_diff(a["alpha"], b["alpha"])
                fm_r = abs(a["f_mech"] - b["f_mech"]) / f0_ref
                ty_r = 0.0 if (a["tip_uy"] == 0.0 and b["tip_uy"] == 0.0) else rel_diff(a["tip_uy"], b["tip_uy"])
                ke_r = abs(a["ke"] - b["ke"]) / max(ke_peak_ref, 1.0e-30)
                max_reset_diff = max(max_reset_diff, r_diff)
                max_dt_rel = max(max_dt_rel, dt_r)
                max_alpha_rel = max(max_alpha_rel, al_r)
                max_f_norm_rel = max(max_f_norm_rel, fm_r)
                max_tip_rel = max(max_tip_rel, ty_r)
                max_ke_peak_rel = max(max_ke_peak_rel, ke_r)
                step_series.append({"step": a["step"], "f_mech_norm_rel": fm_r, "tip_uy_rel": ty_r})

            atoms = mpi_atoms[name]
            tag_mismatch = len(set(ref_atoms.keys()) ^ set(atoms.keys()))
            max_pos_abs = 0.0
            max_vel_abs = 0.0
            max_force_abs = 0.0
            for tag, (p1, v1, f1) in ref_atoms.items():
                if tag not in atoms:
                    continue
                p2, v2, f2 = atoms[tag]
                dp = math.sqrt(sum((p1[d] - p2[d]) ** 2 for d in range(3)))
                dv = math.sqrt(sum((v1[d] - v2[d]) ** 2 for d in range(3)))
                df = math.sqrt(sum((f1[d] - f2[d]) ** 2 for d in range(3)))
                max_pos_abs = max(max_pos_abs, dp)
                max_vel_abs = max(max_vel_abs, dv)
                max_force_abs = max(max_force_abs, df)
            max_force_norm_rel = max_force_abs / f0_ref

            mpi_diffs[name] = {
                "tag_mismatch": tag_mismatch,
                "max_reset_diff": max_reset_diff,
                "max_dt_rel": max_dt_rel,
                "max_alpha_rel": max_alpha_rel,
                "max_f_mech_norm_rel": max_f_norm_rel,
                "max_tip_uy_rel": max_tip_rel,
                "max_ke_peak_rel": max_ke_peak_rel,
                "max_atom_pos_abs": max_pos_abs,
                "max_atom_vel_abs": max_vel_abs,
                "max_atom_force_norm_rel": max_force_norm_rel,
                "step_series": step_series,
            }
            print(
                f"  diff {name} vs n1: resets={max_reset_diff} dt_rel={max_dt_rel:.2e} "
                f"alpha_rel={max_alpha_rel:.2e} f_norm_rel={max_f_norm_rel:.2e} tip_rel={max_tip_rel:.2e} "
                f"ke_peak_rel={max_ke_peak_rel:.2e} pos_abs={max_pos_abs:.2e} vel_abs={max_vel_abs:.2e} "
                f"force_rel={max_force_norm_rel:.2e}"
            )
            checks = [
                ("tag_mismatch", tag_mismatch, 0),
                ("resets_diff", max_reset_diff, TOL["resets_diff"]),
                ("dt_rel", max_dt_rel, TOL["dt_rel"]),
                ("alpha_rel", max_alpha_rel, TOL["alpha_rel"]),
                ("f_mech_norm_rel", max_f_norm_rel, TOL["f_mech_norm_rel"]),
                ("tip_uy_rel", max_tip_rel, TOL["tip_uy_rel"]),
                ("ke_peak_rel", max_ke_peak_rel, TOL["ke_peak_rel"]),
                ("atom_pos_abs", max_pos_abs, TOL["atom_pos_abs"]),
                ("atom_vel_abs", max_vel_abs, TOL["atom_vel_abs"]),
                ("atom_force_norm_rel", max_force_norm_rel, TOL["atom_force_norm_rel"]),
            ]
            for metric, val, limit in checks:
                if val > limit:
                    failures.append(f"{name} {metric}={val:.3e} > tol {limit:.3e}")

        print("\n=== Part B: FIRE vs viscous-damped QuickMin convergence ===")
        for label, relaxer, gamma, adaptive_dt, dt_max_factor in RELAXER_CASES:
            cfg = make_config(
                base_text,
                grid=(1, 1, 1),
                relaxer=relaxer,
                viscous_gamma=gamma,
                adaptive_dt=adaptive_dt,
                dt_max_factor=dt_max_factor,
                steps=BENCH_STEPS,
                sample_every=SAMPLE_EVERY,
                state_dir="",
            )
            setup, samples, wall = run_case(binary, cfg, 1, tmp_path, f"bench_{label}")
            f0 = samples[0]["f_mech"]
            f_end = samples[-1]["f_mech"]
            s_1e4 = steps_to_threshold(samples, 1.0e-4)
            s_1e6 = steps_to_threshold(samples, 1.0e-6)
            bench_results[label] = {
                "relaxer": relaxer,
                "viscous_gamma": gamma,
                "adaptive_dt": adaptive_dt,
                "dt_max_factor": dt_max_factor,
                "wall_s": wall,
                "f0": f0,
                "final_f_mech": f_end,
                "final_rel_res": f_end / f0,
                "final_tip_uy": samples[-1]["tip_uy"],
                "steps_to_1e4": s_1e4,
                "steps_to_1e6": s_1e6,
                "samples": samples,
            }
            print(
                f"  {label:20s}: wall={wall:.2f}s steps@1e-4={str(s_1e4):>5s} "
                f"steps@1e-6={str(s_1e6):>5s} final_f_rel={f_end / f0:.3e} "
                f"tip_uy={samples[-1]['tip_uy']:.6e}"
            )

        qm_steps = [
            bench_results[k]["steps_to_1e4"]
            for k in ("quickmin_undamped", "quickmin_visc_4000", "quickmin_visc_16000")
            if bench_results[k]["steps_to_1e4"] is not None
        ]
        best_qm_steps = min(qm_steps) if qm_steps else BENCH_STEPS
        best_qm_final = min(
            bench_results[k]["final_rel_res"]
            for k in ("quickmin_undamped", "quickmin_visc_4000", "quickmin_visc_16000")
        )

        for fire_key in ("fire_adaptive", "fire_fixed_dt"):
            fs = bench_results[fire_key]["steps_to_1e4"]
            if fs is None:
                failures.append(f"{fire_key} did not reach 1e-4 residual within {BENCH_STEPS} steps")
            else:
                speedup = best_qm_steps / fs
                if speedup < TOL["min_speedup_vs_best_quickmin"]:
                    failures.append(
                        f"{fire_key} speedup {speedup:.2f}x vs best QuickMin ({best_qm_steps} steps) "
                        f"< {TOL['min_speedup_vs_best_quickmin']:.1f}x"
                    )
            if bench_results[fire_key]["final_rel_res"] >= best_qm_final:
                failures.append(
                    f"{fire_key} final_rel_res {bench_results[fire_key]['final_rel_res']:.3e} "
                    f">= best QuickMin {best_qm_final:.3e}"
                )

    plots = make_plots(mpi_results, mpi_diffs, bench_results)

    report = {
        "host": host,
        "arch": arch,
        "mpi_steps": MPI_STEPS,
        "bench_steps": BENCH_STEPS,
        "tolerances": TOL,
        "mpi_invariance": {
            "n1_setup": mpi_results["n1"]["setup"],
            "n1_final": mpi_results["n1"]["samples"][-1],
            "trajectories": {
                k: [{"step": s["step"], "f_mech": s["f_mech"], "tip_uy": s["tip_uy"]} for s in v["samples"]]
                for k, v in mpi_results.items()
            },
            "diffs": mpi_diffs,
        },
        "convergence_comparison": {
            k: {
                **{mk: mv for mk, mv in v.items() if mk != "samples"},
                "trajectory": [{"step": s["step"], "f_mech": s["f_mech"], "tip_uy": s["tip_uy"]} for s in v["samples"]],
            }
            for k, v in bench_results.items()
        },
        "plots": plots,
        "passed": len(failures) == 0,
        "failures": failures,
    }
    report_path = HERE / "fire_relaxation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== Summary ===")
    print(f"Host: {host} ({arch})")
    print(f"Report: {report_path.relative_to(REPO)}")
    if failures:
        print("FAIL:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("PASS: all 1/2/4-rank MPI invariance and FIRE-vs-QuickMin convergence gates passed.")


if __name__ == "__main__":
    main()
