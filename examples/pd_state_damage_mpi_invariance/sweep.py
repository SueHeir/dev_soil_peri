#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for peri_state with active
critical-stretch bond breakage, DamageWeightedVolume::Current mode,
spatially/temporally varying thermal_stretch, and cross-rank migration.

Runs a 3-D brittle LPS prism (nu = 0.28 != 1/4, periodic x and z, free y) with
a centered planar pre-notch straddling the x = 0.008 m and y = 0.008 m MPI rank
cuts (and spanning the z = 0.008 m rank cut in 2x2x2 runs), initial tensile
pre-strain + non-affine wave perturbation, and a spatially/temporally varying
cooling thermal_stretch field across three scenarios:
  - current:           16x16x8  (2048 pts), stationary, 1x1x1 / 2x1x1 / 2x2x1
  - reference:         16x16x8  (2048 pts), stationary, 1x1x1 / 2x1x1 / 2x2x1
  - migrating_current: 16x16x16 (4096 pts), drift_vel=[500, 450, 550] m/s,
                       1x1x1 / 2x1x1 / 2x2x1 / 2x2x2 (8-rank z-split)
"""

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXAMPLE = "pd_state_damage_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

# (mode_name, dwv_mode, z_high, drift_vel, decomp_tags)
CASES = [
    ("current", "current", 0.008, [0.0, 0.0, 0.0], ("n1", "n2", "n4")),
    ("reference", "reference", 0.008, [0.0, 0.0, 0.0], ("n1", "n2", "n4")),
    (
        "migrating_current",
        "current",
        0.016,
        [500.0, 450.0, 550.0],
        ("n1", "n2", "n4", "n8"),
    ),
]
MODES = tuple(name for name, *_ in CASES)

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]
DECOMP_BY_TAG = {tag: (tag, ranks, grid) for tag, ranks, grid in DECOMPOSITIONS}

# Stated pass bands: exact 0 on discrete bond-breakage and topology invariants,
# floating-point associativity floor on continuous per-atom and trajectory fields.
TOL = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "notch_severed_mismatch": 0.0,
    "broken_bonds_mismatch": 0.0,
    "atom_broken_bonds_mismatch": 0.0,
    "atom_broken_hash_mismatch": 0.0,
    "ghost_th_err": 1.0e-15,
    "momentum_drift": 1.0e-11,
    "momentum_delta": 1.0e-11,
    "ke_rel": 1.0e-11,
    "theta_l2_rel": 1.0e-11,
    "force_l2_rel": 1.0e-11,
    "atom_damage_abs": 1.0e-14,
    "atom_thermal_stretch_abs": 1.0e-15,
    "atom_weighted_volume_rel": 1.0e-12,
    "atom_intact_weighted_volume_rel": 1.0e-12,
    "atom_theta_rel": 1.0e-10,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-10,
    "atom_force_rel": 1.0e-10,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) notch_severed=(\d+) "
    r"dwv_mode=(\w+) s0=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) dt=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) broken_bonds=(\d+) "
    r"sum_damage=([-+0-9.eE]+) max_damage=([-+0-9.eE]+) min_wv_ratio=([-+0-9.eE]+) "
    r"ke=([-+0-9.eE]+) px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"theta_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) max_disp=([-+0-9.eE]+) "
    r"ghost_th_err=([-+0-9.eE]+) n_migrated=(\d+) n_migrated_damaged=(\d+) "
    r"asymmetric_bonds=(\d+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, dwv_mode, z_high, drift_vel, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r"(?m)^z_high\s*=\s*[-+0-9.eE]+\s*$", f"z_high = {z_high}", text, count=1
    )
    text, c5 = re.subn(
        r"(?m)^max\s*=\s*\[0\.016,\s*0\.016,\s*[-+0-9.eE]+\]\s*$",
        f"max = [0.016, 0.016, {z_high}]",
        text,
        count=1,
    )
    text, c6 = re.subn(
        r'(?m)^damage_weighted_volume\s*=\s*"[^"]*"\s*$',
        f'damage_weighted_volume = "{dwv_mode}"',
        text,
        count=1,
    )
    text, c7 = re.subn(
        r"(?m)^drift_vel\s*=\s*\[[^\]]*\](?:\s*#.*)?$",
        f"drift_vel = [{drift_vel[0]}, {drift_vel[1]}, {drift_vel[2]}]",
        text,
        count=1,
    )
    text, c8 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    if (c1, c2, c3, c4, c5, c6, c7, c8) != (1, 1, 1, 1, 1, 1, 1, 1):
        raise SystemExit(
            f"failed to substitute config fields: {(c1, c2, c3, c4, c5, c6, c7, c8)}"
        )
    return text


def parse_output(output):
    m = SETUP_RE.search(output)
    if not m:
        print(output[-4000:])
        raise SystemExit("missing SETUP line in output")
    setup = {
        "ranks": int(m.group(1)),
        "n_atoms": int(m.group(2)),
        "family_entries": int(m.group(3)),
        "notch_severed": int(m.group(4)),
        "dwv_mode": m.group(5),
        "s0": float(m.group(6)),
        "box": [float(m.group(7)), float(m.group(8)), float(m.group(9))],
        "dt": float(m.group(10)),
        "steps": int(m.group(11)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "broken_bonds": int(sm.group(4)),
            "sum_damage": float(sm.group(5)),
            "max_damage": float(sm.group(6)),
            "min_wv_ratio": float(sm.group(7)),
            "ke": float(sm.group(8)),
            "p": [float(sm.group(9)), float(sm.group(10)), float(sm.group(11))],
            "theta_l2": float(sm.group(12)),
            "force_l2": float(sm.group(13)),
            "max_disp": float(sm.group(14)),
            "ghost_th_err": float(sm.group(15)),
            "n_migrated": int(sm.group(16)),
            "n_migrated_damaged": int(sm.group(17)),
            "asymmetric_bonds": int(sm.group(18)),
            "all_finite": sm.group(19) == "true",
        }
    if not samples:
        print(output[-4000:])
        raise SystemExit("no SAMPLE lines found in output")
    return setup, samples


def load_atom_states(state_dir, ranks):
    atoms = {}
    duplicate_tags = 0
    for r in range(ranks):
        path = Path(state_dir) / f"state_r{r}.csv"
        if not path.is_file():
            raise SystemExit(f"missing per-rank state file: {path}")
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                tag = int(row["tag"])
                if tag in atoms:
                    duplicate_tags += 1
                atoms[tag] = {
                    "broken_bonds": int(row["broken_bonds"]),
                    "broken_hash": int(row["broken_hash"]),
                    "damage": float(row["damage"]),
                    "weighted_volume": float(row["weighted_volume"]),
                    "intact_weighted_volume": float(row["intact_weighted_volume"]),
                    "thermal_stretch": float(row["thermal_stretch"]),
                    "theta": float(row["theta"]),
                    "pos": [float(row["x"]), float(row["y"]), float(row["z"])],
                    "vel": [float(row["vx"]), float(row["vy"]), float(row["vz"])],
                    "force": [float(row["fx"]), float(row["fy"]), float(row["fz"])],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def min_image_diff_xz(a, b, box):
    d = [a[k] - b[k] for k in range(3)]
    for axis in (0, 2):
        if box[axis] > 0.0:
            d[axis] -= box[axis] * round(d[axis] / box[axis])
    return d


def rel_diff(a, b):
    denom = max(abs(a), abs(b), 1.0e-30)
    return abs(a - b) / denom


def compare_against_ref(ref, cur):
    box = ref["setup"]["box"]
    metrics = {}

    metrics["atom_count"] = float(abs(cur["setup"]["n_atoms"] - ref["setup"]["n_atoms"]))
    metrics["family_entries"] = float(
        abs(cur["setup"]["family_entries"] - ref["setup"]["family_entries"])
    )
    metrics["notch_severed_mismatch"] = float(
        abs(cur["setup"]["notch_severed"] - ref["setup"]["notch_severed"])
    )

    ref_tags = set(ref["atoms"].keys())
    cur_tags = set(cur["atoms"].keys())
    metrics["tag_mismatch"] = float(len(ref_tags ^ cur_tags) + cur["duplicate_tags"])

    steps = sorted(ref["samples"].keys())
    if set(cur["samples"].keys()) != set(steps):
        raise SystemExit(f"mismatched sample steps: {sorted(cur['samples'])} vs {steps}")

    p0 = cur["samples"][steps[0]]["p"]
    max_broken_diff = 0
    max_ghost_th_err = 0.0
    max_p_drift = 0.0
    max_p_delta = 0.0
    max_ke_rel = 0.0
    max_theta_rel = 0.0
    max_force_rel = 0.0

    for step in steps:
        rs = ref["samples"][step]
        cs = cur["samples"][step]
        if not cs["all_finite"]:
            raise SystemExit(f"non-finite values detected at step {step} on {cur['tag']}")
        max_broken_diff = max(max_broken_diff, abs(cs["broken_bonds"] - rs["broken_bonds"]))
        max_ghost_th_err = max(max_ghost_th_err, cs["ghost_th_err"])
        max_p_drift = max(max_p_drift, vec_norm([cs["p"][k] - p0[k] for k in range(3)]))
        max_p_delta = max(max_p_delta, vec_norm([cs["p"][k] - rs["p"][k] for k in range(3)]))
        max_ke_rel = max(max_ke_rel, rel_diff(cs["ke"], rs["ke"]))
        max_theta_rel = max(max_theta_rel, rel_diff(cs["theta_l2"], rs["theta_l2"]))
        max_force_rel = max(max_force_rel, rel_diff(cs["force_l2"], rs["force_l2"]))

    metrics["broken_bonds_mismatch"] = float(max_broken_diff)
    metrics["ghost_th_err"] = max_ghost_th_err
    metrics["momentum_drift"] = max_p_drift
    metrics["momentum_delta"] = max_p_delta
    metrics["ke_rel"] = max_ke_rel
    metrics["theta_l2_rel"] = max_theta_rel
    metrics["force_l2_rel"] = max_force_rel

    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())
    max_ref_theta = max(abs(a["theta"]) for a in ref["atoms"].values())
    max_ref_wv = max(abs(a["weighted_volume"]) for a in ref["atoms"].values())
    max_ref_iwv = max(abs(a["intact_weighted_volume"]) for a in ref["atoms"].values())

    broken_mismatch = 0
    hash_mismatch = 0
    max_damage_abs = 0.0
    max_th_abs = 0.0
    max_wv_abs = 0.0
    max_iwv_abs = 0.0
    max_theta_abs = 0.0
    max_pos_abs = 0.0
    max_vel_abs = 0.0
    max_force_abs = 0.0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        if ca["broken_bonds"] != ra["broken_bonds"]:
            broken_mismatch += 1
        if ca["broken_hash"] != ra["broken_hash"]:
            hash_mismatch += 1
        max_damage_abs = max(max_damage_abs, abs(ca["damage"] - ra["damage"]))
        max_th_abs = max(max_th_abs, abs(ca["thermal_stretch"] - ra["thermal_stretch"]))
        max_wv_abs = max(max_wv_abs, abs(ca["weighted_volume"] - ra["weighted_volume"]))
        max_iwv_abs = max(
            max_iwv_abs, abs(ca["intact_weighted_volume"] - ra["intact_weighted_volume"])
        )
        max_theta_abs = max(max_theta_abs, abs(ca["theta"] - ra["theta"]))
        max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff_xz(ca["pos"], ra["pos"], box)))
        max_vel_abs = max(max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)]))
        max_force_abs = max(
            max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
        )

    metrics["atom_broken_bonds_mismatch"] = float(broken_mismatch)
    metrics["atom_broken_hash_mismatch"] = float(hash_mismatch)
    metrics["atom_damage_abs"] = max_damage_abs
    metrics["atom_thermal_stretch_abs"] = max_th_abs
    metrics["atom_weighted_volume_rel"] = max_wv_abs / max(max_ref_wv, 1.0e-30)
    metrics["atom_intact_weighted_volume_rel"] = max_iwv_abs / max(max_ref_iwv, 1.0e-30)
    metrics["atom_theta_rel"] = max_theta_abs / max(max_ref_theta, 1.0e-30)
    metrics["atom_pos_abs"] = max_pos_abs
    metrics["atom_vel_rel"] = max_vel_abs / max(max_ref_vel, 1.0e-30)
    metrics["atom_force_rel"] = max_force_abs / max(max_ref_force, 1.0e-30)
    return metrics


def maybe_plot(mode_comparisons, passed):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    keys = [
        ("broken_bonds_mismatch", "broken"),
        ("atom_broken_hash_mismatch", "bond hash"),
        ("ghost_th_err", "ghost ε_th"),
        ("atom_damage_abs", "damage"),
        ("atom_weighted_volume_rel", "m rel"),
        ("atom_intact_weighted_volume_rel", "m_intact rel"),
        ("atom_theta_rel", "θ rel"),
        ("atom_pos_abs", "pos"),
        ("atom_vel_rel", "vel rel"),
        ("atom_force_rel", "force rel"),
        ("momentum_delta", "mom Δ"),
        ("ke_rel", "KE rel"),
    ]
    labels = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    floor = 1.0e-18

    bar_styles = {
        "n2": ("2×1×1 vs 1×1×1", "#4c78a8"),
        "n4": ("2×2×1 vs 1×1×1", "#f58518"),
        "n8": ("2×2×2 vs 1×1×1", "#54a24b"),
    }
    panel_titles = {
        "current": 'stationary: dwv = "current" (16×16×8)',
        "reference": 'stationary: dwv = "reference" (16×16×8)',
        "migrating_current": 'migrating 2×2×2: dwv = "current" (16×16×16)',
    }

    fig, axes = plt.subplots(1, len(CASES), figsize=(18.0, 5.2), sharey=True)
    for ax, (mode, _dwv_mode, _z_high, _drift_vel, decomp_tags) in zip(axes, CASES):
        comps = mode_comparisons[mode]
        compare_tags = [t for t in decomp_tags if t != "n1"]
        n_bars = len(compare_tags)
        width = 0.72 / n_bars
        for idx, tag in enumerate(compare_tags):
            grid_lbl, color = bar_styles[tag]
            vals = [max(comps[tag][k], floor) for k, _ in keys]
            offset = (idx - 0.5 * (n_bars - 1)) * width
            ax.bar(x + offset, vals, width, label=grid_lbl, color=color, alpha=0.9)

        tols = [max(TOL[k], floor) for k, _ in keys]
        ax.plot(
            x,
            tols,
            "o--",
            color="#d62728",
            linewidth=1.4,
            markersize=4.2,
            label="pass gate (0 plotted at 1e-18)",
        )
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.5, 1.0e-9)
        ax.set_xticks(x, labels, rotation=34, ha="right")
        ax.set_title(panel_titles.get(mode, mode))
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.8)

    axes[0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "peri_state 1/2/4/8-rank MPI invariance with active fracture, thermal_stretch ghost sync & cross-rank migration",
        fontsize=11.5,
    )
    axes[-1].text(
        0.99,
        0.95,
        "PASS" if passed else "FAIL",
        transform=axes[-1].transAxes,
        ha="right",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="#2ca02c" if passed else "#d62728",
    )

    fig.tight_layout()
    out = PLOTS_DIR / "mpi_decomposition_deltas.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true", help="skip cargo build")
    parser.add_argument(
        "--report",
        type=Path,
        default=HERE / "mpi_invariance_report.json",
        help="path to write/read JSON summary report",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="regenerate plot from existing JSON report",
    )
    parser.add_argument(
        "--max-ranks",
        type=int,
        default=None,
        help="only run decompositions with at most this many MPI ranks",
    )
    parser.add_argument(
        "--oversubscribe",
        action="store_true",
        help="pass --oversubscribe to mpirun (useful on small CI runners)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip plot generation",
    )
    args = parser.parse_args()

    if args.plot_only:
        data = json.loads(args.report.read_text(encoding="utf-8"))
        mode_comps = {m: data["modes"][m]["comparisons"] for m in MODES}
        plot_path = maybe_plot(mode_comps, bool(data["passed"]))
        if not plot_path:
            raise SystemExit("matplotlib/numpy required for --plot-only")
        print(f"wrote {plot_path.relative_to(REPO)}")
        return

    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    if not mpirun:
        raise SystemExit("mpirun/mpiexec is required for the 1/2/4/8-rank MPI gate")

    if not args.no_build:
        print(f"building {EXAMPLE} (release, MPI enabled)...")
        build = run_cmd(["cargo", "build", "--release", "--example", EXAMPLE])
        if build.returncode != 0:
            print(build.stdout[-4000:])
            print(build.stderr[-4000:])
            raise SystemExit("cargo build failed")

    executable = REPO / "target" / "release" / "examples" / EXAMPLE
    base_text = BASE_CONFIG.read_text(encoding="utf-8")

    host = os.environ.get("MAC_RUN_HOST") or socket.gethostname()
    arch = f"{platform.machine()}-{platform.system().lower()}"

    all_passed = True
    modes_report = {}
    mode_comparisons = {}

    tmp_base = os.environ.get("TMPDIR") or str(HERE)
    with tempfile.TemporaryDirectory(prefix="peri-damage-mpi-", dir=tmp_base) as tmp:
        tmp_path = Path(tmp)
        for mode, dwv_mode, z_high, drift_vel, raw_decomp_tags in CASES:
            decomp_tags = tuple(
                t
                for t in raw_decomp_tags
                if args.max_ranks is None or DECOMP_BY_TAG[t][1] <= args.max_ranks
            )
            if len(decomp_tags) < 2:
                raise SystemExit(
                    "--max-ranks must be at least 2 to compare multi-rank runs against n1"
                )
            migrating = any(v != 0.0 for v in drift_vel)
            print(
                f"\n=== scenario: {mode} (dwv={dwv_mode}, z_high={z_high}, drift={drift_vel}) ==="
            )
            runs = {}
            for tag in decomp_tags:
                _, ranks, grid = DECOMP_BY_TAG[tag]
                state_dir = tmp_path / f"{mode}_{tag}_state"
                cfg_path = tmp_path / f"{mode}_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, dwv_mode, z_high, drift_vel, state_dir),
                    encoding="utf-8",
                )
                mpi_cmd = [mpirun]
                if args.oversubscribe:
                    mpi_cmd.append("--oversubscribe")
                mpi_cmd.extend(["-np", str(ranks), str(executable), str(cfg_path)])
                t0 = time.perf_counter()
                res = run_cmd(mpi_cmd)
                wall = time.perf_counter() - t0
                if res.returncode != 0:
                    print(res.stdout[-4000:])
                    print(res.stderr[-4000:])
                    raise SystemExit(f"{mode}/{tag} ({ranks} ranks) failed")
                setup, samples = parse_output(res.stdout + res.stderr)
                atoms, dup = load_atom_states(state_dir, ranks)
                steps = sorted(samples.keys())
                first_s = samples[steps[0]]
                last_s = samples[steps[-1]]
                runs[tag] = {
                    "tag": tag,
                    "ranks": ranks,
                    "grid": list(grid),
                    "wall_s": wall,
                    "setup": setup,
                    "samples": samples,
                    "atoms": atoms,
                    "duplicate_tags": dup,
                }
                print(
                    f"  {tag} ({grid[0]}x{grid[1]}x{grid[2]}): wall={wall:.2f}s "
                    f"notch={setup['notch_severed']} broken={first_s['broken_bonds']}->{last_s['broken_bonds']} "
                    f"max_dmg={last_s['max_damage']:.4f} min_wv_ratio={last_s['min_wv_ratio']:.4f} "
                    f"migrated={last_s['n_migrated']} (dmg={last_s['n_migrated_damaged']}) "
                    f"ghost_th_err={last_s['ghost_th_err']:.2e} asym={last_s['asymmetric_bonds']}"
                )

            ref = runs["n1"]
            ref_steps = sorted(ref["samples"].keys())
            ref_first = ref["samples"][ref_steps[0]]
            ref_last = ref["samples"][ref_steps[-1]]
            compare_tags = [t for t in decomp_tags if t != "n1"]

            # Physics activity guards: ensure fracture, current weighted-volume updates,
            # and (when migrating) cross-rank migration of partially damaged atoms occurred.
            activity_failures = []
            if ref["setup"]["notch_severed"] <= 0:
                activity_failures.append("notch_severed == 0")
            dynamic_broken = ref_last["broken_bonds"] - ref["setup"]["notch_severed"]
            if dynamic_broken <= 0:
                activity_failures.append(f"no dynamic bond breakage occurred (dynamic_broken={dynamic_broken})")
            if ref_last["asymmetric_bonds"] != 0:
                activity_failures.append(f"asymmetric_bonds={ref_last['asymmetric_bonds']} on n1")
            if dwv_mode == "current" and ref_last["min_wv_ratio"] >= 0.95:
                activity_failures.append(
                    f"DamageWeightedVolume::Current did not reduce weighted_volume (min_wv_ratio={ref_last['min_wv_ratio']})"
                )
            if migrating:
                for tag in compare_tags:
                    last_m = runs[tag]["samples"][ref_steps[-1]]["n_migrated"]
                    last_md = runs[tag]["samples"][ref_steps[-1]]["n_migrated_damaged"]
                    if last_m <= 0:
                        activity_failures.append(f"{tag}.n_migrated == 0 in migrating scenario")
                    if last_md <= 0:
                        activity_failures.append(
                            f"{tag}.n_migrated_damaged == 0 in migrating scenario"
                        )
                if "n8" in runs and "n4" in runs:
                    n8_m = runs["n8"]["samples"][ref_steps[-1]]["n_migrated"]
                    n4_m = runs["n4"]["samples"][ref_steps[-1]]["n_migrated"]
                    n8_md = runs["n8"]["samples"][ref_steps[-1]]["n_migrated_damaged"]
                    n4_md = runs["n4"]["samples"][ref_steps[-1]]["n_migrated_damaged"]
                    if n8_m <= n4_m:
                        activity_failures.append(
                            f"z-split did not increase migrated atoms (n8={n8_m} <= n4={n4_m})"
                        )
                    if n8_md <= n4_md:
                        activity_failures.append(
                            f"z-split did not increase migrated damaged atoms (n8={n8_md} <= n4={n4_md})"
                        )

            comparisons = {}
            mode_failures = list(activity_failures)
            for tag in compare_tags:
                metrics = compare_against_ref(ref, runs[tag])
                comparisons[tag] = metrics
                for key, limit in TOL.items():
                    val = metrics[key]
                    if not math.isfinite(val) or val > limit:
                        mode_failures.append(f"{tag}.{key}={val:.3e} > {limit:.3e}")

            mode_passed = len(mode_failures) == 0
            all_passed = all_passed and mode_passed
            mode_comparisons[mode] = comparisons
            modes_report[mode] = {
                "damage_weighted_volume": dwv_mode,
                "z_high": z_high,
                "drift_vel": drift_vel,
                "passed": mode_passed,
                "failures": mode_failures,
                "notch_severed": ref["setup"]["notch_severed"],
                "initial_broken_bonds": ref_first["broken_bonds"],
                "final_broken_bonds": ref_last["broken_bonds"],
                "dynamic_broken_bonds": dynamic_broken,
                "final_max_damage": ref_last["max_damage"],
                "final_min_wv_ratio": ref_last["min_wv_ratio"],
                "asymmetric_bonds_n1": ref_last["asymmetric_bonds"],
                "runs": {
                    tag: {
                        "ranks": runs[tag]["ranks"],
                        "grid": runs[tag]["grid"],
                        "wall_s": runs[tag]["wall_s"],
                        "n_atoms": runs[tag]["setup"]["n_atoms"],
                        "family_entries": runs[tag]["setup"]["family_entries"],
                        "final_broken_bonds": runs[tag]["samples"][ref_steps[-1]]["broken_bonds"],
                        "final_min_wv_ratio": runs[tag]["samples"][ref_steps[-1]]["min_wv_ratio"],
                        "max_ghost_th_err": runs[tag]["samples"][ref_steps[-1]]["ghost_th_err"],
                        "n_migrated": runs[tag]["samples"][ref_steps[-1]]["n_migrated"],
                        "n_migrated_damaged": runs[tag]["samples"][ref_steps[-1]][
                            "n_migrated_damaged"
                        ],
                    }
                    for tag in decomp_tags
                },
                "comparisons": comparisons,
            }
            status = "PASS" if mode_passed else "FAIL"
            print(f"  => {mode}: {status}")
            if mode_failures:
                for f in mode_failures:
                    print(f"     FAIL: {f}")

    report = {
        "example": EXAMPLE,
        "host": host,
        "arch": arch,
        "passed": all_passed,
        "tolerances": TOL,
        "modes": modes_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.report}")

    if not args.no_plot:
        plot_path = maybe_plot(mode_comparisons, all_passed)
        if plot_path:
            print(f"wrote {plot_path.relative_to(REPO)}")

    if not all_passed:
        raise SystemExit("MPI DAMAGE INVARIANCE GATE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
