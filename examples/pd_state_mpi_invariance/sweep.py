#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for ordinary state-based peridynamics (peri_state).

Runs a 3-D heterogeneous two-material (ntypes = 2) elastic prism (16x16x16 =
4096 points, periodic in x, free surfaces in y and z, nu != 1/4 for both
materials) with uniform rigid-body drift [250, 200, 200] m/s under four MPI
decompositions of the identical domain:
  - n1: 1x1x1 (1 rank, serial reference)
  - n2: 2x1x1 (2 ranks, split across periodic x)
  - n4: 2x2x1 (4 ranks, split across periodic x and asymmetric free-surface y)
  - n8: 2x2x2 (8 ranks, full 3-D split including z across the material interface)

Executes both `weighted_volume = "discrete"` and `weighted_volume = "analytic"`
with `surface_correction = "energy"`, so every forwarded PeriStateAtom column
(`theta`, `weighted_volume`, `surface_dilatation`, `surface_deviatoric`) exhibits
non-trivial spatial variation across MPI rank boundaries, exercises per-type
discrete-bulk surface-correction collective reductions (including ranks with
zero atoms of one material type at t = 0), and exercises multi-axis cross-rank
particle migration.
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
EXAMPLE = "pd_state_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

CASES = [
    ("discrete", "discrete", "energy"),
    ("analytic", "analytic", "energy"),
    ("directional", "discrete", "directional"),
]
MODES = tuple(name for name, _, _ in CASES)

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]

# Floating-point associativity floor gates: the only difference across
# decompositions is floating-point reduction order.
TOL = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "atom_type_mismatch": 0.0,
    "family_entries": 0.0,
    "n_interior_mismatch": 0.0,
    "momentum_drift": 1.0e-12,
    "momentum_delta": 1.0e-12,
    "ke_rel": 1.0e-11,
    "theta_l2_rel": 1.0e-11,
    "force_l2_rel": 1.0e-11,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-11,
    "atom_force_rel": 1.0e-11,
    "atom_theta_rel": 1.0e-11,
    "atom_weighted_volume_rel": 1.0e-12,
    "atom_surface_dilatation_rel": 1.0e-12,
    "atom_surface_deviatoric_rel": 1.0e-12,
    "atom_surface_directional_rel": 1.0e-12,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) ntypes=(\d+) family_entries=(\d+) n_interior=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) wv_mode=(\w+) sc_mode=(\w+) m_min=([-+0-9.eE]+) m_max=([-+0-9.eE]+) "
    r"gdil_min=([-+0-9.eE]+) gdil_max=([-+0-9.eE]+) gdev_min=([-+0-9.eE]+) "
    r"gdev_max=([-+0-9.eE]+) sdir_min=([-+0-9.eE]+) sdir_max=([-+0-9.eE]+) "
    r"dt=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) n_migrated=(\d+) "
    r"ke=([-+0-9.eE]+) px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"theta_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) "
    r"max_disp=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, wv_mode, sc_mode, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r'(?m)^weighted_volume\s*=\s*"[^"]*"\s*$',
        f'weighted_volume = "{wv_mode}"',
        text,
        count=1,
    )
    text, c5 = re.subn(
        r'(?m)^surface_correction\s*=\s*"[^"]*"\s*$',
        f'surface_correction = "{sc_mode}"',
        text,
        count=1,
    )
    text, c6 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    if (c1, c2, c3, c4, c5, c6) != (1, 1, 1, 1, 1, 1):
        raise SystemExit(f"failed to substitute config fields: {(c1, c2, c3, c4, c5, c6)}")
    return text


def parse_output(output):
    m = SETUP_RE.search(output)
    if not m:
        print(output[-4000:])
        raise SystemExit("missing SETUP line in output")
    setup = {
        "ranks": int(m.group(1)),
        "n_atoms": int(m.group(2)),
        "ntypes": int(m.group(3)),
        "family_entries": int(m.group(4)),
        "n_interior": int(m.group(5)),
        "dx": float(m.group(6)),
        "delta": float(m.group(7)),
        "box": [float(m.group(8)), float(m.group(9)), float(m.group(10))],
        "wv_mode": m.group(11),
        "sc_mode": m.group(12),
        "m_min": float(m.group(13)),
        "m_max": float(m.group(14)),
        "gdil_min": float(m.group(15)),
        "gdil_max": float(m.group(16)),
        "gdev_min": float(m.group(17)),
        "gdev_max": float(m.group(18)),
        "sdir_min": float(m.group(19)),
        "sdir_max": float(m.group(20)),
        "dt": float(m.group(21)),
        "steps": int(m.group(22)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "n_migrated": int(sm.group(4)),
            "ke": float(sm.group(5)),
            "p": [float(sm.group(6)), float(sm.group(7)), float(sm.group(8))],
            "theta_l2": float(sm.group(9)),
            "force_l2": float(sm.group(10)),
            "max_disp": float(sm.group(11)),
            "all_finite": sm.group(12) == "true",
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
                    "atom_type": int(row["atom_type"]),
                    "pos": [float(row["x"]), float(row["y"]), float(row["z"])],
                    "vel": [float(row["vx"]), float(row["vy"]), float(row["vz"])],
                    "force": [float(row["fx"]), float(row["fy"]), float(row["fz"])],
                    "theta": float(row["theta"]),
                    "weighted_volume": float(row["weighted_volume"]),
                    "surface_dilatation": float(row["surface_dilatation"]),
                    "surface_deviatoric": float(row["surface_deviatoric"]),
                    "surface_directional": [
                        float(row["sdir_x"]),
                        float(row["sdir_y"]),
                        float(row["sdir_z"]),
                    ],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def min_image_diff_x(a, b, box):
    d = [a[k] - b[k] for k in range(3)]
    if box[0] > 0.0:
        d[0] -= box[0] * round(d[0] / box[0])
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
    metrics["n_interior_mismatch"] = float(
        abs(cur["setup"]["n_interior"] - ref["setup"]["n_interior"])
    )

    ref_tags = set(ref["atoms"].keys())
    cur_tags = set(cur["atoms"].keys())
    metrics["tag_mismatch"] = float(len(ref_tags ^ cur_tags) + cur["duplicate_tags"])

    steps = sorted(ref["samples"].keys())
    if set(cur["samples"].keys()) != set(steps):
        raise SystemExit(f"mismatched sample steps: {sorted(cur['samples'])} vs {steps}")

    p0 = cur["samples"][steps[0]]["p"]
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
        max_p_drift = max(max_p_drift, vec_norm([cs["p"][k] - p0[k] for k in range(3)]))
        max_p_delta = max(max_p_delta, vec_norm([cs["p"][k] - rs["p"][k] for k in range(3)]))
        max_ke_rel = max(max_ke_rel, rel_diff(cs["ke"], rs["ke"]))
        max_theta_rel = max(max_theta_rel, rel_diff(cs["theta_l2"], rs["theta_l2"]))
        max_force_rel = max(max_force_rel, rel_diff(cs["force_l2"], rs["force_l2"]))

    metrics["momentum_drift"] = max_p_drift
    metrics["momentum_delta"] = max_p_delta
    metrics["ke_rel"] = max_ke_rel
    metrics["theta_l2_rel"] = max_theta_rel
    metrics["force_l2_rel"] = max_force_rel

    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())
    max_ref_theta = max(abs(a["theta"]) for a in ref["atoms"].values())
    max_ref_wv = max(abs(a["weighted_volume"]) for a in ref["atoms"].values())
    max_ref_gdil = max(abs(a["surface_dilatation"]) for a in ref["atoms"].values())
    max_ref_gdev = max(abs(a["surface_deviatoric"]) for a in ref["atoms"].values())
    max_ref_sdir = max(vec_norm(a["surface_directional"]) for a in ref["atoms"].values())

    max_pos_abs = 0.0
    max_vel_abs = 0.0
    max_force_abs = 0.0
    max_theta_abs = 0.0
    max_wv_abs = 0.0
    max_gdil_abs = 0.0
    max_gdev_abs = 0.0
    max_sdir_abs = 0.0
    type_mismatch = 0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        if ca["atom_type"] != ra["atom_type"]:
            type_mismatch += 1
        max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff_x(ca["pos"], ra["pos"], box)))
        max_vel_abs = max(max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)]))
        max_force_abs = max(
            max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
        )
        max_theta_abs = max(max_theta_abs, abs(ca["theta"] - ra["theta"]))
        max_wv_abs = max(max_wv_abs, abs(ca["weighted_volume"] - ra["weighted_volume"]))
        max_gdil_abs = max(max_gdil_abs, abs(ca["surface_dilatation"] - ra["surface_dilatation"]))
        max_gdev_abs = max(max_gdev_abs, abs(ca["surface_deviatoric"] - ra["surface_deviatoric"]))
        max_sdir_abs = max(
            max_sdir_abs,
            vec_norm([ca["surface_directional"][k] - ra["surface_directional"][k] for k in range(3)]),
        )

    metrics["atom_type_mismatch"] = float(type_mismatch)
    metrics["atom_pos_abs"] = max_pos_abs
    metrics["atom_vel_rel"] = max_vel_abs / max(max_ref_vel, 1.0e-30)
    metrics["atom_force_rel"] = max_force_abs / max(max_ref_force, 1.0e-30)
    metrics["atom_theta_rel"] = max_theta_abs / max(max_ref_theta, 1.0e-30)
    metrics["atom_weighted_volume_rel"] = max_wv_abs / max(max_ref_wv, 1.0e-30)
    metrics["atom_surface_dilatation_rel"] = max_gdil_abs / max(max_ref_gdil, 1.0e-30)
    metrics["atom_surface_deviatoric_rel"] = max_gdev_abs / max(max_ref_gdev, 1.0e-30)
    metrics["atom_surface_directional_rel"] = max_sdir_abs / max(max_ref_sdir, 1.0e-30)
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
        ("atom_count", "count"),
        ("atom_type_mismatch", "type"),
        ("family_entries", "family"),
        ("n_interior_mismatch", "interior"),
        ("momentum_delta", "mom Δ"),
        ("ke_rel", "KE rel"),
        ("atom_pos_abs", "pos"),
        ("atom_vel_rel", "vel rel"),
        ("atom_force_rel", "force rel"),
        ("atom_theta_rel", "θ rel"),
        ("atom_weighted_volume_rel", "m rel"),
        ("atom_surface_dilatation_rel", "g_dil rel"),
        ("atom_surface_deviatoric_rel", "g_dev rel"),
        ("atom_surface_directional_rel", "c_dir rel"),
    ]
    labels = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    width = 0.25
    floor = 1.0e-18

    fig, axes = plt.subplots(1, len(CASES), figsize=(18.5, 5.2), sharey=True)
    for ax, (mode, wv_mode, sc_mode) in zip(axes, CASES):
        comps = mode_comparisons[mode]
        for idx, (tag, grid_lbl, color) in enumerate(
            [
                ("n2", "2×1×1 vs 1×1×1", "#4c78a8"),
                ("n4", "2×2×1 vs 1×1×1", "#f58518"),
                ("n8", "2×2×2 vs 1×1×1", "#54a24b"),
            ]
        ):
            vals = [max(comps[tag][k], floor) for k, _ in keys]
            offset = (idx - 1.0) * width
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
        ax.set_title(f"{mode} (wv={wv_mode}, sc={sc_mode})")
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.5)

    axes[0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "peri_state 1/2/4/8-rank MPI invariance (2-material 16×16×16 LPS, energy + directional surface corr + migration, 400 steps)",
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
        help="regenerate the plot from an existing JSON report without running MPI",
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

    decompositions = [
        d for d in DECOMPOSITIONS if args.max_ranks is None or d[1] <= args.max_ranks
    ]
    compare_tags = [tag for tag, _, _ in decompositions if tag != "n1"]
    if not compare_tags:
        raise SystemExit("--max-ranks must be at least 2 to compare multi-rank runs against n1")

    with tempfile.TemporaryDirectory(prefix="peri-state-mpi-") as tmp:
        tmp_path = Path(tmp)
        for mode, wv_mode, sc_mode in CASES:
            print(
                f"\n=== peri_state case: {mode} "
                f"(weighted_volume={wv_mode}, surface_correction={sc_mode}, 2-material + migration) ==="
            )
            results = {}
            for tag, ranks, grid in decompositions:
                state_dir = tmp_path / f"{mode}_state_{tag}"
                cfg_path = tmp_path / f"{mode}_config_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, wv_mode, sc_mode, state_dir), encoding="utf-8"
                )

                mpi_cmd = [mpirun]
                if args.oversubscribe:
                    mpi_cmd.append("--oversubscribe")
                mpi_cmd.extend(["-np", str(ranks), str(executable), str(cfg_path)])

                t0 = time.monotonic()
                proc = run_cmd(mpi_cmd)
                wall_s = time.monotonic() - t0
                if proc.returncode != 0:
                    print(proc.stdout[-4000:])
                    print(proc.stderr[-4000:])
                    raise SystemExit(
                        f"{mode}/{tag} ({ranks}-rank) run failed with rc={proc.returncode}"
                    )

                setup, samples = parse_output(proc.stdout + proc.stderr)
                atoms, duplicate_tags = load_atom_states(state_dir, ranks)
                last_step = max(samples.keys())
                n_migrated = samples[last_step]["n_migrated"]
                results[tag] = {
                    "tag": tag,
                    "ranks": ranks,
                    "grid": list(grid),
                    "wall_s": wall_s,
                    "setup": setup,
                    "samples": samples,
                    "atoms": atoms,
                    "duplicate_tags": duplicate_tags,
                    "n_migrated": n_migrated,
                }
                print(
                    f"  ran {mode}/{tag} ({grid[0]}x{grid[1]}x{grid[2]}, {ranks} rank(s)) in {wall_s:.2f}s: "
                    f"n_atoms={setup['n_atoms']} ntypes={setup['ntypes']} "
                    f"family={setup['family_entries']} interior={setup['n_interior']} "
                    f"migrated={n_migrated} "
                    f"m=[{setup['m_min']:.3e},{setup['m_max']:.3e}] "
                    f"g_dil=[{setup['gdil_min']:.4f},{setup['gdil_max']:.4f}] "
                    f"g_dev=[{setup['gdev_min']:.4f},{setup['gdev_max']:.4f}] "
                    f"c_dir=[{setup['sdir_min']:.4f},{setup['sdir_max']:.4f}]"
                )

            ref = results["n1"]
            last_step = max(ref["samples"].keys())
            ref_last = ref["samples"][last_step]

            # Non-triviality assertions: heterogeneous 2-material body must deform,
            # exercise per-type surface-correction factors, and migrate across ranks.
            s = ref["setup"]
            if not (
                s["n_atoms"] == 4096
                and s["ntypes"] >= 2
                and 0 < s["n_interior"] < s["n_atoms"]
                and ref_last["max_disp"] > 1.0e-3
                and ref_last["theta_l2"] > 1.0e-3
                and ref_last["force_l2"] > 0.0
                and ref_last["ke"] > 0.0
            ):
                raise SystemExit(
                    f"{mode} reference did not exercise non-trivial state: {s} {ref_last}"
                )
            if sc_mode == "energy" and not ((s["gdev_max"] - s["gdev_min"]) > 0.05):
                raise SystemExit(
                    f"{mode} energy mode did not exercise varying surface_deviatoric: {s}"
                )
            if mode == "discrete" and not (s["m_max"] > s["m_min"] * 1.2):
                raise SystemExit(f"discrete mode did not exercise varying weighted_volume: {s}")
            if mode == "analytic" and not (s["gdil_max"] > 1.2):
                raise SystemExit(f"analytic mode did not exercise varying surface_dilatation: {s}")
            if sc_mode == "directional" and not (
                s["sdir_max"] > 1.2 and (s["sdir_max"] - s["sdir_min"]) > 0.2
            ):
                raise SystemExit(
                    f"directional mode did not exercise varying surface_directional: {s}"
                )
            for tag in compare_tags:
                if results[tag]["n_migrated"] <= 0:
                    raise SystemExit(
                        f"{mode}/{tag} expected cross-rank migration > 0, got {results[tag]['n_migrated']}"
                    )

            p0_ref = ref["samples"][min(ref["samples"].keys())]["p"]
            ref_p_drift = max(
                vec_norm([smp["p"][k] - p0_ref[k] for k in range(3)])
                for smp in ref["samples"].values()
            )
            mode_passed = ref_p_drift <= TOL["momentum_drift"]
            print(f"\n--- peri_state ({mode}) MPI decomposition invariance ({host}, {arch}) ---")
            print(
                f"  {'PASS' if ref_p_drift <= TOL['momentum_drift'] else 'FAIL'} "
                f"n1 momentum_drift: {ref_p_drift:.3e} <= {TOL['momentum_drift']:.3e}"
            )

            comparisons = {}
            for tag in compare_tags:
                metrics = compare_against_ref(ref, results[tag])
                comparisons[tag] = metrics
                print(
                    f"\n[{mode} {tag} ({results[tag]['grid'][0]}x{results[tag]['grid'][1]}x{results[tag]['grid'][2]}) "
                    f"vs n1 (1x1x1), migrated={results[tag]['n_migrated']}]"
                )
                for key, tol in TOL.items():
                    val = metrics[key]
                    ok = val <= tol
                    mode_passed = mode_passed and ok
                    print(f"  {'PASS' if ok else 'FAIL'} {key:28s}: {val:.3e} (tol {tol:.3e})")

            all_passed = all_passed and mode_passed
            mode_comparisons[mode] = comparisons
            modes_report[mode] = {
                "passed": mode_passed,
                "ref_momentum_drift": ref_p_drift,
                "ref_setup": ref["setup"],
                "ref_final_sample": ref_last,
                "runs": {
                    tag: {
                        "ranks": r["ranks"],
                        "grid": r["grid"],
                        "wall_s": round(r["wall_s"], 4),
                        "n_atoms": r["setup"]["n_atoms"],
                        "ntypes": r["setup"]["ntypes"],
                        "family_entries": r["setup"]["family_entries"],
                        "n_interior": r["setup"]["n_interior"],
                        "n_migrated": r["n_migrated"],
                    }
                    for tag, r in results.items()
                },
                "comparisons": comparisons,
            }

    if not args.no_plot:
        plot_path = maybe_plot(mode_comparisons, all_passed)
        if plot_path:
            print(f"\nwrote {plot_path.relative_to(REPO)}")

    if args.report:
        report = {
            "host": host,
            "arch": arch,
            "passed": all_passed,
            "tolerances": TOL,
            "modes": modes_report,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.report}")

    if not all_passed:
        raise SystemExit("PERI_STATE MPI DECOMPOSITION INVARIANCE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
