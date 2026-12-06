#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for peridynamic heat conduction (peri_thermal).

Verifies two 3-D scenarios against their respective 1x1x1 serial references:

1. `insulated` (16 x 16 x 16 = 4096 points, all 6 faces free/insulated,
   surface_correction = true, spatially varying k and rho*c):
   - n1: 1x1x1 (1 rank, serial reference)
   - n2: 2x1x1 (2 ranks, split across x)
   - n4: 2x2x1 (4 ranks, split across x and y)
   - n8: 2x2x2 (8 ranks, split across x, y, and z)
   Checks exact discrete thermal energy conservation, rank-reduced transient
   trajectories, and full per-atom final state matched by global tag.

2. `fixed_layer_periodic_zsplit` (16 x 16 x 16 = 4096 points, periodic y and z,
   free x with two FixedLayer Dirichlet collars at x <= 0.003 m [450 K] and
   x >= 0.013 m [250 K], surface_correction = true):
   - n1: 1x1x1 (1 rank, serial reference)
   - n2z: 1x1x2 (2 ranks, split across z — splits both FixedLayers across ranks)
   - n4xz: 2x1x2 (4 ranks, split across x and z — splits FixedLayers and periodic z)
   - n8: 2x2x2 (8 ranks, split across x, y, and z — splits both FixedLayers across
     4 ranks each and exercises periodic ghost indexing across both y and z)
   Checks exact FixedLayer clamping on all ranks, periodic minimum-image bond
   wrapping and ThermalTagIndex periodic ghost indexing across rank boundaries,
   and full per-atom final state agreement.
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
EXAMPLE = "pd_thermal_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

INSULATED_DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]

PERIODIC_ZSPLIT_DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2z", 2, (1, 1, 2)),
    ("n4xz", 4, (2, 1, 2)),
    ("n8", 8, (2, 2, 2)),
]

PERIODIC_ZSPLIT_BASE_CONFIG = """\
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.016
y_low = 0.0
y_high = 0.016
z_low = 0.0
z_high = 0.016
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
check = true
sort_every = 0

[dev_soil_peri]
# Slightly above 3*dx so the r = 3*dx lattice shell does not sit on the exact
# floating-point r^2 <= delta^2 knife-edge under periodic minimum-image wrapping.
horizon = 0.003001

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.0, 0.0, 0.0]
max = [0.016, 0.016, 0.016]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 50.0
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.003
depth = 0.003
value = 450.0

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = 0.013
depth = 0.003
value = 250.0

[thermal_mpi_invariance]
sample_every = 20
state_dir = ""

[output]
dir = "examples/pd_thermal_mpi_invariance"

[run]
steps = 200
dt = 2.0e-3
thermo = 200
"""

# Floating-point associativity floor gates: the only difference across
# decompositions is floating-point reduction order.
TOL_INSULATED = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "energy_drift_rel": 1.0e-12,
    "energy_delta_rel": 1.0e-12,
    "t_min_abs": 1.0e-11,
    "t_max_abs": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_temp_abs": 1.0e-11,
    "atom_temp_rel": 1.0e-12,
    "atom_cond_abs": 1.0e-14,
    "atom_heat_rate_rel": 1.0e-11,
    "atom_surf_corr_abs": 1.0e-13,
}

TOL_FIXED_PERIODIC = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "fixed_layer_clamp_abs": 1.0e-14,
    "t_min_abs": 1.0e-11,
    "t_max_abs": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_temp_abs": 1.0e-11,
    "atom_temp_rel": 1.0e-12,
    "atom_cond_abs": 1.0e-14,
    "atom_heat_rate_rel": 1.0e-11,
    "atom_surf_corr_abs": 1.0e-13,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) dt=([-+0-9.eE]+) dt_max=([-+0-9.eE]+) steps=(\d+) "
    r"energy0=([-+0-9.eE]+) t_eq=([-+0-9.eE]+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) energy=([-+0-9.eE]+) "
    r"rel_energy_drift=([-+0-9.eE]+) t_min=([-+0-9.eE]+) t_max=([-+0-9.eE]+) "
    r"t_rms=([-+0-9.eE]+) heat_rate_l2=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    if (c1, c2, c3, c4) != (1, 1, 1, 1):
        raise SystemExit(f"failed to substitute config fields: {(c1, c2, c3, c4)}")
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
        "dx": float(m.group(4)),
        "delta": float(m.group(5)),
        "box": [float(m.group(6)), float(m.group(7)), float(m.group(8))],
        "dt": float(m.group(9)),
        "dt_max": float(m.group(10)),
        "steps": int(m.group(11)),
        "energy0": float(m.group(12)),
        "t_eq": float(m.group(13)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "energy": float(sm.group(4)),
            "rel_energy_drift": float(sm.group(5)),
            "t_min": float(sm.group(6)),
            "t_max": float(sm.group(7)),
            "t_rms": float(sm.group(8)),
            "heat_rate_l2": float(sm.group(9)),
            "all_finite": sm.group(10) == "true",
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
                    "rank": r,
                    "ref_pos": [float(row["rx"]), float(row["ry"]), float(row["rz"])],
                    "temp": float(row["temp"]),
                    "cond": float(row["cond"]),
                    "heat_cap": float(row["heat_cap"]),
                    "heat_rate": float(row["heat_rate"]),
                    "surf_corr": [float(row["sc_x"]), float(row["sc_y"]), float(row["sc_z"])],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def rel_diff(a, b):
    denom = max(abs(a), abs(b), 1.0e-30)
    return abs(a - b) / denom


def fixed_layer_clamp_error(atoms):
    max_err = 0.0
    n_clamped = 0
    clamped_ranks = set()
    for a in atoms.values():
        x = a["ref_pos"][0]
        if 0.0 <= x <= 0.003:
            max_err = max(max_err, abs(a["temp"] - 450.0))
            n_clamped += 1
            clamped_ranks.add(a["rank"])
        elif 0.013 <= x <= 0.016:
            max_err = max(max_err, abs(a["temp"] - 250.0))
            n_clamped += 1
            clamped_ranks.add(a["rank"])
    return max_err, n_clamped, len(clamped_ranks)


def compare_against_ref(ref, cur, *, check_energy, check_fixed_layers):
    metrics = {}

    metrics["atom_count"] = abs(cur["setup"]["n_atoms"] - ref["setup"]["n_atoms"])
    metrics["family_entries"] = abs(cur["setup"]["family_entries"] - ref["setup"]["family_entries"])

    ref_tags = set(ref["atoms"].keys())
    cur_tags = set(cur["atoms"].keys())
    metrics["tag_mismatch"] = len(ref_tags ^ cur_tags) + cur["duplicate_tags"]

    steps = sorted(ref["samples"].keys())
    if set(cur["samples"].keys()) != set(steps):
        raise SystemExit(f"mismatched sample steps: {sorted(cur['samples'])} vs {steps}")

    max_energy_drift = 0.0
    max_energy_delta = 0.0
    max_t_min_abs = 0.0
    max_t_max_abs = 0.0
    max_t_rms_rel = 0.0
    max_q_l2_rel = 0.0

    for step in steps:
        rs = ref["samples"][step]
        cs = cur["samples"][step]
        if not cs["all_finite"]:
            raise SystemExit(f"non-finite values detected at step {step} on {cur['tag']}")
        max_energy_drift = max(max_energy_drift, cs["rel_energy_drift"])
        max_energy_delta = max(max_energy_delta, rel_diff(cs["energy"], rs["energy"]))
        max_t_min_abs = max(max_t_min_abs, abs(cs["t_min"] - rs["t_min"]))
        max_t_max_abs = max(max_t_max_abs, abs(cs["t_max"] - rs["t_max"]))
        max_t_rms_rel = max(max_t_rms_rel, rel_diff(cs["t_rms"], rs["t_rms"]))
        max_q_l2_rel = max(max_q_l2_rel, rel_diff(cs["heat_rate_l2"], rs["heat_rate_l2"]))

    if check_energy:
        metrics["energy_drift_rel"] = max_energy_drift
        metrics["energy_delta_rel"] = max_energy_delta
    if check_fixed_layers:
        clamp_err, n_clamped, clamped_ranks = fixed_layer_clamp_error(cur["atoms"])
        if n_clamped == 0:
            raise SystemExit("no atoms fell inside FixedLayer collars")
        if clamped_ranks != cur["ranks"]:
            raise SystemExit(
                f"expected FixedLayer collars to span all {cur['ranks']} ranks, got {clamped_ranks}"
            )
        metrics["fixed_layer_clamp_abs"] = clamp_err

    metrics["t_min_abs"] = max_t_min_abs
    metrics["t_max_abs"] = max_t_max_abs
    metrics["t_rms_rel"] = max_t_rms_rel
    metrics["heat_rate_l2_rel"] = max_q_l2_rel

    # Per-atom final-step comparison matched by global tag.
    max_ref_temp = max(abs(a["temp"]) for a in ref["atoms"].values())
    max_ref_q = max(abs(a["heat_rate"]) for a in ref["atoms"].values())

    max_ref_pos_abs = 0.0
    max_temp_abs = 0.0
    max_cond_abs = 0.0
    max_q_abs = 0.0
    max_sc_abs = 0.0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        max_ref_pos_abs = max(
            max_ref_pos_abs, vec_norm([ca["ref_pos"][k] - ra["ref_pos"][k] for k in range(3)])
        )
        max_temp_abs = max(max_temp_abs, abs(ca["temp"] - ra["temp"]))
        max_cond_abs = max(max_cond_abs, abs(ca["cond"] - ra["cond"]))
        max_q_abs = max(max_q_abs, abs(ca["heat_rate"] - ra["heat_rate"]))
        max_sc_abs = max(
            max_sc_abs, vec_norm([ca["surf_corr"][k] - ra["surf_corr"][k] for k in range(3)])
        )

    metrics["atom_ref_pos_abs"] = max_ref_pos_abs
    metrics["atom_temp_abs"] = max_temp_abs
    metrics["atom_temp_rel"] = max_temp_abs / max(max_ref_temp, 1.0e-30)
    metrics["atom_cond_abs"] = max_cond_abs
    metrics["atom_heat_rate_rel"] = max_q_abs / max(max_ref_q, 1.0e-30)
    metrics["atom_surf_corr_abs"] = max_sc_abs
    return metrics


def maybe_plot(insulated_cmp, periodic_cmp, passed):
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
        ("family_entries", "family"),
        ("t_min_abs", "T_min Δ"),
        ("t_max_abs", "T_max Δ"),
        ("t_rms_rel", "T_rms rel"),
        ("heat_rate_l2_rel", "q_dot L2"),
        ("atom_temp_abs", "atom T"),
        ("atom_cond_abs", "atom k"),
        ("atom_heat_rate_rel", "atom q_dot"),
        ("atom_surf_corr_abs", "surf_corr"),
    ]
    labels = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    width = 0.13
    floor = 1.0e-18

    series = [
        ("insulated 2×1×1", insulated_cmp["n2"], "#4c78a8"),
        ("insulated 2×2×1", insulated_cmp["n4"], "#f58518"),
        ("insulated 2×2×2", insulated_cmp["n8"], "#72b7b2"),
        ("FixedLayer+PBC 1×1×2", periodic_cmp["n2z"], "#54a24b"),
        ("FixedLayer+PBC 2×1×2", periodic_cmp["n4xz"], "#b279a2"),
        ("FixedLayer+PBC 2×2×2", periodic_cmp["n8"], "#e45756"),
    ]

    fig, ax = plt.subplots(figsize=(13.2, 5.0))
    for idx, (lbl, cmp_dict, color) in enumerate(series):
        vals = [max(cmp_dict[k], floor) for k, _ in keys]
        offset = (idx - 2.5) * width
        ax.bar(x + offset, vals, width, label=lbl, color=color, alpha=0.9)

    tols = [max(TOL_INSULATED[k], floor) for k, _ in keys]
    ax.plot(
        x,
        tols,
        "o--",
        color="#222222",
        linewidth=1.4,
        markersize=5,
        label="pass gate (exact = 0 plotted at 1e-18)",
    )
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.5, 1.0e-9)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("max discrepancy vs 1×1×1 reference")
    ax.set_title(
        "peri_thermal 1/2/4/8-rank MPI decomposition invariance (insulated + FixedLayer/periodic z-splits)"
    )
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.0, ncol=3)
    ax.text(
        0.99,
        0.95,
        "PASS" if passed else "FAIL",
        transform=ax.transAxes,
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


def run_scenario(
    name,
    base_text,
    decompositions,
    mpirun,
    executable,
    tmp_path,
):
    results = {}
    print(f"\n=== Scenario: {name} ===")
    for tag, ranks, grid in decompositions:
        state_dir = tmp_path / f"{name}_state_{tag}"
        cfg_path = tmp_path / f"{name}_config_{tag}.toml"
        cfg_path.write_text(make_config(base_text, grid, state_dir), encoding="utf-8")

        t0 = time.monotonic()
        proc = run_cmd([mpirun, "-np", str(ranks), str(executable), str(cfg_path)])
        wall_s = time.monotonic() - t0
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            print(proc.stderr[-4000:])
            raise SystemExit(f"{name}/{tag} ({ranks}-rank) run failed with rc={proc.returncode}")

        setup, samples = parse_output(proc.stdout + proc.stderr)
        atoms, duplicate_tags = load_atom_states(state_dir, ranks)
        results[tag] = {
            "tag": tag,
            "ranks": ranks,
            "grid": list(grid),
            "wall_s": wall_s,
            "setup": setup,
            "samples": samples,
            "atoms": atoms,
            "duplicate_tags": duplicate_tags,
        }
        print(
            f"  ran {tag} ({grid[0]}x{grid[1]}x{grid[2]}, {ranks} rank(s)) in {wall_s:.2f}s: "
            f"n_atoms={setup['n_atoms']} family_entries={setup['family_entries']} "
            f"dt/dt_max={setup['dt']/setup['dt_max']:.3f}"
        )
    return results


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
    args = parser.parse_args()

    if args.plot_only:
        data = json.loads(args.report.read_text(encoding="utf-8"))
        plot_path = maybe_plot(
            data["comparisons"],
            data["fixed_layer_periodic_zsplit"]["comparisons"],
            bool(data["passed"]),
        )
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

    with tempfile.TemporaryDirectory(prefix="peri-thermal-mpi-") as tmp:
        tmp_path = Path(tmp)
        insulated_res = run_scenario(
            "insulated",
            base_text,
            INSULATED_DECOMPOSITIONS,
            mpirun,
            executable,
            tmp_path,
        )
        periodic_res = run_scenario(
            "fixed_layer_periodic_zsplit",
            PERIODIC_ZSPLIT_BASE_CONFIG,
            PERIODIC_ZSPLIT_DECOMPOSITIONS,
            mpirun,
            executable,
            tmp_path,
        )

    # --- Evaluate Scenario 1: insulated ---
    ref = insulated_res["n1"]
    first_step = min(ref["samples"].keys())
    last_step = max(ref["samples"].keys())
    ref_first = ref["samples"][first_step]
    ref_last = ref["samples"][last_step]

    spread_first = ref_first["t_max"] - ref_first["t_min"]
    spread_last = ref_last["t_max"] - ref_last["t_min"]
    max_sc = max(max(a["surf_corr"]) for a in ref["atoms"].values())

    if not (
        ref["setup"]["n_atoms"] == 4096
        and ref["setup"]["dt"] < ref["setup"]["dt_max"]
        and spread_last < 0.8 * spread_first
        and ref_last["heat_rate_l2"] > 0.0
        and max_sc > 1.2
    ):
        raise SystemExit(
            f"insulated reference run did not exercise non-trivial thermal diffusion: "
            f"spread {spread_first:.3f} -> {spread_last:.3f}, max_sc={max_sc:.3f}, {ref_last}"
        )

    ref_energy_drift = max(s["rel_energy_drift"] for s in ref["samples"].values())
    insulated_cmp = {}
    all_passed = ref_energy_drift <= TOL_INSULATED["energy_drift_rel"]

    print(f"\n--- peri_thermal MPI decomposition invariance ({host}, {arch}) ---")
    print(
        f"  {'PASS' if ref_energy_drift <= TOL_INSULATED['energy_drift_rel'] else 'FAIL'} "
        f"insulated/n1 energy_drift_rel: {ref_energy_drift:.3e} <= {TOL_INSULATED['energy_drift_rel']:.3e}"
    )

    for tag in ("n2", "n4", "n8"):
        metrics = compare_against_ref(
            ref, insulated_res[tag], check_energy=True, check_fixed_layers=False
        )
        insulated_cmp[tag] = metrics
        g = insulated_res[tag]["grid"]
        print(f"\n[insulated {tag} ({g[0]}x{g[1]}x{g[2]}) vs n1 (1x1x1)]")
        for key, tol in TOL_INSULATED.items():
            val = metrics[key]
            ok = val <= tol
            all_passed = all_passed and ok
            print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

    # --- Evaluate Scenario 2: FixedLayer + periodic y/z + z-split ---
    pref = periodic_res["n1"]
    p_first = pref["samples"][min(pref["samples"].keys())]
    p_last = pref["samples"][max(pref["samples"].keys())]
    p_clamp_err, p_n_clamped, _ = fixed_layer_clamp_error(pref["atoms"])
    p_max_sc = max(max(a["surf_corr"]) for a in pref["atoms"].values())

    if not (
        pref["setup"]["n_atoms"] == 4096
        and pref["setup"]["dt"] < pref["setup"]["dt_max"]
        and p_n_clamped > 0
        and p_last["heat_rate_l2"] > 0.0
        and p_max_sc > 1.2
    ):
        raise SystemExit(
            f"fixed_layer_periodic_zsplit reference run did not exercise non-trivial physics: "
            f"n_clamped={p_n_clamped}, max_sc={p_max_sc:.3f}, {p_last}"
        )

    all_passed = all_passed and (p_clamp_err <= TOL_FIXED_PERIODIC["fixed_layer_clamp_abs"])
    print(
        f"\n  {'PASS' if p_clamp_err <= TOL_FIXED_PERIODIC['fixed_layer_clamp_abs'] else 'FAIL'} "
        f"fixed_layer_periodic_zsplit/n1 fixed_layer_clamp_abs: {p_clamp_err:.3e} "
        f"(n_clamped={p_n_clamped})"
    )

    periodic_cmp = {}
    for tag in ("n2z", "n4xz", "n8"):
        metrics = compare_against_ref(
            pref, periodic_res[tag], check_energy=False, check_fixed_layers=True
        )
        periodic_cmp[tag] = metrics
        g = periodic_res[tag]["grid"]
        print(f"\n[fixed_layer_periodic_zsplit {tag} ({g[0]}x{g[1]}x{g[2]}) vs n1 (1x1x1)]")
        for key, tol in TOL_FIXED_PERIODIC.items():
            val = metrics[key]
            ok = val <= tol
            all_passed = all_passed and ok
            print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

    plot_path = maybe_plot(insulated_cmp, periodic_cmp, all_passed)
    if plot_path:
        print(f"\nwrote {plot_path.relative_to(REPO)}")

    if args.report:
        report = {
            "host": host,
            "arch": arch,
            "passed": all_passed,
            "tolerances": TOL_INSULATED,
            "ref_energy_drift_rel": ref_energy_drift,
            "ref_spread_first": spread_first,
            "ref_spread_last": spread_last,
            "ref_max_surf_corr": max_sc,
            "ref_setup": ref["setup"],
            "ref_final_sample": ref_last,
            "runs": {
                tag: {
                    "ranks": r["ranks"],
                    "grid": r["grid"],
                    "wall_s": round(r["wall_s"], 4),
                    "n_atoms": r["setup"]["n_atoms"],
                    "family_entries": r["setup"]["family_entries"],
                }
                for tag, r in insulated_res.items()
            },
            "comparisons": insulated_cmp,
            "fixed_layer_periodic_zsplit": {
                "tolerances": TOL_FIXED_PERIODIC,
                "ref_fixed_layer_clamp_abs": p_clamp_err,
                "ref_n_clamped": p_n_clamped,
                "ref_max_surf_corr": p_max_sc,
                "ref_setup": pref["setup"],
                "ref_first_sample": p_first,
                "ref_final_sample": p_last,
                "runs": {
                    tag: {
                        "ranks": r["ranks"],
                        "grid": r["grid"],
                        "wall_s": round(r["wall_s"], 4),
                        "n_atoms": r["setup"]["n_atoms"],
                        "family_entries": r["setup"]["family_entries"],
                    }
                    for tag, r in periodic_res.items()
                },
                "comparisons": periodic_cmp,
            },
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.report}")

    if not all_passed:
        raise SystemExit("PERI_THERMAL MPI DECOMPOSITION INVARIANCE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
