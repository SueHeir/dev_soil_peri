#!/usr/bin/env python3
"""1/2/4-rank MPI decomposition invariance gate for coupled state-based
thermo-mechanics (peri_thermal + peri_state via ThermoMechDefaultPlugins).

Runs the same 3-D thermoelastic prism (16 x 16 x 10 = 2560 points, periodic x,
free y/z faces, dynamic k(T), EigenstrainHook, thermal & state surface
correction) under three MPI decompositions:
  - n1: 1x1x1 (1 rank, serial reference)
  - n2: 2x1x1 (2 ranks, split across x)
  - n4: 2x2x1 (4 ranks, split across x and y)

Verifies cross-rank halo forwarding of all five #[forward] PeriThermalAtom
fields (temperature, conductivity, surface_correction, eigenstrain,
inelastic_theta), PeriStateAtom fields, virial Cauchy stress, discrete thermal
energy conservation, and global linear momentum conservation.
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
EXAMPLE = "pd_thermomech_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

SC_MODES = ("energy", "directional")

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
]

# Floating-point associativity floor gates: the only difference across
# decompositions is floating-point reduction order.
TOL = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "energy_drift_rel": 1.0e-12,
    "energy_delta_rel": 1.0e-12,
    "momentum_drift": 1.0e-12,
    "ke_rel": 1.0e-11,
    "theta_l2_rel": 1.0e-11,
    "inel_theta_l2_rel": 1.0e-12,
    "force_l2_rel": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-11,
    "atom_force_rel": 1.0e-11,
    "atom_theta_rel": 1.0e-11,
    "atom_temp_abs": 1.0e-11,
    "atom_cond_abs": 1.0e-11,
    "atom_heat_rate_rel": 1.0e-11,
    "atom_surf_corr_abs": 1.0e-13,
    "atom_eigenstrain_abs": 1.0e-14,
    "atom_inel_theta_rel": 1.0e-12,
    "atom_surface_directional_rel": 1.0e-12,
    "atom_virial_stress_rel": 1.0e-11,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) dt=([-+0-9.eE]+) dt_max=([-+0-9.eE]+) steps=(\d+) "
    r"energy0=([-+0-9.eE]+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) energy=([-+0-9.eE]+) "
    r"rel_energy_drift=([-+0-9.eE]+) ke=([-+0-9.eE]+) "
    r"px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"theta_l2=([-+0-9.eE]+) inel_theta_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) "
    r"max_disp=([-+0-9.eE]+) t_min=([-+0-9.eE]+) t_max=([-+0-9.eE]+) "
    r"t_rms=([-+0-9.eE]+) heat_rate_l2=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, sc_mode, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r'(?m)^surface_correction\s*=\s*"[^"]*"\s*$',
        f'surface_correction = "{sc_mode}"',
        text,
        count=1,
    )
    text, c5 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    if (c1, c2, c3, c4, c5) != (1, 1, 1, 1, 1):
        raise SystemExit(f"failed to substitute config fields: {(c1, c2, c3, c4, c5)}")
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
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "energy": float(sm.group(4)),
            "rel_energy_drift": float(sm.group(5)),
            "ke": float(sm.group(6)),
            "p": [float(sm.group(7)), float(sm.group(8)), float(sm.group(9))],
            "theta_l2": float(sm.group(10)),
            "inel_theta_l2": float(sm.group(11)),
            "force_l2": float(sm.group(12)),
            "max_disp": float(sm.group(13)),
            "t_min": float(sm.group(14)),
            "t_max": float(sm.group(15)),
            "t_rms": float(sm.group(16)),
            "heat_rate_l2": float(sm.group(17)),
            "all_finite": sm.group(18) == "true",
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
                    "temp": float(row["temp"]),
                    "cond": float(row["cond"]),
                    "heat_rate": float(row["heat_rate"]),
                    "surf_corr": [float(row["sc_x"]), float(row["sc_y"]), float(row["sc_z"])],
                    "eigenstrain": float(row["eigenstrain"]),
                    "inelastic_theta": float(row["inelastic_theta"]),
                    "stress": [
                        float(row["sig_xx"]),
                        float(row["sig_yy"]),
                        float(row["sig_zz"]),
                        float(row["sig_yz"]),
                        float(row["sig_xz"]),
                        float(row["sig_xy"]),
                    ],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def rel_diff(a, b):
    denom = max(abs(a), abs(b), 1.0e-30)
    return abs(a - b) / denom


def min_image_pos_diff(a, b, lx):
    dx = a[0] - b[0]
    dx -= lx * round(dx / lx)
    return vec_norm([dx, a[1] - b[1], a[2] - b[2]])


def compare_against_ref(ref, cur):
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
    max_mom_drift = 0.0
    max_ke_rel = 0.0
    max_theta_l2_rel = 0.0
    max_inel_theta_l2_rel = 0.0
    max_force_l2_rel = 0.0
    max_t_rms_rel = 0.0
    max_q_l2_rel = 0.0

    max_ref_ke = max(abs(ref["samples"][s]["ke"]) for s in steps)
    max_ref_theta_l2 = max(abs(ref["samples"][s]["theta_l2"]) for s in steps)
    max_ref_inel_l2 = max(abs(ref["samples"][s]["inel_theta_l2"]) for s in steps)
    max_ref_force_l2 = max(abs(ref["samples"][s]["force_l2"]) for s in steps)
    max_ref_t_rms = max(abs(ref["samples"][s]["t_rms"]) for s in steps)
    max_ref_q_l2 = max(abs(ref["samples"][s]["heat_rate_l2"]) for s in steps)

    for step in steps:
        rs = ref["samples"][step]
        cs = cur["samples"][step]
        if not cs["all_finite"]:
            raise SystemExit(f"non-finite values detected at step {step} on {cur['tag']}")
        max_energy_drift = max(max_energy_drift, cs["rel_energy_drift"])
        max_energy_delta = max(max_energy_delta, rel_diff(cs["energy"], rs["energy"]))
        max_mom_drift = max(max_mom_drift, vec_norm(cs["p"]))
        max_ke_rel = max(max_ke_rel, abs(cs["ke"] - rs["ke"]) / max(max_ref_ke, 1.0e-30))
        max_theta_l2_rel = max(
            max_theta_l2_rel,
            abs(cs["theta_l2"] - rs["theta_l2"]) / max(max_ref_theta_l2, 1.0e-30),
        )
        max_inel_theta_l2_rel = max(
            max_inel_theta_l2_rel,
            abs(cs["inel_theta_l2"] - rs["inel_theta_l2"]) / max(max_ref_inel_l2, 1.0e-30),
        )
        max_force_l2_rel = max(
            max_force_l2_rel,
            abs(cs["force_l2"] - rs["force_l2"]) / max(max_ref_force_l2, 1.0e-30),
        )
        max_t_rms_rel = max(
            max_t_rms_rel,
            abs(cs["t_rms"] - rs["t_rms"]) / max(max_ref_t_rms, 1.0e-30),
        )
        max_q_l2_rel = max(
            max_q_l2_rel,
            abs(cs["heat_rate_l2"] - rs["heat_rate_l2"]) / max(max_ref_q_l2, 1.0e-30),
        )

    metrics["energy_drift_rel"] = max_energy_drift
    metrics["energy_delta_rel"] = max_energy_delta
    metrics["momentum_drift"] = max_mom_drift
    metrics["ke_rel"] = max_ke_rel
    metrics["theta_l2_rel"] = max_theta_l2_rel
    metrics["inel_theta_l2_rel"] = max_inel_theta_l2_rel
    metrics["force_l2_rel"] = max_force_l2_rel
    metrics["t_rms_rel"] = max_t_rms_rel
    metrics["heat_rate_l2_rel"] = max_q_l2_rel

    lx = ref["setup"]["box"][0]
    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())
    max_ref_theta = max(abs(a["theta"]) for a in ref["atoms"].values())
    max_ref_q = max(abs(a["heat_rate"]) for a in ref["atoms"].values())
    max_ref_inel = max(abs(a["inelastic_theta"]) for a in ref["atoms"].values())
    max_ref_sdir = max(vec_norm(a["surface_directional"]) for a in ref["atoms"].values())
    max_ref_stress = max(vec_norm(a["stress"]) for a in ref["atoms"].values())

    max_pos = 0.0
    max_vel = 0.0
    max_force = 0.0
    max_theta = 0.0
    max_temp = 0.0
    max_cond = 0.0
    max_q = 0.0
    max_sc = 0.0
    max_eig = 0.0
    max_inel = 0.0
    max_sdir = 0.0
    max_stress = 0.0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        max_pos = max(max_pos, min_image_pos_diff(ca["pos"], ra["pos"], lx))
        max_vel = max(max_vel, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)]))
        max_force = max(max_force, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)]))
        max_theta = max(max_theta, abs(ca["theta"] - ra["theta"]))
        max_temp = max(max_temp, abs(ca["temp"] - ra["temp"]))
        max_cond = max(max_cond, abs(ca["cond"] - ra["cond"]))
        max_q = max(max_q, abs(ca["heat_rate"] - ra["heat_rate"]))
        max_sc = max(max_sc, vec_norm([ca["surf_corr"][k] - ra["surf_corr"][k] for k in range(3)]))
        max_eig = max(max_eig, abs(ca["eigenstrain"] - ra["eigenstrain"]))
        max_inel = max(max_inel, abs(ca["inelastic_theta"] - ra["inelastic_theta"]))
        max_sdir = max(
            max_sdir,
            vec_norm([ca["surface_directional"][k] - ra["surface_directional"][k] for k in range(3)]),
        )
        max_stress = max(
            max_stress, vec_norm([ca["stress"][k] - ra["stress"][k] for k in range(6)])
        )

    metrics["atom_pos_abs"] = max_pos
    metrics["atom_vel_rel"] = max_vel / max(max_ref_vel, 1.0e-30)
    metrics["atom_force_rel"] = max_force / max(max_ref_force, 1.0e-30)
    metrics["atom_theta_rel"] = max_theta / max(max_ref_theta, 1.0e-30)
    metrics["atom_temp_abs"] = max_temp
    metrics["atom_cond_abs"] = max_cond
    metrics["atom_heat_rate_rel"] = max_q / max(max_ref_q, 1.0e-30)
    metrics["atom_surf_corr_abs"] = max_sc
    metrics["atom_eigenstrain_abs"] = max_eig
    metrics["atom_inel_theta_rel"] = max_inel / max(max_ref_inel, 1.0e-30)
    metrics["atom_surface_directional_rel"] = max_sdir / max(max_ref_sdir, 1.0e-30)
    metrics["atom_virial_stress_rel"] = max_stress / max(max_ref_stress, 1.0e-30)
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
        ("energy_drift_rel", "E drift"),
        ("momentum_drift", "|P| drift"),
        ("atom_pos_abs", "pos"),
        ("atom_vel_rel", "vel rel"),
        ("atom_force_rel", "force rel"),
        ("atom_theta_rel", "theta rel"),
        ("atom_temp_abs", "temp"),
        ("atom_cond_abs", "cond"),
        ("atom_surf_corr_abs", "th_sc"),
        ("atom_eigenstrain_abs", "eigenstrain"),
        ("atom_inel_theta_rel", "inel_theta"),
        ("atom_surface_directional_rel", "c_dir rel"),
        ("atom_virial_stress_rel", "virial sig"),
    ]
    labels = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    width = 0.36
    floor = 1.0e-18

    fig, axes = plt.subplots(1, len(SC_MODES), figsize=(15.5, 5.0), sharey=True)
    for ax, sc_mode in zip(axes, SC_MODES):
        comparisons = mode_comparisons[sc_mode]
        for idx, (tag, grid_lbl, color) in enumerate(
            [("n2", "2×1×1 vs 1×1×1", "#4c78a8"), ("n4", "2×2×1 vs 1×1×1", "#f58518")]
        ):
            vals = [max(comparisons[tag][k], floor) for k, _ in keys]
            offset = (idx - 0.5) * width
            ax.bar(x + offset, vals, width, label=grid_lbl, color=color, alpha=0.9)

        tols = [max(TOL[k], floor) for k, _ in keys]
        ax.plot(
            x,
            tols,
            "o--",
            color="#d62728",
            linewidth=1.4,
            markersize=4.5,
            label="pass gate (exact = 0 plotted at 1e-18)",
        )
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.5, 1.0e-9)
        ax.set_xticks(x, labels, rotation=28, ha="right")
        ax.set_title(f'surface_correction = "{sc_mode}"')
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8.0)

    axes[0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "Coupled thermo-mechanics (peri_thermal + peri_state) 1/2/4-rank MPI invariance (300 steps)",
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
        mode_comps = {m: data["modes"][m]["comparisons"] for m in SC_MODES}
        plot_path = maybe_plot(mode_comps, bool(data["passed"]))
        if not plot_path:
            raise SystemExit("matplotlib/numpy required for --plot-only")
        print(f"wrote {plot_path.relative_to(REPO)}")
        return

    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    if not mpirun:
        raise SystemExit("mpirun/mpiexec is required for the 1/2/4-rank MPI gate")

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

    with tempfile.TemporaryDirectory(prefix="peri-thermomech-mpi-") as tmp:
        tmp_path = Path(tmp)
        for sc_mode in SC_MODES:
            print(f'\n=== pd_thermomech_mpi_invariance: surface_correction = "{sc_mode}" ===')
            results = {}
            for tag, ranks, grid in decompositions:
                state_dir = tmp_path / f"{sc_mode}_state_{tag}"
                cfg_path = tmp_path / f"{sc_mode}_config_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, sc_mode, state_dir), encoding="utf-8"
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
                        f"{sc_mode}/{tag} ({ranks}-rank) run failed with rc={proc.returncode}"
                    )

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
                    f"  ran {sc_mode}/{tag} ({grid[0]}x{grid[1]}x{grid[2]}, {ranks} rank(s)) in {wall_s:.2f}s: "
                    f"n_atoms={setup['n_atoms']} family_entries={setup['family_entries']} "
                    f"dt/dt_max={setup['dt']/setup['dt_max']:.3f}"
                )

            ref = results["n1"]
            first_step = min(ref["samples"].keys())
            last_step = max(ref["samples"].keys())
            ref_first = ref["samples"][first_step]
            ref_last = ref["samples"][last_step]

            spread_first = ref_first["t_max"] - ref_first["t_min"]
            spread_last = ref_last["t_max"] - ref_last["t_min"]
            max_sc = max(max(a["surf_corr"]) for a in ref["atoms"].values())
            max_sdir = max(max(a["surface_directional"]) for a in ref["atoms"].values())
            min_sdir = min(min(a["surface_directional"]) for a in ref["atoms"].values())
            max_eig = max(abs(a["eigenstrain"]) for a in ref["atoms"].values())
            max_inel = max(abs(a["inelastic_theta"]) for a in ref["atoms"].values())
            max_stress = max(vec_norm(a["stress"]) for a in ref["atoms"].values())

            # Non-triviality check: thermal diffusion, mechanical waves, eigenstrain,
            # surface correction, and virial stress are all actively exercised.
            if not (
                ref["setup"]["n_atoms"] == 2560
                and ref["setup"]["dt"] < ref["setup"]["dt_max"]
                and spread_last < spread_first
                and ref_last["ke"] > 0.0
                and ref_last["force_l2"] > 0.0
                and ref_last["inel_theta_l2"] > 0.0
                and max_sc > 1.2
                and max_eig > 1.0e-5
                and max_inel > 1.0e-5
                and max_stress > 1.0e3
            ):
                raise SystemExit(
                    f"{sc_mode} reference run did not exercise non-trivial coupled thermo-mechanics: "
                    f"spread {spread_first:.3f} -> {spread_last:.3f}, max_sc={max_sc:.3f}, "
                    f"max_eig={max_eig:.3e}, max_inel={max_inel:.3e}, max_stress={max_stress:.3e}, "
                    f"{ref_last}"
                )
            if sc_mode == "directional" and not (max_sdir > 1.2 and (max_sdir - min_sdir) > 0.2):
                raise SystemExit(
                    f"directional mode did not exercise varying surface_directional: "
                    f"[{min_sdir:.4f}, {max_sdir:.4f}]"
                )

            ref_energy_drift = max(s["rel_energy_drift"] for s in ref["samples"].values())
            ref_mom_drift = max(vec_norm(s["p"]) for s in ref["samples"].values())
            comparisons = {}
            mode_passed = (
                ref_energy_drift <= TOL["energy_drift_rel"]
                and ref_mom_drift <= TOL["momentum_drift"]
            )

            print(f"\n--- pd_thermomech_mpi_invariance ({sc_mode}, {host}, {arch}) ---")
            print(
                f"  {'PASS' if ref_energy_drift <= TOL['energy_drift_rel'] else 'FAIL'} "
                f"n1 energy_drift_rel: {ref_energy_drift:.3e} <= {TOL['energy_drift_rel']:.3e}"
            )
            print(
                f"  {'PASS' if ref_mom_drift <= TOL['momentum_drift'] else 'FAIL'} "
                f"n1 momentum_drift  : {ref_mom_drift:.3e} <= {TOL['momentum_drift']:.3e}"
            )

            for tag in compare_tags:
                metrics = compare_against_ref(ref, results[tag])
                comparisons[tag] = metrics
                print(
                    f"\n[{sc_mode} {tag} ({results[tag]['grid'][0]}x{results[tag]['grid'][1]}x{results[tag]['grid'][2]}) vs n1 (1x1x1)]"
                )
                for key, tol in TOL.items():
                    val = metrics[key]
                    ok = val <= tol
                    mode_passed = mode_passed and ok
                    print(f"  {'PASS' if ok else 'FAIL'} {key:28s}: {val:.3e} (tol {tol:.3e})")

            all_passed = all_passed and mode_passed
            mode_comparisons[sc_mode] = comparisons
            modes_report[sc_mode] = {
                "passed": mode_passed,
                "ref_energy_drift_rel": ref_energy_drift,
                "ref_momentum_drift": ref_mom_drift,
                "ref_spread_first": spread_first,
                "ref_spread_last": spread_last,
                "ref_max_surf_corr": max_sc,
                "ref_min_surface_directional": min_sdir,
                "ref_max_surface_directional": max_sdir,
                "ref_max_eigenstrain": max_eig,
                "ref_max_inelastic_theta": max_inel,
                "ref_max_virial_stress": max_stress,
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
        raise SystemExit("PD_THERMOMECH MPI DECOMPOSITION INVARIANCE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
