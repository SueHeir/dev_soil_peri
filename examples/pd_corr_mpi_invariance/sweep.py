#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for correspondence peridynamics (peri_corr).

Runs two 3-D periodic stabilised correspondence dynamics cases across four MPI
decompositions of the identical 16x16x16 domain:
  - n1: 1x1x1 (1 rank, serial reference)
  - n2: 2x1x1 (2 ranks, split across x)
  - n4: 2x2x1 (4 ranks, split across x and y)
  - n8: 2x2x2 (8 ranks, full 3-D split including z)

Cases:
  1. baseline:
       All 4096 points valid, zero rigid-body drift; exercises halo sync of
       def_grad, pk_inv, ref_pos, and valid across x/y/z rank boundaries.
  2. migration_and_invalid:
       Superposes uniform rigid-body drift [250, 200, 150] m/s so hundreds of
       points migrate across x, y, and z rank boundaries (exercising AtomData
       pack/unpack exchange of local-only k_inv and shape_trace plus BondStore),
       and severs outgoing bonds on 12 boundary-adjacent points so they hit
       valid == 0 while their cross-rank neighbours retain intact bonds and
       must take the `corr.valid[j] <= 0.0` ghost branch.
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
EXAMPLE = "pd_corr_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

CASES = [
    ("baseline", [0.0, 0.0, 0.0], False, 0),
    ("migration_and_invalid", [250.0, 200.0, 150.0], True, 12),
]

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]

# Floating-point associativity floor gates (the only difference across
# decompositions is floating-point reduction order).
TOL = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "valid_mismatch": 0.0,
    "momentum_drift": 1.0e-12,
    "momentum_delta": 1.0e-12,
    "ke_rel": 1.0e-11,
    "f_dev_l2_rel": 1.0e-11,
    "pk_inv_l2_rel": 1.0e-11,
    "force_l2_rel": 1.0e-11,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-11,
    "atom_force_rel": 1.0e-11,
    "atom_def_grad_abs": 1.0e-11,
    "atom_pk_inv_rel": 1.0e-11,
    "atom_k_inv_rel": 1.0e-12,
    "atom_shape_trace_rel": 1.0e-12,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) n_valid=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) g=([-+0-9.eE]+) dt=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) n_valid=(\d+) n_migrated=(\d+) "
    r"ke=([-+0-9.eE]+) px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"f_dev_l2=([-+0-9.eE]+) pk_inv_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) "
    r"max_disp=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, drift_vel, invalid_seed_bands, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r"(?m)^drift_vel\s*=\s*\[[^\]]*\](?:\s*#.*)?$",
        f"drift_vel = [{drift_vel[0]}, {drift_vel[1]}, {drift_vel[2]}]",
        text,
        count=1,
    )
    text, c5 = re.subn(
        r"(?m)^invalid_seed_bands\s*=\s*(?:true|false)(?:\s*#.*)?$",
        f"invalid_seed_bands = {'true' if invalid_seed_bands else 'false'}",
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
        "family_entries": int(m.group(3)),
        "n_valid": int(m.group(4)),
        "dx": float(m.group(5)),
        "delta": float(m.group(6)),
        "box": [float(m.group(7)), float(m.group(8)), float(m.group(9))],
        "g": float(m.group(10)),
        "dt": float(m.group(11)),
        "steps": int(m.group(12)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "n_valid": int(sm.group(4)),
            "n_migrated": int(sm.group(5)),
            "ke": float(sm.group(6)),
            "p": [float(sm.group(7)), float(sm.group(8)), float(sm.group(9))],
            "f_dev_l2": float(sm.group(10)),
            "pk_inv_l2": float(sm.group(11)),
            "force_l2": float(sm.group(12)),
            "max_disp": float(sm.group(13)),
            "all_finite": sm.group(14) == "true",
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
                    "ref_pos": [float(row["rx"]), float(row["ry"]), float(row["rz"])],
                    "valid": float(row["valid"]),
                    "shape_trace": float(row["shape_trace"]),
                    "k_inv": [float(row[f"k{k}"]) for k in range(9)],
                    "def_grad": [float(row[f"f{k}"]) for k in range(9)],
                    "pk_inv": [float(row[f"p{k}"]) for k in range(9)],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def min_image_diff(a, b, box):
    d = [a[k] - b[k] for k in range(3)]
    for k in range(3):
        if box[k] > 0.0:
            d[k] -= box[k] * round(d[k] / box[k])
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
    max_f_dev_rel = 0.0
    max_pk_inv_rel = 0.0
    max_force_rel = 0.0
    valid_step_mismatch = 0

    for step in steps:
        rs = ref["samples"][step]
        cs = cur["samples"][step]
        if not cs["all_finite"]:
            raise SystemExit(f"non-finite values detected at step {step} on {cur['tag']}")
        valid_step_mismatch += abs(cs["n_valid"] - rs["n_valid"])
        max_p_drift = max(max_p_drift, vec_norm([cs["p"][k] - p0[k] for k in range(3)]))
        max_p_delta = max(max_p_delta, vec_norm([cs["p"][k] - rs["p"][k] for k in range(3)]))
        max_ke_rel = max(max_ke_rel, rel_diff(cs["ke"], rs["ke"]))
        max_f_dev_rel = max(max_f_dev_rel, rel_diff(cs["f_dev_l2"], rs["f_dev_l2"]))
        max_pk_inv_rel = max(max_pk_inv_rel, rel_diff(cs["pk_inv_l2"], rs["pk_inv_l2"]))
        max_force_rel = max(max_force_rel, rel_diff(cs["force_l2"], rs["force_l2"]))

    metrics["momentum_drift"] = max_p_drift
    metrics["momentum_delta"] = max_p_delta
    metrics["ke_rel"] = max_ke_rel
    metrics["f_dev_l2_rel"] = max_f_dev_rel
    metrics["pk_inv_l2_rel"] = max_pk_inv_rel
    metrics["force_l2_rel"] = max_force_rel

    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())
    max_ref_pk_inv = max(vec_norm(a["pk_inv"]) for a in ref["atoms"].values())
    max_ref_k_inv = max(vec_norm(a["k_inv"]) for a in ref["atoms"].values())
    max_ref_st = max(abs(a["shape_trace"]) for a in ref["atoms"].values())

    max_ref_pos_abs = 0.0
    max_pos_abs = 0.0
    max_vel_abs = 0.0
    max_force_abs = 0.0
    max_dg_abs = 0.0
    max_pk_abs = 0.0
    max_ki_abs = 0.0
    max_st_abs = 0.0
    valid_atom_mismatch = 0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        max_ref_pos_abs = max(
            max_ref_pos_abs, vec_norm(min_image_diff(ca["ref_pos"], ra["ref_pos"], box))
        )
        max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff(ca["pos"], ra["pos"], box)))
        max_vel_abs = max(max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)]))
        max_force_abs = max(
            max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
        )
        max_dg_abs = max(
            max_dg_abs, vec_norm([ca["def_grad"][k] - ra["def_grad"][k] for k in range(9)])
        )
        max_pk_abs = max(
            max_pk_abs, vec_norm([ca["pk_inv"][k] - ra["pk_inv"][k] for k in range(9)])
        )
        max_ki_abs = max(max_ki_abs, vec_norm([ca["k_inv"][k] - ra["k_inv"][k] for k in range(9)]))
        max_st_abs = max(max_st_abs, abs(ca["shape_trace"] - ra["shape_trace"]))
        if ca["valid"] != ra["valid"]:
            valid_atom_mismatch += 1

    metrics["valid_mismatch"] = float(valid_step_mismatch + valid_atom_mismatch)
    metrics["atom_ref_pos_abs"] = max_ref_pos_abs
    metrics["atom_pos_abs"] = max_pos_abs
    metrics["atom_vel_rel"] = max_vel_abs / max(max_ref_vel, 1.0e-30)
    metrics["atom_force_rel"] = max_force_abs / max(max_ref_force, 1.0e-30)
    metrics["atom_def_grad_abs"] = max_dg_abs
    metrics["atom_pk_inv_rel"] = max_pk_abs / max(max_ref_pk_inv, 1.0e-30)
    metrics["atom_k_inv_rel"] = max_ki_abs / max(max_ref_k_inv, 1.0e-30)
    metrics["atom_shape_trace_rel"] = max_st_abs / max(max_ref_st, 1.0e-30)
    return metrics


def maybe_plot(case_comparisons, passed):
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
        ("valid_mismatch", "valid"),
        ("momentum_delta", "mom Δ"),
        ("ke_rel", "KE rel"),
        ("atom_ref_pos_abs", "ref_pos"),
        ("atom_pos_abs", "pos"),
        ("atom_vel_rel", "vel rel"),
        ("atom_force_rel", "force rel"),
        ("atom_def_grad_abs", "def_grad"),
        ("atom_pk_inv_rel", "pk_inv rel"),
        ("atom_k_inv_rel", "k_inv rel"),
        ("atom_shape_trace_rel", "tr(K) rel"),
    ]
    labels = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    width = 0.25
    floor = 1.0e-18

    case_names = [c[0] for c in CASES]
    titles = {
        "baseline": "baseline (all valid, 0 drift)",
        "migration_and_invalid": "migration (x/y/z drift) + valid==0 ghost branch",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0), sharey=True)
    for ax, cname in zip(axes, case_names):
        comps = case_comparisons[cname]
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
        ax.set_xticks(x, labels, rotation=32, ha="right")
        ax.set_title(titles[cname])
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.8)

    axes[0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "peri_corr 1/2/4/8-rank MPI decomposition invariance (16×16×16 stabilised neo-Hookean, 400 steps)",
        fontsize=11.5,
    )
    axes[1].text(
        0.99,
        0.95,
        "PASS" if passed else "FAIL",
        transform=axes[1].transAxes,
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
        case_comps = {c[0]: data["cases"][c[0]]["comparisons"] for c in CASES}
        plot_path = maybe_plot(case_comps, bool(data["passed"]))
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
    cases_report = {}
    case_comparisons = {}

    decompositions = [
        d for d in DECOMPOSITIONS if args.max_ranks is None or d[1] <= args.max_ranks
    ]
    compare_tags = [tag for tag, _, _ in decompositions if tag != "n1"]
    if not compare_tags:
        raise SystemExit("--max-ranks must be at least 2 to compare multi-rank runs against n1")

    with tempfile.TemporaryDirectory(prefix="peri-corr-mpi-") as tmp:
        tmp_path = Path(tmp)
        for cname, drift_vel, invalid_seed_bands, expected_invalid in CASES:
            print(f"\n=== peri_corr case: {cname} (drift={drift_vel}, invalid_bands={invalid_seed_bands}) ===")
            results = {}
            for tag, ranks, grid in decompositions:
                state_dir = tmp_path / f"{cname}_state_{tag}"
                cfg_path = tmp_path / f"{cname}_config_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, drift_vel, invalid_seed_bands, state_dir),
                    encoding="utf-8",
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
                        f"{cname}/{tag} ({ranks}-rank) run failed with rc={proc.returncode}"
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
                    f"  ran {cname}/{tag} ({grid[0]}x{grid[1]}x{grid[2]}, {ranks} rank(s)) in {wall_s:.2f}s: "
                    f"n_atoms={setup['n_atoms']} family={setup['family_entries']} "
                    f"n_valid={setup['n_valid']} n_migrated={n_migrated}"
                )

            ref = results["n1"]
            last_step = max(ref["samples"].keys())
            ref_last = ref["samples"][last_step]

            expected_valid = 4096 - expected_invalid
            if not (
                ref["setup"]["n_atoms"] == 4096
                and ref["setup"]["n_valid"] == expected_valid
                and ref_last["n_valid"] == expected_valid
                and ref_last["max_disp"] > 1.0e-4
                and ref_last["f_dev_l2"] > 0.5
                and ref_last["pk_inv_l2"] > 0.0
                and ref_last["force_l2"] > 0.0
                and ref_last["ke"] > 0.0
            ):
                raise SystemExit(
                    f"{cname} reference run did not exercise non-trivial dynamics: "
                    f"{ref['setup']} {ref_last}"
                )

            if any(abs(v) > 0.0 for v in drift_vel):
                for tag in compare_tags:
                    if results[tag]["n_migrated"] <= 0:
                        raise SystemExit(
                            f"{cname}/{tag} expected cross-rank migration > 0, got {results[tag]['n_migrated']}"
                        )

            p0_ref = ref["samples"][min(ref["samples"].keys())]["p"]
            ref_p_drift = max(
                vec_norm([s["p"][k] - p0_ref[k] for k in range(3)])
                for s in ref["samples"].values()
            )
            case_passed = ref_p_drift <= TOL["momentum_drift"]
            print(f"\n--- peri_corr ({cname}) MPI decomposition invariance ({host}, {arch}) ---")
            print(
                f"  {'PASS' if ref_p_drift <= TOL['momentum_drift'] else 'FAIL'} "
                f"n1 momentum_drift: {ref_p_drift:.3e} <= {TOL['momentum_drift']:.3e}"
            )

            comparisons = {}
            for tag in compare_tags:
                metrics = compare_against_ref(ref, results[tag])
                comparisons[tag] = metrics
                print(
                    f"\n[{cname} {tag} ({results[tag]['grid'][0]}x{results[tag]['grid'][1]}x{results[tag]['grid'][2]}) "
                    f"vs n1 (1x1x1), migrated={results[tag]['n_migrated']}]"
                )
                for key, tol in TOL.items():
                    val = metrics[key]
                    ok = val <= tol
                    case_passed = case_passed and ok
                    print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

            all_passed = all_passed and case_passed
            case_comparisons[cname] = comparisons
            cases_report[cname] = {
                "passed": case_passed,
                "drift_vel": drift_vel,
                "invalid_seed_bands": invalid_seed_bands,
                "expected_invalid": expected_invalid,
                "ref_momentum_drift": ref_p_drift,
                "ref_setup": ref["setup"],
                "ref_final_sample": ref_last,
                "runs": {
                    tag: {
                        "ranks": r["ranks"],
                        "grid": r["grid"],
                        "wall_s": round(r["wall_s"], 4),
                        "n_atoms": r["setup"]["n_atoms"],
                        "family_entries": r["setup"]["family_entries"],
                        "n_valid": r["setup"]["n_valid"],
                        "n_migrated": r["n_migrated"],
                    }
                    for tag, r in results.items()
                },
                "comparisons": comparisons,
            }

    if not args.no_plot:
        plot_path = maybe_plot(case_comparisons, all_passed)
        if plot_path:
            print(f"\nwrote {plot_path.relative_to(REPO)}")

    if args.report:
        report = {
            "host": host,
            "arch": arch,
            "passed": all_passed,
            "tolerances": TOL,
            "cases": cases_report,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.report}")

    if not all_passed:
        raise SystemExit("PERI_CORR MPI DECOMPOSITION INVARIANCE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
