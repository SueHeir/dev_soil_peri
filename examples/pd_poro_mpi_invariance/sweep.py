#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for `peri_poro` (`PeriPoroPlugin`).

Executes `pd_poro_mpi_invariance` across `1x1x1`, `2x1x1`, `2x2x1`, and `2x2x2`
MPI decompositions for both `surface_correction = "energy"` and
`surface_correction = "directional"` and both `undrained_explicit` and
`fixed_stress_implicit` coupling schemes (at `beta = 2.0 > 1`, with
strain-dependent exponential permeability, rigid-body drift driving cross-rank
particle migration across x, y, and z rank boundaries, and periodic `x` + free
`y`/`z` surfaces).

Verifies:
  - exact atom count, tag set, and family entry identity;
  - non-zero cross-rank particle migration (`n_migrated > 0`) on `n2`, `n4`, `n8`;
  - non-trivial dynamic spatial variation of `mobility` (`mob_max / mob_min > 1.05`);
  - active boundary directional weights (`max(surface_directional) > 1.2`) under
    `surface_correction = "directional"`;
  - global linear momentum conservation (`|P(t) - P(0)| <= 1e-12 N*s`);
  - trajectory invariants (`ke_rel`, `f_l2_rel`, `th_l2_rel`, `p_l2_rel`,
    `mob_l2_rel`, `dpdt_l2_rel`);
  - per-atom final-step agreement matched by global tag for `ref_pos`, `pos`,
    `vel`, `force`, `theta`, `surface_directional`, `pore_pressure`,
    `mobility`, and `pressure_rate`.
"""

import argparse
import csv
import glob
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT = os.path.join(HERE, "mpi_invariance_report.json")
SVG_PLOT = os.path.join(PLOTDIR, "mpi_decomposition_deltas.svg")

HOST = os.environ.get("MAC_RUN_HOST") or platform.node()
ARCH = f"{platform.system()}/{platform.machine()}"

DECOMPS = [
    ("n1", 1, 1, 1),
    ("n2", 2, 1, 1),
    ("n4", 2, 2, 1),
    ("n8", 2, 2, 2),
]
SC_MODES = ["energy", "directional"]
SCHEMES = ["undrained_explicit", "fixed_stress_implicit"]

GATES = {
    "undrained_explicit": {
        "momentum_drift": 1.0e-12,
        "momentum_delta": 1.0e-12,
        "ke_rel": 1.0e-11,
        "f_l2_rel": 1.0e-11,
        "th_l2_rel": 1.0e-11,
        "p_l2_rel": 1.0e-11,
        "mob_l2_rel": 1.0e-12,
        "dpdt_l2_rel": 1.0e-10,
        "atom_ref_pos_abs": 1.0e-15,
        "atom_pos_abs": 1.0e-12,
        "atom_vel_rel": 1.0e-11,
        "atom_force_rel": 1.0e-11,
        "atom_theta_rel": 1.0e-11,
        "atom_surface_directional_rel": 1.0e-12,
        "atom_pore_pressure_rel": 1.0e-11,
        "atom_mobility_rel": 1.0e-12,
        "atom_pressure_rate_rel": 1.0e-10,
    },
    "fixed_stress_implicit": {
        "momentum_drift": 1.0e-12,
        "momentum_delta": 1.0e-12,
        "ke_rel": 1.0e-10,
        "f_l2_rel": 1.0e-10,
        "th_l2_rel": 1.0e-10,
        "p_l2_rel": 1.0e-10,
        "mob_l2_rel": 1.0e-11,
        "dpdt_l2_rel": 1.0e-9,
        "atom_ref_pos_abs": 1.0e-15,
        "atom_pos_abs": 1.0e-12,
        "atom_vel_rel": 1.0e-10,
        "atom_force_rel": 1.0e-10,
        "atom_theta_rel": 1.0e-10,
        "atom_surface_directional_rel": 1.0e-12,
        "atom_pore_pressure_rel": 1.0e-10,
        "atom_mobility_rel": 1.0e-11,
        "atom_pressure_rate_rel": 1.0e-9,
    },
}


def build_binary() -> str:
    cmd = ["cargo", "build", "--release", "--example", "pd_poro_mpi_invariance"]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"cargo build failed with rc={proc.returncode}")
    return os.path.join(REPO, "target", "release", "examples", "pd_poro_mpi_invariance")


def make_config(
    base_text: str, sc_mode: str, scheme: str, px: int, py: int, pz: int, state_dir: str
) -> str:
    lines = []
    for line in base_text.splitlines():
        if line.startswith("processors_x ="):
            lines.append(f"processors_x = {px}")
        elif line.startswith("processors_y ="):
            lines.append(f"processors_y = {py}")
        elif line.startswith("processors_z ="):
            lines.append(f"processors_z = {pz}")
        elif line.startswith("surface_correction ="):
            lines.append(f'surface_correction = "{sc_mode}"')
        elif line.startswith("coupling_scheme ="):
            lines.append(f'coupling_scheme = "{scheme}"')
        elif line.startswith("state_dir ="):
            lines.append(f'state_dir = "{state_dir}"')
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def parse_kv(line: str):
    out = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            if v in ("true", "false"):
                out[k] = (v == "true")
            else:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def run_decomp(
    binary: str, base_text: str, sc_mode: str, scheme: str, tag: str, px: int, py: int, pz: int
):
    ranks = px * py * pz
    run_id = f"{sc_mode}_{scheme}_{tag}"
    state_dir = os.path.join(OUTDIR, f"state_{run_id}")
    if os.path.exists(state_dir):
        shutil.rmtree(state_dir)
    os.makedirs(state_dir, exist_ok=True)
    cfg_path = os.path.join(OUTDIR, f"{run_id}.toml")
    log_path = os.path.join(OUTDIR, f"run_{run_id}.log")
    with open(cfg_path, "w") as f:
        f.write(make_config(base_text, sc_mode, scheme, px, py, pz, state_dir))

    cmd = ["mpirun", "--oversubscribe", "-np", str(ranks), binary, cfg_path]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    wall = time.monotonic() - t0
    with open(log_path, "w") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"Run {run_id} failed rc={proc.returncode}; see {log_path}")

    setup = {}
    samples = {}
    done = False
    for line in proc.stdout.splitlines():
        if line.startswith("SETUP "):
            setup = parse_kv(line)
        elif line.startswith("SAMPLE "):
            kv = parse_kv(line)
            samples[int(kv["step"])] = kv
        elif line.startswith("MPI_INVARIANCE_DONE "):
            done = True
    if not done:
        raise RuntimeError(f"Run {run_id} did not emit MPI_INVARIANCE_DONE")

    atoms = {}
    for csv_path in sorted(glob.glob(os.path.join(state_dir, "state_r*.csv"))):
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = int(row["tag"])
                atoms[t] = {k: float(v) for k, v in row.items() if k != "tag"}

    return {
        "tag": tag,
        "grid": f"{px}x{py}x{pz}",
        "ranks": ranks,
        "wall_s": wall,
        "setup": setup,
        "samples": samples,
        "atoms": atoms,
    }


def compare_against_serial(ref_run: dict, cand_run: dict, gates: dict):
    ref_atoms = ref_run["atoms"]
    cand_atoms = cand_run["atoms"]
    atom_count_diff = abs(len(ref_atoms) - len(cand_atoms))
    tag_mismatch = len(set(ref_atoms.keys()) ^ set(cand_atoms.keys()))
    fam_diff = abs(int(ref_run["setup"]["family_entries"]) - int(cand_run["setup"]["family_entries"]))
    all_finite = all(s["all_finite"] for s in cand_run["samples"].values())

    # Momentum drift (relative to step 0) & trajectory deltas
    mom_drift = 0.0
    mom_delta = 0.0
    first_step = min(cand_run["samples"].keys())
    c0 = cand_run["samples"][first_step]
    last_step = max(cand_run["samples"].keys())
    n_migrated = int(round(cand_run["samples"][last_step].get("n_migrated", 0.0)))
    traj_max = {k: 0.0 for k in ("ke_rel", "f_l2_rel", "th_l2_rel", "p_l2_rel", "mob_l2_rel", "dpdt_l2_rel")}
    for step, rs in ref_run["samples"].items():
        cs = cand_run["samples"][step]
        pmag = math.sqrt(
            (cs["px"] - c0["px"]) ** 2
            + (cs["py"] - c0["py"]) ** 2
            + (cs["pz"] - c0["pz"]) ** 2
        )
        mom_drift = max(mom_drift, pmag)
        dp = math.sqrt((cs["px"] - rs["px"]) ** 2 + (cs["py"] - rs["py"]) ** 2 + (cs["pz"] - rs["pz"]) ** 2)
        mom_delta = max(mom_delta, dp)
        for key, col in [
            ("ke_rel", "ke"),
            ("f_l2_rel", "f_l2"),
            ("th_l2_rel", "th_l2"),
            ("p_l2_rel", "p_l2"),
            ("mob_l2_rel", "mob_l2"),
            ("dpdt_l2_rel", "dpdt_l2"),
        ]:
            denom = max(abs(rs[col]), 1.0e-30)
            traj_max[key] = max(traj_max[key], abs(cs[col] - rs[col]) / denom)

    # Per-atom final-step deltas matched by global tag
    scales = {
        "vel": max(math.sqrt(a["vx"] ** 2 + a["vy"] ** 2 + a["vz"] ** 2) for a in ref_atoms.values()),
        "force": max(math.sqrt(a["fx"] ** 2 + a["fy"] ** 2 + a["fz"] ** 2) for a in ref_atoms.values()),
        "theta": max(abs(a["theta"]) for a in ref_atoms.values()),
        "surface_directional": max(
            math.sqrt(a["sdir_x"] ** 2 + a["sdir_y"] ** 2 + a["sdir_z"] ** 2)
            for a in ref_atoms.values()
        ),
        "pore_pressure": max(abs(a["pore_pressure"]) for a in ref_atoms.values()),
        "mobility": max(abs(a["mobility"]) for a in ref_atoms.values()),
        "pressure_rate": max(abs(a["pressure_rate"]) for a in ref_atoms.values()),
    }
    max_ref_pos = 0.0
    max_pos = 0.0
    max_vel = 0.0
    max_force = 0.0
    max_theta = 0.0
    max_sdir = 0.0
    max_p = 0.0
    max_mob = 0.0
    max_dpdt = 0.0

    for t, ra in ref_atoms.items():
        ca = cand_atoms[t]
        max_ref_pos = max(max_ref_pos, math.sqrt((ca["rx"] - ra["rx"]) ** 2 + (ca["ry"] - ra["ry"]) ** 2 + (ca["rz"] - ra["rz"]) ** 2))
        max_pos = max(max_pos, math.sqrt((ca["x"] - ra["x"]) ** 2 + (ca["y"] - ra["y"]) ** 2 + (ca["z"] - ra["z"]) ** 2))
        max_vel = max(max_vel, math.sqrt((ca["vx"] - ra["vx"]) ** 2 + (ca["vy"] - ra["vy"]) ** 2 + (ca["vz"] - ra["vz"]) ** 2))
        max_force = max(max_force, math.sqrt((ca["fx"] - ra["fx"]) ** 2 + (ca["fy"] - ra["fy"]) ** 2 + (ca["fz"] - ra["fz"]) ** 2))
        max_theta = max(max_theta, abs(ca["theta"] - ra["theta"]))
        max_sdir = max(
            max_sdir,
            math.sqrt(
                (ca["sdir_x"] - ra["sdir_x"]) ** 2
                + (ca["sdir_y"] - ra["sdir_y"]) ** 2
                + (ca["sdir_z"] - ra["sdir_z"]) ** 2
            ),
        )
        max_p = max(max_p, abs(ca["pore_pressure"] - ra["pore_pressure"]))
        max_mob = max(max_mob, abs(ca["mobility"] - ra["mobility"]))
        max_dpdt = max(max_dpdt, abs(ca["pressure_rate"] - ra["pressure_rate"]))

    metrics = {
        "atom_count_diff": atom_count_diff,
        "tag_mismatch": tag_mismatch,
        "family_entries_diff": fam_diff,
        "n_migrated": n_migrated,
        "all_finite": all_finite,
        "momentum_drift": mom_drift,
        "momentum_delta": mom_delta,
        **traj_max,
        "atom_ref_pos_abs": max_ref_pos,
        "atom_pos_abs": max_pos,
        "atom_vel_rel": max_vel / max(scales["vel"], 1e-30),
        "atom_force_rel": max_force / max(scales["force"], 1e-30),
        "atom_theta_rel": max_theta / max(scales["theta"], 1e-30),
        "atom_surface_directional_rel": max_sdir / max(scales["surface_directional"], 1e-30),
        "atom_pore_pressure_rel": max_p / max(scales["pore_pressure"], 1e-30),
        "atom_mobility_rel": max_mob / max(scales["mobility"], 1e-30),
        "atom_pressure_rate_rel": max_dpdt / max(scales["pressure_rate"], 1e-30),
    }

    checks = [
        ("atom_count_diff", atom_count_diff == 0),
        ("tag_mismatch", tag_mismatch == 0),
        ("family_entries_diff", fam_diff == 0),
        ("n_migrated_positive", n_migrated > 0),
        ("all_finite", all_finite),
    ]
    for k, bound in gates.items():
        checks.append((k, metrics[k] <= bound))
    return metrics, checks


def write_svg_plot(report: dict):
    os.makedirs(PLOTDIR, exist_ok=True)
    w, h = 1120, 860
    keys = [
        ("momentum_drift", "Mom drift"),
        ("ke_rel", "KE rel"),
        ("atom_pos_abs", "Pos abs"),
        ("atom_force_rel", "Force rel"),
        ("atom_theta_rel", "Theta rel"),
        ("atom_surface_directional_rel", "Sdir rel"),
        ("atom_pore_pressure_rel", "Pore p rel"),
        ("atom_mobility_rel", "Mob rel"),
        ("atom_pressure_rate_rel", "dp/dt rel"),
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222;} .title{font-size:15px;font-weight:bold;} .sub{font-size:12px;font-weight:bold;} .ax{font-size:9.5px;fill:#444;} .leg{font-size:10px;}</style>',
        f'<text x="{w/2:.0f}" y="26" text-anchor="middle" class="title">PeriPoroPlugin 1/2/4/8-Rank MPI Decomposition Invariance Deltas (energy &amp; directional SC)</text>',
        f'<text x="{w/2:.0f}" y="42" text-anchor="middle" class="ax">2x1x1, 2x2x1 &amp; 2x2x2 (with migration) vs 1x1x1 (log10 delta vs pass gate) | Host: {report["host"]} ({report["arch"]})</text>',
    ]

    def draw_panel(sc_mode: str, scheme: str, px: int, py: int, pw: int, ph: int, title: str):
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>')
        lines.append(f'<text x="{px + pw/2}" y="{py - 8}" text-anchor="middle" class="sub">{title}</text>')
        ymin, ymax = -18.0, -8.0
        for exp in range(-18, -7, 2):
            ty = py + ph - (exp - ymin) / (ymax - ymin) * ph
            lines.append(f'<line x1="{px}" y1="{ty:.1f}" x2="{px+pw}" y2="{ty:.1f}" stroke="#eee"/>')
            lines.append(f'<text x="{px-6}" y="{ty+3:.1f}" text-anchor="end" class="ax">1e{exp}</text>')
        s_data = report["surface_corrections"][sc_mode]["schemes"][scheme]
        gates = GATES[scheme]
        step_x = pw / (len(keys) + 1)
        for i, (k, lbl) in enumerate(keys):
            bx = px + (i + 1) * step_x
            v2 = max(s_data["comparisons"]["n2"]["metrics"][k], 1e-18)
            v4 = max(s_data["comparisons"]["n4"]["metrics"][k], 1e-18)
            v8 = max(s_data["comparisons"]["n8"]["metrics"][k], 1e-18)
            g = gates[k]
            y2 = py + ph - (max(min(math.log10(v2), ymax), ymin) - ymin) / (ymax - ymin) * ph
            y4 = py + ph - (max(min(math.log10(v4), ymax), ymin) - ymin) / (ymax - ymin) * ph
            y8 = py + ph - (max(min(math.log10(v8), ymax), ymin) - ymin) / (ymax - ymin) * ph
            yg = py + ph - (max(min(math.log10(g), ymax), ymin) - ymin) / (ymax - ymin) * ph
            y0 = py + ph
            lines.append(f'<rect x="{bx-13.5:.1f}" y="{y2:.1f}" width="8" height="{y0-y2:.1f}" fill="#1f77b4"/>')
            lines.append(f'<rect x="{bx-4.0:.1f}" y="{y4:.1f}" width="8" height="{y0-y4:.1f}" fill="#2ca02c"/>')
            lines.append(f'<rect x="{bx+5.5:.1f}" y="{y8:.1f}" width="8" height="{y0-y8:.1f}" fill="#ff7f0e"/>')
            lines.append(f'<line x1="{bx-16:.1f}" y1="{yg:.1f}" x2="{bx+16:.1f}" y2="{yg:.1f}" stroke="#d62728" stroke-width="2"/>')
            lines.append(f'<text x="{bx:.1f}" y="{py+ph+14}" text-anchor="middle" class="ax">{lbl}</text>')
        lines.append(f'<text x="{px+10}" y="{py+16}" class="leg" fill="#1f77b4">Blue: 2x1x1</text>')
        lines.append(f'<text x="{px+95}" y="{py+16}" class="leg" fill="#2ca02c">Green: 2x2x1</text>')
        lines.append(f'<text x="{px+190}" y="{py+16}" class="leg" fill="#ff7f0e">Orange: 2x2x2</text>')
        lines.append(f'<text x="{px+295}" y="{py+16}" class="leg" fill="#d62728">Red bar: pass gate</text>')

    draw_panel("energy", "undrained_explicit", 65, 80, 480, 320, "(a) energy — undrained_explicit (beta = 2.0)")
    draw_panel("energy", "fixed_stress_implicit", 605, 80, 480, 320, "(b) energy — fixed_stress_implicit (MPI PCG, beta = 2.0)")
    draw_panel("directional", "undrained_explicit", 65, 470, 480, 320, "(c) directional — undrained_explicit (beta = 2.0)")
    draw_panel("directional", "fixed_stress_implicit", 605, 470, 480, 320, "(d) directional — fixed_stress_implicit (MPI PCG, beta = 2.0)")

    lines.append("</svg>")
    with open(SVG_PLOT, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true", help="skip cargo build")
    parser.add_argument(
        "--report",
        default=REPORT,
        help="path to write/read JSON summary report",
    )
    parser.add_argument("--plot-only", action="store_true")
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
        with open(args.report) as f:
            report = json.load(f)
        write_svg_plot(report)
        print(f"Regenerated {SVG_PLOT} from {args.report}")
        return 0

    decomps = [
        d for d in DECOMPS if args.max_ranks is None or (d[1] * d[2] * d[3]) <= args.max_ranks
    ]
    compare_tags = [tag for tag, _, _, _ in decomps if tag != "n1"]
    if not compare_tags:
        raise SystemExit("--max-ranks must be at least 2 to compare multi-rank runs against n1")

    os.makedirs(OUTDIR, exist_ok=True)
    with open(BASE_CONFIG) as f:
        base_text = f.read()

    if args.no_build:
        binary = os.path.join(REPO, "target", "release", "examples", "pd_poro_mpi_invariance")
    else:
        binary = build_binary()
    report = {
        "host": HOST,
        "arch": ARCH,
        "surface_corrections": {},
        "all_passed": True,
    }

    for sc_mode in SC_MODES:
        sc_entry = {"schemes": {}, "passed": True}
        for scheme in SCHEMES:
            print(f"\n=== surface_correction={sc_mode} | Scheme: {scheme} ===")
            runs = {}
            for tag, px, py, pz in decomps:
                runs[tag] = run_decomp(binary, base_text, sc_mode, scheme, tag, px, py, pz)
                print(
                    f"  {tag} ({px}x{py}x{pz}): wall={runs[tag]['wall_s']:.2f}s, "
                    f"atoms={int(runs[tag]['setup']['total_atoms'])}, "
                    f"family_entries={int(runs[tag]['setup']['family_entries'])}"
                )

            ref_run = runs["n1"]
            first_step = min(ref_run["samples"].keys())
            last_step = max(ref_run["samples"].keys())
            r0 = ref_run["samples"][first_step]
            mob_ratio = ref_run["samples"][last_step]["mob_max"] / max(ref_run["samples"][last_step]["mob_min"], 1e-30)
            mob_varies = mob_ratio > 1.05
            max_sdir = max(
                max(a["sdir_x"], a["sdir_y"], a["sdir_z"])
                for a in ref_run["atoms"].values()
            )
            sdir_active = (sc_mode != "directional") or (max_sdir > 1.2)
            n1_mom_drift = max(
                math.sqrt(
                    (s["px"] - r0["px"]) ** 2
                    + (s["py"] - r0["py"]) ** 2
                    + (s["pz"] - r0["pz"]) ** 2
                )
                for s in ref_run["samples"].values()
            )
            print(
                f"  n1 mobility max/min = {mob_ratio:.4f} (>1.05: {mob_varies}), "
                f"max_sdir={max_sdir:.4f} (active: {sdir_active}), mom_drift={n1_mom_drift:.3e}"
            )

            comps = {}
            scheme_ok = mob_varies and sdir_active and (n1_mom_drift <= GATES[scheme]["momentum_drift"])
            for tag in compare_tags:
                metrics, checks = compare_against_serial(ref_run, runs[tag], GATES[scheme])
                passed = all(ok for _, ok in checks)
                scheme_ok = scheme_ok and passed
                comps[tag] = {
                    "grid": runs[tag]["grid"],
                    "ranks": runs[tag]["ranks"],
                    "wall_s": runs[tag]["wall_s"],
                    "passed": passed,
                    "metrics": metrics,
                    "failed_checks": [name for name, ok in checks if not ok],
                }
                print(
                    f"  {tag} vs n1: {'PASS' if passed else 'FAIL'} | "
                    f"migrated={metrics['n_migrated']}, "
                    f"p_rel={metrics['atom_pore_pressure_rel']:.3e}, "
                    f"mob_rel={metrics['atom_mobility_rel']:.3e}, "
                    f"sdir_rel={metrics['atom_surface_directional_rel']:.3e}, "
                    f"force_rel={metrics['atom_force_rel']:.3e}, "
                    f"mom_drift={metrics['momentum_drift']:.3e}"
                )
                if not passed:
                    print(f"    FAILED: {comps[tag]['failed_checks']}")

            sc_entry["schemes"][scheme] = {
                "passed": scheme_ok,
                "n1_wall_s": ref_run["wall_s"],
                "n1_mom_drift": n1_mom_drift,
                "mob_max_over_min": mob_ratio,
                "max_surface_directional": max_sdir,
                "total_atoms": int(ref_run["setup"]["total_atoms"]),
                "family_entries": int(ref_run["setup"]["family_entries"]),
                "comparisons": comps,
            }
            sc_entry["passed"] = sc_entry["passed"] and scheme_ok
        report["surface_corrections"][sc_mode] = sc_entry
        report["all_passed"] = report["all_passed"] and sc_entry["passed"]

    if args.report:
        report_dir = os.path.dirname(os.path.abspath(args.report))
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport written to {args.report}")
    if not args.no_plot:
        write_svg_plot(report)
        print(f"Plot written to {SVG_PLOT}")
    if report["all_passed"]:
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
