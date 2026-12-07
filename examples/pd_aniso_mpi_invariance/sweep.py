#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for spatially varying
anisotropic peridynamics (`peri_aniso` and `peri_corr`).

Runs three 3-D periodic anisotropic dynamics cases with a smooth 3-D spatially
varying direction / orthonormal frame field and cross-rank particle migration
across four MPI decompositions of the identical 16x16x16 domain:
  - n1: 1x1x1 (1 rank, serial reference)
  - n2: 2x1x1 (2 ranks, split across x)
  - n4: 2x2x1 (4 ranks, split across x and y)
  - n8: 2x2x2 (8 ranks, full 3-D split including z)

Cases:
  1. aniso_bond:
       Smooth direction-dependent bond-based peridynamics (`PeriAnisoPlugin`,
       c_par = 4e20, c_perp = 1e20) with spatially varying
       `PeriAnisoAtom::direction`, forwarded `PeriAnisoAtom::ref_pos` and
       `surface_correction`, and rigid-body drift [250, 200, 150] m/s.
  2. corr_ti:
       Stabilised 5-constant transversely isotropic correspondence
       peridynamics (`PeriCorrPlugin` + `[peri_corr.transversely_isotropic]`)
       with spatially varying `PeriCorrAtom::direction`, forwarded
       `def_grad`/`pk_inv`/`ref_pos`/`valid`, local `k_inv`/`shape_trace`, and
       rigid-body drift [350, 280, 220] m/s.
  3. corr_ortho:
       Stabilised 9-constant orthotropic correspondence peridynamics
       (`PeriCorrPlugin` + built-in `law = "orthotropic"`) with a spatially
       varying 3-D orthonormal frame field `(d1(X), d2(X))`, gating `#[forward]`
       halo exchange and cross-rank migration of `PeriCorrAtom::direction2`
       (and `direction`), plus rigid-body drift [350, 280, 220] m/s.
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
EXAMPLE = "pd_aniso_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

# (case_name, mode, drift_vel, dt, steps)
CASES = [
    ("aniso_bond", "aniso_bond", [250.0, 200.0, 150.0], 2.0e-8, 401),
    ("corr_ti", "corr_ti", [350.0, 280.0, 220.0], 1.0e-8, 401),
    ("corr_ortho", "corr_ortho", [350.0, 280.0, 220.0], 1.0e-8, 401),
]

ORTHO_MATERIALS_BLOCK = """[[peri_corr.materials]]
material = "aniso_solid"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
e3 = 10.0e9
nu12 = 0.28
nu13 = 0.32
nu23 = 0.40
g12 = 7.5e9
g13 = 5.0e9
g23 = 3.0e9
d1 = [1.0, 0.0, 0.0]
d2 = [0.0, 1.0, 0.0]"""

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]

# Floating-point associativity floor gates (the only difference across
# decompositions is floating-point reduction order).
TOL_ANISO = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "momentum_drift": 1.0e-12,
    "momentum_delta": 1.0e-12,
    "ke_rel": 1.0e-11,
    "force_l2_rel": 1.0e-11,
    "ghost_dir_abs": 1.0e-14,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_dir_abs": 1.0e-15,
    "atom_surf_corr_abs": 1.0e-15,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-11,
    "atom_force_rel": 1.0e-11,
}

TOL_CORR = {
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
    "ghost_dir_abs": 1.0e-14,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_dir_abs": 1.0e-15,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-11,
    "atom_force_rel": 1.0e-11,
    "atom_def_grad_abs": 1.0e-11,
    "atom_pk_inv_rel": 1.0e-11,
    "atom_k_inv_rel": 1.0e-12,
    "atom_shape_trace_rel": 1.0e-12,
}

TOL_CORR_ORTHO = {
    **TOL_CORR,
    "ghost_dir2_abs": 1.0e-14,
    "atom_dir2_abs": 1.0e-15,
}

SETUP_RE = re.compile(
    r"SETUP mode=(\S+) ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) n_valid=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) g=([-+0-9.eE]+) dt=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) n_valid=(\d+) n_migrated=(\d+) "
    r"n_ghosts=(\d+) ghost_dir_err=([-+0-9.eE]+) ghost_dir2_err=([-+0-9.eE]+) "
    r"ke=([-+0-9.eE]+) px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"f_dev_l2=([-+0-9.eE]+) pk_inv_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) "
    r"max_disp=([-+0-9.eE]+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def make_config(base_text, grid, mode, drift_vel, dt, steps, state_dir):
    px, py, pz = grid
    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r'(?m)^mode\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'mode = "{mode}"',
        text,
        count=1,
    )
    text, c5 = re.subn(
        r"(?m)^drift_vel\s*=\s*\[[^\]]*\](?:\s*#.*)?$",
        f"drift_vel = [{drift_vel[0]}, {drift_vel[1]}, {drift_vel[2]}]",
        text,
        count=1,
    )
    text, c6 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    text, c7 = re.subn(r"(?m)^steps\s*=\s*\d+(?:\s*#.*)?$", f"steps = {steps}", text, count=1)
    text, c8 = re.subn(
        r"(?m)^dt\s*=\s*[-+0-9.eE]+(?:\s*#.*)?$", f"dt = {dt:.17e}", text, count=1
    )
    if (c1, c2, c3, c4, c5, c6, c7, c8) != (1, 1, 1, 1, 1, 1, 1, 1):
        raise SystemExit(
            f"failed to substitute config fields: {(c1, c2, c3, c4, c5, c6, c7, c8)}"
        )
    if mode == "corr_ortho":
        text, c9 = re.subn(
            r"(?ms)^\[peri_corr\.transversely_isotropic\]\n.*?(?=\n\[)",
            ORTHO_MATERIALS_BLOCK + "\n",
            text,
            count=1,
        )
        if c9 != 1:
            raise SystemExit(f"failed to replace transversely_isotropic block for corr_ortho: {c9}")
    return text


def parse_output(output):
    m = SETUP_RE.search(output)
    if not m:
        print(output[-4000:])
        raise SystemExit("missing SETUP line in output")
    setup = {
        "mode": m.group(1),
        "ranks": int(m.group(2)),
        "n_atoms": int(m.group(3)),
        "family_entries": int(m.group(4)),
        "n_valid": int(m.group(5)),
        "dx": float(m.group(6)),
        "delta": float(m.group(7)),
        "box": [float(m.group(8)), float(m.group(9)), float(m.group(10))],
        "g": float(m.group(11)),
        "dt": float(m.group(12)),
        "steps": int(m.group(13)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "n_valid": int(sm.group(4)),
            "n_migrated": int(sm.group(5)),
            "n_ghosts": int(sm.group(6)),
            "ghost_dir_err": float(sm.group(7)),
            "ghost_dir2_err": float(sm.group(8)),
            "ke": float(sm.group(9)),
            "p": [float(sm.group(10)), float(sm.group(11)), float(sm.group(12))],
            "f_dev_l2": float(sm.group(13)),
            "pk_inv_l2": float(sm.group(14)),
            "force_l2": float(sm.group(15)),
            "max_disp": float(sm.group(16)),
            "all_finite": sm.group(17) == "true",
        }
    if not samples:
        print(output[-4000:])
        raise SystemExit("no SAMPLE lines found in output")
    return setup, samples


def load_atom_states(state_dir, ranks, mode):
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
                entry = {
                    "pos": [float(row["x"]), float(row["y"]), float(row["z"])],
                    "vel": [float(row["vx"]), float(row["vy"]), float(row["vz"])],
                    "force": [float(row["fx"]), float(row["fy"]), float(row["fz"])],
                    "ref_pos": [float(row["rx"]), float(row["ry"]), float(row["rz"])],
                    "direction": [float(row["dx"]), float(row["dy"]), float(row["dz"])],
                }
                if mode == "aniso_bond":
                    entry["surface_correction"] = [
                        float(row["gx"]),
                        float(row["gy"]),
                        float(row["gz"]),
                    ]
                else:
                    entry["direction2"] = [
                        float(row["d2x"]),
                        float(row["d2y"]),
                        float(row["d2z"]),
                    ]
                    entry["valid"] = float(row["valid"])
                    entry["shape_trace"] = float(row["shape_trace"])
                    entry["k_inv"] = [float(row[f"k{k}"]) for k in range(9)]
                    entry["def_grad"] = [float(row[f"f{k}"]) for k in range(9)]
                    entry["pk_inv"] = [float(row[f"p{k}"]) for k in range(9)]
                atoms[tag] = entry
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


def direction_field_spread(atoms, key="direction"):
    """Verify the per-atom direction field is unit-length and genuinely 3-D spatially varying."""
    dirs = [a[key] for a in atoms.values()]
    max_norm_err = max(abs(vec_norm(d) - 1.0) for d in dirs)
    stds = []
    n = len(dirs)
    for k in range(3):
        mean = sum(d[k] for d in dirs) / n
        var = sum((d[k] - mean) ** 2 for d in dirs) / n
        stds.append(math.sqrt(var))
    return max_norm_err, stds


def frame_orthogonality_err(atoms):
    """Maximum |d1 . d2| across all atoms."""
    return max(
        abs(sum(a["direction"][k] * a["direction2"][k] for k in range(3)))
        for a in atoms.values()
    )


def compare_against_ref(ref, cur, mode):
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
    max_ghost_dir_err = 0.0
    max_ghost_dir2_err = 0.0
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
        max_force_rel = max(max_force_rel, rel_diff(cs["force_l2"], rs["force_l2"]))
        max_ghost_dir_err = max(max_ghost_dir_err, cs["ghost_dir_err"])
        if mode in ("corr_ti", "corr_ortho"):
            max_f_dev_rel = max(max_f_dev_rel, rel_diff(cs["f_dev_l2"], rs["f_dev_l2"]))
            max_pk_inv_rel = max(max_pk_inv_rel, rel_diff(cs["pk_inv_l2"], rs["pk_inv_l2"]))
        if mode == "corr_ortho":
            max_ghost_dir2_err = max(max_ghost_dir2_err, cs["ghost_dir2_err"])

    metrics["momentum_drift"] = max_p_drift
    metrics["momentum_delta"] = max_p_delta
    metrics["ke_rel"] = max_ke_rel
    metrics["force_l2_rel"] = max_force_rel
    metrics["ghost_dir_abs"] = max_ghost_dir_err
    if mode == "corr_ortho":
        metrics["ghost_dir2_abs"] = max_ghost_dir2_err

    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())

    max_ref_pos_abs = 0.0
    max_dir_abs = 0.0
    max_pos_abs = 0.0
    max_vel_abs = 0.0
    max_force_abs = 0.0

    if mode == "aniso_bond":
        max_surf_abs = 0.0
        for tag in sorted(ref_tags & cur_tags):
            ra = ref["atoms"][tag]
            ca = cur["atoms"][tag]
            max_ref_pos_abs = max(
                max_ref_pos_abs, vec_norm(min_image_diff(ca["ref_pos"], ra["ref_pos"], box))
            )
            max_dir_abs = max(
                max_dir_abs, vec_norm([ca["direction"][k] - ra["direction"][k] for k in range(3)])
            )
            max_surf_abs = max(
                max_surf_abs,
                vec_norm(
                    [
                        ca["surface_correction"][k] - ra["surface_correction"][k]
                        for k in range(3)
                    ]
                ),
            )
            max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff(ca["pos"], ra["pos"], box)))
            max_vel_abs = max(
                max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)])
            )
            max_force_abs = max(
                max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
            )

        metrics["atom_ref_pos_abs"] = max_ref_pos_abs
        metrics["atom_dir_abs"] = max_dir_abs
        if mode == "corr_ortho":
            metrics["atom_dir2_abs"] = max_dir2_abs
        metrics["atom_surf_corr_abs"] = max_surf_abs
        metrics["atom_pos_abs"] = max_pos_abs
        metrics["atom_vel_rel"] = max_vel_abs / max(max_ref_vel, 1.0e-30)
        metrics["atom_force_rel"] = max_force_abs / max(max_ref_force, 1.0e-30)
    else:
        max_ref_pk_inv = max(vec_norm(a["pk_inv"]) for a in ref["atoms"].values())
        max_ref_k_inv = max(vec_norm(a["k_inv"]) for a in ref["atoms"].values())
        max_ref_st = max(abs(a["shape_trace"]) for a in ref["atoms"].values())

        max_dir2_abs = 0.0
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
            max_dir_abs = max(
                max_dir_abs, vec_norm([ca["direction"][k] - ra["direction"][k] for k in range(3)])
            )
            if mode == "corr_ortho":
                max_dir2_abs = max(
                    max_dir2_abs,
                    vec_norm([ca["direction2"][k] - ra["direction2"][k] for k in range(3)]),
                )
            max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff(ca["pos"], ra["pos"], box)))
            max_vel_abs = max(
                max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)])
            )
            max_force_abs = max(
                max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
            )
            max_dg_abs = max(
                max_dg_abs, vec_norm([ca["def_grad"][k] - ra["def_grad"][k] for k in range(9)])
            )
            max_pk_abs = max(
                max_pk_abs, vec_norm([ca["pk_inv"][k] - ra["pk_inv"][k] for k in range(9)])
            )
            max_ki_abs = max(
                max_ki_abs, vec_norm([ca["k_inv"][k] - ra["k_inv"][k] for k in range(9)])
            )
            max_st_abs = max(max_st_abs, abs(ca["shape_trace"] - ra["shape_trace"]))
            if ca["valid"] != ra["valid"]:
                valid_atom_mismatch += 1

        metrics["valid_mismatch"] = float(valid_step_mismatch + valid_atom_mismatch)
        metrics["f_dev_l2_rel"] = max_f_dev_rel
        metrics["pk_inv_l2_rel"] = max_pk_inv_rel
        metrics["atom_ref_pos_abs"] = max_ref_pos_abs
        metrics["atom_dir_abs"] = max_dir_abs
        if mode == "corr_ortho":
            metrics["atom_dir2_abs"] = max_dir2_abs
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
    panel_specs = [
        (
            "aniso_bond",
            "peri_aniso (PeriAnisoAtom::direction + migration)",
            TOL_ANISO,
            [
                ("atom_count", "count"),
                ("family_entries", "family"),
                ("momentum_delta", "mom Δ"),
                ("ke_rel", "KE rel"),
                ("force_l2_rel", "F L2 rel"),
                ("atom_ref_pos_abs", "ref_pos"),
                ("atom_dir_abs", "dir d(X)"),
                ("atom_surf_corr_abs", "surf_corr"),
                ("atom_pos_abs", "pos"),
                ("atom_vel_rel", "vel rel"),
                ("atom_force_rel", "force rel"),
            ],
        ),
        (
            "corr_ti",
            "peri_corr TI (PeriCorrAtom::direction + migration)",
            TOL_CORR,
            [
                ("atom_count", "count"),
                ("family_entries", "family"),
                ("valid_mismatch", "valid"),
                ("momentum_delta", "mom Δ"),
                ("ke_rel", "KE rel"),
                ("atom_ref_pos_abs", "ref_pos"),
                ("atom_dir_abs", "dir d(X)"),
                ("atom_pos_abs", "pos"),
                ("atom_vel_rel", "vel rel"),
                ("atom_force_rel", "force rel"),
                ("atom_def_grad_abs", "def_grad"),
                ("atom_pk_inv_rel", "pk_inv rel"),
                ("atom_k_inv_rel", "k_inv rel"),
                ("atom_shape_trace_rel", "tr(K) rel"),
            ],
        ),
        (
            "corr_ortho",
            "peri_corr orthotropic (direction + direction2 + migration)",
            TOL_CORR_ORTHO,
            [
                ("atom_count", "count"),
                ("family_entries", "family"),
                ("valid_mismatch", "valid"),
                ("momentum_delta", "mom Δ"),
                ("ke_rel", "KE rel"),
                ("ghost_dir_abs", "ghost d1"),
                ("ghost_dir2_abs", "ghost d2"),
                ("atom_dir_abs", "dir d1(X)"),
                ("atom_dir2_abs", "dir d2(X)"),
                ("atom_pos_abs", "pos"),
                ("atom_vel_rel", "vel rel"),
                ("atom_force_rel", "force rel"),
                ("atom_def_grad_abs", "def_grad"),
                ("atom_pk_inv_rel", "pk_inv rel"),
            ],
        ),
    ]

    width = 0.25
    floor = 1.0e-18
    fig, axes = plt.subplots(1, 3, figsize=(21.0, 5.4), sharey=True)

    for ax, (cname, title, tol_map, keys) in zip(axes, panel_specs):
        comps = case_comparisons[cname]
        labels = [lbl for _, lbl in keys]
        x = np.arange(len(keys))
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

        tols = [max(tol_map[k], floor) for k, _ in keys]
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
        ax.set_title(title)
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.8)

    axes[0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "Spatially varying anisotropic direction field 1/2/4/8-rank MPI decomposition invariance (16×16×16, 400 steps)",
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

    with tempfile.TemporaryDirectory(prefix="peri-aniso-mpi-") as tmp:
        tmp_path = Path(tmp)
        for cname, mode, drift_vel, dt, steps in CASES:
            if mode == "aniso_bond":
                tol_map = TOL_ANISO
            elif mode == "corr_ortho":
                tol_map = TOL_CORR_ORTHO
            else:
                tol_map = TOL_CORR
            print(f"\n=== {cname} (mode={mode}, drift={drift_vel}, dt={dt}, steps={steps}) ===")
            results = {}
            for tag, ranks, grid in decompositions:
                state_dir = tmp_path / f"{cname}_state_{tag}"
                cfg_path = tmp_path / f"{cname}_config_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, mode, drift_vel, dt, steps, state_dir),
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
                atoms, duplicate_tags = load_atom_states(state_dir, ranks, mode)
                last_step = max(samples.keys())
                n_migrated = samples[last_step]["n_migrated"]
                n_ghosts = samples[last_step]["n_ghosts"]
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
                    "n_ghosts": n_ghosts,
                }
                print(
                    f"  ran {cname}/{tag} ({grid[0]}x{grid[1]}x{grid[2]}, {ranks} rank(s)) in {wall_s:.2f}s: "
                    f"n_atoms={setup['n_atoms']} family={setup['family_entries']} "
                    f"n_valid={setup['n_valid']} n_ghosts={n_ghosts} n_migrated={n_migrated}"
                )

            ref = results["n1"]
            last_step = max(ref["samples"].keys())
            ref_last = ref["samples"][last_step]

            max_norm_err, dir_stds = direction_field_spread(ref["atoms"], "direction")
            if max_norm_err > 1.0e-14 or min(dir_stds) < 0.25:
                raise SystemExit(
                    f"{cname} direction field not unit-length or not genuinely 3-D varying: "
                    f"max_norm_err={max_norm_err:.3e}, stds={dir_stds}"
                )
            max_norm2_err = None
            dir2_stds = None
            max_ortho_err = None
            if mode == "corr_ortho":
                max_norm2_err, dir2_stds = direction_field_spread(ref["atoms"], "direction2")
                max_ortho_err = frame_orthogonality_err(ref["atoms"])
                if max_norm2_err > 1.0e-14 or min(dir2_stds) < 0.25 or max_ortho_err > 1.0e-14:
                    raise SystemExit(
                        f"{cname} direction2 field not orthonormal or not genuinely 3-D varying: "
                        f"max_norm2_err={max_norm2_err:.3e}, stds={dir2_stds}, "
                        f"max_ortho_err={max_ortho_err:.3e}"
                    )

            if not (
                ref["setup"]["n_atoms"] == 4096
                and ref["setup"]["n_valid"] == 4096
                and ref_last["n_valid"] == 4096
                and ref_last["max_disp"] > 1.0e-4
                and ref_last["force_l2"] > 0.0
                and ref_last["ke"] > 0.0
            ):
                raise SystemExit(
                    f"{cname} reference run did not exercise non-trivial dynamics: "
                    f"{ref['setup']} {ref_last}"
                )

            for tag in compare_tags:
                if results[tag]["n_migrated"] <= 0:
                    raise SystemExit(
                        f"{cname}/{tag} expected cross-rank migration > 0, got {results[tag]['n_migrated']}"
                    )
                if results[tag]["n_ghosts"] <= 0:
                    raise SystemExit(
                        f"{cname}/{tag} expected ghost halo atoms > 0, got {results[tag]['n_ghosts']}"
                    )

            p0_ref = ref["samples"][min(ref["samples"].keys())]["p"]
            ref_p_drift = max(
                vec_norm([s["p"][k] - p0_ref[k] for k in range(3)])
                for s in ref["samples"].values()
            )
            case_passed = ref_p_drift <= tol_map["momentum_drift"]
            print(f"\n--- {cname} MPI decomposition invariance ({host}, {arch}) ---")
            print(
                f"  direction field unit error <= {max_norm_err:.3e}, "
                f"component stds = [{dir_stds[0]:.3f}, {dir_stds[1]:.3f}, {dir_stds[2]:.3f}]"
            )
            if mode == "corr_ortho":
                print(
                    f"  direction2 field unit error <= {max_norm2_err:.3e}, "
                    f"max |d1.d2| <= {max_ortho_err:.3e}, "
                    f"component stds = [{dir2_stds[0]:.3f}, {dir2_stds[1]:.3f}, {dir2_stds[2]:.3f}]"
                )
            print(
                f"  {'PASS' if ref_p_drift <= tol_map['momentum_drift'] else 'FAIL'} "
                f"n1 momentum_drift: {ref_p_drift:.3e} <= {tol_map['momentum_drift']:.3e}"
            )

            comparisons = {}
            for tag in compare_tags:
                metrics = compare_against_ref(ref, results[tag], mode)
                comparisons[tag] = metrics
                print(
                    f"\n[{cname} {tag} ({results[tag]['grid'][0]}x{results[tag]['grid'][1]}x{results[tag]['grid'][2]}) "
                    f"vs n1 (1x1x1), migrated={results[tag]['n_migrated']}]"
                )
                for key, tol in tol_map.items():
                    val = metrics[key]
                    ok = val <= tol
                    case_passed = case_passed and ok
                    print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

            all_passed = all_passed and case_passed
            case_comparisons[cname] = comparisons
            case_entry = {
                "mode": mode,
                "passed": case_passed,
                "drift_vel": drift_vel,
                "dt": dt,
                "steps": steps,
                "direction_unit_err": max_norm_err,
                "direction_component_stds": [round(s, 6) for s in dir_stds],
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
                        "n_ghosts": r["n_ghosts"],
                        "n_migrated": r["n_migrated"],
                    }
                    for tag, r in results.items()
                },
                "comparisons": comparisons,
            }
            if mode == "corr_ortho":
                case_entry["direction2_unit_err"] = max_norm2_err
                case_entry["direction2_component_stds"] = [round(s, 6) for s in dir2_stds]
                case_entry["frame_orthogonality_err"] = max_ortho_err
            cases_report[cname] = case_entry

    if not args.no_plot:
        plot_path = maybe_plot(case_comparisons, all_passed)
        if plot_path:
            print(f"\nwrote {plot_path.relative_to(REPO)}")

    if args.report:
        report = {
            "host": host,
            "arch": arch,
            "passed": all_passed,
            "tolerances": {
                "aniso_bond": TOL_ANISO,
                "corr_ti": TOL_CORR,
                "corr_ortho": TOL_CORR_ORTHO,
            },
            "cases": cases_report,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.report}")

    if not all_passed:
        raise SystemExit("ANISOTROPIC MPI DECOMPOSITION INVARIANCE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
