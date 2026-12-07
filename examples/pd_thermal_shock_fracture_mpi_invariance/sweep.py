#!/usr/bin/env python3
"""1/2/4/8-rank (1x1x1, 2x1x1, 2x2x1, 2x2x2) MPI decomposition invariance gate
for coupled transient thermal-shock fracture (PeriThermalPlugin +
PeriThermoMechPlugin + PeriStatePlugin via ThermoMechDefaultPlugins).

Runs a 3-D brittle thermoelastic slab (nu = 0.22 != 1/4, traction-free x,
periodic y/z) with a surface edge pre-flaw along the y = 0.008 m MPI rank cut
meeting the x = 0.008 m MPI rank cut (and spanning the z = 0.008 m rank cut in
2x2x2), quenched at x = 0 via a FixedLayer Dirichlet collar (spanning multiple
ranks in 2x2x1 and 2x2x2).

Compares multi-rank decompositions against 1x1x1 across four scenarios:
  - current:                    16x16x8  (2048 pts), ntypes=1, DamageWeightedVolume::Current,
                                constant k, stationary, every=1/check=false, 1x1x1 / 2x1x1 / 2x2x1
  - reference:                  16x16x8  (2048 pts), ntypes=1, DamageWeightedVolume::Reference,
                                constant k, stationary, every=1/check=false, 1x1x1 / 2x1x1 / 2x2x1
  - migrating_current_kt:       16x16x16 (4096 pts), ntypes=1, DamageWeightedVolume::Current,
                                ConductivityLaw::Linear k(T), drift_vel=[180,220,200] m/s,
                                every=1/check=false, 1x1x1 / 2x1x1 / 2x2x1 / 2x2x2 (8-rank z-split)
  - multimat_tabulated_rebuild: 16x16x16 (4096 pts), ntypes=2 with interface override at z=0.008 m,
                                DamageWeightedVolume::Current, ConductivityLaw::Tabulated k(T),
                                drift_vel=[180,220,200] m/s, displacement-triggered every=0/check=true
                                neighbor rebuilds, 1x1x1 / 2x1x1 / 2x2x1 / 2x2x2 (8-rank z-split)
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
EXAMPLE = "pd_thermal_shock_fracture_mpi_invariance"
BASE_CONFIG = HERE / "config.toml"
PLOTS_DIR = HERE / "plots"

CASES = [
    {
        "name": "current",
        "dwv_mode": "current",
        "z_high": 0.008,
        "drift_vel": [0.0, 0.0, 0.0],
        "conductivity": {"law": "constant", "k0": 2.196e7},
        "multimat": False,
        "neighbor_every": 1,
        "neighbor_check": False,
        "decomps": ("n1", "n2", "n4"),
    },
    {
        "name": "reference",
        "dwv_mode": "reference",
        "z_high": 0.008,
        "drift_vel": [0.0, 0.0, 0.0],
        "conductivity": {"law": "constant", "k0": 2.196e7},
        "multimat": False,
        "neighbor_every": 1,
        "neighbor_check": False,
        "decomps": ("n1", "n2", "n4"),
    },
    {
        "name": "migrating_current_kt",
        "dwv_mode": "current",
        "z_high": 0.016,
        "drift_vel": [180.0, 220.0, 200.0],
        "conductivity": {"law": "linear", "k0": 2.55e7, "b": 0.004, "t_ref": 300.0},
        "multimat": False,
        "neighbor_every": 1,
        "neighbor_check": False,
        "decomps": ("n1", "n2", "n4", "n8"),
    },
    {
        "name": "multimat_tabulated_rebuild",
        "dwv_mode": "current",
        "z_high": 0.016,
        "drift_vel": [180.0, 220.0, 200.0],
        "conductivity": {
            "law": "per_material",
            "k_fallback": 2.45e7,
            "materials": [
                {
                    "material": "brittle_stiff",
                    "law": "tabulated",
                    "temperatures": [220.0, 250.0, 275.0, 300.0, 330.0],
                    "conductivities": [1.50e7, 1.80e7, 2.15e7, 2.30e7, 2.45e7],
                },
                {
                    "material": "brittle_compliant",
                    "law": "linear",
                    "k0": 1.65e7,
                    "b": 0.0045,
                    "t_ref": 300.0,
                },
            ],
        },
        "multimat": True,
        "neighbor_every": 0,
        "neighbor_check": True,
        "decomps": ("n1", "n2", "n4", "n8"),
    },
]
MODES = tuple(case["name"] for case in CASES)

DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]
DECOMP_BY_TAG = {tag: (tag, ranks, grid) for tag, ranks, grid in DECOMPOSITIONS}

# Stated pass bands (never relaxed): exact 0 on discrete bond-breakage and topology
# invariants, floating-point associativity floor on continuous per-atom and
# trajectory fields.
TOL = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "atom_type_mismatch": 0.0,
    "family_entries": 0.0,
    "notch_severed_mismatch": 0.0,
    "fixed_layer_count_mismatch": 0.0,
    "broken_bonds_mismatch": 0.0,
    "broken_iface_mismatch": 0.0,
    "atom_broken_bonds_mismatch": 0.0,
    "atom_broken_hash_mismatch": 0.0,
    "ghost_th_err": 1.0e-15,
    "ghost_k_rel_err": 1.0e-14,
    "fixed_clamp_err": 1.0e-12,
    "momentum_drift": 1.0e-11,
    "momentum_delta": 1.0e-11,
    "t_min_abs": 1.0e-11,
    "t_max_abs": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "ke_rel": 1.0e-10,
    "theta_l2_rel": 1.0e-10,
    "force_l2_rel": 1.0e-10,
    "atom_damage_abs": 1.0e-14,
    "atom_weighted_volume_rel": 1.0e-12,
    "atom_intact_weighted_volume_rel": 1.0e-12,
    "atom_surf_dil_rel": 1.0e-12,
    "atom_surf_dev_rel": 1.0e-12,
    "atom_thermal_stretch_abs": 1.0e-13,
    "atom_temp_abs": 1.0e-10,
    "atom_cond_rel": 1.0e-11,
    "atom_heat_cap_rel": 1.0e-14,
    "atom_heat_rate_rel": 1.0e-10,
    "atom_inelastic_theta_rel": 1.0e-10,
    "atom_theta_rel": 1.0e-10,
    "atom_pos_abs": 1.0e-12,
    "atom_vel_rel": 1.0e-10,
    "atom_force_rel": 1.0e-10,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) ntypes=(\d+) family_entries=(\d+) notch_severed=(\d+) "
    r"fixed_layer_count=(\d+) dwv_mode=(\w+) s0=([-+0-9.eE]+) dt_th_ratio=([-+0-9.eE]+) "
    r"lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) lz=([-+0-9.eE]+) dt=([-+0-9.eE]+) steps=(\d+)"
)

SAMPLE_RE = re.compile(
    r"SAMPLE step=(\d+) t=([-+0-9.eE]+) n_atoms=(\d+) broken_bonds=(\d+) "
    r"broken_x_gt_half=(\d+) broken_iface=(\d+) broken_mat0=(\d+) broken_mat1=(\d+) "
    r"tip_x=([-+0-9.eE]+) sum_damage=([-+0-9.eE]+) "
    r"max_damage=([-+0-9.eE]+) min_wv_ratio=([-+0-9.eE]+) t_min=([-+0-9.eE]+) "
    r"t_max=([-+0-9.eE]+) t_rms=([-+0-9.eE]+) k_min=([-+0-9.eE]+) k_max=([-+0-9.eE]+) "
    r"heat_rate_l2=([-+0-9.eE]+) "
    r"ke=([-+0-9.eE]+) px=([-+0-9.eE]+) py=([-+0-9.eE]+) pz=([-+0-9.eE]+) "
    r"theta_l2=([-+0-9.eE]+) force_l2=([-+0-9.eE]+) max_disp=([-+0-9.eE]+) "
    r"ghost_th_err=([-+0-9.eE]+) ghost_k_rel_err=([-+0-9.eE]+) min_ghost_th_stretch=([-+0-9.eE]+) "
    r"fixed_clamp_err=([-+0-9.eE]+) n_migrated=(\d+) n_migrated_damaged=(\d+) "
    r"rebuilds_min=(\d+) rebuilds_max=(\d+) asymmetric_bonds=(\d+) all_finite=(true|false)"
)


def run_cmd(cmd, *, timeout=600):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


MULTIMAT_BLOCK = """\
[[dev_soil_peri.materials]]
name = "brittle_stiff"
youngs_mod = 72.0e9
poisson_ratio = 0.22
density = 2440.0
critical_stretch = 5.65e-4

[[dev_soil_peri.materials]]
name = "brittle_compliant"
youngs_mod = 54.0e9
poisson_ratio = 0.29
density = 2150.0
critical_stretch = 5.75e-4

[[dev_soil_peri.interfaces]]
material_a = "brittle_stiff"
material_b = "brittle_compliant"
critical_stretch = 5.62e-4

[[dev_soil_peri.lattice]]
material = "brittle_stiff"
min = [0.0, 0.0, 0.0]
max = [0.016, 0.016, 0.008]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "brittle_compliant"
min = [0.0, 0.0, 0.008]
max = [0.016, 0.016, 0.016]
spacing = 0.001"""


def make_config(base_text, grid, case, state_dir):
    px, py, pz = grid
    dwv_mode = case["dwv_mode"]
    z_high = case["z_high"]
    drift_vel = case["drift_vel"]
    cond = case["conductivity"]
    multimat = case["multimat"]
    neighbor_every = case["neighbor_every"]
    neighbor_check = "true" if case["neighbor_check"] else "false"

    text = base_text
    text, c1 = re.subn(r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", text, count=1)
    text, c2 = re.subn(r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", text, count=1)
    text, c3 = re.subn(r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", text, count=1)
    text, c4 = re.subn(
        r"(?m)^z_high\s*=\s*[-+0-9.eE]+\s*$", f"z_high = {z_high}", text, count=1
    )
    text, c5 = re.subn(
        r"(?m)^every\s*=\s*\d+\s*$", f"every = {neighbor_every}", text, count=1
    )
    text, c6 = re.subn(
        r"(?m)^check\s*=\s*(?:true|false)\s*$", f"check = {neighbor_check}", text, count=1
    )
    text, c7 = re.subn(
        r"(?m)^slab_z\s*=\s*[-+0-9.eE]+\s*$", f"slab_z = {z_high}", text, count=1
    )
    text, c8 = re.subn(
        r'(?m)^damage_weighted_volume\s*=\s*"[^"]*"\s*$',
        f'damage_weighted_volume = "{dwv_mode}"',
        text,
        count=1,
    )
    text, c9 = re.subn(
        r"(?m)^drift_vel\s*=\s*\[[^\]]*\](?:\s*#.*)?$",
        f"drift_vel = [{drift_vel[0]}, {drift_vel[1]}, {drift_vel[2]}]",
        text,
        count=1,
    )
    text, c10 = re.subn(
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{str(state_dir).replace(os.sep, "/")}"',
        text,
        count=1,
    )
    if (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10) != (1,) * 10:
        raise SystemExit(
            f"failed to substitute config fields: {(c1, c2, c3, c4, c5, c6, c7, c8, c9, c10)}"
        )

    if multimat:
        text, cm = re.subn(
            r"(?s)\[\[dev_soil_peri\.materials\]\].*?spacing = 0\.001",
            MULTIMAT_BLOCK,
            text,
            count=1,
        )
        if cm != 1:
            raise SystemExit(f"failed to substitute multimat materials/lattice block: {cm}")
    else:
        text, cl = re.subn(
            r"(?m)^max\s*=\s*\[0\.016,\s*0\.016,\s*[-+0-9.eE]+\]\s*$",
            f"max = [0.016, 0.016, {z_high}]",
            text,
            count=1,
        )
        if cl != 1:
            raise SystemExit(f"failed to substitute lattice max: {cl}")

    if cond["law"] == "linear":
        k0 = cond["k0"]
        b = cond["b"]
        t_ref = cond["t_ref"]
        text, ck = re.subn(
            r"(?m)^conductivity\s*=\s*[-+0-9.eE]+\s*$",
            f"conductivity = {k0}",
            text,
            count=1,
        )
        if ck != 1:
            raise SystemExit(f"failed to substitute conductivity: {ck}")
        text += (
            "\n[peri_thermal.conductivity_law]\n"
            'law = "linear"\n'
            f"k0 = {k0}\n"
            f"b = {b}\n"
            f"t_ref = {t_ref}\n"
        )
    elif cond["law"] == "tabulated":
        k_ref = max(cond["conductivities"])
        text, ck = re.subn(
            r"(?m)^conductivity\s*=\s*[-+0-9.eE]+\s*$",
            f"conductivity = {k_ref}",
            text,
            count=1,
        )
        if ck != 1:
            raise SystemExit(f"failed to substitute conductivity: {ck}")
        temps = ", ".join(f"{t}" for t in cond["temperatures"])
        conds = ", ".join(f"{k}" for k in cond["conductivities"])
        text += (
            "\n[peri_thermal.conductivity_law]\n"
            'law = "tabulated"\n'
            f"temperatures = [{temps}]\n"
            f"conductivities = [{conds}]\n"
        )
    elif cond["law"] == "per_material":
        k_ref = cond["k_fallback"]
        text, ck = re.subn(
            r"(?m)^conductivity\s*=\s*[-+0-9.eE]+\s*$",
            f"conductivity = {k_ref}",
            text,
            count=1,
        )
        if ck != 1:
            raise SystemExit(f"failed to substitute conductivity: {ck}")
        for entry in cond["materials"]:
            mat = entry["material"]
            if entry["law"] == "linear":
                text += (
                    "\n[[peri_thermal.material_conductivity_laws]]\n"
                    f'material = "{mat}"\n'
                    'law = "linear"\n'
                    f"k0 = {entry['k0']}\n"
                    f"b = {entry['b']}\n"
                    f"t_ref = {entry['t_ref']}\n"
                )
            elif entry["law"] == "tabulated":
                temps = ", ".join(f"{t}" for t in entry["temperatures"])
                conds = ", ".join(f"{k}" for k in entry["conductivities"])
                text += (
                    "\n[[peri_thermal.material_conductivity_laws]]\n"
                    f'material = "{mat}"\n'
                    'law = "tabulated"\n'
                    f"temperatures = [{temps}]\n"
                    f"conductivities = [{conds}]\n"
                )
            elif entry["law"] == "constant":
                text += (
                    "\n[[peri_thermal.material_conductivity_laws]]\n"
                    f'material = "{mat}"\n'
                    'law = "constant"\n'
                    f"k0 = {entry['k0']}\n"
                )
            else:
                raise SystemExit(f"unsupported per-material conductivity law: {entry['law']}")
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
        "notch_severed": int(m.group(5)),
        "fixed_layer_count": int(m.group(6)),
        "dwv_mode": m.group(7),
        "s0": float(m.group(8)),
        "dt_th_ratio": float(m.group(9)),
        "box": [float(m.group(10)), float(m.group(11)), float(m.group(12))],
        "dt": float(m.group(13)),
        "steps": int(m.group(14)),
    }

    samples = {}
    for sm in SAMPLE_RE.finditer(output):
        step = int(sm.group(1))
        samples[step] = {
            "t": float(sm.group(2)),
            "n_atoms": int(sm.group(3)),
            "broken_bonds": int(sm.group(4)),
            "broken_x_gt_half": int(sm.group(5)),
            "broken_iface": int(sm.group(6)),
            "broken_mat0": int(sm.group(7)),
            "broken_mat1": int(sm.group(8)),
            "tip_x": float(sm.group(9)),
            "sum_damage": float(sm.group(10)),
            "max_damage": float(sm.group(11)),
            "min_wv_ratio": float(sm.group(12)),
            "t_min": float(sm.group(13)),
            "t_max": float(sm.group(14)),
            "t_rms": float(sm.group(15)),
            "k_min": float(sm.group(16)),
            "k_max": float(sm.group(17)),
            "heat_rate_l2": float(sm.group(18)),
            "ke": float(sm.group(19)),
            "p": [float(sm.group(20)), float(sm.group(21)), float(sm.group(22))],
            "theta_l2": float(sm.group(23)),
            "force_l2": float(sm.group(24)),
            "max_disp": float(sm.group(25)),
            "ghost_th_err": float(sm.group(26)),
            "ghost_k_rel_err": float(sm.group(27)),
            "min_ghost_th_stretch": float(sm.group(28)),
            "fixed_clamp_err": float(sm.group(29)),
            "n_migrated": int(sm.group(30)),
            "n_migrated_damaged": int(sm.group(31)),
            "rebuilds_min": int(sm.group(32)),
            "rebuilds_max": int(sm.group(33)),
            "asymmetric_bonds": int(sm.group(34)),
            "all_finite": sm.group(35) == "true",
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
                    "broken_bonds": int(row["broken_bonds"]),
                    "broken_hash": int(row["broken_hash"]),
                    "damage": float(row["damage"]),
                    "weighted_volume": float(row["weighted_volume"]),
                    "intact_weighted_volume": float(row["intact_weighted_volume"]),
                    "surface_dilatation": float(row["surface_dilatation"]),
                    "surface_deviatoric": float(row["surface_deviatoric"]),
                    "thermal_stretch": float(row["thermal_stretch"]),
                    "theta": float(row["theta"]),
                    "temperature": float(row["temperature"]),
                    "conductivity": float(row["conductivity"]),
                    "heat_capacity": float(row["heat_capacity"]),
                    "heat_rate": float(row["heat_rate"]),
                    "inelastic_theta": float(row["inelastic_theta"]),
                    "pos": [float(row["x"]), float(row["y"]), float(row["z"])],
                    "vel": [float(row["vx"]), float(row["vy"]), float(row["vz"])],
                    "force": [float(row["fx"]), float(row["fy"]), float(row["fz"])],
                }
    return atoms, duplicate_tags


def vec_norm(v):
    return math.sqrt(sum(c * c for c in v))


def min_image_diff_yz(a, b, box):
    d = [a[k] - b[k] for k in range(3)]
    for axis in (1, 2):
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
    metrics["fixed_layer_count_mismatch"] = float(
        abs(cur["setup"]["fixed_layer_count"] - ref["setup"]["fixed_layer_count"])
    )

    ref_tags = set(ref["atoms"].keys())
    cur_tags = set(cur["atoms"].keys())
    metrics["tag_mismatch"] = float(len(ref_tags ^ cur_tags) + cur["duplicate_tags"])

    steps = sorted(ref["samples"].keys())
    if set(cur["samples"].keys()) != set(steps):
        raise SystemExit(f"mismatched sample steps: {sorted(cur['samples'])} vs {steps}")

    p0 = cur["samples"][steps[0]]["p"]
    peak_hr_l2 = max(abs(ref["samples"][s]["heat_rate_l2"]) for s in steps)
    peak_ke = max(abs(ref["samples"][s]["ke"]) for s in steps)
    peak_theta_l2 = max(abs(ref["samples"][s]["theta_l2"]) for s in steps)
    peak_force_l2 = max(abs(ref["samples"][s]["force_l2"]) for s in steps)
    max_broken_diff = 0
    max_broken_iface_diff = 0
    max_ghost_th_err = 0.0
    max_ghost_k_rel_err = 0.0
    max_fixed_clamp_err = 0.0
    max_p_drift = 0.0
    max_p_delta = 0.0
    max_t_min_abs = 0.0
    max_t_max_abs = 0.0
    max_t_rms_rel = 0.0
    max_hr_l2_rel = 0.0
    max_ke_rel = 0.0
    max_theta_rel = 0.0
    max_force_rel = 0.0

    for step in steps:
        rs = ref["samples"][step]
        cs = cur["samples"][step]
        if not cs["all_finite"]:
            raise SystemExit(f"non-finite values detected at step {step} on {cur['tag']}")
        max_broken_diff = max(max_broken_diff, abs(cs["broken_bonds"] - rs["broken_bonds"]))
        max_broken_iface_diff = max(
            max_broken_iface_diff, abs(cs["broken_iface"] - rs["broken_iface"])
        )
        max_ghost_th_err = max(max_ghost_th_err, cs["ghost_th_err"])
        max_ghost_k_rel_err = max(max_ghost_k_rel_err, cs["ghost_k_rel_err"])
        max_fixed_clamp_err = max(max_fixed_clamp_err, cs["fixed_clamp_err"])
        max_p_drift = max(max_p_drift, vec_norm([cs["p"][k] - p0[k] for k in range(3)]))
        max_p_delta = max(max_p_delta, vec_norm([cs["p"][k] - rs["p"][k] for k in range(3)]))
        max_t_min_abs = max(max_t_min_abs, abs(cs["t_min"] - rs["t_min"]))
        max_t_max_abs = max(max_t_max_abs, abs(cs["t_max"] - rs["t_max"]))
        max_t_rms_rel = max(max_t_rms_rel, rel_diff(cs["t_rms"], rs["t_rms"]))
        max_hr_l2_rel = max(
            max_hr_l2_rel,
            abs(cs["heat_rate_l2"] - rs["heat_rate_l2"]) / max(peak_hr_l2, 1.0e-30),
        )
        max_ke_rel = max(
            max_ke_rel,
            abs(cs["ke"] - rs["ke"]) / max(peak_ke, 1.0e-30),
        )
        max_theta_rel = max(
            max_theta_rel,
            abs(cs["theta_l2"] - rs["theta_l2"]) / max(peak_theta_l2, 1.0e-30),
        )
        max_force_rel = max(
            max_force_rel,
            abs(cs["force_l2"] - rs["force_l2"]) / max(peak_force_l2, 1.0e-30),
        )

    metrics["broken_bonds_mismatch"] = float(max_broken_diff)
    metrics["broken_iface_mismatch"] = float(max_broken_iface_diff)
    metrics["ghost_th_err"] = max_ghost_th_err
    metrics["ghost_k_rel_err"] = max_ghost_k_rel_err
    metrics["fixed_clamp_err"] = max_fixed_clamp_err
    metrics["momentum_drift"] = max_p_drift
    metrics["momentum_delta"] = max_p_delta
    metrics["t_min_abs"] = max_t_min_abs
    metrics["t_max_abs"] = max_t_max_abs
    metrics["t_rms_rel"] = max_t_rms_rel
    metrics["heat_rate_l2_rel"] = max_hr_l2_rel
    metrics["ke_rel"] = max_ke_rel
    metrics["theta_l2_rel"] = max_theta_rel
    metrics["force_l2_rel"] = max_force_rel

    max_ref_vel = max(vec_norm(a["vel"]) for a in ref["atoms"].values())
    max_ref_force = max(vec_norm(a["force"]) for a in ref["atoms"].values())
    max_ref_theta = max(abs(a["theta"]) for a in ref["atoms"].values())
    max_ref_wv = max(abs(a["weighted_volume"]) for a in ref["atoms"].values())
    max_ref_iwv = max(abs(a["intact_weighted_volume"]) for a in ref["atoms"].values())
    max_ref_sdil = max(abs(a["surface_dilatation"]) for a in ref["atoms"].values())
    max_ref_sdev = max(abs(a["surface_deviatoric"]) for a in ref["atoms"].values())
    max_ref_hr = max(abs(a["heat_rate"]) for a in ref["atoms"].values())
    max_ref_cond = max(abs(a["conductivity"]) for a in ref["atoms"].values())
    max_ref_hcap = max(abs(a["heat_capacity"]) for a in ref["atoms"].values())
    max_ref_inel = max(abs(a["inelastic_theta"]) for a in ref["atoms"].values())

    type_mismatch = 0
    broken_mismatch = 0
    hash_mismatch = 0
    max_damage_abs = 0.0
    max_th_abs = 0.0
    max_wv_abs = 0.0
    max_iwv_abs = 0.0
    max_sdil_abs = 0.0
    max_sdev_abs = 0.0
    max_theta_abs = 0.0
    max_temp_abs = 0.0
    max_cond_abs = 0.0
    max_hcap_abs = 0.0
    max_hr_abs = 0.0
    max_inel_abs = 0.0
    max_pos_abs = 0.0
    max_vel_abs = 0.0
    max_force_abs = 0.0

    for tag in sorted(ref_tags & cur_tags):
        ra = ref["atoms"][tag]
        ca = cur["atoms"][tag]
        if ca["atom_type"] != ra["atom_type"]:
            type_mismatch += 1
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
        max_sdil_abs = max(
            max_sdil_abs, abs(ca["surface_dilatation"] - ra["surface_dilatation"])
        )
        max_sdev_abs = max(
            max_sdev_abs, abs(ca["surface_deviatoric"] - ra["surface_deviatoric"])
        )
        max_theta_abs = max(max_theta_abs, abs(ca["theta"] - ra["theta"]))
        max_temp_abs = max(max_temp_abs, abs(ca["temperature"] - ra["temperature"]))
        max_cond_abs = max(max_cond_abs, abs(ca["conductivity"] - ra["conductivity"]))
        max_hcap_abs = max(max_hcap_abs, abs(ca["heat_capacity"] - ra["heat_capacity"]))
        max_hr_abs = max(max_hr_abs, abs(ca["heat_rate"] - ra["heat_rate"]))
        max_inel_abs = max(max_inel_abs, abs(ca["inelastic_theta"] - ra["inelastic_theta"]))
        max_pos_abs = max(max_pos_abs, vec_norm(min_image_diff_yz(ca["pos"], ra["pos"], box)))
        max_vel_abs = max(max_vel_abs, vec_norm([ca["vel"][k] - ra["vel"][k] for k in range(3)]))
        max_force_abs = max(
            max_force_abs, vec_norm([ca["force"][k] - ra["force"][k] for k in range(3)])
        )

    metrics["atom_type_mismatch"] = float(type_mismatch)
    metrics["atom_broken_bonds_mismatch"] = float(broken_mismatch)
    metrics["atom_broken_hash_mismatch"] = float(hash_mismatch)
    metrics["atom_damage_abs"] = max_damage_abs
    metrics["atom_thermal_stretch_abs"] = max_th_abs
    metrics["atom_weighted_volume_rel"] = max_wv_abs / max(max_ref_wv, 1.0e-30)
    metrics["atom_intact_weighted_volume_rel"] = max_iwv_abs / max(max_ref_iwv, 1.0e-30)
    metrics["atom_surf_dil_rel"] = max_sdil_abs / max(max_ref_sdil, 1.0e-30)
    metrics["atom_surf_dev_rel"] = max_sdev_abs / max(max_ref_sdev, 1.0e-30)
    metrics["atom_theta_rel"] = max_theta_abs / max(max_ref_theta, 1.0e-30)
    metrics["atom_temp_abs"] = max_temp_abs
    metrics["atom_cond_rel"] = max_cond_abs / max(max_ref_cond, 1.0e-30)
    metrics["atom_heat_cap_rel"] = max_hcap_abs / max(max_ref_hcap, 1.0e-30)
    metrics["atom_heat_rate_rel"] = max_hr_abs / max(max_ref_hr, 1.0e-30)
    metrics["atom_inelastic_theta_rel"] = max_inel_abs / max(max_ref_inel, 1.0e-30)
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
        ("atom_type_mismatch", "type"),
        ("broken_bonds_mismatch", "broken"),
        ("broken_iface_mismatch", "iface brk"),
        ("atom_broken_hash_mismatch", "bond hash"),
        ("ghost_th_err", "ghost ε_th"),
        ("ghost_k_rel_err", "ghost k rel"),
        ("fixed_clamp_err", "clamp"),
        ("atom_damage_abs", "damage"),
        ("atom_weighted_volume_rel", "m rel"),
        ("atom_surf_dil_rel", "g_dil rel"),
        ("atom_thermal_stretch_abs", "ε_th"),
        ("atom_temp_abs", "T [K]"),
        ("atom_cond_rel", "k(T) rel"),
        ("atom_heat_cap_rel", "ρc rel"),
        ("atom_heat_rate_rel", "q̇ rel"),
        ("atom_inelastic_theta_rel", "θ_inel rel"),
        ("atom_theta_rel", "θ rel"),
        ("atom_pos_abs", "pos"),
        ("atom_vel_rel", "vel rel"),
        ("atom_force_rel", "force rel"),
        ("momentum_delta", "mom Δ"),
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
        "current": "Current, const k, stationary (16×16×8)",
        "reference": "Reference, const k, stationary (16×16×8)",
        "migrating_current_kt": "Current, Linear k(T), migrating (16×16×16, 8-rank)",
        "multimat_tabulated_rebuild": "2-mat per-mat k(T), check=true rebuild (16×16×16, 8-rank)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), sharey=True)
    axes_flat = axes.ravel()
    for ax, case in zip(axes_flat, CASES):
        mode = case["name"]
        decomp_tags = case["decomps"]
        comps = mode_comparisons[mode]
        compare_tags = [t for t in decomp_tags if t != "n1" and t in comps]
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
        ax.set_xticks(x, labels, rotation=36, ha="right")
        ax.set_title(panel_titles.get(mode, mode))
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8.0)

    axes[0, 0].set_ylabel("max discrepancy vs 1×1×1 reference")
    axes[1, 0].set_ylabel("max discrepancy vs 1×1×1 reference")
    fig.suptitle(
        "Coupled thermal-shock fracture 1/2/4/8-rank MPI invariance (PeriThermal + PeriThermoMech + PeriState)",
        fontsize=11.5,
    )
    axes_flat[-1].text(
        0.99,
        0.95,
        "PASS" if passed else "FAIL",
        transform=axes_flat[-1].transAxes,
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
    with tempfile.TemporaryDirectory(prefix="peri-ts-fracture-mpi-", dir=tmp_base) as tmp:
        tmp_path = Path(tmp)
        for case in CASES:
            mode = case["name"]
            dwv_mode = case["dwv_mode"]
            z_high = case["z_high"]
            drift_vel = case["drift_vel"]
            cond = case["conductivity"]
            multimat = case["multimat"]
            neighbor_every = case["neighbor_every"]
            neighbor_check = case["neighbor_check"]
            case_decomp_tags = case["decomps"]

            decomp_tags = [
                t
                for t in case_decomp_tags
                if args.max_ranks is None or DECOMP_BY_TAG[t][1] <= args.max_ranks
            ]
            if not any(t != "n1" for t in decomp_tags):
                raise SystemExit(
                    "--max-ranks must be at least 2 to compare multi-rank runs against n1"
                )
            if cond["law"] == "linear":
                kt_desc = f"linear(k0={cond['k0']:.3e},b={cond['b']},t_ref={cond['t_ref']})"
            elif cond["law"] == "tabulated":
                kt_desc = f"tabulated({len(cond['temperatures'])} pts)"
            elif cond["law"] == "per_material":
                kt_desc = "per_material(" + "+".join(
                    f"{e['material']}:{e['law']}" for e in cond["materials"]
                ) + ")"
            else:
                kt_desc = "constant"
            print(
                f"\n=== scenario: {mode} (ntypes={2 if multimat else 1}, dwv={dwv_mode}, "
                f"z_high={z_high}, k={kt_desc}, every={neighbor_every}, check={neighbor_check}, "
                f"drift={drift_vel}) ==="
            )
            runs = {}
            for tag in decomp_tags:
                _, ranks, grid = DECOMP_BY_TAG[tag]
                state_dir = tmp_path / f"{mode}_{tag}_state"
                cfg_path = tmp_path / f"{mode}_{tag}.toml"
                cfg_path.write_text(
                    make_config(base_text, grid, case, state_dir),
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
                    f"x>half={last_s['broken_x_gt_half']} iface={first_s['broken_iface']}->{last_s['broken_iface']} "
                    f"tip_x={last_s['tip_x']*1e3:.2f}mm "
                    f"max_dmg={last_s['max_damage']:.4f} min_wv_ratio={last_s['min_wv_ratio']:.4f} "
                    f"T=[{last_s['t_min']:.2f},{last_s['t_max']:.2f}]K "
                    f"k=[{last_s['k_min']:.3e},{last_s['k_max']:.3e}] "
                    f"mig={last_s['n_migrated']}({last_s['n_migrated_damaged']}dmg) "
                    f"rebuilds={last_s['rebuilds_min']}/{last_s['rebuilds_max']} "
                    f"ghost_th={last_s['ghost_th_err']:.2e} ghost_k={last_s['ghost_k_rel_err']:.2e} "
                    f"clamp={last_s['fixed_clamp_err']:.2e} asym={last_s['asymmetric_bonds']}"
                )

            ref = runs["n1"]
            ref_steps = sorted(ref["samples"].keys())
            ref_first = ref["samples"][ref_steps[0]]
            ref_last = ref["samples"][ref_steps[-1]]
            compare_tags = [t for t in decomp_tags if t != "n1"]

            # Physics activity guards: ensure thermal-shock fracture actively propagated
            # across x = 0.008 m, y = 0.008 m, and (for 8-rank) z = 0.008 m rank
            # boundaries, FixedLayer clamped actively, ghost thermal_stretch was non-zero,
            # Current mode reduced weighted_volume, multi-material interface bonds broke
            # dynamically, and displacement-triggered rebuilds fired dynamically.
            activity_failures = []
            if ref["setup"]["notch_severed"] <= 0:
                activity_failures.append("notch_severed == 0")
            if ref["setup"]["fixed_layer_count"] <= 0:
                activity_failures.append("fixed_layer_count == 0")
            expected_ntypes = 2 if multimat else 1
            if ref["setup"]["ntypes"] != expected_ntypes:
                activity_failures.append(
                    f"ntypes={ref['setup']['ntypes']} != expected {expected_ntypes}"
                )
            if ref["setup"]["dt_th_ratio"] >= 0.5:
                activity_failures.append(
                    f"thermal stability ratio >= 0.5 ({ref['setup']['dt_th_ratio']:.4f})"
                )
            dynamic_broken = ref_last["broken_bonds"] - ref["setup"]["notch_severed"]
            dynamic_broken_iface = ref_last["broken_iface"] - ref_first["broken_iface"]
            dynamic_broken_mat0 = ref_last["broken_mat0"] - ref_first["broken_mat0"]
            dynamic_broken_mat1 = ref_last["broken_mat1"] - ref_first["broken_mat1"]
            if ref_first["broken_bonds"] != ref["setup"]["notch_severed"]:
                activity_failures.append(
                    f"step-0 quench spalling occurred ({ref_first['broken_bonds']} != {ref['setup']['notch_severed']})"
                )
            if dynamic_broken <= 0:
                activity_failures.append(
                    f"no dynamic thermal-shock bond breakage occurred (dynamic_broken={dynamic_broken})"
                )
            if multimat:
                if dynamic_broken_iface <= 0:
                    activity_failures.append(
                        f"no dynamic multi-material interface bond breakage occurred (dynamic_broken_iface={dynamic_broken_iface})"
                    )
                if dynamic_broken_mat0 <= 0 or dynamic_broken_mat1 <= 0:
                    activity_failures.append(
                        f"dynamic breakage did not occur in both materials (mat0={dynamic_broken_mat0}, mat1={dynamic_broken_mat1})"
                    )
            if ref_last["broken_x_gt_half"] < 500:
                activity_failures.append(
                    f"insufficient broken bonds across the x = 0.008 m rank cut (broken_x_gt_half={ref_last['broken_x_gt_half']} < 500)"
                )
            if ref_last["tip_x"] <= 0.008:
                activity_failures.append(
                    f"crack tip did not propagate past x = 0.008 m rank cut (tip_x={ref_last['tip_x']:.6f})"
                )
            if ref_last["asymmetric_bonds"] != 0:
                activity_failures.append(f"asymmetric_bonds={ref_last['asymmetric_bonds']} on n1")
            if dwv_mode == "current" and ref_last["min_wv_ratio"] >= 0.95:
                activity_failures.append(
                    f"DamageWeightedVolume::Current did not reduce weighted_volume (min_wv_ratio={ref_last['min_wv_ratio']})"
                )
            for tag in compare_tags:
                min_g = runs[tag]["samples"][ref_steps[-1]]["min_ghost_th_stretch"]
                if min_g >= -1.0e-5:
                    activity_failures.append(
                        f"{tag}.min_ghost_th_stretch={min_g:.3e} did not carry active cooling thermal_stretch"
                    )
            if cond["law"] != "constant":
                k_span = (ref_last["k_max"] - ref_last["k_min"]) / max(ref_last["k_max"], 1.0e-30)
                if k_span < 0.15:
                    activity_failures.append(
                        f"ConductivityLaw::{cond['law']} did not produce >= 15% k(T) variation (span={k_span:.4f})"
                    )
            if neighbor_check and neighbor_every == 0:
                for tag in decomp_tags:
                    last_t = runs[tag]["samples"][ref_steps[-1]]
                    if last_t["rebuilds_min"] != last_t["rebuilds_max"]:
                        activity_failures.append(
                            f"{tag}.rebuilds_min ({last_t['rebuilds_min']}) != rebuilds_max ({last_t['rebuilds_max']})"
                        )
                    if last_t["rebuilds_min"] <= 1 or last_t["rebuilds_max"] >= ref["setup"]["steps"] - 1:
                        activity_failures.append(
                            f"{tag} displacement-triggered rebuild count {last_t['rebuilds_min']} not in (1, {ref['setup']['steps'] - 1})"
                        )
            if any(abs(v) > 0.0 for v in drift_vel):
                prev_mig = 0
                for tag in compare_tags:
                    last_t = runs[tag]["samples"][ref_steps[-1]]
                    if last_t["n_migrated"] <= 0:
                        activity_failures.append(f"{tag}.n_migrated == 0 under drift_vel")
                    if last_t["n_migrated_damaged"] <= 0:
                        activity_failures.append(
                            f"{tag}.n_migrated_damaged == 0 (no damaged points migrated)"
                        )
                    if last_t["n_migrated"] <= prev_mig:
                        activity_failures.append(
                            f"{tag}.n_migrated ({last_t['n_migrated']}) did not increase over previous rank count ({prev_mig})"
                        )
                    prev_mig = last_t["n_migrated"]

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
                "ntypes": ref["setup"]["ntypes"],
                "damage_weighted_volume": dwv_mode,
                "z_high": z_high,
                "drift_vel": drift_vel,
                "neighbor_every": neighbor_every,
                "neighbor_check": neighbor_check,
                "conductivity_law": dict(cond),
                "passed": mode_passed,
                "failures": mode_failures,
                "notch_severed": ref["setup"]["notch_severed"],
                "fixed_layer_count": ref["setup"]["fixed_layer_count"],
                "dt_th_ratio": ref["setup"]["dt_th_ratio"],
                "initial_broken_bonds": ref_first["broken_bonds"],
                "final_broken_bonds": ref_last["broken_bonds"],
                "dynamic_broken_bonds": dynamic_broken,
                "initial_broken_iface": ref_first["broken_iface"],
                "final_broken_iface": ref_last["broken_iface"],
                "dynamic_broken_iface": dynamic_broken_iface,
                "dynamic_broken_mat0": dynamic_broken_mat0,
                "dynamic_broken_mat1": dynamic_broken_mat1,
                "final_broken_x_gt_half": ref_last["broken_x_gt_half"],
                "final_tip_x": ref_last["tip_x"],
                "final_max_damage": ref_last["max_damage"],
                "final_min_wv_ratio": ref_last["min_wv_ratio"],
                "final_k_min": ref_last["k_min"],
                "final_k_max": ref_last["k_max"],
                "ref_rebuilds": ref_last["rebuilds_min"],
                "asymmetric_bonds_n1": ref_last["asymmetric_bonds"],
                "runs": {
                    tag: {
                        "ranks": runs[tag]["ranks"],
                        "grid": runs[tag]["grid"],
                        "wall_s": runs[tag]["wall_s"],
                        "n_atoms": runs[tag]["setup"]["n_atoms"],
                        "family_entries": runs[tag]["setup"]["family_entries"],
                        "final_broken_bonds": runs[tag]["samples"][ref_steps[-1]]["broken_bonds"],
                        "final_broken_iface": runs[tag]["samples"][ref_steps[-1]]["broken_iface"],
                        "final_broken_x_gt_half": runs[tag]["samples"][ref_steps[-1]][
                            "broken_x_gt_half"
                        ],
                        "final_tip_x": runs[tag]["samples"][ref_steps[-1]]["tip_x"],
                        "final_min_wv_ratio": runs[tag]["samples"][ref_steps[-1]]["min_wv_ratio"],
                        "final_n_migrated": runs[tag]["samples"][ref_steps[-1]]["n_migrated"],
                        "final_n_migrated_damaged": runs[tag]["samples"][ref_steps[-1]][
                            "n_migrated_damaged"
                        ],
                        "rebuilds_min": runs[tag]["samples"][ref_steps[-1]]["rebuilds_min"],
                        "rebuilds_max": runs[tag]["samples"][ref_steps[-1]]["rebuilds_max"],
                        "max_ghost_th_err": runs[tag]["samples"][ref_steps[-1]]["ghost_th_err"],
                        "max_ghost_k_rel_err": runs[tag]["samples"][ref_steps[-1]][
                            "ghost_k_rel_err"
                        ],
                        "min_ghost_th_stretch": runs[tag]["samples"][ref_steps[-1]][
                            "min_ghost_th_stretch"
                        ],
                        "max_fixed_clamp_err": runs[tag]["samples"][ref_steps[-1]][
                            "fixed_clamp_err"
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

    if args.report:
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
        raise SystemExit("COUPLED THERMAL-SHOCK FRACTURE MPI INVARIANCE GATE FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
