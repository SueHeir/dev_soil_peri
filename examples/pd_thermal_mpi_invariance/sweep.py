#!/usr/bin/env python3
"""1/2/4/8-rank MPI decomposition invariance gate for peridynamic heat conduction (peri_thermal).

Verifies four 3-D scenarios against their respective 1x1x1 serial references:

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

3. `mirror_flux_source` (11 x 16 x 16 = 2816 points on x in [0.005, 0.016] m,
   periodic y and z, free x, surface_correction = true, with a
   FixedLayerMode::Mirror collar at x <= 0.008 m [450 K] whose face plane
   coincides with the x = 0.008 m MPI domain split, a FluxLayer Neumann collar
   at x >= 0.013 m [2.5e5 W/m^2], and a non-zero spatially varying volumetric
   heat_source):
   - n1: 1x1x1 (1 rank, serial reference; all mirror partners local)
   - n2: 2x1x1 (2 ranks; rank 0 owns only collar points and requires cross-rank
     ghost mirror partners from rank 1)
   - n4: 2x2x1 (4 ranks; 2 collar-only ranks + FluxLayer and heat_source split
     across y)
   - n8: 2x2x2 (8 ranks; 4 collar-only ranks + FluxLayer and heat_source split
     across y and z with periodic y/z halos)
   Checks exact odd-reflection T(x_i) = 2*T_face - T(x_i*) across rank cuts,
   cross-rank ghost mirror activation, FluxLayer + volumetric heat_source
   invariance, and full per-atom final state agreement.

4. `migrating_mirror_flux_source` (11 x 16 x 16 = 2816 points on
   x in [0.006, 0.017] m inside a 0.020 x 0.016 x 0.016 m box, periodic y/z,
   free x, surface_correction = true, FixedLayerMode::Mirror at x <= 0.009 m,
   FluxLayer at x >= 0.014 m, spatially varying heat_capacity and heat_source,
   and uniform drift_velocity = [0.005, 0.0125, -0.010] m/s):
   - n1/n2/n4/n8 across 1x1x1, 2x1x1, 2x2x1, 2x2x2 decompositions.
   Drives repeated SOIL exchange() + borders() full rebuilds as points migrate
   across x, y, and z rank boundaries and periodic y/z faces, verifying dynamic
   FixedLayerTable rebuilds (fixed_layer_rebuilds > 1), cross-rank mirror-collar
   and FluxLayer migration, and AtomData exchange packing of non-forwarded
   heat_capacity and heat_source columns.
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

MIRROR_FLUX_SOURCE_DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
    ("n8", 8, (2, 2, 2)),
]

MIGRATING_MIRROR_FLUX_SOURCE_DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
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

# Scenario 3: FixedLayerMode::Mirror coinciding with the x = 0.008 m MPI rank
# cut (low-x ranks own ONLY collar points and require cross-rank ghost mirror
# partners from high-x ranks), paired with a FluxLayer Neumann collar on the
# high-x face and a non-zero spatially varying volumetric heat_source.
MIRROR_FLUX_SOURCE_BASE_CONFIG = """\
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
horizon = 0.003001

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.005, 0.0, 0.0]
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
face = 0.008
depth = 0.003
value = 450.0
mode = "mirror"

[[peri_thermal.flux_layers]]
axis = 0
side = "high"
face = 0.016
depth = 0.003
flux = 2.5e5

[thermal_mpi_invariance]
sample_every = 20
state_dir = ""
heat_source_amp = 4.0e7

[output]
dir = "examples/pd_thermal_mpi_invariance"

[run]
steps = 200
dt = 2.0e-3
thermo = 200
"""

# Scenario 4: Migrating-point variant combining FixedLayerMode::Mirror,
# FluxLayer, and non-forwarded spatially varying heat_capacity and heat_source.
# Points drift rigidly at drift_velocity = [0.005, 0.0125, -0.010] m/s over
# T = 0.4 s (total displacement (+2, +5, -4) mm), crossing the x = 0.010 m,
# y = 0.008 m, and z = 0.008 m MPI subdomain boundaries as well as periodic y/z
# faces. This forces repeated SOIL exchange() + borders() full rebuilds,
# exercising dynamic FixedLayerTable rebuilds after borders() and AtomData
# exchange packing of non-forwarded heat_capacity and heat_source columns.
# skin_fraction = 1.25 gives ghost_cutoff = 3.751 mm > 3.5 mm (the maximum
# distance of any mirror partner from the x = 0.010 m rank split over the full
# +2 mm x-drift) while keeping the halo compact on 2x2x2 and triggering ~18
# dynamic displacement-driven FullRebuild cycles over the 200 steps.
MIGRATING_MIRROR_FLUX_SOURCE_BASE_CONFIG = """\
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.020
y_low = 0.0
y_high = 0.016
z_low = 0.0
z_high = 0.016
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.25
bin_size = 0.0038
every = 0
check = true
sort_every = 0

[dev_soil_peri]
horizon = 0.003001

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.006, 0.0, 0.0]
max = [0.017, 0.016, 0.016]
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
face = 0.009
depth = 0.003
value = 450.0
mode = "mirror"

[[peri_thermal.flux_layers]]
axis = 0
side = "high"
face = 0.017
depth = 0.003
flux = 2.5e5

[thermal_mpi_invariance]
sample_every = 20
state_dir = ""
heat_source_amp = 4.0e7
drift_velocity = [0.005, 0.0125, -0.010]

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

TOL_MIRROR_FLUX_SOURCE = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "mirror_relation_abs": 1.0e-12,
    "t_min_abs": 1.0e-11,
    "t_max_abs": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_temp_abs": 1.0e-11,
    "atom_temp_rel": 1.0e-12,
    "atom_cond_abs": 1.0e-14,
    "atom_heat_source_abs": 1.0e-14,
    "atom_heat_rate_rel": 1.0e-11,
    "atom_surf_corr_abs": 1.0e-13,
}

TOL_MIGRATING_MIRROR_FLUX_SOURCE = {
    "atom_count": 0.0,
    "tag_mismatch": 0.0,
    "family_entries": 0.0,
    "mirror_relation_abs": 1.0e-12,
    "t_min_abs": 1.0e-11,
    "t_max_abs": 1.0e-11,
    "t_rms_rel": 1.0e-12,
    "heat_rate_l2_rel": 1.0e-11,
    "atom_ref_pos_abs": 1.0e-15,
    "atom_temp_abs": 1.0e-11,
    "atom_temp_rel": 1.0e-12,
    "atom_cond_abs": 1.0e-14,
    "atom_heat_cap_rel": 1.0e-14,
    "atom_heat_source_abs": 1.0e-14,
    "atom_heat_rate_rel": 1.0e-11,
    "atom_surf_corr_abs": 1.0e-13,
}

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) family_entries=(\d+) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) lx=([-+0-9.eE]+) ly=([-+0-9.eE]+) "
    r"lz=([-+0-9.eE]+) dt=([-+0-9.eE]+) dt_max=([-+0-9.eE]+) steps=(\d+) "
    r"energy0=([-+0-9.eE]+) t_eq=([-+0-9.eE]+)"
)

FIXED_LAYERS_RE = re.compile(r"FIXED_LAYERS any_rank_has_ghost_mirror=(true|false)")
FIXED_LAYERS_FINAL_RE = re.compile(
    r"FIXED_LAYERS_FINAL fixed_layer_rebuilds=(\d+) any_rank_has_ghost_mirror=(true|false)"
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

    fm = FIXED_LAYERS_RE.search(output)
    setup["any_rank_has_ghost_mirror"] = bool(fm and fm.group(1) == "true")
    ffm = FIXED_LAYERS_FINAL_RE.search(output)
    setup["fixed_layer_rebuilds"] = int(ffm.group(1)) if ffm else 0
    setup["final_any_rank_has_ghost_mirror"] = bool(ffm and ffm.group(2) == "true")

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
                    "pos": [
                        float(row.get("px", row["rx"])),
                        float(row.get("py", row["ry"])),
                        float(row.get("pz", row["rz"])),
                    ],
                    "temp": float(row["temp"]),
                    "cond": float(row["cond"]),
                    "heat_cap": float(row["heat_cap"]),
                    "heat_source": float(row.get("heat_source", 0.0)),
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


def mirror_layer_error(atoms, *, face=0.008, depth=0.003, value=450.0, dx=0.001):
    """Independently verify odd reflection T(x_i) = 2*value - T(x_i*) across face."""
    by_cell = {}
    for a in atoms.values():
        key = tuple(round(a["ref_pos"][k] / dx - 0.5) for k in range(3))
        by_cell[key] = a

    max_err = 0.0
    max_dev_from_face = 0.0
    n_collar = 0
    n_cross_rank = 0
    for a in atoms.values():
        x = a["ref_pos"][0]
        if face - depth <= x < face - 1.0e-12:
            xm = 2.0 * face - x
            mkey = (
                round(xm / dx - 0.5),
                round(a["ref_pos"][1] / dx - 0.5),
                round(a["ref_pos"][2] / dx - 0.5),
            )
            partner = by_cell.get(mkey)
            if partner is None:
                raise SystemExit(f"missing interior mirror partner for collar point at {a['ref_pos']}")
            expected = 2.0 * value - partner["temp"]
            max_err = max(max_err, abs(a["temp"] - expected))
            max_dev_from_face = max(max_dev_from_face, abs(a["temp"] - value))
            n_collar += 1
            if partner["rank"] != a["rank"]:
                n_cross_rank += 1
    return max_err, n_collar, n_cross_rank, max_dev_from_face


def migration_counts(
    atoms,
    *,
    grid,
    box,
    mirror_face=0.009,
    mirror_depth=0.003,
    flux_face=0.017,
    flux_depth=0.003,
):
    """Count atoms whose Cartesian MPI subdomain changed between t=0 and final step."""
    def cell_of(pos):
        return tuple(
            max(0, min(grid[k] - 1, int(math.floor(pos[k] / box[k] * grid[k]))))
            for k in range(3)
        )

    n_migrated = 0
    n_migrated_collar = 0
    n_migrated_flux = 0
    for a in atoms.values():
        c0 = cell_of(a["ref_pos"])
        c1 = cell_of(a["pos"])
        if c0 != c1:
            n_migrated += 1
            x0 = a["ref_pos"][0]
            if mirror_face - mirror_depth <= x0 <= mirror_face:
                n_migrated_collar += 1
            if flux_face - flux_depth <= x0 <= flux_face:
                n_migrated_flux += 1
    return n_migrated, n_migrated_collar, n_migrated_flux


def compare_against_ref(
    ref,
    cur,
    *,
    check_energy,
    check_fixed_layers,
    check_mirror_layer=False,
    mirror_face=0.008,
    require_all_cross_rank_mirror=True,
    check_heat_source=False,
    check_heat_cap=False,
):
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
    if check_mirror_layer:
        mirror_err, n_collar, n_cross_rank, max_dev = mirror_layer_error(
            cur["atoms"], face=mirror_face
        )
        if n_collar == 0:
            raise SystemExit("no atoms fell inside FixedLayerMode::Mirror collar")
        if cur["ranks"] > 1:
            if require_all_cross_rank_mirror and n_cross_rank != n_collar:
                raise SystemExit(
                    f"expected all {n_collar} mirror pairs to cross rank cut on {cur['tag']}, "
                    f"got {n_cross_rank}"
                )
            if not require_all_cross_rank_mirror and n_cross_rank == 0:
                raise SystemExit(
                    f"expected at least one cross-rank mirror pair on {cur['tag']}, got 0"
                )
        if max_dev <= 1.0:
            raise SystemExit(
                f"mirror collar temperatures are nearly constant (max |T - T_face| = {max_dev:.3e} K)"
            )
        metrics["mirror_relation_abs"] = mirror_err

    metrics["t_min_abs"] = max_t_min_abs
    metrics["t_max_abs"] = max_t_max_abs
    metrics["t_rms_rel"] = max_t_rms_rel
    metrics["heat_rate_l2_rel"] = max_q_l2_rel

    # Per-atom final-step comparison matched by global tag.
    max_ref_temp = max(abs(a["temp"]) for a in ref["atoms"].values())
    max_ref_hc = max(abs(a["heat_cap"]) for a in ref["atoms"].values())
    max_ref_q = max(abs(a["heat_rate"]) for a in ref["atoms"].values())

    max_ref_pos_abs = 0.0
    max_temp_abs = 0.0
    max_cond_abs = 0.0
    max_hc_abs = 0.0
    max_hs_abs = 0.0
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
        max_hc_abs = max(max_hc_abs, abs(ca["heat_cap"] - ra["heat_cap"]))
        max_hs_abs = max(max_hs_abs, abs(ca["heat_source"] - ra["heat_source"]))
        max_q_abs = max(max_q_abs, abs(ca["heat_rate"] - ra["heat_rate"]))
        max_sc_abs = max(
            max_sc_abs, vec_norm([ca["surf_corr"][k] - ra["surf_corr"][k] for k in range(3)])
        )

    metrics["atom_ref_pos_abs"] = max_ref_pos_abs
    metrics["atom_temp_abs"] = max_temp_abs
    metrics["atom_temp_rel"] = max_temp_abs / max(max_ref_temp, 1.0e-30)
    metrics["atom_cond_abs"] = max_cond_abs
    if check_heat_cap:
        metrics["atom_heat_cap_rel"] = max_hc_abs / max(max_ref_hc, 1.0e-30)
    if check_heat_source:
        metrics["atom_heat_source_abs"] = max_hs_abs
    metrics["atom_heat_rate_rel"] = max_q_abs / max(max_ref_q, 1.0e-30)
    metrics["atom_surf_corr_abs"] = max_sc_abs
    return metrics


def maybe_plot(insulated_cmp, periodic_cmp, mirror_cmp, migrating_cmp, passed):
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
    width = 0.068
    floor = 1.0e-18

    series = [
        ("insulated 2×1×1", insulated_cmp["n2"], "#4c78a8"),
        ("insulated 2×2×1", insulated_cmp["n4"], "#72b7b2"),
        ("insulated 2×2×2", insulated_cmp["n8"], "#1f4e79"),
        ("FixedLayer+PBC 1×1×2", periodic_cmp["n2z"], "#54a24b"),
        ("FixedLayer+PBC 2×1×2", periodic_cmp["n4xz"], "#88d27a"),
        ("FixedLayer+PBC 2×2×2", periodic_cmp["n8"], "#2e7d32"),
        ("Mirror+Flux+Src 2×1×1", mirror_cmp["n2"], "#f58518"),
        ("Mirror+Flux+Src 2×2×1", mirror_cmp["n4"], "#e45756"),
        ("Mirror+Flux+Src 2×2×2", mirror_cmp["n8"], "#b279a2"),
        ("Migrating Mirror+Flux+Src 2×1×1", migrating_cmp["n2"], "#9d755d"),
        ("Migrating Mirror+Flux+Src 2×2×1", migrating_cmp["n4"], "#d67195"),
        ("Migrating Mirror+Flux+Src 2×2×2", migrating_cmp["n8"], "#6b4c9a"),
    ]

    fig, ax = plt.subplots(figsize=(15.0, 5.6))
    n_series = len(series)
    for idx, (lbl, cmp_dict, color) in enumerate(series):
        vals = [max(cmp_dict[k], floor) for k, _ in keys]
        offset = (idx - 0.5 * (n_series - 1)) * width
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
        "peri_thermal 1/2/4/8-rank MPI decomposition invariance "
        "(insulated + FixedLayer/PBC + Mirror/FluxLayer/heat_source + migrating)"
    )
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.5, ncol=4)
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
    *,
    oversubscribe=False,
):
    results = {}
    print(f"\n=== Scenario: {name} ===")
    for tag, ranks, grid in decompositions:
        state_dir = tmp_path / f"{name}_state_{tag}"
        cfg_path = tmp_path / f"{name}_config_{tag}.toml"
        cfg_path.write_text(make_config(base_text, grid, state_dir), encoding="utf-8")

        mpi_cmd = [mpirun]
        if oversubscribe:
            mpi_cmd.append("--oversubscribe")
        mpi_cmd.extend(["-np", str(ranks), str(executable), str(cfg_path)])

        t0 = time.monotonic()
        proc = run_cmd(mpi_cmd)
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
        plot_path = maybe_plot(
            data["comparisons"],
            data["fixed_layer_periodic_zsplit"]["comparisons"],
            data["mirror_flux_source"]["comparisons"],
            data["migrating_mirror_flux_source"]["comparisons"],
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

    def filter_decomps(decomps):
        filtered = [d for d in decomps if args.max_ranks is None or d[1] <= args.max_ranks]
        if len(filtered) < 2:
            raise SystemExit("--max-ranks must be at least 2 to compare multi-rank runs against n1")
        return filtered

    insulated_decomps = filter_decomps(INSULATED_DECOMPOSITIONS)
    periodic_decomps = filter_decomps(PERIODIC_ZSPLIT_DECOMPOSITIONS)
    mirror_decomps = filter_decomps(MIRROR_FLUX_SOURCE_DECOMPOSITIONS)
    migrating_decomps = filter_decomps(MIGRATING_MIRROR_FLUX_SOURCE_DECOMPOSITIONS)

    with tempfile.TemporaryDirectory(prefix="peri-thermal-mpi-") as tmp:
        tmp_path = Path(tmp)
        insulated_res = run_scenario(
            "insulated",
            base_text,
            insulated_decomps,
            mpirun,
            executable,
            tmp_path,
            oversubscribe=args.oversubscribe,
        )
        periodic_res = run_scenario(
            "fixed_layer_periodic_zsplit",
            PERIODIC_ZSPLIT_BASE_CONFIG,
            periodic_decomps,
            mpirun,
            executable,
            tmp_path,
            oversubscribe=args.oversubscribe,
        )
        mirror_res = run_scenario(
            "mirror_flux_source",
            MIRROR_FLUX_SOURCE_BASE_CONFIG,
            mirror_decomps,
            mpirun,
            executable,
            tmp_path,
            oversubscribe=args.oversubscribe,
        )
        migrating_res = run_scenario(
            "migrating_mirror_flux_source",
            MIGRATING_MIRROR_FLUX_SOURCE_BASE_CONFIG,
            migrating_decomps,
            mpirun,
            executable,
            tmp_path,
            oversubscribe=args.oversubscribe,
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

    for tag in [t for t, _, _ in insulated_decomps if t != "n1"]:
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

    # In fixed_layer_periodic_zsplit, y and z are periodic and both x-ends are
    # fictitious FixedLayer collars, so there are no genuine free surfaces:
    # build_thermal_families assigns every collar point the interior bulk f_int
    # (non-unity, ~0.893 < 1.0) rather than outer-collar free-surface inflation.
    if not (
        pref["setup"]["n_atoms"] == 4096
        and pref["setup"]["dt"] < pref["setup"]["dt_max"]
        and p_n_clamped > 0
        and p_last["heat_rate_l2"] > 0.0
        and abs(p_max_sc - 1.0) > 0.05
        and p_max_sc <= 1.0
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
    for tag in [t for t, _, _ in periodic_decomps if t != "n1"]:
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

    # --- Evaluate Scenario 3: Mirror across rank cut + FluxLayer + heat_source ---
    mref = mirror_res["n1"]
    m_first = mref["samples"][min(mref["samples"].keys())]
    m_last = mref["samples"][max(mref["samples"].keys())]
    m_err, m_n_collar, m_n_cross_n1, m_max_dev = mirror_layer_error(mref["atoms"])
    m_max_sc = max(max(a["surf_corr"]) for a in mref["atoms"].values())
    m_max_hs = max(abs(a["heat_source"]) for a in mref["atoms"].values())

    if not (
        mref["setup"]["n_atoms"] == 2816
        and mref["setup"]["dt"] < mref["setup"]["dt_max"]
        and not mref["setup"]["any_rank_has_ghost_mirror"]
        and m_n_collar == 768
        and m_n_cross_n1 == 0
        and m_max_dev > 1.0
        and m_max_hs > 1.0e7
        and m_last["heat_rate_l2"] > 0.0
        and m_max_sc > 1.2
    ):
        raise SystemExit(
            f"mirror_flux_source reference run did not exercise non-trivial physics: "
            f"n_atoms={mref['setup']['n_atoms']}, n_collar={m_n_collar}, max_dev={m_max_dev:.3f}, "
            f"max_hs={m_max_hs:.3e}, max_sc={m_max_sc:.3f}, ghost_mirror={mref['setup']['any_rank_has_ghost_mirror']}"
        )

    all_passed = all_passed and (m_err <= TOL_MIRROR_FLUX_SOURCE["mirror_relation_abs"])
    print(
        f"\n  {'PASS' if m_err <= TOL_MIRROR_FLUX_SOURCE['mirror_relation_abs'] else 'FAIL'} "
        f"mirror_flux_source/n1 mirror_relation_abs: {m_err:.3e} "
        f"(n_collar={m_n_collar}, max|T-T_face|={m_max_dev:.2f} K, max|q_src|={m_max_hs:.2e} W/m^3)"
    )

    mirror_cmp = {}
    for tag in [t for t, _, _ in mirror_decomps if t != "n1"]:
        if not mirror_res[tag]["setup"]["any_rank_has_ghost_mirror"]:
            raise SystemExit(
                f"expected any_rank_has_ghost_mirror=true on mirror_flux_source/{tag}"
            )
        metrics = compare_against_ref(
            mref,
            mirror_res[tag],
            check_energy=False,
            check_fixed_layers=False,
            check_mirror_layer=True,
            check_heat_source=True,
        )
        mirror_cmp[tag] = metrics
        g = mirror_res[tag]["grid"]
        print(f"\n[mirror_flux_source {tag} ({g[0]}x{g[1]}x{g[2]}) vs n1 (1x1x1)]")
        for key, tol in TOL_MIRROR_FLUX_SOURCE.items():
            val = metrics[key]
            ok = val <= tol
            all_passed = all_passed and ok
            print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

    # --- Evaluate Scenario 4: Migrating Mirror + FluxLayer + non-forwarded exchange packing ---
    gref = migrating_res["n1"]
    g_first = gref["samples"][min(gref["samples"].keys())]
    g_last = gref["samples"][max(gref["samples"].keys())]
    g_err, g_n_collar, g_n_cross_n1, g_max_dev = mirror_layer_error(gref["atoms"], face=0.009)
    g_max_sc = max(max(a["surf_corr"]) for a in gref["atoms"].values())
    g_max_hs = max(abs(a["heat_source"]) for a in gref["atoms"].values())
    g_rebuilds_n1 = gref["setup"]["fixed_layer_rebuilds"]

    if not (
        gref["setup"]["n_atoms"] == 2816
        and gref["setup"]["dt"] < gref["setup"]["dt_max"]
        and not gref["setup"]["any_rank_has_ghost_mirror"]
        and g_rebuilds_n1 > 1
        and g_n_collar == 768
        and g_n_cross_n1 == 0
        and g_max_dev > 1.0
        and g_max_hs > 1.0e7
        and g_last["heat_rate_l2"] > 0.0
        and g_max_sc > 1.2
    ):
        raise SystemExit(
            f"migrating_mirror_flux_source reference run did not exercise non-trivial physics: "
            f"n_atoms={gref['setup']['n_atoms']}, rebuilds={g_rebuilds_n1}, n_collar={g_n_collar}, "
            f"max_dev={g_max_dev:.3f}, max_hs={g_max_hs:.3e}, max_sc={g_max_sc:.3f}"
        )

    all_passed = all_passed and (g_err <= TOL_MIGRATING_MIRROR_FLUX_SOURCE["mirror_relation_abs"])
    print(
        f"\n  {'PASS' if g_err <= TOL_MIGRATING_MIRROR_FLUX_SOURCE['mirror_relation_abs'] else 'FAIL'} "
        f"migrating_mirror_flux_source/n1 mirror_relation_abs: {g_err:.3e} "
        f"(rebuilds={g_rebuilds_n1}, n_collar={g_n_collar}, max|T-T_face|={g_max_dev:.2f} K)"
    )

    migrating_cmp = {}
    migrating_stats = {}
    for tag in [t for t, _, _ in migrating_decomps if t != "n1"]:
        run_rec = migrating_res[tag]
        rebuilds = run_rec["setup"]["fixed_layer_rebuilds"]
        if rebuilds <= 1:
            raise SystemExit(
                f"expected dynamic fixed_layer_rebuilds > 1 on migrating_mirror_flux_source/{tag}, "
                f"got {rebuilds}"
            )
        if not run_rec["setup"]["any_rank_has_ghost_mirror"]:
            raise SystemExit(
                f"expected any_rank_has_ghost_mirror=true on migrating_mirror_flux_source/{tag}"
            )
        n_mig, n_mig_collar, n_mig_flux = migration_counts(
            run_rec["atoms"],
            grid=run_rec["grid"],
            box=run_rec["setup"]["box"],
        )
        if n_mig == 0 or n_mig_collar == 0:
            raise SystemExit(
                f"expected cross-rank atom and mirror-collar migration on "
                f"migrating_mirror_flux_source/{tag}, got total={n_mig}, collar={n_mig_collar}"
            )
        if run_rec["ranks"] >= 4 and n_mig_flux == 0:
            raise SystemExit(
                f"expected cross-rank FluxLayer migration on migrating_mirror_flux_source/{tag}, "
                f"got flux={n_mig_flux}"
            )
        migrating_stats[tag] = {
            "fixed_layer_rebuilds": rebuilds,
            "n_migrated": n_mig,
            "n_migrated_collar": n_mig_collar,
            "n_migrated_flux": n_mig_flux,
        }
        metrics = compare_against_ref(
            gref,
            run_rec,
            check_energy=False,
            check_fixed_layers=False,
            check_mirror_layer=True,
            mirror_face=0.009,
            require_all_cross_rank_mirror=False,
            check_heat_source=True,
            check_heat_cap=True,
        )
        migrating_cmp[tag] = metrics
        g = run_rec["grid"]
        print(
            f"\n[migrating_mirror_flux_source {tag} ({g[0]}x{g[1]}x{g[2]}) vs n1 (1x1x1)] "
            f"(rebuilds={rebuilds}, migrated={n_mig}, collar_migrated={n_mig_collar}, flux_migrated={n_mig_flux})"
        )
        for key, tol in TOL_MIGRATING_MIRROR_FLUX_SOURCE.items():
            val = metrics[key]
            ok = val <= tol
            all_passed = all_passed and ok
            print(f"  {'PASS' if ok else 'FAIL'} {key:22s}: {val:.3e} (tol {tol:.3e})")

    if not args.no_plot:
        plot_path = maybe_plot(insulated_cmp, periodic_cmp, mirror_cmp, migrating_cmp, all_passed)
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
            "mirror_flux_source": {
                "tolerances": TOL_MIRROR_FLUX_SOURCE,
                "ref_mirror_relation_abs": m_err,
                "ref_n_collar": m_n_collar,
                "ref_max_dev_from_face": m_max_dev,
                "ref_max_heat_source": m_max_hs,
                "ref_max_surf_corr": m_max_sc,
                "ref_setup": mref["setup"],
                "ref_first_sample": m_first,
                "ref_final_sample": m_last,
                "runs": {
                    tag: {
                        "ranks": r["ranks"],
                        "grid": r["grid"],
                        "wall_s": round(r["wall_s"], 4),
                        "n_atoms": r["setup"]["n_atoms"],
                        "family_entries": r["setup"]["family_entries"],
                        "any_rank_has_ghost_mirror": r["setup"]["any_rank_has_ghost_mirror"],
                    }
                    for tag, r in mirror_res.items()
                },
                "comparisons": mirror_cmp,
            },
            "migrating_mirror_flux_source": {
                "tolerances": TOL_MIGRATING_MIRROR_FLUX_SOURCE,
                "ref_mirror_relation_abs": g_err,
                "ref_fixed_layer_rebuilds": g_rebuilds_n1,
                "ref_n_collar": g_n_collar,
                "ref_max_dev_from_face": g_max_dev,
                "ref_max_heat_source": g_max_hs,
                "ref_max_surf_corr": g_max_sc,
                "ref_setup": gref["setup"],
                "ref_first_sample": g_first,
                "ref_final_sample": g_last,
                "runs": {
                    tag: {
                        "ranks": r["ranks"],
                        "grid": r["grid"],
                        "wall_s": round(r["wall_s"], 4),
                        "n_atoms": r["setup"]["n_atoms"],
                        "family_entries": r["setup"]["family_entries"],
                        "fixed_layer_rebuilds": r["setup"]["fixed_layer_rebuilds"],
                        "any_rank_has_ghost_mirror": r["setup"]["any_rank_has_ghost_mirror"],
                        "final_any_rank_has_ghost_mirror": r["setup"][
                            "final_any_rank_has_ghost_mirror"
                        ],
                        **(migrating_stats.get(tag, {})),
                    }
                    for tag, r in migrating_res.items()
                },
                "comparisons": migrating_cmp,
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
