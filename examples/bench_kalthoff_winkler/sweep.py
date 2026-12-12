#!/usr/bin/env python3
"""1:1 Kalthoff-Winkler (1987) dynamic notched-plate impact validation driver
for ordinary state-based peridynamics (`soil_peri_state`, LPS, Silling et al. 2007).

Runs a delta-ladder at m = 3 (dx = 2.25 .. 1.125 mm), a delta-ladder at m = 4, and m-ladders at fixed
delta = 9 and 4.5 mm (see CASES; t = 9.0 mm resolved exactly) of the 200 x 100 x 9 mm
18Ni1900 maraging steel plate (E = 190 GPa, nu = 0.30, rho = 8000 kg/m^3,
G0 = 22170 J/m^2, v_imp = 16.5 m/s), validates the shear-to-tensile crack
propagation angle against Kalthoff (ECF8 1990, p. 1744: "about 70 deg") and LEFM
Mode-II maximum-hoop-stress (70.53 deg), checks left-right symmetry and
sub-Rayleigh crack speed, and optionally verifies bit-exact (0.0 diff)
1/2/4-rank MPI decomposition invariance during active crack propagation.

Usage:
  python3 examples/bench_kalthoff_winkler/sweep.py                # full serial ladder
  python3 examples/bench_kalthoff_winkler/sweep.py --with-mpi     # serial ladder + 1/2/4-rank MPI gate
  python3 examples/bench_kalthoff_winkler/sweep.py --case coarse  # single resolution
  python3 examples/bench_kalthoff_winkler/sweep.py --mpi-only     # 1/2/4-rank bit-exact MPI check only
  python3 examples/bench_kalthoff_winkler/sweep.py --plot-only    # re-render plot from report JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from _common import (
    build_example,
    load_rank_atom_states,
    run_cmd,
    run_mpi_example,
)

EXAMPLE = "bench_kalthoff_winkler"
# KW_OUT_DIR lets concurrent remote jobs keep their output outside the synced tree.
OUT_DIR = Path(os.environ["KW_OUT_DIR"]).resolve() if os.environ.get("KW_OUT_DIR") else HERE / "out"
PLOTS_DIR = HERE / "plots"
REPORT_PATH = HERE / "kalthoff_report.json"

# 18Ni1900 maraging steel properties (Kalthoff & Winkler 1987; Kalthoff 2000;
# Silling 2003; Peridigm SAND2012-7800).
YOUNGS_MOD = 190.0e9
POISSON_RATIO = 0.30
DENSITY = 8000.0
FRACTURE_ENERGY = 22170.0
BULK_MOD = YOUNGS_MOD / (3.0 * (1.0 - 2.0 * POISSON_RATIO))
SHEAR_MOD = YOUNGS_MOD / (2.0 * (1.0 + POISSON_RATIO))
C_P = math.sqrt((BULK_MOD + 4.0 * SHEAR_MOD / 3.0) / DENSITY)
C_S = math.sqrt(SHEAR_MOD / DENSITY)
# Bergmann / Achenbach approximation for Rayleigh wave speed at nu = 0.30:
C_R = C_S * (0.862 + 1.14 * POISSON_RATIO) / (1.0 + POISSON_RATIO)

# Experimental reference angle (see README "Independent reference").
REF_LABEL = "Kalthoff (ECF8 1990): ≈70°"

# Stated pass bands (defined prior to running).
ANGLE_MIN_DEG = 66.0
ANGLE_MAX_DEG = 72.0
SYMMETRY_MAX_DEG = 1.5
MIN_CRACK_ADVANCE_M = 0.025
CRACK_DAMAGE_THRESHOLD = 0.35

# Three-rung resolution ladder preserving exact plate thickness t = 9.0 mm
# and horizon ratio m = delta / dx = 3.0.
CASES = {
    "coarse": {
        "dx": 0.00225,
        "nx": 89,
        "ny": 45,
        "nz": 4,
        "m": 3.0,
        "dt": 1.125e-7,
        "steps": 800,       # 90.0 us
        "impact_depth": 0.0045,
        "max_secs": 300.0,
        "series": ["d_m3"],
    },
    "medium": {
        "dx": 0.00180,
        "nx": 111,
        "ny": 56,
        "nz": 5,
        "m": 3.0,
        "dt": 9.0e-8,
        "steps": 1000,      # 90.0 us
        "impact_depth": 0.0036,
        "max_secs": 600.0,
        "series": ["d_m3"],
    },
    "fine": {
        "dx": 0.00150,
        "nx": 133,
        "ny": 67,
        "nz": 6,
        "m": 3.0,
        "dt": 7.5e-8,
        "steps": 1200,      # 90.0 us
        "impact_depth": 0.0030,
        "max_secs": 900.0,
        "series": ["d_m3", "m_d4p5"],
    },
    "xfine": {
        "dx": 0.001125,
        "nx": 178,
        "ny": 89,
        "nz": 8,
        "m": 3.0,
        "dt": 5.625e-8,
        "steps": 1600,      # 90.0 us
        "impact_depth": 0.00225,
        "max_secs": 2400.0,
        "series": ["d_m3"],
    },
    # ── m-ladder and m = 4 delta-ladder (added after review, 2026-12-09) ──
    # Every dx below divides the 9 mm thickness exactly. Rungs with a "grid"
    # run under mpirun with that decomposition; the 1/2/4-rank gate below shows
    # the decomposition changes no bit of the result.
    "m3_d9": {
        "dx": 0.0030, "nx": 67, "ny": 34, "nz": 3, "m": 3.0,
        "dt": 1.5e-7, "steps": 600, "impact_depth": 0.0060, "max_secs": 600.0,
        "series": ["m_d9"],
    },
    "m4_d9": {
        "dx": 0.00225, "nx": 89, "ny": 45, "nz": 4, "m": 4.0,
        "dt": 1.125e-7, "steps": 800, "impact_depth": 0.0045, "max_secs": 900.0,
        "series": ["m_d9", "d_m4"],
    },
    "m5_d9": {
        "dx": 0.00180, "nx": 111, "ny": 56, "nz": 5, "m": 5.0,
        "dt": 9.0e-8, "steps": 1000, "impact_depth": 0.0036, "max_secs": 2400.0,
        "grid": (2, 2, 1), "series": ["m_d9"],
    },
    "m6_d9": {
        "dx": 0.00150, "nx": 133, "ny": 67, "nz": 6, "m": 6.0,
        "dt": 7.5e-8, "steps": 1200, "impact_depth": 0.0030, "max_secs": 3600.0,
        "grid": (4, 2, 1), "series": ["m_d9"],
    },
    "m4_d7p2": {
        "dx": 0.00180, "nx": 111, "ny": 56, "nz": 5, "m": 4.0,
        "dt": 9.0e-8, "steps": 1000, "impact_depth": 0.0036, "max_secs": 1800.0,
        "grid": (2, 1, 1), "series": ["d_m4"],
    },
    "m4_d6": {
        "dx": 0.00150, "nx": 133, "ny": 67, "nz": 6, "m": 4.0,
        "dt": 7.5e-8, "steps": 1200, "impact_depth": 0.0030, "max_secs": 2400.0,
        "grid": (2, 2, 1), "series": ["d_m4"],
    },
    "m4_d4p5": {
        "dx": 0.001125, "nx": 178, "ny": 89, "nz": 8, "m": 4.0,
        "dt": 5.625e-8, "steps": 1600, "impact_depth": 0.00225, "max_secs": 3600.0,
        "grid": (4, 2, 1), "series": ["d_m4", "m_d4p5"],
    },
    "m4_d3p6": {
        "dx": 0.0009, "nx": 222, "ny": 111, "nz": 10, "m": 4.0,
        "dt": 4.5e-8, "steps": 2000, "impact_depth": 0.0018, "max_secs": 3900.0,
        "grid": (4, 2, 1), "series": ["d_m4"],
    },
    "m5_d4p5": {
        "dx": 0.0009, "nx": 222, "ny": 111, "nz": 10, "m": 5.0,
        "dt": 4.5e-8, "steps": 2000, "impact_depth": 0.0018, "max_secs": 3900.0,
        "grid": (4, 2, 1), "series": ["m_d4p5"],
    },
    # A dx = 1.0 mm rung (W = 200 mm, nx = 200) was run once as a diagnostic
    # and is deliberately NOT in the gated ladder: at dx = 1.0 mm bonds that are
    # mirror images about y = notch_len cross the notch planes exactly at the
    # notch end, so the two notches sever different bond sets (358-bond
    # left/right asymmetry, angle asymmetry 2.07 deg). W = 201 mm is worse
    # (planes on lattice columns, 88574 vs 34244 severed bonds). See README.
}

MPI_CASE = {
    "dx": 0.00225,
    "nx": 89,
    "ny": 45,
    "nz": 4,
    "m": 3.0,
    "dt": 1.125e-7,
    "steps": 450,           # 50.625 us — well into active dynamic crack propagation
    "impact_depth": 0.0045,
    "max_secs": 300.0,
}

MPI_DECOMPOSITIONS = [
    ("n1", 1, (1, 1, 1)),
    ("n2", 2, (2, 1, 1)),
    ("n4", 4, (2, 2, 1)),
]

SETUP_RE = re.compile(
    r"SETUP ranks=(\d+) n_atoms=(\d+) plate=\(([-+0-9.eE]+),([-+0-9.eE]+),([-+0-9.eE]+)\) "
    r"dx=([-+0-9.eE]+) delta=([-+0-9.eE]+) E=([-+0-9.eE]+) nu=([-+0-9.eE]+) "
    r"rho=([-+0-9.eE]+) K=([-+0-9.eE]+) mu=([-+0-9.eE]+) s0=([-+0-9.eE]+) "
    r"c_p=([-+0-9.eE]+) c_s=([-+0-9.eE]+) x_left=([-+0-9.eE]+) x_right=([-+0-9.eE]+) "
    r"notch_len=([-+0-9.eE]+) sev_left=(\d+) sev_right=(\d+)"
)

STEP_RE = re.compile(
    r"STEP step=(\d+) t=([-+0-9.eE]+) ke=([-+0-9.eE]+) broken=(\d+) "
    r"max_dmg=([-+0-9.eE]+) r_left=([-+0-9.eE]+) r_right=([-+0-9.eE]+) "
    r"angle_left=([-+0-9.eE]+) angle_right=([-+0-9.eE]+) wall=([-+0-9.eE]+)"
)


def lps_critical_stretch(g0: float, k_bulk: float, delta: float) -> float:
    return math.sqrt(5.0 * g0 / (9.0 * k_bulk * delta))


def render_config(
    spec: dict,
    *,
    grid: tuple[int, int, int] = (1, 1, 1),
    field_csv: str = "",
    state_dir: str = "",
    thermo: int = 50,
) -> str:
    dx = spec["dx"]
    px = spec["nx"] * dx
    py = spec["ny"] * dx
    pz = spec["nz"] * dx
    delta = spec["m"] * dx
    s0 = lps_critical_stretch(FRACTURE_ENERGY, BULK_MOD, delta)
    pad = 0.025
    bin_size = delta * 1.05
    gx, gy, gz = grid

    return f"""[comm]
processors_x = {gx}
processors_y = {gy}
processors_z = {gz}

[domain]
x_low = {-pad:.6f}
x_high = {px + pad:.6f}
y_low = {-pad:.6f}
y_high = {py + pad:.6f}
z_low = {-pad:.6f}
z_high = {pz + pad:.6f}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.6f}
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta:.8f}

[[dev_soil_peri.materials]]
name = "maraging_steel_18ni1900"
youngs_mod = {YOUNGS_MOD:.12e}
poisson_ratio = {POISSON_RATIO:.6f}
density = {DENSITY:.2f}
critical_stretch = {s0:.16e}

[[dev_soil_peri.lattice]]
material = "maraging_steel_18ni1900"
min = [0.0, 0.0, 0.0]
max = [{px:.8f}, {py:.8f}, {pz:.8f}]
spacing = {dx:.8f}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"
damage_weighted_volume = "reference"

[kalthoff_winkler]
plate_x = {px:.8f}
plate_y = {py:.8f}
plate_z = {pz:.8f}
dx = {dx:.8f}
notch_spacing = 0.050
notch_len = 0.050
impact_vel = 16.5
impact_ramp = 1.0e-6
impact_depth = {spec["impact_depth"]:.8f}
crack_damage = {CRACK_DAMAGE_THRESHOLD:.4f}
thermo = {thermo}
field_csv = "{field_csv}"
state_dir = "{state_dir}"
max_secs = {spec["max_secs"]:.1f}

[run]
steps = {spec["steps"]}
dt = {spec["dt"]:.12e}
thermo = {thermo}
"""


def parse_log(text: str) -> tuple[dict, list[dict]]:
    m = SETUP_RE.search(text)
    if not m:
        raise RuntimeError(f"missing SETUP line in output:\n{text[-2000:]}")
    setup = {
        "ranks": int(m.group(1)),
        "n_atoms": int(m.group(2)),
        "plate": [float(m.group(3)), float(m.group(4)), float(m.group(5))],
        "dx": float(m.group(6)),
        "delta": float(m.group(7)),
        "E": float(m.group(8)),
        "nu": float(m.group(9)),
        "rho": float(m.group(10)),
        "K": float(m.group(11)),
        "mu": float(m.group(12)),
        "s0": float(m.group(13)),
        "c_p": float(m.group(14)),
        "c_s": float(m.group(15)),
        "x_left": float(m.group(16)),
        "x_right": float(m.group(17)),
        "notch_len": float(m.group(18)),
        "sev_left": int(m.group(19)),
        "sev_right": int(m.group(20)),
    }
    history = []
    for sm in STEP_RE.finditer(text):
        history.append(
            {
                "step": int(sm.group(1)),
                "t": float(sm.group(2)),
                "ke": float(sm.group(3)),
                "broken": int(sm.group(4)),
                "max_dmg": float(sm.group(5)),
                "r_left": float(sm.group(6)),
                "r_right": float(sm.group(7)),
                "angle_left": float(sm.group(8)),
                "angle_right": float(sm.group(9)),
                "wall": float(sm.group(10)),
            }
        )
    return setup, history


def analyze_crack_field(csv_path: Path, setup: dict) -> dict:
    """Extract crack propagation angles (origin-anchored and PCA principal-axis)
    from the mid-thickness damage field CSV."""
    x_left = setup["x_left"]
    x_right = setup["x_right"]
    y_tip = setup["notch_len"]
    delta = setup["delta"]
    plate_x, plate_y, _ = setup["plate"]

    # Exclude the immediate notch-tip halo (r < 1.5*delta) and free-edge
    # boundary layers (2*delta from outer x/y edges) so the fit measures
    # steady bulk crack propagation.
    r_min = 1.5 * delta
    edge_margin = 2.0 * delta

    left_pts = []
    right_pts = []
    r_left_max = 0.0
    r_right_max = 0.0

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            dmg = float(row["damage"])
            if dmg < CRACK_DAMAGE_THRESHOLD:
                continue
            x0 = float(row["x0"])
            y0 = float(row["y0"])
            if y0 <= y_tip:
                continue
            if x0 < x_left:
                dx_rel = x_left - x0
                dy_rel = y0 - y_tip
                r = math.hypot(dx_rel, dy_rel)
                r_left_max = max(r_left_max, r)
                if r >= r_min and x0 > edge_margin and y0 < plate_y - edge_margin:
                    left_pts.append((dx_rel, dy_rel, dmg))
            elif x0 > x_right:
                dx_rel = x0 - x_right
                dy_rel = y0 - y_tip
                r = math.hypot(dx_rel, dy_rel)
                r_right_max = max(r_right_max, r)
                if r >= r_min and x0 < plate_x - edge_margin and y0 < plate_y - edge_margin:
                    right_pts.append((dx_rel, dy_rel, dmg))

    def fit_angles(pts: list[tuple[float, float, float]]) -> dict:
        if len(pts) < 3:
            return {"count": len(pts), "angle_origin_deg": 0.0, "angle_pca_deg": 0.0}
        w_sum = sum(p[2] for p in pts)
        mx = sum(p[0] * p[2] for p in pts) / w_sum
        my = sum(p[1] * p[2] for p in pts) / w_sum
        angle_origin = math.degrees(math.atan2(mx, my))

        cxx = sum(p[2] * (p[0] - mx) ** 2 for p in pts) / w_sum
        cyy = sum(p[2] * (p[1] - my) ** 2 for p in pts) / w_sum
        cxy = sum(p[2] * (p[0] - mx) * (p[1] - my) for p in pts) / w_sum
        # Dominant eigenvector of 2x2 symmetric covariance matrix:
        trace = cxx + cyy
        det_term = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
        lam1 = 0.5 * (trace + det_term)
        if abs(cxy) > 1.0e-18:
            vx = lam1 - cyy
            vy = cxy
        elif cxx >= cyy:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0
        if vx < 0.0:
            vx, vy = -vx, -vy
        angle_pca = math.degrees(math.atan2(abs(vx), max(vy, 1.0e-18)))
        return {
            "count": len(pts),
            "angle_origin_deg": angle_origin,
            "angle_pca_deg": angle_pca,
        }

    fl = fit_angles(left_pts)
    fr = fit_angles(right_pts)
    return {
        "r_left_max": r_left_max,
        "r_right_max": r_right_max,
        "left": fl,
        "right": fr,
        "mean_origin_deg": 0.5 * (fl["angle_origin_deg"] + fr["angle_origin_deg"]),
        "mean_pca_deg": 0.5 * (fl["angle_pca_deg"] + fr["angle_pca_deg"]),
        "sym_origin_deg": abs(fl["angle_origin_deg"] - fr["angle_origin_deg"]),
        "sym_pca_deg": abs(fl["angle_pca_deg"] - fr["angle_pca_deg"]),
    }


def estimate_crack_speed(history: list[dict], delta: float) -> tuple[float, float]:
    """Estimate initiation time [s] and mean crack tip speed [m/s] from history."""
    r_init_thresh = 1.5 * delta
    pts = []
    for h in history:
        r_avg = 0.5 * (h["r_left"] + h["r_right"])
        if r_avg >= r_init_thresh:
            pts.append((h["t"], r_avg))
    if len(pts) < 2:
        return 0.0, 0.0
    t0, r0 = pts[0]
    t1, r1 = pts[-1]
    if t1 <= t0:
        return t0, 0.0
    return t0, (r1 - r0) / (t1 - t0)


def run_serial_case(name: str, binary: Path, mpi_binary: Path | None = None) -> dict:
    spec = CASES[name]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    field_csv = OUT_DIR / f"{name}_field.csv"
    cfg_path = OUT_DIR / f"{name}.toml"
    grid = tuple(spec.get("grid", (1, 1, 1)))
    ranks = grid[0] * grid[1] * grid[2]
    cfg_text = render_config(spec, grid=grid, field_csv=str(field_csv))
    cfg_path.write_text(cfg_text, encoding="utf-8")
    for stale in OUT_DIR.glob(f"{name}_field.csv*"):
        stale.unlink()

    t0 = time.monotonic()
    if ranks == 1:
        proc = run_cmd([str(binary), str(cfg_path)], timeout=int(spec["max_secs"] + 120))
    else:
        proc = run_mpi_example(
            mpi_binary, cfg_path, ranks, oversubscribe=True, timeout=int(spec["max_secs"] + 300)
        )
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise SystemExit(f"case {name} failed with exit code {proc.returncode}")
    (OUT_DIR / f"{name}.log").write_text(proc.stdout, encoding="utf-8")

    if ranks > 1:
        # Concatenate the per-rank mid-plane dumps (header once).
        with field_csv.open("w", encoding="utf-8") as out:
            for r in range(ranks):
                part = Path(f"{field_csv}.rank{r}")
                lines = part.read_text(encoding="utf-8").splitlines(keepends=True)
                out.writelines(lines if r == 0 else lines[1:])
                part.unlink()

    setup, history = parse_log(proc.stdout)
    stop = re.search(r"stop_reason=(\S+)", proc.stdout)
    analysis = analyze_crack_field(field_csv, setup)
    t_init, v_crack = estimate_crack_speed(history, setup["delta"])
    return {
        "name": name,
        "host": os.environ.get("MAC_RUN_HOST", socket.gethostname()),
        "arch": f"{platform.machine()}-{platform.system().lower()}",
        "wall_s": wall,
        "ranks": ranks,
        "grid": list(grid),
        "m": spec["m"],
        "stop_reason": stop.group(1) if stop else "unknown",
        "setup": setup,
        "history": history,
        "analysis": analysis,
        "t_init_s": t_init,
        "v_crack_m_s": v_crack,
        # Where the dump lives once copied back into the tree (see README).
        "field_csv": str((HERE / "out" / field_csv.name).relative_to(REPO)),
    }


def run_mpi_invariance(binary: Path) -> dict:
    """Verify bit-exact (0.0 diff) 1/2/4-rank MPI invariance during active
    Kalthoff-Winkler dynamic crack propagation."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="kw_mpi_", dir=str(OUT_DIR)))
    try:
        runs = {}
        for label, ranks, grid in MPI_DECOMPOSITIONS:
            state_dir = tmp_root / f"state_{label}"
            state_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = tmp_root / f"cfg_{label}.toml"
            cfg_text = render_config(
                MPI_CASE,
                grid=grid,
                state_dir=str(state_dir),
                thermo=150,
            )
            cfg_path.write_text(cfg_text, encoding="utf-8")
            t0 = time.monotonic()
            proc = run_mpi_example(binary, cfg_path, ranks, timeout=360)
            wall = time.monotonic() - t0
            if proc.returncode != 0:
                print(proc.stdout[-2000:])
                print(proc.stderr[-2000:])
                raise SystemExit(f"MPI case {label} failed (exit {proc.returncode})")
            setup, history = parse_log(proc.stdout)
            atoms, dup = load_rank_atom_states(
                state_dir,
                ranks,
                lambda row: {
                    "atom_type": int(row["atom_type"]),
                    "pos": [float(row["x"]), float(row["y"]), float(row["z"])],
                    "vel": [float(row["vx"]), float(row["vy"]), float(row["vz"])],
                    "force": [float(row["fx"]), float(row["fy"]), float(row["fz"])],
                    "theta": float(row["theta"]),
                    "weighted_volume": float(row["weighted_volume"]),
                    "damage": float(row["damage"]),
                },
            )
            runs[label] = {
                "ranks": ranks,
                "grid": list(grid),
                "wall_s": wall,
                "setup": setup,
                "final_step": history[-1] if history else {},
                "atoms": atoms,
                "duplicate_tags": dup,
            }

        ref = runs["n1"]["atoms"]
        comparisons = {}
        all_bit_exact = True
        for label in ("n2", "n4"):
            cur = runs[label]["atoms"]
            tag_mismatch = int(set(ref.keys()) != set(cur.keys())) + runs[label]["duplicate_tags"]
            max_pos = 0.0
            max_vel = 0.0
            max_force = 0.0
            max_theta = 0.0
            max_wv = 0.0
            max_dmg = 0.0
            if tag_mismatch == 0:
                for tag, ra in ref.items():
                    ca = cur[tag]
                    for k in range(3):
                        max_pos = max(max_pos, abs(ca["pos"][k] - ra["pos"][k]))
                        max_vel = max(max_vel, abs(ca["vel"][k] - ra["vel"][k]))
                        max_force = max(max_force, abs(ca["force"][k] - ra["force"][k]))
                    max_theta = max(max_theta, abs(ca["theta"] - ra["theta"]))
                    max_wv = max(max_wv, abs(ca["weighted_volume"] - ra["weighted_volume"]))
                    max_dmg = max(max_dmg, abs(ca["damage"] - ra["damage"]))
            bit_exact = (
                tag_mismatch == 0
                and max_pos == 0.0
                and max_vel == 0.0
                and max_force == 0.0
                and max_theta == 0.0
                and max_wv == 0.0
                and max_dmg == 0.0
            )
            all_bit_exact = all_bit_exact and bit_exact
            comparisons[label] = {
                "ranks": runs[label]["ranks"],
                "grid": runs[label]["grid"],
                "wall_s": runs[label]["wall_s"],
                "tag_mismatch": tag_mismatch,
                "max_pos_abs": max_pos,
                "max_vel_abs": max_vel,
                "max_force_abs": max_force,
                "max_theta_abs": max_theta,
                "max_weighted_volume_abs": max_wv,
                "max_damage_abs": max_dmg,
                "bit_exact": bit_exact,
            }

        return {
            "host": os.environ.get("MAC_RUN_HOST", socket.gethostname()),
            "arch": f"{platform.machine()}-{platform.system().lower()}",
            "n_atoms": runs["n1"]["setup"]["n_atoms"],
            "steps": MPI_CASE["steps"],
            "n1_wall_s": runs["n1"]["wall_s"],
            "n1_final": runs["n1"]["final_step"],
            "comparisons": comparisons,
            "all_bit_exact": all_bit_exact,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def delta_extrapolation(report: dict) -> dict:
    """DIAGNOSTIC, not a gate (added after the first FAIL): least-squares line
    of angle vs delta for each fixed-m ladder, evaluated at delta = 0. Uses the
    two to four smallest-delta rungs of the series that ran to the end."""
    cases = report.get("cases", {})
    out = {}
    for tag in ("d_m3", "d_m4"):
        ns = [
            n for n in CASES
            if n in cases and tag in CASES[n].get("series", [])
            and cases[n].get("stop_reason") != "wall_clock_cap"
        ]
        ns = sorted(ns, key=lambda n: cases[n]["setup"]["delta"])[:4]
        if len(ns) < 2:
            continue
        res = {"rungs": ns}
        for key in ("mean_origin_deg", "mean_pca_deg"):
            xs = [cases[n]["setup"]["delta"] * 1000.0 for n in ns]
            ys = [cases[n]["analysis"][key] for n in ns]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            res[key] = {"intercept_deg": my - slope * mx, "slope_deg_per_mm": slope}
        out[tag] = res
    return out


def evaluate_gates(report: dict) -> tuple[bool, list[dict]]:
    checks = []
    cases = report.get("cases", {})
    for name in CASES:
        if name not in cases:
            continue
        c = cases[name]
        s = c["setup"]
        a = c["analysis"]
        v = c["v_crack_m_s"]
        checks.append(
            {
                "name": f"{name}_ran_to_end",
                "value": c.get("stop_reason", "unknown"),
                "band": "not stopped by the wall-clock cap",
                "passed": c.get("stop_reason") != "wall_clock_cap",
            }
        )
        checks.append(
            {
                "name": f"{name}_notch_symmetry",
                "value": abs(s["sev_left"] - s["sev_right"]),
                "band": "== 0",
                "passed": s["sev_left"] == s["sev_right"] and s["sev_left"] > 0,
            }
        )
        checks.append(
            {
                "name": f"{name}_crack_advance",
                "value": min(a["r_left_max"], a["r_right_max"]),
                "band": f">= {MIN_CRACK_ADVANCE_M:.3f} m",
                "passed": min(a["r_left_max"], a["r_right_max"]) >= MIN_CRACK_ADVANCE_M,
            }
        )
        checks.append(
            {
                "name": f"{name}_crack_angle_deg",
                "value": a["mean_origin_deg"],
                "band": f"[{ANGLE_MIN_DEG:.1f}, {ANGLE_MAX_DEG:.1f}] deg",
                "passed": ANGLE_MIN_DEG <= a["mean_origin_deg"] <= ANGLE_MAX_DEG,
            }
        )
        checks.append(
            {
                "name": f"{name}_angle_symmetry_deg",
                "value": a["sym_origin_deg"],
                "band": f"<= {SYMMETRY_MAX_DEG:.1f} deg",
                "passed": a["sym_origin_deg"] <= SYMMETRY_MAX_DEG,
            }
        )
        checks.append(
            {
                "name": f"{name}_sub_rayleigh_speed",
                "value": v,
                "band": f"(0, {C_R:.1f}) m/s",
                "passed": 0.0 < v < C_R,
            }
        )

    mpi = report.get("mpi_invariance")
    if mpi is not None:
        checks.append(
            {
                "name": "mpi_1_2_4_bit_exact",
                "value": 0.0 if mpi["all_bit_exact"] else 1.0,
                "band": "bit-exact (0.0 diff across 1/2/4 ranks)",
                "passed": bool(mpi["all_bit_exact"])
                and mpi["n1_final"].get("broken", 0) > 0,
            }
        )

    all_passed = all(ch["passed"] for ch in checks) and len(checks) > 0
    return all_passed, checks


def render_plot(report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = report.get("cases", {})
    if not cases:
        return

    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.8), dpi=150)

    # Panel A: Damage map of finest available resolution
    with_csv = [n for n in CASES if n in cases and (REPO / cases[n]["field_csv"]).is_file()]
    finest_name = min(
        with_csv or [n for n in CASES if n in cases],
        key=lambda n: (cases[n]["setup"]["delta"], -CASES[n]["m"]),
    )
    finest = cases[finest_name]
    csv_path = REPO / finest["field_csv"]
    ax = axes[0]
    if csv_path.is_file():
        xs, ys, dmgs = [], [], []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                xs.append(float(row["x0"]) * 1000.0)
                ys.append(float(row["y0"]) * 1000.0)
                dmgs.append(float(row["damage"]))
        sc = ax.scatter(xs, ys, c=dmgs, cmap="inferno", vmin=0.0, vmax=0.8, s=2.2, linewidths=0)
        plt.colorbar(sc, ax=ax, label="Damage $\\varphi$", fraction=0.046, pad=0.04)

    s = finest["setup"]
    xl = s["x_left"] * 1000.0
    xr = s["x_right"] * 1000.0
    yt = s["notch_len"] * 1000.0
    ax.plot([xl, xl], [0.0, yt], "c-", lw=1.6, label="Pre-notches ($a_0 = 50$ mm)")
    ax.plot([xr, xr], [0.0, yt], "c-", lw=1.6)
    # Reference 70 deg rays from both notch tips
    ray_len = 52.0
    for deg, ls, lbl in [(70.0, "--", REF_LABEL)]:
        rad = math.radians(deg)
        dx_r = ray_len * math.sin(rad)
        dy_r = ray_len * math.cos(rad)
        ax.plot([xr, xr + dx_r], [yt, yt + dy_r], color="lime", ls=ls, lw=1.1, label=lbl)
        ax.plot([xl, xl - dx_r], [yt, yt + dy_r], color="lime", ls=ls, lw=1.1)
    ax.set_aspect("equal")
    ax.set_xlim(0.0, s["plate"][0] * 1000.0)
    ax.set_ylim(0.0, s["plate"][1] * 1000.0)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_title(
        f"Damage field ({finest_name}, $\\delta = {s['delta']*1000:.2f}$ mm, "
        f"$\\Delta x = {s['dx']*1000:.3f}$ mm)\n"
        f"$\\theta = {finest['analysis']['mean_origin_deg']:.2f}^\\circ$"
    )
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    order = [n for n in CASES if n in cases]

    def series(tag: str) -> list[str]:
        return [n for n in order if tag in CASES[n].get("series", [])]

    def ref_bands(ax) -> None:
        ax.axhspan(ANGLE_MIN_DEG, ANGLE_MAX_DEG, color="#2ca02c", alpha=0.12,
                   label=f"pass band [{ANGLE_MIN_DEG:.0f}°, {ANGLE_MAX_DEG:.0f}°]")
        ax.axhline(70.0, color="#2ca02c", lw=1.4, label=REF_LABEL)
        ax.axhline(70.53, color="#d62728", ls=":", lw=1.2, label="LEFM mode II: 70.53°")

    all_th = [cases[n]["analysis"][k] for n in order for k in ("mean_origin_deg", "mean_pca_deg")]
    y_lo = min(all_th + [ANGLE_MIN_DEG]) - 3.0

    # Panel B: delta-ladders at fixed m = 3 and m = 4
    ax = axes[1]
    ref_bands(ax)
    for tag, col, lbl in [("d_m3", "#1f77b4", "m = 3"), ("d_m4", "#9467bd", "m = 4")]:
        ns = series(tag)
        if not ns:
            continue
        ds = [cases[n]["setup"]["delta"] * 1000.0 for n in ns]
        ax.plot(ds, [cases[n]["analysis"]["mean_origin_deg"] for n in ns], "o-", color=col,
                lw=2.0, ms=6, label=f"{lbl}, tip-anchored (gated)")
        ax.plot(ds, [cases[n]["analysis"]["mean_pca_deg"] for n in ns], "s--", color=col,
                lw=1.2, ms=4, alpha=0.8, label=f"{lbl}, PCA slope (diag.)")
        ex = delta_extrapolation(report).get(tag)
        if ex:
            fit = ex["mean_origin_deg"]
            d_fit = [0.0, min(cases[n]["setup"]["delta"] * 1000.0 for n in ex["rungs"])]
            ax.plot(d_fit, [fit["intercept_deg"] + fit["slope_deg_per_mm"] * d for d in d_fit],
                    ":", color=col, lw=1.2,
                    label=f"{lbl} linear $\\delta\\to0$: {fit['intercept_deg']:.1f}° (diag.)")
    ax.set_xlim(max(cases[n]["setup"]["delta"] * 1000.0 for n in order) + 0.5, 0.0)
    ax.set_ylim(y_lo, 75.0)
    ax.set_xlabel("Horizon $\\delta$ [mm]")
    ax.set_ylabel("Crack angle $\\theta$ [deg]")
    ax.set_title("$\\delta$-convergence at fixed $m$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=6.5)

    # Panel D: m-ladders at fixed delta
    ax = axes[3]
    ref_bands(ax)
    for tag, col, lbl in [("m_d9", "#8c564b", "δ = 9 mm"), ("m_d4p5", "#17becf", "δ = 4.5 mm")]:
        ns = series(tag)
        if not ns:
            continue
        ms_ = [CASES[n]["m"] for n in ns]
        ax.plot(ms_, [cases[n]["analysis"]["mean_origin_deg"] for n in ns], "o-", color=col,
                lw=2.0, ms=6, label=f"{lbl}, tip-anchored (gated)")
        ax.plot(ms_, [cases[n]["analysis"]["mean_pca_deg"] for n in ns], "s--", color=col,
                lw=1.2, ms=4, alpha=0.8, label=f"{lbl}, PCA slope (diag.)")
    ax.set_ylim(y_lo, 75.0)
    ax.set_xlabel("$m = \\delta / \\Delta x$")
    ax.set_ylabel("Crack angle $\\theta$ [deg]")
    ax.set_title("$m$-convergence at fixed $\\delta$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=6.5)

    # Panel C: Crack tip advance r(t) vs time
    ax = axes[2]
    for n in order:
        h = cases[n]["history"]
        ts = [row["t"] * 1.0e6 for row in h]
        rs = [0.5 * (row["r_left"] + row["r_right"]) * 1000.0 for row in h]
        ax.plot(
            ts,
            rs,
            lw=1.2,
            label=f"{n} ($m={CASES[n]['m']:.0f}$, $v={cases[n]['v_crack_m_s']:.0f}$ m/s)",
        )
    ax.set_xlabel("Time $t$ [$\\mu$s]")
    ax.set_ylabel("Mean crack-tip distance $r(t)$ [mm]")
    ax.set_title(f"Crack tip trajectory ($c_R = {C_R:.0f}$ m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=5.5, ncol=2)

    fig.suptitle(
        "Kalthoff–Winkler (1987) Dynamic Impact Benchmark — Ordinary State-Based LPS ($\\nu = 0.30$)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_plot = PLOTS_DIR / "kalthoff_winkler_validation.png"
    fig.savefig(out_plot)
    plt.close(fig)
    print(f"Wrote {out_plot.relative_to(REPO)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", choices=list(CASES.keys()), nargs="+", help="Run only these cases"
    )
    parser.add_argument("--with-mpi", action="store_true", help="Also run 1/2/4-rank bit-exact MPI check")
    parser.add_argument("--mpi-only", action="store_true", help="Run only 1/2/4-rank bit-exact MPI check")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from existing report JSON")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report JSON path (default kalthoff_report.json); lets independent cases run concurrently",
    )
    parser.add_argument(
        "--merge",
        type=Path,
        nargs="*",
        default=[],
        help="Merge these partial report JSONs into the report, then evaluate gates and plot",
    )
    args = parser.parse_args()
    global REPORT_PATH
    if args.report is not None:
        REPORT_PATH = args.report.resolve()

    if args.plot_only:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        render_plot(report)
        return

    report = (
        json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        if REPORT_PATH.is_file()
        else {"cases": {}}
    )

    for part in args.merge:
        sub = json.loads(Path(part).read_text(encoding="utf-8"))
        report.setdefault("cases", {}).update(sub.get("cases", {}))
        if "mpi_invariance" in sub:
            report["mpi_invariance"] = sub["mpi_invariance"]

    if args.merge:
        pass
    elif not args.mpi_only:
        serial_bin = build_example(
            EXAMPLE,
            release=True,
            no_default_features=True,
            features=["precision-double"],
        )
        run_names = args.case if args.case else list(CASES)
        needs_mpi = any("grid" in CASES[n] for n in run_names)
        mpi_bin = build_example(EXAMPLE, release=True) if needs_mpi else None
        for name in run_names:
            print(f"=== Running Kalthoff-Winkler case: {name} ===")
            res = run_serial_case(name, serial_bin, mpi_bin)
            report.setdefault("cases", {})[name] = res
            a = res["analysis"]
            print(
                f"  {name}: angle_origin={a['mean_origin_deg']:.2f} deg "
                f"(L={a['left']['angle_origin_deg']:.2f}, R={a['right']['angle_origin_deg']:.2f}), "
                f"angle_pca={a['mean_pca_deg']:.2f} deg, "
                f"r_max=({a['r_left_max']*1000:.1f}, {a['r_right_max']*1000:.1f}) mm, "
                f"v={res['v_crack_m_s']:.1f} m/s, wall={res['wall_s']:.1f} s"
            )

    if (args.with_mpi or args.mpi_only) and not args.merge:
        mpi_bin = build_example(EXAMPLE, release=True)
        print("=== Running Kalthoff-Winkler 1/2/4-rank MPI bit-exact invariance ===")
        mpi_res = run_mpi_invariance(mpi_bin)
        report["mpi_invariance"] = mpi_res
        for label, comp in mpi_res["comparisons"].items():
            print(
                f"  {label} ({comp['ranks']} ranks): bit_exact={comp['bit_exact']} "
                f"max_pos={comp['max_pos_abs']:.3e} max_vel={comp['max_vel_abs']:.3e} "
                f"max_force={comp['max_force_abs']:.3e} max_theta={comp['max_theta_abs']:.3e} "
                f"max_dmg={comp['max_damage_abs']:.3e}"
            )

    all_passed, checks = evaluate_gates(report)
    report["checks"] = checks
    report["delta_extrapolation_diagnostic"] = delta_extrapolation(report)
    for tag, ex in report["delta_extrapolation_diagnostic"].items():
        print(
            f"  [diag] {tag}: delta->0 linear extrapolation over {ex['rungs']}: "
            f"tip-anchored {ex['mean_origin_deg']['intercept_deg']:.2f} deg, "
            f"PCA {ex['mean_pca_deg']['intercept_deg']:.2f} deg"
        )
    report["passed"] = all_passed
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.mpi_only:
        try:
            render_plot(report)
        except Exception as exc:
            print(f"Warning: plot rendering skipped ({exc})")

    for ch in checks:
        tag = "PASS" if ch["passed"] else "FAIL"
        print(f"  [{tag}] {ch['name']}: {ch['value']} (band: {ch['band']})")

    if not all_passed:
        raise SystemExit("ONE OR MORE KALTHOFF-WINKLER GATES FAILED")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
