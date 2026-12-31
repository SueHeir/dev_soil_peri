#!/usr/bin/env python3
"""Validation gate for incompressible-fluid and high-beta 1-D Terzaghi consolidation.

Validates `soil_peri_poro`'s fixed-stress implicit backward-Euler solver
(`PoroCouplingScheme::FixedStressImplicit` / `fixed_stress_implicit_iteration`)
and undrained-split coupling (`PoroCouplingScheme::UndrainedExplicit`) against
the classical analytical Fourier-series reference in
`examples/pd_terzaghi_consolidation/reference.py` WITHOUT relaxing pass bands.

CHECKS (all pass bands fixed before the run, matching or tightening
`pd_terzaghi_consolidation`):
  A. Reference selftest (`reference.py selftest` exit 0) & Biot c_v reduction
     to soil-mechanics c_v at S_eps = 0 (< 1e-12 rel).
  B. Single-drained incompressible limit (S_eps = 0, beta = inf, nz = 24, m = 3):
       * L2(p/p0 - u_ref/u0) <= 3.5e-2 all snapshots, <= 1.5e-2 for Tv >= 0.5
       * Linf(p/p0 - u_ref/u0) <= 5.0e-2 all snapshots
  C. Single-drained incompressible consolidation & settlement:
       * |U_p - U_ref| <= 2.5e-2 all snapshots
       * |s - s_ref|/s_final <= 3.5e-2 all, <= 1.5e-2 at Tv = 1.5
       * |U_s - U_ref| <= 6.0e-2 for Tv >= 0.197
       * Mechanical equilibrium resid_rel <= 1.0e-4 at all snapshots
  D. Double-drained incompressible limit (S_eps = 0, beta = inf, nz = 32, m = 3):
       * L2 <= 4.5e-2 all, <= 2.0e-2 for Tv >= 0.5
       * Linf <= 6.5e-2 all
       * Midplane symmetry max_z |p(z) - p(H - z)| / p0 <= 1.0e-2
  E. Double-drained incompressible consolidation, settlement & H_d^2 scaling:
       * |U_p - U_ref| <= 2.5e-2 all
       * |s - s_ref|/s_final <= 4.5e-2 all, <= 2.0e-2 at Tv = 1.5
       * |U_s - U_ref| <= 7.0e-2 for Tv >= 0.197
       * t_double(Tv=0.5) / t_single(Tv=0.5) in 0.25 +/- 0.01
  F. High-beta sweep across the explicit drained-split ceiling (beta = 1):
       * FixedStressImplicit across beta in {0.5, 2, 10, 100, inf}:
         L2 <= 2.5e-2 and |s - s_ref|/s_final <= 2.5e-2 at Tv = 0.197
       * DrainedExplicit at beta = 2.0 > 1 diverges (proving ceiling)
       * UndrainedExplicit at beta = 2.0 > 1 stays stable and matches
         reference.py within L2 <= 3.5e-2 at Tv = 0.197
  G. delta-convergence at S_eps = 0 (m = 3 fixed, nz = 12, 18, 24 ->
     delta/H = 1/4, 1/6, 1/8):
       * Both p_L2 and |s - s_ref|/s_final decrease monotonically toward the
         local Terzaghi solution at Tv = 0.197.
"""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REF_DIR = os.path.join(REPO, "examples", "pd_terzaghi_consolidation")
sys.path.insert(0, REF_DIR)
import reference as ref  # noqa: E402

EXAMPLE = "pd_terzaghi_undrained"
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT = os.path.join(HERE, "terzaghi_undrained_report.json")
SVG_PLOT = os.path.join(PLOTDIR, "terzaghi_undrained_validation.svg")

HOST = host_label()
ARCH = f"{platform.system()}/{platform.machine()}"

E_MOD = 1.0e7
NU = 0.2
RHO = 1000.0
K_BULK = E_MOD / (3.0 * (1.0 - 2.0 * NU))
MU_SHEAR = E_MOD / (2.0 * (1.0 + NU))
M_OED = K_BULK + (4.0 / 3.0) * MU_SHEAR
ALPHA = 1.0
VISC = 1.0e-3
LOAD_Q = 1.0e4
HEIGHT = 1.0
C_V_TARGET = 2.0


def build_binary() -> str:
    cmd = [
        "cargo", "build", "--release",
        "--no-default-features", "--features", "precision-double",
        "--example", EXAMPLE,
    ]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"cargo build failed with rc={proc.returncode}")
    return os.path.join(REPO, "target", "release", "examples", EXAMPLE)


def make_toml(
    nz: int,
    m_ratio: int,
    drainage: str,
    solver_mode: str,
    coupling_scheme: str,
    s_eps: float,
    k0: float,
    dt: float,
    steps: int,
    consolidation_steps: int,
    snapshot_tvs,
    damping_ratio: float = 1.0,
) -> str:
    dx = HEIGHT / nz
    delta = m_ratio * dx
    lat_max = (2 * m_ratio + 1) * dx
    z_min = -(m_ratio + 0.5) * dx
    z_max = HEIGHT + (m_ratio + 0.5) * dx
    bin_size = delta * 1.08
    tv_str = ", ".join(f"{v:.6g}" for v in snapshot_tvs)
    return f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.35
x_high = {lat_max + 0.35:.16g}
y_low = -0.35
y_high = {lat_max + 0.35:.16g}
z_low = -0.50
z_high = 1.50
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16g}
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = {delta:.16g}

[[dev_soil_peri.materials]]
name = "poroelastic"
youngs_mod = {E_MOD:.16g}
poisson_ratio = {NU:.16g}
density = {RHO:.16g}

[[dev_soil_peri.lattice]]
material = "poroelastic"
min = [0.0, 0.0, {z_min:.16g}]
max = [{lat_max:.16g}, {lat_max:.16g}, {z_max:.16g}]
spacing = {dx:.16g}

[peri_poro]
biot_alpha = {ALPHA:.16g}
storage = {s_eps:.16g}
viscosity = {VISC:.16g}
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
coupling_scheme = "{coupling_scheme}"
implicit_tol = 1.0e-11
implicit_max_iters = 200
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = {k0:.16g}

[terzaghi]
height = {HEIGHT:.16g}
load = {LOAD_Q:.16g}
drainage = "{drainage}"
solver_mode = "{solver_mode}"
damping_ratio = {damping_ratio:.16g}
fs_tol = 1.0e-6
fs_max_iters = 40
qm_tol = 1.0e-6
qm_max_iters = 2000
consolidation_steps = {consolidation_steps}
snapshot_tvs = [{tv_str}]

[output]
dir = "examples/pd_terzaghi_undrained"

[run]
steps = {steps}
dt = {dt:.16g}
thermo = {max(steps, 1)}
"""


def parse_kv(line: str):
    out = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def run_case(binary: str, tag: str, toml_text: str):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg_path = os.path.join(OUTDIR, f"{tag}.toml")
    log_path = os.path.join(OUTDIR, f"run_{tag}.log")
    with open(cfg_path, "w") as f:
        f.write(toml_text)
    t0 = time.monotonic()
    proc = subprocess.run([binary, cfg_path], cwd=REPO, capture_output=True, text=True)
    wall = time.monotonic() - t0
    with open(log_path, "w") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"Case {tag} failed rc={proc.returncode}; see {log_path}")

    meta = {"wall_s": wall, "diverged": False, "snapshots": {}, "profiles": {}}
    for line in proc.stdout.splitlines():
        if line.startswith(("CONFIG ", "MATERIAL ", "PORO ", "LOAD ", "STABILITY ", "SOLVER_STATS ")):
            meta.update(parse_kv(line))
        elif line.startswith("SNAPSHOT "):
            kv = parse_kv(line)
            tv_key = f"{kv['Tv_target']:.6f}"
            meta["snapshots"][tv_key] = kv
            meta["profiles"].setdefault(tv_key, [])
        elif line.startswith("PROFILE "):
            kv = parse_kv(line)
            tv_key = f"{kv['Tv_target']:.6f}"
            meta["profiles"].setdefault(tv_key, []).append(kv)
        elif line.startswith("TERZAGHI_DONE "):
            kv = parse_kv(line)
            meta["diverged"] = (kv.get("diverged") == "true")
    return meta


def evaluate_case(meta, double_drained: bool):
    h_d = ref.drainage_length(HEIGHT, double_drained=double_drained)
    s_u = meta["s_undrained"]
    s_f = meta["s_final"]
    metrics = {}
    for tv_key, snap in meta["snapshots"].items():
        tv = snap["Tv"]
        prof = meta["profiles"][tv_key]
        errs = []
        p_vals = []
        z_vals = []
        ref_vals = []
        for row in prof:
            z = row["z"]
            p_r = row["p_ratio"]
            u_r = ref.terzaghi_pore_pressure_ratio(z, tv, h_d, double_drained=double_drained)
            errs.append(p_r - u_r)
            p_vals.append(p_r)
            z_vals.append(z)
            ref_vals.append(u_r)
        l2 = math.sqrt(sum(e * e for e in errs) / len(errs))
        linf = max(abs(e) for e in errs)
        u_ref = ref.terzaghi_degree_of_consolidation(tv)
        s_ref = s_u + u_ref * (s_f - s_u)
        sym_err = 0.0
        if double_drained:
            n = len(p_vals)
            sym_err = max(abs(p_vals[i] - p_vals[n - 1 - i]) for i in range(n))
        metrics[tv_key] = {
            "Tv_target": snap["Tv_target"],
            "Tv": tv,
            "t": snap["t"],
            "p_L2": l2,
            "p_Linf": linf,
            "U_p": snap["U_p"],
            "U_s": snap["U_s"],
            "U_ref": u_ref,
            "U_p_err": abs(snap["U_p"] - u_ref),
            "U_s_err": abs(snap["U_s"] - u_ref),
            "s": snap["settlement"],
            "s_ref": s_ref,
            "s_rel_err": abs(snap["settlement"] - s_ref) / s_f,
            "resid_rel": snap["resid_rel"],
            "sym_err": sym_err,
            "z": z_vals,
            "p_ratio": p_vals,
            "u_ref_profile": ref_vals,
        }
    return metrics


def write_svg_plot(report: dict):
    os.makedirs(PLOTDIR, exist_ok=True)
    w, h = 1120, 760
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222;} .title{font-size:15px;font-weight:bold;} .sub{font-size:12px;font-weight:bold;} .ax{font-size:10px;fill:#444;} .leg{font-size:10px;}</style>',
        f'<text x="560" y="26" text-anchor="middle" class="title">Incompressible-Fluid Terzaghi Consolidation (S_eps = 0, beta = inf) &amp; High-Beta Sweep</text>',
        f'<text x="560" y="42" text-anchor="middle" class="ax">soil_peri_poro FixedStressImplicit / UndrainedExplicit vs reference.py | Host: {report["host"]} ({report["arch"]})</text>',
    ]

    def panel_box(px, py, pw, ph, title, xlabel, ylabel):
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>')
        lines.append(f'<text x="{px + pw/2}" y="{py - 8}" text-anchor="middle" class="sub">{title}</text>')
        lines.append(f'<text x="{px + pw/2}" y="{py + ph + 28}" text-anchor="middle" class="ax">{xlabel}</text>')
        lines.append(f'<text x="{px - 34}" y="{py + ph/2}" text-anchor="middle" transform="rotate(-90 {px - 34} {py + ph/2})" class="ax">{ylabel}</text>')

    def map_x(val, xmin, xmax, px, pw):
        return px + (val - xmin) / (xmax - xmin) * pw

    def map_y(val, ymin, ymax, py, ph):
        return py + ph - (val - ymin) / (ymax - ymin) * ph

    # Panel 1: Single-drained profiles (S_eps = 0)
    px, py, pw, ph = 70, 75, 450, 270
    panel_box(px, py, pw, ph, "(a) Single-Drained (S_eps = 0, H_d = H)", "Depth z / H", "Excess Pore Pressure p / p_0")
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = map_x(tick, 0.0, 1.0, px, pw)
        ty = map_y(tick, 0.0, 1.05, py, ph)
        lines.append(f'<line x1="{tx:.1f}" y1="{py}" x2="{tx:.1f}" y2="{py+ph}" stroke="#eee"/>')
        lines.append(f'<text x="{tx:.1f}" y="{py+ph+13}" text-anchor="middle" class="ax">{tick:.2f}</text>')
        lines.append(f'<line x1="{px}" y1="{ty:.1f}" x2="{px+pw}" y2="{ty:.1f}" stroke="#eee"/>')
        lines.append(f'<text x="{px-6}" y="{ty+3:.1f}" text-anchor="end" class="ax">{tick:.2f}</text>')
    single_m = report["single_drained"]["metrics"]
    for idx, tv_key in enumerate(sorted(single_m.keys(), key=lambda k: single_m[k]["Tv_target"])):
        m = single_m[tv_key]
        col = colors[idx % len(colors)]
        pts_ref = " ".join(f"{map_x(z,0,1,px,pw):.1f},{map_y(u,0,1.05,py,ph):.1f}" for z, u in zip(m["z"], m["u_ref_profile"]))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="4,3" points="{pts_ref}"/>')
        for z, p in zip(m["z"][::2], m["p_ratio"][::2]):
            lines.append(f'<circle cx="{map_x(z,0,1,px,pw):.1f}" cy="{map_y(p,0,1.05,py,ph):.1f}" r="2.8" fill="{col}"/>')
        lines.append(f'<text x="{px+pw-8}" y="{py+16+idx*13}" text-anchor="end" class="leg" fill="{col}">Tv={m["Tv_target"]:g} (L2={m["p_L2"]:.3f})</text>')

    # Panel 2: Double-drained profiles (S_eps = 0)
    px2, py2 = 610, 75
    panel_box(px2, py2, pw, ph, "(b) Double-Drained (S_eps = 0, H_d = H/2)", "Depth z / H", "Excess Pore Pressure p / p_0")
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = map_x(tick, 0.0, 1.0, px2, pw)
        ty = map_y(tick, 0.0, 1.05, py2, ph)
        lines.append(f'<line x1="{tx:.1f}" y1="{py2}" x2="{tx:.1f}" y2="{py2+ph}" stroke="#eee"/>')
        lines.append(f'<text x="{tx:.1f}" y="{py2+ph+13}" text-anchor="middle" class="ax">{tick:.2f}</text>')
        lines.append(f'<line x1="{px2}" y1="{ty:.1f}" x2="{px2+pw}" y2="{ty:.1f}" stroke="#eee"/>')
        lines.append(f'<text x="{px2-6}" y="{ty+3:.1f}" text-anchor="end" class="ax">{tick:.2f}</text>')
    double_m = report["double_drained"]["metrics"]
    for idx, tv_key in enumerate(sorted(double_m.keys(), key=lambda k: double_m[k]["Tv_target"])):
        m = double_m[tv_key]
        col = colors[idx % len(colors)]
        pts_ref = " ".join(f"{map_x(z,0,1,px2,pw):.1f},{map_y(u,0,1.05,py2,ph):.1f}" for z, u in zip(m["z"], m["u_ref_profile"]))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="4,3" points="{pts_ref}"/>')
        for z, p in zip(m["z"][::2], m["p_ratio"][::2]):
            lines.append(f'<circle cx="{map_x(z,0,1,px2,pw):.1f}" cy="{map_y(p,0,1.05,py2,ph):.1f}" r="2.6" fill="{col}"/>')
        lines.append(f'<text x="{px2+pw-8}" y="{py2+16+idx*13}" text-anchor="end" class="leg" fill="{col}">Tv={m["Tv_target"]:g} (L2={m["p_L2"]:.3f})</text>')

    # Panel 3: U(Tv) consolidation curve (single & double, U_p & U_s)
    px3, py3 = 70, 425
    panel_box(px3, py3, pw, ph, "(c) Consolidation U(T_v) at S_eps = 0 (U_p and U_s)", "Time Factor T_v", "Degree of Consolidation U")
    for txv in [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]:
        tx = map_x(txv, 0.0, 1.6, px3, pw)
        lines.append(f'<line x1="{tx:.1f}" y1="{py3}" x2="{tx:.1f}" y2="{py3+ph}" stroke="#eee"/>')
        lines.append(f'<text x="{tx:.1f}" y="{py3+ph+13}" text-anchor="middle" class="ax">{txv:.1f}</text>')
    for tyv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ty = map_y(tyv, 0.0, 1.05, py3, ph)
        lines.append(f'<line x1="{px3}" y1="{ty:.1f}" x2="{px3+pw}" y2="{ty:.1f}" stroke="#eee"/>')
        lines.append(f'<text x="{px3-6}" y="{ty+3:.1f}" text-anchor="end" class="ax">{tyv:.2f}</text>')
    ref_curve = []
    for i in range(161):
        tv = 1.6 * i / 160.0
        ref_curve.append(f"{map_x(tv,0,1.6,px3,pw):.1f},{map_y(ref.terzaghi_degree_of_consolidation(tv),0,1.05,py3,ph):.1f}")
    lines.append(f'<polyline fill="none" stroke="#111" stroke-width="1.8" points="{" ".join(ref_curve)}"/>')
    for m in single_m.values():
        cx = map_x(m["Tv"], 0, 1.6, px3, pw)
        lines.append(f'<circle cx="{cx:.1f}" cy="{map_y(m["U_p"],0,1.05,py3,ph):.1f}" r="4.0" fill="#1f77b4"/>')
        lines.append(f'<rect x="{cx-3.2:.1f}" y="{map_y(m["U_s"],0,1.05,py3,ph)-3.2:.1f}" width="6.4" height="6.4" fill="none" stroke="#d62728" stroke-width="1.6"/>')
    for m in double_m.values():
        cx = map_x(m["Tv"], 0, 1.6, px3, pw)
        lines.append(f'<circle cx="{cx:.1f}" cy="{map_y(m["U_p"],0,1.05,py3,ph):.1f}" r="2.6" fill="#2ca02c"/>')
    lines.append(f'<text x="{px3+pw-10}" y="{py3+ph-42}" text-anchor="end" class="leg">Black line: Terzaghi analytic U(Tv)</text>')
    lines.append(f'<text x="{px3+pw-10}" y="{py3+ph-28}" text-anchor="end" class="leg" fill="#1f77b4">Blue circles: Single U_p | Red squares: Single U_s</text>')
    lines.append(f'<text x="{px3+pw-10}" y="{py3+ph-14}" text-anchor="end" class="leg" fill="#2ca02c">Green dots: Double U_p</text>')

    # Panel 4: Beta-sweep & m-convergence error bars
    px4, py4 = 610, 425
    panel_box(px4, py4, pw, ph, "(d) Beta-Sweep Across Ceiling (beta=1) at T_v = 0.197", "Coupling Ratio beta = alpha^2 / (S_eps M)", "Error at T_v = 0.197")
    beta_rows = report["beta_sweep"]["fixed_stress_rows"]
    labels = [r["label"] for r in beta_rows] + ["Undr(b=2)"]
    p_errs = [r["p_L2"] for r in beta_rows] + [report["beta_sweep"]["undrained_beta2"]["p_L2"]]
    s_errs = [r["s_rel_err"] for r in beta_rows] + [report["beta_sweep"]["undrained_beta2"]["s_rel_err"]]
    ymax_e = 0.04
    for tyv in [0.0, 0.01, 0.02, 0.03, 0.04]:
        ty = map_y(tyv, 0.0, ymax_e, py4, ph)
        lines.append(f'<line x1="{px4}" y1="{ty:.1f}" x2="{px4+pw}" y2="{ty:.1f}" stroke="#eee"/>')
        lines.append(f'<text x="{px4-6}" y="{ty+3:.1f}" text-anchor="end" class="ax">{tyv:.2f}</text>')
    # Pass band line at 0.025
    y_band = map_y(0.025, 0.0, ymax_e, py4, ph)
    lines.append(f'<line x1="{px4}" y1="{y_band:.1f}" x2="{px4+pw}" y2="{y_band:.1f}" stroke="#d62728" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{px4+pw-6}" y="{y_band-4:.1f}" text-anchor="end" class="leg" fill="#d62728">Fixed-stress band (0.025)</text>')
    n_bars = len(labels)
    step_x = pw / (n_bars + 1)
    for i, (lbl, pe, se) in enumerate(zip(labels, p_errs, s_errs)):
        bx = px4 + (i + 1) * step_x
        y_p = map_y(min(pe, ymax_e), 0.0, ymax_e, py4, ph)
        y_s = map_y(min(se, ymax_e), 0.0, ymax_e, py4, ph)
        y0 = map_y(0.0, 0.0, ymax_e, py4, ph)
        lines.append(f'<rect x="{bx-13:.1f}" y="{y_p:.1f}" width="12" height="{y0-y_p:.1f}" fill="#1f77b4"/>')
        lines.append(f'<rect x="{bx+1:.1f}" y="{y_s:.1f}" width="12" height="{y0-y_s:.1f}" fill="#ff7f0e"/>')
        lines.append(f'<text x="{bx:.1f}" y="{py4+ph+13}" text-anchor="middle" class="ax">{lbl}</text>')
    lines.append(f'<text x="{px4+8}" y="{py4+16}" class="leg" fill="#1f77b4">Blue: p L2 err</text>')
    lines.append(f'<text x="{px4+95}" y="{py4+16}" class="leg" fill="#ff7f0e">Orange: |s-s_ref|/s_f</text>')
    lines.append(f'<text x="{px4+8}" y="{py4+30}" class="leg" fill="#d62728">DrainedExplicit(beta=2): DIVERGED (ceiling confirmed)</text>')

    lines.append("</svg>")
    with open(SVG_PLOT, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        with open(REPORT) as f:
            report = json.load(f)
        write_svg_plot(report)
        print(f"Regenerated {SVG_PLOT} from {REPORT}")
        return 0

    t_start = time.monotonic()
    checks = []

    def record(name: str, ok: bool, detail: str):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}: {name} ({detail})")

    # Check A: reference.py selftest & Biot c_v at S_eps = 0
    ref_ok = ref.selftest(verbose=False)
    s_uni_inc = (ALPHA * ALPHA) / M_OED
    k0_inc = C_V_TARGET * VISC * s_uni_inc
    cv_biot = ref.consolidation_coeff_biot(k0_inc, VISC, ALPHA, M_OED, S_eps=0.0)
    cv_soil = ref.consolidation_coeff_soil(k0_inc * 9810.0 / VISC, 9810.0, 1.0 / M_OED)
    cv_rel = abs(cv_biot - cv_soil) / cv_soil
    record("A_reference_selftest_and_cv", ref_ok and cv_rel < 1e-12, f"selftest={ref_ok}, cv_rel={cv_rel:.2e}")

    binary = build_binary()

    # Check B & C: Single-drained incompressible limit (S_eps = 0, nz = 24, m = 3)
    tvs = [0.05, 0.197, 0.5, 1.0, 1.5]
    single_meta = run_case(
        binary,
        "single_incompressible",
        make_toml(
            nz=24, m_ratio=3, drainage="single",
            solver_mode="fixed_stress_implicit", coupling_scheme="fixed_stress_implicit",
            s_eps=0.0, k0=k0_inc, dt=5.0e-3, steps=1, consolidation_steps=150,
            snapshot_tvs=tvs,
        ),
    )
    single_m = evaluate_case(single_meta, double_drained=False)
    s_max_l2 = max(m["p_L2"] for m in single_m.values())
    s_late_l2 = max(m["p_L2"] for m in single_m.values() if m["Tv_target"] >= 0.5)
    s_max_linf = max(m["p_Linf"] for m in single_m.values())
    s_max_up = max(m["U_p_err"] for m in single_m.values())
    s_max_srel = max(m["s_rel_err"] for m in single_m.values())
    s_end_srel = single_m["1.500000"]["s_rel_err"]
    s_max_us = max(m["U_s_err"] for m in single_m.values() if m["Tv_target"] >= 0.197)
    s_max_res = max(m["resid_rel"] for m in single_m.values())

    record("B_single_p_L2_all", s_max_l2 <= 3.5e-2, f"max_L2={s_max_l2:.4e} <= 3.5e-2")
    record("B_single_p_L2_late", s_late_l2 <= 1.5e-2, f"late_L2={s_late_l2:.4e} <= 1.5e-2")
    record("B_single_p_Linf", s_max_linf <= 5.0e-2, f"max_Linf={s_max_linf:.4e} <= 5.0e-2")
    record("C_single_Up", s_max_up <= 2.5e-2, f"max_|U_p-U_ref|={s_max_up:.4e} <= 2.5e-2")
    record("C_single_s_all", s_max_srel <= 3.5e-2, f"max_s_rel={s_max_srel:.4e} <= 3.5e-2")
    record("C_single_s_final", s_end_srel <= 1.5e-2, f"end_s_rel={s_end_srel:.4e} <= 1.5e-2")
    record("C_single_Us", s_max_us <= 6.0e-2, f"max_|U_s-U_ref|={s_max_us:.4e} <= 6.0e-2")
    record("C_single_equil", s_max_res <= 1.0e-4, f"max_resid={s_max_res:.3e} <= 1.0e-4")

    # Check D & E: Double-drained incompressible limit (S_eps = 0, nz = 32, m = 3, H_d = 0.5)
    # At c_v = 2.0 and H_d = 0.5, t_cons = H_d^2 / c_v = 0.125 s, so Tv = 1.5 -> t = 0.1875 s.
    double_meta = run_case(
        binary,
        "double_incompressible",
        make_toml(
            nz=32, m_ratio=3, drainage="double",
            solver_mode="fixed_stress_implicit", coupling_scheme="fixed_stress_implicit",
            s_eps=0.0, k0=k0_inc, dt=1.25e-3, steps=1, consolidation_steps=150,
            snapshot_tvs=tvs,
        ),
    )
    double_m = evaluate_case(double_meta, double_drained=True)
    d_max_l2 = max(m["p_L2"] for m in double_m.values())
    d_late_l2 = max(m["p_L2"] for m in double_m.values() if m["Tv_target"] >= 0.5)
    d_max_linf = max(m["p_Linf"] for m in double_m.values())
    d_max_sym = max(m["sym_err"] for m in double_m.values())
    d_max_up = max(m["U_p_err"] for m in double_m.values())
    d_max_srel = max(m["s_rel_err"] for m in double_m.values())
    d_end_srel = double_m["1.500000"]["s_rel_err"]
    d_max_us = max(m["U_s_err"] for m in double_m.values() if m["Tv_target"] >= 0.197)
    t_ratio = double_m["0.500000"]["t"] / single_m["0.500000"]["t"]

    record("D_double_p_L2_all", d_max_l2 <= 4.5e-2, f"max_L2={d_max_l2:.4e} <= 4.5e-2")
    record("D_double_p_L2_late", d_late_l2 <= 2.0e-2, f"late_L2={d_late_l2:.4e} <= 2.0e-2")
    record("D_double_p_Linf", d_max_linf <= 6.5e-2, f"max_Linf={d_max_linf:.4e} <= 6.5e-2")
    record("D_double_sym", d_max_sym <= 1.0e-2, f"max_sym={d_max_sym:.3e} <= 1.0e-2")
    record("E_double_Up", d_max_up <= 2.5e-2, f"max_|U_p-U_ref|={d_max_up:.4e} <= 2.5e-2")
    record("E_double_s_all", d_max_srel <= 4.5e-2, f"max_s_rel={d_max_srel:.4e} <= 4.5e-2")
    record("E_double_s_final", d_end_srel <= 2.0e-2, f"end_s_rel={d_end_srel:.4e} <= 2.0e-2")
    record("E_double_Us", d_max_us <= 7.0e-2, f"max_|U_s-U_ref|={d_max_us:.4e} <= 7.0e-2")
    record("E_drainage_scaling", abs(t_ratio - 0.25) <= 1.0e-2, f"t_double/t_single={t_ratio:.6f} vs 0.25 +/- 0.01")

    # Check F: Beta-sweep across the drained-split ceiling (beta = 1)
    beta_cases = [
        ("0.5", 2.0 / M_OED),
        ("2", 0.5 / M_OED),
        ("10", 0.1 / M_OED),
        ("100", 0.01 / M_OED),
        ("inf", 0.0),
    ]
    fs_beta_rows = []
    for lbl, s_eps_val in beta_cases:
        s_uni = s_eps_val + (ALPHA * ALPHA) / M_OED
        k0_b = C_V_TARGET * VISC * s_uni
        meta_b = run_case(
            binary,
            f"beta_{lbl}",
            make_toml(
                nz=24, m_ratio=3, drainage="single",
                solver_mode="fixed_stress_implicit", coupling_scheme="fixed_stress_implicit",
                s_eps=s_eps_val, k0=k0_b, dt=1.97e-3, steps=1, consolidation_steps=50,
                snapshot_tvs=[0.197],
            ),
        )
        m_b = evaluate_case(meta_b, double_drained=False)["0.197000"]
        fs_beta_rows.append({
            "label": f"b={lbl}",
            "s_eps": s_eps_val,
            "p_L2": m_b["p_L2"],
            "s_rel_err": m_b["s_rel_err"],
            "U_p_err": m_b["U_p_err"],
            "wall_s": meta_b["wall_s"],
        })
    fs_beta_ok = all(r["p_L2"] <= 2.5e-2 and r["s_rel_err"] <= 2.5e-2 for r in fs_beta_rows)
    record(
        "F_fixed_stress_beta_sweep",
        fs_beta_ok,
        ", ".join(f"{r['label']}:L2={r['p_L2']:.3e}/s={r['s_rel_err']:.3e}" for r in fs_beta_rows),
    )

    # F2: DrainedExplicit at beta = 2.0 > 1 must diverge in quasi-static coupling
    #     (confirming the Kim et al. 2011 explicit drained-split ceiling beta < 1).
    s_eps_b2 = 0.5 / M_OED
    s_uni_b2 = s_eps_b2 + (ALPHA * ALPHA) / M_OED
    k0_b2 = C_V_TARGET * VISC * s_uni_b2
    drained_b2 = run_case(
        binary,
        "drained_beta2",
        make_toml(
            nz=16, m_ratio=3, drainage="single",
            solver_mode="quasi_static_drained", coupling_scheme="drained_explicit",
            s_eps=s_eps_b2, k0=k0_b2, dt=1.0e-4, steps=1, consolidation_steps=40,
            snapshot_tvs=[0.197], damping_ratio=1.0,
        ),
    )
    record("F_drained_beta2_diverges", drained_b2["diverged"], f"diverged={drained_b2['diverged']}")

    # F3: UndrainedExplicit at beta = 2.0 > 1 must remain stable and match reference.py
    undrained_b2 = run_case(
        binary,
        "undrained_beta2",
        make_toml(
            nz=24, m_ratio=3, drainage="single",
            solver_mode="dynamic", coupling_scheme="undrained_explicit",
            s_eps=s_eps_b2, k0=k0_b2, dt=4.0e-5, steps=2600, consolidation_steps=1,
            snapshot_tvs=[0.197], damping_ratio=1.0,
        ),
    )
    undr_m = evaluate_case(undrained_b2, double_drained=False)["0.197000"]
    record(
        "F_undrained_beta2_stable_and_accurate",
        (not undrained_b2["diverged"]) and undr_m["p_L2"] <= 3.5e-2,
        f"diverged={undrained_b2['diverged']}, p_L2={undr_m['p_L2']:.4e} <= 3.5e-2, s_rel={undr_m['s_rel_err']:.4e}",
    )

    # Check G: delta-convergence at S_eps = 0 (m = 3 fixed, nz = 12, 18, 24 -> delta/H = 1/4, 1/6, 1/8)
    d_rows = []
    for nz_val in [12, 18, 24]:
        meta_d = run_case(
            binary,
            f"dconv_nz{nz_val}",
            make_toml(
                nz=nz_val, m_ratio=3, drainage="single",
                solver_mode="fixed_stress_implicit", coupling_scheme="fixed_stress_implicit",
                s_eps=0.0, k0=k0_inc, dt=1.97e-3, steps=1, consolidation_steps=50,
                snapshot_tvs=[0.197],
            ),
        )
        md = evaluate_case(meta_d, double_drained=False)["0.197000"]
        d_rows.append({
            "nz": nz_val,
            "delta_over_H": 3.0 / nz_val,
            "p_L2": md["p_L2"],
            "s_rel_err": md["s_rel_err"],
            "wall_s": meta_d["wall_s"],
        })
    d_p_mono = d_rows[0]["p_L2"] > d_rows[1]["p_L2"] > d_rows[2]["p_L2"]
    d_s_mono = d_rows[0]["s_rel_err"] > d_rows[1]["s_rel_err"] > d_rows[2]["s_rel_err"]
    record(
        "G_delta_convergence_incompressible",
        d_p_mono and d_s_mono,
        ", ".join(f"nz={r['nz']}(d/H={r['delta_over_H']:.3f}):p_L2={r['p_L2']:.4e}/s={r['s_rel_err']:.4e}" for r in d_rows),
    )

    all_passed = all(c["passed"] for c in checks)
    report = {
        "host": HOST,
        "arch": ARCH,
        "total_wall_s": time.monotonic() - t_start,
        "all_passed": all_passed,
        "checks": checks,
        "single_drained": {
            "wall_s": single_meta["wall_s"],
            "metrics": single_m,
        },
        "double_drained": {
            "wall_s": double_meta["wall_s"],
            "t_ratio_Tv0p5": t_ratio,
            "metrics": double_m,
        },
        "beta_sweep": {
            "fixed_stress_rows": fs_beta_rows,
            "drained_beta2_diverged": drained_b2["diverged"],
            "undrained_beta2": {
                "diverged": undrained_b2["diverged"],
                "p_L2": undr_m["p_L2"],
                "s_rel_err": undr_m["s_rel_err"],
                "wall_s": undrained_b2["wall_s"],
            },
        },
        "delta_convergence": d_rows,
    }
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)
    write_svg_plot(report)
    print(f"\nReport written to {REPORT}")
    print(f"Plot written to {SVG_PLOT}")
    if all_passed:
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
