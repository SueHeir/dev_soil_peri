#!/usr/bin/env python3
"""Validation gate for 1D coupled poroelastic Terzaghi consolidation.

Verifies `peri_state` + `peri_poro` coupled poroelastic consolidation in a 1-D
oedometric column against the classical Terzaghi/Biot Fourier-series reference
in `reference.py`, for both single-drained (top drained, impermeable base,
H_d = H) and double-drained (top and base drained, H_d = H/2) boundary
conditions.

ANALYTIC REFERENCE (`reference.py`, Biot 1941; Terzaghi 1925, 1943):

    M_constrained = K + (4/3) mu
    S_uni         = S_eps + alpha^2 / M_constrained
    c_v           = (kappa / mu_f) / S_uni
    T_v           = c_v * t / H_d^2
    p(z, t) / p_0 = sum_{m=0}^{inf} (2/M_m) sin(M_m z / H_d) exp(-M_m^2 T_v)
    U(T_v)        = 1 - sum_{m=0}^{inf} (2/M_m^2) exp(-M_m^2 T_v)
    s(t)          = s_undrained + U(T_v) * (s_final - s_undrained)

with M_m = pi*(2m + 1)/2, p_0 = (alpha / (S_uni * M_constrained)) * q,
s_final = q * H / M_constrained, and s_undrained = (S_eps / S_uni) * s_final.

STABILITY REGIME.  `peri_poro` advances pore pressure with an explicit drained
split: `S_eps * dp/dt = L(p) - alpha * d(theta)/dt`.  By Kim, Tchelepi &
Juanes (CMAME 200, 2011), an explicit drained split is stable iff
`beta = alpha^2 / (S_eps * M_constrained) < 1`.  This gate uses `beta = 0.5`
(`S_eps = 2 / M_constrained`, `alpha = 1.0`), so the mechanical dilatation-rate
term contributes 1/3 of the total uniaxial storage `S_uni` (a 50% shift in c_v
relative to uncoupled diffusion) while keeping explicit time integration
provably stable.

CHECKS, with every pass band derived before the run:

  A. REFERENCE SELFTEST.  `reference.py selftest` must pass with exit code 0.
  B. SINGLE-DRAINED PRESSURE PROFILES (`nz = 24, m = 3`, Tv in
     [0.05, 0.197, 0.5, 1.0, 1.5]).
       * L2(p/p_0 - u_ref/u_0) <= 3.5e-2 across all snapshots, and <= 1.5e-2
         for Tv >= 0.5.
       * Linf(p/p_0 - u_ref/u_0) <= 5.0e-2 across all snapshots.
     Bands reflect the +6.22% discrete 3-D lattice diffusivity of analytic
     `darcy::micro_mobility` at m = 3 and the O(delta/H_d) early-time nonlocal
     boundary layer at Tv = 0.05.
  C. SINGLE-DRAINED CONSOLIDATION & SETTLEMENT (`nz = 24, m = 3`).
       * |U_p(Tv) - U_ref(Tv)| <= 2.5e-2 across all snapshots.
       * |s(Tv) - s_ref(Tv)| / s_final <= 3.5e-2 across all snapshots, and
         <= 1.5e-2 at Tv = 1.5 (at m = 3, the discrete 3-D LPS uniaxial
         constrained modulus is +0.86% stiffer than continuum M).
       * |U_s(Tv) - U_ref(Tv)| <= 6.0e-2 for Tv >= 0.197 (the +0.86% discrete
         modulus offset is amplified 3x in U_s = (s - s_u)/(s_f - s_u) because
         s_f - s_u = s_f / 3 at beta = 0.5).
       * Mechanical equilibrium residual resid_rel <= 1.0e-2 at all snapshots
         (<= 1.0e-4 for Tv >= 0.197).
  D. DOUBLE-DRAINED PRESSURE PROFILES & SYMMETRY (`nz = 32, m = 3`, H_d = H/2).
       * L2 <= 4.5e-2 across all snapshots, and <= 2.0e-2 for Tv >= 0.5.
       * Linf <= 6.5e-2 across all snapshots.
       * Midplane symmetry max_z |p(z) - p(H - z)| / p_0 <= 1.0e-2.
  E. DOUBLE-DRAINED CONSOLIDATION, SETTLEMENT & H_d^2 SCALING (`nz = 32, m = 3`).
       * |U_p(Tv) - U_ref(Tv)| <= 2.5e-2 across all snapshots.
       * |s(Tv) - s_ref(Tv)| / s_final <= 4.5e-2 across all snapshots, and
         <= 2.0e-2 at Tv = 1.5.
       * |U_s(Tv) - U_ref(Tv)| <= 7.0e-2 for Tv >= 0.197.
       * Time-scaling check: at identical permeability, t(double, Tv=0.5) /
         t(single, Tv=0.5) matches 0.25 within 1.0e-2.
  F. TWO-WAY BIOT COUPLING (`couple_dilatation_rate = false` vs `true`).
     At t = 0.25 s (coupled Tv = 0.5, uncoupled Tv = 0.75):
       * Uncoupled U_p matches U_ref(1.5 * 0.5) within 3.0e-2.
       * U_p(uncoupled) - U_p(coupled) >= 0.08 (analytic separation +0.1053),
         proving the mechanical dilatation rate is genuinely coupled into
         pore-pressure evolution.
  G. m-CONVERGENCE (single-drained, delta = H/6 fixed, m = 2, 3, 4 with
     nz = 12, 18, 24).  Because `darcy::micro_mobility` uses the analytic 3-D
     sphere integral J_3 = pi * delta^4, the discrete lattice diffusivity
     carries an O(1/m^2) quadrature offset (+12.9% at m=2, +6.2% at m=3,
     +2.7% at m=4), and the 3-D LPS uniaxial constrained modulus carries a
     similar O(1/m^2) offset (+0.86% at m=3, +0.08% at m=4).  Both the
     pore-pressure L2 error and the settlement error at Tv = 0.197 must
     decrease monotonically over m = 2, 3, 4.

WEAKNESS, stated plainly.  Explicit drained-split stability restricts the
coupled run to compressible storage beta = alpha^2/(S_eps M) < 1 (here 0.5),
not the incompressible-fluid limit S_eps -> 0.  Lateral 1-D oedometric
symmetry is enforced by projecting the centerline plane across a (2m+1)x(2m+1)
lattice rather than through periodic SOIL ghost images.  Single-process only
(`--no-default-features`).

Run from the repository root:
    $BENCH_PYTHON examples/pd_terzaghi_consolidation/verify.py
Exit code 0 = ALL CHECKS PASSED.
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

EXAMPLE = "pd_terzaghi_consolidation"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT = os.path.join(OUTDIR, "terzaghi_report.json")
SVG_PLOT = os.path.join(PLOTDIR, "terzaghi_validation.svg")

HOST = os.environ.get("MAC_RUN_HOST") or platform.node()
ARCH = "%s/%s" % (platform.system(), platform.machine())

CARGO_BUILD = [
    "cargo", "build", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE,
]
CARGO_RUN = [
    "cargo", "run", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE, "--",
]

# --- pre-stated pass bands (see module docstring) ---------------------------
TOL_SINGLE_L2 = 3.5e-2
TOL_SINGLE_L2_LATE = 1.5e-2
TOL_SINGLE_LINF = 5.0e-2
TOL_SINGLE_UP = 2.5e-2
TOL_SINGLE_S = 3.5e-2
TOL_SINGLE_S_FINAL = 1.5e-2
TOL_SINGLE_US_LATE = 6.0e-2
TOL_RESID = 1.0e-2
TOL_RESID_LATE = 1.0e-4

TOL_DOUBLE_L2 = 4.5e-2
TOL_DOUBLE_L2_LATE = 2.0e-2
TOL_DOUBLE_LINF = 6.5e-2
TOL_DOUBLE_SYM = 1.0e-2
TOL_DOUBLE_UP = 2.5e-2
TOL_DOUBLE_S = 4.5e-2
TOL_DOUBLE_S_FINAL = 2.0e-2
TOL_DOUBLE_US_LATE = 7.0e-2
TOL_TIME_RATIO = 1.0e-2

TOL_UNCOUPLED_UP = 3.0e-2
MIN_COUPLING_SEP = 0.08

SNAPSHOT_TVS = [0.05, 0.197, 0.5, 1.0, 1.5]
LADDER_TVS = [0.05, 0.197, 0.5]

# Material & poro constants (match config.toml)
H = 1.0
E_IN = 1.0e7
NU_IN = 0.2
RHO_IN = 1000.0
ALPHA = 1.0
S_EPS = 1.8e-7
VISC = 1.0e-3
K0 = 5.4e-10
LOAD = 1.0e4


def run_cmd(cmd, timeout=1800):
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout
    )


def build_example():
    print("building %s (release, --no-default-features)..." % EXAMPLE)
    r = run_cmd(CARGO_BUILD)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def make_config(path, nz, m_ratio, drainage, couple_dilatation, snapshot_tvs, dt, steps, rho=RHO_IN):
    """Generate a case config from the shipped template."""
    with open(BASE_CONFIG) as f:
        text = f.read()
    dx = H / float(nz)
    delta = m_ratio * dx
    m_int = int(round(m_ratio))
    width_xy = (2 * m_int + 1) * dx
    z_min = -(m_int + 0.5) * dx
    z_max = H + (m_int + 0.5) * dx
    pad = delta + 2.0 * dx

    text = re.sub(r"(?m)^x_low\s*=.*$", "x_low = %.17g" % (-pad), text)
    text = re.sub(r"(?m)^x_high\s*=.*$", "x_high = %.17g" % (width_xy + pad), text)
    text = re.sub(r"(?m)^y_low\s*=.*$", "y_low = %.17g" % (-pad), text)
    text = re.sub(r"(?m)^y_high\s*=.*$", "y_high = %.17g" % (width_xy + pad), text)
    text = re.sub(r"(?m)^z_low\s*=.*$", "z_low = %.17g" % (z_min - pad), text)
    text = re.sub(r"(?m)^z_high\s*=.*$", "z_high = %.17g" % (z_max + pad), text)
    text = re.sub(r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.08 * delta), text)
    text = re.sub(r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta, text)
    text = re.sub(r"(?m)^density\s*=.*$", "density = %.17g" % rho, text)
    text = re.sub(
        r"(?m)^min\s*=\s*\[.*$",
        "min = [0.0, 0.0, %.17g]" % z_min,
        text,
    )
    text = re.sub(
        r"(?m)^max\s*=\s*\[.*$",
        "max = [%.17g, %.17g, %.17g]" % (width_xy, width_xy, z_max),
        text,
    )
    text = re.sub(r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx, text)
    text = re.sub(
        r"(?m)^couple_dilatation_rate\s*=.*$",
        "couple_dilatation_rate = %s" % ("true" if couple_dilatation else "false"),
        text,
    )
    text = re.sub(
        r"(?m)^drainage\s*=.*$",
        'drainage = "%s"' % drainage,
        text,
    )
    tv_str = ", ".join("%.6g" % tv for tv in snapshot_tvs)
    text = re.sub(r"(?m)^snapshot_tvs\s*=.*$", "snapshot_tvs = [%s]" % tv_str, text)
    text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % steps, text)
    text = re.sub(r"(?m)^dt\s*=.*$", "dt = %.17g" % dt, text)
    text = re.sub(r"(?m)^thermo\s*=.*$", "thermo = %d" % max(1000, steps // 3), text)

    with open(path, "w") as f:
        f.write(text)


def parse_output(text):
    """Parse structured key=value lines emitted by pd_terzaghi_consolidation."""
    res = {"snapshots": [], "profiles": {}}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        kv = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                if v in ("true", "false"):
                    kv[k] = (v == "true")
                else:
                    try:
                        kv[k] = float(v)
                    except ValueError:
                        kv[k] = v
        if kind in ("CONFIG", "MATERIAL", "PORO", "LOAD", "STABILITY"):
            res[kind.lower()] = kv
        elif kind == "SNAPSHOT":
            res["snapshots"].append(kv)
        elif kind == "PROFILE":
            tv_key = "%.6f" % kv["Tv_target"]
            res["profiles"].setdefault(tv_key, []).append(kv)
    if "TERZAGHI_DONE" not in text:
        sys.exit("example did not reach TERZAGHI_DONE")
    return res


def run_case(tag, nz, m_ratio, drainage, couple_dilatation, snapshot_tvs, dt, steps, rho=RHO_IN, reuse=False):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    log_path = os.path.join(OUTDIR, "run_%s.log" % tag)
    make_config(cfg, nz, m_ratio, drainage, couple_dilatation, snapshot_tvs, dt, steps, rho=rho)

    if reuse and os.path.exists(log_path):
        with open(log_path) as f:
            raw = f.read()
        if "TERZAGHI_DONE" in raw:
            print("  [reuse] %s from %s" % (tag, os.path.relpath(log_path, REPO)))
            parsed = parse_output(raw)
            parsed["wall_secs"] = None
            return parsed

    t0 = time.monotonic()
    r = run_cmd(CARGO_RUN + [os.path.relpath(cfg, REPO)])
    wall = time.monotonic() - t0
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % tag)
    with open(log_path, "w") as f:
        f.write(r.stdout)
    print("  [run]   %s finished in %.1fs (%d steps, nz=%d, drainage=%s)" % (
        tag, wall, steps, nz, drainage
    ))
    parsed = parse_output(r.stdout)
    parsed["wall_secs"] = wall
    return parsed


def evaluate_against_reference(res, double_drained, tv_scale=1.0):
    """Compare each snapshot's pressure profile, U_p, U_s, and settlement against reference.py."""
    H_val = res["config"]["H"]
    H_d = ref.drainage_length(H_val, double_drained=double_drained)
    s_u = res["load"]["s_undrained"]
    s_f = res["load"]["s_final"]
    metrics = []
    for snap in res["snapshots"]:
        tv_key = "%.6f" % snap["Tv_target"]
        tv_eval = snap["Tv"] * tv_scale
        U_ref = ref.terzaghi_degree_of_consolidation(tv_eval)
        s_ref = s_u + U_ref * (s_f - s_u)
        prof = res["profiles"].get(tv_key, [])
        errs = []
        p_refs = []
        for row in prof:
            p_ref = ref.terzaghi_pore_pressure_ratio(
                row["z"], tv_eval, H_d, double_drained=double_drained
            )
            p_refs.append(p_ref)
            errs.append(row["p_over_p0"] - p_ref)
        l2 = math.sqrt(sum(e * e for e in errs) / max(len(errs), 1))
        linf = max((abs(e) for e in errs), default=0.0)
        sym = 0.0
        if double_drained and prof:
            n = len(prof)
            for k in range(n // 2):
                sym = max(sym, abs(prof[k]["p_over_p0"] - prof[n - 1 - k]["p_over_p0"]))
        metrics.append({
            "Tv_target": snap["Tv_target"],
            "Tv": snap["Tv"],
            "Tv_eval": tv_eval,
            "t": snap["t"],
            "U_ref": U_ref,
            "U_p": snap["U_p"],
            "U_p_err": snap["U_p"] - U_ref,
            "U_s": snap["U_s"],
            "U_s_err": snap["U_s"] - U_ref,
            "settlement": snap["settlement"],
            "s_ref": s_ref,
            "s_rel_err": (snap["settlement"] - s_ref) / s_f,
            "p_l2": l2,
            "p_linf": linf,
            "sym_err": sym,
            "resid_rel": snap["resid_rel"],
        })
    return metrics


def render_svg(single_res, double_res, uncoupled_res, out_path):
    """Render a 3-panel pure-Python SVG validation figure (no matplotlib needed)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H_svg = 1140, 380
    panels = [
        (65, 45, 300, 270, "Single-drained p(z,t)/p_0", "p / p_0", "z / H"),
        (435, 45, 300, 270, "Double-drained p(z,t)/p_0", "p / p_0", "z / H"),
        (805, 45, 300, 270, "Degree of consolidation U(T_v)", "T_v", "U"),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (W, H_svg, W, H_svg),
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #222; }',
        '  .title { font-size: 13px; font-weight: 600; }',
        '  .label { font-size: 11px; }',
        '  .tick { font-size: 10px; fill: #555; }',
        '  .grid { stroke: #e5e7eb; stroke-width: 1; }',
        '  .axis { stroke: #333; stroke-width: 1.2; fill: none; }',
        '</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    def draw_axes(x0, y0, pw, ph, title, xlabel, ylabel, xticks, yticks, invert_y=False):
        lines.append('<text class="title" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x0 + pw / 2, y0 - 16, title))
        for frac, lbl in xticks:
            gx = x0 + frac * pw
            lines.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (gx, y0, gx, y0 + ph))
            lines.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (gx, y0 + ph + 15, lbl))
        for frac, lbl in yticks:
            gy = (y0 + frac * ph) if invert_y else (y0 + (1.0 - frac) * ph)
            lines.append('<line class="grid" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (x0, gy, x0 + pw, gy))
            lines.append('<text class="tick" x="%.1f" y="%.1f" text-anchor="end">%s</text>' % (x0 - 6, gy + 3.5, lbl))
        lines.append('<rect class="axis" x="%.1f" y="%.1f" width="%.1f" height="%.1f"/>' % (x0, y0, pw, ph))
        lines.append('<text class="label" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x0 + pw / 2, y0 + ph + 36, xlabel))
        lines.append('<text class="label" x="%.1f" y="%.1f" text-anchor="middle" transform="rotate(-90 %.1f %.1f)">%s</text>' % (
            x0 - 40, y0 + ph / 2, x0 - 40, y0 + ph / 2, ylabel
        ))

    # Panels 1 & 2: pressure profiles (z/H downward on y-axis)
    for idx, (res, dd) in enumerate([(single_res, False), (double_res, True)]):
        x0, y0, pw, ph, title, xlabel, ylabel = panels[idx]
        xticks = [(i * 0.2, "%.1f" % (i * 0.2)) for i in range(6)]
        yticks = [(i * 0.2, "%.1f" % (i * 0.2)) for i in range(6)]
        draw_axes(x0, y0, pw, ph, title, xlabel, ylabel, xticks, yticks, invert_y=True)
        H_val = res["config"]["H"]
        H_d = ref.drainage_length(H_val, double_drained=dd)
        for c_idx, snap in enumerate(res["snapshots"]):
            col = colors[c_idx % len(colors)]
            tv_val = snap["Tv"]
            # Analytic curve
            pts = []
            for k in range(81):
                zf = k / 80.0
                pr = ref.terzaghi_pore_pressure_ratio(zf * H_val, tv_val, H_d, double_drained=dd)
                pts.append("%.1f,%.1f" % (x0 + pr * pw, y0 + zf * ph))
            lines.append('<polyline fill="none" stroke="%s" stroke-width="1.6" points="%s"/>' % (col, " ".join(pts)))
            # PD markers
            tv_key = "%.6f" % snap["Tv_target"]
            for row in res["profiles"].get(tv_key, []):
                px = x0 + row["p_over_p0"] * pw
                py = y0 + row["z_over_H"] * ph
                lines.append('<circle cx="%.1f" cy="%.1f" r="2.3" fill="none" stroke="%s" stroke-width="1.2"/>' % (px, py, col))
        # Legend
        for c_idx, snap in enumerate(res["snapshots"]):
            col = colors[c_idx % len(colors)]
            ly = y0 + 14 + c_idx * 14
            lx = x0 + pw - 74
            lines.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2"/>' % (lx, ly, lx + 14, ly, col))
            lines.append('<text class="tick" x="%.1f" y="%.1f">Tv=%.3g</text>' % (lx + 18, ly + 3.5, snap["Tv_target"]))

    # Panel 3: U(Tv)
    x0, y0, pw, ph, title, xlabel, ylabel = panels[2]
    tv_max = 1.6
    xticks = [(v / tv_max, "%.1f" % v) for v in (0.0, 0.4, 0.8, 1.2, 1.6)]
    yticks = [(i * 0.2, "%.1f" % (i * 0.2)) for i in range(6)]
    draw_axes(x0, y0, pw, ph, title, xlabel, ylabel, xticks, yticks, invert_y=False)
    # Analytic U(Tv)
    pts = []
    for k in range(161):
        tv = tv_max * k / 160.0
        u = ref.terzaghi_degree_of_consolidation(tv)
        pts.append("%.1f,%.1f" % (x0 + (tv / tv_max) * pw, y0 + (1.0 - u) * ph))
    lines.append('<polyline fill="none" stroke="#111" stroke-width="1.8" points="%s"/>' % " ".join(pts))
    # Single-drained U_p (filled blue circles) & U_s (blue crosses)
    for snap in single_res["snapshots"]:
        px = x0 + (snap["Tv"] / tv_max) * pw
        py_p = y0 + (1.0 - snap["U_p"]) * ph
        py_s = y0 + (1.0 - snap["U_s"]) * ph
        lines.append('<circle cx="%.1f" cy="%.1f" r="3.4" fill="#1f77b4"/>' % (px, py_p))
        lines.append('<path d="M%.1f,%.1f L%.1f,%.1f M%.1f,%.1f L%.1f,%.1f" stroke="#1f77b4" stroke-width="1.4"/>' % (
            px - 3, py_s - 3, px + 3, py_s + 3, px - 3, py_s + 3, px + 3, py_s - 3
        ))
    # Double-drained U_p (open orange squares)
    for snap in double_res["snapshots"]:
        px = x0 + (snap["Tv"] / tv_max) * pw
        py_p = y0 + (1.0 - snap["U_p"]) * ph
        lines.append('<rect x="%.1f" y="%.1f" width="6" height="6" fill="none" stroke="#ff7f0e" stroke-width="1.6"/>' % (px - 3, py_p - 3))
    # Uncoupled U_p (red triangles at coupled Tv)
    for snap in uncoupled_res["snapshots"]:
        px = x0 + (snap["Tv"] / tv_max) * pw
        py_p = y0 + (1.0 - snap["U_p"]) * ph
        lines.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="#d62728"/>' % (
            px, py_p - 4, px - 3.5, py_p + 3, px + 3.5, py_p + 3
        ))
    # Legend for Panel 3
    lx, ly0 = x0 + pw - 132, y0 + ph - 74
    legend_items = [
        ("Terzaghi U(Tv)", '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#111" stroke-width="1.8"/>'),
        ("Single U_p", '<circle cx="%.1f" cy="%.1f" r="3.2" fill="#1f77b4"/>'),
        ("Single U_s", '<path d="M%.1f,%.1f L%.1f,%.1f M%.1f,%.1f L%.1f,%.1f" stroke="#1f77b4" stroke-width="1.4"/>'),
        ("Double U_p", '<rect x="%.1f" y="%.1f" width="6" height="6" fill="none" stroke="#ff7f0e" stroke-width="1.6"/>'),
        ("Uncoupled U_p", '<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="#d62728"/>'),
    ]
    for i, (lbl, _) in enumerate(legend_items):
        ly = ly0 + i * 14
        if i == 0:
            lines.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#111" stroke-width="1.8"/>' % (lx, ly, lx + 12, ly))
        elif i == 1:
            lines.append('<circle cx="%.1f" cy="%.1f" r="3.2" fill="#1f77b4"/>' % (lx + 6, ly))
        elif i == 2:
            lines.append('<path d="M%.1f,%.1f L%.1f,%.1f M%.1f,%.1f L%.1f,%.1f" stroke="#1f77b4" stroke-width="1.4"/>' % (
                lx + 3, ly - 3, lx + 9, ly + 3, lx + 3, ly + 3, lx + 9, ly - 3
            ))
        elif i == 3:
            lines.append('<rect x="%.1f" y="%.1f" width="6" height="6" fill="none" stroke="#ff7f0e" stroke-width="1.6"/>' % (lx + 3, ly - 3))
        else:
            lines.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="#d62728"/>' % (
                lx + 6, ly - 4, lx + 2.5, ly + 3, lx + 9.5, ly + 3
            ))
        lines.append('<text class="tick" x="%.1f" y="%.1f">%s</text>' % (lx + 16, ly + 3.5, lbl))

    lines.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s" % os.path.relpath(out_path, REPO))


def main():
    parser = argparse.ArgumentParser(description="Validate pd_terzaghi_consolidation against reference.py.")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing out/run_*.log files if complete.")
    args = parser.parse_args()

    failures = []

    def check(ok, label, detail):
        print("  %-5s %-22s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # --- A. Analytic reference selftest -------------------------------------
    print("=== A: reference.py selftest ===")
    r_ref = run_cmd([sys.executable, os.path.join("examples", EXAMPLE, "reference.py"), "selftest"])
    check(r_ref.returncode == 0, "A/ref-selftest", "reference.py selftest exited %d" % r_ref.returncode)
    if r_ref.returncode != 0:
        print(r_ref.stdout)
        print(r_ref.stderr)

    # Verify consolidation_coeff_biot matches the config parameters
    K_in = E_IN / (3.0 * (1.0 - 2.0 * NU_IN))
    mu_in = E_IN / (2.0 * (1.0 + NU_IN))
    M_in = K_in + (4.0 / 3.0) * mu_in
    cv_ref = ref.consolidation_coeff_biot(K0, VISC, ALPHA, M_in, S_eps=S_EPS)
    check(abs(cv_ref - 2.0) / 2.0 < 1e-12, "A/cv-biot", "consolidation_coeff_biot = %.12g m^2/s" % cv_ref)

    if not args.reuse:
        build_example()

    # --- Run all simulation cases -------------------------------------------
    print("\n=== Running coupled poroelastic cases (host=%s, arch=%s) ===" % (HOST, ARCH))
    # Single-drained primary (nz=24, m=3, Tv up to 1.5 -> t=0.75s, dt=8e-5 -> 9400 steps)
    single_res = run_case(
        "single_n24", nz=24, m_ratio=3.0, drainage="single",
        couple_dilatation=True, snapshot_tvs=SNAPSHOT_TVS,
        dt=8.0e-5, steps=9400, reuse=args.reuse,
    )
    # Double-drained primary (nz=32, m=3, H_d=0.5 -> Tv=1.5 is t=0.1875s).
    # Midplane-pinned symmetry halves the effective wave path to H_d = H/2, so
    # rho = 125.0 kg/m^3 gives t_wave / t_cons = 0.013 at the identical k0.
    double_res = run_case(
        "double_n32", nz=32, m_ratio=3.0, drainage="double",
        couple_dilatation=True, snapshot_tvs=SNAPSHOT_TVS,
        dt=2.0e-5, steps=9400, rho=125.0, reuse=args.reuse,
    )
    # Uncoupled single-drained (couple_dilatation=False, to coupled Tv=0.5 -> t=0.25s, dt=8e-5 -> 3150 steps)
    uncoupled_res = run_case(
        "single_uncoupled", nz=24, m_ratio=3.0, drainage="single",
        couple_dilatation=False, snapshot_tvs=LADDER_TVS,
        dt=8.0e-5, steps=3150, reuse=args.reuse,
    )
    # m-convergence ladder at fixed delta = H/6: m = 2 (nz=12), m = 3 (nz=18), m = 4 (nz=24)
    m_tvs = [0.05, 0.197]
    m2_res = run_case(
        "single_m2", nz=12, m_ratio=2.0, drainage="single",
        couple_dilatation=True, snapshot_tvs=m_tvs,
        dt=9.0e-5, steps=1120, reuse=args.reuse,
    )
    m3_res = run_case(
        "single_m3", nz=18, m_ratio=3.0, drainage="single",
        couple_dilatation=True, snapshot_tvs=m_tvs,
        dt=6.0e-5, steps=1660, reuse=args.reuse,
    )
    m4_res = run_case(
        "single_m4", nz=24, m_ratio=4.0, drainage="single",
        couple_dilatation=True, snapshot_tvs=m_tvs,
        dt=4.5e-5, steps=2200, reuse=args.reuse,
    )

    single_m = evaluate_against_reference(single_res, double_drained=False)
    double_m = evaluate_against_reference(double_res, double_drained=True)
    uncoupled_m = evaluate_against_reference(uncoupled_res, double_drained=False, tv_scale=1.5)
    m2_m = evaluate_against_reference(m2_res, double_drained=False)
    m3_m = evaluate_against_reference(m3_res, double_drained=False)
    m4_m = evaluate_against_reference(m4_res, double_drained=False)

    # --- B & C: Single-drained ----------------------------------------------
    print("\n=== B/C: Single-drained coupled consolidation (nz=24, m=3) ===")
    for row in single_m:
        print(
            "  Tv=%.4f  U_ref=%.4f  U_p=%.4f (%+.4f)  U_s=%.4f (%+.4f)  "
            "s_rel=%+.4f  p_L2=%.4f  p_Linf=%.4f  resid=%.2e" % (
                row["Tv"], row["U_ref"], row["U_p"], row["U_p_err"],
                row["U_s"], row["U_s_err"], row["s_rel_err"],
                row["p_l2"], row["p_linf"], row["resid_rel"],
            )
        )
    max_l2 = max(r["p_l2"] for r in single_m)
    max_l2_late = max(r["p_l2"] for r in single_m if r["Tv_target"] >= 0.5)
    max_linf = max(r["p_linf"] for r in single_m)
    max_up = max(abs(r["U_p_err"]) for r in single_m)
    max_s = max(abs(r["s_rel_err"]) for r in single_m)
    s_final_err = abs(single_m[-1]["s_rel_err"])
    max_us_late = max(abs(r["U_s_err"]) for r in single_m if r["Tv_target"] >= 0.197)
    max_resid = max(r["resid_rel"] for r in single_m)
    max_resid_late = max(r["resid_rel"] for r in single_m if r["Tv_target"] >= 0.197)

    check(max_l2 <= TOL_SINGLE_L2, "B/single-p-L2", "max L2 = %.4f (band %.3f)" % (max_l2, TOL_SINGLE_L2))
    check(max_l2_late <= TOL_SINGLE_L2_LATE, "B/single-p-L2-late", "max L2 (Tv>=0.5) = %.4f (band %.3f)" % (max_l2_late, TOL_SINGLE_L2_LATE))
    check(max_linf <= TOL_SINGLE_LINF, "B/single-p-Linf", "max Linf = %.4f (band %.3f)" % (max_linf, TOL_SINGLE_LINF))
    check(max_up <= TOL_SINGLE_UP, "C/single-Up", "max |U_p - U_ref| = %.4f (band %.3f)" % (max_up, TOL_SINGLE_UP))
    check(max_s <= TOL_SINGLE_S, "C/single-settlement", "max |s - s_ref|/s_f = %.4f (band %.3f)" % (max_s, TOL_SINGLE_S))
    check(s_final_err <= TOL_SINGLE_S_FINAL, "C/single-s-Tv1.5", "|s - s_ref|/s_f at Tv=1.5 = %.4f (band %.3f)" % (s_final_err, TOL_SINGLE_S_FINAL))
    check(max_us_late <= TOL_SINGLE_US_LATE, "C/single-Us-late", "max |U_s - U_ref| (Tv>=0.197) = %.4f (band %.3f)" % (max_us_late, TOL_SINGLE_US_LATE))
    check(max_resid <= TOL_RESID and max_resid_late <= TOL_RESID_LATE, "C/single-equil",
          "max resid_rel = %.2e (late %.2e; bands %.0e, %.0e)" % (max_resid, max_resid_late, TOL_RESID, TOL_RESID_LATE))

    # --- D & E: Double-drained ----------------------------------------------
    print("\n=== D/E: Double-drained coupled consolidation (nz=32, m=3, H_d=H/2) ===")
    for row in double_m:
        print(
            "  Tv=%.4f  U_ref=%.4f  U_p=%.4f (%+.4f)  U_s=%.4f (%+.4f)  "
            "s_rel=%+.4f  p_L2=%.4f  p_Linf=%.4f  sym=%.2e  resid=%.2e" % (
                row["Tv"], row["U_ref"], row["U_p"], row["U_p_err"],
                row["U_s"], row["U_s_err"], row["s_rel_err"],
                row["p_l2"], row["p_linf"], row["sym_err"], row["resid_rel"],
            )
        )
    d_l2 = max(r["p_l2"] for r in double_m)
    d_l2_late = max(r["p_l2"] for r in double_m if r["Tv_target"] >= 0.5)
    d_linf = max(r["p_linf"] for r in double_m)
    d_sym = max(r["sym_err"] for r in double_m)
    d_up = max(abs(r["U_p_err"]) for r in double_m)
    d_s = max(abs(r["s_rel_err"]) for r in double_m)
    d_s_final = abs(double_m[-1]["s_rel_err"])
    d_us_late = max(abs(r["U_s_err"]) for r in double_m if r["Tv_target"] >= 0.197)

    t_single_05 = [r["t"] for r in single_m if abs(r["Tv_target"] - 0.5) < 1e-6][0]
    t_double_05 = [r["t"] for r in double_m if abs(r["Tv_target"] - 0.5) < 1e-6][0]
    time_ratio = t_double_05 / t_single_05

    check(d_l2 <= TOL_DOUBLE_L2, "D/double-p-L2", "max L2 = %.4f (band %.3f)" % (d_l2, TOL_DOUBLE_L2))
    check(d_l2_late <= TOL_DOUBLE_L2_LATE, "D/double-p-L2-late", "max L2 (Tv>=0.5) = %.4f (band %.3f)" % (d_l2_late, TOL_DOUBLE_L2_LATE))
    check(d_linf <= TOL_DOUBLE_LINF, "D/double-p-Linf", "max Linf = %.4f (band %.3f)" % (d_linf, TOL_DOUBLE_LINF))
    check(d_sym <= TOL_DOUBLE_SYM, "D/double-symmetry", "max |p(z)-p(H-z)|/p_0 = %.3e (band %.2e)" % (d_sym, TOL_DOUBLE_SYM))
    check(d_up <= TOL_DOUBLE_UP, "E/double-Up", "max |U_p - U_ref| = %.4f (band %.3f)" % (d_up, TOL_DOUBLE_UP))
    check(d_s <= TOL_DOUBLE_S, "E/double-settlement", "max |s - s_ref|/s_f = %.4f (band %.3f)" % (d_s, TOL_DOUBLE_S))
    check(d_s_final <= TOL_DOUBLE_S_FINAL, "E/double-s-Tv1.5", "|s - s_ref|/s_f at Tv=1.5 = %.4f (band %.3f)" % (d_s_final, TOL_DOUBLE_S_FINAL))
    check(d_us_late <= TOL_DOUBLE_US_LATE, "E/double-Us-late", "max |U_s - U_ref| (Tv>=0.197) = %.4f (band %.3f)" % (d_us_late, TOL_DOUBLE_US_LATE))
    check(abs(time_ratio - 0.25) <= TOL_TIME_RATIO, "E/Hd2-scaling",
          "t_double(Tv=0.5)/t_single(Tv=0.5) = %.5f vs 0.25 (band %.2e)" % (time_ratio, TOL_TIME_RATIO))

    # --- F: Two-way Biot coupling -------------------------------------------
    print("\n=== F: Two-way Biot coupling (couple_dilatation_rate = false vs true) ===")
    unc_05 = [r for r in uncoupled_m if abs(r["Tv_target"] - 0.5) < 1e-6][0]
    cpl_05 = [r for r in single_m if abs(r["Tv_target"] - 0.5) < 1e-6][0]
    sep = unc_05["U_p"] - cpl_05["U_p"]
    check(abs(unc_05["U_p_err"]) <= TOL_UNCOUPLED_UP, "F/uncoupled-match",
          "U_p(uncoupled, t=0.25s) = %.4f vs U_ref(0.75) = %.4f (err %+.4f, band %.3f)" % (
              unc_05["U_p"], unc_05["U_ref"], unc_05["U_p_err"], TOL_UNCOUPLED_UP
          ))
    check(sep >= MIN_COUPLING_SEP, "F/coupling-sep",
          "U_p(uncoupled) - U_p(coupled) = %+.4f (analytic +0.1053, band >= %.2f)" % (
              sep, MIN_COUPLING_SEP
          ))

    # --- G: m-convergence (delta = H/6 fixed, m = 2, 3, 4) ------------------
    print("\n=== G: m-convergence (single-drained, delta=H/6 fixed, m=2, 3, 4) ===")
    ladder_rows = []
    for m_val, nz_val, m_list in [(2, 12, m2_m), (3, 18, m3_m), (4, 24, m4_m)]:
        e0197 = [r["p_l2"] for r in m_list if abs(r["Tv_target"] - 0.197) < 1e-6][0]
        s0197 = abs([r["s_rel_err"] for r in m_list if abs(r["Tv_target"] - 0.197) < 1e-6][0])
        us0197 = abs([r["U_s_err"] for r in m_list if abs(r["Tv_target"] - 0.197) < 1e-6][0])
        ladder_rows.append({
            "m": m_val, "nz": nz_val, "dx": H / nz_val,
            "p_l2_0197": e0197, "s_rel_0197": s0197, "U_s_err_0197": us0197,
        })
        print("  m=%d  nz=%2d  p_L2(Tv=0.197)=%.4f  |s_rel|(Tv=0.197)=%.4f  |U_s_err|(Tv=0.197)=%.4f" % (
            m_val, nz_val, e0197, s0197, us0197
        ))
    mono_p = ladder_rows[0]["p_l2_0197"] > ladder_rows[1]["p_l2_0197"] > ladder_rows[2]["p_l2_0197"]
    mono_s = ladder_rows[0]["s_rel_0197"] > ladder_rows[1]["s_rel_0197"] > ladder_rows[2]["s_rel_0197"]
    rate_p = math.log(ladder_rows[0]["p_l2_0197"] / ladder_rows[2]["p_l2_0197"]) / math.log(4.0 / 2.0)
    rate_s = math.log(ladder_rows[0]["s_rel_0197"] / ladder_rows[2]["s_rel_0197"]) / math.log(4.0 / 2.0)
    check(mono_p and mono_s, "G/m-monotone",
          "p_L2(0.197) = %s (rate %.2f); |s_rel|(0.197) = %s (rate %.2f)" % (
              ["%.4f" % r["p_l2_0197"] for r in ladder_rows], rate_p,
              ["%.4f" % r["s_rel_0197"] for r in ladder_rows], rate_s,
          ))

    # --- Plot & JSON report -------------------------------------------------
    render_svg(single_res, double_res, uncoupled_res, SVG_PLOT)
    report = {
        "host": HOST,
        "arch": ARCH,
        "bands": {
            "single_l2": TOL_SINGLE_L2, "single_l2_late": TOL_SINGLE_L2_LATE,
            "single_linf": TOL_SINGLE_LINF, "single_up": TOL_SINGLE_UP,
            "single_s": TOL_SINGLE_S, "single_s_final": TOL_SINGLE_S_FINAL,
            "single_us_late": TOL_SINGLE_US_LATE,
            "double_l2": TOL_DOUBLE_L2, "double_l2_late": TOL_DOUBLE_L2_LATE,
            "double_linf": TOL_DOUBLE_LINF, "double_sym": TOL_DOUBLE_SYM,
            "double_up": TOL_DOUBLE_UP, "double_s": TOL_DOUBLE_S,
            "double_s_final": TOL_DOUBLE_S_FINAL, "double_us_late": TOL_DOUBLE_US_LATE,
            "uncoupled_up": TOL_UNCOUPLED_UP, "min_coupling_sep": MIN_COUPLING_SEP,
        },
        "single_drained": single_m,
        "double_drained": double_m,
        "uncoupled": uncoupled_m,
        "m_ladder": ladder_rows,
        "m_rates": {"p_l2_0197": rate_p, "s_rel_0197": rate_s},
        "time_ratio_double_over_single": time_ratio,
        "coupling_separation_Tv0p5": sep,
        "failures": failures,
    }
    os.makedirs(OUTDIR, exist_ok=True)
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote %s" % os.path.relpath(REPORT, REPO))

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for item in failures:
            print("  - %s" % item)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
