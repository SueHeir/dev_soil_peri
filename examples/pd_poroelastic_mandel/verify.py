#!/usr/bin/env python3
"""Validation gate for the 2-D plane-strain Mandel problem in dev_soil_peri.

Exercises `peri_state` (ordinary state-based linear peridynamic solid) coupled
to `peri_poro` (nonlocal Darcy pore-pressure diffusion + Biot effective stress
+ dilatation-rate pressure source) against the independent analytic series
solution in `reference.py` (Mandel 1953; Cheng & Detournay 1988; Abousleiman
et al. 1996; Cheng 2016).

Physical parameters (matching `reference.py` defaults):
    G = 1.0e9 Pa, nu = 0.2, nu_u = 0.4, B = 0.8, c = 1.0 m^2/s,
    a = 1.0 m, F = 1.0e6 N/m (total compressive load 2F per unit length).

Derived Biot poroelastic constants:
    E          = 2 G (1 + nu) = 2.4e9 Pa
    biot_alpha = 3 (nu_u - nu) / (B (1 - 2*nu) (1 + nu_u)) = 25/28
    storage    = biot_alpha^2 (1 - 2*nu) (1 - 2*nu_u) / (2 G (nu_u - nu))
    viscosity  = 1.0e-3 Pa*s
    k0         = c * viscosity * (storage + biot_alpha^2 / (lambda + 2*G))

CHECKS, with every pass band stated a priori before running the ladder:

  A. REFERENCE SELF-TEST.  `reference.selftest()` must pass before any
     simulation output is graded.

  B. UNDRAINED INITIAL RESPONSE (finest rung, nx = 41, delta/a = 0.146).
     Starting from zero displacement and zero pore pressure, the coupled Biot
     solver ramps the load to 2F with closed boundaries and must establish the
     analytic undrained state:
       - |p_center(0+) - p0| / p0 <= 0.05
       - |p_mean(0+)   - p0| / p0 <= 0.03
       - |u_z(b, 0+) - u_z_undrained| / |u_z_undrained| <= 0.05
       - |f_react - 2F| / (2F) <= 1.0e-3

  C. MANDEL-CRYER OVERSHOOT AT THE CENTRE.
     After opening the drained lateral boundaries p(+/-a, t) = 0, load transfer
     from the softening drained edges to the undrained core must raise the
     centre pore pressure strictly above its initial value:
       - Qualitative overshoot on every rung: p_peak > p_center(0+) and p_peak > p0
       - Peak amplitude at nx = 41: |p_peak - p_peak_ana| / p0 <= 0.03
       - Peak timing at nx = 41: tau_peak in [0.04, 0.09] (analytic ~0.062)

  D. CONSOLIDATION TIME HISTORY (finest rung, nx = 41, tau in [0.01, 0.50]).
       - L2 error of p(0, tau) / p0 against reference.pore_pressure <= 0.03
       - L2 error of u_z(b, tau) / |u_z_drained| against reference.vertical_displacement <= 0.04
       - Late-time decay: p(0, 0.50) / p0 < 0.60 (analytic 0.5036) and
         |u_z(b, 0.50)| > |u_z(b, 0+)|

  E. SPATIAL PRESSURE PROFILES p(x, tau) (finest rung, nx = 41).
       - Exact x-symmetry: max |p(x) - p(-x)| / p0 <= 1.0e-10
       - Drained boundary: |p(+/- x_max, tau)| / p0 <= 1.0e-12
       - L2 error of p(x, tau) / p0 across all x at tau = 0.06, 0.10, 0.20, 0.50:
         <= 0.04 at every profile time.

  F. DELTA-CONVERGENCE LADDER (nx = 21, 31, 41 at fixed m = delta/dx = 3).
       Because `peri_poro::darcy::micro_mobility` calibrates the 3-D constant
       kernel from the continuous ball integral, a fixed m = 3 cubic lattice
       with `partial_volume = "linear"` has an independently computable
       discrete diffusivity factor c_disc / c = 1.062200 (+6.22% quadrature
       offset, independent of delta/a).  Against the classical solution at
       nominal c, this produces an irreducible ~2.4% L2 plateau in p(0, tau)
       at m = 3 (still gated <= 3% by D1).  The delta-convergence gate
       therefore checks:
       - F1: L2 error of p(0, tau)/p0 against `reference.py` evaluated at the
         independently computed discrete diffusivity c_disc decreases
         monotonically as delta/a shrinks (0.286 -> 0.194 -> 0.146).
       - F2: L2 error of u_z(b, tau)/u_z_drained against classical `reference.py`
         decreases monotonically as delta/a shrinks.
       Both raw (nominal c) and quadrature-adjusted (c_disc) L2 errors and
       observed log-log rates are reported.

WEAKNESS, stated plainly:
  - Single-process only (`--no-default-features --features precision-double`).
  - Uses explicit mass scaling (artificial density rho) and viscous damping to
    track quasi-static equilibrium inside the explicit velocity-Verlet loop.
    The initial snap of p(+/-a) = 0 at tau = 0 launches a short acoustic
    transient (~1 wave transit time, tau < 0.01), so the consolidation history
    and Mandel-Cryer peak are evaluated for tau >= 0.01.
  - Uses `surface_correction = "none"` because `peri_poro::poro_force_on_point`
    does not apply `peri_state`'s energy surface-correction multiplier to the
    Biot pore-pressure scalar state; the resulting O(delta/a) boundary layer at
    the free surfaces x = +/-a is visible in the convergence ladder.
  - Constant permeability only (`law = "constant"`); strain-dependent
    permeability is outside linear Mandel theory.

Run from the repository root:
    $BENCH_PYTHON examples/pd_poroelastic_mandel/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import concurrent.futures
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

EXAMPLE = "pd_poroelastic_mandel"
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")

# --- Physical parameters (matching reference.py defaults) -------------------
G = 1.0e9
NU = 0.2
NU_U = 0.4
B_SKEMPTON = 0.8
C_CONSOL = 1.0
A_HALF = 1.0
F_HALF = 1.0e6
VISCOSITY = 1.0e-3

E_MOD = 2.0 * G * (1.0 + NU)
LAMBDA = 2.0 * G * NU / (1.0 - 2.0 * NU)
BIOT_ALPHA = 3.0 * (NU_U - NU) / (B_SKEMPTON * (1.0 - 2.0 * NU) * (1.0 + NU_U))
STORAGE = BIOT_ALPHA * BIOT_ALPHA * (1.0 - 2.0 * NU) * (1.0 - 2.0 * NU_U) / (2.0 * G * (NU_U - NU))
S_1D = STORAGE + (BIOT_ALPHA * BIOT_ALPHA) / (LAMBDA + 2.0 * G)
K0 = C_CONSOL * VISCOSITY * S_1D

# --- Pre-stated pass bands (see module docstring) ---------------------------
TOL_UNDRAINED_PC = 0.05
TOL_UNDRAINED_PMEAN = 0.03
TOL_UNDRAINED_UZ = 0.05
TOL_FORCE_BALANCE = 1.0e-3

TOL_PEAK_P = 0.03
PEAK_TAU_MIN = 0.04
PEAK_TAU_MAX = 0.09

TOL_HISTORY_P_L2 = 0.03
TOL_HISTORY_UZ_L2 = 0.04
MAX_LATE_P_RATIO = 0.60

TOL_SYMMETRY = 1.0e-10
TOL_DRAINED_BC = 1.0e-12
TOL_PROFILE_L2 = 0.04

PROFILE_TAUS = [0.01, 0.06, 0.10, 0.20, 0.50]
GATED_PROFILE_TAUS = [0.06, 0.10, 0.20, 0.50]
TAU_MAX = 0.50
DT = 4.0e-5
M_HORIZON = 3

# Three-rung delta-convergence ladder at fixed m = delta/dx = 3:
#   nx = 21, 31, 41  =>  delta/a = 0.286, 0.194, 0.146
# Mass density scales as (nx/21)^2 to keep the mechanical CFL margin constant
# at fixed dt = 4e-5 while keeping wave transit time << tau_peak (~0.06).
RUNGS = [
    {
        "nx": 21,
        "m": 3,
        "rho": 4.0e4,
        "damping": 600.0,
        "plate_damping": 800.0,
        "undrained_steps": 800,
        "ramp_steps": 200,
    },
    {
        "nx": 31,
        "m": 3,
        "rho": 8.7e4,
        "damping": 400.0,
        "plate_damping": 550.0,
        "undrained_steps": 1100,
        "ramp_steps": 250,
    },
    {
        "nx": 41,
        "m": 3,
        "rho": 1.52e5,
        "damping": 300.0,
        "plate_damping": 400.0,
        "undrained_steps": 1400,
        "ramp_steps": 300,
    },
]


def discrete_darcy_factor(m_hor):
    """Independently compute c_disc / c for the 3-D constant-kernel Darcy
    operator on a cubic lattice with linear partial-volume correction."""
    delta = float(m_hor)
    c_mob = 6.0 / (math.pi * delta ** 4)
    total = 0.0
    lim = m_hor + 1
    for ix in range(-lim, lim + 1):
        for iy in range(-lim, lim + 1):
            for iz in range(-lim, lim + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                r = math.sqrt(ix * ix + iy * iy + iz * iz)
                if r <= delta - 0.5:
                    frac = 1.0
                elif r <= delta + 0.5:
                    frac = delta + 0.5 - r
                else:
                    continue
                total += c_mob * (0.5 * ix * ix / r) * frac
    return total

CARGO_BUILD = [
    "cargo", "build", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE,
]
CARGO_RUN = [
    "cargo", "run", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE, "--",
]


def make_config(rung):
    nx = rung["nx"]
    m_hor = rung["m"]
    dx = 2.0 * A_HALF / nx
    delta = m_hor * dx
    ny = 2 * m_hor + 1
    nz_int = max(4, m_hor if m_hor % 2 == 0 else m_hor + 1)
    nz = nz_int + 2 * m_hor
    b_half = 0.5 * nz_int * dx
    y_half = 0.5 * ny * dx
    z_half = 0.5 * nz * dx
    pad = max(0.5, 2.5 * delta)
    consol_steps = int(round(TAU_MAX * A_HALF * A_HALF / (C_CONSOL * DT)))
    total_steps = rung["undrained_steps"] + consol_steps
    report_every = int(round(0.01 * A_HALF * A_HALF / (C_CONSOL * DT)))
    prof_str = ", ".join(f"{t:.4f}" for t in PROFILE_TAUS)

    return f"""# Auto-generated Mandel verification config (nx = {nx}, m = {m_hor})
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-A_HALF - pad:.16g}
x_high = {A_HALF + pad:.16g}
y_low = {-y_half - pad:.16g}
y_high = {y_half + pad:.16g}
z_low = {-z_half - pad:.16g}
z_high = {z_half + pad:.16g}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {max(delta * 1.05, 0.05):.16g}
every = 1000000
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
density = {rung['rho']:.16g}

[[dev_soil_peri.lattice]]
material = "poroelastic"
min = [{-A_HALF:.16g}, {-y_half:.16g}, {-z_half:.16g}]
max = [{A_HALF:.16g}, {y_half:.16g}, {z_half:.16g}]
spacing = {dx:.16g}

[peri_poro]
biot_alpha = {BIOT_ALPHA:.16g}
storage = {STORAGE:.16g}
viscosity = {VISCOSITY:.16g}
initial_pressure = 0.0
dim = "three"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = {K0:.16g}

[mandel]
half_width = {A_HALF:.16g}
half_height = {b_half:.16g}
half_force = {F_HALF:.16g}
consolidation_coeff = {C_CONSOL:.16g}
undrained_steps = {rung['undrained_steps']}
ramp_steps = {rung['ramp_steps']}
damping = {rung['damping']:.16g}
plate_damping = {rung['plate_damping']:.16g}
plate_mass_factor = 0.5
drained_layers = 1
report_every = {report_every}
profile_taus = [{prof_str}]

[output]
dir = "examples/pd_poroelastic_mandel/out"

[run]
steps = {total_steps}
dt = {DT:.16g}
thermo = 5000
""", dx, delta, b_half


def parse_kv(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_log(text):
    data = {
        "setup": None,
        "undrained": None,
        "consol": [],
        "profiles": [],
        "summary": None,
    }
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("SETUP "):
            data["setup"] = parse_kv(line.split()[1:])
        elif line.startswith("UNDRAINED "):
            data["undrained"] = parse_kv(line.split()[1:])
        elif line.startswith("CONSOL "):
            data["consol"].append(parse_kv(line.split()[1:]))
        elif line.startswith("SUMMARY "):
            data["summary"] = parse_kv(line.split()[1:])
        elif line.startswith("PROFILE "):
            parts = line.split()
            meta = parse_kv(parts[1:4])
            pts = []
            for pair in parts[4].split(","):
                xi_s, p_s = pair.split(":")
                pts.append((float(xi_s), float(p_s)))
            meta["points"] = pts
            data["profiles"].append(meta)
    return data


def run_rung(rung):
    nx = rung["nx"]
    cfg_text, dx, delta, b_half = make_config(rung)
    cfg_path = os.path.join(OUTDIR, f"config_nx{nx}.toml")
    log_path = os.path.join(OUTDIR, f"run_nx{nx}.log")
    with open(cfg_path, "w") as f:
        f.write(cfg_text)

    t0 = time.time()
    proc = subprocess.run(
        CARGO_RUN + [cfg_path],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=1800,
    )
    wall = time.time() - t0
    with open(log_path, "w") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nx={nx} failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}"
        )
    parsed = parse_log(proc.stdout)
    if not parsed["undrained"] or not parsed["summary"]:
        raise RuntimeError(f"nx={nx} missing UNDRAINED or SUMMARY in log")
    return {
        "nx": nx,
        "m": rung["m"],
        "dx": dx,
        "delta": delta,
        "delta_over_a": delta / A_HALF,
        "b_half": b_half,
        "wall_secs": wall,
        "parsed": parsed,
    }


def analyze_rung(res, roots):
    p0 = ref.undrained_pressure(F_HALF, B_SKEMPTON, NU_U, A_HALF)
    b = res["b_half"]
    uz_undrained = ref.vertical_displacement(
        0.0, F_HALF, G, NU, NU_U, C_CONSOL, A_HALF, b=b, B=B_SKEMPTON, roots=roots
    )
    uz_drained = -F_HALF * (1.0 - NU) * b / (2.0 * G * A_HALF)

    # Analytic Mandel-Cryer peak on a fine tau grid around tau ~ 0.06
    fine_taus = [0.02 + 0.001 * k for k in range(101)]
    peak_tau_ana, peak_p_ana = max(
        (
            (t, ref.pore_pressure(0.0, t, F_HALF, G, NU, NU_U, B_SKEMPTON, C_CONSOL, A_HALF, roots=roots))
            for t in fine_taus
        ),
        key=lambda kv: kv[1],
    )

    u = res["parsed"]["undrained"]
    s = res["parsed"]["summary"]
    consol = res["parsed"]["consol"]
    profiles = res["parsed"]["profiles"]

    # Undrained errors
    undrained_pc_err = abs(u["p_center"] - p0) / p0
    undrained_pmean_err = abs(u["p_mean"] - p0) / p0
    undrained_uz_err = abs(u["uz_plate"] - uz_undrained) / abs(uz_undrained)
    force_bal_err = abs(u["f_react"] - 2.0 * F_HALF) / (2.0 * F_HALF)

    # Consolidation time-series errors for tau >= 0.01 (both nominal c and discrete c_disc)
    c_factor = discrete_darcy_factor(res["m"])
    c_disc = C_CONSOL * c_factor
    qs_rows = [row for row in consol if row["tau"] >= 0.01 - 1e-9]
    p_sq = 0.0
    p_sq_disc = 0.0
    uz_sq = 0.0
    p_max_err = 0.0
    uz_max_err = 0.0
    for row in qs_rows:
        tau = row["tau"]
        t_val = tau * A_HALF * A_HALF / C_CONSOL
        pa = ref.pore_pressure(0.0, t_val, F_HALF, G, NU, NU_U, B_SKEMPTON, C_CONSOL, A_HALF, roots=roots)
        pa_disc = ref.pore_pressure(0.0, t_val, F_HALF, G, NU, NU_U, B_SKEMPTON, c_disc, A_HALF, roots=roots)
        uza = ref.vertical_displacement(
            t_val, F_HALF, G, NU, NU_U, C_CONSOL, A_HALF, b=b, B=B_SKEMPTON, roots=roots
        )
        ep = abs(row["p_center"] - pa) / p0
        ep_disc = abs(row["p_center"] - pa_disc) / p0
        euz = abs(row["uz_plate"] - uza) / abs(uz_drained)
        p_sq += ep * ep
        p_sq_disc += ep_disc * ep_disc
        uz_sq += euz * euz
        p_max_err = max(p_max_err, ep)
        uz_max_err = max(uz_max_err, euz)
    n_qs = len(qs_rows)
    hist_p_l2 = math.sqrt(p_sq / n_qs)
    hist_p_l2_disc = math.sqrt(p_sq_disc / n_qs)
    hist_uz_l2 = math.sqrt(uz_sq / n_qs)

    # Spatial profile errors
    profile_metrics = {}
    max_sym_err = 0.0
    max_bc_err = 0.0
    for prof in profiles:
        tau = prof["tau"]
        t_val = tau * A_HALF * A_HALF / C_CONSOL
        pts = prof["points"]
        n_pts = len(pts)
        # Symmetry and drained BC
        for k in range(n_pts // 2):
            sym_err = abs(pts[k][1] - pts[n_pts - 1 - k][1]) / p0
            max_sym_err = max(max_sym_err, sym_err)
        max_bc_err = max(max_bc_err, abs(pts[0][1]) / p0, abs(pts[-1][1]) / p0)
        sq = 0.0
        for xi, ps in pts:
            pa = ref.pore_pressure(
                xi * A_HALF, t_val, F_HALF, G, NU, NU_U, B_SKEMPTON, C_CONSOL, A_HALF, roots=roots
            )
            e = (ps - pa) / p0
            sq += e * e
        l2 = math.sqrt(sq / n_pts)
        profile_metrics[f"{prof['target_tau']:.2f}"] = {
            "tau": tau,
            "l2_over_p0": l2,
        }

    return {
        "nx": res["nx"],
        "m": res["m"],
        "dx": res["dx"],
        "delta": res["delta"],
        "delta_over_a": res["delta_over_a"],
        "b_half": b,
        "wall_secs": res["wall_secs"],
        "p0_analytic": p0,
        "uz_undrained_analytic": uz_undrained,
        "uz_drained_analytic": uz_drained,
        "peak_p_analytic": peak_p_ana,
        "peak_tau_analytic": peak_tau_ana,
        "undrained": {
            "p_center": u["p_center"],
            "p_mean": u["p_mean"],
            "uz_plate": u["uz_plate"],
            "f_react": u["f_react"],
            "p_center_rel_err": undrained_pc_err,
            "p_mean_rel_err": undrained_pmean_err,
            "uz_rel_err": undrained_uz_err,
            "force_balance_rel_err": force_bal_err,
        },
        "mandel_cryer": {
            "peak_p_center": s["peak_p_center"],
            "peak_over_p0_meas": s["peak_p_center"] / u["p_center"],
            "peak_over_p0_ana": s["peak_p_center"] / p0,
            "peak_tau": s["peak_tau"],
            "peak_p_rel_err": abs(s["peak_p_center"] - peak_p_ana) / p0,
        },
        "history": {
            "n_points": n_qs,
            "c_disc_factor": c_factor,
            "p_l2_over_p0": hist_p_l2,
            "p_l2_over_p0_c_disc": hist_p_l2_disc,
            "p_linf_over_p0": p_max_err,
            "uz_l2_over_uz_drained": hist_uz_l2,
            "uz_linf_over_uz_drained": uz_max_err,
            "final_tau": s["final_tau"],
            "final_p_over_p0": s["final_p_center"] / p0,
            "final_uz_over_uz_drained": s["final_uz"] / uz_drained,
        },
        "profiles": profile_metrics,
        "max_symmetry_err": max_sym_err,
        "max_drained_bc_err": max_bc_err,
    }


def make_plots(results, metrics, roots):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("NOTE: matplotlib not available in current python; skipping inline plot generation.")
        return []

    os.makedirs(PLOTDIR, exist_ok=True)
    p0 = ref.undrained_pressure(F_HALF, B_SKEMPTON, NU_U, A_HALF)
    created = []

    # 1. History plot: Mandel-Cryer overshoot p(0, tau)/p0 and settlement u_z(b, tau)/u_z_drained
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    taus_ana = [0.002 + 0.002 * k for k in range(250)]
    p_ana = [
        ref.pore_pressure(0.0, t, F_HALF, G, NU, NU_U, B_SKEMPTON, C_CONSOL, A_HALF, roots=roots) / p0
        for t in taus_ana
    ]
    uz_drained_unit = -F_HALF * (1.0 - NU) / (2.0 * G * A_HALF)
    uz_ana = [
        ref.vertical_displacement(t, F_HALF, G, NU, NU_U, C_CONSOL, A_HALF, b=1.0, B=B_SKEMPTON, roots=roots)
        / uz_drained_unit
        for t in taus_ana
    ]
    ax1.plot(taus_ana, p_ana, "k-", lw=2.0, label="Analytic (Mandel 1953)")
    ax1.axhline(1.0, color="0.6", ls=":", lw=1.0, label=r"$p_0$ (undrained)")
    ax2.plot(taus_ana, uz_ana, "k-", lw=2.0, label="Analytic (Mandel 1953)")

    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    for res, met, col in zip(results, metrics, colors):
        label = rf"$N_x={res['nx']}, m={res['m']}$ ($\delta/a={res['delta_over_a']:.3f}$)"
        rows = [r for r in res["parsed"]["consol"] if r["tau"] >= 0.01 - 1e-9]
        ts = [r["tau"] for r in rows]
        ps = [r["p_center"] / p0 for r in rows]
        uzs = [r["uz_plate"] / met["uz_drained_analytic"] for r in rows]
        ax1.plot(ts, ps, "o-", ms=3.0, lw=1.2, color=col, label=label)
        ax2.plot(ts, uzs, "o-", ms=3.0, lw=1.2, color=col, label=label)

    ax1.set_xlabel(r"Dimensionless time $\tau = c t / a^2$")
    ax1.set_ylabel(r"Centre pore pressure $p(0, \tau) / p_0$")
    ax1.set_title("Mandel-Cryer Overshoot & Consolidation")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel(r"Dimensionless time $\tau = c t / a^2$")
    ax2.set_ylabel(r"Normalized settlement $u_z(b, \tau) / u_{z,\mathrm{drained}}$")
    ax2.set_title("Rigid-Plate Vertical Settlement")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    p1 = os.path.join(PLOTDIR, "mandel_cryer_history.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Spatial profiles at finest rung + joint (delta, m)-convergence log-log plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    finest = results[-1]
    xs_dense = [-1.0 + 2.0 * k / 200.0 for k in range(201)]
    prof_cols = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for prof, col in zip(finest["parsed"]["profiles"], prof_cols):
        tau = prof["tau"]
        pa = [
            ref.pore_pressure(xi * A_HALF, tau, F_HALF, G, NU, NU_U, B_SKEMPTON, C_CONSOL, A_HALF, roots=roots)
            / p0
            for xi in xs_dense
        ]
        ax1.plot(xs_dense, pa, "-", lw=1.5, color=col, label=rf"$\tau={prof['target_tau']:.2f}$ (ana)")
        xs_s = [pt[0] for pt in prof["points"]]
        ps_s = [pt[1] / p0 for pt in prof["points"]]
        ax1.plot(xs_s, ps_s, "o", ms=3.5, color=col, alpha=0.85)
    ax1.set_xlabel(r"Normalized position $x / a$")
    ax1.set_ylabel(r"Pore pressure $p(x, \tau) / p_0$")
    ax1.set_title(rf"Spatial Pressure Profiles ($N_x={finest['nx']}$, $m={finest['m']}$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    ds = [m["delta_over_a"] for m in metrics]
    p_errs = [m["history"]["p_l2_over_p0_c_disc"] for m in metrics]
    p_errs_nom = [m["history"]["p_l2_over_p0"] for m in metrics]
    uz_errs = [m["history"]["uz_l2_over_uz_drained"] for m in metrics]
    ax2.loglog(ds, p_errs, "o-", lw=1.8, ms=6, color="#1b9e77", label=r"$L_2$ $p(0,\tau)/p_0$ (vs $c_{\mathrm{disc}}$)")
    ax2.loglog(ds, p_errs_nom, "o:", lw=1.2, ms=4.5, color="#1b9e77", alpha=0.65, label=r"$L_2$ $p(0,\tau)/p_0$ (vs nominal $c$)")
    ax2.loglog(ds, uz_errs, "s-", lw=1.8, ms=6, color="#d95f02", label=r"$L_2$ $u_z(b,\tau)/u_{z,\mathrm{drained}}$")
    c_ref = uz_errs[0] / ds[0]
    ax2.loglog(ds, [c_ref * d for d in ds], "k--", lw=1.0, alpha=0.6, label=r"$O(\delta/a)$ slope")
    ax2.set_xlabel(r"Normalized horizon $\delta / a$ ($m = \delta/\Delta x = 3$)")
    ax2.set_ylabel("Relative $L_2$ error")
    ax2.set_title(r"$\delta$-Convergence Ladder ($m = 3$)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    p2 = os.path.join(PLOTDIR, "mandel_profiles_and_convergence.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)
    return created


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []

    def check(name, cond, detail):
        tag = "PASS" if cond else "FAIL"
        print(f"{tag}: {name} ({detail})")
        if not cond:
            failures.append((name, detail))

    # A. Reference self-test
    print("=== Check A: reference.py selftest ===")
    try:
        ref.selftest()
        check("A_reference_selftest", True, "all 6 analytic checks passed")
    except Exception as exc:
        check("A_reference_selftest", False, str(exc))
        sys.exit(1)

    # Precompute Mandel roots once
    roots = ref.mandel_roots(200, NU, NU_U)

    if "--plot-only" in sys.argv[1:]:
        results = []
        for rung in RUNGS:
            nx = rung["nx"]
            log_path = os.path.join(OUTDIR, f"run_nx{nx}.log")
            with open(log_path) as f:
                parsed = parse_log(f.read())
            _, dx, delta, b_half = make_config(rung)
            results.append({
                "nx": nx, "m": rung["m"], "dx": dx, "delta": delta,
                "delta_over_a": delta / A_HALF, "b_half": b_half,
                "wall_secs": 0.0, "parsed": parsed,
            })
        metrics = [analyze_rung(res, roots) for res in results]
        plots = make_plots(results, metrics, roots)
        print("Rendered plots:", plots)
        return

    # Build once
    print(f"\n=== Building {EXAMPLE} (release, --no-default-features --features precision-double) ===")
    b = subprocess.run(CARGO_BUILD, cwd=REPO, text=True, capture_output=True)
    if b.returncode != 0:
        print(b.stdout[-2000:])
        print(b.stderr[-2000:])
        sys.exit("BUILD FAILED")

    print(f"\n=== Running {len(RUNGS)}-rung delta-convergence ladder (nx={[(r['nx'], r['m']) for r in RUNGS]}) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(RUNGS)) as pool:
        results = list(pool.map(run_rung, RUNGS))

    metrics = [analyze_rung(res, roots) for res in results]

    for m in metrics:
        print(
            f"  nx={m['nx']:2d} m={m['m']} (delta/a={m['delta_over_a']:.3f}, wall={m['wall_secs']:.1f}s): "
            f"undrained p_c_err={m['undrained']['p_center_rel_err']:.2%}, "
            f"uz_err={m['undrained']['uz_rel_err']:.2%}, "
            f"peak={m['mandel_cryer']['peak_over_p0_ana']:.4f}*p0 at tau={m['mandel_cryer']['peak_tau']:.4f}, "
            f"hist_p_L2={m['history']['p_l2_over_p0']:.2%}, "
            f"hist_uz_L2={m['history']['uz_l2_over_uz_drained']:.2%}"
        )

    finest = metrics[-1]

    print("\n=== Grading pre-stated checks ===")
    # B. Undrained initial response (finest rung)
    u = finest["undrained"]
    check(
        "B1_undrained_center_pressure",
        u["p_center_rel_err"] <= TOL_UNDRAINED_PC,
        f"rel_err={u['p_center_rel_err']:.4f} <= {TOL_UNDRAINED_PC:.4f}",
    )
    check(
        "B2_undrained_mean_pressure",
        u["p_mean_rel_err"] <= TOL_UNDRAINED_PMEAN,
        f"rel_err={u['p_mean_rel_err']:.4f} <= {TOL_UNDRAINED_PMEAN:.4f}",
    )
    check(
        "B3_undrained_settlement",
        u["uz_rel_err"] <= TOL_UNDRAINED_UZ,
        f"rel_err={u['uz_rel_err']:.4f} <= {TOL_UNDRAINED_UZ:.4f}",
    )
    check(
        "B4_vertical_force_balance",
        u["force_balance_rel_err"] <= TOL_FORCE_BALANCE,
        f"rel_err={u['force_balance_rel_err']:.3e} <= {TOL_FORCE_BALANCE:.1e}",
    )

    # C. Mandel-Cryer overshoot
    all_overshoot = all(
        m["mandel_cryer"]["peak_p_center"] > m["undrained"]["p_center"]
        and m["mandel_cryer"]["peak_p_center"] > m["p0_analytic"]
        for m in metrics
    )
    check(
        "C1_mandel_cryer_overshoot_all_rungs",
        all_overshoot,
        "peak/p0_ana = [" + ", ".join(f"{m['mandel_cryer']['peak_over_p0_ana']:.4f}" for m in metrics) + "] > 1.0",
    )
    mc = finest["mandel_cryer"]
    check(
        "C2_mandel_cryer_peak_amplitude",
        mc["peak_p_rel_err"] <= TOL_PEAK_P,
        f"peak={mc['peak_over_p0_ana']:.4f}*p0 vs ana={finest['peak_p_analytic']/finest['p0_analytic']:.4f}*p0, err={mc['peak_p_rel_err']:.4f} <= {TOL_PEAK_P:.4f}",
    )
    check(
        "C3_mandel_cryer_peak_timing",
        PEAK_TAU_MIN <= mc["peak_tau"] <= PEAK_TAU_MAX,
        f"tau_peak={mc['peak_tau']:.4f} in [{PEAK_TAU_MIN}, {PEAK_TAU_MAX}] (ana={finest['peak_tau_analytic']:.4f})",
    )

    # D. Consolidation time history
    h = finest["history"]
    check(
        "D1_history_center_pressure_L2",
        h["p_l2_over_p0"] <= TOL_HISTORY_P_L2,
        f"L2={h['p_l2_over_p0']:.4f} <= {TOL_HISTORY_P_L2:.4f} (Linf={h['p_linf_over_p0']:.4f})",
    )
    check(
        "D2_history_settlement_L2",
        h["uz_l2_over_uz_drained"] <= TOL_HISTORY_UZ_L2,
        f"L2={h['uz_l2_over_uz_drained']:.4f} <= {TOL_HISTORY_UZ_L2:.4f} (Linf={h['uz_linf_over_uz_drained']:.4f})",
    )
    check(
        "D3_consolidation_decay_and_settlement",
        h["final_p_over_p0"] < MAX_LATE_P_RATIO and abs(h["final_uz_over_uz_drained"]) > abs(u["uz_plate"] / finest["uz_drained_analytic"]),
        f"p(0,0.5)/p0={h['final_p_over_p0']:.4f} < {MAX_LATE_P_RATIO}, uz(0.5)/uz_inf={h['final_uz_over_uz_drained']:.4f}",
    )

    # E. Spatial profiles
    check(
        "E1_profile_symmetry",
        finest["max_symmetry_err"] <= TOL_SYMMETRY,
        f"max_asym/p0={finest['max_symmetry_err']:.3e} <= {TOL_SYMMETRY:.1e}",
    )
    check(
        "E2_drained_boundary",
        finest["max_drained_bc_err"] <= TOL_DRAINED_BC,
        f"max_|p_bc|/p0={finest['max_drained_bc_err']:.3e} <= {TOL_DRAINED_BC:.1e}",
    )
    prof_errs = [finest["profiles"][f"{t:.2f}"]["l2_over_p0"] for t in GATED_PROFILE_TAUS]
    check(
        "E3_spatial_profiles_L2",
        all(e <= TOL_PROFILE_L2 for e in prof_errs),
        ", ".join(f"tau={t:.2f}:{e:.4f}" for t, e in zip(GATED_PROFILE_TAUS, prof_errs))
        + f" (band <= {TOL_PROFILE_L2:.4f})",
    )

    # F. Delta-convergence ladder at fixed m = 3
    p_l2s_nom = [m["history"]["p_l2_over_p0"] for m in metrics]
    p_l2s_disc = [m["history"]["p_l2_over_p0_c_disc"] for m in metrics]
    uz_l2s = [m["history"]["uz_l2_over_uz_drained"] for m in metrics]
    ds = [m["delta_over_a"] for m in metrics]
    p_rate = math.log(p_l2s_disc[0] / p_l2s_disc[-1]) / math.log(ds[0] / ds[-1])
    uz_rate = math.log(uz_l2s[0] / uz_l2s[-1]) / math.log(ds[0] / ds[-1])
    check(
        "F1_delta_convergence_pressure_c_disc",
        p_l2s_disc[2] < p_l2s_disc[1] < p_l2s_disc[0],
        f"L2(c_disc)=[{p_l2s_disc[0]:.4f}, {p_l2s_disc[1]:.4f}, {p_l2s_disc[2]:.4f}], rate={p_rate:.2f}; raw_c=[{p_l2s_nom[0]:.4f}, {p_l2s_nom[1]:.4f}, {p_l2s_nom[2]:.4f}]",
    )
    check(
        "F2_delta_convergence_settlement",
        uz_l2s[2] < uz_l2s[1] < uz_l2s[0],
        f"L2=[{uz_l2s[0]:.4f}, {uz_l2s[1]:.4f}, {uz_l2s[2]:.4f}], rate={uz_rate:.2f}",
    )

    plots = make_plots(results, metrics, roots)

    report = {
        "example": EXAMPLE,
        "host": os.environ.get("MAC_RUN_HOST", socket.gethostname()),
        "arch": platform.machine(),
        "platform": platform.platform(),
        "parameters": {
            "G": G, "nu": NU, "nu_u": NU_U, "B": B_SKEMPTON, "c": C_CONSOL,
            "a": A_HALF, "F": F_HALF, "E": E_MOD, "biot_alpha": BIOT_ALPHA,
            "storage": STORAGE, "viscosity": VISCOSITY, "k0": K0, "m": M_HORIZON,
        },
        "rungs": metrics,
        "convergence_rates": {"p_l2_rate": p_rate, "uz_l2_rate": uz_rate},
        "plots": [os.path.relpath(p, REPO) for p in plots],
        "passed": len(failures) == 0,
        "failures": failures,
    }
    report_path = os.path.join(OUTDIR, "mandel_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {os.path.relpath(report_path, REPO)}")

    if failures:
        print(f"\nFAILED ({len(failures)} checks)")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
