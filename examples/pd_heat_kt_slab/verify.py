#!/usr/bin/env python3
"""Validation gate: steady 1D slab with temperature-dependent conductivity k(T)
vs the exact Kirchhoff-transform solution.

Wires `PeriThermalPlugin` (`examples/pd_heat_kt_slab/main.rs`) on a 1D slab
x in [0, L] flanked by nonlocal `FixedLayer` collars of thickness delta held at
T_a (left) and T_b (right), with linear temperature-dependent conductivity

    k(T) = k0 * (1 + b * (T - T_a))

updated before each step and combined symmetrically via `harmonic_conductivity`
with axis-wise surface correction. Explicit forward-Euler stepping relaxes the
slab from a linear initial temperature ramp to steady state.

INDEPENDENT REFERENCE:
  Exact closed-form Kirchhoff-transform solution in
  `examples/pd_heat_conduction_1d/reference.py`
  (Carslaw & Jaeger, Conduction of Heat in Solids, 2nd ed., 1959):
      T(x) = T_a + (2 * phi) / (1 + sqrt(1 + 2 * b * phi))
      q    = -(k0 / L) * ((T_b - T_a) + 0.5 * b * (T_b - T_a)^2)

CASES EXERCISED (L = 1.0 m, T_a = 300 K, T_b = 500 K, k0 = 1.0 W/(m*K), rho*c = 1.0):
  1. Conductivity regimes at N = 80, m = 3 (delta/L = 0.0375):
     - b_pos:  b = +0.01   1/K  (k(Tb)/k(Ta) = 3.0, concave-down nonlinear bow +23.61 K)
     - b_zero: b =  0.0    1/K  (k(Tb)/k(Ta) = 1.0, linear-conduction reduction)
     - b_neg:  b = -0.0025 1/K  (k(Tb)/k(Ta) = 0.5, concave-up nonlinear bow -16.23 K)
  2. delta-convergence ladder (b = +0.01, fixed m = 3):
     - N in {20, 40, 80, 160}  (delta/L in {0.15, 0.075, 0.0375, 0.01875})
  3. m-convergence ladder (b = +0.01, fixed delta/L = 0.10):
     - m in {2, 3, 4, 6}       (N in {20, 30, 40, 60})

PRE-STATED PASS BANDS (derived before the run):
  A. STABILITY.      dt / dt_max < 0.5 at both initial and final states.
  B. STEADY STATE.   Normalized max interior residual
                     max |q_dot_i| / (k0 * |Tb - Ta| / L^2) <= 1.0e-6.
  C. FLUX BALANCE.   Discrete bond-crossing flux q_PD(x_c) across x/L in
                     {0.25, 0.50, 0.75} agrees within <= 1.0e-6 relative.
  D. NONLINEARITY & ACCURACY.
                     - At N = 80 (delta/L = 0.0375) across b_pos, b_zero, b_neg:
                       rel L2 temperature error <= 2.0e-2,
                       rel steady heat-flux error <= 5.0e-2.
                     - Midpoint nonlinear bow T(L/2) - T_lin(L/2) for b_pos and
                       b_neg matches Kirchhoff analytic bow within <= 5.0e-2 rel,
                       with opposite signs and >= 5x the band away from linear.
                     - At finest delta (N = 160, delta/L = 0.01875, b_pos):
                       rel L2 temp error <= 1.0e-2, rel Linf temp error <= 2.0e-2,
                       rel steady heat-flux error <= 2.5e-2.
  E. DELTA-CONVERGENCE.
                     Strictly monotone decrease with delta; fitted log-log rate
                     in [0.8, 2.2] for both L2 temperature error and flux error
                     (O(delta) from constant-value FixedLayer collars up to O(delta^2) bulk).
  F. M-CONVERGENCE.  Successive-difference L2 norm decreases monotonically across
                     m in {2, 3, 4, 6} while classical error plateaus at the
                     fixed-delta nonlocal offset (within 2x of the coarse rung).

WEAKNESS, stated plainly.
  - Constant-value FixedLayer collars introduce an O(delta) effective boundary
    shift, limiting overall delta-convergence to first order even though the
    interior harmonic-mean operator is O(delta^2) accurate.
  - 1D point volumes (V_i = dx) are assigned in PostSetup because
    PeriLatticePlugin initializes 3D cell volumes dx^3.
  - Single-process only (--no-default-features); purely thermal (no mechanical
    or thermal-expansion coupling).

Run from the repository root:
  $BENCH_PYTHON examples/pd_heat_kt_slab/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXAMPLE = "pd_heat_kt_slab"
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT_PATH = os.path.join(HERE, "kt_slab_report.json")
PLOT_PATH = os.path.join(PLOTDIR, "kt_slab_validation.png")
REF_PATH = os.path.join(REPO, "examples", "pd_heat_conduction_1d", "reference.py")

# --- physical problem parameters (application-neutral SI) --------------------
L_SLAB = 1.0
T_A = 300.0
T_B = 500.0
K0 = 1.0
RHO_C = 1.0
B_POS = 0.01       # k(Tb)/k(Ta) = 3.0
B_ZERO = 0.0       # k(Tb)/k(Ta) = 1.0
B_NEG = -0.0025    # k(Tb)/k(Ta) = 0.5

# --- pre-stated pass bands (see module docstring) ----------------------------
MAX_DT_RATIO = 0.5
TOL_RESID_REL = 1.0e-6
TOL_FLUX_BALANCE = 1.0e-6
TOL_T_L2_N80 = 2.0e-2
TOL_Q_REL_N80 = 5.0e-2
TOL_BOW_REL = 5.0e-2
TOL_T_L2_FINE = 1.0e-2
TOL_T_LINF_FINE = 2.0e-2
TOL_Q_REL_FINE = 2.5e-2
RATE_MIN = 0.8
RATE_MAX = 2.2

CARGO = [
    "cargo",
    "run",
    "--release",
    "--no-default-features",
    "--features",
    "precision-double",
    "--example",
    EXAMPLE,
    "--",
]


def load_reference():
    spec = importlib.util.spec_from_file_location("pd_heat_1d_reference", REF_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(cmd, timeout=1200):
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout
    )


def build():
    print("building %s (release, --no-default-features)..." % EXAMPLE)
    r = run(
        [
            "cargo",
            "build",
            "--release",
            "--no-default-features",
            "--features",
            "precision-double",
            "--example",
            EXAMPLE,
        ]
    )
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def harmonic_number(m):
    return sum(1.0 / r for r in range(1, m + 1))


def make_config(path, n_cells, m_horizon, b_coeff):
    dx = L_SLAB / n_cells
    collar = m_horizon * dx
    horizon = collar * (1.0 + 1.0e-6)
    bin_size = horizon * 1.1
    k_a = K0
    k_b = K0 * (1.0 + b_coeff * (T_B - T_A))
    k_max = max(k_a, k_b)
    k_min = min(k_a, k_b)

    h_m = harmonic_number(m_horizon)
    dt_max_est = RHO_C * m_horizon * (m_horizon + 1) * dx * dx / (4.0 * k_max * h_m)
    dt = 0.35 * dt_max_est

    # Relaxation time scale tau_1 = L^2 * rho*c / (pi^2 * k_min); t_final = 2.6 * L^2 * rho*c / k_min
    # decays the fundamental mode by exp(-pi^2 * 2.6) ~ 7e-12, ensuring resid_rel << 1e-6.
    t_final = 2.6 * L_SLAB * L_SLAB * RHO_C / k_min
    steps = max(2000, int(math.ceil(t_final / dt)))
    report_every = max(1, steps // 5)

    text = f"""# Auto-generated config for pd_heat_kt_slab: N={n_cells}, m={m_horizon}, b={b_coeff}
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-collar - 2.0 * dx:.12g}
x_high = {L_SLAB + collar + 2.0 * dx:.12g}
y_low = {-dx:.12g}
y_high = {2.0 * dx:.12g}
z_low = {-dx:.12g}
z_high = {2.0 * dx:.12g}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.12g}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.12g}

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [{-collar:.12g}, 0.0, 0.0]
max = [{L_SLAB + collar:.12g}, {dx:.12g}, {dx:.12g}]
spacing = {dx:.12g}

[peri_thermal]
dim = 1
conductivity = {K0:.12g}
heat_capacity = {RHO_C:.12g}
initial_temperature = {T_A:.12g}
surface_correction = true

[peri_thermal.conductivity_law]
law = "linear"
k0 = {K0:.12g}
b = {b_coeff:.12g}
t_ref = {T_A:.12g}

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {collar:.12g}
value = {T_A:.12g}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {L_SLAB:.12g}
depth = {collar:.12g}
value = {T_B:.12g}

[kt_slab]
length = {L_SLAB:.12g}
t_a = {T_A:.12g}
t_b = {T_B:.12g}
spacing = {dx:.12g}
report_every = {report_every}

[output]
dir = "examples/pd_heat_kt_slab/out"

[run]
steps = {steps}
dt = {dt:.12e}
thermo = {steps}
"""
    with open(path, "w") as f:
        f.write(text)
    return {
        "n_cells": n_cells,
        "m": m_horizon,
        "dx": dx,
        "delta": collar,
        "b": b_coeff,
        "dt": dt,
        "steps": steps,
    }


def parse_kv(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_case(label, n_cells, m_horizon, b_coeff, ref_mod):
    cfg_path = os.path.join(OUTDIR, "config_%s.toml" % label)
    meta = make_config(cfg_path, n_cells, m_horizon, b_coeff)
    r = run(CARGO + [os.path.relpath(cfg_path, REPO)])
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % label)
    if "KT_SLAB_DONE" not in r.stdout:
        sys.exit("run did not reach KT_SLAB_DONE (%s)" % label)

    with open(os.path.join(OUTDIR, "run_%s.log" % label), "w") as f:
        f.write(r.stdout)

    dt_init = None
    dt_final = None
    digests = []
    fluxes = []
    points = []
    for line in r.stdout.splitlines():
        if line.startswith("STABLE_DT_INIT "):
            dt_init = {k: float(v) for k, v in parse_kv(line.split()[1:]).items()}
        elif line.startswith("STABLE_DT_FINAL "):
            dt_final = {k: float(v) for k, v in parse_kv(line.split()[1:]).items()}
        elif line.startswith("DIGEST "):
            kv = parse_kv(line.split()[1:])
            digests.append({k: (int(v) if k == "step" else float(v)) for k, v in kv.items()})
        elif line.startswith("FLUX "):
            fluxes.append({k: float(v) for k, v in parse_kv(line.split()[1:]).items()})
        elif line.startswith("POINT "):
            points.append({k: float(v) for k, v in parse_kv(line.split()[1:]).items()})

    assert dt_init is not None and dt_final is not None, "missing STABLE_DT lines"
    assert len(fluxes) == 3, "expected 3 FLUX lines"
    assert len(points) == n_cells, f"expected {n_cells} interior points, got {len(points)}"

    # Compare against Kirchhoff exact reference from reference.py
    dT = abs(T_B - T_A)
    xs = [p["x"] for p in points]
    T_pd = [p["T"] for p in points]
    T_ref = [
        ref_mod.kirchhoff_steady_slab_temperature(x, L_SLAB, T_A, T_B, K0, b_coeff)
        for x in xs
    ]
    errs = [abs(tp - tr) for tp, tr in zip(T_pd, T_ref)]
    rel_l2 = math.sqrt(sum(e * e for e in errs) / len(errs)) / dT
    rel_linf = max(errs) / dT

    # Midpoint temperature by linear interpolation between the two straddling cells
    mid_x = 0.5 * L_SLAB
    T_mid_pd = interp_profile(xs, T_pd, mid_x)
    T_mid_ref = ref_mod.kirchhoff_steady_slab_temperature(mid_x, L_SLAB, T_A, T_B, K0, b_coeff)
    T_mid_lin = 0.5 * (T_A + T_B)
    bow_pd = T_mid_pd - T_mid_lin
    bow_ref = T_mid_ref - T_mid_lin

    q_exact = ref_mod.kirchhoff_steady_slab_flux(L_SLAB, T_A, T_B, K0, b_coeff)
    q_mid = next(fl["q_pd"] for fl in fluxes if abs(fl["frac"] - 0.50) < 1e-6)
    flux_balance_rel = max(abs(fl["q_pd"] - q_mid) for fl in fluxes) / abs(q_mid)
    flux_rel_err = abs(q_mid - q_exact) / abs(q_exact)

    return {
        "label": label,
        "meta": meta,
        "dt_init": dt_init,
        "dt_final": dt_final,
        "final_resid_rel": digests[-1]["resid_rel"],
        "fluxes": fluxes,
        "q_mid": q_mid,
        "q_exact": q_exact,
        "flux_balance_rel": flux_balance_rel,
        "flux_rel_err": flux_rel_err,
        "t_rel_l2": rel_l2,
        "t_rel_linf": rel_linf,
        "T_mid_pd": T_mid_pd,
        "T_mid_ref": T_mid_ref,
        "bow_pd": bow_pd,
        "bow_ref": bow_ref,
        "xs": xs,
        "T_pd": T_pd,
        "T_ref": T_ref,
    }


def interp_profile(xs, vals, xq):
    if xq <= xs[0]:
        return vals[0]
    if xq >= xs[-1]:
        return vals[-1]
    lo = 0
    hi = len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= xq:
            lo = mid
        else:
            hi = mid
    w = (xq - xs[lo]) / (xs[hi] - xs[lo])
    return (1.0 - w) * vals[lo] + w * vals[hi]


def fit_loglog_slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def render_plot(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        uv = shutil.which("uv")
        if uv and os.environ.get("KT_SLAB_PLOT_RETRY") != "1":
            env = dict(os.environ)
            env["KT_SLAB_PLOT_RETRY"] = "1"
            r = subprocess.run(
                [uv, "run", "--quiet", "--with", "matplotlib", "python3", __file__, "--plot-only"],
                cwd=REPO,
                env=env,
            )
            if r.returncode == 0:
                return
        print("WARNING: matplotlib unavailable; skipping plot generation")
        return

    os.makedirs(PLOTDIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel 1: Temperature profiles across conductivity regimes
    ax = axes[0]
    styles = [
        ("b_pos", "b = +0.01 (k_b/k_a = 3.0)", "#d62728"),
        ("b_zero", "b = 0.0 (linear limit)", "#1f77b4"),
        ("b_neg", "b = -0.0025 (k_b/k_a = 0.5)", "#2ca02c"),
    ]
    for key, label, color in styles:
        c = report["regimes"][key]
        ax.plot(c["xs"], c["T_ref"], "-", color=color, lw=1.8, label=label + " (Kirchhoff)")
        ax.plot(c["xs"][::4], c["T_pd"][::4], "o", color=color, ms=4.0, mfc="none", mew=1.2)
    ax.set_xlabel("x / L")
    ax.set_ylabel("Temperature T [K]")
    ax.set_title("Steady Profiles (N=80, m=3; circles = PD)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel 2: delta-convergence ladder
    ax = axes[1]
    dl = report["delta_ladder"]
    deltas = [c["meta"]["delta"] / L_SLAB for c in dl["rungs"]]
    t_l2 = [c["t_rel_l2"] for c in dl["rungs"]]
    q_err = [c["flux_rel_err"] for c in dl["rungs"]]
    ax.loglog(deltas, t_l2, "o-", color="#1f77b4", lw=1.8,
              label=f"T rel L2 (rate={dl['t_l2_rate']:.2f})")
    ax.loglog(deltas, q_err, "s-", color="#d62728", lw=1.8,
              label=f"q rel err (rate={dl['flux_rate']:.2f})")
    # O(delta) reference slope
    ref_x = [deltas[-1], deltas[0]]
    ref_y = [t_l2[-1] * 0.7, t_l2[-1] * 0.7 * (deltas[0] / deltas[-1])]
    ax.loglog(ref_x, ref_y, "k--", lw=1.0, alpha=0.6, label="O(delta) slope")
    ax.set_xlabel("Horizon ratio delta / L  (fixed m = 3)")
    ax.set_ylabel("Relative error vs Kirchhoff")
    ax.set_title("delta-Convergence (b = +0.01)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 3: m-convergence ladder
    ax = axes[2]
    ml = report["m_ladder"]
    ms = [c["meta"]["m"] for c in ml["rungs"]]
    m_t_l2 = [c["t_rel_l2"] for c in ml["rungs"]]
    ax.plot(ms, m_t_l2, "o-", color="#1f77b4", lw=1.8, label="vs Kirchhoff (fixed-delta plateau)")
    sd_ms = [p["m_fine"] for p in ml["successive_diffs"]]
    sd_vals = [p["rel_l2"] for p in ml["successive_diffs"]]
    ax.plot(sd_ms, sd_vals, "s--", color="#ff7f0e", lw=1.8, label="successive diff ||T_m - T_prev||")
    ax.set_yscale("log")
    ax.set_xlabel("Horizon factor m = delta / dx  (fixed delta/L = 0.10)")
    ax.set_ylabel("Relative L2 norm")
    ax.set_title("m-Convergence (b = +0.01)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print("wrote %s" % os.path.relpath(PLOT_PATH, REPO))


def main():
    parser = argparse.ArgumentParser(description="Validate pd_heat_kt_slab vs Kirchhoff reference.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from existing JSON report.")
    args = parser.parse_args()

    if args.plot_only:
        with open(REPORT_PATH) as f:
            report = json.load(f)
        render_plot(report)
        return

    os.makedirs(OUTDIR, exist_ok=True)
    ref_mod = load_reference()
    ref_mod.selftest(verbose=False)
    print("reference.py selftest: PASS")

    build()

    failures = []

    def check(ok, label, detail):
        print("  %-5s %-28s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    def check_common(c):
        lbl = c["label"]
        dt_r = max(c["dt_init"]["ratio"], c["dt_final"]["ratio"])
        check(
            dt_r < MAX_DT_RATIO,
            f"{lbl}/stability",
            f"max(dt/dt_max) = {dt_r:.4f} (init={c['dt_init']['ratio']:.4f}, final={c['dt_final']['ratio']:.4f}, band < {MAX_DT_RATIO:.2f})",
        )
        check(
            c["final_resid_rel"] <= TOL_RESID_REL,
            f"{lbl}/steady_state",
            f"resid_rel = {c['final_resid_rel']:.3e} (band <= {TOL_RESID_REL:.0e})",
        )
        check(
            c["flux_balance_rel"] <= TOL_FLUX_BALANCE,
            f"{lbl}/flux_balance",
            f"cross-plane spread = {c['flux_balance_rel']:.3e} (band <= {TOL_FLUX_BALANCE:.0e})",
        )

    # 1. Conductivity regimes at N = 80, m = 3
    print("\n=== Conductivity Regimes (N=80, m=3, delta/L=0.0375) ===")
    regimes = {}
    for key, b_val in [("b_pos", B_POS), ("b_zero", B_ZERO), ("b_neg", B_NEG)]:
        c = run_case(key, n_cells=80, m_horizon=3, b_coeff=b_val, ref_mod=ref_mod)
        regimes[key] = c
        check_common(c)
        check(
            c["t_rel_l2"] <= TOL_T_L2_N80,
            f"{key}/temp_l2",
            f"rel L2 = {c['t_rel_l2']:.4e}, Linf = {c['t_rel_linf']:.4e} (L2 band <= {TOL_T_L2_N80:.2e})",
        )
        check(
            c["flux_rel_err"] <= TOL_Q_REL_N80,
            f"{key}/flux_err",
            f"q_pd = {c['q_mid']:.6f} vs q_exact = {c['q_exact']:.6f} (rel err = {c['flux_rel_err']:.4e}, band <= {TOL_Q_REL_N80:.2e})",
        )

    # Nonlinear midpoint bow checks
    for key in ("b_pos", "b_neg"):
        c = regimes[key]
        bow_rel = abs(c["bow_pd"] - c["bow_ref"]) / abs(c["bow_ref"])
        sep_from_linear = abs(c["bow_pd"]) / (abs(c["bow_ref"]) * TOL_BOW_REL)
        check(
            bow_rel <= TOL_BOW_REL and sep_from_linear >= 5.0,
            f"{key}/nonlinear_bow",
            f"midpoint bow = {c['bow_pd']:+.4f} K vs exact {c['bow_ref']:+.4f} K (rel err = {bow_rel:.4e}, band <= {TOL_BOW_REL:.2e}, {sep_from_linear:.1f}x band from linear)",
        )
    check(
        regimes["b_pos"]["bow_pd"] > 0.0 and regimes["b_neg"]["bow_pd"] < 0.0,
        "regimes/bow_sign_flip",
        f"b_pos bow = {regimes['b_pos']['bow_pd']:+.4f} K > 0, b_neg bow = {regimes['b_neg']['bow_pd']:+.4f} K < 0",
    )

    # 2. delta-convergence ladder (b = +0.01, fixed m = 3)
    print("\n=== delta-Convergence Ladder (b=+0.01, m=3) ===")
    delta_rungs = []
    for n_cells in (20, 40, 80, 160):
        if n_cells == 80:
            c = regimes["b_pos"]
        else:
            c = run_case(f"delta_n{n_cells}", n_cells=n_cells, m_horizon=3, b_coeff=B_POS, ref_mod=ref_mod)
            check_common(c)
        delta_rungs.append(c)

    fine = delta_rungs[-1]
    check(
        fine["t_rel_l2"] <= TOL_T_L2_FINE,
        "delta_n160/temp_l2",
        f"rel L2 = {fine['t_rel_l2']:.4e} (band <= {TOL_T_L2_FINE:.2e})",
    )
    check(
        fine["t_rel_linf"] <= TOL_T_LINF_FINE,
        "delta_n160/temp_linf",
        f"rel Linf = {fine['t_rel_linf']:.4e} (band <= {TOL_T_LINF_FINE:.2e})",
    )
    check(
        fine["flux_rel_err"] <= TOL_Q_REL_FINE,
        "delta_n160/flux_err",
        f"q_pd = {fine['q_mid']:.6f} vs q_exact = {fine['q_exact']:.6f} (rel err = {fine['flux_rel_err']:.4e}, band <= {TOL_Q_REL_FINE:.2e})",
    )

    deltas = [c["meta"]["delta"] for c in delta_rungs]
    t_l2_vals = [c["t_rel_l2"] for c in delta_rungs]
    q_err_vals = [c["flux_rel_err"] for c in delta_rungs]
    t_monotone = all(t_l2_vals[i + 1] < t_l2_vals[i] for i in range(len(t_l2_vals) - 1))
    q_monotone = all(q_err_vals[i + 1] < q_err_vals[i] for i in range(len(q_err_vals) - 1))
    t_l2_rate = fit_loglog_slope(deltas, t_l2_vals)
    flux_rate = fit_loglog_slope(deltas, q_err_vals)
    check(
        t_monotone and RATE_MIN <= t_l2_rate <= RATE_MAX,
        "delta_ladder/t_l2_rate",
        f"monotone={t_monotone}, rate = {t_l2_rate:.3f} (band [{RATE_MIN}, {RATE_MAX}]), L2 = {[round(v, 5) for v in t_l2_vals]}",
    )
    check(
        q_monotone and RATE_MIN <= flux_rate <= RATE_MAX,
        "delta_ladder/flux_rate",
        f"monotone={q_monotone}, rate = {flux_rate:.3f} (band [{RATE_MIN}, {RATE_MAX}]), q_err = {[round(v, 5) for v in q_err_vals]}",
    )

    # 3. m-convergence ladder (b = +0.01, fixed delta/L = 0.10)
    print("\n=== m-Convergence Ladder (b=+0.01, fixed delta/L=0.10) ===")
    m_rungs = []
    for m_val in (2, 3, 4, 6):
        n_cells = 10 * m_val
        c = run_case(f"m_{m_val}", n_cells=n_cells, m_horizon=m_val, b_coeff=B_POS, ref_mod=ref_mod)
        check_common(c)
        m_rungs.append(c)

    # Evaluate successive differences on common sample points in (0, L)
    sample_xs = [L_SLAB * (k + 0.5) / 20.0 for k in range(20)]
    dT = abs(T_B - T_A)
    successive_diffs = []
    for i in range(len(m_rungs) - 1):
        c0 = m_rungs[i]
        c1 = m_rungs[i + 1]
        diffs = [
            interp_profile(c1["xs"], c1["T_pd"], x) - interp_profile(c0["xs"], c0["T_pd"], x)
            for x in sample_xs
        ]
        sd_l2 = math.sqrt(sum(d * d for d in diffs) / len(diffs)) / dT
        successive_diffs.append(
            {
                "m_coarse": c0["meta"]["m"],
                "m_fine": c1["meta"]["m"],
                "rel_l2": sd_l2,
            }
        )
    sd_vals = [d["rel_l2"] for d in successive_diffs]
    sd_monotone = all(sd_vals[i + 1] < sd_vals[i] for i in range(len(sd_vals) - 1))
    m_classical_bounded = all(c["t_rel_l2"] <= 2.0 * m_rungs[0]["t_rel_l2"] for c in m_rungs)
    check(
        sd_monotone,
        "m_ladder/self_convergence",
        f"monotone={sd_monotone}, successive rel L2 = {[round(v, 6) for v in sd_vals]}",
    )
    check(
        m_classical_bounded,
        "m_ladder/nonlocal_plateau",
        f"classical rel L2 across m={ [c['meta']['m'] for c in m_rungs] } = {[round(c['t_rel_l2'], 5) for c in m_rungs]}",
    )

    report = {
        "host": host_label(),
        "arch": platform.machine(),
        "system": platform.system(),
        "parameters": {
            "L": L_SLAB,
            "T_a": T_A,
            "T_b": T_B,
            "k0": K0,
            "rho_c": RHO_C,
            "b_pos": B_POS,
            "b_zero": B_ZERO,
            "b_neg": B_NEG,
        },
        "bands": {
            "max_dt_ratio": MAX_DT_RATIO,
            "resid_rel": TOL_RESID_REL,
            "flux_balance_rel": TOL_FLUX_BALANCE,
            "t_l2_n80": TOL_T_L2_N80,
            "q_rel_n80": TOL_Q_REL_N80,
            "bow_rel": TOL_BOW_REL,
            "t_l2_fine": TOL_T_L2_FINE,
            "t_linf_fine": TOL_T_LINF_FINE,
            "q_rel_fine": TOL_Q_REL_FINE,
            "delta_rate_range": [RATE_MIN, RATE_MAX],
        },
        "regimes": regimes,
        "delta_ladder": {
            "rungs": delta_rungs,
            "t_l2_rate": t_l2_rate,
            "flux_rate": flux_rate,
        },
        "m_ladder": {
            "rungs": m_rungs,
            "successive_diffs": successive_diffs,
        },
        "failures": failures,
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(REPORT_PATH, REPO))

    render_plot(report)

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for item in failures:
            print("  - %s" % item)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
