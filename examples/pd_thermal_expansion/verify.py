#!/usr/bin/env python3
"""Validation gate for thermoelastic thermal expansion (bond-based and
ordinary state-based / LPS force paths).

Verifies `soil_peri_thermal::coupling` wired through `PeriBondThermoMechPlugin`
(bond-based) and `PeriThermoMechPlugin` (ordinary state-based / LPS)
against the classical linear thermoelastic analytic reference solutions in
`examples/pd_thermal_expansion/reference.py`.

CASES AND PRE-STATED PASS BANDS (stated before running; never relaxed):

  0. REFERENCE SELFTEST.
     `reference.py::selftest(tol=1e-8)` must pass before any comparison.

  A. FREE 3D BLOCK (uniform dT = 50 K, all 6 faces traction-free).
     Models: bond (nu=0.25), state (nu=0.25, nu=0.30).
     Analytic: u_i = alpha * dT * (x_i - x0_i), eps_ii = alpha * dT, sigma = 0.
     Because e_mech = 0 on every bond (including surface bonds), the classical
     solution is an exact discrete equilibrium; errors are pure quickmin
     relaxation residuals.
     Bands:
       - u_l2_rel <= 1e-4, u_linf_rel <= 5e-4
       - |eps_aa - alpha*dT| / (alpha*dT) <= 1e-4 (a = x, y, z)
       - max_int_stress / (E * alpha * dT) <= 1e-4
       - resid_rel <= 1e-4

  B. CLAMPED BAR (uniform dT = 50 K, u_x = 0 in end collars, lateral faces free).
     Models: bond (nu=0.25), state (nu=0.10, nu=0.25, nu=0.30).
     Analytic: sigma_xx = -E * alpha * dT, eps_yy = eps_zz = (1 + nu) * alpha * dT,
     sigma_yy = sigma_zz = 0.
     Bands (m = delta/dx = 3.015, 30 x 12 x 12 bar):
       - state: |sig_xx_int - sig_ref| / |sig_ref| <= 5e-2,
                sig_xx_collar < 0 and |sig_xx_left - sig_xx_right| / |sig_xx_collar| <= 1e-2
                (raw collar reaction vs continuum is reported honestly to expose
                the O(delta/W) lateral surface-correction over-stiffening),
                |eps_lat - eps_lat_ref| / eps_lat_ref <= 3e-2,
                max(|sig_yy_int|, |sig_zz_int|) / |sig_ref| <= 2e-2.
       - bond:  sig_xx_int < 0, sig_xx_collar < 0,
                |sig_xx_left - sig_xx_right| / |sig_xx_collar| <= 1e-2,
                |eps_lat - eps_lat_ref| / eps_lat_ref <= 3e-2,
                |sig_xx_int - sig_bb_disc| / |sig_bb_disc| <= 5e-2
                (where sig_bb_disc is the exact discrete-lattice bond-based
                uniaxial stress at m = 3.015; classical offset reported honestly).

  C. FIXED-FREE BAR WITH LINEAR TEMPERATURE GRADIENT dT(x) = dT0 + g * x.
     Models: bond (nu=0.25), state (nu=0.30).
     Analytic (centerline): u_x(x) = alpha * (dT0 * x + 0.5 * g * x^2),
     eps_xx(x) = alpha * (dT0 + g * x), sigma_xx = 0.
     Bands:
       - u_l2_rel <= 2e-2, |tip_u - tip_u_ref| / |tip_u_ref| <= 2e-2
       - |eps_xx_mid - eps_xx_mid_ref| / eps_xx_mid_ref <= 2e-2
       - |sig_xx_mid| / (E * alpha * dT_mid) <= 2e-2

  D. FULLY CONSTRAINED 3D BLOCK (uniform dT = 50 K, u = 0 everywhere).
     Models: bond (nu=0.25), state (nu=0.0, 0.25, 0.30, 0.35).
     Analytic: sigma_xx = sigma_yy = sigma_zz = -E * alpha * dT / (1 - 2*nu),
     shear = 0; at nu = 0 reduces to fixed-bar stress -E * alpha * dT.
     Bands:
       - state (discrete weighted volume):
         |sig_aa - sigma_h| / |sigma_h| <= 1e-10 (exact algebraically!),
         max(|shear|) / |sigma_h| <= 1e-12,
         max_int_f_rel <= 1e-10,
         nu=0 reduction to fixed_bar_uniform_dt <= 1e-10 rel.
       - bond (nu=0.25):
         isotropy |sig_aa - sig_xx| / |sig_xx| <= 1e-12,
         max(|shear|) / |sigma_h| <= 1e-12,
         max_int_f_rel <= 1e-10,
         |sig_xx - sig_bb_3d_disc| / |sig_bb_3d_disc| <= 1e-10
         (classical quadrature offset at m = 3 reported honestly).

Run from the repository root:
  $BENCH_PYTHON examples/pd_thermal_expansion/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXAMPLE = "pd_thermal_expansion"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

sys.path.insert(0, HERE)
import reference  # noqa: E402

# --- Material & discretization constants (matching config.toml) -------------
E_IN = 2.0e11
ALPHA = 1.0e-5
DT_UNIFORM = 50.0
DT0_GRAD = 20.0
G_GRAD = 1500.0
DX = 0.001
DELTA = 0.003015

# --- Pre-stated pass bands --------------------------------------------------
TOL_FREE_U_L2 = 1.0e-4
TOL_FREE_U_LINF = 5.0e-4
TOL_FREE_EPS = 1.0e-4
TOL_FREE_STRESS = 1.0e-4
TOL_FREE_RESID = 1.0e-4

TOL_CLAMP_STATE_STRESS = 5.0e-2
TOL_CLAMP_COLLAR_BAL = 1.0e-2
TOL_CLAMP_LAT_STRAIN = 3.0e-2
TOL_CLAMP_LAT_STRESS = 2.0e-2
TOL_CLAMP_BOND_DISC_STRESS = 5.0e-2

TOL_GRAD_U_L2 = 2.0e-2
TOL_GRAD_TIP = 2.0e-2
TOL_GRAD_EPS = 2.0e-2
TOL_GRAD_STRESS = 2.0e-2

TOL_C3D_STATE_STRESS = 1.0e-10
TOL_C3D_SHEAR = 1.0e-12
TOL_C3D_FORCE = 1.0e-10
TOL_C3D_BOND_DISC = 1.0e-10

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


def run_cmd(cmd, env=None, timeout=1800):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, env=e, timeout=timeout
    )


def build():
    print(f"building {EXAMPLE} (release, --no-default-features --features precision-double)...")
    r = run_cmd(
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


def bond_based_discrete_sum_ratio(dx, delta):
    """Ratio of discrete cubic-lattice sum sum_{j in H} r_0 V_j to continuum pi * delta^4.

    Bond-based PD uses c = 18 K_bb / (pi delta^4), so under a uniform strain
    the discrete interior virial stress scales by this exact quadrature ratio.
    """
    n = int(math.ceil(delta / dx)) + 1
    vol = dx ** 3
    s = 0.0
    for ix in range(-n, n + 1):
        for iy in range(-n, n + 1):
            for iz in range(-n, n + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                r = dx * math.sqrt(ix * ix + iy * iy + iz * iz)
                if r <= delta:
                    s += r * vol
    return s / (math.pi * (delta ** 4))


def bond_based_discrete_clamped_bar(E, alpha, dT, dx, delta):
    """Exact discrete cubic-lattice bond-based clamped-bar solution (uniaxial stress).

    Computes C11, C12, and H11 from the discrete horizon sum on an infinite
    cubic lattice and solves sig_yy = sig_zz = 0 for eps_lat and sig_xx.
    """
    k_bb = 2.0 * E / 3.0
    c = 18.0 * k_bb / (math.pi * (delta ** 4))
    n = int(math.ceil(delta / dx)) + 1
    vol = dx ** 3
    c11 = 0.0
    c12 = 0.0
    h11 = 0.0
    for ix in range(-n, n + 1):
        for iy in range(-n, n + 1):
            for iz in range(-n, n + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                x, y, z = ix * dx, iy * dx, iz * dx
                r = math.sqrt(x * x + y * y + z * z)
                if r <= delta:
                    c11 += 0.5 * c * (x ** 4) / (r ** 3) * vol
                    c12 += 0.5 * c * (x * x * y * y) / (r ** 3) * vol
                    h11 += 0.5 * c * (x * x) / r * vol
    eps_lat = h11 * alpha * dT / (c11 + c12)
    sig_xx = 2.0 * c12 * eps_lat - h11 * alpha * dT
    return sig_xx, eps_lat


def write_config(
    path,
    *,
    case,
    nu,
    box_max,
    steps,
    dt,
    dt_uniform=DT_UNIFORM,
    dt_grad=0.0,
    collar=0.003015,
    report_every=1000,
    dx=DX,
    delta=DELTA,
):
    with open(BASE_CONFIG) as f:
        text = f.read()

    pad = 0.002
    text = re.sub(r"(?m)^x_high\s*=.*$", f"x_high = {box_max[0] + pad:.6f}", text)
    text = re.sub(r"(?m)^y_high\s*=.*$", f"y_high = {box_max[1] + pad:.6f}", text)
    text = re.sub(r"(?m)^z_high\s*=.*$", f"z_high = {box_max[2] + pad:.6f}", text)
    text = re.sub(r"(?m)^horizon\s*=.*$", f"horizon = {delta:.6f}", text)
    text = re.sub(r"(?m)^poisson_ratio\s*=.*$", f"poisson_ratio = {nu:.6f}", text)
    text = re.sub(
        r"(?m)^max\s*=\s*\[.*\]",
        f"max = [{box_max[0]:.6f}, {box_max[1]:.6f}, {box_max[2]:.6f}]",
        text,
    )
    text = re.sub(r"(?m)^spacing\s*=.*$", f"spacing = {dx:.6f}", text)
    text = re.sub(r'(?m)^case\s*=.*$', f'case = "{case}"', text)
    text = re.sub(r"(?m)^dt_uniform\s*=.*$", f"dt_uniform = {dt_uniform:.17g}", text)
    text = re.sub(r"(?m)^dt_grad\s*=.*$", f"dt_grad = {dt_grad:.17g}", text)
    text = re.sub(r"(?m)^collar\s*=.*$", f"collar = {collar:.6f}", text)
    text = re.sub(r"(?m)^report_every\s*=.*$", f"report_every = {report_every}", text)
    text = re.sub(r"(?m)^steps\s*=.*$", f"steps = {steps}", text)
    text = re.sub(r"(?m)^dt\s*=.*$", f"dt = {dt:.17g}", text)
    text = re.sub(r"(?m)^thermo\s*=.*$", f"thermo = {max(steps, 1)}", text)

    with open(path, "w") as f:
        f.write(text)


def parse_output(stdout):
    data = {}
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag in ("RESULT", "FREE_BLOCK", "CLAMPED_BAR", "LINEAR_GRADIENT_BAR", "CONSTRAINED_3D"):
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        data[k] = float(v)
                    except ValueError:
                        data[k] = v
    return data


def run_case(model, cfg_path, label):
    r = run_cmd(CARGO + [os.path.relpath(cfg_path, REPO)], env={"PERI_MODEL": model})
    log_path = os.path.join(OUTDIR, f"run_{label}.log")
    with open(log_path, "w") as f:
        f.write(r.stdout)
        if r.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(r.stderr)
    if r.returncode != 0 or "THERMAL_EXPANSION_DONE" not in r.stdout:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit(f"RUN FAILED ({label})")
    return parse_output(r.stdout)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []
    report = {
        "host": host_label(),
        "machine": os.uname().machine,
        "cases": {},
    }

    def check(ok, label, detail):
        print(f"  {'PASS' if ok else 'FAIL':5s} {label:28s} {detail}")
        if not ok:
            failures.append(f"{label}: {detail}")

    # ---- 0: Analytic reference self-test -----------------------------------
    print("\n=== 0: Analytic reference.py self-test ===")
    ok_ref = reference.selftest(tol=1.0e-8)
    check(ok_ref, "0/reference_selftest", "reference.py selftest passed at tol=1e-8")

    build()

    bb_quad_ratio = bond_based_discrete_sum_ratio(DX, DELTA)
    print(f"\nBond-based discrete lattice quadrature ratio at m={DELTA/DX:.1f}: {bb_quad_ratio:.6f}")
    report["bb_quadrature_ratio_m3"] = bb_quad_ratio

    # ---- A: Free 3D block --------------------------------------------------
    print("\n=== A: Free 3D block under uniform dT = 50 K ===")
    ref_free = reference.free_block_uniform_dt((0.010, 0.010, 0.010), (0.005, 0.005, 0.005), ALPHA, DT_UNIFORM)
    eps_ref = ref_free["strain_voigt"][0]
    sig_scale = E_IN * ALPHA * DT_UNIFORM

    for model, nu in [("bond", 0.25), ("state", 0.25), ("state", 0.30)]:
        label = f"A_free_block_{model}_nu{nu:.2f}"
        cfg = os.path.join(OUTDIR, f"config_{label}.toml")
        write_config(
            cfg,
            case="free_block",
            nu=nu,
            box_max=(0.010, 0.010, 0.010),
            steps=4000,
            dt=2.5e-8,
            report_every=2000,
        )
        d = run_case(model, cfg, label)
        report["cases"][label] = d
        assert d["n_int"] > 0, f"{label}: n_int must be > 0"
        err_eps = max(
            abs(d["eps_xx"] - eps_ref) / eps_ref,
            abs(d["eps_yy"] - eps_ref) / eps_ref,
            abs(d["eps_zz"] - eps_ref) / eps_ref,
        )
        sig_rel = d["max_int_stress"] / sig_scale
        check(
            d["u_l2_rel"] <= TOL_FREE_U_L2 and d["u_linf_rel"] <= TOL_FREE_U_LINF,
            f"{label}/disp",
            f"u_l2_rel={d['u_l2_rel']:.3e} (<= {TOL_FREE_U_L2:.0e}), u_linf_rel={d['u_linf_rel']:.3e} (<= {TOL_FREE_U_LINF:.0e})",
        )
        check(
            err_eps <= TOL_FREE_EPS,
            f"{label}/strain",
            f"max |eps_aa - alpha*dT|/(alpha*dT) = {err_eps:.3e} (<= {TOL_FREE_EPS:.0e})",
        )
        check(
            sig_rel <= TOL_FREE_STRESS,
            f"{label}/stress",
            f"max_int_stress/(E*alpha*dT) = {sig_rel:.3e} (<= {TOL_FREE_STRESS:.0e})",
        )
        check(
            d["resid_rel"] <= TOL_FREE_RESID,
            f"{label}/resid",
            f"resid_rel={d['resid_rel']:.3e} (<= {TOL_FREE_RESID:.0e})",
        )

    # ---- B: Clamped bar under uniform dT = 50 K ----------------------------
    print("\n=== B: Clamped bar under uniform dT = 50 K ===")
    sig_bb_bar_disc, eps_lat_bb_disc = bond_based_discrete_clamped_bar(
        E_IN, ALPHA, DT_UNIFORM, DX, DELTA
    )
    report["bb_clamped_bar_discrete_m3"] = {
        "sig_xx": sig_bb_bar_disc,
        "eps_lat": eps_lat_bb_disc,
    }
    for model, nu in [("bond", 0.25), ("state", 0.10), ("state", 0.25), ("state", 0.30)]:
        label = f"B_clamped_bar_{model}_nu{nu:.2f}"
        cfg = os.path.join(OUTDIR, f"config_{label}.toml")
        write_config(
            cfg,
            case="clamped_bar",
            nu=nu,
            box_max=(0.030, 0.012, 0.012),
            steps=5000,
            dt=2.5e-8,
            collar=0.00603,
            report_every=2500,
        )
        d = run_case(model, cfg, label)
        report["cases"][label] = d
        ref_bar = reference.fixed_bar_uniform_dt(E_IN, ALPHA, DT_UNIFORM, x=0.015, L=0.030, nu=nu)
        sig_ref = ref_bar["sigma_xx"]
        eps_lat_ref = ref_bar["eps_lateral"]

        err_lat = abs(d["eps_lat"] - eps_lat_ref) / eps_lat_ref
        lat_sig_rel = max(abs(d["sig_yy_int"]), abs(d["sig_zz_int"])) / abs(sig_ref)
        collar_bal = abs(d["sig_xx_left"] - d["sig_xx_right"]) / max(abs(d["sig_xx_collar"]), 1.0)
        assert d["n_int"] > 0, f"{label}: n_int must be > 0"

        if model == "state":
            err_sig_int = abs(d["sig_xx_int"] - sig_ref) / abs(sig_ref)
            err_sig_col = abs(d["sig_xx_collar"] - sig_ref) / abs(sig_ref)
            check(
                d["sig_xx_int"] < 0.0 and err_sig_int <= TOL_CLAMP_STATE_STRESS,
                f"{label}/sig_int",
                f"sig_xx_int={d['sig_xx_int']:.4e} vs ref={sig_ref:.4e} (rel={err_sig_int:.3e}, <= {TOL_CLAMP_STATE_STRESS:.0e}; raw collar={d['sig_xx_collar']:.4e}, rel={err_sig_col:.3e})",
            )
            check(
                d["sig_xx_collar"] < 0.0 and collar_bal <= TOL_CLAMP_COLLAR_BAL,
                f"{label}/collar_bal",
                f"sig_xx_collar={d['sig_xx_collar']:.4e} (< 0), |L-R|/|avg|={collar_bal:.3e} (<= {TOL_CLAMP_COLLAR_BAL:.0e})",
            )
            check(
                lat_sig_rel <= TOL_CLAMP_LAT_STRESS,
                f"{label}/lat_stress",
                f"max(|sig_yy|,|sig_zz|)/|sig_ref| = {lat_sig_rel:.3e} (<= {TOL_CLAMP_LAT_STRESS:.0e})",
            )
        else:
            err_sig_disc = abs(d["sig_xx_int"] - sig_bb_bar_disc) / abs(sig_bb_bar_disc)
            err_sig_cont = abs(d["sig_xx_int"] - sig_ref) / abs(sig_ref)
            check(
                d["sig_xx_int"] < 0.0 and d["sig_xx_collar"] < 0.0 and err_sig_disc <= TOL_CLAMP_BOND_DISC_STRESS,
                f"{label}/sig_int_disc",
                f"sig_xx_int={d['sig_xx_int']:.4e} vs disc_ref={sig_bb_bar_disc:.4e} (rel={err_sig_disc:.3e}, <= {TOL_CLAMP_BOND_DISC_STRESS:.0e}; vs cont={err_sig_cont:.3e}; raw collar={d['sig_xx_collar']:.4e})",
            )
            check(
                d["sig_xx_collar"] < 0.0 and collar_bal <= TOL_CLAMP_COLLAR_BAL,
                f"{label}/collar_bal",
                f"sig_xx_collar={d['sig_xx_collar']:.4e} (< 0), |L-R|/|avg|={collar_bal:.3e} (<= {TOL_CLAMP_COLLAR_BAL:.0e})",
            )

        check(
            err_lat <= TOL_CLAMP_LAT_STRAIN,
            f"{label}/eps_lat",
            f"eps_lat={d['eps_lat']:.6e} vs ref={eps_lat_ref:.6e} (rel={err_lat:.3e}, <= {TOL_CLAMP_LAT_STRAIN:.0e})",
        )

    # ---- C: Fixed-free bar with linear temperature gradient ----------------
    print("\n=== C: Fixed-free bar with linear temperature gradient dT(x) = dT0 + g*x ===")
    L_grad = 0.028
    ref_mid = reference.fixed_free_bar_linear_dt(ALPHA, DT0_GRAD, G_GRAD, 0.5 * L_grad)
    eps_mid_ref = ref_mid["eps_xx"]
    sig_mid_scale = E_IN * ALPHA * ref_mid["dT"]

    for model, nu in [("bond", 0.25), ("state", 0.30)]:
        label = f"C_linear_grad_{model}_nu{nu:.2f}"
        cfg = os.path.join(OUTDIR, f"config_{label}.toml")
        write_config(
            cfg,
            case="linear_gradient_bar",
            nu=nu,
            box_max=(L_grad, 0.010, 0.010),
            steps=10000,
            dt=2.5e-8,
            dt_uniform=DT0_GRAD,
            dt_grad=G_GRAD,
            collar=0.003015,
            report_every=5000,
        )
        d = run_case(model, cfg, label)
        report["cases"][label] = d
        assert d["n_sig"] > 0, f"{label}: n_sig must be > 0"
        ref_tip = reference.fixed_free_bar_linear_dt(ALPHA, DT0_GRAD, G_GRAD, d["tip_x"])
        tip_err = abs(d["tip_u"] - ref_tip["u"]) / abs(ref_tip["u"])
        eps_err = abs(d["eps_xx_mid"] - eps_mid_ref) / abs(eps_mid_ref)
        sig_rel = abs(d["sig_xx_mid"]) / sig_mid_scale

        check(
            d["u_l2_rel"] <= TOL_GRAD_U_L2,
            f"{label}/u_l2",
            f"u_l2_rel={d['u_l2_rel']:.3e} (<= {TOL_GRAD_U_L2:.0e})",
        )
        check(
            tip_err <= TOL_GRAD_TIP,
            f"{label}/tip_u",
            f"tip_u={d['tip_u']:.6e} vs ref={ref_tip['u']:.6e} (rel={tip_err:.3e}, <= {TOL_GRAD_TIP:.0e})",
        )
        check(
            eps_err <= TOL_GRAD_EPS,
            f"{label}/eps_mid",
            f"eps_xx_mid={d['eps_xx_mid']:.6e} vs ref={eps_mid_ref:.6e} (rel={eps_err:.3e}, <= {TOL_GRAD_EPS:.0e})",
        )
        check(
            sig_rel <= TOL_GRAD_STRESS,
            f"{label}/sig_mid",
            f"|sig_xx_mid|/(E*alpha*dT_mid) = {sig_rel:.3e} (<= {TOL_GRAD_STRESS:.0e})",
        )

    # ---- D: Fully constrained 3D block -------------------------------------
    print("\n=== D: Fully constrained 3D block under uniform dT = 50 K ===")
    for model, nu in [("bond", 0.25), ("state", 0.00), ("state", 0.25), ("state", 0.30), ("state", 0.35)]:
        label = f"D_constrained_3d_{model}_nu{nu:.2f}"
        cfg = os.path.join(OUTDIR, f"config_{label}.toml")
        write_config(
            cfg,
            case="constrained_3d",
            nu=nu,
            box_max=(0.016, 0.016, 0.016),
            steps=2,
            dt=2.5e-8,
            collar=0.003015,
            report_every=2,
        )
        d = run_case(model, cfg, label)
        report["cases"][label] = d
        assert d["n_int"] > 0, f"{label}: n_int must be > 0"
        ref_c3d = reference.constrained_3d_uniform_dt(E_IN, nu, ALPHA, DT_UNIFORM)
        sig_h = ref_c3d["hydrostatic_stress"]
        shear_rel = max(abs(d["sig_yz"]), abs(d["sig_xz"]), abs(d["sig_xy"])) / abs(sig_h)

        if model == "state":
            err_norm = max(
                abs(d["sig_xx"] - sig_h) / abs(sig_h),
                abs(d["sig_yy"] - sig_h) / abs(sig_h),
                abs(d["sig_zz"] - sig_h) / abs(sig_h),
            )
            check(
                err_norm <= TOL_C3D_STATE_STRESS,
                f"{label}/hydrostatic",
                f"sig_xx={d['sig_xx']:.6e} vs ref={sig_h:.6e} (max rel={err_norm:.3e}, <= {TOL_C3D_STATE_STRESS:.0e})",
            )
            if nu == 0.0:
                bar_sig = reference.fixed_bar_uniform_dt(E_IN, ALPHA, DT_UNIFORM)["sigma_xx"]
                err_nu0 = abs(d["sig_xx"] - bar_sig) / abs(bar_sig)
                check(
                    err_nu0 <= TOL_C3D_STATE_STRESS,
                    f"{label}/nu0_eq_bar",
                    f"nu=0 3D stress {d['sig_xx']:.6e} vs bar {bar_sig:.6e} (rel={err_nu0:.3e})",
                )
        else:
            sig_bb_disc = sig_h * bb_quad_ratio
            err_disc = max(
                abs(d["sig_xx"] - sig_bb_disc) / abs(sig_bb_disc),
                abs(d["sig_yy"] - sig_bb_disc) / abs(sig_bb_disc),
                abs(d["sig_zz"] - sig_bb_disc) / abs(sig_bb_disc),
            )
            iso_err = max(
                abs(d["sig_yy"] - d["sig_xx"]) / abs(d["sig_xx"]),
                abs(d["sig_zz"] - d["sig_xx"]) / abs(d["sig_xx"]),
            )
            cont_err = abs(d["sig_xx"] - sig_h) / abs(sig_h)
            check(
                err_disc <= TOL_C3D_BOND_DISC and iso_err <= TOL_C3D_SHEAR,
                f"{label}/hydrostatic_disc",
                f"sig_xx={d['sig_xx']:.6e} vs disc_ref={sig_bb_disc:.6e} (rel={err_disc:.3e}, <= {TOL_C3D_BOND_DISC:.0e}; vs cont={cont_err:.3e})",
            )

        check(
            shear_rel <= TOL_C3D_SHEAR,
            f"{label}/shear",
            f"max|shear|/|sig_h| = {shear_rel:.3e} (<= {TOL_C3D_SHEAR:.0e})",
        )
        check(
            d["max_int_f_rel"] <= TOL_C3D_FORCE,
            f"{label}/int_force",
            f"max_int_f_rel = {d['max_int_f_rel']:.3e} (<= {TOL_C3D_FORCE:.0e})",
        )

    report["failures"] = failures
    report_path = os.path.join(OUTDIR, "thermal_expansion_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {os.path.relpath(report_path, REPO)}")

    if failures:
        print(f"\n{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print(f"  - {item}")
        sys.exit(1)

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
