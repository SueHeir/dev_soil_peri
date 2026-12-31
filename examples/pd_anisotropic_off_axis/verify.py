#!/usr/bin/env python3
"""Validation gate for off-axis uniaxial tension of an anisotropic lamina.

Exercises `AnisoBondBasedDefaultPlugins` (`soil_peri_aniso` directional bond forces
with `partial_volume = "linear"` and `surface_correction = "energy"`,
integrated via velocity-Verlet with quenched-dynamics relaxation) on a
free-standing 3D lamina strip with traction-free lateral faces and `u_x`-only
nonlocal end collars across off-axis fiber orientations
`theta in {0, 15, 30, 45, 60, 75, 90}` deg, plus an isotropic control and
uncorrected (`surface_correction = "none"`) collar-reaction baselines.

Compares against `examples/pd_anisotropic_lamina/reference.py` (classical
orthotropic lamina off-axis modulus `E_x(theta)`, transformed stiffness
`Qbar(theta)`, 3D transversely isotropic stiffness, and central-force
Cauchy-relation checks) and an independently coded plain-Python discrete
cubic-lattice bond sum.

Pre-stated pass bands (derived before running; never relaxed):
  A. Reference self-test & equilibrium relaxation:
     - `reference.py` selftest passes (7/7).
     - `resid_rel <= 1.0e-2` on every case (quenched-dynamics equilibrium).
     - Collar reaction balance `|R_left + R_right| / |R_left| <= 2.0e-2`.
     - Interior uniaxial-stress purity
       `max(|sigma_yy|, |sigma_zz|, |sigma_xy|) / |sigma_xx| <= 3.0e-2`.
  B. Off-axis effective modulus `E_x(theta)` (interior virial `sigma_xx / eps_xx`):
     - `|E_x_int(theta) - E_x_lat(theta)| / E_x_lat(theta) <= 3.0e-2` vs
       independent discrete-lattice prediction across all 7 angles.
     - `|E_x_int(theta) - E_x_ref_disc(theta)| / E_x_ref_disc(theta) <= 6.0e-2`
       vs `reference.off_axis_modulus` anchored to discrete 0-deg constants
       (includes 3.15% cubic-lattice directional anisotropy at m = 4.015).
     - Normalized curve `|E_x_int(theta)/E_x_int(0) - E_x_cont(theta)/E_x_cont(0)| <= 6.0e-2`
       vs continuum `reference.off_axis_modulus`.
     - Strict monotone decrease from 0 deg to 90 deg.
     - Surface-corrected collar-reaction modulus recovery:
       `|E_x_collar(theta) - E_x_int(theta)| / E_x_int(theta) <= 5.0e-2` across
       all 7 off-axis angles, strictly reducing the collar-reaction deficit
       relative to the uncorrected (`surface_correction = "none"`) baseline at
       every angle.
  C. Extension-shear coupling `eta_xy_x(theta) = gamma_xy / eps_xx`:
     - Cardinal angles (0, 90 deg): `|eta_xy_x| <= 2.0e-2`.
     - All 7 angles: `|eta_xy_x - eta_lat| <= 3.0e-2` abs vs independent
       discrete lattice; `|eta_xy_x - eta_cont| <= 5.0e-2` abs vs classical
       `Sbar_16 / Sbar_11` from `reference.py`.
  D. Lateral contraction `nu_xy(theta) = -eps_yy / eps_xx` (unconstrained BC):
     - All 7 angles: `|nu_xy - nu_lat| <= 3.0e-2` abs vs independent discrete
       lattice; `|nu_xy - nu_cont| <= 4.0e-2` abs vs classical `-Sbar_12 / Sbar_11`.
     - Isotropic control (`law = "isotropic"`): `|nu_xy - 0.25| <= 2.0e-2` and
       `|eta_xy_x| <= 1.0e-2`.
  E. Bond-based Cauchy-relation limitation (honest quantification):
     - `soil_peri_aniso` continuum 6x6 stiffness satisfies `C12=C66, C13=C55, C23=C44`
       to `<= 1e-12` relative.
     - Standard engineering lamina (`E1=140, E2=10, nu12=0.3, G12=5` GPa from
       `reference.py`) violates the Cauchy relations (`satisfied == False`);
       the exact Cauchy residual and the resulting 45-deg off-axis discrepancy
       of a Cauchy-constrained smooth bond-based approximation are recorded.

Run from the repository root:
  python3 examples/pd_anisotropic_off_axis/verify.py
  python3 examples/pd_anisotropic_off_axis/verify.py --plot-only
Exit code 0 = ALL CHECKS PASSED.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import platform
import re
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REF_DIR = os.path.join(REPO, "examples", "pd_anisotropic_lamina")
sys.path.insert(0, REF_DIR)
import reference as ref  # noqa: E402

EXAMPLE = "pd_anisotropic_off_axis"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOT_DIR = os.path.join(HERE, "plots")
REPORT_PATH = os.path.join(OUTDIR, "off_axis_report.json")
PLOT_PATH = os.path.join(PLOT_DIR, "off_axis_tension.png")

# --- Pre-stated pass bands (never relaxed after seeing numbers) -------------
TOL_RESID_REL = 1.0e-2        # A: quenched-dynamics residual
TOL_REACT_BAL = 2.0e-2        # A: |R_left + R_right| / |R_left|
TOL_UNIAXIAL_PURITY = 3.0e-2  # A: max(|syy|, |szz|, |sxy|) / |sxx|
TOL_EX_LAT = 3.0e-2           # B: interior E_x vs independent discrete lattice
TOL_EX_REF = 6.0e-2           # B: interior E_x vs reference.off_axis_modulus
TOL_EX_NORM = 6.0e-2          # B: normalized E_x(theta)/E_x(0) vs continuum
TOL_EX_COLLAR = 5.0e-2        # B: surface-corrected collar E_x vs interior virial E_x_int
TOL_ETA_CARD = 2.0e-2         # C: |eta_xy_x| at 0 and 90 deg
TOL_ETA_LAT = 3.0e-2          # C: |eta_xy_x - eta_lat| abs
TOL_ETA_CONT = 5.0e-2         # C: |eta_xy_x - eta_cont| abs
TOL_NU_LAT = 3.0e-2           # D: |nu_xy - nu_lat| abs
TOL_NU_CONT = 4.0e-2          # D: |nu_xy - nu_cont| abs
TOL_ISO_NU = 2.0e-2           # D: isotropic control |nu_xy - 0.25|
TOL_ISO_ETA = 1.0e-2          # D: isotropic control |eta_xy_x|
TOL_CAUCHY_CONT = 1.0e-12     # E: continuum bond-based Cauchy relation

ANGLES_DEG = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
C_PAR = 4.0e20
C_PERP = 1.0e20
M_RATIO = 4.015
DX = 0.001
DELTA = M_RATIO * DX
PARTIAL_VOLUME = "linear"
SURFACE_CORRECTION = "energy"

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


def run(cmd, env=None, timeout=1800):
    full = dict(os.environ)
    if env:
        full.update(env)
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout, env=full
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


def make_config(path, aniso_block, steps=None, dt=None):
    with open(BASE_CONFIG) as f:
        text = f.read()
    text = re.sub(
        r"(?s)\[peri_aniso\].*?(?=\[lamina\])",
        aniso_block.strip() + "\n\n",
        text,
    )
    if steps is not None:
        text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % steps, text)
    if dt is not None:
        text = re.sub(r"(?m)^dt\s*=.*$", "dt = %.17g" % dt, text)
    with open(path, "w") as f:
        f.write(text)


def parse(out):
    if "OFF_AXIS_TENSION_DONE" not in out:
        sys.exit("example did not reach OFF_AXIS_TENSION_DONE")
    res = {"c_cont": [[0.0] * 6 for _ in range(6)]}
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        kv = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    kv[k] = float(v)
                except ValueError:
                    kv[k] = v
        if kind in ("CONFIG", "MESH", "ANISO", "STRAIN", "STRESS", "REACTION"):
            res[kind.lower()] = kv
        elif kind == "CCONT_ROW":
            r = int(kv["row"])
            res["c_cont"][r] = [kv["c%d" % j] for j in range(6)]
    return res


def run_case(tag, aniso_block, steps=None, dt=None):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    make_config(cfg, aniso_block, steps=steps, dt=dt)
    r = run(CARGO + [os.path.relpath(cfg, REPO)])
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % tag)
    with open(os.path.join(OUTDIR, "run_%s.log" % tag), "w") as f:
        f.write(r.stdout)
    return parse(r.stdout)


def partial_volume_fraction(r, delta, dx, scheme="linear"):
    """Match soil_peri_state::PartialVolumeScheme::fraction."""
    if scheme == "none":
        return 1.0 if r <= delta else 0.0
    if scheme == "linear":
        if dx <= 0.0:
            return 1.0 if r <= delta else 0.0
        if r <= delta - 0.5 * dx:
            return 1.0
        if r < delta + 0.5 * dx:
            return (delta + 0.5 * dx - r) / dx
        return 0.0
    raise ValueError("unknown partial_volume scheme: %r" % (scheme,))


def independent_discrete_stiffness(c_fn, delta, dx, partial_volume=PARTIAL_VOLUME):
    """Independently coded plain-Python discrete cubic-lattice stiffness sum:
        C_IJ = (1/2) * sum c(xi) * |xi| * m_I(n) * m_J(n) * (w_j * dx^3)
    """
    search_r = delta + 0.5 * dx if partial_volume == "linear" else delta
    rmax = int(math.floor(search_r / dx)) + 1
    vol = dx ** 3
    search_sq = search_r * search_r
    C = [[0.0] * 6 for _ in range(6)]
    for ix in range(-rmax, rmax + 1):
        for iy in range(-rmax, rmax + 1):
            for iz in range(-rmax, rmax + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi = (ix * dx, iy * dx, iz * dx)
                r2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]
                if r2 > search_sq:
                    continue
                r = math.sqrt(r2)
                frac = partial_volume_fraction(r, delta, dx, partial_volume)
                if frac <= 0.0:
                    continue
                n = (xi[0] / r, xi[1] / r, xi[2] / r)
                c_val = c_fn(xi)
                m = [
                    n[0] * n[0],
                    n[1] * n[1],
                    n[2] * n[2],
                    n[1] * n[2],
                    n[0] * n[2],
                    n[0] * n[1],
                ]
                w = 0.5 * c_val * r * (frac * vol)
                for i in range(6):
                    for j in range(6):
                        C[i][j] += w * m[i] * m[j]
    return C


def smooth_law_fn(c_par, c_perp, d):
    dn = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    dh = (d[0] / dn, d[1] / dn, d[2] / dn)

    def fn(xi):
        r = math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2])
        ct = abs(xi[0] * dh[0] + xi[1] * dh[1] + xi[2] * dh[2]) / r
        c2 = ct * ct
        return c_par * c2 + c_perp * (1.0 - c2)

    return fn


def continuum_smooth_ti_constants(c_par, c_perp, delta):
    """Closed-form 3D transversely isotropic stiffness for smooth law with d = z."""
    f = math.pi * (delta ** 4)
    c11 = f * (6.0 * c_perp + c_par) / 70.0
    c12 = f * (6.0 * c_perp + c_par) / 210.0
    c33 = f * (2.0 * c_perp + 5.0 * c_par) / 70.0
    c13 = f * (4.0 * c_perp + 3.0 * c_par) / 210.0
    C = [
        [c11, c12, c13, 0.0, 0.0, 0.0],
        [c12, c11, c13, 0.0, 0.0, 0.0],
        [c13, c13, c33, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c13, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c13, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, c12],
    ]
    return C, ref.ti_constants_from_stiffness(C)


def cauchy_limitation_analysis():
    """Quantify the bond-based Cauchy-relation limitation against a standard
    non-Cauchy engineering lamina (reference.py defaults: E1=140, E2=10,
    nu12=0.3, G12=5 GPa).
    """
    E1, E2, nu12, G12 = 140.0, 10.0, 0.3, 5.0
    # 3D transversely isotropic extension (Ep=E2, Ea=E1, nu_p=0.3, nu_ap=nu12, Ga=G12)
    C_eng = ref.ti_stiffness_6x6(Ep=E2, Ea=E1, nu_p=0.3, nu_ap=nu12, Ga=G12)
    cauchy_eng = ref.check_cauchy_relations(C_eng, tol=TOL_CAUCHY_CONT)

    # For the smooth bond-based law c = c_par*cos^2 + c_perp*sin^2 with c_par, c_perp > 0,
    # even in the extreme limit c_perp -> 0 (pure cos^2 law), the maximum achievable
    # anisotropy ratio Ea / Ep is bounded above! Let's compute that exact ceiling.
    _, eng_lim = continuum_smooth_ti_constants(1.0, 1.0e-12, 1.0)
    max_smooth_ratio = eng_lim["Ea"] / eng_lim["Ep"]

    # Also compare a moderate engineering lamina that *is* within Ea/Ep = 2.155
    # (same E1/E2 as our c_par/c_perp = 4 smooth law, with E1=6.5764, E2=3.0517 GPa)
    # but with independent classical shear modulus G12 = 1.0 GPa and nu12 = 0.30:
    _, eng_sm = continuum_smooth_ti_constants(C_PAR, C_PERP, DELTA)
    E1_sm = eng_sm["Ea"] / 1.0e9
    E2_sm = eng_sm["Ep"] / 1.0e9
    nu12_sm = eng_sm["nu_ap"]
    G12_sm = eng_sm["Ga"] / 1.0e9

    G12_indep = 1.0  # GPa (softer shear than Cauchy-locked G12_sm)
    nu12_indep = 0.30
    C_mod = ref.ti_stiffness_6x6(
        Ep=E2_sm, Ea=E1_sm, nu_p=0.25, nu_ap=nu12_indep, Ga=G12_indep
    )
    cauchy_mod = ref.check_cauchy_relations(C_mod, tol=TOL_CAUCHY_CONT)

    ex45_sm = ref.off_axis_modulus(E1_sm, E2_sm, nu12_sm, G12_sm, 45.0)
    ex45_indep = ref.off_axis_modulus(E1_sm, E2_sm, nu12_indep, G12_indep, 45.0)
    ex45_rel_gap = abs(ex45_sm - ex45_indep) / ex45_indep

    return {
        "engineering_lamina_GPa": {
            "E1": E1,
            "E2": E2,
            "nu12": nu12,
            "G12": G12,
            "E1_over_E2": E1 / E2,
            "cauchy_satisfied": cauchy_eng["satisfied"],
            "cauchy_max_rel_residual": cauchy_eng["max_rel_residual"],
            "C12_minus_C66": cauchy_eng["relations"]["C12_eq_C66"]["diff"],
            "C13_minus_C55": cauchy_eng["relations"]["C13_eq_C55"]["diff"],
        },
        "smooth_law_max_Ea_over_Ep_ceiling": max_smooth_ratio,
        "matched_E1_E2_comparison_GPa": {
            "E1": E1_sm,
            "E2": E2_sm,
            "smooth_cauchy_locked": {"nu12": nu12_sm, "G12": G12_sm, "Ex_45": ex45_sm},
            "non_cauchy_independent": {
                "nu12": nu12_indep,
                "G12": G12_indep,
                "Ex_45": ex45_indep,
                "cauchy_max_rel_residual": cauchy_mod["max_rel_residual"],
            },
            "ex45_rel_discrepancy": ex45_rel_gap,
        },
    }


def make_plot(report):
    """Render 3-panel validation plot from report dict."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        # Retry plotting under uv with matplotlib, just like st_bar_convergence.
        print("matplotlib not in python3; retrying plot via uv run --with matplotlib...")
        r = run(["uv", "run", "--quiet", "--with", "matplotlib", "python3", __file__, "--plot-only"])
        if r.returncode != 0:
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
            sys.exit("PLOT FAILED")
        return

    os.makedirs(PLOT_DIR, exist_ok=True)
    rows = report["off_axis"]
    thetas = [r["theta_deg"] for r in rows]
    fine_thetas = [float(i) for i in range(0, 91)]

    # Smooth reference curves from reference.py
    c_cont_eng = report["continuum_constants"]
    E1_c, E2_c, nu12_c, G12_c = (
        c_cont_eng["Ea"],
        c_cont_eng["Ep"],
        c_cont_eng["nu_ap"],
        c_cont_eng["Ga"],
    )
    d0 = report["discrete_0deg_constants"]
    E1_d, E2_d, nu12_d, G12_d = d0["Ea"], d0["Ep"], d0["nu_ap"], d0["Ga"]

    ex_ref_disc_curve = [
        ref.off_axis_modulus(E1_d, E2_d, nu12_d, G12_d, t) / 1.0e9 for t in fine_thetas
    ]
    ex_ref_cont_curve = [
        ref.off_axis_modulus(E1_c, E2_c, nu12_c, G12_c, t) / 1.0e9 for t in fine_thetas
    ]

    nu_cont_curve = []
    eta_cont_curve = []
    for t in fine_thetas:
        qb = ref.lamina_transformed_stiffness(E1_c, E2_c, nu12_c, G12_c, t)
        sb = ref.gauss_jordan_inverse(qb)
        nu_cont_curve.append(-sb[0][1] / sb[0][0])
        eta_cont_curve.append(sb[0][2] / sb[0][0])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: Off-axis modulus E_x(theta)
    ax = axes[0]
    lo_band = [v * (1.0 - TOL_EX_REF) for v in ex_ref_disc_curve]
    hi_band = [v * (1.0 + TOL_EX_REF) for v in ex_ref_disc_curve]
    ax.fill_between(fine_thetas, lo_band, hi_band, color="#d0e8d0", alpha=0.7,
                    label=f"±{100*TOL_EX_REF:.0f}% band (discrete 0° ref)")
    ax.plot(fine_thetas, ex_ref_disc_curve, "k-", lw=1.6, label="reference.py (discrete 0°)")
    ax.plot(fine_thetas, ex_ref_cont_curve, "k--", lw=1.2, alpha=0.7, label="reference.py (continuum)")
    ax.plot(thetas, [r["E_x_lat_py"] / 1.0e9 for r in rows], "s", ms=6, mfc="none",
            mec="#1f77b4", mew=1.4, label="indep. lattice sum")
    ax.plot(thetas, [r["E_x_int"] / 1.0e9 for r in rows], "o", ms=5.5, color="#d62728",
            label="PD tension (interior virial)")
    ax.plot(thetas, [r["E_x_collar"] / 1.0e9 for r in rows], "^", ms=5.5, color="#2ca02c",
            label="PD collar (surface-corrected)")
    if all("E_x_collar_uncorr" in r for r in rows):
        ax.plot(thetas, [r["E_x_collar_uncorr"] / 1.0e9 for r in rows], "v", ms=4.8,
                color="#7f7f7f", alpha=0.8, label="PD collar (uncorrected)")
    ax.set_xlabel(r"Off-axis fiber angle $\theta$ [deg]")
    ax.set_ylabel(r"Effective modulus $E_x(\theta)$ [GPa]")
    ax.set_title("Off-axis uniaxial tension modulus")
    ax.set_xlim(-2, 92)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: Lateral contraction nu_xy(theta) & extension-shear coupling eta_xy_x(theta)
    ax = axes[1]
    ax.plot(fine_thetas, nu_cont_curve, "-", color="#1f77b4", lw=1.5,
            label=r"$\nu_{xy}(\theta)$ classical")
    ax.plot(thetas, [r["nu_xy_meas"] for r in rows], "o", ms=5.5, color="#1f77b4",
            label=r"$\nu_{xy}$ PD tension")
    ax.plot(fine_thetas, eta_cont_curve, "-", color="#ff7f0e", lw=1.5,
            label=r"$\eta_{xy,x}(\theta)$ classical")
    ax.plot(thetas, [r["eta_xy_x_meas"] for r in rows], "D", ms=5.5, color="#ff7f0e",
            label=r"$\eta_{xy,x}$ PD tension")
    ax.axhline(0.0, color="k", lw=0.7, ls=":")
    ax.set_xlabel(r"Off-axis fiber angle $\theta$ [deg]")
    ax.set_ylabel("Dimensionless strain ratio")
    ax.set_title(r"Predicted $\nu_{xy}(\theta)$ and shear coupling $\eta_{xy,x}(\theta)$")
    ax.set_xlim(-2, 92)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel 3: Cauchy-relation limitation (matched E1, E2 but independent G12, nu12)
    ax = axes[2]
    cmp = report["cauchy_limitation"]["matched_E1_E2_comparison_GPa"]
    e1_m, e2_m = cmp["E1"], cmp["E2"]
    sm_c = cmp["smooth_cauchy_locked"]
    nc_c = cmp["non_cauchy_independent"]
    curve_sm = [
        ref.off_axis_modulus(e1_m, e2_m, sm_c["nu12"], sm_c["G12"], t)
        for t in fine_thetas
    ]
    curve_nc = [
        ref.off_axis_modulus(e1_m, e2_m, nc_c["nu12"], nc_c["G12"], t)
        for t in fine_thetas
    ]
    ax.plot(fine_thetas, curve_sm, "b-", lw=1.8,
            label=f"Bond-based Cauchy-locked\n($G_{{12}}={sm_c['G12']:.2f}$ GPa, $\\nu_{{12}}={sm_c['nu12']:.2f}$)")
    ax.plot(fine_thetas, curve_nc, "r--", lw=1.8,
            label=f"Independent non-Cauchy\n($G_{{12}}={nc_c['G12']:.2f}$ GPa, $\\nu_{{12}}={nc_c['nu12']:.2f}$)")
    ax.annotate(
        f"45° gap: {100*cmp['ex45_rel_discrepancy']:.1f}%",
        xy=(45.0, nc_c["Ex_45"]),
        xytext=(24.0, 9.2),
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.0},
        fontsize=8.5,
    )
    ax.set_xlabel(r"Off-axis fiber angle $\theta$ [deg]")
    ax.set_ylabel(r"Effective modulus $E_x(\theta)$ [GPa]")
    ax.set_title("Bond-based Cauchy-relation limitation")
    ax.set_xlim(-2, 92)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print("wrote %s" % os.path.relpath(PLOT_PATH, REPO))


def main():
    parser = argparse.ArgumentParser(description="Off-axis anisotropic lamina tension gate.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from existing JSON report.")
    args = parser.parse_args()

    if args.plot_only:
        with open(REPORT_PATH) as f:
            report = json.load(f)
        make_plot(report)
        return

    os.makedirs(OUTDIR, exist_ok=True)
    failures = []

    host = host_label()
    arch = "%s-%s" % (platform.machine(), platform.system().lower())

    report = {
        "host": host,
        "arch": arch,
        "params": {
            "c_par": C_PAR,
            "c_perp": C_PERP,
            "m_ratio": M_RATIO,
            "dx": DX,
            "delta": DELTA,
            "partial_volume": PARTIAL_VOLUME,
            "surface_correction": SURFACE_CORRECTION,
        },
        "bands": {
            "resid_rel": TOL_RESID_REL,
            "react_bal": TOL_REACT_BAL,
            "uniaxial_purity": TOL_UNIAXIAL_PURITY,
            "ex_lat": TOL_EX_LAT,
            "ex_ref": TOL_EX_REF,
            "ex_norm": TOL_EX_NORM,
            "ex_collar": TOL_EX_COLLAR,
            "eta_card": TOL_ETA_CARD,
            "eta_lat": TOL_ETA_LAT,
            "eta_cont": TOL_ETA_CONT,
            "nu_lat": TOL_NU_LAT,
            "nu_cont": TOL_NU_CONT,
            "iso_nu": TOL_ISO_NU,
            "iso_eta": TOL_ISO_ETA,
            "cauchy_cont": TOL_CAUCHY_CONT,
        },
    }

    def check(ok, label, detail):
        print("  %-5s %-20s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # ---- A1: reference.py selftest ----------------------------------------
    print("\n=== A: reference.py selftest ===")
    ok_ref = ref.selftest()
    check(ok_ref, "A/ref_selftest", "reference.py selftest passed")

    build()

    # Continuum TI constants for smooth law (d = z)
    C_cont_z, eng_cont = continuum_smooth_ti_constants(C_PAR, C_PERP, DELTA)
    E1_c, E2_c, nu12_c, G12_c = (
        eng_cont["Ea"],
        eng_cont["Ep"],
        eng_cont["nu_ap"],
        eng_cont["Ga"],
    )
    report["continuum_constants"] = eng_cont

    # Independent discrete cubic-lattice 0-deg TI constants (d = z)
    C_lat_z = independent_discrete_stiffness(
        smooth_law_fn(C_PAR, C_PERP, (0.0, 0.0, 1.0)), DELTA, DX
    )
    eng_disc0 = ref.ti_constants_from_stiffness(C_lat_z)
    E1_d, E2_d, nu12_d, G12_d = (
        eng_disc0["Ea"],
        eng_disc0["Ep"],
        eng_disc0["nu_ap"],
        eng_disc0["Ga"],
    )
    report["discrete_0deg_constants"] = eng_disc0

    # ---- Off-axis tension sweep + isotropic control (concurrent) ----------
    print(
        "\n=== B/C/D: off-axis uniaxial tension sweep (theta = 0..90 deg, m = %.3f) ==="
        % M_RATIO,
        flush=True,
    )
    iso_block = """
[peri_aniso]
partial_volume = "%s"
surface_correction = "%s"

[[peri_aniso.materials]]
material = "lamina"
direction = [0.7071067811865475, 0.7071067811865475, 0.0]
law = "isotropic"
""" % (PARTIAL_VOLUME, SURFACE_CORRECTION)
    jobs = []
    for ang in ANGLES_DEG:
        rad = math.radians(ang)
        dx_dir, dy_dir = math.cos(rad), math.sin(rad)
        block = """
[peri_aniso]
partial_volume = "%s"
surface_correction = "%s"

[[peri_aniso.materials]]
material = "lamina"
direction = [%.17g, %.17g, 0.0]
law = "smooth"
c_par = %.17g
c_perp = %.17g
""" % (PARTIAL_VOLUME, SURFACE_CORRECTION, dx_dir, dy_dir, C_PAR, C_PERP)
        jobs.append(("theta_%02d" % int(ang), block))
        block_uncorr = """
[peri_aniso]
partial_volume = "%s"
surface_correction = "none"

[[peri_aniso.materials]]
material = "lamina"
direction = [%.17g, %.17g, 0.0]
law = "smooth"
c_par = %.17g
c_perp = %.17g
""" % (PARTIAL_VOLUME, dx_dir, dy_dir, C_PAR, C_PERP)
        jobs.append(("theta_%02d_uncorr" % int(ang), block_uncorr))
    jobs.append(("isotropic", iso_block))

    max_workers = min(6, len(jobs), max(1, os.cpu_count() or 1))
    case_results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_case, tag, blk): tag for tag, blk in jobs}
        for fut, tag in futs.items():
            case_results[tag] = fut.result()

    off_axis_rows = []
    worst_resid = 0.0
    worst_bal = 0.0
    worst_purity = 0.0
    worst_ex_lat = 0.0
    worst_ex_ref = 0.0
    worst_ex_collar = 0.0
    worst_eta_card = 0.0
    worst_eta_lat = 0.0
    worst_eta_cont = 0.0
    worst_nu_lat = 0.0
    worst_nu_cont = 0.0
    collar_improved = True
    uncorr_deficits = []

    for ang in ANGLES_DEG:
        rad = math.radians(ang)
        dx_dir, dy_dir = math.cos(rad), math.sin(rad)
        res = case_results["theta_%02d" % int(ang)]
        res_uncorr = case_results["theta_%02d_uncorr" % int(ang)]

        resid = res["reaction"]["resid_rel"]
        r_left = res["reaction"]["R_left"]
        r_right = res["reaction"]["R_right"]
        bal = abs(r_left + r_right) / max(abs(r_left), 1e-300)
        e_collar = 0.5 * (res["reaction"]["E_left"] + res["reaction"]["E_right"])
        e_collar_uncorr = 0.5 * (
            res_uncorr["reaction"]["E_left"] + res_uncorr["reaction"]["E_right"]
        )
        ex_int_uncorr = res_uncorr["stress"]["E_x_int"]

        sxx = res["stress"]["sigma_xx"]
        syy = res["stress"]["sigma_yy"]
        szz = res["stress"]["sigma_zz"]
        sxy = res["stress"]["sigma_xy"]
        purity = max(abs(syy), abs(szz), abs(sxy)) / max(abs(sxx), 1e-300)

        ex_int = res["stress"]["E_x_int"]
        nu_xy = res["strain"]["nu_xy"]
        nu_xz = res["strain"]["nu_xz"]
        eta_xy_x = res["strain"]["eta_xy_x"]

        # Independent discrete lattice prediction at this angle
        C_lat = independent_discrete_stiffness(
            smooth_law_fn(C_PAR, C_PERP, (dx_dir, dy_dir, 0.0)), DELTA, DX
        )
        S_lat = ref.gauss_jordan_inverse(C_lat)
        ex_lat = 1.0 / S_lat[0][0]
        nu_lat = -S_lat[0][1] / S_lat[0][0]
        eta_lat = S_lat[0][5] / S_lat[0][0]

        # Classical reference.py predictions
        ex_ref_disc = ref.off_axis_modulus(E1_d, E2_d, nu12_d, G12_d, ang)
        ex_ref_cont = ref.off_axis_modulus(E1_c, E2_c, nu12_c, G12_c, ang)
        qb_c = ref.lamina_transformed_stiffness(E1_c, E2_c, nu12_c, G12_c, ang)
        sb_c = ref.gauss_jordan_inverse(qb_c)
        nu_cont = -sb_c[0][1] / sb_c[0][0]
        eta_cont = sb_c[0][2] / sb_c[0][0]

        err_ex_lat = abs(ex_int - ex_lat) / ex_lat
        err_ex_ref = abs(ex_int - ex_ref_disc) / ex_ref_disc
        err_ex_collar = abs(e_collar - ex_int) / ex_int
        uncorr_soft_frac = 1.0 - e_collar_uncorr / ex_int_uncorr
        uncorr_deficits.append(abs(uncorr_soft_frac))
        if err_ex_collar >= abs(uncorr_soft_frac):
            collar_improved = False
        err_eta_lat = abs(eta_xy_x - eta_lat)
        err_eta_cont = abs(eta_xy_x - eta_cont)
        err_nu_lat = abs(nu_xy - nu_lat)
        err_nu_cont = abs(nu_xy - nu_cont)

        worst_resid = max(worst_resid, resid)
        worst_bal = max(worst_bal, bal)
        worst_purity = max(worst_purity, purity)
        worst_ex_lat = max(worst_ex_lat, err_ex_lat)
        worst_ex_ref = max(worst_ex_ref, err_ex_ref)
        worst_ex_collar = max(worst_ex_collar, err_ex_collar)
        worst_eta_lat = max(worst_eta_lat, err_eta_lat)
        worst_eta_cont = max(worst_eta_cont, err_eta_cont)
        worst_nu_lat = max(worst_nu_lat, err_nu_lat)
        worst_nu_cont = max(worst_nu_cont, err_nu_cont)
        if ang in (0.0, 90.0):
            worst_eta_card = max(worst_eta_card, abs(eta_xy_x))

        row = {
            "theta_deg": ang,
            "resid_rel": resid,
            "reaction_balance": bal,
            "uniaxial_purity": purity,
            "E_x_int": ex_int,
            "E_x_collar": e_collar,
            "rel_err_collar_vs_int": err_ex_collar,
            "surface_softening_frac": 1.0 - e_collar / ex_int,
            "E_x_collar_uncorr": e_collar_uncorr,
            "E_x_int_uncorr": ex_int_uncorr,
            "uncorr_surface_softening_frac": uncorr_soft_frac,
            "E_x_lat_py": ex_lat,
            "E_x_ref_disc": ex_ref_disc,
            "E_x_ref_cont": ex_ref_cont,
            "rel_err_vs_lat": err_ex_lat,
            "rel_err_vs_ref_disc": err_ex_ref,
            "nu_xy_meas": nu_xy,
            "nu_xz_meas": nu_xz,
            "nu_xy_lat": nu_lat,
            "nu_xy_cont": nu_cont,
            "eta_xy_x_meas": eta_xy_x,
            "eta_xy_x_lat": eta_lat,
            "eta_xy_x_cont": eta_cont,
        }
        off_axis_rows.append(row)
        print(
            "  theta=%4.1f deg  resid=%.2e  Ex_int=%.4e (lat %.2e, ref %.2e)  "
            "collar=%.2e (raw %.1f%% -> corr %+.1f%%)  nu_xy=%.4f (cont %.4f)  eta=%.4f (cont %.4f)"
            % (
                ang,
                resid,
                ex_int,
                err_ex_lat,
                err_ex_ref,
                err_ex_collar,
                100.0 * uncorr_soft_frac,
                100.0 * (e_collar / ex_int - 1.0),
                nu_xy,
                nu_cont,
                eta_xy_x,
                eta_cont,
            )
        )

    # Normalized off-axis curve vs continuum reference.off_axis_modulus
    ex0_int = off_axis_rows[0]["E_x_int"]
    worst_ex_norm = 0.0
    for r in off_axis_rows:
        norm_pd = r["E_x_int"] / ex0_int
        norm_cont = r["E_x_ref_cont"] / E1_c
        err_norm = abs(norm_pd - norm_cont) / norm_cont
        r["norm_rel_err_vs_cont"] = err_norm
        worst_ex_norm = max(worst_ex_norm, err_norm)

    monotone = all(
        off_axis_rows[i]["E_x_int"] > off_axis_rows[i + 1]["E_x_int"]
        for i in range(len(off_axis_rows) - 1)
    )

    # ---- Isotropic control case -------------------------------------------
    print("\n=== D2: isotropic bond-based control (nu = 1/4, eta = 0) ===")
    res_iso = case_results["isotropic"]
    iso_resid = res_iso["reaction"]["resid_rel"]
    iso_nu = res_iso["strain"]["nu_xy"]
    iso_eta = res_iso["strain"]["eta_xy_x"]
    iso_ex_int = res_iso["stress"]["E_x_int"]
    iso_ex_collar = 0.5 * (
        res_iso["reaction"]["E_left"] + res_iso["reaction"]["E_right"]
    )
    iso_collar_err = abs(iso_ex_collar - iso_ex_int) / iso_ex_int
    worst_resid = max(worst_resid, iso_resid)
    print(
        "  isotropic: resid=%.2e  nu_xy=%.6f (expect 0.25)  eta_xy_x=%.3e (expect 0)  "
        "collar_vs_int=%.2e"
        % (iso_resid, iso_nu, iso_eta, iso_collar_err)
    )

    # ---- Gate checks A..D -------------------------------------------------
    print("\n=== Gate summary ===")
    check(
        worst_resid <= TOL_RESID_REL,
        "A/relaxation",
        "max resid_rel = %.3e (band %.1e)" % (worst_resid, TOL_RESID_REL),
    )
    check(
        worst_bal <= TOL_REACT_BAL,
        "A/reaction_balance",
        "max |R_L+R_R|/|R_L| = %.3e (band %.1e)" % (worst_bal, TOL_REACT_BAL),
    )
    check(
        worst_purity <= TOL_UNIAXIAL_PURITY,
        "A/uniaxial_purity",
        "max |s_lat|/|s_xx| = %.3e (band %.1e)" % (worst_purity, TOL_UNIAXIAL_PURITY),
    )
    check(
        worst_ex_lat <= TOL_EX_LAT,
        "B/Ex_vs_lattice",
        "max rel |Ex_int - Ex_lat| = %.3e (band %.1e)" % (worst_ex_lat, TOL_EX_LAT),
    )
    check(
        worst_ex_ref <= TOL_EX_REF,
        "B/Ex_vs_ref_disc",
        "max rel |Ex_int - off_axis_modulus| = %.3e (band %.1e)" % (worst_ex_ref, TOL_EX_REF),
    )
    check(
        worst_ex_norm <= TOL_EX_NORM,
        "B/Ex_norm_cont",
        "max rel |Ex(th)/Ex(0) - cont| = %.3e (band %.1e)" % (worst_ex_norm, TOL_EX_NORM),
    )
    check(
        monotone,
        "B/Ex_monotone",
        "E_x(0) > E_x(15) > ... > E_x(90) strictly monotone",
    )
    check(
        worst_ex_collar <= TOL_EX_COLLAR,
        "B/Ex_collar_vs_int",
        "max rel |Ex_collar - Ex_int| / Ex_int = %.3e (band %.1e)"
        % (worst_ex_collar, TOL_EX_COLLAR),
    )
    check(
        collar_improved,
        "B/Ex_collar_improved",
        "surface_correction='energy' reduces collar deficit at all 7 angles "
        "(raw %.1f%%..%.1f%% -> corr max %.2f%%)"
        % (
            100.0 * min(uncorr_deficits),
            100.0 * max(uncorr_deficits),
            100.0 * worst_ex_collar,
        ),
    )
    check(
        worst_eta_card <= TOL_ETA_CARD,
        "C/eta_cardinal",
        "max |eta_xy_x| at 0,90 deg = %.3e (band %.1e)" % (worst_eta_card, TOL_ETA_CARD),
    )
    check(
        worst_eta_lat <= TOL_ETA_LAT,
        "C/eta_vs_lattice",
        "max |eta_xy_x - eta_lat| = %.3e (band %.1e)" % (worst_eta_lat, TOL_ETA_LAT),
    )
    check(
        worst_eta_cont <= TOL_ETA_CONT,
        "C/eta_vs_cont",
        "max |eta_xy_x - eta_cont| = %.3e (band %.1e)" % (worst_eta_cont, TOL_ETA_CONT),
    )
    check(
        worst_nu_lat <= TOL_NU_LAT,
        "D/nu_vs_lattice",
        "max |nu_xy - nu_lat| = %.3e (band %.1e)" % (worst_nu_lat, TOL_NU_LAT),
    )
    check(
        worst_nu_cont <= TOL_NU_CONT,
        "D/nu_vs_cont",
        "max |nu_xy - nu_cont| = %.3e (band %.1e)" % (worst_nu_cont, TOL_NU_CONT),
    )
    check(
        abs(iso_nu - 0.25) <= TOL_ISO_NU and abs(iso_eta) <= TOL_ISO_ETA,
        "D/isotropic_ctrl",
        "nu_xy = %.6f (|err|=%.3e, band %.1e), |eta|=%.3e (band %.1e)"
        % (iso_nu, abs(iso_nu - 0.25), TOL_ISO_NU, abs(iso_eta), TOL_ISO_ETA),
    )

    # ---- E: Cauchy-relation limitation analysis ---------------------------
    print("\n=== E: bond-based Cauchy-relation limitation ===")
    cauchy_pd = ref.check_cauchy_relations(C_cont_z, tol=TOL_CAUCHY_CONT)
    cauchy_lim = cauchy_limitation_analysis()
    check(
        cauchy_pd["satisfied"],
        "E/pd_cauchy_locked",
        "bond-based continuum Cauchy max_rel_res = %.3e (band %.0e)"
        % (cauchy_pd["max_rel_residual"], TOL_CAUCHY_CONT),
    )
    eng_lim = cauchy_lim["engineering_lamina_GPa"]
    check(
        eng_lim["cauchy_satisfied"] is False,
        "E/eng_lamina_gap",
        "non-Cauchy lamina (E1=140,E2=10,nu12=0.3,G12=5 GPa): Cauchy max_rel_res = %.3e "
        "(satisfied=%s); smooth-law Ea/Ep ceiling = %.3f vs lamina 14.0"
        % (
            eng_lim["cauchy_max_rel_residual"],
            eng_lim["cauchy_satisfied"],
            cauchy_lim["smooth_law_max_Ea_over_Ep_ceiling"],
        ),
    )
    cmp = cauchy_lim["matched_E1_E2_comparison_GPa"]
    print(
        "  INFO  matched E1/E2=2.155 comparison: Cauchy-locked G12=%.2f GPa vs indep G12=%.2f GPa -> "
        "45-deg Ex discrepancy = %.1f%%"
        % (
            cmp["smooth_cauchy_locked"]["G12"],
            cmp["non_cauchy_independent"]["G12"],
            100.0 * cmp["ex45_rel_discrepancy"],
        )
    )

    report["off_axis"] = off_axis_rows
    report["isotropic_control"] = {
        "resid_rel": iso_resid,
        "nu_xy": iso_nu,
        "eta_xy_x": iso_eta,
        "E_x_int": iso_ex_int,
        "E_x_collar": iso_ex_collar,
        "rel_err_collar_vs_int": iso_collar_err,
    }
    report["summary"] = {
        "worst_resid_rel": worst_resid,
        "worst_reaction_balance": worst_bal,
        "worst_uniaxial_purity": worst_purity,
        "worst_ex_rel_vs_lat": worst_ex_lat,
        "worst_ex_rel_vs_ref_disc": worst_ex_ref,
        "worst_ex_norm_vs_cont": worst_ex_norm,
        "worst_ex_collar_vs_int": worst_ex_collar,
        "collar_improved_all_angles": collar_improved,
        "min_uncorr_softening_frac": min(uncorr_deficits),
        "max_uncorr_softening_frac": max(uncorr_deficits),
        "monotone": monotone,
        "worst_eta_cardinal": worst_eta_card,
        "worst_eta_abs_vs_lat": worst_eta_lat,
        "worst_eta_abs_vs_cont": worst_eta_cont,
        "worst_nu_abs_vs_lat": worst_nu_lat,
        "worst_nu_abs_vs_cont": worst_nu_cont,
    }
    report["cauchy_pd_continuum"] = {
        "satisfied": cauchy_pd["satisfied"],
        "max_rel_residual": cauchy_pd["max_rel_residual"],
    }
    report["cauchy_limitation"] = cauchy_lim
    report["failures"] = failures

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(REPORT_PATH, REPO))

    make_plot(report)

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for fl in failures:
            print("  - %s" % fl)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
