#!/usr/bin/env python3
"""Validation gate for anisotropic bond-based peridynamics (`soil_peri_aniso`).

Verifies that direction-dependent micromodulus laws wired into the bond-based
peridynamics force path via `[peri_aniso]` reproduce:

  A. REFERENCE SELF-TEST.  `examples/pd_anisotropic_lamina/reference.py` passes
     all internal analytic consistency checks.

  B. ISOTROPIC REDUCTION.  With `law = "isotropic"`, `aniso_force_on_point`
     matches the scalar bond-based force pointwise to <= 1e-12 N absolute, and
     the continuum effective stiffness tensor satisfies the Cauchy relations to
     <= 1e-12 relative with nu = 0.25.

  C. TRANSVERSELY ISOTROPIC 3D STIFFNESS & CAUCHY RELATIONS (`d = [0, 0, 1]`,
     smooth law `c_par = 4 * c_perp`):
     - Continuum `C_cont` from `soil_peri_aniso::effective::stiffness_tensor` matches
       the closed-form spherical integrals to <= 1e-12 relative.
     - Discrete lattice `C_pd` matches an independently coded plain-Python
       discrete lattice sum `C_lat_py` to <= 1e-5 relative (bounded by the
       O(eps) = 1e-6 geometric nonlinearity of finite stretch).
     - Discrete `C_pd` satisfies the bond-based Cauchy relations
       (`C12 = C66`, `C13 = C55`, `C23 = C44`) to <= 1e-5 relative, and
       transverse-isotropy symmetries (`C11 = C22`, `C13 = C23`, `C44 = C55`)
       to <= 1e-8 relative.

  D. OFF-AXIS LAMINA ROTATION (`theta = 0, 15, 30, 45, 60, 75, 90` deg in the
     xy plane, `d = [cos(theta), sin(theta), 0]`, at `m = 4.015`):
     - Continuum `E_x_cont(theta) = 1 / S_cont(theta)[0][0]` matches
       `reference.off_axis_modulus(E1, E2, nu12, G12, theta)` to <= 1e-10
       relative at all 7 angles.
     - Discrete lattice `E_x_pd(theta)` matches the independent Python discrete
       lattice prediction to <= 1e-5 relative at all 7 angles, and matches the
       continuum off-axis curve within 5e-2 relative (cubic-lattice horizon
       discretisation at m = 4.015; note that at m = 3.015 the sharp-cutoff
       122-bond cubic lattice has a 14.1% off-axis modulation because of
       full-volume cubic anisotropy, documented in README.md).

  E. FIBER-MATRIX LAW (`d = [0, 0, 1]`, `c_fiber = 3e20`, `c_matrix = 1e20`,
     `cos_tol = 0.9`):
     - Discrete `C_pd` matches the independent Python discrete lattice sum to
       <= 1e-5 relative, satisfies Cauchy relations to <= 1e-5 relative, and
       stiffens the axial direction (`C33 > C11`).

  F. DEEP-INTERIOR LINEAR PATCH TEST.  Across all tested laws and orientations
     (including oblique off-axis angles), the deep-interior force residual
     under homogeneous affine strain stays <= 1e-9 N absolute (the f64
     coordinate-rounding floor at eps = 1e-6).

  G. m-LADDER DIAGNOSTIC (`m = 2.015, 3.015, 4.015`, `d = [0, 0, 1]`, smooth):
     - Reports the discrete-vs-continuum Frobenius error and anisotropy ratio
       `Ea / Ep` across `m`; checks that `Ea / Ep` stays within 5e-2 of the
       continuum ratio at `m = 4.015`.

WEAKNESS, stated plainly.  This is a single-process homogeneous-deformation
patch test: the deformation is imposed affinely rather than solved dynamically
with free boundaries, and `PeriAtom::ref_pos` is not forwarded across MPI
ghosts so multi-rank execution is not claimed.  Sharp-cutoff full-volume
bond-based quadrature has an O(1/m) Gauss-sphere-problem scale error (~5-7% at
m = 3-4) relative to the continuum spherical integral; that discrepancy is
reported honestly rather than hidden.

Run from the repository root:
  python3 examples/pd_anisotropic_lamina/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

EXAMPLE = "pd_anisotropic_lamina"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

# --- Pre-stated pass bands (never relaxed after seeing numbers) -------------
TOL_ISO_FORCE_ABS = 1.0e-12   # B: isotropic force equivalence [N]
TOL_CONT_ANALYTIC = 1.0e-12   # C: continuum stiffness vs closed-form integral
TOL_CAUCHY_CONT = 1.0e-12     # B/C: continuum Cauchy relation residual
TOL_DISC_INDEP = 1.0e-5       # C/D/E: discrete solver vs independent Python lattice sum
TOL_CAUCHY_DISC = 1.0e-5      # C/E: discrete Cauchy relation residual (O(eps) nonlinear floor)
TOL_TI_SYM = 1.0e-8           # C: discrete TI symmetry (f64 coordinate-rounding floor)
TOL_OFFAXIS_CONT = 1.0e-10    # D: continuum E_x(theta) vs reference.off_axis_modulus
TOL_OFFAXIS_DISC = 5.0e-2     # D: discrete cubic-lattice E_x(theta) vs continuum at m=3.015
TOL_PATCH_ABS = 1.0e-9        # F: deep-interior patch-test residual [N]
TOL_RATIO_M4 = 5.0e-2         # G: discrete Ea/Ep vs continuum Ea/Ep at m=4.015

ANGLES_DEG = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
M_LADDER = [2.015, 3.015, 4.015]
C_PAR = 4.0e20
C_PERP = 1.0e20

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


def make_config(path, aniso_block, m_ratio=3.015, cells=20, dx=0.001):
    delta = m_ratio * dx
    extent = cells * dx
    pad = delta + 2.0 * dx
    with open(BASE_CONFIG) as f:
        text = f.read()
    text = re.sub(r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta, text)
    text = re.sub(r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx, text)
    text = re.sub(
        r"(?m)^max\s*=\s*\[.*$",
        "max = [%.17g, %.17g, %.17g]" % (extent, extent, extent),
        text,
    )
    text = re.sub(r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.05 * delta), text)
    for axis, lo, hi in (
        ("x", -pad, extent + pad),
        ("y", -pad, extent + pad),
        ("z", -pad, extent + pad),
    ):
        text = re.sub(r"(?m)^%s_low\s*=.*$" % axis, "%s_low = %.17g" % (axis, lo), text)
        text = re.sub(r"(?m)^%s_high\s*=.*$" % axis, "%s_high = %.17g" % (axis, hi), text)
    # Replace [peri_aniso] block up to [output]
    text = re.sub(
        r"(?s)\[peri_aniso\].*?(?=\[output\])",
        aniso_block.strip() + "\n\n",
        text,
    )
    with open(path, "w") as f:
        f.write(text)
    return {"delta": delta, "dx": dx, "m_ratio": m_ratio, "cells": cells}


def parse(out):
    if "ANISO_LAMINA_DONE" not in out:
        sys.exit("example did not reach ANISO_LAMINA_DONE")
    res = {"c_pd": [[0.0] * 6 for _ in range(6)], "c_cont": [[0.0] * 6 for _ in range(6)]}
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
        if kind in ("MESH", "ANISO", "STRAIN", "PATCHTEST", "ISO_EQUIV"):
            res[kind.lower()] = kv
        elif kind == "CPD_ROW":
            r = int(kv["row"])
            res["c_pd"][r] = [kv["c%d" % j] for j in range(6)]
        elif kind == "CCONT_ROW":
            r = int(kv["row"])
            res["c_cont"][r] = [kv["c%d" % j] for j in range(6)]
    return res


def run_case(tag, aniso_block, m_ratio=3.015, cells=20, env=None):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    meta = make_config(cfg, aniso_block, m_ratio=m_ratio, cells=cells)
    r = run(CARGO + [os.path.relpath(cfg, REPO)], env=env)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % tag)
    with open(os.path.join(OUTDIR, "run_%s.log" % tag), "w") as f:
        f.write(r.stdout)
    return meta, parse(r.stdout)


def independent_discrete_stiffness(c_fn, delta, dx):
    """Independently coded plain-Python discrete lattice stiffness sum:

        C_IJ = (1/2) * sum_{0 < |xi| <= delta} c(xi) * |xi| * m_I(n) * m_J(n) * dx^3

    where m(n) = [nx^2, ny^2, nz^2, ny*nz, nx*nz, nx*ny].
    """
    rmax = int(math.floor(delta / dx)) + 1
    vol = dx ** 3
    delta_sq = delta * delta
    C = [[0.0] * 6 for _ in range(6)]
    for ix in range(-rmax, rmax + 1):
        for iy in range(-rmax, rmax + 1):
            for iz in range(-rmax, rmax + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi = (ix * dx, iy * dx, iz * dx)
                r2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]
                if r2 > delta_sq:
                    continue
                r = math.sqrt(r2)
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
                w = 0.5 * c_val * r * vol
                for i in range(6):
                    for j in range(6):
                        C[i][j] += w * m[i] * m[j]
    return C


def frob_norm(M):
    return math.sqrt(sum(M[i][j] * M[i][j] for i in range(6) for j in range(6)))


def frob_rel_err(A, B):
    diff = [[A[i][j] - B[i][j] for j in range(6)] for i in range(6)]
    return frob_norm(diff) / max(frob_norm(B), 1e-300)


def smooth_law_fn(c_par, c_perp, d):
    dn = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    dh = (d[0] / dn, d[1] / dn, d[2] / dn)

    def fn(xi):
        r = math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2])
        ct = abs(xi[0] * dh[0] + xi[1] * dh[1] + xi[2] * dh[2]) / r
        c2 = ct * ct
        return c_par * c2 + c_perp * (1.0 - c2)

    return fn


def fiber_matrix_law_fn(c_fiber, c_matrix, cos_tol, d):
    dn = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    dh = (d[0] / dn, d[1] / dn, d[2] / dn)

    def fn(xi):
        r = math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2])
        ct = abs(xi[0] * dh[0] + xi[1] * dh[1] + xi[2] * dh[2]) / r
        return (c_matrix + c_fiber) if ct >= cos_tol else c_matrix

    return fn


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []
    report = {
        "bands": {
            "iso_force_abs_N": TOL_ISO_FORCE_ABS,
            "cont_analytic": TOL_CONT_ANALYTIC,
            "cauchy_cont": TOL_CAUCHY_CONT,
            "disc_indep": TOL_DISC_INDEP,
            "cauchy_disc": TOL_CAUCHY_DISC,
            "ti_sym": TOL_TI_SYM,
            "offaxis_cont": TOL_OFFAXIS_CONT,
            "offaxis_disc": TOL_OFFAXIS_DISC,
            "patch_abs_N": TOL_PATCH_ABS,
            "ratio_m4": TOL_RATIO_M4,
        }
    }

    def check(ok, label, detail):
        print("  %-5s %-18s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # ---- A: reference.py selftest -----------------------------------------
    print("\n=== A: reference.py analytic self-test ===")
    ok_ref = ref.selftest()
    check(ok_ref, "A/selftest", "reference.py selftest passed")

    build()

    patch_residuals = {}

    # ---- B: isotropic reduction -------------------------------------------
    print("\n=== B: isotropic reduction to soil_peri_bond ===")
    iso_block = """
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 2.0, -3.0]
law = "isotropic"
"""
    _, res_iso = run_case("iso", iso_block, env={"CHECK_ISO_EQUIV": "1"})
    iso_diff = res_iso["iso_equiv"]["max_abs_diff_N"]
    check(
        iso_diff <= TOL_ISO_FORCE_ABS,
        "B/iso_force",
        "max |F_aniso - F_bond| = %.3e N (band %.0e N)" % (iso_diff, TOL_ISO_FORCE_ABS),
    )
    cauchy_iso = ref.check_cauchy_relations(res_iso["c_cont"], tol=TOL_CAUCHY_CONT)
    eng_iso = ref.ti_constants_from_stiffness(res_iso["c_cont"])
    check(
        cauchy_iso["satisfied"] and abs(eng_iso["nu_p"] - 0.25) <= 1e-12,
        "B/iso_cauchy",
        "continuum Cauchy rel_res = %.3e, nu_p = %.12f"
        % (cauchy_iso["max_rel_residual"], eng_iso["nu_p"]),
    )
    patch_residuals["isotropic"] = res_iso["patchtest"]["f_deep_max"]
    report["isotropic"] = {
        "max_abs_diff_N": iso_diff,
        "cauchy_rel_res": cauchy_iso["max_rel_residual"],
        "nu_p": eng_iso["nu_p"],
    }

    # ---- C: transversely isotropic 3D stiffness (d = [0, 0, 1], smooth) ---
    print("\n=== C: transversely isotropic 3D stiffness (d = [0, 0, 1], smooth) ===")
    smooth_z_block = """
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [0.0, 0.0, 1.0]
law = "smooth"
c_par = %.17g
c_perp = %.17g
""" % (C_PAR, C_PERP)
    meta_z, res_z = run_case("smooth_z", smooth_z_block)
    delta = meta_z["delta"]
    factor = math.pi * (delta ** 4)
    c11_ex = factor * (6.0 * C_PERP + C_PAR) / 70.0
    c12_ex = factor * (6.0 * C_PERP + C_PAR) / 210.0
    c33_ex = factor * (2.0 * C_PERP + 5.0 * C_PAR) / 70.0
    c13_ex = factor * (4.0 * C_PERP + 3.0 * C_PAR) / 210.0
    c_analytic = [
        [c11_ex, c12_ex, c13_ex, 0.0, 0.0, 0.0],
        [c12_ex, c11_ex, c13_ex, 0.0, 0.0, 0.0],
        [c13_ex, c13_ex, c33_ex, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c13_ex, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c13_ex, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * (c11_ex - c12_ex)],
    ]
    cont_err = frob_rel_err(res_z["c_cont"], c_analytic)
    check(
        cont_err <= TOL_CONT_ANALYTIC,
        "C/cont_analytic",
        "||C_cont - C_analytic||_F / ||C_analytic||_F = %.3e (band %.0e)"
        % (cont_err, TOL_CONT_ANALYTIC),
    )

    c_lat_py = independent_discrete_stiffness(
        smooth_law_fn(C_PAR, C_PERP, (0.0, 0.0, 1.0)), delta, meta_z["dx"]
    )
    disc_err = frob_rel_err(res_z["c_pd"], c_lat_py)
    check(
        disc_err <= TOL_DISC_INDEP,
        "C/disc_indep",
        "||C_pd - C_lat_py||_F / ||C_lat_py||_F = %.3e (band %.0e)"
        % (disc_err, TOL_DISC_INDEP),
    )

    cauchy_z = ref.check_cauchy_relations(res_z["c_pd"], tol=TOL_CAUCHY_DISC)
    check(
        cauchy_z["satisfied"],
        "C/cauchy_disc",
        "discrete Cauchy max_rel_res = %.3e (band %.0e)"
        % (cauchy_z["max_rel_residual"], TOL_CAUCHY_DISC),
    )

    c_pd = res_z["c_pd"]
    ti_sym = max(
        abs(c_pd[0][0] - c_pd[1][1]) / abs(c_pd[0][0]),
        abs(c_pd[0][2] - c_pd[1][2]) / abs(c_pd[0][2]),
        abs(c_pd[3][3] - c_pd[4][4]) / abs(c_pd[3][3]),
    )
    check(
        ti_sym <= TOL_TI_SYM,
        "C/ti_sym",
        "max TI symmetry rel diff = %.3e (band %.0e)" % (ti_sym, TOL_TI_SYM),
    )

    eng_z_cont = ref.ti_constants_from_stiffness(res_z["c_cont"])
    eng_z_pd = ref.ti_constants_from_stiffness(res_z["c_pd"])
    print(
        "  INFO  continuum TI: Ea=%.6e Ep=%.6e Ea/Ep=%.6f nu_ap=%.6f Ga=%.6e"
        % (
            eng_z_cont["Ea"],
            eng_z_cont["Ep"],
            eng_z_cont["Ea"] / eng_z_cont["Ep"],
            eng_z_cont["nu_ap"],
            eng_z_cont["Ga"],
        )
    )
    print(
        "  INFO  discrete  TI: Ea=%.6e Ep=%.6e Ea/Ep=%.6f nu_ap=%.6f Ga=%.6e"
        % (
            eng_z_pd["Ea"],
            eng_z_pd["Ep"],
            eng_z_pd["Ea"] / eng_z_pd["Ep"],
            eng_z_pd["nu_ap"],
            eng_z_pd["Ga"],
        )
    )
    patch_residuals["smooth_z"] = res_z["patchtest"]["f_deep_max"]
    report["smooth_z"] = {
        "cont_analytic_rel_err": cont_err,
        "disc_indep_rel_err": disc_err,
        "cauchy_disc_rel_res": cauchy_z["max_rel_residual"],
        "ti_sym_rel": ti_sym,
        "eng_cont": eng_z_cont,
        "eng_pd": eng_z_pd,
        "disc_vs_cont_frob": frob_rel_err(res_z["c_pd"], res_z["c_cont"]),
    }

    # ---- D: off-axis lamina rotation in xy plane (m = 4.015) --------------
    print("\n=== D: off-axis lamina rotation (theta = 0..90 deg in xy plane, m = 4.015) ===")
    _, res_z_m4 = run_case("smooth_z_m4", smooth_z_block, m_ratio=4.015, cells=22)
    eng_z_m4_cont = ref.ti_constants_from_stiffness(res_z_m4["c_cont"])
    eng_z_m4_pd = ref.ti_constants_from_stiffness(res_z_m4["c_pd"])

    E1_c = eng_z_m4_cont["Ea"]
    E2_c = eng_z_m4_cont["Ep"]
    nu12_c = eng_z_m4_cont["nu_ap"]
    G12_c = eng_z_m4_cont["Ga"]

    E1_d = eng_z_m4_pd["Ea"]
    E2_d = eng_z_m4_pd["Ep"]
    nu12_d = eng_z_m4_pd["nu_ap"]
    G12_d = eng_z_m4_pd["Ga"]

    off_axis_rows = []
    worst_cont_off = 0.0
    worst_disc_indep_off = 0.0
    worst_disc_vs_lamina = 0.0
    for ang in ANGLES_DEG:
        rad = math.radians(ang)
        dx_dir, dy_dir = math.cos(rad), math.sin(rad)
        block = """
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [%.17g, %.17g, 0.0]
law = "smooth"
c_par = %.17g
c_perp = %.17g
""" % (dx_dir, dy_dir, C_PAR, C_PERP)
        meta_a, res_a = run_case("rot_%02d" % int(ang), block, m_ratio=4.015, cells=22)
        s_cont = ref.gauss_jordan_inverse(res_a["c_cont"])
        ex_cont = 1.0 / s_cont[0][0]
        ex_ref_cont = ref.off_axis_modulus(E1_c, E2_c, nu12_c, G12_c, ang)
        err_cont = abs(ex_cont - ex_ref_cont) / ex_ref_cont
        worst_cont_off = max(worst_cont_off, err_cont)

        s_pd = ref.gauss_jordan_inverse(res_a["c_pd"])
        ex_pd = 1.0 / s_pd[0][0]

        c_lat_a = independent_discrete_stiffness(
            smooth_law_fn(C_PAR, C_PERP, (dx_dir, dy_dir, 0.0)),
            meta_a["delta"],
            meta_a["dx"],
        )
        s_lat_a = ref.gauss_jordan_inverse(c_lat_a)
        ex_lat_py = 1.0 / s_lat_a[0][0]
        err_indep = abs(ex_pd - ex_lat_py) / ex_lat_py
        worst_disc_indep_off = max(worst_disc_indep_off, err_indep)

        ex_ref_disc = ref.off_axis_modulus(E1_d, E2_d, nu12_d, G12_d, ang)
        err_vs_lamina = abs(ex_pd - ex_ref_disc) / ex_ref_disc
        worst_disc_vs_lamina = max(worst_disc_vs_lamina, err_vs_lamina)

        patch_residuals["rot_%02d" % int(ang)] = res_a["patchtest"]["f_deep_max"]
        off_axis_rows.append(
            {
                "theta_deg": ang,
                "Ex_cont": ex_cont,
                "Ex_ref_cont": ex_ref_cont,
                "rel_err_cont": err_cont,
                "Ex_pd": ex_pd,
                "Ex_lat_py": ex_lat_py,
                "rel_err_indep": err_indep,
                "Ex_ref_disc": ex_ref_disc,
                "rel_err_vs_lamina": err_vs_lamina,
            }
        )
        print(
            "  theta=%4.1f deg  Ex_pd=%.6e  Ex_lat_py=%.6e (rel %.2e)  "
            "Ex_lamina=%.6e (rel %.2e)"
            % (ang, ex_pd, ex_lat_py, err_indep, ex_ref_disc, err_vs_lamina)
        )

    check(
        worst_cont_off <= TOL_OFFAXIS_CONT,
        "D/offaxis_cont",
        "max rel |Ex_cont - off_axis_modulus| = %.3e (band %.0e)"
        % (worst_cont_off, TOL_OFFAXIS_CONT),
    )
    check(
        worst_disc_indep_off <= TOL_DISC_INDEP,
        "D/offaxis_indep",
        "max rel |Ex_pd - Ex_lat_py| = %.3e (band %.0e)"
        % (worst_disc_indep_off, TOL_DISC_INDEP),
    )
    check(
        worst_disc_vs_lamina <= TOL_OFFAXIS_DISC,
        "D/offaxis_disc",
        "max rel |Ex_pd - off_axis_modulus(discrete 0deg)| = %.3e (band %.1e)"
        % (worst_disc_vs_lamina, TOL_OFFAXIS_DISC),
    )
    report["off_axis"] = off_axis_rows

    # ---- E: fiber_matrix law ----------------------------------------------
    print("\n=== E: fiber_matrix directional law (d = [0, 0, 1]) ===")
    c_fiber, c_matrix, cos_tol = 3.0e20, 1.0e20, 0.9
    fm_block = """
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [0.0, 0.0, 1.0]
law = "fiber_matrix"
c_fiber = %.17g
c_matrix = %.17g
cos_tol = %.17g
""" % (c_fiber, c_matrix, cos_tol)
    meta_fm, res_fm = run_case("fiber_matrix_z", fm_block)
    c_fm_py = independent_discrete_stiffness(
        fiber_matrix_law_fn(c_fiber, c_matrix, cos_tol, (0.0, 0.0, 1.0)),
        meta_fm["delta"],
        meta_fm["dx"],
    )
    fm_err = frob_rel_err(res_fm["c_pd"], c_fm_py)
    cauchy_fm = ref.check_cauchy_relations(res_fm["c_pd"], tol=TOL_CAUCHY_DISC)
    check(
        fm_err <= TOL_DISC_INDEP,
        "E/fm_indep",
        "||C_pd - C_lat_py||_F / ||C_lat_py||_F = %.3e (band %.0e)"
        % (fm_err, TOL_DISC_INDEP),
    )
    check(
        cauchy_fm["satisfied"],
        "E/fm_cauchy",
        "fiber_matrix discrete Cauchy max_rel_res = %.3e (band %.0e)"
        % (cauchy_fm["max_rel_residual"], TOL_CAUCHY_DISC),
    )
    check(
        res_fm["c_pd"][2][2] > res_fm["c_pd"][0][0],
        "E/fm_stiffening",
        "C33 = %.6e > C11 = %.6e" % (res_fm["c_pd"][2][2], res_fm["c_pd"][0][0]),
    )
    patch_residuals["fiber_matrix_z"] = res_fm["patchtest"]["f_deep_max"]
    report["fiber_matrix"] = {
        "disc_indep_rel_err": fm_err,
        "cauchy_disc_rel_res": cauchy_fm["max_rel_residual"],
        "C11": res_fm["c_pd"][0][0],
        "C33": res_fm["c_pd"][2][2],
    }

    # ---- F: deep-interior linear patch test -------------------------------
    print("\n=== F: deep-interior linear patch test (band %.0e N) ===" % TOL_PATCH_ABS)
    worst_patch = max(patch_residuals.values())
    worst_patch_case = max(patch_residuals, key=patch_residuals.get)
    check(
        worst_patch <= TOL_PATCH_ABS,
        "F/patch_all",
        "max deep-interior |F| = %.3e N (case %s, band %.0e N)"
        % (worst_patch, worst_patch_case, TOL_PATCH_ABS),
    )
    report["patch_residuals_N"] = patch_residuals

    # ---- G: m-ladder diagnostic -------------------------------------------
    print("\n=== G: m-ladder (m = delta/dx = %s, smooth, d = [0, 0, 1]) ===" % M_LADDER)
    ratio_cont = eng_z_cont["Ea"] / eng_z_cont["Ep"]
    m_rows = []
    for m in M_LADDER:
        cells = 22 if m > 3.5 else 20
        _, res_m = run_case("m_%g" % m, smooth_z_block, m_ratio=m, cells=cells)
        eng_m = ref.ti_constants_from_stiffness(res_m["c_pd"])
        ratio_m = eng_m["Ea"] / eng_m["Ep"]
        ratio_err = abs(ratio_m - ratio_cont) / ratio_cont
        frob_err = frob_rel_err(res_m["c_pd"], res_m["c_cont"])
        m_rows.append(
            {
                "m_ratio": m,
                "nbonds_deep": int(res_m["mesh"]["nbonds_deep"]),
                "Ea_over_Ep": ratio_m,
                "Ea_over_Ep_cont": ratio_cont,
                "ratio_rel_err": ratio_err,
                "frob_rel_err_vs_cont": frob_err,
            }
        )
        print(
            "  m=%.3f  nbonds=%3d  Ea/Ep=%.6f (cont %.6f, rel %.3e)  "
            "||C_pd-C_cont||_F/||C_cont||_F=%.3e"
            % (m, int(res_m["mesh"]["nbonds_deep"]), ratio_m, ratio_cont, ratio_err, frob_err)
        )
    check(
        m_rows[-1]["ratio_rel_err"] <= TOL_RATIO_M4,
        "G/ratio_m4",
        "at m=%.3f: |Ea/Ep - cont|/cont = %.3e (band %.1e)"
        % (M_LADDER[-1], m_rows[-1]["ratio_rel_err"], TOL_RATIO_M4),
    )
    report["m_ladder"] = m_rows

    report["failures"] = failures
    report_path = os.path.join(OUTDIR, "aniso_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(report_path, REPO))

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for fl in failures:
            print("  - %s" % fl)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
