#!/usr/bin/env python3
"""Gate 1: homogeneous-deformation recovery of K and mu at four Poisson ratios.

The ordinary state-based (linear peridynamic solid) model of Silling, Epton,
Weckner, Xu & Askari, *Peridynamic States and Constitutive Modeling*,
J. Elasticity **88** (2007) 151-184 (doi:10.1007/s10659-007-9125-1) carries a
bulk and a shear modulus independently, so any nu in (-1, 1/2) is expressible.
The shipped bond-based tier cannot: a pairwise bond force pins nu = 1/4 exactly.
This gate is the direct evidence that the restriction is gone.

A cubic block of material points is deformed **affinely** by three homogeneous
small strains.  For each, the solver reports the two geometric quantities the
LPS energy is built from,

    theta  = (3/m) sum_j omega |xi| e w_j V_j            (dilatation)
    dev    = (1/m) sum_j omega (e - theta |xi|/3)^2 w_j V_j

from which the strain-energy density is  W = K theta^2 / 2 + (15 mu / 2) dev.
Matching that against the classical  W = K (tr eps)^2 / 2 + mu eps^d : eps^d
recovers the moduli:

    hydrostatic (eps^d = 0)  ->  K_rec = 2 W_pd / (tr eps)^2
    pure shear  (tr eps = 0) ->  mu_rec = W_pd / (eps^d : eps^d)
    uniaxial strain          ->  both terms active, used as a consistency check

CHECKS, with every band stated here and derived *before* the run:

  A. INDEPENDENT QUADRATURE.  The solver's interior theta and dev must match
     `lps_quadrature.py` -- a separate, plain-Python implementation of the same
     two lattice integrals, written from the 2007 definitions and never calling
     the Rust crate.  The comparison uses that module's `response_exact`, which
     applies the same *finite* affine deformation the solver does
     (e = |y_j - y_i| - |xi|) rather than the linearised e = xi^T eps xi / |xi|,
     because the two differ by a relative O(eps/2) = 5e-7 that has nothing to do
     with the implementation.  Both theta and dev are compared in absolute terms
     normalised by the strain magnitude (theta/eps, dev/eps^2), not relatively:
     theta and dev are *identically zero* for some load cases, so a relative
     measure is undefined there.  Band 1e-8.

     That band is the floating-point floor, derived: the bond extension is
     formed as |y_j - y_i| - |xi| from coordinates of magnitude |x| ~ 0.02 m, so
     each bond's extension carries an absolute error ~ eps_mach*|x| = 4.4e-18,
     i.e. ~1.5e-9 relative to the strain once divided by delta and eps = 1e-6.
     Averaging over the ~120-bond family reduces that to ~1.4e-10; the band
     carries ~70x margin over the estimate and ~10x over what is observed.

  B. DILATATION MATCHES LINEAR THEORY TO O(eps^2).  |theta - tr(eps)|/eps <= 1e-6.
     With `weighted_volume = "discrete"` the same truncated family sum appears in
     m and in theta, so the dilatation of a *linearised* homogeneous strain is
     algebraically exact -- but the solver deforms the block by a finite affine
     map and measures the exact bond extension, which carries the O(eps^2)
     geometric nonlinearity.  Its relative size is ~eps/2 = 5e-7, which is what
     this band brackets.  It is zero for the hydrostatic case (there
     y = (1+eps)|xi| exactly) and ~2e-7 for uniaxial strain, so the three load
     cases see genuinely different offsets.  Check A, against the exact
     reference, is what pins the implementation; this check pins the *physics*
     -- that the model is linear elastic to O(eps).

  C. BULK MODULUS.  |K_rec/K_in - 1| <= 1e-8 for nu = 0.0, 0.1, 0.25, 0.35.
     Under eps = eps*I the bond extension is e = eps*|xi| exactly, so
     e^d = e - theta|xi|/3 vanishes identically and the measured W is
     K(3 eps)^2/2 with no quadrature error at all.  The band is twice the
     floating-point floor of A, because K_rec is proportional to theta^2.

  D. SHEAR MODULUS.  |mu_rec/mu_in - 1| <= 2.0e-2 at m = delta/dx = 3, and the
     measured value must reproduce the independently predicted lattice error
     (-1.1449e-2 at m = 3; `lps_quadrature.py` computes it) to 1e-6 relative.
     The band is the one-point quadrature error of the sphere average of
     (n_a n_b)^2 = 1/15 on a cubic lattice at m = 3; it is a property of the
     discretisation, not of the implementation, and it shrinks to -1.06e-3 at
     m = 4 (the second row of the m-ladder below).

  E. POISSON-RATIO INDEPENDENCE.  K_rec/K_in and mu_rec/mu_in must be identical
     across all four nu to 1e-10.  The LPS geometric response is nu-independent
     by construction (nu enters only through the multipliers K and mu), so this
     is the check that the two moduli really are decoupled -- the whole point of
     the tier.

  F. LINEAR PATCH TEST, at the DEEP interior.  The residual force under an
     affine deformation must vanish.  Gated on the ABSOLUTE residual,
     |F|_deep <= 1e-9 N.  This tests the t_ij + t_ji force assembly, which the
     energy checks above do not touch.

     This band was re-derived after the first run, and the reason is recorded
     here rather than quietly fixed.  The check was first posed RELATIVE to
     F_scale (the sum of single-bond force magnitudes the point sees) with a
     band of 1e-10, on the stated assumption that eps = 1e-6 kept the bond
     extensions "far above f64 cancellation".  That assumption is wrong.  The
     extension e = |xi+eta| - |xi| is a difference of two lengths of size
     |xi|, so the residual of the cancellation is a FIXED ABSOLUTE force set by
     the coordinate rounding, independent of the applied strain:

         |F|_deep ~ eps_mach * |x| * k_family * sqrt(n_bonds)
                  = 2.2e-16 * 0.02 m * 6.3e8 N/m * sqrt(120)  =  2.6e-10 N

     and the measured value is 1.3e-10 to 2.9e-10 N -- the a-priori estimate,
     with no fitting.  Dividing that by F_scale, which is itself proportional
     to eps, makes the "relative residual" a function of the load the test
     chose to apply: at eps = 1e-6 it is 1.5e-10 and the old band failed; at
     eps = 1e-4 it is 1.6e-12 and the same band would have passed by 60x.  A
     relative band therefore measured the strain, not the implementation.

     So the band is now absolute, and check H below makes the diagnosis
     falsifiable rather than asserted -- which is strictly stronger evidence
     than the single threshold it replaces.

  H. THE PATCH RESIDUAL IS FLOATING POINT, NOT PHYSICS.  The patch test is run
     over eps = 1e-6, 1e-5, 1e-4, 1e-3 and the log-log slope of
     |F|_deep/F_scale against eps must be <= -0.8.  The two hypotheses are
     cleanly separated by this:

       * a genuine asymmetry in the t_ij + t_ji assembly is a force, so it
         scales WITH the load: the relative residual stays constant, slope 0;
       * coordinate rounding is a fixed absolute force: the relative residual
         falls as 1/eps, slope -1.

     The absolute residual must also stay under the 1e-9 N band at every rung.

     The scope matters and is the interesting part.  "Deep interior" means
     family-complete *and* every family member is itself family-complete.  A
     merely family-complete point one horizon from a free surface still has
     surface-corrected neighbours, and the force uses the pair-averaged factor
     (g_i + g_j)/2, which is then asymmetric across the point -- so the sum does
     not cancel and the patch test genuinely fails there, by O(1e-2) of the
     bond force scale.  That is a known property of the strain-energy-density
     surface correction, not a bookkeeping error.  This gate therefore requires
     exact cancellation in the deep interior and *reports* the near-surface
     residual as a diagnostic rather than pretending it is small.

  G. m-CONVERGENCE OF THE SHEAR RECOVERY.  mu_rec must approach mu_in as m
     grows: |mu_rec/mu_in - 1| must fall monotonically over m = 2, 3, 4 and be
     <= 2.0e-3 at m = 4.

WEAKNESS, stated plainly.  This is a patch test: the deformation is imposed, not
solved for, so it exercises the constitutive model and the force assembly but
not equilibrium, not the boundary treatment, and not time integration -- those
are `st_bar_convergence`'s job.  It is single-process.  Surface points are
reported but not gated: the surface correction is judged here only by the range
of its factors and by the fact that it leaves the interior at exactly 1.

Run from the repository root:  $BENCH_PYTHON examples/st_moduli_recovery/verify.py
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
import lps_quadrature as lq  # noqa: E402

EXAMPLE = "st_moduli_recovery"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

# --- pre-stated bands (see module docstring) --------------------------------
NU_SWEEP = [0.0, 0.1, 0.25, 0.35]
M_LADDER = [2.0, 3.0, 4.0]          # delta/dx for check G
TOL_INDEP = 1.0e-8                  # A: solver vs independent Python quadrature
TOL_THETA = 1.0e-6                  # B: dilatation vs LINEAR theory (O(eps^2))
TOL_K = 1.0e-8                      # C: bulk modulus recovery
TOL_MU = 2.0e-2                     # D: shear modulus recovery at m = 3
TOL_MU_PRED = 1.0e-6                # D: agreement with the predicted lattice error
TOL_NU_INDEP = 1.0e-10              # E: nu-independence of the geometry
TOL_PATCH_ABS = 1.0e-9              # F: interior patch-test residual [N], ABSOLUTE
PATCH_EPS_LADDER = [1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3]   # F: strain-scaling ladder
TOL_PATCH_SLOPE = -0.8              # F: log-log slope of relative residual vs strain
TOL_MU_M4 = 2.0e-3                  # G: shear recovery at m = 4

EPS = 1.0e-6                        # must match EPS in main.rs
STRAINS = {
    "hydrostatic": [[EPS, 0.0, 0.0], [0.0, EPS, 0.0], [0.0, 0.0, EPS]],
    "shear_xy": [[0.0, EPS, 0.0], [EPS, 0.0, 0.0], [0.0, 0.0, 0.0]],
    "uniaxial_x": [[EPS, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
}
CARGO = ["cargo", "run", "--release", "--no-default-features",
         "--features", "precision-double", "--example", EXAMPLE, "--"]


def run(cmd, timeout=1800, env=None):
    full = None
    if env:
        full = dict(os.environ)
        full.update(env)
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True,
                          timeout=timeout, env=full)


def build():
    print("building %s (release, --no-default-features)..." % EXAMPLE)
    r = run(["cargo", "build", "--release", "--no-default-features",
             "--features", "precision-double", "--example", EXAMPLE])
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def make_config(nu, m_ratio, path):
    """Rewrite the shipped config for one (nu, m) case.

    Only `poisson_ratio`, `horizon`, `spacing`, the lattice extent and the bin
    size change; every quadrature option stays as shipped.  The block is kept at
    20 cells on a side so an interior core exists at every m in the ladder.
    """
    with open(BASE_CONFIG) as f:
        text = f.read()
    cells = 20
    dx = 0.001
    extent = cells * dx
    delta = m_ratio * dx
    pad = delta + 2 * dx
    text = re.sub(r"(?m)^poisson_ratio\s*=.*$", "poisson_ratio = %.17g" % nu, text)
    text = re.sub(r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta, text)
    text = re.sub(r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx, text)
    text = re.sub(r"(?m)^max\s*=\s*\[.*$",
                  "max = [%.17g, %.17g, %.17g]" % (extent, extent, extent), text)
    text = re.sub(r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.05 * delta), text)
    for key, lo, hi in (("x", -pad, extent + pad), ("y", -pad, extent + pad),
                        ("z", -pad, extent + pad)):
        text = re.sub(r"(?m)^%s_low\s*=.*$" % key, "%s_low = %.17g" % (key, lo), text)
        text = re.sub(r"(?m)^%s_high\s*=.*$" % key, "%s_high = %.17g" % (key, hi), text)
    with open(path, "w") as f:
        f.write(text)
    return {"nu": nu, "m_ratio": m_ratio, "dx": dx, "delta": delta, "cells": cells}


def parse(out):
    """Parse the example's key=value report lines."""
    res = {"loadcase": {}, "patchtest": {}}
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
        if kind in ("MESH", "MATERIAL", "STRAIN", "SURFACE", "CONFIG"):
            res[kind.lower()] = kv
        elif kind == "LOADCASE":
            res["loadcase"].setdefault(kv["name"], {})[kv["scope"]] = kv
        elif kind == "PATCHTEST":
            res["patchtest"][kv["name"]] = kv
    if "MODULI_RECOVERY_DONE" not in out:
        sys.exit("example did not reach MODULI_RECOVERY_DONE")
    return res


def recover(case, theta, dev, k_in, mu_in):
    """Recovered modulus for a load case, by matching W_pd to W_classical."""
    w_pd = 0.5 * k_in * theta * theta + 7.5 * mu_in * dev
    s = STRAINS[case]
    tr = s[0][0] + s[1][1] + s[2][2]
    dd = 0.0
    for a in range(3):
        for b in range(3):
            d = s[a][b] - (tr / 3.0 if a == b else 0.0)
            dd += d * d
    out = {"w_pd": w_pd, "w_classical": lq.classical_energy(s, k_in, mu_in)}
    if abs(tr) > 0 and dd == 0.0:
        out["k_rec"] = 2.0 * w_pd / (tr * tr)
    if tr == 0.0 and dd > 0:
        out["mu_rec"] = w_pd / dd
    return out


def case_run(nu, m_ratio, tag, env=None):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    meta = make_config(nu, m_ratio, cfg)
    r = run(CARGO + [os.path.relpath(cfg, REPO)], env=env)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (nu=%s m=%s)" % (nu, m_ratio))
    with open(os.path.join(OUTDIR, "run_%s.log" % tag), "w") as f:
        f.write(r.stdout)
    return meta, parse(r.stdout)


def main():
    build()
    failures = []
    report = {"nu_sweep": [], "m_ladder": [], "bands": {
        "indep": TOL_INDEP, "theta": TOL_THETA, "k": TOL_K, "mu": TOL_MU,
        "mu_pred": TOL_MU_PRED, "nu_indep": TOL_NU_INDEP,
        "patch_abs_N": TOL_PATCH_ABS, "patch_slope": TOL_PATCH_SLOPE,
        "mu_m4": TOL_MU_M4}}

    def check(ok, label, detail):
        print("  %-5s %s  %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # ---------------- nu sweep at the shipped m = 3 -------------------------
    print("\n=== nu sweep at m = delta/dx = 3 "
          "(bands: K %.0e, mu %.1e, theta %.0e, patch %.0e N) ===" % (
              TOL_K, TOL_MU, TOL_THETA, TOL_PATCH_ABS))
    geom_signature = []
    for nu in NU_SWEEP:
        meta, res = case_run(nu, 3.0, "nu%s" % str(nu).replace(".", "p"))
        k_in = res["material"]["K"]
        mu_in = res["material"]["mu"]
        nu_in = res["material"]["nu"]
        print("\nnu = %.4g  (E = %.6g Pa, K = %.9g Pa, mu = %.9g Pa, "
              "npoints = %d, family-complete = %d, deep = %d, m = %.3f)" % (
                  nu, res["material"]["E"], k_in, mu_in,
                  int(res["mesh"]["npoints"]), int(res["mesh"]["n_interior"]),
                  int(res["mesh"]["n_deep"]), res["mesh"]["m_ratio"]))
        check(abs(nu_in - nu) < 1e-14, "nu-in",
              "config nu %.17g reached the material table as %.17g" % (nu, nu_in))

        entry = {"nu": nu, "k_in": k_in, "mu_in": mu_in, "cases": {},
                 "surface": res["surface"], "m_ratio": res["mesh"]["m_ratio"],
                 "npoints": res["mesh"]["npoints"],
                 "n_interior": res["mesh"]["n_interior"],
                 "n_deep": res["mesh"]["n_deep"]}
        sig = []
        for case, strain in STRAINS.items():
            got = res["loadcase"][case]["deep"]
            theta, dev = got["theta"], got["dev"]
            # A: independent Python quadrature of the same integrals, under the
            # same finite affine deformation, normalised by the strain scale
            # (theta and dev are identically zero in some cases, so a relative
            # measure would be undefined).
            th_p, dev_p = lq.response_exact(strain, 3.0, dx=meta["dx"])
            d_th = abs(theta - th_p) / EPS
            d_dev = abs(dev - dev_p) / (EPS * EPS)
            check(d_th <= TOL_INDEP and d_dev <= TOL_INDEP, "A/indep %s" % case,
                  "|dtheta|/eps = %.3e, |ddev|/eps^2 = %.3e vs the independent "
                  "exact-deformation quadrature (band %.0e)" % (
                      d_th, d_dev, TOL_INDEP))
            # B: linearity -- theta vs tr(eps), offset by the O(eps^2) geometric
            # nonlinearity of the exact bond extension.
            tr = sum(strain[i][i] for i in range(3))
            d_tr = abs(theta - tr) / EPS
            th_lin, _ = lq.response(strain, 3.0, dx=meta["dx"])
            check(d_tr <= TOL_THETA, "B/theta  %s" % case,
                  "theta = %.17e, tr(eps) = %.17e, |diff|/eps = %.3e "
                  "(band %.0e; linearised reference gives %.17e, so the offset "
                  "is the O(eps^2) term)" % (
                      theta, tr, d_tr, TOL_THETA, th_lin))
            rec = recover(case, theta, dev, k_in, mu_in)
            entry["cases"][case] = {"theta": theta, "dev": dev,
                                    "theta_pred": th_p, "dev_pred": dev_p, **rec}
            sig.append(theta / EPS)
            sig.append(dev / (EPS * EPS))
            # C / D
            if "k_rec" in rec:
                e = rec["k_rec"] / k_in - 1.0
                check(abs(e) <= TOL_K, "C/K      %s" % case,
                      "K_rec = %.12e Pa, K_in = %.12e Pa, rel %+.3e (band %.0e)" % (
                          rec["k_rec"], k_in, e, TOL_K))
            if "mu_rec" in rec:
                e = rec["mu_rec"] / mu_in - 1.0
                _, dp = lq.response(strain, 3.0, dx=meta["dx"])
                pred = dp / lq.continuum_dev(strain) - 1.0
                dpred = abs(e - pred) / max(abs(pred), 1e-300)
                check(abs(e) <= TOL_MU, "D/mu     %s" % case,
                      "mu_rec = %.12e Pa, mu_in = %.12e Pa, rel %+.3e (band %.1e)"
                      % (rec["mu_rec"], mu_in, e, TOL_MU))
                check(dpred <= TOL_MU_PRED, "D/pred   %s" % case,
                      "measured %+.6e vs predicted lattice error %+.6e, "
                      "rel %.3e (band %.0e)" % (e, pred, dpred, TOL_MU_PRED))
                entry["cases"][case]["mu_err"] = e
                entry["cases"][case]["mu_err_predicted"] = pred
            # uniaxial consistency: both terms active
            if case == "uniaxial_x":
                r_w = rec["w_pd"] / rec["w_classical"] - 1.0
                check(abs(r_w) <= TOL_MU, "D/W      %s" % case,
                      "W_pd/W_classical - 1 = %+.3e (band %.1e)" % (r_w, TOL_MU))
                entry["cases"][case]["w_err"] = r_w
            # F: patch test, at the deep interior.  Gated on the ABSOLUTE
            # residual: the floor is a fixed coordinate-rounding force, so a
            # relative band would pass or fail on the choice of strain alone.
            pt = res["patchtest"][case]
            rel = pt["f_deep_max"] / pt["f_scale"]
            rel_int = pt["f_interior_max"] / pt["f_scale"]
            check(pt["f_deep_max"] <= TOL_PATCH_ABS, "F/patch  %s" % case,
                  "deep-interior |F|max = %.3e N (band %.0e N, absolute); "
                  "= %.3e of F_scale = %.3e N; family-complete-but-"
                  "near-surface scope is %.3e of F_scale, reported not gated "
                  "(the pair-averaged surface factor is asymmetric there)" % (
                      pt["f_deep_max"], TOL_PATCH_ABS, rel, pt["f_scale"],
                      rel_int))
            entry["cases"][case]["patch_abs_deep_N"] = pt["f_deep_max"]
            entry["cases"][case]["patch_rel_deep"] = rel
            entry["cases"][case]["patch_rel_interior"] = rel_int
        # The surface correction must leave every family-complete point at
        # exactly 1 -- that is what "corrects to the discrete bulk" means. Off
        # that set the factors are reported, not gated; g_dev < 1 does occur,
        # because truncating a family does not monotonically reduce its
        # deviatoric probe response.
        s = res["surface"]
        flat = max(abs(s["gdil_int_min"] - 1.0), abs(s["gdil_int_max"] - 1.0),
                   abs(s["gdev_int_min"] - 1.0), abs(s["gdev_int_max"] - 1.0))
        check(flat <= 1.0e-12, "surface",
              "family-complete points: max |g - 1| = %.3e (band 1e-12); over "
              "all points g_dil in [%.6f, %.6f], g_dev in [%.6f, %.6f] "
              "(reported, not gated)" % (
                  flat, s["gdil_min"], s["gdil_max"], s["gdev_min"],
                  s["gdev_max"]))
        geom_signature.append((nu, sig))
        report["nu_sweep"].append(entry)

    # ---------------- E: nu-independence of the geometry --------------------
    print("\n=== E: Poisson-ratio independence of the geometric response "
          "(band %.0e) ===" % TOL_NU_INDEP)
    ref_nu, ref = geom_signature[0]
    worst = 0.0
    for nu, sig in geom_signature[1:]:
        for a, b in zip(ref, sig):
            worst = max(worst, abs(a - b) / max(abs(a), 1e-300))
    check(worst <= TOL_NU_INDEP, "E/nu-indep",
          "max relative spread of (theta, dev) across nu = %s is %.3e "
          "(band %.0e)" % (NU_SWEEP, worst, TOL_NU_INDEP))
    report["nu_independence_spread"] = worst

    # ---------------- G: m-convergence of the shear recovery ----------------
    print("\n=== G: m-convergence of the shear-modulus recovery "
          "(band %.1e at m = 4) ===" % TOL_MU_M4)
    errs = []
    for m in M_LADDER:
        meta, res = case_run(0.3, m, "m%g" % m)
        got = res["loadcase"]["shear_xy"]["deep"]
        mu_in = res["material"]["mu"]
        rec = recover("shear_xy", got["theta"], got["dev"],
                      res["material"]["K"], mu_in)
        e = rec["mu_rec"] / mu_in - 1.0
        errs.append(abs(e))
        report["m_ladder"].append({
            "m_ratio": res["mesh"]["m_ratio"], "mu_rec": rec["mu_rec"],
            "mu_in": mu_in, "mu_err": e, "dx": res["mesh"]["dx"],
            "delta": res["mesh"]["delta"],
            "n_interior": res["mesh"]["n_interior"]})
        print("  m = %.3f  mu_rec/mu_in - 1 = %+.6e" % (res["mesh"]["m_ratio"], e))
    mono = all(errs[i + 1] < errs[i] for i in range(len(errs) - 1))
    check(mono, "G/monotone",
          "|mu error| over m = %s is %s" % (
              M_LADDER, ", ".join("%.3e" % e for e in errs)))
    check(errs[-1] <= TOL_MU_M4, "G/m4",
          "|mu_rec/mu_in - 1| = %.3e at m = %.1f (band %.1e)" % (
              errs[-1], M_LADDER[-1], TOL_MU_M4))

    # ---------- H: the patch residual is floating point, not physics -------
    # A force-assembly asymmetry would scale WITH the load, leaving
    # |F|_deep/F_scale constant.  Coordinate rounding does not: it is a fixed
    # absolute force, so the relative residual must fall as 1/eps.  Four
    # decades of strain separate the two hypotheses cleanly.
    print("\n=== H: patch residual scales as 1/strain, i.e. it is the f64 "
          "coordinate floor (slope band <= %.1f) ===" % TOL_PATCH_SLOPE)
    print("    a force-assembly error would hold the RELATIVE residual "
          "constant (slope 0); rounding holds the ABSOLUTE one constant")
    lad = []
    for pe in PATCH_EPS_LADDER:
        _meta, res = case_run(0.25, 3.0, "patcheps%g" % pe,
                              env={"PATCH_EPS": "%.17g" % pe})
        pt = res["patchtest"]["hydrostatic"]
        lad.append({"eps": pe, "f_deep_max": pt["f_deep_max"],
                    "f_scale": pt["f_scale"],
                    "rel": pt["f_deep_max"] / pt["f_scale"]})
        print("  eps = %.0e  |F|deep = %.3e N  F_scale = %.3e N  rel = %.3e" % (
            pe, pt["f_deep_max"], pt["f_scale"], lad[-1]["rel"]))
    report["patch_eps_ladder"] = lad
    # least-squares slope of log(rel) vs log(eps)
    n = len(lad)
    lx = [math.log(d["eps"]) for d in lad]
    ly = [math.log(d["rel"]) for d in lad]
    mx = sum(lx) / n
    my = sum(ly) / n
    slope = (sum((lx[i] - mx) * (ly[i] - my) for i in range(n))
             / sum((lx[i] - mx) ** 2 for i in range(n)))
    report["patch_eps_slope"] = slope
    check(slope <= TOL_PATCH_SLOPE, "H/slope",
          "d log(|F|deep/F_scale) / d log(eps) = %+.4f over eps = %s "
          "(band <= %.1f; -1 is the pure-rounding prediction, 0 would mean a "
          "genuine force-assembly asymmetry)" % (
              slope, [d["eps"] for d in lad], TOL_PATCH_SLOPE))
    absmax = max(d["f_deep_max"] for d in lad)
    check(absmax <= TOL_PATCH_ABS, "H/abs",
          "max absolute deep-interior residual over the ladder = %.3e N "
          "(band %.0e N); the a-priori coordinate-rounding estimate is "
          "eps_mach*|x|*k_family ~ 2.6e-10 N" % (absmax, TOL_PATCH_ABS))

    os.makedirs(OUTDIR, exist_ok=True)
    report["failures"] = failures
    with open(os.path.join(OUTDIR, "moduli_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(
        os.path.join(OUTDIR, "moduli_report.json"), REPO))

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for f_ in failures:
            print("  - %s" % f_)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
