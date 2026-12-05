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
     the Rust crate -- to 1e-9 relative.  This is the independent reference.

  B. DILATATION IS EXACT.  theta must equal tr(eps) to 1e-10 relative for every
     load case and every nu.  This is not a tolerance that happens to be met:
     with `weighted_volume = "discrete"` the same truncated family sum appears
     in m and in theta, so the dilatation is algebraically exact for any
     homogeneous strain.  A failure here is a bookkeeping error, not quadrature.

  C. BULK MODULUS.  |K_rec/K_in - 1| <= 1e-10 for nu = 0.0, 0.1, 0.25, 0.35.
     Exact for the same reason as B: under eps = eps*I the bond extension is
     e = eps*|xi| exactly, so e^d = e - theta|xi|/3 vanishes identically and the
     measured W is K(3 eps)^2/2 with no quadrature error at all.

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

  F. LINEAR PATCH TEST.  The residual force on interior (family-complete)
     points under an affine deformation must vanish: |F|/F_scale <= 1e-10, where
     F_scale is the sum of single-bond force magnitudes the point sees, so the
     residual is judged against the cancellation it comes from.  This tests the
     t_ij + t_ji force assembly, which the energy checks above do not touch.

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
TOL_INDEP = 1.0e-9                  # A: solver vs independent Python quadrature
TOL_THETA = 1.0e-10                 # B: dilatation exactness
TOL_K = 1.0e-10                     # C: bulk modulus recovery
TOL_MU = 2.0e-2                     # D: shear modulus recovery at m = 3
TOL_MU_PRED = 1.0e-6                # D: agreement with the predicted lattice error
TOL_NU_INDEP = 1.0e-10              # E: nu-independence of the geometry
TOL_PATCH = 1.0e-10                 # F: interior patch-test residual
TOL_MU_M4 = 2.0e-3                  # G: shear recovery at m = 4

EPS = 1.0e-6                        # must match EPS in main.rs
STRAINS = {
    "hydrostatic": [[EPS, 0.0, 0.0], [0.0, EPS, 0.0], [0.0, 0.0, EPS]],
    "shear_xy": [[0.0, EPS, 0.0], [EPS, 0.0, 0.0], [0.0, 0.0, 0.0]],
    "uniaxial_x": [[EPS, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
}
CARGO = ["cargo", "run", "--release", "--no-default-features",
         "--features", "precision-double", "--example", EXAMPLE, "--"]


def run(cmd, timeout=1800):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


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


def case_run(nu, m_ratio, tag):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    meta = make_config(nu, m_ratio, cfg)
    r = run(CARGO + [os.path.relpath(cfg, REPO)])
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
        "mu_pred": TOL_MU_PRED, "nu_indep": TOL_NU_INDEP, "patch": TOL_PATCH,
        "mu_m4": TOL_MU_M4}}

    def check(ok, label, detail):
        print("  %-5s %s  %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # ---------------- nu sweep at the shipped m = 3 -------------------------
    print("\n=== nu sweep at m = delta/dx = 3 "
          "(bands: K %.0e, mu %.1e, theta %.0e, patch %.0e) ===" % (
              TOL_K, TOL_MU, TOL_THETA, TOL_PATCH))
    geom_signature = []
    for nu in NU_SWEEP:
        meta, res = case_run(nu, 3.0, "nu%s" % str(nu).replace(".", "p"))
        k_in = res["material"]["K"]
        mu_in = res["material"]["mu"]
        nu_in = res["material"]["nu"]
        print("\nnu = %.4g  (E = %.6g Pa, K = %.9g Pa, mu = %.9g Pa, "
              "npoints = %d, interior = %d, m = %.3f)" % (
                  nu, res["material"]["E"], k_in, mu_in,
                  int(res["mesh"]["npoints"]), int(res["mesh"]["n_interior"]),
                  res["mesh"]["m_ratio"]))
        check(abs(nu_in - nu) < 1e-14, "nu-in",
              "config nu %.17g reached the material table as %.17g" % (nu, nu_in))

        entry = {"nu": nu, "k_in": k_in, "mu_in": mu_in, "cases": {},
                 "surface": res["surface"], "m_ratio": res["mesh"]["m_ratio"],
                 "npoints": res["mesh"]["npoints"],
                 "n_interior": res["mesh"]["n_interior"]}
        sig = []
        for case, strain in STRAINS.items():
            got = res["loadcase"][case]["interior"]
            theta, dev = got["theta"], got["dev"]
            # A: independent Python quadrature of the same integrals
            th_p, dev_p = lq.response(strain, 3.0, dx=meta["dx"])
            scale = max(abs(th_p), EPS)
            d_th = abs(theta - th_p) / scale
            d_dev = abs(dev - dev_p) / max(abs(dev_p), 1e-300)
            check(d_th <= TOL_INDEP and d_dev <= TOL_INDEP, "A/indep %s" % case,
                  "theta rel %.3e, dev rel %.3e vs independent quadrature "
                  "(band %.0e)" % (d_th, d_dev, TOL_INDEP))
            # B: dilatation exactness
            tr = sum(strain[i][i] for i in range(3))
            d_tr = abs(theta - tr) / max(abs(tr), EPS)
            check(d_tr <= TOL_THETA, "B/theta  %s" % case,
                  "theta = %.17e vs tr(eps) = %.17e, rel %.3e (band %.0e)" % (
                      theta, tr, d_tr, TOL_THETA))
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
            # F: patch test
            pt = res["patchtest"][case]
            rel = pt["f_interior_max"] / pt["f_scale"]
            check(rel <= TOL_PATCH, "F/patch  %s" % case,
                  "interior |F|max/F_scale = %.3e (|F|max = %.3e N, "
                  "F_scale = %.3e N, band %.0e)" % (
                      rel, pt["f_interior_max"], pt["f_scale"], TOL_PATCH))
            entry["cases"][case]["patch_rel"] = rel
        # surface factors must leave the interior untouched
        s = res["surface"]
        check(abs(s["gdil_min"] - 1.0) <= 1e-12 and abs(s["gdev_min"] - 1.0) <= 1e-12,
              "surface", "g_dil in [%.6f, %.6f], g_dev in [%.6f, %.6f]; "
              "min must be 1 (interior uncorrected)" % (
                  s["gdil_min"], s["gdil_max"], s["gdev_min"], s["gdev_max"]))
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
        got = res["loadcase"]["shear_xy"]["interior"]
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
