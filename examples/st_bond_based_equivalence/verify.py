#!/usr/bin/env python3
"""Gate 3 (regression): the state-based model at nu = 1/4 IS the bond-based one.

Adding a second constitutive tier must not move the first tier's numbers.  This
gate proves the stronger statement: configured to its reduction point, the new
ordinary state-based (LPS) force reproduces the shipped bond-based force *bond
for bond, point for point*, on the same point cloud, the same reference family
and the same integrator.

WHY IT MUST HOLD, algebraically.  At nu = 1/4,  K = 2E/3 and mu = 2E/5, so

    3K - 5mu = 2E - 2E = 0

and the LPS force state collapses from
    t = omega [ 3K (theta/m) |xi| + (15 mu / m) e^d ]
      = omega [ (3K - 5mu)(theta/m)|xi| + (15 mu / m) e ]
to  t = (15 mu / m) omega e, with no dilatation dependence at all.  With the
influence function omega = 1/|xi| the analytic weighted volume is m = pi delta^4
(Silling et al. 2007, J. Elasticity 88, 151-184), hence

    t_ij + t_ji = 30 mu e / (pi delta^4 |xi|)
                = (18 K_bb / (pi delta^4)) * s = c * s,   K_bb = 2E/3

which is exactly peri_bond's constant-micromodulus pairwise force.  This is an
identity, not an approximation, and it holds pointwise including at free
surfaces -- provided `weighted_volume = "analytic"` so that m is the closed form
rather than the truncated family sum.  That is what config.toml sets.

CHECKS, with every band stated here before the run:

  A. SOURCE REGRESSION.  `crates/peri_bond` must be byte-identical to the merge
     base with origin/main: the bond-based tier is not edited, so its results
     cannot have moved for any reason other than a substrate change.  Reported
     as a git diff, and skipped (not silently passed) if git is unavailable.

  B. ALGEBRAIC COEFFICIENT IDENTITY.  30 mu / (pi delta^4) computed from the
     configured E at nu = 1/4 must equal 18 K_bb / (pi delta^4) with
     K_bb = 2E/3, to 1e-15 relative.  Pure arithmetic, no simulation.

  C. EARLY FORCE FIELD.  After 5 steps, every point's force
     component from the two models must agree to 1e-12 relative to the largest
     force magnitude in the field.  This is the pointwise identity with no time
     accumulation: the two assemblies are algebraically equal but sum in a
     different order, so they differ only by floating-point association, which
     is O(n_bonds * 2^-52) ~ 1e-14 for a 120-bond family.  The 1e-12 band is
     ~100x that.

  D. TRAJECTORY REGRESSION.  Over 2000 velocity-Verlet steps of a pulled
     elastic bar, every reported digest quantity (kinetic energy, |u|_2, |u|_inf
     and |F|_2) must agree to 1e-9 relative, and the final per-point force field
     to 1e-9 relative.  The band is the single-evaluation band of C grown by the
     2000 steps over which association error can accumulate linearly in this
     non-chaotic linear-elastic system: 2000 * 1e-14 = 2e-11, so 1e-9 carries
     ~50x margin.  No value is widened after the fact; the measured numbers are
     printed next to the band.

WEAKNESS, stated plainly.  This is a *same-build* comparison: it shows the two
force models in this tree agree, and separately that peri_bond's source is
untouched, but it does not rebuild origin/main and diff numbers across commits.
It is single-process and purely elastic -- peri_state has no fracture model, so
the equivalence is not and cannot be claimed once bonds start breaking.  It
exercises one bar geometry, one horizon and one m = delta/dx = 3.

Run from the repository root:
  $BENCH_PYTHON examples/st_bond_based_equivalence/verify.py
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
EXAMPLE = "st_bond_based_equivalence"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

# --- pre-stated bands (see module docstring) --------------------------------
TOL_COEFF = 1.0e-15     # B: algebraic coefficient identity
EARLY_STEPS = 5         # C: "early" run -- few enough that accumulation is
                        # ~5 * 1e-14 = 5e-14, 20x inside the 1e-12 band. (1 step
                        # does not reach the example's end-of-run force dump.)
TOL_FORCE_1 = 1.0e-12   # C: early force field
TOL_TRAJ = 1.0e-9       # D: 2000-step trajectory and final force field

E_IN = 2.0e11           # Pa, must match config.toml
DELTA = 0.0015          # m, must match config.toml
CARGO = ["cargo", "run", "--release", "--no-default-features",
         "--features", "precision-double", "--example", EXAMPLE, "--"]


def run(cmd, env=None, timeout=2400):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True,
                          env=e, timeout=timeout)


def build():
    print("building %s (release, --no-default-features)..." % EXAMPLE)
    r = run(["cargo", "build", "--release", "--no-default-features",
             "--features", "precision-double", "--example", EXAMPLE])
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def make_config(steps, path):
    with open(BASE_CONFIG) as f:
        text = f.read()
    text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % steps, text)
    text = re.sub(r"(?m)^thermo\s*=.*$", "thermo = %d" % max(steps, 1), text)
    with open(path, "w") as f:
        f.write(text)


def run_model(model, cfg, tag):
    r = run(CARGO + [os.path.relpath(cfg, REPO)], env={"PERI_MODEL": model})
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s, %s)" % (model, tag))
    if "EQUIVALENCE_DONE" not in r.stdout:
        sys.exit("run did not reach EQUIVALENCE_DONE (%s, %s)" % (model, tag))
    with open(os.path.join(OUTDIR, "run_%s_%s.log" % (tag, model)), "w") as f:
        f.write(r.stdout)
    return r.stdout


def parse(out):
    digests, forces = {}, {}
    for line in out.splitlines():
        if line.startswith("DIGEST "):
            kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
            digests[int(kv["step"])] = {k: float(v) for k, v in kv.items()
                                        if k != "step"}
        elif line.startswith("FORCE "):
            p = line.split()
            forces[int(p[1])] = (float(p[2]), float(p[3]), float(p[4]))
    return digests, forces


def compare_forces(a, b, label, band, failures):
    assert set(a) == set(b), "tag sets differ for %s" % label
    scale = max((math.sqrt(sum(c * c for c in v)) for v in a.values()), default=0.0)
    if scale <= 0.0:
        failures.append("%s: force field is identically zero, nothing compared"
                        % label)
        print("  FAIL  %s  force field identically zero" % label)
        return float("nan"), scale
    worst, worst_tag = 0.0, None
    for tag in a:
        for k in range(3):
            d = abs(a[tag][k] - b[tag][k]) / scale
            if d > worst:
                worst, worst_tag = d, tag
    ok = worst <= band
    print("  %-5s %s  max |F_bond - F_state|/max|F| = %.3e at tag %s "
          "(max|F| = %.6e N, %d points, band %.0e)" % (
              "PASS" if ok else "FAIL", label, worst, worst_tag, scale,
              len(a), band))
    if not ok:
        failures.append("%s: %.3e > %.0e" % (label, worst, band))
    return worst, scale


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []
    report = {"bands": {"coeff": TOL_COEFF, "force_1step": TOL_FORCE_1,
                        "trajectory": TOL_TRAJ}}

    def check(ok, label, detail):
        print("  %-5s %s  %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # ---- A: peri_bond source regression -----------------------------------
    print("\n=== A: bond-based source is untouched ===")
    try:
        base = subprocess.run(["git", "merge-base", "HEAD", "origin/main"],
                              cwd=REPO, text=True, capture_output=True)
        if base.returncode != 0:
            raise RuntimeError(base.stderr.strip())
        base = base.stdout.strip()
        d = subprocess.run(["git", "diff", "--stat", base, "HEAD", "--",
                            "crates/peri_bond"], cwd=REPO, text=True,
                           capture_output=True)
        if d.returncode != 0:
            raise RuntimeError(d.stderr.strip())
        changed = d.stdout.strip()
        check(changed == "", "A/source",
              "crates/peri_bond vs merge-base %s: %s" % (
                  base[:12], changed if changed else "no change"))
        report["peri_bond_diff_vs_merge_base"] = changed
    except Exception as exc:  # noqa: BLE001
        print("  SKIP  A/source  git unavailable or no origin/main (%s); "
              "source regression NOT checked" % exc)
        report["peri_bond_diff_vs_merge_base"] = "SKIPPED: %s" % exc

    # ---- B: algebraic coefficient identity --------------------------------
    print("\n=== B: algebraic coefficient identity at nu = 1/4 ===")
    nu = 0.25
    k = E_IN / (3.0 * (1.0 - 2.0 * nu))
    mu = E_IN / (2.0 * (1.0 + nu))
    k_bb = 2.0 * E_IN / 3.0
    lhs = 30.0 * mu / (math.pi * DELTA ** 4)
    rhs = 18.0 * k_bb / (math.pi * DELTA ** 4)
    rel = abs(lhs - rhs) / rhs
    check(abs(3.0 * k - 5.0 * mu) / k <= TOL_COEFF, "B/3K-5mu",
          "(3K - 5mu)/K = %.3e at nu = 1/4 (band %.0e)" % (
              abs(3.0 * k - 5.0 * mu) / k, TOL_COEFF))
    check(rel <= TOL_COEFF, "B/c",
          "30mu/(pi d^4) = %.17e vs 18K_bb/(pi d^4) = %.17e, rel %.3e "
          "(band %.0e)" % (lhs, rhs, rel, TOL_COEFF))
    report["micromodulus"] = {"from_state": lhs, "from_bond": rhs, "rel": rel,
                              "K": k, "mu": mu, "K_bb": k_bb}

    build()

    # ---- C: single-evaluation force field ---------------------------------
    print("\n=== C: early force field (steps = %d, band %.0e) ==="
          % (EARLY_STEPS, TOL_FORCE_1))
    cfg1 = os.path.join(OUTDIR, "config_1step.toml")
    make_config(EARLY_STEPS, cfg1)
    _, f_bond = parse(run_model("bond", cfg1, "1step"))
    _, f_state = parse(run_model("state", cfg1, "1step"))
    worst1, scale1 = compare_forces(f_bond, f_state, "C/force1", TOL_FORCE_1,
                                    failures)
    report["early_force_field"] = {"worst_rel": worst1, "force_scale": scale1,
                                   "npoints": len(f_bond)}

    # ---- D: 2000-step trajectory ------------------------------------------
    print("\n=== D: 2000-step trajectory regression (band %.0e) ===" % TOL_TRAJ)
    cfg2 = os.path.join(OUTDIR, "config_full.toml")
    make_config(2000, cfg2)
    d_bond, ff_bond = parse(run_model("bond", cfg2, "full"))
    d_state, ff_state = parse(run_model("state", cfg2, "full"))
    steps = sorted(set(d_bond) & set(d_state))
    check(len(steps) >= 2 and set(d_bond) == set(d_state), "D/steps",
          "compared %d digest steps: %s" % (len(steps), steps))
    rows = []
    for st in steps:
        for q in ("ke", "u2", "umax", "f2"):
            a, b = d_bond[st][q], d_state[st][q]
            scale = max(abs(a), abs(b))
            rel = 0.0 if scale == 0.0 else abs(a - b) / scale
            rows.append({"step": st, "quantity": q, "bond": a, "state": b,
                         "rel": rel})
    worst = max(rows, key=lambda r: r["rel"])
    check(worst["rel"] <= TOL_TRAJ, "D/digest",
          "max relative difference %.3e in '%s' at step %d "
          "(bond %.17e vs state %.17e, band %.0e)" % (
              worst["rel"], worst["quantity"], worst["step"],
              worst["bond"], worst["state"], TOL_TRAJ))
    worst2, scale2 = compare_forces(ff_bond, ff_state, "D/force2000", TOL_TRAJ,
                                    failures)
    report["trajectory"] = {"rows": rows, "worst": worst,
                            "final_force_worst_rel": worst2,
                            "final_force_scale": scale2}

    report["failures"] = failures
    with open(os.path.join(OUTDIR, "equivalence_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(
        os.path.join(OUTDIR, "equivalence_report.json"), REPO))

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for f_ in failures:
            print("  - %s" % f_)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
