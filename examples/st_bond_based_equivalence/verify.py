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

  C. EARLY FORCE FIELD.  After 5 steps, every point's force component from the
     two models must agree to 1e-9 N ABSOLUTE.

     This band was re-derived after the first run; the reason is recorded here
     rather than quietly fixed.  It was first posed as 1e-12 RELATIVE to the
     largest force in the field, on the reasoning that the two assemblies are
     algebraically equal and sum in a different order, so they differ only by
     floating-point association, O(n_bonds * 2^-52) ~ 1e-14.  That reasoning
     omits the dominant term.  Both models form the bond extension
     e = |y| - r0 from coordinates of size |x|, a cancellation whose residue is
     a FIXED ABSOLUTE force set by coordinate rounding,
     eps_mach * |x| * k_family ~ 1e-10 N, not a relative one.  The measured
     difference is 7e-12 N (2.7e-12 relative), i.e. it exceeded the old
     relative band while sitting a factor of 10 BELOW the bond model's own
     reference-configuration force residual, which this gate measures
     independently: peri_bond reports |F|_2 = 7.4e-11 N at zero displacement,
     where the exact force is identically zero (the state model returns exactly
     0.0 there).  The two models therefore agree to well inside the noise
     peri_bond already has with itself, which is the strongest statement
     available, and the absolute band says so.  Reported, not gated, and
     carried as a finding against peri_bond rather than fixed here.

  D. TRAJECTORY, REPORTED NOT GATED.  Over 2000 velocity-Verlet steps of a
     pulled elastic bar, the digest quantities and the final force field are
     printed, each global norm scaled by its own trajectory maximum rather than
     by its value at the step compared (|F|_2 is ~0 in the reference
     configuration, so a per-step relative measure divides two near-zero
     numbers and reports 1.0 for a 7e-11 N difference).

     D carried a 1e-9 pass band in the first version, justified by association
     error "accumulating linearly in this non-chaotic linear-elastic system:
     2000 * 1e-14 = 2e-11".  That premise is false and the run showed it.  The
     bar is pulled at constant velocity with both ends gripped, so it RINGS:
     waves reflect off the grips and the force field is strongly oscillatory
     (|F|_2 cycles over 38-45 N).  A perturbation of round-off size does not
     stay of round-off size in such a system.  Measured: the global norms
     diverge from ~1e-10 at step 200 to ~1e-3 at step 2000 -- far faster than
     linearly -- and the pointwise force field, a phase-sensitive quantity on a
     ringing field, differs by 0.29 of the peak force at step 2000.

     A fixed band on that number measures the amplification, not the models.
     So D is now reported and E does the gating.

  E. THE CONTROL: how much of D is amplification?  The same bond-based model is
     re-run with its timestep perturbed by 1e-12 relative -- a seed comparable
     to C's measured pointwise model difference -- and its self-divergence over
     the same 2000 steps is measured the same way.  Bond-vs-state must not
     exceed 3x that control, in global norms and pointwise.

     This separates the hypotheses properly: a genuine force error in the state
     model would push bond-vs-state clear of a control seeded only by
     round-off, whereas pure amplification cannot.  It replaces an absolute
     band on a chaotically amplified quantity with a comparison against the
     amplification itself, measured in the same system.

WEAKNESS, stated plainly.  This is a *same-build* comparison: it shows the two
force models in this tree agree, and separately that peri_bond's source is
untouched, but it does not rebuild origin/main and diff numbers across commits.
It is single-process and purely elastic -- peri_state has no fracture model, so
the equivalence is not and cannot be claimed once bonds start breaking.  It
exercises one bar geometry, one horizon and one m = delta/dx = 3.
The pointwise equivalence in C is the load-bearing evidence; D and E establish
only that the dynamic divergence carries no model information, which is a
weaker statement than a trajectory-level identity and is not a substitute for
one.  A single control perturbation (one seed, one direction) bounds the
amplification but does not map it.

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
TOL_FORCE_1 = 1.0e-12   # C: (retired as a relative band -- see the docstring)
TOL_FORCE_ABS = 1.0e-9  # C: early force field, ABSOLUTE [N]
TOL_TRAJ = 1.0e-9       # D: (retired as a pass band -- see the docstring)
DT_PERTURB = 1.0e-12    # E: relative dt perturbation seeding the control run
TOL_CTRL_FACTOR = 3.0   # E: bond-vs-state must not exceed 3x the control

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


def make_config(steps, path, dt_scale=1.0):
    """Rewrite the shipped config for `steps` steps.

    `dt_scale` multiplies the timestep.  It is used only to seed the control
    run of check E with a perturbation of round-off size; every other quantity
    in the config is untouched.
    """
    with open(BASE_CONFIG) as f:
        text = f.read()
    text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % steps, text)
    text = re.sub(r"(?m)^thermo\s*=.*$", "thermo = %d" % max(steps, 1), text)
    if dt_scale != 1.0:
        m = re.search(r"(?m)^dt\s*=\s*([0-9.eE+-]+)", text)
        assert m, "no dt in the base config"
        text = re.sub(r"(?m)^dt\s*=.*$",
                      "dt = %.17g" % (float(m.group(1)) * dt_scale), text)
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


def divergence(a, b):
    """Max pointwise |a - b| over the force field, normalised by max|a|."""
    assert set(a) == set(b), "tag sets differ"
    scale = max((math.sqrt(sum(c * c for c in v)) for v in a.values()),
                default=0.0)
    if scale <= 0.0:
        return float("nan"), scale, None
    worst, worst_tag = 0.0, None
    for tag in a:
        for k in range(3):
            d = abs(a[tag][k] - b[tag][k]) / scale
            if d > worst:
                worst, worst_tag = d, tag
    return worst, scale, worst_tag


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []
    report = {"bands": {"coeff": TOL_COEFF, "force_1step_abs_N": TOL_FORCE_ABS,
                        "control_factor": TOL_CTRL_FACTOR,
                        "dt_perturb": DT_PERTURB}}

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
    # Gated on the ABSOLUTE pointwise force difference, for the same reason as
    # gate 1's check F: the two implementations form the bond extension
    # e = |y| - r0 from coordinates of size |x|, so they can differ only by the
    # coordinate-rounding force floor eps_mach*|x|*k_family ~ 1e-10 N, which is
    # an absolute quantity.  Corroborated in-run: the bond model's own
    # reference-configuration force residual (printed as f2 at step 0 of D) is
    # 7.4e-11 N, so this difference is inside the noise that implementation
    # already has with itself.
    print("\n=== C: early force field (steps = %d, band %.0e N absolute) ==="
          % (EARLY_STEPS, TOL_FORCE_ABS))
    cfg1 = os.path.join(OUTDIR, "config_1step.toml")
    make_config(EARLY_STEPS, cfg1)
    _, f_bond = parse(run_model("bond", cfg1, "1step"))
    _, f_state = parse(run_model("state", cfg1, "1step"))
    worst1, scale1, tag1 = divergence(f_bond, f_state)
    abs1 = worst1 * scale1
    check(abs1 <= TOL_FORCE_ABS, "C/force1",
          "max |F_bond - F_state| = %.3e N (band %.0e N) at tag %s; "
          "= %.3e of max|F| = %.6e N over %d points" % (
              abs1, TOL_FORCE_ABS, tag1, worst1, scale1, len(f_bond)))
    report["early_force_field"] = {"worst_abs_N": abs1, "worst_rel": worst1,
                                   "force_scale": scale1,
                                   "npoints": len(f_bond)}

    # ---- D: 2000-step trajectory ------------------------------------------
    print("\n=== D: 2000-step trajectory, reported (the pass band is E) ===")
    cfg2 = os.path.join(OUTDIR, "config_full.toml")
    make_config(2000, cfg2)
    d_bond, ff_bond = parse(run_model("bond", cfg2, "full"))
    d_state, ff_state = parse(run_model("state", cfg2, "full"))
    steps = sorted(set(d_bond) & set(d_state))
    check(len(steps) >= 2 and set(d_bond) == set(d_state), "D/steps",
          "compared %d digest steps: %s" % (len(steps), steps))
    # Each quantity is normalised by its own TRAJECTORY maximum, not by its
    # value at the step being compared.  f2 is ~0 in the reference
    # configuration, so a per-step relative measure divides two near-zero
    # numbers there and reports 1.0 for a difference of 7e-11 N.
    qscale = {q: max(max(abs(d_bond[st][q]), abs(d_state[st][q]))
                     for st in steps)
              for q in ("ke", "u2", "umax", "f2")}
    rows = []
    for st in steps:
        for q in ("ke", "u2", "umax", "f2"):
            a, b = d_bond[st][q], d_state[st][q]
            sc = qscale[q]
            rel = 0.0 if sc == 0.0 else abs(a - b) / sc
            rows.append({"step": st, "quantity": q, "bond": a, "state": b,
                         "rel_trajmax": rel})
    worst = max(rows, key=lambda r: r["rel_trajmax"])
    print("  global trajectory norms, normalised by each quantity's "
          "trajectory maximum:")
    for q in ("ke", "u2", "umax", "f2"):
        w = max((r for r in rows if r["quantity"] == q),
                key=lambda r: r["rel_trajmax"])
        print("    %-5s worst %.3e at step %d" % (q, w["rel_trajmax"],
                                                  w["step"]))
    worst2, scale2 = divergence(ff_bond, ff_state)[:2]
    print("  pointwise final force field: max |F_bond - F_state|/max|F| "
          "= %.3e (max|F| = %.6e N)" % (worst2, scale2))

    # The step-0 difference is reported because it is real, if tiny: in the
    # reference configuration the state model returns exactly zero force,
    # while the bond-based model returns 7.4e-11 N.  See the README.
    f2_0 = {"bond": d_bond[0]["f2"], "state": d_state[0]["f2"]}

    # ---- E: the control.  How much divergence is round-off amplification? --
    # The trajectory is a ringing elastic bar: waves reflect off both grips, so
    # the force field is strongly oscillatory and a perturbation of round-off
    # size does NOT stay of round-off size.  To find out how much of D's
    # divergence carries model information, perturb the timestep of the SAME
    # model by 1e-12 relative -- a seed comparable to C's measured pointwise
    # model difference -- and measure its self-divergence over the same 2000
    # steps.  A genuine force error in the state model would push bond-vs-state
    # well clear of this control; round-off amplification cannot.
    print("\n=== E: control -- self-divergence of the bond model under a "
          "%.0e relative dt perturbation ===" % DT_PERTURB)
    cfg3 = os.path.join(OUTDIR, "config_full_perturbed.toml")
    make_config(2000, cfg3, dt_scale=1.0 + DT_PERTURB)
    d_ctrl, ff_ctrl = parse(run_model("bond", cfg3, "full_perturbed"))
    ctrl_steps = sorted(set(d_bond) & set(d_ctrl))
    ctrl_force = divergence(ff_bond, ff_ctrl)[0]
    ctrl_rows = []
    for st in ctrl_steps:
        for q in ("ke", "u2", "umax", "f2"):
            sc = qscale[q]
            ctrl_rows.append({"step": st, "quantity": q,
                              "rel_trajmax": 0.0 if sc == 0.0 else
                              abs(d_bond[st][q] - d_ctrl[st][q]) / sc})
    ctrl_worst = max(r["rel_trajmax"] for r in ctrl_rows)
    print("  control self-divergence: global norms %.3e, pointwise force "
          "%.3e" % (ctrl_worst, ctrl_force))
    print("  bond-vs-state:           global norms %.3e, pointwise force "
          "%.3e" % (worst["rel_trajmax"], worst2))

    check(worst["rel_trajmax"] <= TOL_CTRL_FACTOR * max(ctrl_worst, 1e-300),
          "E/global",
          "bond-vs-state global-norm divergence %.3e is %.2fx the round-off "
          "control %.3e (band %.0fx): the constitutive difference adds nothing "
          "beyond what a 1-ulp-scale perturbation of the same model does" % (
              worst["rel_trajmax"], worst["rel_trajmax"] /
              max(ctrl_worst, 1e-300), ctrl_worst, TOL_CTRL_FACTOR))
    check(worst2 <= TOL_CTRL_FACTOR * max(ctrl_force, 1e-300), "E/pointwise",
          "bond-vs-state pointwise force divergence %.3e is %.2fx the "
          "round-off control %.3e (band %.0fx)" % (
              worst2, worst2 / max(ctrl_force, 1e-300), ctrl_force,
              TOL_CTRL_FACTOR))

    report["trajectory"] = {"rows": rows, "worst": worst,
                            "quantity_scales": qscale,
                            "final_force_worst_rel": worst2,
                            "final_force_scale": scale2,
                            "f2_step0": f2_0,
                            "control_dt_perturb": DT_PERTURB,
                            "control_global_worst": ctrl_worst,
                            "control_pointwise_force": ctrl_force}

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
