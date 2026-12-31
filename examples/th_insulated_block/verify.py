#!/usr/bin/env python3
"""Smoke gate: discrete thermal energy conservation in an insulated 3D block.

Verifies that `PeriThermalPlugin` wired onto the SOIL/GRASS substrate conserves
total thermal energy

    E(t) = sum_i (rho * c)_i * V_i * T_i(t)

to floating-point round-off over 2000 explicit forward-Euler steps while
diffusing a strongly non-uniform initial temperature distribution toward
thermal equilibrium T_eq = E(0) / sum_i ((rho * c)_i * V_i).

WHY IT MUST HOLD, algebraically.  Each bond (i, j) contributes

    V_i * q_ij = V_i * V_j * kappa_eff(i, j) * (T_j - T_i) / |xi_ij|

to the volumetric energy rate of point i.  Because the horizon family is
symmetric (j in H_i <=> i in H_j), |xi_ij| == |xi_ji|, harmonic_conductivity
is symmetric, and boundary::bond_correction(f_i, f_j, xi) is symmetric under
(i, j) <-> (j, i) and xi -> -xi, every pair cancels identically in
sum_i (rho*c)_i * V_i * (T_i^{n+1} - T_i^n) = dt * sum_i V_i * q_dot_i.
This holds even with spatially varying conductivity k(x), spatially varying
volumetric heat capacity (rho*c)(z), and surface correction enabled.

TWO CASES ARE EXERCISED:
  1. uniform:       uniform k = 50 W/(m*K), uniform rho*c_p, surface_correction = false.
  2. heterogeneous: spatially varying k(x) in [20, 80] W/(m*K), spatially
                    varying rho*c(z), surface_correction = true.

CHECKS, with every pass band stated before the run:
  A. STABILITY.      dt / dt_max < 0.5 using kernel::stable_dt.
  B. CONSERVATION.   max_step |E(t) - E(0)| / |E(0)| <= 1.0e-12 over 2000 steps.
                     (f64 machine epsilon 2.22e-16 * sqrt(N_bonds) * N_steps
                     gives O(1e-13..1e-12) worst-case accumulation.)
  C. MAX PRINCIPLE.  T_min(t) >= T_min(0) - 1.0e-12 and
                     T_max(t) <= T_max(0) + 1.0e-12 at every recorded step.
  D. EQUILIBRATION.  Final temperature spread (T_max - T_min) is strictly less
                     than 0.5 * initial spread, proving active heat conduction
                     rather than a zero-flux no-op.

WEAKNESS, stated plainly.  Energy conservation and the discrete maximum
principle verify pairwise antisymmetry, double-buffered explicit stepping, and
stability, but do not check the transient conduction rate against an analytic
continuum solution (e.g. Carslaw-Jaeger 1D slab Fourier series in
examples/pd_heat_conduction_1d/reference.py).  Single-process only
(--no-default-features); thermo-mechanical coupling is not exercised here.

Run from the repository root:
  $BENCH_PYTHON examples/th_insulated_block/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import json
import os
import platform
import re
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXAMPLE = "th_insulated_block"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

# --- pre-stated pass bands (see module docstring) ---------------------------
TOL_ENERGY_REL = 1.0e-12     # B: max relative thermal energy drift over 2000 steps
TOL_BOUNDS_K = 1.0e-12       # C: discrete maximum principle slack [K]
MAX_SPREAD_RATIO = 0.5       # D: final spread / initial spread must be < 0.5
MAX_DT_RATIO = 0.5           # A: configured dt / dt_max must be < 0.5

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


def run(cmd, env=None, timeout=1200):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, env=e, timeout=timeout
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


def make_config(surface_correction, path):
    with open(BASE_CONFIG) as f:
        text = f.read()
    val = "true" if surface_correction else "false"
    text = re.sub(
        r"(?m)^surface_correction\s*=.*$",
        "surface_correction = %s" % val,
        text,
    )
    with open(path, "w") as f:
        f.write(text)


def parse_kv(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_case(case_name, surface_correction):
    cfg = os.path.join(OUTDIR, "config_%s.toml" % case_name)
    make_config(surface_correction, cfg)
    r = run(
        CARGO + [os.path.relpath(cfg, REPO)],
        env={"PERI_THERMAL_CASE": case_name},
    )
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % case_name)
    if "THERMAL_SMOKE_DONE" not in r.stdout:
        sys.exit("run did not reach THERMAL_SMOKE_DONE (%s)" % case_name)
    with open(os.path.join(OUTDIR, "run_%s.log" % case_name), "w") as f:
        f.write(r.stdout)

    initial = None
    stable = None
    digests = []
    for line in r.stdout.splitlines():
        if line.startswith("INITIAL "):
            kv = parse_kv(line.split()[1:])
            initial = {
                k: (int(v) if k == "npoints" else (v if k == "case" else float(v)))
                for k, v in kv.items()
            }
        elif line.startswith("STABLE_DT "):
            kv = parse_kv(line.split()[1:])
            stable = {k: float(v) for k, v in kv.items()}
        elif line.startswith("DIGEST "):
            kv = parse_kv(line.split()[1:])
            digests.append(
                {k: (int(v) if k == "step" else float(v)) for k, v in kv.items()}
            )
    assert initial is not None, "missing INITIAL line for %s" % case_name
    assert stable is not None, "missing STABLE_DT line for %s" % case_name
    assert len(digests) >= 2, "expected multiple DIGEST lines for %s" % case_name
    return initial, stable, digests


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    failures = []
    report = {
        "host": host_label(),
        "arch": platform.machine(),
        "system": platform.system(),
        "bands": {
            "energy_rel_drift": TOL_ENERGY_REL,
            "bounds_slack_K": TOL_BOUNDS_K,
            "max_spread_ratio": MAX_SPREAD_RATIO,
            "max_dt_ratio": MAX_DT_RATIO,
        },
        "cases": {},
    }

    def check(ok, label, detail):
        print("  %-5s %-22s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    build()

    for case_name, surface_corr in [("uniform", False), ("heterogeneous", True)]:
        print(
            "\n=== Case: %s (surface_correction=%s) ==="
            % (case_name, str(surface_corr).lower())
        )
        initial, stable, digests = run_case(case_name, surface_corr)

        max_rel_drift = max(d["rel_drift"] for d in digests)
        min_t_obs = min(d["t_min"] for d in digests)
        max_t_obs = max(d["t_max"] for d in digests)
        final = digests[-1]
        spread_ratio = final["spread"] / initial["spread"]

        check(
            stable["ratio"] < MAX_DT_RATIO,
            "%s/stability" % case_name,
            "dt = %.3e s, dt_max = %.3e s, dt/dt_max = %.4f (band < %.2f)"
            % (stable["dt"], stable["dt_max"], stable["ratio"], MAX_DT_RATIO),
        )
        check(
            max_rel_drift <= TOL_ENERGY_REL,
            "%s/energy" % case_name,
            "max |E(t) - E(0)| / |E(0)| = %.3e over %d steps (band <= %.0e)"
            % (max_rel_drift, final["step"] + 1, TOL_ENERGY_REL),
        )
        check(
            min_t_obs >= initial["t_min"] - TOL_BOUNDS_K
            and max_t_obs <= initial["t_max"] + TOL_BOUNDS_K,
            "%s/bounds" % case_name,
            "T in [%.6f, %.6f] K vs initial [%.6f, %.6f] K (slack %.0e K)"
            % (min_t_obs, max_t_obs, initial["t_min"], initial["t_max"], TOL_BOUNDS_K),
        )
        check(
            spread_ratio < MAX_SPREAD_RATIO,
            "%s/equilibration" % case_name,
            "spread decayed %.4f -> %.4f K (ratio %.4f, band < %.2f); final max|T - T_eq| = %.4f K"
            % (
                initial["spread"],
                final["spread"],
                spread_ratio,
                MAX_SPREAD_RATIO,
                final["max_dev_eq"],
            ),
        )

        report["cases"][case_name] = {
            "surface_correction": surface_corr,
            "initial": initial,
            "stable_dt": stable,
            "max_rel_energy_drift": max_rel_drift,
            "min_t_observed": min_t_obs,
            "max_t_observed": max_t_obs,
            "final_digest": final,
            "spread_ratio": spread_ratio,
        }

    report["failures"] = failures
    report_path = os.path.join(OUTDIR, "smoke_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(report_path, REPO))

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for item in failures:
            print("  - %s" % item)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
