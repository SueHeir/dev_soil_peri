#!/usr/bin/env python3
"""Validation gate: rigid-skeleton 1-D nonlocal Darcy diffusion vs erf solution.

A 3-D porous slab periodic in y and z (complete transverse horizon, zero
lateral surface effect) is held with a rigid skeleton
(`couple_dilatation_rate = false`, `apply_effective_stress = false`, no
mechanical time integration) and advanced solely by `soil_peri_poro::poro_darcy_update`
(with `PeriPoroDataPlugin`).
The interior x in [0, L] starts at uniform pressure p_right = 1e5 Pa; nonlocal
Dirichlet collars of thickness delta are held at p_left = 0 Pa on [-delta, 0)
and p_right = 1e5 Pa on (L, L + delta].

ANALYTIC REFERENCE (independent closed form, Python stdlib math.erf):
For diffusion length 2*sqrt(D*t) << L, where D = k_0 / (mu * S), the local
continuum limit is the semi-infinite 1-D error-function solution:

    p(x, t) = p_left + (p_right - p_left) * erf((x - x_min) / (2 * sqrt(D * t)))

With L = 1.0 m, D = 0.1 m^2/s, t_end = 0.1 s, the diffusion length is 0.2 m
and erfc(L / (2*sqrt(D*t_end))) = erfc(5) = 1.54e-12, so finite-domain
truncation at x = L is negligible to 11+ digits.

Primary citations:
  * M. A. Biot, *General Theory of Three-Dimensional Consolidation*,
    J. Appl. Phys. 12(2) (1941) 155-164.
  * H. S. Carslaw & J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed.,
    Oxford University Press (1959); H. F. Wang, *Theory of Linear
    Poroelasticity*, Princeton University Press (2000).
  * S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*,
    J. Comput. Phys. 265 (2014) 71-96.
  * F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu,
    *Convergence, adaptive refinement, and scaling in 1D peridynamics*,
    Int. J. Numer. Meth. Engng 77(6) (2009) 852-877 (delta- and m-convergence).

CONVERGENCE LADDERS:
  * delta-convergence: m = delta / dx = 3 held fixed while delta and dx are
    halved together (delta in {1/16, 1/32, 1/64, 1/128} m). The nonlocal
    operator and Dirichlet collar approach the classical local PDE, so the
    error against erf must fall monotonically at a measurable rate.
  * m-convergence: delta = 1/16 m held fixed while dx is refined
    (m in {2, 3, 4, 6}). This refines the one-point quadrature of a *fixed*
    nonlocal problem, so the error against the classical erf solution plateaus
    at the finite-delta nonlocal offset while successive-difference
    self-convergence falls.

PRE-STATED CHECKS AND PASS BANDS (derived before running):
  A. STABILITY, MAXIMUM PRINCIPLE & RIGID SKELETON.
     Every case must satisfy dt < dt_crit (from soil_peri_poro::compute_stable_dt),
     discrete maximum principle p_left - 1e-12*dP <= min_p <= max_p <= p_right + 1e-12*dP,
     and max_disp == 0.0 (skeleton is identically rigid).
  B. TRANSVERSE 1-D UNIFORMITY.
     max_transverse_rel <= 1.0e-12 across every (y, z) slice.
  C. COLLAR ENFORCEMENT & FAR-FIELD UNDISTURBED PRESSURE.
     Left and right collar errors <= 1.0e-14; interior points with x >= 0.9*L
     match erf within 1.0e-6 relative to dP.
  D. FINEST-delta ACCURACY (delta = 1/128 m, m = 3).
     Relative L2 error <= 2.0e-2 and relative Linf error <= 4.0e-2 against erf.
     (Derived from O(delta) collar shift ~ 0.35*delta * (2/(sqrt(pi)*0.2)) ~ 1.5% peak,
     ~0.6% L2, with ~2.5-3x headroom.)
  E. delta-CONVERGENCE RATE (m = 3 fixed, 4 rungs).
     Monotone decrease of L2 error vs erf along the delta-ladder, with
     least-squares log-log slope in [0.8, 2.2] (brackets O(delta) collar shift
     to O(delta^2) bulk dispersion).
  F. m-CONVERGENCE (delta = 1/16 m fixed, m in {2, 3, 4, 6}).
     Successive-difference L2 norm ||p_{m_{k+1}} - p_{m_k}||_L2 / dP decreases
     monotonically with fitted rate >= 0.8; classical erf L2 error plateaus
     (finest-m error stays within [0.25x, 2.0x] of the m = 3 error at the same
     delta, confirming convergence to the nonlocal solution rather than local).

Run from repository root:  $BENCH_PYTHON examples/pd_pressure_diffusion_1d/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXAMPLE = "pd_pressure_diffusion_1d"
HOST = host_label()
ARCH = "%s/%s" % (os.uname().sysname, os.uname().machine)
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT = os.path.join(HERE, "convergence_report.json")

# --- Pre-stated pass bands (derived in module docstring before running) -----
TOL_MAX_PRINCIPLE = 1.0e-12   # A
TOL_TRANSVERSE = 1.0e-12      # B
TOL_COLLAR = 1.0e-14          # C
TOL_FAR_FIELD = 1.0e-6        # C
TOL_FINEST_L2 = 2.0e-2        # D
TOL_FINEST_LINF = 4.0e-2      # D
RATE_DELTA_BAND = (0.8, 2.2)  # E
RATE_M_MIN = 0.8              # F
PLATEAU_LO = 0.25             # F
PLATEAU_HI = 2.0              # F

# --- Fixed physical parameters (application-neutral SI) ---------------------
L = 1.0              # interior domain length [m]
X_MIN = 0.0
X_MAX = L
K0 = 1.0e-12         # intrinsic permeability [m^2]
VISCOSITY = 1.0e-3   # fluid dynamic viscosity [Pa*s]
STORAGE = 1.0e-8     # specific storage S = 1/M [1/Pa]
DIFFUSIVITY = K0 / (VISCOSITY * STORAGE)  # D = 0.1 m^2/s
P_LEFT = 0.0         # drained left collar [Pa]
P_RIGHT = 1.0e5      # initial interior and far-field right collar [Pa]
DP = P_RIGHT - P_LEFT
T_END = 0.1          # [s] -> 2*sqrt(D*t) = 0.2 m, L/(2*sqrt(D*t)) = 5.0

# --- Convergence ladders ----------------------------------------------------
# delta-ladder: m = 3 fixed, delta halved 4 times
M_FIXED = 3
DELTA_LADDER_DELTAS = [1.0 / 16.0, 1.0 / 32.0, 1.0 / 64.0, 1.0 / 128.0]

# m-ladder: delta = 1/16 m fixed, m refined
DELTA_FIXED = 1.0 / 16.0
M_LADDER_MS = [2, 3, 4, 6]

# Explicit Euler step count at delta = 1/16 m (dt = 1.25e-3 s ~ 0.37 * dt_crit).
# Scales as (DELTA_FIXED / delta)^2 so CFL stays constant along delta-ladder
# and dt is identical across all m-ladder rungs.
STEPS_AT_DELTA_FIXED = 80


def exact_erf_pressure(x, t):
    """Independent closed-form semi-infinite 1-D Darcy diffusion solution."""
    if x <= X_MIN:
        return P_LEFT
    if t <= 0.0:
        return P_RIGHT
    eta = (x - X_MIN) / (2.0 * math.sqrt(DIFFUSIVITY * t))
    return P_LEFT + DP * math.erf(eta)


def case_id(delta, m):
    inv_d = int(round(1.0 / delta))
    return "d1_%d_m%d" % (inv_d, m)


def steps_for_delta(delta):
    ratio = DELTA_FIXED / delta
    return int(round(STEPS_AT_DELTA_FIXED * ratio * ratio))


def make_config(delta, m, path):
    """Generate a case TOML from the shipped template."""
    with open(BASE_CONFIG) as f:
        text = f.read()

    dx = delta / float(m)
    # Periodic transverse box strictly > 2*(delta + dx/2) so no tag appears
    # twice inside a point's horizon.
    n_trans = 2 * m + 2
    ly = n_trans * dx
    pad_x = 2.0 * dx
    steps = steps_for_delta(delta)
    dt = T_END / float(steps)
    report_every = max(1, steps // 5)

    subs = [
        (r"(?m)^x_low\s*=.*$", "x_low = %.17g" % (-delta - pad_x)),
        (r"(?m)^x_high\s*=.*$", "x_high = %.17g" % (L + delta + pad_x)),
        (r"(?m)^y_low\s*=.*$", "y_low = 0.0"),
        (r"(?m)^y_high\s*=.*$", "y_high = %.17g" % ly),
        (r"(?m)^z_low\s*=.*$", "z_low = 0.0"),
        (r"(?m)^z_high\s*=.*$", "z_high = %.17g" % ly),
        (r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.05 * delta)),
        (r"(?m)^every\s*=.*$", "every = 1000000"),
        (r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta),
        (r"(?m)^min\s*=.*$", "min = [%.17g, 0.0, 0.0]" % (-delta)),
        (r"(?m)^max\s*=.*$", "max = [%.17g, %.17g, %.17g]" % (L + delta, ly, ly)),
        (r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx),
        (r"(?m)^storage\s*=.*$", "storage = %.17g" % STORAGE),
        (r"(?m)^viscosity\s*=.*$", "viscosity = %.17g" % VISCOSITY),
        (r"(?m)^initial_pressure\s*=.*$", "initial_pressure = %.17g" % P_RIGHT),
        (r"(?m)^k0\s*=.*$", "k0 = %.17g" % K0),
        (r"(?m)^x_min\s*=.*$", "x_min = %.17g" % X_MIN),
        (r"(?m)^x_max\s*=.*$", "x_max = %.17g" % X_MAX),
        (r"(?m)^p_left\s*=.*$", "p_left = %.17g" % P_LEFT),
        (r"(?m)^p_right\s*=.*$", "p_right = %.17g" % P_RIGHT),
        (r"(?m)^report_every\s*=.*$", "report_every = %d" % report_every),
        (r"(?m)^steps\s*=.*$", "steps = %d" % steps),
        (r"(?m)^dt\s*=.*$", "dt = %.17g" % dt),
        (r"(?m)^thermo\s*=.*$", "thermo = %d" % max(1, steps // 2)),
    ]
    for pat, rep in subs:
        text, n = re.subn(pat, rep, text)
        if n == 0:
            raise RuntimeError("config pattern not found: %s" % pat)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return {"dx": dx, "delta": delta, "m": m, "steps": steps, "dt": dt, "n_trans": n_trans}


def build_binary():
    cmd = [
        "cargo", "build", "--release",
        "--example", EXAMPLE,
        "--no-default-features", "--features", "precision-double",
    ]
    print("Building release binary:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise RuntimeError("cargo build failed with exit code %d" % r.returncode)
    exe = os.path.join(REPO, "target", "release", "examples", EXAMPLE)
    if not os.path.isfile(exe):
        raise RuntimeError("expected binary not found: %s" % exe)
    return exe


def parse_log(text):
    res = {}
    profile = []
    done = False
    host = None
    arch = None
    wall = None
    for line in text.splitlines():
        if line.startswith("# HOST="):
            for tok in line[2:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "HOST":
                        host = v
                    elif k == "ARCH":
                        arch = v
                    elif k == "WALL":
                        try:
                            wall = float(v)
                        except ValueError:
                            pass
        elif line.startswith("RESULT "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        res[k] = float(v)
                    except ValueError:
                        res[k] = v
        elif line.startswith("PROFILE "):
            parts = line.split()
            if len(parts) >= 4:
                profile.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.strip() == "PRESSURE_DIFFUSION_1D_DONE":
            done = True
    return res, profile, done, host, arch, wall


def evaluate_profile_errors(profile, t_end):
    """Compare measured 1-D profile against independent erf reference."""
    if not profile:
        return {"l2_rel": float("nan"), "linf_rel": float("nan"), "far_field_err": float("nan")}
    sq_sum = 0.0
    max_err = 0.0
    far_err = 0.0
    far_count = 0
    for x, p, _spread in profile:
        p_ref = exact_erf_pressure(x, t_end)
        e = abs(p - p_ref) / DP
        sq_sum += e * e
        if e > max_err:
            max_err = e
        if x >= 0.9 * L:
            far_count += 1
            if e > far_err:
                far_err = e
    l2_rel = math.sqrt(sq_sum / float(len(profile)))
    return {
        "l2_rel": l2_rel,
        "linf_rel": max_err,
        "far_field_err": far_err if far_count > 0 else float("nan"),
    }


def run_case(exe_box, delta, m, max_secs, rerun=False):
    cid = case_id(delta, m)
    os.makedirs(OUTDIR, exist_ok=True)
    cfg_path = os.path.join(OUTDIR, "%s.toml" % cid)
    log_path = os.path.join(OUTDIR, "%s.log" % cid)
    meta = make_config(delta, m, cfg_path)

    if not rerun and os.path.isfile(log_path):
        with open(log_path) as f:
            text = f.read()
        res, profile, done, host, arch, wall = parse_log(text)
        if done and res:
            errs = evaluate_profile_errors(profile, res["t_end"])
            res.update(errs)
            print("REUSED  %-12s  l2=%.4e  linf=%.4e  host=%s" % (
                cid, res["l2_rel"], res["linf_rel"], host or "unknown"), flush=True)
            return {
                "id": cid, "delta": delta, "m": m, "dx": meta["dx"],
                "host": host or HOST, "arch": arch or ARCH,
                "wall_secs": wall, "withheld": False, "stop_reason": "done",
                "result": res, "profile": profile,
            }

    if exe_box[0] is None:
        exe_box[0] = build_binary()
    exe = exe_box[0]

    t0 = time.monotonic()
    try:
        r = subprocess.run(
            [exe, cfg_path], cwd=REPO, text=True,
            capture_output=True, timeout=max_secs,
        )
        wall = time.monotonic() - t0
        header = "# HOST=%s ARCH=%s WALL=%.3f\n" % (HOST, ARCH, wall)
        full_log = header + r.stdout + ("\n--- STDERR ---\n" + r.stderr if r.stderr else "")
        with open(log_path, "w") as f:
            f.write(full_log)
        res, profile, done, _, _, _ = parse_log(full_log)
        if r.returncode != 0 or not done:
            print("FAILED  %-12s  rc=%d  wall=%.1fs" % (cid, r.returncode, wall), flush=True)
            return {
                "id": cid, "delta": delta, "m": m, "dx": meta["dx"],
                "host": HOST, "arch": ARCH, "wall_secs": wall,
                "withheld": True, "stop_reason": "rc=%d" % r.returncode,
                "result": res, "profile": profile,
            }
        errs = evaluate_profile_errors(profile, res["t_end"])
        res.update(errs)
        print("RAN     %-12s  n=%d  steps=%d  l2=%.4e  linf=%.4e  wall=%.2fs  host=%s" % (
            cid, int(res["npoints"]), int(res["steps"]),
            res["l2_rel"], res["linf_rel"], wall, HOST), flush=True)
        return {
            "id": cid, "delta": delta, "m": m, "dx": meta["dx"],
            "host": HOST, "arch": ARCH, "wall_secs": wall,
            "withheld": False, "stop_reason": "done",
            "result": res, "profile": profile,
        }
    except subprocess.TimeoutExpired:
        wall = time.monotonic() - t0
        print("TIMEOUT %-12s  wall=%.1fs" % (cid, wall), flush=True)
        return {
            "id": cid, "delta": delta, "m": m, "dx": meta["dx"],
            "host": HOST, "arch": ARCH, "wall_secs": wall,
            "withheld": True, "stop_reason": "timeout",
            "result": {}, "profile": [],
        }


def fit_rate(hs, errs):
    """Least-squares log-log slope of errs vs hs."""
    pts = [(math.log(h), math.log(e)) for h, e in zip(hs, errs) if h > 0 and e > 0]
    if len(pts) < 2:
        return float("nan")
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    return (n * sxy - sx * sy) / den if den != 0 else float("nan")


def interp_profile(profile, x):
    """Piecewise-linear interpolation of (x, p, spread) profile."""
    if x <= profile[0][0]:
        return profile[0][1]
    if x >= profile[-1][0]:
        return profile[-1][1]
    lo = 0
    hi = len(profile) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if profile[mid][0] <= x:
            lo = mid
        else:
            hi = mid
    x0, p0, _ = profile[lo]
    x1, p1, _ = profile[hi]
    t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
    return p0 + t * (p1 - p0)


def profile_l2_diff(prof_coarse, prof_fine):
    """Relative L2 difference ||p_fine - p_coarse||_L2 / dP on coarse x nodes."""
    if not prof_coarse or not prof_fine:
        return float("nan")
    sq = 0.0
    for x, pc, _ in prof_coarse:
        pf = interp_profile(prof_fine, x)
        d = (pf - pc) / DP
        sq += d * d
    return math.sqrt(sq / float(len(prof_coarse)))


def analyse(delta_ladder, m_ladder):
    all_cases = list(delta_ladder)
    seen = {c["id"] for c in all_cases}
    for c in m_ladder:
        if c["id"] not in seen:
            all_cases.append(c)
            seen.add(c["id"])

    checks = []

    def record(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        status = "PASS" if passed else "FAIL"
        print("%-4s  %-34s  %s" % (status, name, detail))

    any_withheld = any(c["withheld"] for c in all_cases)
    if any_withheld:
        record("all_cases_completed", False, "one or more cases withheld/failed")

    # Check A: Stability, discrete maximum principle, rigid skeleton
    a_ok = not any_withheld
    max_cfl = 0.0
    min_p_seen = float("inf")
    max_p_seen = float("-inf")
    max_disp_seen = 0.0
    for c in all_cases:
        if c["withheld"]:
            continue
        r = c["result"]
        cfl = r["dt"] / r["dt_crit"]
        max_cfl = max(max_cfl, cfl)
        min_p_seen = min(min_p_seen, r["min_p"])
        max_p_seen = max(max_p_seen, r["max_p"])
        max_disp_seen = max(max_disp_seen, r["max_disp"])
        if not (r["dt"] < r["dt_crit"]):
            a_ok = False
        if r["min_p"] < P_LEFT - TOL_MAX_PRINCIPLE * DP or r["max_p"] > P_RIGHT + TOL_MAX_PRINCIPLE * DP:
            a_ok = False
        if r["max_disp"] != 0.0:
            a_ok = False
    record(
        "A_stability_max_principle_rigid",
        a_ok,
        "max(dt/dt_crit)=%.4f (<1), p in [%.3e, %.3e], max_disp=%.1e" % (
            max_cfl, min_p_seen, max_p_seen, max_disp_seen),
    )

    # Check B: Transverse 1-D uniformity
    max_trans = max((c["result"]["max_transverse_rel"] for c in all_cases if not c["withheld"]), default=float("nan"))
    b_ok = (not any_withheld) and (max_trans <= TOL_TRANSVERSE)
    record(
        "B_transverse_uniformity",
        b_ok,
        "max_transverse_rel=%.3e (band <= %.1e)" % (max_trans, TOL_TRANSVERSE),
    )

    # Check C: Collar enforcement & far-field undisturbed pressure
    max_collar = max(
        (max(c["result"]["max_left_collar_err"], c["result"]["max_right_collar_err"])
         for c in all_cases if not c["withheld"]),
        default=float("nan"),
    )
    max_far = max((c["result"]["far_field_err"] for c in all_cases if not c["withheld"]), default=float("nan"))
    c_ok = (not any_withheld) and (max_collar <= TOL_COLLAR) and (max_far <= TOL_FAR_FIELD)
    record(
        "C_collar_and_far_field",
        c_ok,
        "max_collar_err=%.3e (<=%.1e), max_far_field_err=%.3e (<=%.1e)" % (
            max_collar, TOL_COLLAR, max_far, TOL_FAR_FIELD),
    )

    # Check D: Finest-delta accuracy against erf
    dl_ok = [c for c in delta_ladder if not c["withheld"]]
    finest = dl_ok[-1] if dl_ok else None
    if finest is not None:
        fl2 = finest["result"]["l2_rel"]
        flinf = finest["result"]["linf_rel"]
        d_ok = (fl2 <= TOL_FINEST_L2) and (flinf <= TOL_FINEST_LINF)
        record(
            "D_finest_delta_accuracy",
            d_ok,
            "delta=%.6f m: l2_rel=%.4e (<=%.1e), linf_rel=%.4e (<=%.1e)" % (
                finest["delta"], fl2, TOL_FINEST_L2, flinf, TOL_FINEST_LINF),
        )
    else:
        record("D_finest_delta_accuracy", False, "no completed delta-ladder cases")

    # Check E: delta-convergence rate
    deltas = [c["delta"] for c in dl_ok]
    dl_l2 = [c["result"]["l2_rel"] for c in dl_ok]
    dl_linf = [c["result"]["linf_rel"] for c in dl_ok]
    rate_delta_l2 = fit_rate(deltas, dl_l2)
    rate_delta_linf = fit_rate(deltas, dl_linf)
    monotone_delta = len(dl_l2) == len(DELTA_LADDER_DELTAS) and all(
        dl_l2[k + 1] < dl_l2[k] for k in range(len(dl_l2) - 1)
    )
    e_ok = monotone_delta and (RATE_DELTA_BAND[0] <= rate_delta_l2 <= RATE_DELTA_BAND[1])
    record(
        "E_delta_convergence",
        e_ok,
        "monotone=%s, l2_rate=%.3f (band [%.1f, %.1f]), linf_rate=%.3f" % (
            monotone_delta, rate_delta_l2, RATE_DELTA_BAND[0], RATE_DELTA_BAND[1], rate_delta_linf),
    )

    # Check F: m-convergence (self-convergence + classical plateau)
    ml_ok = [c for c in m_ladder if not c["withheld"]]
    m_self_diff = []
    for k in range(len(ml_ok) - 1):
        diff = profile_l2_diff(ml_ok[k]["profile"], ml_ok[k + 1]["profile"])
        m_self_diff.append({
            "m_from": ml_ok[k]["m"],
            "m_to": ml_ok[k + 1]["m"],
            "dx_to": ml_ok[k + 1]["dx"],
            "diff": diff,
        })
    m_vs_finest = []
    if len(ml_ok) >= 2:
        p_finest = ml_ok[-1]["profile"]
        for c in ml_ok[:-1]:
            m_vs_finest.append({
                "m": c["m"],
                "dx": c["dx"],
                "diff": profile_l2_diff(c["profile"], p_finest),
            })
    rate_m_self = fit_rate(
        [p["dx_to"] for p in m_self_diff],
        [p["diff"] for p in m_self_diff],
    )
    monotone_m = len(m_self_diff) == len(M_LADDER_MS) - 1 and all(
        m_self_diff[k + 1]["diff"] < m_self_diff[k]["diff"]
        for k in range(len(m_self_diff) - 1)
    )
    # Plateau check: compare finest m (m=6) against m=3 at the same delta
    m3_case = next((c for c in ml_ok if c["m"] == M_FIXED), None)
    m_finest_case = ml_ok[-1] if ml_ok else None
    if m3_case and m_finest_case:
        plateau_ratio = m_finest_case["result"]["l2_rel"] / m3_case["result"]["l2_rel"]
        plateau_ok = PLATEAU_LO <= plateau_ratio <= PLATEAU_HI
    else:
        plateau_ratio = float("nan")
        plateau_ok = False

    f_ok = monotone_m and (rate_m_self >= RATE_M_MIN) and plateau_ok
    record(
        "F_m_convergence",
        f_ok,
        "monotone_self=%s, self_rate=%.3f (>=%.1f), classical_plateau_ratio(m=%d/m=%d)=%.3f (band [%.2f, %.1f])" % (
            monotone_m, rate_m_self, RATE_M_MIN,
            m_finest_case["m"] if m_finest_case else -1,
            M_FIXED, plateau_ratio, PLATEAU_LO, PLATEAU_HI),
    )

    all_passed = all(ch["passed"] for ch in checks)
    return {
        "example": EXAMPLE,
        "host": HOST,
        "arch": ARCH,
        "all_passed": all_passed,
        "params": {
            "L": L, "k0": K0, "viscosity": VISCOSITY, "storage": STORAGE,
            "diffusivity": DIFFUSIVITY, "p_left": P_LEFT, "p_right": P_RIGHT,
            "t_end": T_END, "diffusion_length": 2.0 * math.sqrt(DIFFUSIVITY * T_END),
        },
        "rates": {
            "delta_l2": rate_delta_l2,
            "delta_linf": rate_delta_linf,
            "m_self": rate_m_self,
            "m_plateau_ratio": plateau_ratio,
        },
        "m_self_diff": m_self_diff,
        "m_vs_finest": m_vs_finest,
        "checks": checks,
        "delta_ladder": delta_ladder,
        "m_ladder": m_ladder,
    }


def plot(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; retrying plot under `uv run --with matplotlib`", flush=True)
        with open(REPORT, "w") as f:
            json.dump(report, f, indent=2, default=str)
        r = subprocess.run(
            ["uv", "run", "--quiet", "--with", "matplotlib",
             "python", os.path.abspath(__file__), "--plot-only"],
            cwd=REPO, text=True, capture_output=True,
        )
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr.strip()[-1500:], file=sys.stderr)
            print("plot FAILED under uv; JSON report still holds all measured numbers")
            return None
        return os.path.join(PLOTDIR, "convergence.png")

    os.makedirs(PLOTDIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

    dl = [c for c in report["delta_ladder"] if not c["withheld"]]
    ml = [c for c in report["m_ladder"] if not c["withheld"]]

    # (0, 0): Pressure profiles vs exact erf solution
    ax = axes[0][0]
    xs_exact = [L * i / 400.0 for i in range(401)]
    ps_exact = [exact_erf_pressure(x, T_END) / DP for x in xs_exact]
    ax.plot(xs_exact, ps_exact, "k-", lw=2.0, label=r"exact $\mathrm{erf}(x / 2\sqrt{Dt})$", zorder=5)
    for c in dl:
        xs = [p[0] for p in c["profile"]]
        ps = [(p[1] - P_LEFT) / DP for p in c["profile"]]
        ax.plot(xs, ps, "--", lw=1.2, label=r"$\delta = 1/%d$ m ($m=%d$)" % (round(1.0 / c["delta"]), c["m"]))
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(r"$(p - p_{\mathrm{left}}) / \Delta p$")
    ax.set_title(r"1-D pressure profiles at $t = %.2f$ s ($2\sqrt{Dt} = 0.2$ m)" % T_END)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (0, 1): Pointwise error |p - p_erf| / dP along x
    ax = axes[0][1]
    for c in dl:
        xs = [p[0] for p in c["profile"]]
        es = [abs(p[1] - exact_erf_pressure(p[0], T_END)) / DP for p in c["profile"]]
        ax.semilogy(xs, [max(e, 1e-16) for e in es], "-", lw=1.2,
                    label=r"$\delta = 1/%d$ m" % round(1.0 / c["delta"]))
    ax.set_xlim(0.0, 0.6)
    ax.set_ylim(1e-7, 1e-1)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(r"$|p - p_{\mathrm{erf}}| / \Delta p$")
    ax.set_title(r"Pointwise error vs classical $\mathrm{erf}$ ($\delta$-ladder)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # (1, 0): delta-convergence
    ax = axes[1][0]
    if dl:
        ds = [c["delta"] for c in dl]
        l2s = [c["result"]["l2_rel"] for c in dl]
        linfs = [c["result"]["linf_rel"] for c in dl]
        ax.loglog(ds, l2s, "o-", label=r"relative $L_2$ error")
        ax.loglog(ds, linfs, "s--", label=r"relative $L_\infty$ error")
        r = report["rates"]["delta_l2"]
        if l2s and not math.isnan(r):
            ax.loglog(ds, [l2s[0] * (d / ds[0]) ** r for d in ds], "k:",
                      label="fitted $L_2$ slope %.2f" % r)
            ax.loglog(ds, [l2s[0] * (d / ds[0]) ** 1.0 for d in ds], color="0.65", ls="-.",
                      label=r"$O(\delta)$ reference")
        ax.axhline(TOL_FINEST_L2, color="tab:blue", ls=":", alpha=0.5,
                   label="finest $L_2$ band (%.0e)" % TOL_FINEST_L2)
    ax.set_xlabel(r"horizon $\delta$ [m]")
    ax.set_ylabel(r"relative error vs $\mathrm{erf}$")
    ax.set_title(r"$\delta$-convergence ($m = \delta / \Delta x = %d$ fixed)" % M_FIXED)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # (1, 1): m-convergence
    ax = axes[1][1]
    if ml:
        ms = [c["m"] for c in ml]
        ax.semilogy(ms, [c["result"]["l2_rel"] for c in ml], "s-",
                    label=r"vs classical $\mathrm{erf}$ (plateaus at finite-$\delta$ offset)")
        sd = report["m_self_diff"]
        if sd:
            ax.semilogy([p["m_to"] for p in sd], [p["diff"] for p in sd], "^-",
                        label="successive self-diff (rate %.2f)" % report["rates"]["m_self"])
        vf = report["m_vs_finest"]
        if vf:
            ax.semilogy([p["m"] for p in vf], [p["diff"] for p in vf], "o:",
                        label=r"vs finest $m=%d$" % ml[-1]["m"])
    ax.set_xlabel(r"$m = \delta / \Delta x$")
    ax.set_ylabel("relative error / difference")
    ax.set_title(r"$m$-convergence ($\delta = 1/%d$ m fixed)" % round(1.0 / DELTA_FIXED))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("pd_pressure_diffusion_1d — Nonlocal Darcy Diffusion vs erf", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(PLOTDIR, "convergence.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("Wrote plot:", out_png, flush=True)
    return out_png


def main():
    ap = argparse.ArgumentParser(description="Verify pd_pressure_diffusion_1d against erf.")
    ap.add_argument("--max-secs", type=float, default=600.0, help="Per-case timeout [s].")
    ap.add_argument("--rerun", action="store_true", help="Ignore cached logs in out/.")
    ap.add_argument("--plot-only", action="store_true", help="Re-render plot from existing JSON.")
    ap.add_argument("--group", choices=("all", "delta", "m"), default="all",
                    help="Run only one ladder (for parallel execution) or all.")
    args = ap.parse_args()

    if args.plot_only:
        with open(REPORT) as f:
            report = json.load(f)
        plot(report)
        return 0

    exe_box = [None]

    delta_specs = [(d, M_FIXED) for d in DELTA_LADDER_DELTAS]
    m_specs = [(DELTA_FIXED, m) for m in M_LADDER_MS]

    if args.group == "delta":
        for d, m in delta_specs:
            run_case(exe_box, d, m, args.max_secs, rerun=args.rerun)
        return 0
    if args.group == "m":
        for d, m in m_specs:
            run_case(exe_box, d, m, args.max_secs, rerun=args.rerun)
        return 0

    cache = {}
    delta_ladder = []
    for d, m in delta_specs:
        cid = case_id(d, m)
        cache[cid] = run_case(exe_box, d, m, args.max_secs, rerun=args.rerun)
        delta_ladder.append(cache[cid])

    m_ladder = []
    for d, m in m_specs:
        cid = case_id(d, m)
        if cid not in cache:
            cache[cid] = run_case(exe_box, d, m, args.max_secs, rerun=args.rerun)
        m_ladder.append(cache[cid])

    print("\n=== VERIFICATION SUMMARY ===", flush=True)
    report = analyse(delta_ladder, m_ladder)

    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("Wrote report:", REPORT, flush=True)

    plot(report)

    print("\nOVERALL:", "PASS" if report["all_passed"] else "FAIL", flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
