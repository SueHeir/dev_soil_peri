#!/usr/bin/env python3
"""Gate 2: elastic bar vs analytic, with delta- and m-convergence ladders.

A free-standing 3-D bar is loaded in uniaxial tension by prescribing only the
*axial* displacement in a collar of thickness delta at each end.  The lateral
faces are traction free and the collars constrain no transverse degree of
freedom, so the lateral contraction -- and hence the recovered Poisson's ratio
-- is a prediction of the model, not an imposed boundary condition.  That makes
nu_meas the headline number: it is the one quantity the shipped bond-based tier
can never get right for anything but nu = 1/4.

ANALYTIC REFERENCE.  Classical linear elasticity, uniform uniaxial stress:

    u_x = eps (x - x_c),  u_y = -nu eps (y - y_c),  u_z = -nu eps (z - z_c)
    collar reaction      R   = E eps H W

CONVERGENCE LADDERS (Bobaru, Yang, Alves, Silling, Askari & Xu, *Convergence,
adaptive refinement, and scaling in 1D peridynamics*, Int. J. Numer. Meth.
Engng **77** (6) (2009) 852-877, doi:10.1002/nme.2439, which defines both
ladders in these terms):

  * delta-convergence: m = delta/dx held fixed while delta and dx are refined
    together.  The nonlocal problem itself approaches the classical one, so the
    error against the analytic field above must fall at a measurable rate.
  * m-convergence: delta held fixed while dx is refined, i.e. m increased.
    This refines the one-point quadrature of a *fixed* nonlocal problem, so the
    error against the classical field converges to the O(delta^2) nonlocal
    offset rather than to zero.  Reporting it as if it should vanish would be
    wrong, so this script reports both the analytic-field error (expected to
    plateau) and the successive-difference self-convergence rate of the axial
    displacement profile (expected to fall).

CHECKS, with every band stated here and derived before the run:

  A. RELAXATION.  Each case's quenched-dynamics residual force on free points
     must satisfy resid_rel <= 1.0e-2, where the normaliser is the axial force
     one cell column carries at the applied strain.  A case that misses this is
     not converged and is reported as such rather than quoted.
  B. REACTION BALANCE.  |R_left + R_right| / |R_left| <= 2.0e-2: the two collars
     must balance, or the body is not in equilibrium.
  C. YOUNG'S MODULUS.  |E_collar/E_in - 1| <= 5.0e-2 at the finest delta, from
     the collar reaction divided by the cross-section and the applied strain.
  D. POISSON'S RATIO (headline).  |nu_meas - nu_in| <= 2.0e-2 at the finest
     delta of the delta-ladder, and the same at mid-resolution for each nu in
     the nu-sweep.  The band is set by the surface-corrected LPS lateral
     response at these m values, not by what comes out.
  E. nu IS GENUINELY NOT 1/4.  At nu_in = 0.35 the measured nu must sit at
     least 5x its own band away from 1/4.  Without this, D could be passed by a
     model that quietly still produced 1/4 for an input near it.
  F. delta-CONVERGENCE RATE.  The L2 displacement error against the analytic
     field must fall monotonically along the delta-ladder, with an observed
     least-squares rate in [0.8, 2.5].  Peridynamic delta-convergence to local
     elasticity is O(delta) to O(delta^2) depending on the boundary treatment
     and the surface correction; this brackets that range.  The observed rate is
     reported whether or not it lands in the band.
  G. m-CONVERGENCE.  The successive-difference self-convergence rate of the
     mid-span axial profile must be >= 0.8, and the analytic-field error along
     the m-ladder must *not* fall below the delta-ladder error at the same
     delta by more than a factor of 2 -- i.e. it plateaus at the nonlocal
     offset, as the reference predicts.

WEAKNESS, stated plainly.  The m-ladder has three rungs (the minimum for a
self-convergence rate) and the delta-ladder has four rungs (delta/H = 0.30,
0.20, 0.15, 0.10).  Equilibrium is reached by quenched dynamics rather than a
linear solve, so "converged" means "residual below band A".  A case that hits
its wall-clock cap is recorded WITHHELD, and then the sweep fails, because every
case is needed by a check.  `--smoke` leaves out the finest delta, the slowest
case, so there C, D and F use the first three rungs.  The
reference is the classical analytic field, not an independent peridynamic code
or an experiment, so this gates the nonlocal-to-local limit and the elastic
constants, not the nonlocal solution itself.  Single-process throughout: no
multi-rank result is claimed.

Run from the repository root:  $BENCH_PYTHON examples/st_bar_convergence/sweep.py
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
EXAMPLE = "st_bar_convergence"
# Every case records the machine it actually ran on: a group-parallel sweep can
# legitimately be split across hosts, and a rate quoted from a mixed-host ladder
# has to say so.  MAC_RUN_HOST is set by fleet/bin/mac-run on the Mac minis.
HOST = host_label()
ARCH = "%s/%s" % (os.uname().sysname, os.uname().machine)
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT = os.path.join(HERE, "convergence_report.json")
# --check writes its report here instead (out/ is gitignored), so CI and local
# verification runs never rewrite the committed report or plot.
CHECK_REPORT = os.path.join(OUTDIR, "check", "convergence_report.json")

# --- pre-stated bands (see module docstring) --------------------------------
TOL_RESID = 1.0e-2       # A
TOL_BALANCE = 2.0e-2     # B
TOL_E = 5.0e-2           # C
TOL_NU = 2.0e-2          # D
NU_SEPARATION = 5.0      # E: multiples of TOL_NU away from 1/4
RATE_DELTA_BAND = (0.8, 2.5)   # F
RATE_M_MIN = 0.8         # G
PLATEAU_FACTOR = 2.0     # G

# --- geometry and material (fixed across the whole sweep) -------------------
L = 0.024                # bar length [m]
H = 0.012                # bar height and width [m]
E_IN = 2.0e11            # Pa
RHO = 7850.0             # kg/m^3
STRAIN = 1.0e-4
C_P = math.sqrt(E_IN / RHO)      # 5048 m/s
TRANSITS = 16.0          # bar transits of relaxation time, fixed across cases
COURANT = 0.12           # dt = COURANT * dx / c_p
NU_LADDER = 0.3          # nu used for both convergence ladders
NU_SWEEP = [0.1, 0.3, 0.35]      # D/E, at the mid resolution

DX_DELTA_LADDER = [0.0012, 0.0008, 0.0006, 0.0004]   # m = 3 throughout (delta/H = 0.30..0.10)
N_DELTA_SMOKE = 3        # rungs of it in the smoke run
DX_M_LADDER = [0.0012, 0.0008, 0.0006]       # delta fixed -> m = 2, 3, 4
DELTA_FIXED = 0.0024
M_FIXED = 3.0
DX_MID = 0.0008


def case_id(dx, delta, nu):
    return "dx%.4f_d%.4f_nu%.3f" % (dx * 1e3, delta * 1e3, nu)


def make_config(dx, delta, nu, path):
    """Rewrite the shipped config for one (dx, delta, nu) case.

    Only the discretisation, the timestep/step count and nu change; every
    quadrature option (influence, partial_volume, weighted_volume,
    surface_correction) stays exactly as shipped.
    """
    with open(BASE_CONFIG) as f:
        text = f.read()
    nx, ny = int(round(L / dx)), int(round(H / dx))
    dt = COURANT * dx / C_P
    steps = int(round(TRANSITS * (L / C_P) / dt))
    report_every = max(1, steps // 6)
    pad = delta + 2 * dx
    subs = [
        (r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta),
        (r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx),
        (r"(?m)^poisson_ratio\s*=.*$", "poisson_ratio = %.17g" % nu),
        (r"(?m)^youngs_mod\s*=.*$", "youngs_mod = %.17g" % E_IN),
        (r"(?m)^density\s*=.*$", "density = %.17g" % RHO),
        (r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.05 * delta)),
        (r"(?m)^strain\s*=.*$", "strain = %.17g" % STRAIN),
        (r"(?m)^collar\s*=.*$", "collar = %.17g" % delta),
        (r"(?m)^report_every\s*=.*$", "report_every = %d" % report_every),
        (r"(?m)^steps\s*=.*$", "steps = %d" % steps),
        (r"(?m)^dt\s*=.*$", "dt = %.17g" % dt),
        (r"(?m)^thermo\s*=.*$", "thermo = %d" % report_every),
        (r"(?m)^x_low\s*=.*$", "x_low = %.17g" % (-pad)),
        (r"(?m)^x_high\s*=.*$", "x_high = %.17g" % (nx * dx + pad)),
        (r"(?m)^y_low\s*=.*$", "y_low = %.17g" % (-pad)),
        (r"(?m)^y_high\s*=.*$", "y_high = %.17g" % (ny * dx + pad)),
        (r"(?m)^z_low\s*=.*$", "z_low = %.17g" % (-pad)),
        (r"(?m)^z_high\s*=.*$", "z_high = %.17g" % (ny * dx + pad)),
    ]
    for pat, rep in subs:
        text, n = re.subn(pat, rep, text, count=1)
        if n != 1:
            sys.exit("config template: pattern %r matched %d times" % (pat, n))
    # The two `max = [...]` lines (lattice and [bar]) both become the bar box.
    text = re.sub(r"(?m)^max\s*=\s*\[.*$",
                  "max = [%.17g, %.17g, %.17g]" % (nx * dx, ny * dx, ny * dx),
                  text)
    with open(path, "w") as f:
        f.write(text)
    return {"dx": dx, "delta": delta, "nu": nu, "m_ratio": delta / dx,
            "nx": nx, "ny": ny, "npoints": nx * ny * ny, "dt": dt,
            "steps": steps, "bar_max": [nx * dx, ny * dx, ny * dx]}


def parse(out):
    res = {"result": {}, "relax": [], "profile": []}
    for line in out.splitlines():
        if line.startswith("RESULT "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        res["result"][k] = float(v)
                    except ValueError:
                        res["result"][k] = v
        elif line.startswith("RELAX "):
            kv = {}
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        kv[k] = float(v)
                    except ValueError:
                        kv[k] = v
            res["relax"].append(kv)
        elif line.startswith("PROFILE "):
            p = line.split()
            res["profile"].append((float(p[1]), float(p[2])))
    res["done"] = "BAR_CONVERGENCE_DONE" in out
    return res


def host_of_log(log):
    """Host recorded in a case log by the run that produced it, if any.

    A reused log may have been produced on a different machine than the one
    merging the report, so the host travels with the log rather than being
    assumed.  `None` means the log predates host stamping.
    """
    sidecar = log + ".host"
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            return f.read().strip() or None
    return None


def arch_of_log(log):
    """Architecture recorded in a case log by the run that produced it, if any."""
    sidecar = log + ".arch"
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            return f.read().strip() or None
    return None


def run_case(meta, tag, max_secs):
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    log = os.path.join(OUTDIR, "run_%s.log" % tag)
    cmd = ["cargo", "run", "--release", "--no-default-features", "--features",
           "precision-double", "--example", EXAMPLE, "--",
           os.path.relpath(cfg, REPO)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True,
                           timeout=max_secs)
        out, rc = r.stdout, r.returncode
        stop = "completed" if rc == 0 else "nonzero_exit"
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        rc, stop = None, "wall_clock_cap"
    wall = time.time() - t0
    with open(log, "w") as f:
        f.write(out)
    with open(log + ".host", "w") as f:
        f.write(HOST)
    with open(log + ".arch", "w") as f:
        f.write(ARCH)
    parsed = parse(out)
    parsed.update({"meta": meta, "tag": tag, "wall_secs": wall,
                   "stop_reason": stop, "returncode": rc,
                   "host": HOST, "arch": ARCH,
                   "withheld": stop != "completed" or not parsed["done"]})
    return parsed


def fit_rate(hs, errs):
    """Least-squares slope of log(err) vs log(h)."""
    pts = [(math.log(h), math.log(e)) for h, e in zip(hs, errs)
           if h > 0 and e > 0]
    if len(pts) < 2:
        return float("nan")
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return float("nan")
    return (n * sxy - sx * sy) / den


def _dedup_profile(prof):
    """Average duplicate x entries (even-ny lattices have 4 centreline rows)."""
    buckets = {}
    for x, u in prof:
        k = round(x, 12)
        buckets.setdefault(k, []).append(u)
    return sorted((x, sum(vs) / len(vs)) for x, vs in buckets.items())


def profile_diff(a, b):
    """Relative L2 difference of two axial profiles, on the coarser x grid.

    Deduplicates even-ny centreline rows and linearly interpolates the finer
    profile onto the coarser x coordinates so non-coincident cell centres do
    not introduce an O(dx) sampling shift.
    """
    a = _dedup_profile(a)
    b = _dedup_profile(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    num = den = 0.0
    for x, u in a:
        if x < b[0][0] or x > b[-1][0]:
            continue
        for k in range(len(b) - 1):
            x0, u0 = b[k]
            x1, u1 = b[k + 1]
            if x0 <= x <= x1:
                t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
                ub = u0 + t * (u1 - u0)
                num += (u - ub) ** 2
                den += ub * ub
                break
    return math.sqrt(num / den) if den > 0 else float("nan")


def plot(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        # linux-x86_64's python3 has no matplotlib; uv can supply one without
        # touching the interpreter. Re-enter this file's --plot-only path.
        print("matplotlib unavailable; retrying the plot under "
              "`uv run --with matplotlib`")
        with open(REPORT, "w") as f:
            json.dump(report, f, indent=2, default=str)
        r = subprocess.run(["uv", "run", "--quiet", "--with", "matplotlib",
                            "python", os.path.abspath(__file__), "--plot-only"],
                           cwd=REPO, text=True, capture_output=True)
        print(r.stdout.strip() or r.stderr.strip()[-1500:])
        if r.returncode != 0:
            print("plot FAILED under uv; the JSON report still holds every "
                  "measured number")
            return None
        return os.path.join(PLOTDIR, "convergence.png")
    os.makedirs(PLOTDIR, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

    dl = [c for c in report["delta_ladder"] if not c["withheld"]]
    ml = [c for c in report["m_ladder"] if not c["withheld"]]

    a = ax[0][0]
    if dl:
        d = [c["result"]["delta"] for c in dl]
        e = [c["result"]["l2_rel"] for c in dl]
        a.loglog(d, e, "o-", label="measured L2 error")
        r = report["rates"]["delta_l2"]
        if e and not math.isnan(r):
            ref = [e[0] * (dd / d[0]) ** r for dd in d]
            a.loglog(d, ref, "k--", label="observed rate %.2f" % r)
            lo, hi = RATE_DELTA_BAND
            a.loglog(d, [e[0] * (dd / d[0]) ** lo for dd in d], ":", color="0.6",
                     label="band %.1f-%.1f" % (lo, hi))
            a.loglog(d, [e[0] * (dd / d[0]) ** hi for dd in d], ":", color="0.6")
    a.set_xlabel(r"horizon $\delta$ [m]")
    a.set_ylabel("relative $L_2$ displacement error")
    a.set_title(r"$\delta$-convergence ($m=\delta/\Delta x=%g$ fixed)" % M_FIXED)
    a.grid(True, which="both", alpha=0.3)
    a.legend(fontsize=8)

    a = ax[0][1]
    if ml:
        m = [c["result"]["m_ratio"] for c in ml]
        a.semilogy(m, [c["result"]["l2_rel"] for c in ml], "s-",
                   label="vs analytic (plateaus:\nthe $O(\\delta^2)$ nonlocal offset)")
        sd = report["m_self_diff"]
        if sd:
            a.semilogy([p["m_to"] for p in sd], [p["diff"] for p in sd], "^-",
                       label="successive self-difference")
    a.set_xlabel(r"$m = \delta/\Delta x$")
    a.set_ylabel("relative error / difference")
    a.set_title(r"$m$-convergence ($\delta=%.1f$ mm fixed)" % (DELTA_FIXED * 1e3))
    a.grid(True, which="both", alpha=0.3)
    a.legend(fontsize=8)

    a = ax[1][0]
    allc = dl + [c for c in ml if c not in dl] + \
        [c for c in report["nu_sweep"] if not c["withheld"]]
    if allc:
        for c in allc:
            a.plot(c["result"]["nu_in"], c["result"]["nu_meas"], "o",
                   label=None)
        nus = sorted({c["result"]["nu_in"] for c in allc})
        a.plot([min(nus) - 0.05, max(nus) + 0.05],
               [min(nus) - 0.05, max(nus) + 0.05], "k-", lw=1, label="exact")
        for s in (+1, -1):
            a.plot([min(nus) - 0.05, max(nus) + 0.05],
                   [min(nus) - 0.05 + s * TOL_NU, max(nus) + 0.05 + s * TOL_NU],
                   "k--", lw=0.8, label="band $\\pm%.2f$" % TOL_NU if s > 0 else None)
        a.axhline(0.25, color="crimson", ls=":",
                  label=r"bond-based: $\nu\equiv 1/4$")
    a.set_xlabel(r"input $\nu$")
    a.set_ylabel(r"measured $\nu$ (lateral contraction)")
    a.set_title(r"Poisson's ratio is a prediction, not an input")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=8)

    a = ax[1][1]
    for c in allc:
        if c["profile"]:
            xs = [p[0] for p in c["profile"]]
            us = [p[1] for p in c["profile"]]
            a.plot(xs, us, "-", lw=1,
                   label="m=%.1f, $\\delta$=%.1fmm" % (
                       c["result"]["m_ratio"], c["result"]["delta"] * 1e3))
    xc = 0.5 * L
    a.plot([0, L], [STRAIN * (0 - xc), STRAIN * (L - xc)], "k--", lw=1.2,
           label="analytic $\\varepsilon(x-x_c)$")
    a.set_xlabel("x [m]")
    a.set_ylabel(r"axial displacement $u_x$ [m]")
    a.set_title("Mid-span axial displacement profile")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=7)

    verdict = "PASS" if not report["failures"] else "FAIL"
    fig.suptitle("dev_soil_peri st_bar_convergence - ordinary state-based PD "
                 "(LPS) - %s" % verdict, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(PLOTDIR, "convergence.png")
    fig.savefig(out, dpi=130)
    print("wrote %s" % os.path.relpath(out, REPO))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-secs", type=float, default=7200.0,
                    help="wall-clock cap per case, against a hang (default 7200 s)")
    ap.add_argument("--smoke", action="store_true",
                    help="leave out the finest rung of the delta-ladder, which "
                         "takes longer than all the others together")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--group", default="all",
                    choices=["all", "delta", "m", "nu"],
                    help="run only one ladder, so the groups can be launched "
                         "as concurrent jobs; a later --group all pass reuses "
                         "their logs")
    ap.add_argument("--reuse", action="store_true", default=None,
                    help="parse an existing completed out/run_<tag>.log "
                         "instead of re-running that case (default, except "
                         "under --check)")
    ap.add_argument("--no-reuse", dest="reuse", action="store_false")
    ap.add_argument("--plot-only", action="store_true",
                    help="re-render the plot from the committed JSON report "
                         "without re-running anything")
    ap.add_argument("--check", action="store_true",
                    help="verification mode for CI: run every case fresh "
                         "(implies --no-reuse unless --reuse is given) and "
                         "apply every gate, but write the report to "
                         "out/check/ (gitignored) and skip the plot, so the "
                         "committed convergence_report.json and "
                         "plots/convergence.png are left untouched")
    args = ap.parse_args()
    if args.check and args.plot_only:
        ap.error("--check and --plot-only are mutually exclusive")
    if args.reuse is None:
        args.reuse = not args.check

    if args.plot_only:
        with open(REPORT) as f:
            plot(json.load(f))
        return

    os.makedirs(OUTDIR, exist_ok=True)
    if not args.skip_build:
        print("building %s (release, --no-default-features)..." % EXAMPLE)
        r = subprocess.run(["cargo", "build", "--release",
                            "--no-default-features", "--features",
                            "precision-double", "--example", EXAMPLE],
                           cwd=REPO, text=True, capture_output=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            print(r.stderr[-3000:])
            sys.exit("BUILD FAILED")

    failures, withheld = [], []
    cache = {}

    def get(dx, delta, nu, group):
        # By name: M_FIXED * dx and DELTA_FIXED differ in the last digit.
        key = tag = case_id(dx, delta, nu)
        if key in cache:
            return cache[key]
        meta = make_config(dx, delta, nu, os.path.join(OUTDIR,
                                                       "config_%s.toml" % tag))
        log = os.path.join(OUTDIR, "run_%s.log" % tag)
        if args.reuse and os.path.exists(log):
            with open(log) as f:
                prev = parse(f.read())
            if prev["done"]:
                prev.update({"meta": meta, "tag": tag, "wall_secs": None,
                             "stop_reason": "reused_log", "returncode": 0,
                             "host": host_of_log(log), "arch": arch_of_log(log),
                             "withheld": False})
                print("  reusing %s (completed log on disk)" % tag)
                cache[key] = prev
                return prev
        if args.group != "all" and args.group != group:
            placeholder = {"meta": meta, "tag": tag, "result": {}, "relax": [],
                           "profile": [], "done": False, "wall_secs": None,
                           "stop_reason": "not_in_this_group",
                           "returncode": None, "withheld": True}
            cache[key] = placeholder
            return placeholder
        print("  running %s (%d points, m=%.3f, %d steps, dt=%.3e)..." % (
            tag, meta["npoints"], meta["m_ratio"], meta["steps"], meta["dt"]))
        c = run_case(meta, tag, args.max_secs)
        print("    %s in %.1f s" % (c["stop_reason"], c["wall_secs"]))
        if c["withheld"]:
            withheld.append("%s: %s" % (tag, c["stop_reason"]))
        cache[key] = c
        return c

    def check(ok, label, detail):
        print("  %-5s %s  %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    report = {"bands": {"resid": TOL_RESID, "balance": TOL_BALANCE,
                        "E": TOL_E, "nu": TOL_NU,
                        "rate_delta": list(RATE_DELTA_BAND),
                        "rate_m_min": RATE_M_MIN,
                        "plateau_factor": PLATEAU_FACTOR},
              "fixed": {"L": L, "H": H, "E_in": E_IN, "rho": RHO,
                        "strain": STRAIN, "c_p": C_P, "transits": TRANSITS,
                        "courant": COURANT, "max_secs": args.max_secs},
              "host": host_label(),
              "arch": "%s/%s" % (os.uname().sysname, os.uname().machine)}

    print("\n=== delta-ladder (m = %g fixed), nu = %g ===" % (M_FIXED, NU_LADDER))
    report["delta_ladder"] = [get(dx, M_FIXED * dx, NU_LADDER, "delta")
                              for dx in (DX_DELTA_LADDER[:N_DELTA_SMOKE] if args.smoke
                                         else DX_DELTA_LADDER)]
    print("\n=== m-ladder (delta = %.1f mm fixed), nu = %g ===" % (
        DELTA_FIXED * 1e3, NU_LADDER))
    report["m_ladder"] = [get(dx, DELTA_FIXED, NU_LADDER, "m")
                          for dx in DX_M_LADDER]
    print("\n=== nu-sweep at dx = %.1f mm, m = %g ===" % (DX_MID * 1e3, M_FIXED))
    report["nu_sweep"] = [get(DX_MID, M_FIXED * DX_MID, nu, "nu")
                          for nu in NU_SWEEP]

    allc = [c for c in cache.values() if c["stop_reason"] != "not_in_this_group"]
    if args.group != "all":
        print("\n=== group '%s' only: %d case(s) run, analysis deferred to a "
              "later --group all pass ===" % (args.group, len(allc)))
        for c in allc:
            print("  %s: %s in %s s" % (c["tag"], c["stop_reason"],
                                        "%.1f" % c["wall_secs"]
                                        if c["wall_secs"] else "-"))
        bad = [c["tag"] for c in allc if c["withheld"]]
        if bad:
            print("  WITHHELD: %s" % ", ".join(bad))
            sys.exit(1)
        return
    print("\n=== A/B: relaxation and equilibrium (bands %.0e, %.0e) ===" % (
        TOL_RESID, TOL_BALANCE))
    for c in allc:
        if c["withheld"]:
            print("  WITHHELD %s  %s" % (c["tag"], c["stop_reason"]))
            continue
        res = c["result"]
        check(res["resid_rel"] <= TOL_RESID, "A/resid %s" % c["tag"],
              "resid_rel = %.3e (band %.0e), ke = %.3e J" % (
                  res["resid_rel"], TOL_RESID, res["ke"]))
        bal = abs(res["E_left"] - res["E_right"]) / max(abs(res["E_left"]), 1e-300)
        check(bal <= TOL_BALANCE, "B/balance %s" % c["tag"],
              "|E_left - E_right|/E_left = %.3e (band %.0e)" % (
                  bal, TOL_BALANCE))

    print("\n=== C/D/E: elastic constants ===")
    fine = [c for c in report["delta_ladder"] if not c["withheld"]]
    if fine:
        c = fine[-1]
        res = c["result"]
        e_err = res["E_left"] / res["E_in"] - 1.0
        check(abs(e_err) <= TOL_E, "C/E",
              "finest delta: E_collar = %.6e Pa, E_in = %.6e Pa, rel %+.3e "
              "(band %.0e)" % (res["E_left"], res["E_in"], e_err, TOL_E))
        nu_err = res["nu_meas"] - res["nu_in"]
        check(abs(nu_err) <= TOL_NU, "D/nu",
              "finest delta: nu_meas = %.6f, nu_in = %.6f, diff %+.4f "
              "(band %.2f)" % (res["nu_meas"], res["nu_in"], nu_err, TOL_NU))
    else:
        failures.append("C/D: no delta-ladder case completed")
    for c in report["nu_sweep"]:
        if c["withheld"]:
            continue
        res = c["result"]
        d = res["nu_meas"] - res["nu_in"]
        check(abs(d) <= TOL_NU, "D/nu %s" % c["tag"],
              "nu_meas = %.6f vs nu_in = %.6f, diff %+.4f (band %.2f)" % (
                  res["nu_meas"], res["nu_in"], d, TOL_NU))
        if abs(res["nu_in"] - 0.35) < 1e-9:
            sep = abs(res["nu_meas"] - 0.25)
            check(sep >= NU_SEPARATION * TOL_NU, "E/not-quarter",
                  "nu_in = 0.35 gives nu_meas = %.6f, which is %.4f from 1/4 "
                  "(must be >= %gx the %.2f band = %.2f)" % (
                      res["nu_meas"], sep, NU_SEPARATION, TOL_NU,
                      NU_SEPARATION * TOL_NU))

    print("\n=== F: delta-convergence rate (band %.1f-%.1f) ===" % RATE_DELTA_BAND)
    rates = {}
    if len(fine) >= 2:
        d = [c["result"]["delta"] for c in fine]
        e = [c["result"]["l2_rel"] for c in fine]
        rates["delta_l2"] = fit_rate(d, e)
        mono = all(e[i + 1] < e[i] for i in range(len(e) - 1))
        check(mono, "F/monotone",
              "L2 error over delta = %s mm is %s" % (
                  ["%.2f" % (x * 1e3) for x in d], ["%.4e" % x for x in e]))
        lo, hi = RATE_DELTA_BAND
        check(lo <= rates["delta_l2"] <= hi, "F/rate",
              "observed L2 rate = %.3f over %d rungs (band %.1f-%.1f)" % (
                  rates["delta_l2"], len(fine), lo, hi))
        nu_e = [abs(c["result"]["nu_meas"] - c["result"]["nu_in"]) for c in fine]
        rates["delta_nu"] = fit_rate(d, nu_e)
        print("        observed nu-error rate = %.3f (reported, not gated: "
              "%s)" % (rates["delta_nu"], ["%.3e" % x for x in nu_e]))
        e_collar_e = [abs(c["result"]["E_left"] / c["result"]["E_in"] - 1.0)
                      for c in fine]
        rates["delta_E"] = fit_rate(d, e_collar_e)
        print("        observed E_collar-error rate = %.3f (reported, not gated: "
              "%s)" % (rates["delta_E"], ["%.3e" % x for x in e_collar_e]))
    else:
        failures.append("F: fewer than 2 delta-ladder cases completed")

    print("\n=== G: m-convergence (self-rate >= %.1f, plateau factor %.1f) ==="
          % (RATE_M_MIN, PLATEAU_FACTOR))
    mok = [c for c in report["m_ladder"] if not c["withheld"]]
    report["m_self_diff"] = []
    if len(mok) >= 2:
        for i in range(len(mok) - 1):
            dmod = profile_diff(mok[i]["profile"], mok[i + 1]["profile"])
            report["m_self_diff"].append({
                "m_from": mok[i]["result"]["m_ratio"],
                "m_to": mok[i + 1]["result"]["m_ratio"],
                "dx_from": mok[i]["result"]["dx"], "diff": dmod})
            print("        m %.2f -> %.2f: profile self-difference %.4e" % (
                mok[i]["result"]["m_ratio"], mok[i + 1]["result"]["m_ratio"],
                dmod))
        if len(report["m_self_diff"]) >= 2:
            hs = [p["dx_from"] for p in report["m_self_diff"]]
            es = [p["diff"] for p in report["m_self_diff"]]
            rates["m_self"] = fit_rate(hs, es)
            check(rates["m_self"] >= RATE_M_MIN, "G/self-rate",
                  "observed self-convergence rate = %.3f over %s "
                  "(band >= %.1f)" % (rates["m_self"], ["%.3e" % x for x in es],
                                      RATE_M_MIN))
        else:
            print("        only one successive pair: self-rate not computable, "
                  "reported as WITHHELD")
            withheld.append("G/self-rate: needs 3 completed m-ladder rungs")
        # plateau: the m-ladder error must not keep falling like the delta one
        e_m = [c["result"]["l2_rel"] for c in mok]
        same = [c for c in fine
                if abs(c["result"]["delta"] - DELTA_FIXED) < 1e-12]
        ref = same[0]["result"]["l2_rel"] if same else e_m[0]
        worst = min(e_m)
        check(worst >= ref / PLATEAU_FACTOR, "G/plateau",
              "m-ladder L2 error %s stays within %.1fx of the delta=%.1fmm "
              "value %.4e (expected: it converges to the nonlocal offset, "
              "not to zero)" % (["%.4e" % x for x in e_m], PLATEAU_FACTOR,
                                DELTA_FIXED * 1e3, ref))
    else:
        failures.append("G: fewer than 2 m-ladder cases completed")

    report["rates"] = rates
    report["failures"] = failures
    report["withheld"] = withheld
    if args.check:
        report_path = CHECK_REPORT
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
    else:
        report_path = REPORT
        plot(report)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("wrote %s" % os.path.relpath(report_path, REPO))

    print("\n--- observed rates ---")
    for k, v in rates.items():
        print("  %-10s %.4f" % (k, v))
    if withheld:
        print("\n%d CASE(S)/CHECK(S) WITHHELD:" % len(withheld))
        for w in withheld:
            print("  - %s" % w)
    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for f_ in failures:
            print("  - %s" % f_)
    if withheld or failures:
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
