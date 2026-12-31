#!/usr/bin/env python3
"""Validation gate: 1D transient peridynamic heat conduction vs analytic references.

Validates `PeriThermalPlugin` (with `dim = 1`, `surface_correction = true`, and
volumetric `FixedLayer` Dirichlet boundaries) against the classical continuum
solutions in `examples/pd_heat_conduction_1d/reference.py` across four suites:

  1. TRANSIENT SLAB (0 < x < L, L = 1.0, alpha = 1.0, T0 = 20 K, T1 = 100 K):
     Isothermal faces at x = 0 and x = L compared to the Carslaw-Jaeger Fourier
     sine series (`reference.slab_fourier_temperature`) at Fo = 0.05 and Fo = 0.20.
  2. SEMI-INFINITE BODY (0 < x < 2.0, face at x = 0 held at T0, far end at T1):
     Compared to `reference.semi_infinite_erfc_temperature` at t = 0.02 and
     t = 0.05 over the active thermal penetration zone x in (0, 1.0], plus a
     far-field undisturbed check for x >= 1.8.
  3. delta-CONVERGENCE LADDER (transient slab at Fo = 0.20, m = delta/dx = 3):
     4 rungs with delta in [0.12, 0.06, 0.03, 0.015] m and dx in [0.04, 0.02,
     0.01, 0.005] m. The nonlocal operator and boundary layer approach the
     classical local PDE as delta -> 0.
  4. m-CONVERGENCE LADDER (transient slab at Fo = 0.20, fixed delta = 0.08 m):
     4 rungs with m in [2, 4, 8, 16] (dx in [0.04, 0.02, 0.01, 0.005] m).
     Refining dx at fixed delta converges to the *nonlocal* continuum solution
     at delta = 0.08 m, NOT to the classical local PDE (Bobaru et al. 2009;
     Bobaru & Duangpanya 2010). We therefore gate both the successive-difference
     self-convergence rate and the finite nonlocal offset plateau.
  5. MIRROR-COLLAR delta-CONVERGENCE LADDER (same 4 rungs, mode = "mirror"):
     Odd-reflected Dirichlet collars (Oterkus, Madenci & Agwai 2014) remove the
     O(delta) boundary-layer shift of constant collars and recover second-order
     O(delta^2) convergence to the classical local Fourier solution.
  6. MIRROR-COLLAR m-CONVERGENCE LADDER (same 4 rungs, mode = "mirror"):
     Measures quadrature self-convergence and the smaller O(delta^2) bulk
     nonlocal offset plateau at fixed delta = 0.08 m vs constant collars.

WHY 2*delta FIXED LAYERS + SURFACE CORRECTION:
  On a 1D uniform lattice with full cell volumes V_j = dx and integer m = delta/dx,
  the uncorrected discrete Riemann sum over-predicts the classical conductivity by
  (m + 1) / m (+33% at m = 3), which would prevent delta-convergence at fixed m.
  Enabling `surface_correction = true` rescales the discrete kernel by m / (m + 1)
  so the interior second moment matches k exactly. Extending each FixedLayer to
  depth 2 * delta guarantees that every fictitious-layer point bonded to an
  interior point also has a complete symmetric family, avoiding artificial
  boundary-factor amplification across the interface.

PRE-STATED PASS BANDS (derived before running):
  A. REFERENCE SELFTEST.  `reference.selftest()` passes with zero failures.
  B. STABILITY.           dt / dt_max < 0.5 on every simulation in all 4 suites.
  C. TRANSIENT SLAB (delta = 0.015, m = 3):
       Fo = 0.05: rel_L2 <= 2.5e-2, rel_Linf <= 5.0e-2
       Fo = 0.20: rel_L2 <= 2.0e-2, rel_Linf <= 3.0e-2
       Symmetry:  max |T(x) - T(L - x)| / |T1 - T0| <= 1.0e-12
       Bounds:    T0 - 1.0e-12 <= T <= T1 + 1.0e-12
  D. SEMI-INFINITE (delta = 0.015, m = 3, L_semi = 2.0):
       t = 0.02 (x <= 1.0): rel_L2 <= 2.5e-2, rel_Linf <= 5.0e-2
       t = 0.05 (x <= 1.0): rel_L2 <= 2.0e-2, rel_Linf <= 3.5e-2
       Far field (x >= 1.8): max |T(x) - T1| / |T1 - T0| <= 1.0e-6
  E. delta-CONVERGENCE (Fo = 0.20, m = 3, 4 rungs):
       rel_L2 decreases strictly monotonically with delta;
       least-squares log-log rate p_delta in [0.8, 2.2] (O(delta) boundary layer
       to O(delta^2) bulk nonlocal dispersion).
  F. m-CONVERGENCE (Fo = 0.20, delta = 0.08, m = 2, 4, 8, 16):
       successive-difference L2 norm decreases strictly monotonically with m;
       least-squares self-convergence rate p_m >= 0.8;
       local-reference error at m = 16 stays within [0.25, 2.0] of the m = 4
       error (finite nonlocal offset plateau, not vanishing to zero).
  G. MIRROR delta-CONVERGENCE (Fo = 0.20, m = 3, 4 rungs, mode = "mirror"):
       rel_L2 decreases strictly monotonically with delta;
       least-squares log-log rate p_delta_mirror in [1.8, 2.2] (second-order O(delta^2));
       at finest rung (delta = 0.015), symmetry <= 1.0e-12, interior bounds
       within [T0 - 1e-12, T1 + 1e-12], and rel_L2 < 0.2 * constant_rel_L2.
  H. MIRROR m-CONVERGENCE (Fo = 0.20, delta = 0.08, m = 2, 4, 8, 16, mode = "mirror"):
       successive-difference L2 norm decreases strictly monotonically with m;
       least-squares self-convergence rate p_m_mirror >= 0.8;
       local-reference error at m = 16 stays within [0.25, 2.0] of the m = 4
       error (O(delta^2) nonlocal offset plateau) and is strictly smaller than
       the constant-collar m = 16 local error.

WEAKNESS, stated plainly:
  - Single-process only (--no-default-features); multi-rank ghost exchange of
    thermal fields is not exercised here.
  - Constant conductivity k and heat capacity rho*c only; the nonlinear
    Kirchhoff steady-state reference in `reference.py` is not exercised here.
  - Mirror-image Dirichlet collars rely on symmetric lattice placement across
    each planar face and can produce fictitious collar temperatures outside the
    physical interior range when a discontinuous initial jump is imposed.
  - Reference is the classical local PDE, not an independent nonlocal PD code.

Run from the repository root:
  $BENCH_PYTHON examples/pd_heat_conduction_1d/verify.py
  $BENCH_PYTHON examples/pd_heat_conduction_1d/verify.py --plot-only
Exit code 0 = ALL CHECKS PASSED.
"""

import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXAMPLE = "pd_heat_conduction_1d"
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT_JSON = os.path.join(HERE, "heat_1d_report.json")
PLOT_PNG = os.path.join(PLOTDIR, "heat_conduction_1d.png")

# Import analytic reference directly from sibling reference.py
sys.path.insert(0, HERE)
import reference  # noqa: E402

# --- Physical parameters (matching reference.py) ----------------------------
L_SLAB = 1.0
L_SEMI = 2.0
SEMI_ACTIVE_X = 1.0
SEMI_FAR_X = 1.8
K_COND = 1.0
RHO = 1.0
CP = 1.0
ALPHA = K_COND / (RHO * CP)
T0 = 20.0
T1 = 100.0
DELTA_T = abs(T1 - T0)

# Diffusion number r = alpha * dt / dx^2 <= 0.25 (well inside 1D PD dt_max)
R_DIFF = 0.25

# Snapshot times
SLAB_FOS = [0.05, 0.20]
SEMI_TIMES = [0.02, 0.05]

# Convergence ladders
M_FIXED = 3
DELTA_LADDER = [
    (0.12, 0.04),   # m = 3, nx = 25
    (0.06, 0.02),   # m = 3, nx = 50
    (0.03, 0.01),   # m = 3, nx = 100
    (0.015, 0.005), # m = 3, nx = 200 (also Suite 1 baseline)
]

DELTA_FIXED_M = 0.08
M_LADDER = [
    (2, 0.04),   # nx = 25
    (4, 0.02),   # nx = 50
    (8, 0.01),   # nx = 100
    (16, 0.005), # nx = 200
]

# --- Pre-stated pass bands (see module docstring) ---------------------------
MAX_DT_RATIO = 0.5                 # B
TOL_SLAB_L2_FO005 = 2.5e-2         # C
TOL_SLAB_LINF_FO005 = 5.0e-2       # C
TOL_SLAB_L2_FO020 = 2.0e-2         # C
TOL_SLAB_LINF_FO020 = 3.0e-2       # C
TOL_SYMMETRY = 1.0e-12             # C
TOL_BOUNDS_K = 1.0e-12             # C
TOL_SEMI_L2_T002 = 2.5e-2          # D
TOL_SEMI_LINF_T002 = 5.0e-2        # D
TOL_SEMI_L2_T005 = 2.0e-2          # D
TOL_SEMI_LINF_T005 = 3.5e-2        # D
TOL_SEMI_FAR = 1.0e-6              # D
RATE_DELTA_BAND = (0.8, 2.2)       # E
RATE_M_MIN = 0.8                   # F
M_PLATEAU_BAND = (0.25, 2.0)       # F
RATE_DELTA_MIRROR_BAND = (1.8, 2.2)  # G
MIRROR_IMPROVEMENT_MAX_RATIO = 0.2   # G (mirror L2 < 0.2 * constant L2 at finest rung)

CARGO_BUILD = [
    "cargo",
    "build",
    "--release",
    "--no-default-features",
    "--features",
    "precision-double",
    "--example",
    EXAMPLE,
]

CARGO_RUN = [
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


def run_cmd(cmd, timeout=600):
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout
    )


def build_example():
    print(f"building {EXAMPLE} (release, --no-default-features)...")
    r = run_cmd(CARGO_BUILD)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def write_case_config(
    path,
    L,
    dx,
    delta,
    t_right,
    times,
    profile_csv,
    collar_mode="constant",
    dt_override=None,
):
    """Generate a self-contained TOML config for a 1D heat conduction case."""
    layer_depth = 2.0 * delta
    horizon = delta * (1.0 + 1.0e-5)  # avoid floating-point boundary jitter at r == delta
    pad = layer_depth + 2.0 * dx

    # Choose dt so every requested snapshot time is hit by an exact integer step.
    dt_target = R_DIFF * dx * dx / ALPHA if dt_override is None else dt_override
    t_end = max(times)
    # Find a common divisor step count: ensure every t_i / dt is an exact integer.
    # All times in this suite are integer multiples of 0.01 s; pick dt_unit = gcd-like base.
    # Specifically, compute n_per_unit so dt = base_t / n_per_unit <= dt_target.
    base_t = min(times)
    n_base = max(1, math.ceil(base_t / dt_target))
    # Ensure all times are integer multiples of base_t (or 0.01 s)
    unit_t = 0.01
    n_unit = max(1, math.ceil(unit_t / dt_target))
    dt = unit_t / n_unit
    snapshot_steps = [int(round(t / dt)) for t in times]
    for t, s in zip(times, snapshot_steps):
        assert abs(s * dt - t) < 1e-12 * max(1.0, t), (
            f"snapshot time {t} not an exact multiple of dt={dt}"
        )
    total_steps = max(snapshot_steps)

    snap_str = ", ".join(str(s) for s in snapshot_steps)
    rel_csv = os.path.relpath(profile_csv, REPO)

    mode_line = f'mode = "{collar_mode}"\n' if collar_mode != "constant" else ""

    text = f"""# Auto-generated config for {EXAMPLE}
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-pad:.17g}
x_high = {L + pad:.17g}
y_low = {-2.0 * dx:.17g}
y_high = {3.0 * dx:.17g}
z_low = {-2.0 * dx:.17g}
z_high = {3.0 * dx:.17g}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {1.05 * horizon:.17g}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.17g}

[[dev_soil_peri.materials]]
name = "slab"
youngs_mod = 1.0e9
density = {RHO:.17g}

[[dev_soil_peri.lattice]]
material = "slab"
min = [{-layer_depth:.17g}, 0.0, 0.0]
max = [{L + layer_depth:.17g}, {dx:.17g}, {dx:.17g}]
spacing = {dx:.17g}
dim = 1

[peri_thermal]
dim = 1
conductivity = {K_COND:.17g}
specific_heat = {CP:.17g}
initial_temperature = {T1:.17g}
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {layer_depth:.17g}
value = {T0:.17g}
{mode_line}
[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {L:.17g}
depth = {layer_depth:.17g}
value = {t_right:.17g}
{mode_line}

[pd_heat_1d]
x_min = 0.0
x_max = {L:.17g}
snapshot_steps = [{snap_str}]
profile_path = "{rel_csv}"

[output]
dir = "examples/pd_heat_conduction_1d/out"

[run]
steps = {total_steps}
dt = {dt:.17g}
thermo = {total_steps}
"""
    with open(path, "w") as f:
        f.write(text)
    return dt, snapshot_steps


def parse_kv(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_case(name, L, dx, delta, t_right, times, collar_mode="constant", dt_override=None):
    cfg_path = os.path.join(OUTDIR, f"config_{name}.toml")
    csv_path = os.path.join(OUTDIR, f"profiles_{name}.csv")
    log_path = os.path.join(OUTDIR, f"run_{name}.log")
    if os.path.exists(csv_path):
        os.remove(csv_path)

    dt, snap_steps = write_case_config(
        cfg_path,
        L=L,
        dx=dx,
        delta=delta,
        t_right=t_right,
        times=times,
        profile_csv=csv_path,
        collar_mode=collar_mode,
        dt_override=dt_override,
    )
    r = run_cmd(CARGO_RUN + [os.path.relpath(cfg_path, REPO)])
    with open(log_path, "w") as f:
        f.write(r.stdout)
        if r.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(r.stderr)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit(f"RUN FAILED ({name})")
    if "HEAT_1D_DONE" not in r.stdout:
        sys.exit(f"run did not reach HEAT_1D_DONE ({name})")

    initial = None
    stable = None
    family = None
    for line in r.stdout.splitlines():
        if line.startswith("INITIAL "):
            kv = parse_kv(line.split()[1:])
            initial = {
                k: (int(v) if k in ("npoints", "n_phys") else float(v))
                for k, v in kv.items()
            }
        elif line.startswith("STABLE_DT "):
            kv = parse_kv(line.split()[1:])
            stable = {k: float(v) for k, v in kv.items()}
        elif line.startswith("FAMILY "):
            kv = parse_kv(line.split()[1:])
            family = {k: float(v) for k, v in kv.items()}

    assert initial is not None, f"missing INITIAL line for {name}"
    assert stable is not None, f"missing STABLE_DT line for {name}"
    assert family is not None, f"missing FAMILY line for {name}"

    profiles = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = int(row["step"])
            t = float(row["time"])
            x = float(row["x"])
            temp = float(row["T"])
            profiles.setdefault(step, {"time": t, "x": [], "T": []})
            profiles[step]["x"].append(x)
            profiles[step]["T"].append(temp)

    # Map each requested time to its profile
    by_time = {}
    for t_req, s in zip(times, snap_steps):
        assert s in profiles, f"missing snapshot step {s} for {name}"
        by_time[t_req] = profiles[s]

    return {
        "name": name,
        "L": L,
        "dx": dx,
        "delta": delta,
        "m": delta / dx,
        "dt": dt,
        "initial": initial,
        "stable_dt": stable,
        "family": family,
        "profiles": by_time,
    }


def profile_errors(xs, ts, ref_fn):
    refs = [ref_fn(x) for x in xs]
    diffs = [t - r for t, r in zip(ts, refs)]
    rel_l2 = math.sqrt(sum(d * d for d in diffs) / len(diffs)) / DELTA_T
    rel_linf = max(abs(d) for d in diffs) / DELTA_T
    return rel_l2, rel_linf, refs


def fit_log_log_rate(hs, errs):
    """Least-squares slope p of log(err) = a + p * log(h)."""
    lx = [math.log(h) for h in hs]
    ly = [math.log(e) for e in errs]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den


def pairwise_rates(hs, errs):
    rates = []
    for i in range(len(hs) - 1):
        p = math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1])
        rates.append(p)
    return rates


def coarsen_cell_centers(ts_fine):
    """Average adjacent fine cell-center values to obtain exact coarse cell centers."""
    assert len(ts_fine) % 2 == 0, "fine grid must have an even number of points"
    return [0.5 * (ts_fine[2 * i] + ts_fine[2 * i + 1]) for i in range(len(ts_fine) // 2)]


def generate_plot(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        uv = shutil.which("uv")
        if uv and os.environ.get("_PD_HEAT_PLOT_RETRY") != "1":
            env = dict(os.environ)
            env["_PD_HEAT_PLOT_RETRY"] = "1"
            r = subprocess.run(
                [uv, "run", "--quiet", "--with", "matplotlib", "python3", __file__, "--plot-only"],
                cwd=REPO,
                env=env,
            )
            if r.returncode != 0:
                sys.exit("PLOT GENERATION FAILED under uv")
            return
        sys.exit("matplotlib not available and uv fallback failed")

    os.makedirs(PLOTDIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), dpi=160)

    # Panel (a): Transient 1D slab profiles
    ax = axes[0, 0]
    slab = report["suite1_slab"]
    colors = ["#1f77b4", "#d62728"]
    for idx, fo_str in enumerate(["0.05", "0.20"]):
        snap = slab["snapshots"][fo_str]
        xs = snap["x"]
        ts = snap["T_pd"]
        refs = snap["T_ref"]
        ax.plot(xs, refs, "-", color=colors[idx], lw=1.8, label=f"Analytic Fo={fo_str}")
        stride = max(1, len(xs) // 25)
        ax.plot(
            xs[::stride],
            ts[::stride],
            "o",
            color=colors[idx],
            ms=4.5,
            mfc="white",
            mew=1.2,
            label=f"PD Fo={fo_str} (L2={snap['rel_l2']*100:.2f}%)",
        )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Temperature T [K]")
    ax.set_title("(a) Transient 1D Slab (δ=0.015, m=3)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower center")

    # Panel (b): Semi-infinite body profiles
    ax = axes[0, 1]
    semi = report["suite2_semi_infinite"]
    for idx, t_str in enumerate(["0.02", "0.05"]):
        snap = semi["snapshots"][t_str]
        xs = snap["x"]
        ts = snap["T_pd"]
        refs = snap["T_ref"]
        ax.plot(xs, refs, "-", color=colors[idx], lw=1.8, label=f"erfc t={t_str} s")
        stride = max(1, len(xs) // 32)
        ax.plot(
            xs[::stride],
            ts[::stride],
            "o",
            color=colors[idx],
            ms=4.5,
            mfc="white",
            mew=1.2,
            label=f"PD t={t_str} s (L2={snap['rel_l2_active']*100:.2f}%)",
        )
    ax.axvline(SEMI_ACTIVE_X, color="0.4", ls="--", lw=1.0, label="Active-zone cutoff")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Temperature T [K]")
    ax.set_title("(b) Semi-Infinite Body (δ=0.015, m=3)")
    ax.set_xlim(0.0, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel (c): delta-convergence ladder (constant vs mirror collar)
    ax = axes[1, 0]
    dl = report["suite3_delta_ladder"]
    deltas = [r["delta"] for r in dl["rungs"]]
    l2s = [r["rel_l2"] for r in dl["rungs"]]
    linfs = [r["rel_linf"] for r in dl["rungs"]]
    ax.loglog(deltas, l2s, "o-", color="#1f77b4", lw=1.8, ms=6, label=f"Constant L2 (p={dl['rate_l2']:.2f})")
    ax.loglog(deltas, linfs, "s--", color="#ff7f0e", lw=1.3, ms=5, label=f"Constant L∞ (p={dl['rate_linf']:.2f})")
    if "suite5_delta_ladder_mirror" in report:
        dlm = report["suite5_delta_ladder_mirror"]
        deltas_m = [r["delta"] for r in dlm["rungs"]]
        l2s_m = [r["rel_l2"] for r in dlm["rungs"]]
        linfs_m = [r["rel_linf"] for r in dlm["rungs"]]
        ax.loglog(deltas_m, l2s_m, "^-", color="#2ca02c", lw=1.8, ms=6, label=f"Mirror L2 (p={dlm['rate_l2']:.2f})")
        ax.loglog(deltas_m, linfs_m, "v--", color="#9467bd", lw=1.3, ms=5, label=f"Mirror L∞ (p={dlm['rate_linf']:.2f})")
        ref_line2 = [l2s_m[0] * (d / deltas_m[0]) ** 2 for d in deltas_m]
        ax.loglog(deltas_m, ref_line2, ":", color="#2ca02c", lw=1.2, alpha=0.8, label="O(δ²) reference")
    # Reference O(delta) slope line anchored at coarsest constant L2
    ref_line = [l2s[0] * (d / deltas[0]) for d in deltas]
    ax.loglog(deltas, ref_line, ":", color="0.35", lw=1.2, label="O(δ) reference")
    ax.axhline(TOL_SLAB_L2_FO020, color="0.5", ls="-.", lw=1.0, label=f"L2 gate ({TOL_SLAB_L2_FO020*100:.1f}%)")
    ax.set_xlabel("Horizon δ [m]  (m = δ/Δx = 3 fixed)")
    ax.set_ylabel("Relative error vs Fourier series")
    ax.set_title("(c) δ-Convergence: Constant vs Mirror Collar (Fo=0.20)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    # Panel (d): m-convergence ladder (constant vs mirror collar)
    ax = axes[1, 1]
    ml = report["suite4_m_ladder"]
    ms = [r["m"] for r in ml["rungs"]]
    local_l2 = [r["rel_l2_local"] for r in ml["rungs"]]
    self_pairs = ml["self_diffs"]
    ms_self = [p["m_coarse"] for p in self_pairs]
    diffs_self = [p["rel_l2_diff"] for p in self_pairs]

    ax.loglog(
        ms,
        local_l2,
        "s-",
        color="#d62728",
        lw=1.8,
        ms=6,
        label="Constant vs local PDE (O(δ) plateau)",
    )
    ax.loglog(
        ms_self,
        diffs_self,
        "o-",
        color="#1f77b4",
        lw=1.8,
        ms=6,
        label=f"Constant ||T(m)-T(2m)|| (p={ml['rate_self']:.2f})",
    )
    if "suite6_m_ladder_mirror" in report:
        mlm = report["suite6_m_ladder_mirror"]
        ms_m = [r["m"] for r in mlm["rungs"]]
        local_l2_m = [r["rel_l2_local"] for r in mlm["rungs"]]
        self_pairs_m = mlm["self_diffs"]
        ms_self_m = [p["m_coarse"] for p in self_pairs_m]
        diffs_self_m = [p["rel_l2_diff"] for p in self_pairs_m]
        ax.loglog(
            ms_m,
            local_l2_m,
            "D-",
            color="#2ca02c",
            lw=1.8,
            ms=5.5,
            label="Mirror vs local PDE (O(δ²) plateau)",
        )
        ax.loglog(
            ms_self_m,
            diffs_self_m,
            "^--",
            color="#9467bd",
            lw=1.6,
            ms=5.5,
            label=f"Mirror ||T(m)-T(2m)|| (p={mlm['rate_self']:.2f})",
        )
    ref_m = [diffs_self[0] * (ms_self[0] / m) ** 1.0 for m in ms_self]
    ax.loglog(ms_self, ref_m, ":", color="0.35", lw=1.2, label="O(1/m) reference")
    ax.set_xlabel("Horizon ratio m = δ/Δx  (δ = 0.08 m fixed)")
    ax.set_ylabel("Relative L2 difference / error")
    ax.set_title("(d) m-Convergence: Constant vs Mirror Collar (Fo=0.20)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    fig.suptitle(
        "dev_soil_peri: 1D Peridynamic Heat Conduction Validation (soil_peri_thermal)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_PNG)
    plt.close(fig)
    print(f"wrote {os.path.relpath(PLOT_PNG, REPO)}")


def main():
    parser = argparse.ArgumentParser(description="Validate 1D PD heat conduction.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render plot from existing heat_1d_report.json without running simulations.",
    )
    args = parser.parse_args()

    if args.plot_only:
        with open(REPORT_JSON) as f:
            report = json.load(f)
        generate_plot(report)
        return

    os.makedirs(OUTDIR, exist_ok=True)
    failures = []

    def check(ok, label, detail):
        print(f"  {'PASS' if ok else 'FAIL':5s} {label:28s} {detail}")
        if not ok:
            failures.append(f"{label}: {detail}")

    # --- A. Reference selftest ---
    print("=== A. Analytic reference selftest ===")
    try:
        reference.selftest(verbose=False)
        check(True, "reference/selftest", "all 5 analytic reference checks passed")
    except AssertionError as exc:
        check(False, "reference/selftest", str(exc))

    build_example()

    # --- Suite 3 (also supplies Suite 1 finest rung) ---
    print("\n=== Suite 3: delta-convergence ladder (slab, Fo=0.20, m=3) ===")
    delta_runs = []
    for delta, dx in DELTA_LADDER:
        # Finest rung also records Fo=0.05 for Suite 1
        times = SLAB_FOS if abs(delta - DELTA_LADDER[-1][0]) < 1e-12 else [0.20]
        name = f"delta_{delta:.3f}_dx_{dx:.3f}".replace(".", "p")
        res = run_case(name, L=L_SLAB, dx=dx, delta=delta, t_right=T0, times=times)
        delta_runs.append(res)
        st = res["stable_dt"]
        check(
            st["ratio"] < MAX_DT_RATIO,
            f"stability/{name}",
            f"dt={st['dt']:.3e}, dt_max={st['dt_max']:.3e}, ratio={st['ratio']:.4f} (< {MAX_DT_RATIO})",
        )

    # Evaluate Suite 1 on finest delta rung
    print("\n=== Suite 1: Transient 1D slab (delta=0.015, m=3) ===")
    finest = delta_runs[-1]
    slab_report = {"delta": finest["delta"], "dx": finest["dx"], "m": finest["m"], "snapshots": {}}
    for fo, tol_l2, tol_linf in [
        (0.05, TOL_SLAB_L2_FO005, TOL_SLAB_LINF_FO005),
        (0.20, TOL_SLAB_L2_FO020, TOL_SLAB_LINF_FO020),
    ]:
        prof = finest["profiles"][fo]
        xs, ts = prof["x"], prof["T"]
        max_trunc = 0.0

        def ref_slab(x, _t=fo):
            nonlocal max_trunc
            val, bound = reference.slab_fourier_temperature(
                x, _t, L_SLAB, ALPHA, T0, T1, n_terms=100
            )
            max_trunc = max(max_trunc, bound)
            return val

        rel_l2, rel_linf, refs = profile_errors(xs, ts, ref_slab)
        sym_err = max(abs(ts[i] - ts[-1 - i]) for i in range(len(ts))) / DELTA_T
        t_min, t_max = min(ts), max(ts)
        bounds_ok = (t_min >= T0 - TOL_BOUNDS_K) and (t_max <= T1 + TOL_BOUNDS_K)

        check(
            rel_l2 <= tol_l2,
            f"slab/Fo={fo:.2f}/L2",
            f"rel_L2={rel_l2:.4e} (band <= {tol_l2:.1e}, ref_trunc <= {max_trunc:.1e})",
        )
        check(
            rel_linf <= tol_linf,
            f"slab/Fo={fo:.2f}/Linf",
            f"rel_Linf={rel_linf:.4e} (band <= {tol_linf:.1e})",
        )
        check(
            sym_err <= TOL_SYMMETRY,
            f"slab/Fo={fo:.2f}/symmetry",
            f"max|T(x)-T(L-x)|/dT={sym_err:.3e} (band <= {TOL_SYMMETRY:.1e})",
        )
        check(
            bounds_ok,
            f"slab/Fo={fo:.2f}/bounds",
            f"T in [{t_min:.6f}, {t_max:.6f}] vs [{T0}, {T1}] K",
        )
        slab_report["snapshots"][f"{fo:.2f}"] = {
            "Fo": fo,
            "rel_l2": rel_l2,
            "rel_linf": rel_linf,
            "symmetry_err": sym_err,
            "t_min": t_min,
            "t_max": t_max,
            "ref_trunc_bound": max_trunc,
            "x": xs,
            "T_pd": ts,
            "T_ref": refs,
        }

    # Evaluate Suite 3 delta-convergence rates
    delta_rungs = []
    for res in delta_runs:
        prof = res["profiles"][0.20]
        rel_l2, rel_linf, _ = profile_errors(
            prof["x"],
            prof["T"],
            lambda x: reference.slab_fourier_temperature(x, 0.20, L_SLAB, ALPHA, T0, T1, n_terms=100)[0],
        )
        delta_rungs.append({
            "delta": res["delta"],
            "dx": res["dx"],
            "m": res["m"],
            "dt_ratio": res["stable_dt"]["ratio"],
            "mid_n0": res["family"]["mid_n0"],
            "mid_sc_x": res["family"]["mid_sc_x"],
            "rel_l2": rel_l2,
            "rel_linf": rel_linf,
        })

    deltas_list = [r["delta"] for r in delta_rungs]
    l2_list = [r["rel_l2"] for r in delta_rungs]
    linf_list = [r["rel_linf"] for r in delta_rungs]
    mono_delta = all(l2_list[i] > l2_list[i + 1] for i in range(len(l2_list) - 1))
    rate_delta_l2 = fit_log_log_rate(deltas_list, l2_list)
    rate_delta_linf = fit_log_log_rate(deltas_list, linf_list)
    pw_delta_l2 = pairwise_rates(deltas_list, l2_list)

    check(
        mono_delta,
        "delta_ladder/monotone",
        "rel_L2 = [" + ", ".join(f"{e:.4e}" for e in l2_list) + "]",
    )
    check(
        RATE_DELTA_BAND[0] <= rate_delta_l2 <= RATE_DELTA_BAND[1],
        "delta_ladder/rate_L2",
        f"p_delta={rate_delta_l2:.3f} (pairwise: {[round(p, 3) for p in pw_delta_l2]}, band {RATE_DELTA_BAND})",
    )

    # --- Suite 2: Semi-infinite body ---
    print("\n=== Suite 2: Semi-infinite body (L_semi=2.0, delta=0.015, m=3) ===")
    semi_res = run_case(
        "semi_inf_d0p015",
        L=L_SEMI,
        dx=0.005,
        delta=0.015,
        t_right=T1,
        times=SEMI_TIMES,
    )
    st = semi_res["stable_dt"]
    check(
        st["ratio"] < MAX_DT_RATIO,
        "stability/semi_infinite",
        f"dt={st['dt']:.3e}, dt_max={st['dt_max']:.3e}, ratio={st['ratio']:.4f} (< {MAX_DT_RATIO})",
    )
    semi_report = {
        "L_semi": L_SEMI,
        "active_x_max": SEMI_ACTIVE_X,
        "far_x_min": SEMI_FAR_X,
        "delta": semi_res["delta"],
        "dx": semi_res["dx"],
        "m": semi_res["m"],
        "snapshots": {},
    }
    for t_val, tol_l2, tol_linf in [
        (0.02, TOL_SEMI_L2_T002, TOL_SEMI_LINF_T002),
        (0.05, TOL_SEMI_L2_T005, TOL_SEMI_LINF_T005),
    ]:
        prof = semi_res["profiles"][t_val]
        xs, ts = prof["x"], prof["T"]
        refs_all = [
            reference.semi_infinite_erfc_temperature(x, t_val, ALPHA, T0, T1) for x in xs
        ]
        # Active zone x <= SEMI_ACTIVE_X
        act_x = [x for x in xs if x <= SEMI_ACTIVE_X]
        act_t = [t for x, t in zip(xs, ts) if x <= SEMI_ACTIVE_X]
        rel_l2_act, rel_linf_act, _ = profile_errors(
            act_x,
            act_t,
            lambda x, _t=t_val: reference.semi_infinite_erfc_temperature(x, _t, ALPHA, T0, T1),
        )
        far_err = max(
            abs(t - T1) / DELTA_T for x, t in zip(xs, ts) if x >= SEMI_FAR_X
        )
        check(
            rel_l2_act <= tol_l2,
            f"semi_inf/t={t_val:.2f}/L2",
            f"rel_L2(x<={SEMI_ACTIVE_X})={rel_l2_act:.4e} (band <= {tol_l2:.1e})",
        )
        check(
            rel_linf_act <= tol_linf,
            f"semi_inf/t={t_val:.2f}/Linf",
            f"rel_Linf(x<={SEMI_ACTIVE_X})={rel_linf_act:.4e} (band <= {tol_linf:.1e})",
        )
        check(
            far_err <= TOL_SEMI_FAR,
            f"semi_inf/t={t_val:.2f}/far_field",
            f"max|T-T1|/dT(x>={SEMI_FAR_X})={far_err:.3e} (band <= {TOL_SEMI_FAR:.1e})",
        )
        semi_report["snapshots"][f"{t_val:.2f}"] = {
            "t": t_val,
            "rel_l2_active": rel_l2_act,
            "rel_linf_active": rel_linf_act,
            "far_field_err": far_err,
            "x": xs,
            "T_pd": ts,
            "T_ref": refs_all,
        }

    # --- Suite 4: m-convergence ladder ---
    print("\n=== Suite 4: m-convergence ladder (slab, Fo=0.20, delta=0.08) ===")
    m_runs = []
    m_rungs = []
    for m_val, dx in M_LADDER:
        name = f"m_{m_val}_d0p080"
        res = run_case(name, L=L_SLAB, dx=dx, delta=DELTA_FIXED_M, t_right=T0, times=[0.20])
        m_runs.append(res)
        st = res["stable_dt"]
        check(
            st["ratio"] < MAX_DT_RATIO,
            f"stability/{name}",
            f"dt={st['dt']:.3e}, dt_max={st['dt_max']:.3e}, ratio={st['ratio']:.4f} (< {MAX_DT_RATIO})",
        )
        prof = res["profiles"][0.20]
        rel_l2_loc, rel_linf_loc, _ = profile_errors(
            prof["x"],
            prof["T"],
            lambda x: reference.slab_fourier_temperature(x, 0.20, L_SLAB, ALPHA, T0, T1, n_terms=100)[0],
        )
        m_rungs.append({
            "m": m_val,
            "dx": dx,
            "delta": DELTA_FIXED_M,
            "dt_ratio": st["ratio"],
            "mid_n0": res["family"]["mid_n0"],
            "mid_sc_x": res["family"]["mid_sc_x"],
            "rel_l2_local": rel_l2_loc,
            "rel_linf_local": rel_linf_loc,
        })

    # Successive differences ||T(m_k) - coarsen(T(m_{k+1}))||_2 / dT
    self_diffs = []
    for i in range(len(m_runs) - 1):
        t_c = m_runs[i]["profiles"][0.20]["T"]
        t_f_coarsened = coarsen_cell_centers(m_runs[i + 1]["profiles"][0.20]["T"])
        assert len(t_c) == len(t_f_coarsened)
        diff_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(t_c, t_f_coarsened)) / len(t_c)
        ) / DELTA_T
        self_diffs.append({
            "m_coarse": M_LADDER[i][0],
            "m_fine": M_LADDER[i + 1][0],
            "dx_coarse": M_LADDER[i][1],
            "rel_l2_diff": diff_l2,
        })

    dx_self = [d["dx_coarse"] for d in self_diffs]
    err_self = [d["rel_l2_diff"] for d in self_diffs]
    mono_m = all(err_self[i] > err_self[i + 1] for i in range(len(err_self) - 1))
    rate_m_self = fit_log_log_rate(dx_self, err_self)
    pw_m_self = pairwise_rates(dx_self, err_self)

    # Plateau check: compare m=16 local error against m=4 local error
    plateau_ratio = m_rungs[-1]["rel_l2_local"] / m_rungs[1]["rel_l2_local"]

    check(
        mono_m,
        "m_ladder/self_monotone",
        "successive L2 diffs = [" + ", ".join(f"{e:.4e}" for e in err_self) + "]",
    )
    check(
        rate_m_self >= RATE_M_MIN,
        "m_ladder/self_rate",
        f"p_m={rate_m_self:.3f} (pairwise: {[round(p, 3) for p in pw_m_self]}, band >= {RATE_M_MIN})",
    )
    check(
        M_PLATEAU_BAND[0] <= plateau_ratio <= M_PLATEAU_BAND[1],
        "m_ladder/nonlocal_plateau",
        f"local_L2(m=16)/local_L2(m=4)={plateau_ratio:.4f} "
        f"({m_rungs[-1]['rel_l2_local']:.4e} vs {m_rungs[1]['rel_l2_local']:.4e}, band {M_PLATEAU_BAND})",
    )

    # --- Suite 5: Mirror-collar delta-convergence ladder ---
    print("\n=== Suite 5: Mirror-collar delta-convergence ladder (slab, Fo=0.20, m=3) ===")
    delta_runs_mirror = []
    delta_rungs_mirror = []
    for delta, dx in DELTA_LADDER:
        name = f"mirror_delta_{delta:.3f}_dx_{dx:.3f}".replace(".", "p")
        res = run_case(
            name,
            L=L_SLAB,
            dx=dx,
            delta=delta,
            t_right=T0,
            times=[0.20],
            collar_mode="mirror",
        )
        delta_runs_mirror.append(res)
        st = res["stable_dt"]
        check(
            st["ratio"] < MAX_DT_RATIO,
            f"stability/{name}",
            f"dt={st['dt']:.3e}, dt_max={st['dt_max']:.3e}, ratio={st['ratio']:.4f} (< {MAX_DT_RATIO})",
        )
        prof = res["profiles"][0.20]
        rel_l2, rel_linf, _ = profile_errors(
            prof["x"],
            prof["T"],
            lambda x: reference.slab_fourier_temperature(x, 0.20, L_SLAB, ALPHA, T0, T1, n_terms=100)[0],
        )
        delta_rungs_mirror.append({
            "delta": res["delta"],
            "dx": res["dx"],
            "m": res["m"],
            "dt_ratio": st["ratio"],
            "mid_n0": res["family"]["mid_n0"],
            "mid_sc_x": res["family"]["mid_sc_x"],
            "rel_l2": rel_l2,
            "rel_linf": rel_linf,
        })

    deltas_m_list = [r["delta"] for r in delta_rungs_mirror]
    l2_m_list = [r["rel_l2"] for r in delta_rungs_mirror]
    linf_m_list = [r["rel_linf"] for r in delta_rungs_mirror]
    mono_delta_m = all(l2_m_list[i] > l2_m_list[i + 1] for i in range(len(l2_m_list) - 1))
    rate_delta_m_l2 = fit_log_log_rate(deltas_m_list, l2_m_list)
    rate_delta_m_linf = fit_log_log_rate(deltas_m_list, linf_m_list)
    pw_delta_m_l2 = pairwise_rates(deltas_m_list, l2_m_list)

    finest_m_ts = delta_runs_mirror[-1]["profiles"][0.20]["T"]
    mirror_sym_err = max(abs(finest_m_ts[i] - finest_m_ts[-1 - i]) for i in range(len(finest_m_ts))) / DELTA_T
    mirror_t_min, mirror_t_max = min(finest_m_ts), max(finest_m_ts)
    mirror_bounds_ok = (mirror_t_min >= T0 - TOL_BOUNDS_K) and (mirror_t_max <= T1 + TOL_BOUNDS_K)
    mirror_vs_const_ratio = l2_m_list[-1] / l2_list[-1]

    check(
        mono_delta_m,
        "mirror_delta/monotone",
        "rel_L2 = [" + ", ".join(f"{e:.4e}" for e in l2_m_list) + "]",
    )
    check(
        RATE_DELTA_MIRROR_BAND[0] <= rate_delta_m_l2 <= RATE_DELTA_MIRROR_BAND[1],
        "mirror_delta/rate_L2",
        f"p_delta={rate_delta_m_l2:.3f} (pairwise: {[round(p, 3) for p in pw_delta_m_l2]}, band {RATE_DELTA_MIRROR_BAND})",
    )
    check(
        mirror_sym_err <= TOL_SYMMETRY,
        "mirror_delta/symmetry",
        f"max|T(x)-T(L-x)|/dT={mirror_sym_err:.3e} (band <= {TOL_SYMMETRY:.1e})",
    )
    check(
        mirror_bounds_ok,
        "mirror_delta/bounds",
        f"T in [{mirror_t_min:.6f}, {mirror_t_max:.6f}] vs [{T0}, {T1}] K",
    )
    check(
        mirror_vs_const_ratio < MIRROR_IMPROVEMENT_MAX_RATIO,
        "mirror_delta/vs_constant",
        f"mirror/const L2 at delta=0.015 = {mirror_vs_const_ratio:.4f} "
        f"({l2_m_list[-1]:.4e} vs {l2_list[-1]:.4e}, band < {MIRROR_IMPROVEMENT_MAX_RATIO})",
    )

    # --- Suite 6: Mirror-collar m-convergence ladder ---
    # Hold dt fixed at the finest rung's timestep (dx_min = 0.005 -> dt = 6.25e-6 s)
    # so O(dt) forward-Euler error does not confound the O(1/m) spatial quadrature
    # convergence once the O(delta) boundary shift is removed by mirror collars.
    print("\n=== Suite 6: Mirror-collar m-convergence ladder (slab, Fo=0.20, delta=0.08) ===")
    dt_mirror_m = R_DIFF * (M_LADDER[-1][1] ** 2) / ALPHA
    m_runs_mirror = []
    m_rungs_mirror = []
    for m_val, dx in M_LADDER:
        name = f"mirror_m_{m_val}_d0p080"
        res = run_case(
            name,
            L=L_SLAB,
            dx=dx,
            delta=DELTA_FIXED_M,
            t_right=T0,
            times=[0.20],
            collar_mode="mirror",
            dt_override=dt_mirror_m,
        )
        m_runs_mirror.append(res)
        st = res["stable_dt"]
        check(
            st["ratio"] < MAX_DT_RATIO,
            f"stability/{name}",
            f"dt={st['dt']:.3e}, dt_max={st['dt_max']:.3e}, ratio={st['ratio']:.4f} (< {MAX_DT_RATIO})",
        )
        prof = res["profiles"][0.20]
        rel_l2_loc, rel_linf_loc, _ = profile_errors(
            prof["x"],
            prof["T"],
            lambda x: reference.slab_fourier_temperature(x, 0.20, L_SLAB, ALPHA, T0, T1, n_terms=100)[0],
        )
        m_rungs_mirror.append({
            "m": m_val,
            "dx": dx,
            "delta": DELTA_FIXED_M,
            "dt_ratio": st["ratio"],
            "mid_n0": res["family"]["mid_n0"],
            "mid_sc_x": res["family"]["mid_sc_x"],
            "rel_l2_local": rel_l2_loc,
            "rel_linf_local": rel_linf_loc,
        })

    self_diffs_mirror = []
    for i in range(len(m_runs_mirror) - 1):
        t_c = m_runs_mirror[i]["profiles"][0.20]["T"]
        t_f_coarsened = coarsen_cell_centers(m_runs_mirror[i + 1]["profiles"][0.20]["T"])
        assert len(t_c) == len(t_f_coarsened)
        diff_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(t_c, t_f_coarsened)) / len(t_c)
        ) / DELTA_T
        self_diffs_mirror.append({
            "m_coarse": M_LADDER[i][0],
            "m_fine": M_LADDER[i + 1][0],
            "dx_coarse": M_LADDER[i][1],
            "rel_l2_diff": diff_l2,
        })

    dx_self_m = [d["dx_coarse"] for d in self_diffs_mirror]
    err_self_m = [d["rel_l2_diff"] for d in self_diffs_mirror]
    mono_m_mirror = all(err_self_m[i] > err_self_m[i + 1] for i in range(len(err_self_m) - 1))
    rate_m_self_mirror = fit_log_log_rate(dx_self_m, err_self_m)
    pw_m_self_mirror = pairwise_rates(dx_self_m, err_self_m)
    plateau_ratio_mirror = m_rungs_mirror[-1]["rel_l2_local"] / m_rungs_mirror[1]["rel_l2_local"]

    check(
        mono_m_mirror,
        "mirror_m/self_monotone",
        "successive L2 diffs = [" + ", ".join(f"{e:.4e}" for e in err_self_m) + "]",
    )
    check(
        rate_m_self_mirror >= RATE_M_MIN,
        "mirror_m/self_rate",
        f"p_m={rate_m_self_mirror:.3f} (pairwise: {[round(p, 3) for p in pw_m_self_mirror]}, band >= {RATE_M_MIN})",
    )
    check(
        M_PLATEAU_BAND[0] <= plateau_ratio_mirror <= M_PLATEAU_BAND[1],
        "mirror_m/nonlocal_plateau",
        f"local_L2(m=16)/local_L2(m=4)={plateau_ratio_mirror:.4f} "
        f"({m_rungs_mirror[-1]['rel_l2_local']:.4e} vs {m_rungs_mirror[1]['rel_l2_local']:.4e}, band {M_PLATEAU_BAND})",
    )
    check(
        m_rungs_mirror[-1]["rel_l2_local"] < m_rungs[-1]["rel_l2_local"],
        "mirror_m/smaller_offset",
        f"m=16 local_L2 mirror={m_rungs_mirror[-1]['rel_l2_local']:.4e} < const={m_rungs[-1]['rel_l2_local']:.4e}",
    )

    report = {
        "host": host_label(),
        "arch": platform.machine(),
        "system": platform.system(),
        "parameters": {
            "L_slab": L_SLAB,
            "L_semi": L_SEMI,
            "k": K_COND,
            "rho": RHO,
            "cp": CP,
            "alpha": ALPHA,
            "T0": T0,
            "T1": T1,
            "r_diff": R_DIFF,
        },
        "bands": {
            "max_dt_ratio": MAX_DT_RATIO,
            "slab_l2_fo005": TOL_SLAB_L2_FO005,
            "slab_linf_fo005": TOL_SLAB_LINF_FO005,
            "slab_l2_fo020": TOL_SLAB_L2_FO020,
            "slab_linf_fo020": TOL_SLAB_LINF_FO020,
            "symmetry": TOL_SYMMETRY,
            "bounds_K": TOL_BOUNDS_K,
            "semi_l2_t002": TOL_SEMI_L2_T002,
            "semi_linf_t002": TOL_SEMI_LINF_T002,
            "semi_l2_t005": TOL_SEMI_L2_T005,
            "semi_linf_t005": TOL_SEMI_LINF_T005,
            "semi_far_field": TOL_SEMI_FAR,
            "rate_delta_band": list(RATE_DELTA_BAND),
            "rate_m_min": RATE_M_MIN,
            "m_plateau_band": list(M_PLATEAU_BAND),
            "rate_delta_mirror_band": list(RATE_DELTA_MIRROR_BAND),
            "mirror_improvement_max_ratio": MIRROR_IMPROVEMENT_MAX_RATIO,
        },
        "suite1_slab": slab_report,
        "suite2_semi_infinite": semi_report,
        "suite3_delta_ladder": {
            "m_fixed": M_FIXED,
            "rungs": delta_rungs,
            "monotone": mono_delta,
            "rate_l2": rate_delta_l2,
            "rate_linf": rate_delta_linf,
            "pairwise_rates_l2": pw_delta_l2,
        },
        "suite4_m_ladder": {
            "delta_fixed": DELTA_FIXED_M,
            "rungs": m_rungs,
            "self_diffs": self_diffs,
            "monotone": mono_m,
            "rate_self": rate_m_self,
            "pairwise_rates_self": pw_m_self,
            "plateau_ratio_m16_over_m4": plateau_ratio,
        },
        "suite5_delta_ladder_mirror": {
            "collar_mode": "mirror",
            "m_fixed": M_FIXED,
            "rungs": delta_rungs_mirror,
            "monotone": mono_delta_m,
            "rate_l2": rate_delta_m_l2,
            "rate_linf": rate_delta_m_linf,
            "pairwise_rates_l2": pw_delta_m_l2,
            "finest_symmetry_err": mirror_sym_err,
            "finest_t_min": mirror_t_min,
            "finest_t_max": mirror_t_max,
            "finest_ratio_vs_constant": mirror_vs_const_ratio,
        },
        "suite6_m_ladder_mirror": {
            "collar_mode": "mirror",
            "delta_fixed": DELTA_FIXED_M,
            "rungs": m_rungs_mirror,
            "self_diffs": self_diffs_mirror,
            "monotone": mono_m_mirror,
            "rate_self": rate_m_self_mirror,
            "pairwise_rates_self": pw_m_self_mirror,
            "plateau_ratio_m16_over_m4": plateau_ratio_mirror,
        },
        "failures": failures,
    }

    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {os.path.relpath(REPORT_JSON, REPO)}")

    generate_plot(report)

    if failures:
        print(f"\n{len(failures)} CHECK(S) FAILED:")
        for item in failures:
            print(f"  - {item}")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
