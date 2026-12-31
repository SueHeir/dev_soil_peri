#!/usr/bin/env python3
"""Verification gate for strain-dependent permeability feedback in a compressed
porous column (`pd_strain_permeability`).

Compares `dev_soil_peri` (`PeriStatePlugin` + `PeriPoroPlugin`) against an
independently implemented 1-D Crank-Nicolson finite-difference solver for the
variable-coefficient pore-pressure diffusion equation:

    S * dp/dt = d/dx [ (k(eps_v(x, t)) / mu) * dp/dx ],   x in (0, L),
    p(x, 0) = p0,   p(0, t) = p(L, t) = 0,

under a prescribed 1-D uniaxial compressive strain field:

    eps_v(x, t) = -alpha(t) * [eps0 + eps1 * sin(pi * x / L)],

with `eps0 = 0.02`, `eps1 = 0.06` (2% compression at the drained ends, 8% peak
compression at mid-column). Three permeability laws are verified:

  - `constant`      : k(eps_v) = k0  (baseline control)
  - `kozeny_carman` : k(eps_v) = k0 * (phi/phi0)^3 * ((1 - phi0)/(1 - phi))^2,
                      phi = 1 - (1 - phi0) / (1 + eps_v),  phi0 = 0.20
  - `exponential`   : k(eps_v) = k0 * exp(beta * eps_v),   beta = 15.0

CHECKS and pre-stated pass bands (derived a priori before running):

  0. FD REFERENCE SELF-CHECK.  For `constant` permeability, the 1-D Crank-
     Nicolson FD reference must match the exact Fourier series solution on
     [0, L] to L2_rel <= 1.0e-3.

  A. DILATATION & PERMEABILITY-LAW RECOVERY.
     - A1: Interior centerline dilatation `theta(x)` computed by
       `PeriStatePlugin` matches the prescribed uniaxial strain `eps_v(x)` to
       relative L2 error <= 3.0e-2 (a-priori budget: finite-bond-extension
       uniaxial geometric nonlinearity eps_x^2 / (5 |eps_x|) <= 1.6% at
       |eps_x| = 0.08, plus O((delta/L)^2) nonlocal curvature averaging ~2.1%).
     - A2: Per-point Darcy micro-mobility `c_i` computed by `PeriPoroPlugin`
       matches `micro_mobility(k(theta_i), mu, delta, 3D)` to rel_err <= 1.0e-12
       for every law.

  B. CONSTANT-PERMEABILITY CONTROL vs 1-D FD.
     Centerline pressure profile `p(x, t_end)` matches the 1-D FD reference to
     L2_rel <= 5.0e-2 (5%). A-priori budget at delta/L = 3.5/24 = 0.146:
     nonlocal Dirichlet collar offset O(delta/L) near x = 0, L (~2-3% in L2),
     discrete 3-D lattice quadrature at m = 3.5 (-0.64%), and explicit
     forward-Euler time error (< 0.3%).

  C. KOZENY-CARMAN PERMEABILITY FEEDBACK vs 1-D FD.
     - C1: Centerline pressure profile matches the 1-D FD reference to
       L2_rel <= 6.0e-2 (6%, adding the ~1.6% finite-extension theta shift
       amplified by Kozeny-Carman's sensitivity).
     - C2: Mid-column pressure `p_KC(L/2, t_end)` exceeds the constant-k
       control by at least +0.20 * p0 (genuine drainage throttling).

  D. EXPONENTIAL PERMEABILITY FEEDBACK vs 1-D FD.
     - D1: Centerline pressure profile matches the 1-D FD reference to
       L2_rel <= 6.0e-2.
     - D2: Mid-column pressure `p_exp(L/2, t_end)` exceeds the constant-k
       control by at least +0.15 * p0.

  E. DYNAMIC COMPRESSION RAMP (LIVE PER-STEP MOBILITY UPDATE).
     With Kozeny-Carman and compression ramped linearly from 0 to full over
     `[0, 0.5 * t_end]`:
     - E1: Centerline pressure profile matches the time-varying 1-D FD
       reference to L2_rel <= 6.0e-2.
     - E2: Mid-column pressure lies strictly between the constant-k control
       and the statically pre-compressed Kozeny-Carman case with margin
       >= 0.05 * p0 from each, proving `poro_update_mobility` updates live
       every step.

  F. DELTA-REFINEMENT CHECK (KOZENY-CARMAN).
     Refining `dx` from 1.0 mm (`delta = 3.5 mm`) to 0.75 mm (`delta = 2.625 mm`)
     at fixed `m = delta/dx = 3.5` and fixed `L = 24 mm` must reduce the L2
     error against the local 1-D FD reference.

Run from repository root:
    $BENCH_PYTHON examples/pd_strain_permeability/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import argparse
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
EXAMPLE = "pd_strain_permeability"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")

# --- Pre-stated pass bands (derived a priori; never relaxed) -----------------
TOL_FD_SELF = 1.0e-3        # 0: 1-D FD reference vs exact Fourier series
TOL_THETA_L2 = 3.0e-2       # A1: PD theta(x) vs prescribed eps_v(x)
TOL_MOB_REL = 1.0e-12       # A2: PD micro-mobility vs permeability law
TOL_CONST_L2 = 5.0e-2       # B: constant-k PD vs 1-D FD
TOL_KC_L2 = 6.0e-2          # C1: Kozeny-Carman PD vs 1-D FD
MIN_KC_SEP = 0.20           # C2: (p_KC - p_const)/p0 at mid-column
TOL_EXP_L2 = 6.0e-2         # D1: Exponential PD vs 1-D FD
MIN_EXP_SEP = 0.15          # D2: (p_exp - p_const)/p0 at mid-column
TOL_RAMP_L2 = 6.0e-2        # E1: dynamic ramp PD vs 1-D FD
MIN_RAMP_MARGIN = 0.05      # E2: separation from both constant and static KC

# --- Shared physical parameters ----------------------------------------------
L_COL = 0.024               # free column length [m]
K0 = 1.0e-12                # reference permeability [m^2]
PHI0 = 0.20                 # initial porosity for Kozeny-Carman
BETA = 15.0                 # strain sensitivity for Exponential
MU = 1.0e-3                 # fluid dynamic viscosity [Pa*s]
STORAGE = 1.0e-6            # specific storage [1/Pa]
P0 = 1.0e6                  # initial excess pore pressure [Pa]
EPS0 = 0.02                 # uniform compression magnitude
EPS1 = 0.06                 # sinusoidal mid-column compression amplitude
T_END = 0.072               # final time [s] (T_v = D0 * t_end / (L/2)^2 = 0.50)
RAMP_TIME = 0.036           # linear compression ramp duration [s]

CARGO = [
    "cargo", "run", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE, "--",
]


# ── Independent 1-D continuum physics & Crank-Nicolson FD reference ───────────

def eps_v_field(x, L, eps0, eps1, alpha=1.0):
    """Prescribed 1-D compressive volumetric strain eps_v(x, t) <= 0."""
    return -alpha * (eps0 + eps1 * math.sin(math.pi * x / L))


def eval_permeability(law, eps_v, k0=K0, phi0=PHI0, beta=BETA):
    """Independent Python implementation of the three permeability laws."""
    if law == "constant":
        return k0
    if law == "kozeny_carman":
        j = 1.0 + eps_v
        if j <= 0.0:
            return 0.0
        phi = 1.0 - (1.0 - phi0) / j
        if phi <= 0.0:
            return 0.0
        return k0 * ((phi / phi0) ** 3) * (((1.0 - phi0) / (1.0 - phi)) ** 2)
    if law == "exponential":
        return k0 * math.exp(beta * eps_v)
    raise ValueError("unknown permeability law: %s" % law)


def exact_constant_fourier(x, t, L=L_COL, D=K0 / (MU * STORAGE), p0=P0, n_terms=200):
    """Exact Fourier series for 1-D double-drained diffusion on [0, L].

    p(x, t) = p0 * sum_{n odd} (4 / (n*pi)) * sin(n*pi*x/L) * exp(-(n*pi/L)^2 D t).
    """
    if t <= 0.0:
        return p0 if (0.0 < x < L) else 0.0
    s = 0.0
    for k in range(n_terms):
        n = 2 * k + 1
        lam = n * math.pi / L
        term = (4.0 / (n * math.pi)) * math.sin(lam * x) * math.exp(-lam * lam * D * t)
        s += term
        if abs(term) < 1.0e-15:
            break
    return p0 * s


def solve_tridiagonal(a, b, c, d):
    """Thomas algorithm for tridiagonal system a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]."""
    n = len(d)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def solve_1d_fd(
    law,
    L=L_COL,
    t_end=T_END,
    eps0=EPS0,
    eps1=EPS1,
    ramp_time=0.0,
    n_cells=200,
    n_steps=400,
    sample_times=None,
):
    """Independent 1-D Crank-Nicolson finite-volume solver for:

        S * dp/dt = d/dx [ (k(eps_v(x, t)) / mu) * dp/dx ],   x in (0, L),
        p(x, 0) = p0,   p(0, t) = p(L, t) = 0.

    Cell centres sit at x_i = (i + 0.5) * dx for i = 0..n_cells-1.
    Interior face diffusivities use the harmonic mean of adjacent cells;
    Dirichlet boundaries at x = 0 and x = L sit at half-cell distance dx/2.
    """
    dx = L / n_cells
    dt = t_end / n_steps
    xs = [(i + 0.5) * dx for i in range(n_cells)]
    p = [P0] * n_cells

    def build_conductances(t_eval):
        alpha = 1.0 if ramp_time <= 0.0 else max(0.0, min(1.0, t_eval / ramp_time))
        D_cell = [
            eval_permeability(law, eps_v_field(x, L, eps0, eps1, alpha)) / (MU * STORAGE)
            for x in xs
        ]
        # Face conductances g[f] for f = 0..n_cells (f=0 is x=0, f=n_cells is x=L).
        g = [0.0] * (n_cells + 1)
        g[0] = 2.0 * D_cell[0] / (dx * dx)
        g[n_cells] = 2.0 * D_cell[n_cells - 1] / (dx * dx)
        for f in range(1, n_cells):
            d_l = D_cell[f - 1]
            d_r = D_cell[f]
            d_face = (2.0 * d_l * d_r / (d_l + d_r)) if (d_l > 0.0 and d_r > 0.0) else 0.0
            g[f] = d_face / (dx * dx)
        return g

    def interp_mid(p_vec):
        if n_cells % 2 == 1:
            return p_vec[n_cells // 2]
        return 0.5 * (p_vec[n_cells // 2 - 1] + p_vec[n_cells // 2])

    history = [(0.0, interp_mid(p))]
    sample_set = set(sample_times) if sample_times else None
    samples = {}

    for step in range(n_steps):
        t_mid = (step + 0.5) * dt
        g = build_conductances(t_mid)
        half_dt = 0.5 * dt

        a = [0.0] * n_cells
        b = [0.0] * n_cells
        c = [0.0] * n_cells
        rhs = [0.0] * n_cells

        for i in range(n_cells):
            g_l = g[i]
            g_r = g[i + 1]
            a[i] = -half_dt * g_l if i > 0 else 0.0
            c[i] = -half_dt * g_r if i < n_cells - 1 else 0.0
            b[i] = 1.0 + half_dt * (g_l + g_r)

            p_l = p[i - 1] if i > 0 else 0.0
            p_r = p[i + 1] if i < n_cells - 1 else 0.0
            rhs[i] = p[i] + half_dt * (g_l * (p_l - p[i]) + g_r * (p_r - p[i]))

        p = solve_tridiagonal(a, b, c, rhs)
        t_now = (step + 1) * dt
        history.append((t_now, interp_mid(p)))
        if sample_set is not None and (step + 1) in sample_set:
            samples[t_now] = list(p)

    return {
        "x": xs,
        "p": p,
        "p_mid": interp_mid(p),
        "history": history,
        "samples": samples,
    }


def interp_1d(xs, ys, x_query):
    """Piecewise-linear interpolation on sorted cell centres with boundary clamping."""
    if x_query <= xs[0]:
        return ys[0]
    if x_query >= xs[-1]:
        return ys[-1]
    lo = 0
    hi = len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x_query:
            lo = mid
        else:
            hi = mid
    frac = (x_query - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + frac * (ys[hi] - ys[lo])


def l2_rel_error(pd_vals, ref_vals):
    num = sum((a - b) ** 2 for a, b in zip(pd_vals, ref_vals))
    den = sum(b ** 2 for b in ref_vals)
    return math.sqrt(num / den) if den > 0.0 else float("nan")


# ── Build / run / parse helpers ──────────────────────────────────────────────

def run_cmd(cmd, timeout=1800):
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout)


def build_example():
    print("building %s (release, --no-default-features --features precision-double)..." % EXAMPLE)
    r = run_cmd([
        "cargo", "build", "--release", "--no-default-features",
        "--features", "precision-double", "--example", EXAMPLE,
    ])
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def write_case_config(path, law, ramp_time=0.0, dx=0.001, m_ratio=3.5, n_lat=9, dt=3.0e-4, steps=240, report_every=20):
    """Generate a case TOML from the shipped template."""
    with open(BASE_CONFIG) as f:
        text = f.read()

    delta = m_ratio * dx
    n_collar = int(math.ceil(delta / dx))
    collar = n_collar * dx
    w_lat = n_lat * dx
    x_lat_min = -collar
    x_lat_max = L_COL + collar
    y_lat_min = -collar
    y_lat_max = w_lat + collar
    pad = delta + dx

    text = re.sub(r"(?m)^x_low\s*=.*$", "x_low = %.17g" % (x_lat_min - pad), text)
    text = re.sub(r"(?m)^x_high\s*=.*$", "x_high = %.17g" % (x_lat_max + pad), text)
    text = re.sub(r"(?m)^y_low\s*=.*$", "y_low = %.17g" % (y_lat_min - pad), text)
    text = re.sub(r"(?m)^y_high\s*=.*$", "y_high = %.17g" % (y_lat_max + pad), text)
    text = re.sub(r"(?m)^z_low\s*=.*$", "z_low = %.17g" % (y_lat_min - pad), text)
    text = re.sub(r"(?m)^z_high\s*=.*$", "z_high = %.17g" % (y_lat_max + pad), text)
    text = re.sub(r"(?m)^bin_size\s*=.*$", "bin_size = %.17g" % (1.05 * delta), text)
    text = re.sub(r"(?m)^horizon\s*=.*$", "horizon = %.17g" % delta, text)
    text = re.sub(r"(?m)^spacing\s*=.*$", "spacing = %.17g" % dx, text)
    text = re.sub(
        r"(?m)^min\s*=\s*\[.*$",
        "min = [%.17g, %.17g, %.17g]" % (x_lat_min, y_lat_min, y_lat_min),
        text,
    )
    text = re.sub(
        r"(?m)^max\s*=\s*\[.*$",
        "max = [%.17g, %.17g, %.17g]" % (x_lat_max, y_lat_max, y_lat_max),
        text,
    )
    text = re.sub(
        r"(?m)^lateral_max\s*=\s*\[.*$",
        "lateral_max = [%.17g, %.17g]" % (w_lat, w_lat),
        text,
    )
    text = re.sub(r"(?m)^ramp_time\s*=.*$", "ramp_time = %.17g" % ramp_time, text)
    text = re.sub(r"(?m)^report_every\s*=.*$", "report_every = %d" % report_every, text)
    text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % steps, text)
    text = re.sub(r"(?m)^dt\s*=.*$", "dt = %.17g" % dt, text)
    text = re.sub(r"(?m)^thermo\s*=.*$", "thermo = %d" % steps, text)

    if law == "constant":
        perm_block = "[peri_poro.permeability]\nlaw = \"constant\"\nk0 = %.17g\n" % K0
    elif law == "kozeny_carman":
        perm_block = "[peri_poro.permeability]\nlaw = \"kozeny_carman\"\nk0 = %.17g\nphi0 = %.17g\n" % (K0, PHI0)
    elif law == "exponential":
        perm_block = "[peri_poro.permeability]\nlaw = \"exponential\"\nk0 = %.17g\nbeta = %.17g\n" % (K0, BETA)
    else:
        raise ValueError("unknown law: %s" % law)

    text = re.sub(
        r"(?s)\[peri_poro\.permeability\].*?(?=\n\[column\])",
        perm_block,
        text,
    )

    with open(path, "w") as f:
        f.write(text)


def parse_output(out):
    res = {"config": {}, "history": [], "profile": [], "summary": {}}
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
        if kind == "CONFIG":
            res["config"] = kv
        elif kind == "HISTORY":
            res["history"].append(kv)
        elif kind == "PROFILE":
            res["profile"].append(kv)
        elif kind == "SUMMARY":
            res["summary"] = kv
    if "STRAIN_PERMEABILITY_DONE" not in out:
        sys.exit("example did not reach STRAIN_PERMEABILITY_DONE")
    return res


def run_case(tag, **kwargs):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg = os.path.join(OUTDIR, "config_%s.toml" % tag)
    write_case_config(cfg, **kwargs)
    r = run_cmd(CARGO + [os.path.relpath(cfg, REPO)])
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-3000:])
        sys.exit("RUN FAILED (%s)" % tag)
    with open(os.path.join(OUTDIR, "run_%s.log" % tag), "w") as f:
        f.write(r.stdout)
    return parse_output(r.stdout)


# ── Plotting ─────────────────────────────────────────────────────────────────

def render_plots(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        # Retry once under `uv run --with matplotlib` if available.
        if os.environ.get("PD_STRAIN_PERM_UV_PLOT") != "1":
            env = dict(os.environ)
            env["PD_STRAIN_PERM_UV_PLOT"] = "1"
            r = subprocess.run(
                ["uv", "run", "--quiet", "--with", "matplotlib", "python3", __file__, "--plot-only"],
                cwd=REPO,
                env=env,
                text=True,
                capture_output=True,
            )
            if r.returncode == 0:
                print(r.stdout.strip())
                return
        print("matplotlib unavailable; skipping plot generation")
        return

    os.makedirs(PLOTDIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

    styles = [
        ("constant", "Constant k (control)", "#4c72b0", "o"),
        ("exponential", "Exponential (beta=15)", "#55a868", "s"),
        ("kc_ramp", "Kozeny-Carman (ramp)", "#c44e52", "^"),
        ("kozeny_carman", "Kozeny-Carman (static)", "#8172b2", "D"),
    ]

    # Panel 1: Final axial pressure profile p(x, t_end) / p0
    ax = axes[0]
    for key, label, color, marker in styles:
        c = report["cases"][key]
        x_fd = [v * 1e3 for v in c["fd_profile_x"]]
        p_fd = [v / P0 for v in c["fd_profile_p"]]
        x_pd = [v * 1e3 for v in c["pd_profile_x"]]
        p_pd = [v / P0 for v in c["pd_profile_p"]]
        ax.plot(x_fd, p_fd, "-", color=color, linewidth=1.8, label=label)
        ax.plot(x_pd, p_pd, marker, color=color, markersize=4.2, markerfacecolor="none",
                markeredgewidth=1.2, linestyle="none")
    ax.set_xlabel("Axial coordinate x [mm]")
    ax.set_ylabel("Normalized pore pressure p / p0")
    ax.set_title("Final pressure profile at T_v = 0.50 (markers = PD, lines = 1-D FD)")
    ax.set_xlim(0.0, L_COL * 1e3)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower center", framealpha=0.92)

    # Panel 2: Mid-column pressure decay vs T_v
    ax = axes[1]
    t_scale = (K0 / (MU * STORAGE)) / ((0.5 * L_COL) ** 2)
    for key, label, color, marker in styles:
        c = report["cases"][key]
        tv_fd = [t * t_scale for t, _ in c["fd_history"]]
        pm_fd = [p / P0 for _, p in c["fd_history"]]
        tv_pd = [t * t_scale for t, _ in c["pd_history"]]
        pm_pd = [p / P0 for _, p in c["pd_history"]]
        ax.plot(tv_fd, pm_fd, "-", color=color, linewidth=1.8, label="%s (FD)" % label)
        ax.plot(tv_pd, pm_pd, marker, color=color, markersize=4.5, markerfacecolor="none",
                markeredgewidth=1.2, linestyle="none")
    ax.set_xlabel("Dimensionless time T_v = D0 t / (L/2)^2")
    ax.set_ylabel("Mid-column pressure p(L/2, t) / p0")
    ax.set_title("Mid-column drainage history (markers = PD, lines = 1-D FD)")
    ax.set_xlim(0.0, 0.52)
    ax.set_ylim(0.30, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower left")

    fig.tight_layout()
    out_png = os.path.join(PLOTDIR, "strain_permeability_validation.png")
    fig.savefig(out_png)
    plt.close(fig)
    print("wrote %s" % os.path.relpath(out_png, REPO))


# ── Main verification driver ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Verify pd_strain_permeability against 1-D FD reference.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plots from existing JSON report.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verification mode for CI: run every case and apply every gate, but skip "
        "plotting so the committed plots/strain_permeability_validation.png is left "
        "untouched (the JSON report already goes to the gitignored out/).",
    )
    args = parser.parse_args()
    if args.check and args.plot_only:
        parser.error("--check and --plot-only are mutually exclusive")

    report_path = os.path.join(OUTDIR, "strain_permeability_report.json")
    if args.plot_only:
        with open(report_path) as f:
            report = json.load(f)
        render_plots(report)
        return

    build_example()
    failures = []

    def check(ok, label, detail):
        print("  %-5s %-18s %s" % ("PASS" if ok else "FAIL", label, detail))
        if not ok:
            failures.append("%s: %s" % (label, detail))

    # --- Check 0: Self-verify 1-D FD reference against exact Fourier series ---
    print("\n=== 0: Independent 1-D FD reference self-check (constant k vs Fourier series) ===")
    fd_const = solve_1d_fd("constant", ramp_time=0.0)
    exact_vals = [exact_constant_fourier(x, T_END) for x in fd_const["x"]]
    fd_self_err = l2_rel_error(fd_const["p"], exact_vals)
    check(
        fd_self_err <= TOL_FD_SELF,
        "0/fd-self",
        "1-D Crank-Nicolson FD vs exact Fourier series L2_rel = %.3e (band %.0e)" % (fd_self_err, TOL_FD_SELF),
    )

    # Pre-compute the remaining 1-D FD references
    fd_kc = solve_1d_fd("kozeny_carman", ramp_time=0.0)
    fd_exp = solve_1d_fd("exponential", ramp_time=0.0)
    fd_ramp = solve_1d_fd("kozeny_carman", ramp_time=RAMP_TIME)

    # --- Run PD cases --------------------------------------------------------
    case_specs = [
        ("constant", dict(law="constant", ramp_time=0.0, dx=0.001, m_ratio=3.5, n_lat=9, dt=3.0e-4, steps=240, report_every=20), fd_const),
        ("kozeny_carman", dict(law="kozeny_carman", ramp_time=0.0, dx=0.001, m_ratio=3.5, n_lat=9, dt=3.0e-4, steps=240, report_every=20), fd_kc),
        ("exponential", dict(law="exponential", ramp_time=0.0, dx=0.001, m_ratio=3.5, n_lat=9, dt=3.0e-4, steps=240, report_every=20), fd_exp),
        ("kc_ramp", dict(law="kozeny_carman", ramp_time=RAMP_TIME, dx=0.001, m_ratio=3.5, n_lat=9, dt=3.0e-4, steps=240, report_every=20), fd_ramp),
        ("kc_fine", dict(law="kozeny_carman", ramp_time=0.0, dx=0.00075, m_ratio=3.5, n_lat=9, dt=1.6e-4, steps=450, report_every=30), fd_kc),
    ]

    cases_report = {}
    for tag, spec, fd_ref in case_specs:
        print("\n--- running case: %s ---" % tag)
        res = run_case(tag, **spec)
        prof = res["profile"]
        pd_x = [row["x"] for row in prof]
        pd_p = [row["p"] for row in prof]
        pd_theta = [row["theta"] for row in prof]
        pd_k = [row["k_eff"] for row in prof]

        ref_p_at_pd = [interp_1d(fd_ref["x"], fd_ref["p"], x) for x in pd_x]
        ref_eps_at_pd = [eps_v_field(x, L_COL, EPS0, EPS1, 1.0) for x in pd_x]

        p_l2 = l2_rel_error(pd_p, ref_p_at_pd)
        theta_l2 = l2_rel_error(pd_theta, ref_eps_at_pd)
        max_mob_err = res["summary"]["max_mob_rel_err"]

        cases_report[tag] = {
            "spec": spec,
            "config": res["config"],
            "summary": res["summary"],
            "p_l2_rel": p_l2,
            "theta_l2_rel": theta_l2,
            "max_mob_rel_err": max_mob_err,
            "p_mid_pd": res["summary"]["p_mid"],
            "p_mid_fd": fd_ref["p_mid"],
            "k_mid_pd": res["summary"]["k_mid"],
            "pd_profile_x": pd_x,
            "pd_profile_p": pd_p,
            "pd_profile_theta": pd_theta,
            "pd_profile_k": pd_k,
            "fd_profile_x": fd_ref["x"],
            "fd_profile_p": fd_ref["p"],
            "pd_history": [(h["t"], h["p_mid"]) for h in res["history"]],
            "fd_history": fd_ref["history"],
        }
        print(
            "  npoints=%d  dt/dt_crit=%.3f  p_mid/p0=%.4f (FD %.4f)  k_mid/k0=%.4f  p_L2=%.3e  theta_L2=%.3e"
            % (
                int(res["summary"]["npoints"]),
                res["config"]["dt"] / res["summary"]["dt_crit"],
                res["summary"]["p_mid"] / P0,
                fd_ref["p_mid"] / P0,
                res["summary"]["k_mid"] / K0,
                p_l2,
                theta_l2,
            )
        )

    # --- Evaluate pre-stated gates -------------------------------------------
    print("\n=== A: Dilatation and permeability-law recovery ===")
    for tag in ("constant", "kozeny_carman", "exponential", "kc_ramp"):
        c = cases_report[tag]
        check(
            c["theta_l2_rel"] <= TOL_THETA_L2,
            "A1/theta %s" % tag,
            "theta(x) vs prescribed eps_v(x) L2_rel = %.3e (band %.1e)" % (c["theta_l2_rel"], TOL_THETA_L2),
        )
        check(
            c["max_mob_rel_err"] <= TOL_MOB_REL,
            "A2/mob %s" % tag,
            "max |c_pd - c_law(theta)|/c = %.3e (band %.0e)" % (c["max_mob_rel_err"], TOL_MOB_REL),
        )

    print("\n=== B: Constant-permeability control vs 1-D FD ===")
    c_const = cases_report["constant"]
    check(
        c_const["p_l2_rel"] <= TOL_CONST_L2,
        "B/const-L2",
        "p(x, t_end) L2_rel = %.3e (band %.1e); p_mid/p0 = %.4f vs FD %.4f"
        % (c_const["p_l2_rel"], TOL_CONST_L2, c_const["p_mid_pd"] / P0, c_const["p_mid_fd"] / P0),
    )

    print("\n=== C: Kozeny-Carman permeability feedback vs 1-D FD ===")
    c_kc = cases_report["kozeny_carman"]
    kc_sep = (c_kc["p_mid_pd"] - c_const["p_mid_pd"]) / P0
    check(
        c_kc["p_l2_rel"] <= TOL_KC_L2,
        "C1/kc-L2",
        "p(x, t_end) L2_rel = %.3e (band %.1e); p_mid/p0 = %.4f vs FD %.4f"
        % (c_kc["p_l2_rel"], TOL_KC_L2, c_kc["p_mid_pd"] / P0, c_kc["p_mid_fd"] / P0),
    )
    check(
        kc_sep >= MIN_KC_SEP,
        "C2/kc-feedback",
        "(p_KC - p_const)/p0 = %+.4f (band >= +%.2f); k_mid/k0 = %.4f"
        % (kc_sep, MIN_KC_SEP, c_kc["k_mid_pd"] / K0),
    )

    print("\n=== D: Exponential permeability feedback vs 1-D FD ===")
    c_exp = cases_report["exponential"]
    exp_sep = (c_exp["p_mid_pd"] - c_const["p_mid_pd"]) / P0
    check(
        c_exp["p_l2_rel"] <= TOL_EXP_L2,
        "D1/exp-L2",
        "p(x, t_end) L2_rel = %.3e (band %.1e); p_mid/p0 = %.4f vs FD %.4f"
        % (c_exp["p_l2_rel"], TOL_EXP_L2, c_exp["p_mid_pd"] / P0, c_exp["p_mid_fd"] / P0),
    )
    check(
        exp_sep >= MIN_EXP_SEP,
        "D2/exp-feedback",
        "(p_exp - p_const)/p0 = %+.4f (band >= +%.2f); k_mid/k0 = %.4f"
        % (exp_sep, MIN_EXP_SEP, c_exp["k_mid_pd"] / K0),
    )

    print("\n=== E: Dynamic compression ramp (live per-step mobility update) ===")
    c_ramp = cases_report["kc_ramp"]
    margin_low = (c_ramp["p_mid_pd"] - c_const["p_mid_pd"]) / P0
    margin_high = (c_kc["p_mid_pd"] - c_ramp["p_mid_pd"]) / P0
    check(
        c_ramp["p_l2_rel"] <= TOL_RAMP_L2,
        "E1/ramp-L2",
        "p(x, t_end) L2_rel = %.3e (band %.1e); p_mid/p0 = %.4f vs FD %.4f"
        % (c_ramp["p_l2_rel"], TOL_RAMP_L2, c_ramp["p_mid_pd"] / P0, c_ramp["p_mid_fd"] / P0),
    )
    check(
        margin_low >= MIN_RAMP_MARGIN and margin_high >= MIN_RAMP_MARGIN,
        "E2/ramp-order",
        "p_const/p0=%.4f < p_ramp/p0=%.4f < p_KC/p0=%.4f (margins %+.4f, %+.4f; band >= %.2f)"
        % (
            c_const["p_mid_pd"] / P0,
            c_ramp["p_mid_pd"] / P0,
            c_kc["p_mid_pd"] / P0,
            margin_low,
            margin_high,
            MIN_RAMP_MARGIN,
        ),
    )

    print("\n=== F: delta-refinement check (Kozeny-Carman, fixed m = 3.5) ===")
    c_fine = cases_report["kc_fine"]
    check(
        c_fine["p_l2_rel"] < c_kc["p_l2_rel"] and c_fine["p_l2_rel"] <= TOL_KC_L2,
        "F/delta-refine",
        "L2_rel(dx=1.0mm, delta=3.5mm) = %.3e -> L2_rel(dx=0.75mm, delta=2.625mm) = %.3e"
        % (c_kc["p_l2_rel"], c_fine["p_l2_rel"]),
    )

    report = {
        "host": host_label(),
        "arch": "%s-%s" % (platform.machine(), platform.system().lower()),
        "fd_self_err": fd_self_err,
        "bands": {
            "fd_self": TOL_FD_SELF,
            "theta_l2": TOL_THETA_L2,
            "mob_rel": TOL_MOB_REL,
            "const_l2": TOL_CONST_L2,
            "kc_l2": TOL_KC_L2,
            "kc_sep": MIN_KC_SEP,
            "exp_l2": TOL_EXP_L2,
            "exp_sep": MIN_EXP_SEP,
            "ramp_l2": TOL_RAMP_L2,
            "ramp_margin": MIN_RAMP_MARGIN,
        },
        "cases": cases_report,
        "failures": failures,
    }
    os.makedirs(OUTDIR, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % os.path.relpath(report_path, REPO))

    if not args.check:
        render_plots(report)

    if failures:
        print("\n%d CHECK(S) FAILED:" % len(failures))
        for item in failures:
            print("  - %s" % item)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
