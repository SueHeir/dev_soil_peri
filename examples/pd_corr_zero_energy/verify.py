#!/usr/bin/env python3
"""Validation gate: zero-energy (hourglass) mode stabilisation in soil_peri_corr.

Non-ordinary state-based (correspondence) peridynamics maps the nonlocal
deformation gradient F to a classical constitutive law P(F) and back to the
force state T_corr = omega * P(F) * K^{-1} * xi (Silling et al., J. Elasticity
88 (2007) 151-184). Because F is constructed from a centrosymmetric family
sum, alternating (checkerboard / hourglass) displacement modes u_i = (-1)^(ix+iy+iz) * a
produce F = I identically and lie in the exact nullspace of T_corr.

`soil_peri_corr` superposes a Littlewood-style non-affine stabilisation force state

    T_s(xi_j) = g * c_bond * omega(|xi_j|) * (y_j - F * xi_j),
    c_bond    = 18 * K / (pi * delta^4),

parameterised by the dimensionless gain `g = stabilisation_coeff >= 0`.

This verifier runs three suites on a 3-D periodic cubic lattice (24 x 8 x 8,
dx = 1 mm, delta = 3 mm, m = 3, E = 1 GPa, nu = 0.30, rho = 1200 kg/m^3):

  Suite 1 (hourglass): pure 3-D checkerboard perturbation (a0 = 1e-7 m,
      v0 = 0.05 m/s) swept over g in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0].
  Suite 2 (smooth_wave): small-amplitude 1-D longitudinal standing wave
      u_x(x, 0) = A * sin(k * x), k = 2*pi/L_x, A = 4e-7 m (k*A ~ 1.05e-4),
      swept over the same g list to quantify the accuracy impact of g on a
      smooth non-affine solution.
  Suite 3 (combined): the smooth standing wave superposed with a small
      hourglass seed (a0 = 2e-8 m, v0 = 0.05 m/s) at g = 0.0 vs g = 0.1.

INDEPENDENT ANALYTICAL REFERENCE (coded here from first principles, never
calling Rust):
  On a periodic cubic lattice with family weights W_j = omega(|xi_j|) * w_pv(|xi_j|) * dx^3:
    * Hourglass frequency:
          omega_hg(g) = sqrt(4 * g * c_bond / rho * sum_{j odd} W_j)
      giving exact unbounded growth A(t) = a0 + v0 * t at g = 0 and bounded
      oscillation A_max(g) = sqrt(a0^2 + (v0 / omega_hg(g))^2) at g > 0.
    * Linearised 1-D longitudinal wave dispersion relation:
          k_eff       = (sum_j W_j * xi_{x,j} * sin(k * xi_{x,j})) / K_xx
          omega_corr^2 = c_P^2 * k_eff^2
          omega_stab^2 = (g * c_bond / rho) * (2 * sum_j W_j * (1 - cos(k * xi_{x,j})) - k_eff^2 * K_xx)
          omega_disp(k; g) = sqrt(omega_corr^2 + omega_stab^2)
      compared against the classical continuum P-wave frequency omega_P = c_P * k.

PRE-STATED PASS BANDS (derived before the run):
  A. Exact nullspace invariance: max ||F_i - I||_F <= 1e-12 at t = 0 for the
     pure hourglass mode (floating-point floor).
  B. Unstabilised hourglass growth: at g = 0, |hg_amp_end / (a0 + v0*T) - 1| <= 1e-6
     and hg_amp_end / hg_amp_init >= 10.0.
  C. Stabilised hourglass suppression: for every g > 0, hg_amp_max(g) decreases
     monotonically with g, achieves >= 5x suppression at default g = 0.1
     (hg_amp_max(0.1) <= 0.2 * hg_amp_end(0)), and matches the analytical peak
     A_max(g) within 1.0e-2 relative (sampling + O((omega*dt)^2) Verlet margin).
  D. Hourglass frequency: for every g >= 0.05 (>= 2 full cycles in T), the
     fitted oscillation frequency matches omega_hg(g) within 5.0e-3 relative.
  E. Smooth-wave dispersion agreement: for every g in G_SWEEP, the fitted
     smooth-wave frequency matches omega_disp(k; g) within 2.0e-3 relative
     (small-strain neo-Hookean nonlinearity is O(k*A) ~ 1e-4).
  F. Monotonic artificial stiffening: omega_meas(g) increases monotonically
     with g across G_SWEEP; frequency shift and L2 displacement errors vs both
     the classical P-wave and the g = 0 correspondence solution are reported.
  G. Combined wave + hourglass: at g = 0, non_wave_rms(T) > wave_amp_init
     (hourglass noise overtakes the wave); at g = 0.1, non_wave_rms_max <= 0.25 * wave_amp_init.
  H. Momentum conservation & finiteness: all_finite == true and
     max_com_vel <= 1e-10 m/s across every run.

Run from the repository root:
    $BENCH_PYTHON examples/pd_corr_zero_energy/verify.py
    $BENCH_PYTHON examples/pd_corr_zero_energy/verify.py --plot-only
Exit code 0 = ALL CHECKS PASSED.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")
PLOTDIR = os.path.join(HERE, "plots")
REPORT_JSON = os.path.join(HERE, "zero_energy_report.json")
# --check writes its report here instead (out/ is gitignored), so CI and local
# verification runs never rewrite the committed report or plot.
CHECK_REPORT_JSON = os.path.join(OUTDIR, "check", "zero_energy_report.json")
EXAMPLE = "pd_corr_zero_energy"

# --- Pre-stated sweep & pass bands ------------------------------------------
G_SWEEP = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

# Material and geometry (must match config.toml)
DX = 0.001
DELTA = 0.003
LX = 0.024
LY = 0.008
LZ = 0.008
E_MOD = 1.0e9
NU = 0.30
RHO = 1200.0
DT = 2.0e-8
STEPS = 1201          # 1200 intervals -> T = 2.4e-5 s (> 1 P-wave period)

# Initial perturbation amplitudes
HG_A0 = 1.0e-7
HG_V0 = 0.05
WAVE_AMP = 4.0e-7     # k * A = 2*pi/0.024 * 4e-7 = 1.047e-4 (linear-elastic regime)
COMB_HG_A0 = 2.0e-8
COMB_HG_V0 = 0.05

# Pre-stated tolerances
TOL_F_NULLSPACE = 1.0e-12      # A
TOL_HG_GROWTH_REL = 1.0e-6     # B
MIN_HG_GROWTH_RATIO = 10.0     # B
MAX_SUPPRESSION_G01 = 0.20     # C: >= 5x reduction at g = 0.1
TOL_HG_PEAK_REL = 1.0e-2       # C
TOL_HG_FREQ_REL = 5.0e-3       # D (for g >= 0.05)
TOL_WAVE_FREQ_REL = 2.0e-3     # E
MAX_COMB_NOISE_G01 = 0.25      # G: non_wave_rms_max / wave_amp_init at g = 0.1
TOL_COM_VEL = 1.0e-10          # H


# --- Independent analytical reference ---------------------------------------

def lattice_family_weights(dx, delta):
    """Build single-point periodic cubic-lattice family weights (inverse_length + linear PV)."""
    search = delta + 0.5 * dx
    n_s = int(math.ceil(search / dx))
    vol = dx ** 3
    bonds = []
    for ix in range(-n_s, n_s + 1):
        for iy in range(-n_s, n_s + 1):
            for iz in range(-n_s, n_s + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi_x = ix * dx
                xi_y = iy * dx
                xi_z = iz * dx
                r = math.sqrt(xi_x * xi_x + xi_y * xi_y + xi_z * xi_z)
                if r > search:
                    continue
                if r <= delta - 0.5 * dx:
                    frac = 1.0
                elif r < delta + 0.5 * dx:
                    frac = (delta + 0.5 * dx - r) / dx
                else:
                    frac = 0.0
                if frac <= 0.0:
                    continue
                omega = 1.0 / r
                w_j = omega * frac * vol
                bonds.append((ix, iy, iz, xi_x, xi_y, xi_z, w_j))
    return bonds


def analytic_reference(dx=DX, delta=DELTA, lx=LX, E=E_MOD, nu=NU, rho=RHO):
    """Compute exact hourglass stiffness/frequency and linearised wave dispersion."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    bulk = E / (3.0 * (1.0 - 2.0 * nu))
    c_p = math.sqrt((lam + 2.0 * mu) / rho)
    c_bond = 18.0 * bulk / (math.pi * (delta ** 4))
    k_wave = 2.0 * math.pi / lx
    omega_p = c_p * k_wave

    bonds = lattice_family_weights(dx, delta)
    k_xx = sum(w * xi_x * xi_x for (_, _, _, xi_x, _, _, w) in bonds)
    s_odd = sum(w for (ix, iy, iz, _, _, _, w) in bonds if (ix + iy + iz) % 2 != 0)
    sum_xi_sin = sum(w * xi_x * math.sin(k_wave * xi_x) for (_, _, _, xi_x, _, _, w) in bonds)
    sum_one_minus_cos = sum(w * (1.0 - math.cos(k_wave * xi_x)) for (_, _, _, xi_x, _, _, w) in bonds)

    k_eff = sum_xi_sin / k_xx
    omega_corr_sq = (c_p * k_eff) ** 2
    stab_wave_coeff = (c_bond / rho) * (2.0 * sum_one_minus_cos - (k_eff ** 2) * k_xx)
    hg_coeff = 4.0 * c_bond * s_odd / rho

    def omega_hg(g):
        return math.sqrt(max(0.0, g * hg_coeff))

    def hg_peak(g, a0, v0, t_end):
        if g <= 0.0:
            return abs(a0 + v0 * t_end)
        w = omega_hg(g)
        return math.sqrt(a0 * a0 + (v0 / w) ** 2)

    def omega_disp(g):
        return math.sqrt(omega_corr_sq + g * stab_wave_coeff)

    return {
        "lambda": lam,
        "mu": mu,
        "bulk": bulk,
        "c_p": c_p,
        "c_bond": c_bond,
        "k_wave": k_wave,
        "k_eff": k_eff,
        "omega_p": omega_p,
        "t_p": 2.0 * math.pi / omega_p,
        "n_bonds": len(bonds),
        "k_xx": k_xx,
        "s_odd": s_odd,
        "hg_coeff": hg_coeff,
        "stab_wave_coeff": stab_wave_coeff,
        "omega_hg": omega_hg,
        "hg_peak": hg_peak,
        "omega_disp": omega_disp,
    }


# --- Subprocess helpers -----------------------------------------------------

def build_binary():
    print("building %s (release, --no-default-features --features precision-double)..." % EXAMPLE)
    r = subprocess.run(
        ["cargo", "build", "--release", "--no-default-features",
         "--features", "precision-double", "--example", EXAMPLE],
        cwd=REPO, text=True, capture_output=True, timeout=1800,
    )
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")
    bin_path = os.path.join(REPO, "target", "release", "examples", EXAMPLE)
    if not os.path.exists(bin_path):
        sys.exit("BUILD SUCCEEDED BUT BINARY MISSING: %s" % bin_path)
    return bin_path


def write_case_config(path, g, mode, hg_disp, hg_vel, wave_amp, sample_every=10):
    with open(BASE_CONFIG) as f:
        text = f.read()
    text = re.sub(r"(?m)^stabilisation_coeff\s*=.*$", "stabilisation_coeff = %.17g" % g, text)
    text = re.sub(r'(?m)^mode\s*=.*$', 'mode = "%s"' % mode, text)
    text = re.sub(r"(?m)^hourglass_disp\s*=.*$", "hourglass_disp = %.17g" % hg_disp, text)
    text = re.sub(r"(?m)^hourglass_vel\s*=.*$", "hourglass_vel = %.17g" % hg_vel, text)
    text = re.sub(r"(?m)^wave_amp\s*=.*$", "wave_amp = %.17g" % wave_amp, text)
    text = re.sub(r"(?m)^sample_every\s*=.*$", "sample_every = %d" % sample_every, text)
    text = re.sub(r"(?m)^steps\s*=.*$", "steps = %d" % STEPS, text)
    text = re.sub(r"(?m)^dt\s*=.*$", "dt = %.17g" % DT, text)
    with open(path, "w") as f:
        f.write(text)


def parse_output(text):
    setup = {}
    samples = []
    summary = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        if kind not in ("setup", "sample", "summary"):
            continue
        kv = {}
        for tok in parts[1:]:
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if v in ("true", "false"):
                kv[k] = (v == "true")
            else:
                try:
                    kv[k] = float(v)
                except ValueError:
                    kv[k] = v
        if kind == "setup":
            setup = kv
        elif kind == "sample":
            samples.append(kv)
        elif kind == "summary":
            summary = kv
    return {"setup": setup, "samples": samples, "summary": summary}


def run_case(bin_path, tag, g, mode, hg_disp, hg_vel, wave_amp, sample_every=10):
    cfg_path = os.path.join(OUTDIR, "cfg_%s.toml" % tag)
    log_path = os.path.join(OUTDIR, "run_%s.log" % tag)
    write_case_config(cfg_path, g, mode, hg_disp, hg_vel, wave_amp, sample_every=sample_every)
    r = subprocess.run([bin_path, cfg_path], cwd=REPO, text=True, capture_output=True, timeout=600)
    with open(log_path, "w") as f:
        f.write(r.stdout)
        if r.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(r.stderr)
    if r.returncode != 0:
        raise RuntimeError("Case %s failed (rc=%d):\n%s" % (tag, r.returncode, r.stderr[-1500:]))
    parsed = parse_output(r.stdout)
    if not parsed["summary"] or not parsed["samples"]:
        raise RuntimeError("Case %s produced incomplete output (see %s)" % (tag, log_path))
    return parsed


# --- Signal analysis (pure Python, no scipy required) -----------------------

def fit_harmonic_frequency(times, values, omega_guess, is_cosine_only=False):
    """Fit y(t) = c*cos(w*t) + s*sin(w*t) by 1-D golden-section search on w around omega_guess."""
    def residual(w):
        n = len(times)
        if is_cosine_only:
            num = sum(y * math.cos(w * t) for t, y in zip(times, values))
            den = sum(math.cos(w * t) ** 2 for t in times)
            c = num / den if den > 0 else 0.0
            return sum((y - c * math.cos(w * t)) ** 2 for t, y in zip(times, values))
        s_cc = s_ss = s_cs = s_cy = s_sy = 0.0
        for t, y in zip(times, values):
            cw = math.cos(w * t)
            sw = math.sin(w * t)
            s_cc += cw * cw
            s_ss += sw * sw
            s_cs += cw * sw
            s_cy += cw * y
            s_sy += sw * y
        det = s_cc * s_ss - s_cs * s_cs
        if abs(det) < 1e-30:
            return float("inf")
        c = (s_ss * s_cy - s_cs * s_sy) / det
        s = (-s_cs * s_cy + s_cc * s_sy) / det
        err = 0.0
        for t, y in zip(times, values):
            d = y - (c * math.cos(w * t) + s * math.sin(w * t))
            err += d * d
        return err

    lo = 0.85 * omega_guess
    hi = 1.15 * omega_guess
    # Coarse grid first to guarantee global minimum in bracket
    n_grid = 120
    best_w = omega_guess
    best_r = float("inf")
    for k in range(n_grid + 1):
        w = lo + (hi - lo) * k / n_grid
        rv = residual(w)
        if rv < best_r:
            best_r = rv
            best_w = w
    step = (hi - lo) / n_grid
    a = max(lo, best_w - 2.0 * step)
    b = min(hi, best_w + 2.0 * step)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c1 = b - phi * (b - a)
    c2 = a + phi * (b - a)
    f1 = residual(c1)
    f2 = residual(c2)
    for _ in range(60):
        if f1 < f2:
            b, c2, f2 = c2, c1, f1
            c1 = b - phi * (b - a)
            f1 = residual(c1)
        else:
            a, c1, f1 = c1, c2, f2
            c2 = a + phi * (b - a)
            f2 = residual(c2)
    return 0.5 * (a + b)


def rel_l2_series(ys, ys_ref):
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(ys, ys_ref)))
    den = math.sqrt(sum(b * b for b in ys_ref))
    return num / den if den > 0 else 0.0


# --- Plotting ---------------------------------------------------------------

def render_plots(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; retrying plot under `uv run --with matplotlib`")
        r = subprocess.run(
            ["uv", "run", "--quiet", "--with", "matplotlib",
             "python", os.path.abspath(__file__), "--plot-only"],
            cwd=REPO, text=True, capture_output=True,
        )
        if r.returncode != 0:
            print("plot FAILED under uv:\n%s\n%s" % (r.stdout[-1000:], r.stderr[-1000:]))
        else:
            print(r.stdout.strip())
        return

    os.makedirs(PLOTDIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

    # Panel 1: Hourglass time series (g = 0 vs g = 0.01, 0.1, 1.0)
    ax = axes[0, 0]
    hg_cases = {c["g"]: c for c in report["hourglass_sweep"]}
    for g_val, ls, lbl in [
        (0.0, "-", "g = 0 (unstabilised)"),
        (0.01, "--", "g = 0.01"),
        (0.1, "-", "g = 0.1 (default)"),
        (1.0, ":", "g = 1.0"),
    ]:
        if g_val in hg_cases:
            ts = [t * 1e6 for t in hg_cases[g_val]["t"]]
            ys = [y * 1e6 for y in hg_cases[g_val]["hg_amp"]]
            ax.plot(ts, ys, ls, lw=1.6, label=lbl)
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Hourglass modal amplitude [um]")
    ax.set_title("A. Hourglass Mode: Growth (g=0) vs Suppression (g>0)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Peak hourglass amplitude vs g (simulation vs analytic)
    ax = axes[0, 1]
    gs_pos = [c["g"] for c in report["hourglass_sweep"] if c["g"] > 0]
    peaks_sim = [c["hg_amp_max"] * 1e6 for c in report["hourglass_sweep"] if c["g"] > 0]
    peaks_ana = [c["hg_amp_max_analytic"] * 1e6 for c in report["hourglass_sweep"] if c["g"] > 0]
    unstab_end = hg_cases[0.0]["hg_amp_end"] * 1e6
    ax.axhline(unstab_end, color="C3", ls="--", lw=1.3, label="g = 0 final amplitude (%.2f um)" % unstab_end)
    ax.loglog(gs_pos, peaks_ana, "k-", lw=1.5, label="Analytic A_max(g)")
    ax.loglog(gs_pos, peaks_sim, "o", color="C0", ms=6, label="soil_peri_corr measured")
    ax.set_xlabel("Stabilisation coefficient g")
    ax.set_ylabel("Peak hourglass amplitude [um]")
    ax.set_title("B. Hourglass Suppression vs Stabilisation Gain g")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: Smooth standing wave frequency & accuracy impact vs g
    ax = axes[1, 0]
    sw = report["smooth_wave_sweep"]
    gs_all = [c["g"] for c in sw]
    om_p = report["analytic"]["omega_p"]
    shift_sim = [(c["omega_meas"] / om_p - 1.0) * 100.0 for c in sw]
    shift_ana = [(c["omega_disp_analytic"] / om_p - 1.0) * 100.0 for c in sw]
    l2_cls = [c["l2_err_classical"] * 100.0 for c in sw]
    ax.plot(gs_all, shift_ana, "k-", lw=1.5, label="Analytic dispersion (omega/omega_P - 1)")
    ax.plot(gs_all, shift_sim, "o", color="C0", ms=6, label="soil_peri_corr measured freq. shift")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Stabilisation coefficient g")
    ax.set_ylabel("Frequency shift vs classical P-wave [%]")
    ax.set_title("C. Smooth Wave Dispersion Shift vs Stabilisation Gain g")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(gs_all, l2_cls, "s--", color="C1", ms=5, lw=1.2, label="L2 disp. error vs classical [%]")
    ax2.set_ylabel("L2 displacement error vs classical [%]", color="C1")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax2.legend(fontsize=8.5, loc="lower right")

    # Panel 4: Combined smooth wave + hourglass noise (g = 0 vs g = 0.1)
    ax = axes[1, 1]
    for c, col, lbl in [
        (report["combined"]["g_0.0"], "C3", "g = 0.0"),
        (report["combined"]["g_0.1"], "C2", "g = 0.1"),
    ]:
        ts = [t * 1e6 for t in c["t"]]
        ax.plot(ts, [v * 1e6 for v in c["wave_amp"]], "-", color=col, lw=1.5, label="%s smooth wave Q1(t)" % lbl)
        ax.plot(ts, [v * 1e6 for v in c["non_wave_rms"]], "--", color=col, lw=1.5, label="%s non-wave RMS" % lbl)
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Amplitude [um]")
    ax.set_title("D. Combined Smooth Wave + Hourglass Seed")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, ncol=2)

    fig.tight_layout()
    out_png = os.path.join(PLOTDIR, "zero_energy_stabilisation.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote %s" % out_png)


# --- Main verification driver -----------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Verify soil_peri_corr zero-energy stabilisation gate.")
    ap.add_argument("--plot-only", action="store_true",
                    help="Re-render plots from committed zero_energy_report.json")
    ap.add_argument("--check", action="store_true",
                    help="Verification mode for CI: run every case and apply every "
                         "gate, but write the report to out/check/ (gitignored) and "
                         "skip plotting, leaving the committed zero_energy_report.json "
                         "and plots/ untouched")
    args = ap.parse_args()
    if args.check and args.plot_only:
        ap.error("--check and --plot-only are mutually exclusive")

    if args.plot_only:
        with open(REPORT_JSON) as f:
            render_plots(json.load(f))
        return

    os.makedirs(OUTDIR, exist_ok=True)
    ref = analytic_reference()
    bin_path = build_binary()

    # Build job list for parallel execution
    jobs = []
    for g in G_SWEEP:
        jobs.append(("hg_g_%g" % g, g, "hourglass", HG_A0, HG_V0, 0.0, 10))
    for g in G_SWEEP:
        jobs.append(("sw_g_%g" % g, g, "smooth_wave", 0.0, 0.0, WAVE_AMP, 10))
    jobs.append(("comb_g_0", 0.0, "combined", COMB_HG_A0, COMB_HG_V0, WAVE_AMP, 10))
    jobs.append(("comb_g_0.1", 0.1, "combined", COMB_HG_A0, COMB_HG_V0, WAVE_AMP, 10))

    max_workers = min(4, max(1, os.cpu_count() or 2))
    print("running %d cases with %d worker(s)..." % (len(jobs), max_workers))
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_case, bin_path, *job): job[0] for job in jobs}
        for fut, tag in futs.items():
            results[tag] = fut.result()

    t_end = (STEPS - 1) * DT
    checks = []

    def record(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        status = "PASS" if passed else "FAIL"
        print("  [%s] %s: %s" % (status, name, detail))

    # --- Analyse Suite 1: Hourglass sweep -----------------------------------
    print("\n=== Suite 1: Pure hourglass mode sweep ===")
    hg_rows = []
    for g in G_SWEEP:
        res = results["hg_g_%g" % g]
        sm = res["summary"]
        samps = res["samples"]
        ts = [s["t"] for s in samps]
        ys = [s["hg_amp"] for s in samps]
        om_ana = ref["omega_hg"](g)
        peak_ana = ref["hg_peak"](g, HG_A0, HG_V0, t_end)
        om_meas = None
        om_rel_err = None
        if g >= 0.05:
            om_meas = fit_harmonic_frequency(ts, ys, om_ana, is_cosine_only=False)
            om_rel_err = abs(om_meas - om_ana) / om_ana
        peak_rel_err = abs(sm["hg_amp_max"] - peak_ana) / peak_ana
        hg_rows.append({
            "g": g,
            "hg_amp_init": sm["hg_amp_init"],
            "hg_amp_end": sm["hg_amp_end"],
            "hg_amp_max": sm["hg_amp_max"],
            "hg_amp_max_analytic": peak_ana,
            "peak_rel_err": peak_rel_err,
            "omega_hg_analytic": om_ana,
            "omega_hg_meas": om_meas,
            "omega_rel_err": om_rel_err,
            "max_f_dev_init": sm["max_f_dev_init"],
            "max_com_vel": sm["max_com_vel"],
            "all_finite": sm["all_finite"],
            "t": ts,
            "hg_amp": ys,
        })
        print(
            "  g=%-5g  hg_max=%10.4e (ana %10.4e, rel %.2e)  omega_hg=%s"
            % (
                g,
                sm["hg_amp_max"],
                peak_ana,
                peak_rel_err,
                ("%.4e (rel %.2e)" % (om_meas, om_rel_err)) if om_meas is not None else "n/a",
            )
        )

    # Check A: exact nullspace F = I at t = 0
    max_f_dev_all = max(r["max_f_dev_init"] for r in hg_rows)
    record("A_nullspace_F_identity", max_f_dev_all <= TOL_F_NULLSPACE,
           "max ||F - I||_F = %.3e (band <= %.1e)" % (max_f_dev_all, TOL_F_NULLSPACE))

    # Check B: unstabilised growth at g = 0
    hg0 = hg_rows[0]
    expected_end_0 = HG_A0 + HG_V0 * t_end
    rel_growth_err = abs(hg0["hg_amp_end"] - expected_end_0) / expected_end_0
    growth_ratio = abs(hg0["hg_amp_end"] / hg0["hg_amp_init"])
    record("B_unstabilised_growth",
           rel_growth_err <= TOL_HG_GROWTH_REL and growth_ratio >= MIN_HG_GROWTH_RATIO,
           "g=0 end=%.4e (exact %.4e, rel=%.2e <= %.1e), ratio=%.2fx (>= %.1fx)"
           % (hg0["hg_amp_end"], expected_end_0, rel_growth_err, TOL_HG_GROWTH_REL,
              growth_ratio, MIN_HG_GROWTH_RATIO))

    # Check C: stabilised suppression & monotonic decrease & analytic peak match
    pos_rows = [r for r in hg_rows if r["g"] > 0.0]
    monotone_hg = all(pos_rows[i]["hg_amp_max"] > pos_rows[i + 1]["hg_amp_max"]
                      for i in range(len(pos_rows) - 1))
    g01_row = [r for r in pos_rows if abs(r["g"] - 0.1) < 1e-12][0]
    supp_ratio_01 = g01_row["hg_amp_max"] / abs(hg0["hg_amp_end"])
    max_peak_err = max(r["peak_rel_err"] for r in pos_rows)
    record("C_stabilised_suppression",
           monotone_hg and supp_ratio_01 <= MAX_SUPPRESSION_G01 and max_peak_err <= TOL_HG_PEAK_REL,
           "monotone=%s, g=0.1/g=0 ratio=%.4f (<= %.2f, %.1fx suppression), max peak rel err=%.2e (<= %.1e)"
           % (monotone_hg, supp_ratio_01, MAX_SUPPRESSION_G01, 1.0 / supp_ratio_01,
              max_peak_err, TOL_HG_PEAK_REL))

    # Check D: hourglass oscillation frequency vs analytic
    freq_rows = [r for r in pos_rows if r["omega_rel_err"] is not None]
    max_hg_freq_err = max(r["omega_rel_err"] for r in freq_rows)
    record("D_hourglass_frequency",
           max_hg_freq_err <= TOL_HG_FREQ_REL,
           "max rel freq err (g>=0.05) = %.3e (band <= %.1e)" % (max_hg_freq_err, TOL_HG_FREQ_REL))

    # --- Analyse Suite 2: Smooth standing wave sweep ------------------------
    print("\n=== Suite 2: Smooth 1-D longitudinal standing wave sweep ===")
    sw_rows = []
    sw_g0_samps = results["sw_g_0"]["samples"]
    sw_g0_wave = [s["wave_amp"] for s in sw_g0_samps]
    om_p = ref["omega_p"]

    for g in G_SWEEP:
        res = results["sw_g_%g" % g]
        sm = res["summary"]
        samps = res["samples"]
        ts = [s["t"] for s in samps]
        ws = [s["wave_amp"] for s in samps]
        om_disp = ref["omega_disp"](g)
        om_meas = fit_harmonic_frequency(ts, ws, om_disp, is_cosine_only=True)
        om_disp_rel_err = abs(om_meas - om_disp) / om_disp
        om_classical_shift = (om_meas - om_p) / om_p

        classical_series = [WAVE_AMP * math.cos(om_p * t) for t in ts]
        l2_classical = rel_l2_series(ws, classical_series)
        l2_vs_g0 = rel_l2_series(ws, sw_g0_wave)

        sw_rows.append({
            "g": g,
            "omega_disp_analytic": om_disp,
            "omega_meas": om_meas,
            "omega_disp_rel_err": om_disp_rel_err,
            "omega_classical_shift": om_classical_shift,
            "l2_err_classical": l2_classical,
            "l2_err_vs_g0": l2_vs_g0,
            "max_com_vel": sm["max_com_vel"],
            "all_finite": sm["all_finite"],
            "t": ts,
            "wave_amp": ws,
        })
        print(
            "  g=%-5g  omega_meas=%10.4e (disp %10.4e, rel %.2e)  vs_P=%+.3f%%  L2_classical=%.3f%%  L2_vs_g0=%.3f%%"
            % (g, om_meas, om_disp, om_disp_rel_err,
               om_classical_shift * 100.0, l2_classical * 100.0, l2_vs_g0 * 100.0)
        )

    # Check E: smooth wave frequency vs analytic dispersion
    max_sw_disp_err = max(r["omega_disp_rel_err"] for r in sw_rows)
    record("E_smooth_wave_dispersion",
           max_sw_disp_err <= TOL_WAVE_FREQ_REL,
           "max rel err vs analytic omega_disp(k; g) = %.3e (band <= %.1e)"
           % (max_sw_disp_err, TOL_WAVE_FREQ_REL))

    # Check F: monotonic stiffening with g
    monotone_stiff = all(sw_rows[i]["omega_meas"] < sw_rows[i + 1]["omega_meas"]
                         for i in range(len(sw_rows) - 1))
    shift_g0_to_g2 = (sw_rows[-1]["omega_meas"] - sw_rows[0]["omega_meas"]) / sw_rows[0]["omega_meas"]
    record("F_monotonic_stiffening",
           monotone_stiff and shift_g0_to_g2 > 0.0,
           "monotone=%s, freq shift g=0 -> g=2.0: %+.3f%% (L2_vs_g0 at g=0.1: %.3f%%, at g=2.0: %.3f%%)"
           % (monotone_stiff, shift_g0_to_g2 * 100.0,
              [r for r in sw_rows if abs(r["g"] - 0.1) < 1e-12][0]["l2_err_vs_g0"] * 100.0,
              sw_rows[-1]["l2_err_vs_g0"] * 100.0))

    # --- Analyse Suite 3: Combined wave + hourglass -------------------------
    print("\n=== Suite 3: Combined smooth wave + hourglass seed ===")
    comb_data = {}
    for key, tag in [("g_0.0", "comb_g_0"), ("g_0.1", "comb_g_0.1")]:
        res = results[tag]
        sm = res["summary"]
        samps = res["samples"]
        non_wave = [s["non_wave_rms"] for s in samps]
        comb_data[key] = {
            "t": [s["t"] for s in samps],
            "wave_amp": [s["wave_amp"] for s in samps],
            "hg_amp": [s["hg_amp"] for s in samps],
            "non_wave_rms": non_wave,
            "non_wave_rms_end": non_wave[-1],
            "non_wave_rms_max": max(non_wave),
            "wave_amp_init": sm["wave_amp_init"],
            "max_com_vel": sm["max_com_vel"],
            "all_finite": sm["all_finite"],
        }
        print(
            "  %s  wave_init=%.3e  non_wave_rms_end=%.3e (%.2fx wave)  non_wave_rms_max=%.3e"
            % (key, sm["wave_amp_init"], non_wave[-1],
               non_wave[-1] / sm["wave_amp_init"], max(non_wave))
        )

    c0 = comb_data["g_0.0"]
    c1 = comb_data["g_0.1"]
    g0_swamped = c0["non_wave_rms_end"] > c0["wave_amp_init"]
    g1_clean = c1["non_wave_rms_max"] <= MAX_COMB_NOISE_G01 * c1["wave_amp_init"]
    record("G_combined_wave_preservation",
           g0_swamped and g1_clean,
           "g=0 non_wave_end/wave=%.2fx (> 1.0), g=0.1 non_wave_max/wave=%.3f (<= %.2f)"
           % (c0["non_wave_rms_end"] / c0["wave_amp_init"],
              c1["non_wave_rms_max"] / c1["wave_amp_init"],
              MAX_COMB_NOISE_G01))

    # Check H: momentum conservation & finiteness across all runs
    all_fin = all(r["all_finite"] for r in hg_rows + sw_rows + list(comb_data.values()))
    max_com = max(r["max_com_vel"] for r in hg_rows + sw_rows + list(comb_data.values()))
    record("H_momentum_and_finiteness",
           all_fin and max_com <= TOL_COM_VEL,
           "all_finite=%s, max_com_vel=%.3e m/s (band <= %.1e)" % (all_fin, max_com, TOL_COM_VEL))

    # --- Save JSON report & render plots ------------------------------------
    report = {
        "host": host_label(),
        "arch": os.uname().machine,
        "params": {
            "dx": DX, "delta": DELTA, "m": DELTA / DX,
            "lx": LX, "ly": LY, "lz": LZ,
            "E": E_MOD, "nu": NU, "rho": RHO,
            "dt": DT, "steps": STEPS, "t_end": t_end,
            "hg_a0": HG_A0, "hg_v0": HG_V0, "wave_amp": WAVE_AMP,
            "comb_hg_a0": COMB_HG_A0, "comb_hg_v0": COMB_HG_V0,
            "g_sweep": G_SWEEP,
        },
        "analytic": {
            k: v for k, v in ref.items() if not callable(v)
        },
        "hourglass_sweep": hg_rows,
        "smooth_wave_sweep": sw_rows,
        "combined": comb_data,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }
    report_path = CHECK_REPORT_JSON if args.check else REPORT_JSON
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote %s" % report_path)

    if not args.check:
        render_plots(report)

    print("\n=== SUMMARY ===")
    if report["all_passed"]:
        print("ALL %d CHECKS PASSED" % len(checks))
        sys.exit(0)
    else:
        failed = [c["name"] for c in checks if not c["passed"]]
        print("FAILED CHECKS: %s" % ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
