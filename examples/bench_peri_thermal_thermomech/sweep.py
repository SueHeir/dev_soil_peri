#!/usr/bin/env python3
"""Validation sweep and plotting harness for soil_peri_thermal and thermo-mechanical coupling.

Runs `bench_peri_thermal_thermomech` across all required validation gates:
  1. 1-D transient slab with fixed surface temperature vs Carslaw-Jaeger Fourier series & erfc
     (including delta-convergence, m-convergence, and surface-correction comparison)
  2. 1-D transient slab with constant surface heat flux vs analytic cosine series & erfc
     (including delta-convergence, m-convergence, and exact flux-energy conservation)
  3. 1-D steady-state slab with linear k(T) vs exact Kirchhoff transform
  4. 2-D transient square plate vs exact 2-D eigenmode solution (with delta refinement)
  5. 3-D thermoelastic free expansion (state-based and bond-based) and eigenstrain shrinkage
  6. 3-D constrained thermal/eigenstrain stress across nu and 1-D axially constrained bar
  7. Insulated 3-D block discrete thermal energy conservation with k(T) and surface correction
"""

import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from _common import host_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"


# ── Independent analytical reference solutions ────────────────────────────────


def slab_fixed_fourier(x: float, fo: float, L: float, T0: float, T1: float, n_terms: int = 200) -> float:
    """Carslaw & Jaeger (1959) 1-D slab with T(x,0)=T1 and T(0,t)=T(L,t)=T0."""
    s = 0.0
    for n in range(n_terms):
        k = 2 * n + 1
        arg = -(k * math.pi) ** 2 * fo
        if arg < -700.0:
            break
        s += (math.sin(k * math.pi * x / L) / k) * math.exp(arg)
    return T0 + (4.0 * (T1 - T0) / math.pi) * s


def semi_inf_fixed_erfc(x: float, t: float, alpha: float, T0: float, T1: float) -> float:
    """Semi-infinite 1-D body with T(x,0)=T1 and T(0,t)=T0."""
    if t <= 0.0:
        return T0 if x <= 0.0 else T1
    return T1 - (T1 - T0) * math.erfc(x / (2.0 * math.sqrt(alpha * t)))


def slab_flux_fourier(x: float, fo: float, L: float, k: float, q_s: float, T0: float, n_terms: int = 200) -> float:
    """Carslaw & Jaeger (1959) 1-D slab with constant flux q_s at x=0, insulated at x=L."""
    s = 0.0
    for n in range(1, n_terms + 1):
        arg = -(n * math.pi) ** 2 * fo
        if arg < -700.0:
            break
        s += (math.cos(n * math.pi * x / L) / (n * n)) * math.exp(arg)
    xi = x / L
    return T0 + (q_s * L / k) * (fo + (3.0 * (1.0 - xi) ** 2 - 1.0) / 6.0 - (2.0 / (math.pi ** 2)) * s)


def semi_inf_flux_erfc(x: float, t: float, alpha: float, k: float, q_s: float, T0: float) -> float:
    """Semi-infinite 1-D body with constant inward surface flux q_s at x=0."""
    if t <= 0.0:
        return T0
    denom = 2.0 * math.sqrt(alpha * t)
    eta = x / denom
    return T0 + (q_s / k) * (2.0 * math.sqrt(alpha * t / math.pi) * math.exp(-eta * eta) - x * math.erfc(eta))


def kirchhoff_steady(x: float, L: float, Ta: float, Tb: float, b: float) -> float:
    """Exact steady 1-D profile for k(T) = k0 * (1 + b * (T - Ta))."""
    dTb = Tb - Ta
    phi = (x / L) * (dTb + 0.5 * b * dTb * dTb)
    dT = (2.0 * phi) / (1.0 + math.sqrt(1.0 + 2.0 * b * phi))
    return Ta + dT


def rel_l2(num, ref, base: float = 0.0) -> float:
    e2 = sum((a - b) ** 2 for a, b in zip(num, ref))
    r2 = sum((b - base) ** 2 for b in ref)
    return math.sqrt(e2) / max(math.sqrt(r2), 1e-30)


def fit_log_rate(hs, errs) -> float:
    """Least-squares slope of log(err) vs log(h)."""
    xs = [math.log(h) for h in hs]
    ys = [math.log(max(e, 1e-16)) for e in errs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


# ── Runner ────────────────────────────────────────────────────────────────────


def find_binary() -> Path:
    bin_path = ROOT / "target" / "release" / "examples" / "bench_peri_thermal_thermomech"
    if not bin_path.exists():
        cmd = [
            "cargo",
            "build",
            "--release",
            "--example",
            "bench_peri_thermal_thermomech",
            "--no-default-features",
            "--features",
            "precision-double",
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
    return bin_path


def run_case(bin_path: Path, *args: str) -> dict:
    proc = subprocess.run(
        [str(bin_path), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from {args}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def generate_plots(results: dict) -> None:
    """Render validation plots from `results` into `PLOTS_DIR`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = results["data"]
    fixed_delta_ladder = data["fixed_delta_ladder"]
    flux_delta_ladder = data["flux_delta_ladder"]
    fixed_m_uncorr = data["fixed_m_uncorr"]
    fixed_m_corr = data["fixed_m_corr"]
    flux_m_ladder = data["flux_m_ladder"]
    rate_fixed_delta = data["rate_fixed_delta"]
    rate_flux_delta = data["rate_flux_delta"]
    constrained_3d = data["thermomech_constrained"]["3d_nu_sweep"]
    rc_bar = data["thermomech_constrained"]["bar"]
    r_free_state = data["thermomech_free"]["state"]
    r_free_bond = data["thermomech_free"]["bond"]
    r_free_eig = data["thermomech_free"]["eigenstrain_shrinkage"]
    max_3d_err = max(d["rel_err"] for d in constrained_3d)
    bar_lat_err = abs(rc_bar["eps_lat"] - rc_bar["expected_lat"]) / abs(rc_bar["expected_lat"])

    # Plot 1: 1-D profiles (Fixed-T, Flux, Kirchhoff k(T))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    d05 = fixed_delta_ladder[2]
    d02 = data["fixed_fo02"]
    de = data["fixed_erfc"]
    ax.plot(d05["x"], d05["ref"], "k-", lw=1.5, label="Fourier Fo=0.05")
    ax.plot(d05["x"][::8], d05["T"][::8], "o", ms=4, label="PD Fo=0.05")
    ax.plot(d02["x"], d02["ref"], "b--", lw=1.5, label="Fourier Fo=0.20")
    ax.plot(d02["x"][::8], d02["T"][::8], "s", ms=4, label="PD Fo=0.20")
    ax.plot(de["x"], de["ref"], "r:", lw=1.5, label="erfc Fo=0.005")
    ax.plot(de["x"][::6], de["T"][::6], "^", ms=3.5, label="PD Fo=0.005")
    ax.set_xlabel("x / L")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("1-D Slab: Fixed Surface T")
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    df1 = flux_delta_ladder[1]
    dfe = data["flux_erfc"]
    ax.plot(df1["x"], df1["ref"], "k-", lw=1.5, label="Fourier Fo=0.10")
    ax.plot(df1["x"][::4], df1["T"][::4], "o", ms=4, label="PD Fo=0.10")
    ax.plot(dfe["x"], dfe["ref"], "r--", lw=1.5, label="erfc Fo=0.01")
    ax.plot(dfe["x"][::8], dfe["T"][::8], "^", ms=3.5, label="PD Fo=0.01")
    ax.set_xlabel("x / L")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("1-D Slab: Constant Surface Flux")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    dkt = data["slab_1d_kt"]
    ax.plot(dkt["x"], dkt["ref"], "k-", lw=1.5, label="Kirchhoff analytic")
    ax.plot(dkt["x"][::4], dkt["T"][::4], "o", ms=4, label="PD linear k(T)")
    ax.set_xlabel("x / L")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("1-D Steady k(T) (Kirchhoff)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "slab_1d_fixed_and_flux.png", dpi=150)
    plt.close(fig)

    # Plot 2: delta and m convergence + surface effect + 2-D delta convergence
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    deltas = [d["delta"] for d in fixed_delta_ladder]
    ax.loglog(deltas, [d["rel_l2"] for d in fixed_delta_ladder], "o-", label=f"1-D Fixed-T (rate={rate_fixed_delta:.2f})")
    ax.loglog(deltas, [d["rel_l2"] for d in flux_delta_ladder], "s-", label=f"1-D Flux BC (rate={rate_flux_delta:.2f})")
    p2d = data["plate_2d"]
    ax.loglog([d["delta"] for d in p2d], [d["rel_l2"] for d in p2d], "^-", label=f"2-D Plate (rate={data['rate_2d']:.2f})")
    ax.loglog(deltas, [0.5 * (d / deltas[0]) ** 1.0 * fixed_delta_ladder[0]["rel_l2"] for d in deltas], "k:", label="O(delta) ref")
    ax.set_xlabel("Horizon delta / L")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("Delta-Convergence (1-D & 2-D, surface-corrected)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    ms = [d["m"] for d in fixed_m_uncorr]
    ax.plot(ms, [d["rel_l2"] for d in fixed_m_uncorr], "o--", label="Fixed-T uncorrected")
    ax.plot(ms, [d["rel_l2"] for d in fixed_m_corr], "o-", label="Fixed-T surface-corrected")
    ax.plot(ms, [d["uncorr"] for d in flux_m_ladder], "s--", label="Flux BC uncorrected")
    ax.plot(ms, [d["corr"] for d in flux_m_ladder], "s-", label="Flux BC surface-corrected")
    ax.set_xlabel("Horizon ratio m = delta / dx")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("m-Convergence & Surface-Effect Correction (delta/L = 0.1)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "convergence_delta_m.png", dpi=150)
    plt.close(fig)

    # Plot 3: Thermo-mechanics validation
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    nus = [d["nu"] for d in constrained_3d]
    sig_pd = [d["sigma"][0] / 1e6 for d in constrained_3d]
    sig_an = [d["expected_sigma"] / 1e6 for d in constrained_3d]
    ax.plot(nus, sig_an, "k-", lw=1.8, label="Analytic -E alpha dT / (1 - 2 nu)")
    ax.plot(nus, sig_pd, "ro", ms=7, label="PD state-based (virial)")
    ax.set_xlabel("Poisson's ratio nu")
    ax.set_ylabel("Hydrostatic thermal stress [MPa]")
    ax.set_title("3-D Constrained Thermal Stress vs nu")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    labels = ["Free\n(state)", "Free\n(bond)", "Shrinkage\n(eig hook)", "3D Constr.\n(max nu)", "Bar\nsigma_xx", "Bar\neps_lat"]
    errs_pct = [
        r_free_state["max_rel_err"] * 100.0,
        r_free_bond["max_rel_err"] * 100.0,
        r_free_eig["max_rel_err"] * 100.0,
        max_3d_err * 100.0,
        rc_bar["rel_err"] * 100.0,
        bar_lat_err * 100.0,
    ]
    bars = ax.bar(labels, errs_pct, color=["#2a9d8f", "#2a9d8f", "#e9c46a", "#264653", "#f4a261", "#f4a261"])
    ax.axhline(5.0, color="r", ls="--", lw=1.0, label="Bar 5% band")
    ax.axhline(0.5, color="g", ls=":", lw=1.0, label="Free 0.5% band")
    ax.set_ylabel("Relative error [%]")
    ax.set_title("Thermo-Mechanical & Eigenstrain Gate Errors")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    for b_bar, val in zip(bars, errs_pct):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.08, f"{val:.2e}%" if val < 0.01 else f"{val:.2f}%", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "thermomech_validation.png", dpi=150)
    plt.close(fig)
    print(f"Plots saved to {PLOTS_DIR}")


def main() -> int:
    if "--plot-only" in sys.argv:
        with open(OUT_DIR / "results.json") as f:
            results = json.load(f)
        generate_plots(results)
        return 0
    t0 = time.time()
    bin_path = find_binary()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    host = host_label()
    arch = f"{platform.machine()}-{platform.system().lower()}"
    results = {
        "host": host,
        "arch": arch,
        "gates": {},
        "data": {},
    }

    def record(name: str, passed: bool, detail: str, metric: float, band: str):
        results["gates"][name] = {
            "status": "PASS" if passed else "FAIL",
            "metric": metric,
            "band": band,
            "detail": detail,
        }
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {name}: {detail} (band: {band})")

    # ── 1. 1-D transient slab: fixed surface temperature ──────────────────────
    fixed_delta_ladder = []
    for nx in (40, 80, 160):
        r = run_case(bin_path, "--case", "slab_1d_fixed", "--nx", str(nx), "--m", "4", "--fo", "0.05", "--surface-correction", "true")
        ref = [slab_fixed_fourier(x, 0.05, 1.0, 300.0, 400.0) for x in r["x"]]
        err = rel_l2(r["T"], ref, base=300.0)
        fixed_delta_ladder.append({"nx": nx, "delta": r["delta"], "rel_l2": err, "x": r["x"], "T": r["T"], "ref": ref})
    rate_fixed_delta = fit_log_rate([d["delta"] for d in fixed_delta_ladder], [d["rel_l2"] for d in fixed_delta_ladder])
    results["data"]["fixed_delta_ladder"] = fixed_delta_ladder
    results["data"]["rate_fixed_delta"] = rate_fixed_delta

    record(
        "slab_1d_fixed_fourier_fo005",
        fixed_delta_ladder[2]["rel_l2"] < 0.02,
        f"nx=160 m=4 (delta/L=0.025) rel_L2={fixed_delta_ladder[2]['rel_l2']:.4e}",
        fixed_delta_ladder[2]["rel_l2"],
        "< 2.0e-2",
    )
    record(
        "slab_1d_fixed_delta_convergence",
        rate_fixed_delta > 0.8 and fixed_delta_ladder[2]["rel_l2"] < fixed_delta_ladder[1]["rel_l2"] < fixed_delta_ladder[0]["rel_l2"],
        f"rate={rate_fixed_delta:.3f}, L2={[round(d['rel_l2'], 5) for d in fixed_delta_ladder]}",
        rate_fixed_delta,
        "rate > 0.8 & monotonic",
    )

    # Late-time Fo = 0.2 check at delta/L = 0.025 (nx = 160, m = 4)
    r_fo02 = run_case(bin_path, "--case", "slab_1d_fixed", "--nx", "160", "--m", "4", "--fo", "0.2", "--surface-correction", "true")
    ref_fo02 = [slab_fixed_fourier(x, 0.2, 1.0, 300.0, 400.0) for x in r_fo02["x"]]
    err_fo02 = rel_l2(r_fo02["T"], ref_fo02, base=300.0)
    results["data"]["fixed_fo02"] = {"x": r_fo02["x"], "T": r_fo02["T"], "ref": ref_fo02, "rel_l2": err_fo02}
    record("slab_1d_fixed_fourier_fo02", err_fo02 < 0.05, f"nx=160 m=4 rel_L2={err_fo02:.4e}", err_fo02, "< 5.0e-2")

    # Early-time erfc check (Fo = 0.005, compare on x in [0, 0.4] where slab matches semi-infinite erfc)
    r_erfc = run_case(bin_path, "--case", "slab_1d_fixed", "--nx", "160", "--m", "4", "--fo", "0.005", "--surface-correction", "true")
    half_idx = [i for i, x in enumerate(r_erfc["x"]) if x <= 0.4]
    ref_erfc = [semi_inf_fixed_erfc(r_erfc["x"][i], 0.005, 1.0, 300.0, 400.0) for i in half_idx]
    num_erfc = [r_erfc["T"][i] for i in half_idx]
    err_erfc = rel_l2(num_erfc, ref_erfc, base=300.0)
    results["data"]["fixed_erfc"] = {"x": [r_erfc["x"][i] for i in half_idx], "T": num_erfc, "ref": ref_erfc, "rel_l2": err_erfc}
    record("slab_1d_fixed_erfc_early", err_erfc < 0.03, f"nx=160 m=4 Fo=0.005 rel_L2={err_erfc:.4e}", err_erfc, "< 3.0e-2")

    # m-convergence ladder at fixed delta = 0.1 (nx = 10*m), comparing uncorrected vs surface-corrected
    fixed_m_uncorr = []
    fixed_m_corr = []
    for m in (2, 3, 4, 6):
        nx = 10 * m
        ru = run_case(bin_path, "--case", "slab_1d_fixed", "--nx", str(nx), "--m", str(m), "--fo", "0.05", "--surface-correction", "false")
        rc = run_case(bin_path, "--case", "slab_1d_fixed", "--nx", str(nx), "--m", str(m), "--fo", "0.05", "--surface-correction", "true")
        ref_m = [slab_fixed_fourier(x, 0.05, 1.0, 300.0, 400.0) for x in ru["x"]]
        fixed_m_uncorr.append({"m": m, "nx": nx, "rel_l2": rel_l2(ru["T"], ref_m, base=300.0)})
        fixed_m_corr.append({"m": m, "nx": nx, "rel_l2": rel_l2(rc["T"], ref_m, base=300.0)})
    results["data"]["fixed_m_uncorr"] = fixed_m_uncorr
    results["data"]["fixed_m_corr"] = fixed_m_corr
    # Check that both uncorrected and surface-corrected m-ladders converge monotonically
    # at fixed delta/L = 0.1, and that surface correction removes the coarse-m quadrature error.
    m_mono = all(fixed_m_uncorr[i + 1]["rel_l2"] < fixed_m_uncorr[i]["rel_l2"] for i in range(len(fixed_m_uncorr) - 1))
    m_corr_mono = all(fixed_m_corr[i + 1]["rel_l2"] < fixed_m_corr[i]["rel_l2"] for i in range(len(fixed_m_corr) - 1))
    sc_improves_coarse = fixed_m_corr[0]["rel_l2"] < fixed_m_uncorr[0]["rel_l2"]
    record(
        "slab_1d_fixed_m_convergence_and_surface_corr",
        m_mono and m_corr_mono and sc_improves_coarse,
        f"uncorr={[round(d['rel_l2'], 4) for d in fixed_m_uncorr]}, corr={[round(d['rel_l2'], 4) for d in fixed_m_corr]}",
        fixed_m_corr[-1]["rel_l2"],
        "monotonic ladders & corr(m=2) < uncorr(m=2)",
    )

    # ── 2. 1-D transient slab: constant surface heat flux ─────────────────────
    flux_delta_ladder = []
    for nx in (40, 80, 160):
        r = run_case(bin_path, "--case", "slab_1d_flux", "--nx", str(nx), "--m", "4", "--fo", "0.1", "--flux", "100.0", "--surface-correction", "true")
        ref = [slab_flux_fourier(x, 0.1, 1.0, 1.0, 100.0, 300.0) for x in r["x"]]
        err = rel_l2(r["T"], ref, base=300.0)
        flux_delta_ladder.append({"nx": nx, "delta": r["delta"], "rel_l2": err, "energy_rel_err": r["energy_rel_err"], "x": r["x"], "T": r["T"], "ref": ref})
    rate_flux_delta = fit_log_rate([d["delta"] for d in flux_delta_ladder], [d["rel_l2"] for d in flux_delta_ladder])
    results["data"]["flux_delta_ladder"] = flux_delta_ladder
    results["data"]["rate_flux_delta"] = rate_flux_delta

    record(
        "slab_1d_flux_fourier_fo01",
        flux_delta_ladder[1]["rel_l2"] < 0.02,
        f"nx=80 m=4 rel_L2={flux_delta_ladder[1]['rel_l2']:.4e}",
        flux_delta_ladder[1]["rel_l2"],
        "< 2.0e-2",
    )
    record(
        "slab_1d_flux_delta_convergence",
        rate_flux_delta > 0.8 and flux_delta_ladder[2]["rel_l2"] < flux_delta_ladder[1]["rel_l2"] < flux_delta_ladder[0]["rel_l2"],
        f"rate={rate_flux_delta:.3f}, L2={[round(d['rel_l2'], 5) for d in flux_delta_ladder]}",
        rate_flux_delta,
        "rate > 0.8 & monotonic",
    )
    max_flux_e_err = max(d["energy_rel_err"] for d in flux_delta_ladder)
    record(
        "slab_1d_flux_energy_balance",
        max_flux_e_err < 1e-11,
        f"max |dE - q_s*t|/(q_s*t) = {max_flux_e_err:.3e}",
        max_flux_e_err,
        "< 1.0e-11",
    )

    # Early-time semi-infinite constant-flux erfc check (Fo = 0.01)
    r_flux_erfc = run_case(bin_path, "--case", "slab_1d_flux", "--nx", "160", "--m", "4", "--fo", "0.01", "--flux", "100.0", "--surface-correction", "true")
    ref_flux_erfc = [semi_inf_flux_erfc(x, 0.01, 1.0, 1.0, 100.0, 300.0) for x in r_flux_erfc["x"]]
    err_flux_erfc = rel_l2(r_flux_erfc["T"], ref_flux_erfc, base=300.0)
    results["data"]["flux_erfc"] = {"x": r_flux_erfc["x"], "T": r_flux_erfc["T"], "ref": ref_flux_erfc, "rel_l2": err_flux_erfc}
    record("slab_1d_flux_erfc_early", err_flux_erfc < 0.03, f"nx=160 m=4 Fo=0.01 rel_L2={err_flux_erfc:.4e}", err_flux_erfc, "< 3.0e-2")

    # m-convergence ladder for flux BC at fixed delta = 0.1
    flux_m_ladder = []
    for m in (2, 3, 4, 6):
        nx = 10 * m
        ru = run_case(bin_path, "--case", "slab_1d_flux", "--nx", str(nx), "--m", str(m), "--fo", "0.1", "--flux", "100.0", "--surface-correction", "false")
        rc = run_case(bin_path, "--case", "slab_1d_flux", "--nx", str(nx), "--m", str(m), "--fo", "0.1", "--flux", "100.0", "--surface-correction", "true")
        ref_m = [slab_flux_fourier(x, 0.1, 1.0, 1.0, 100.0, 300.0) for x in ru["x"]]
        flux_m_ladder.append({"m": m, "nx": nx, "uncorr": rel_l2(ru["T"], ref_m, base=300.0), "corr": rel_l2(rc["T"], ref_m, base=300.0)})
    results["data"]["flux_m_ladder"] = flux_m_ladder
    flux_m_ok = all(flux_m_ladder[i + 1]["uncorr"] < flux_m_ladder[i]["uncorr"] for i in range(len(flux_m_ladder) - 1)) and flux_m_ladder[-1]["corr"] < flux_m_ladder[-1]["uncorr"]
    record(
        "slab_1d_flux_m_convergence",
        flux_m_ok,
        f"uncorr={[round(d['uncorr'], 4) for d in flux_m_ladder]}, corr={[round(d['corr'], 4) for d in flux_m_ladder]}",
        flux_m_ladder[-1]["corr"],
        "monotonic uncorr & corr(m=6) < uncorr(m=6)",
    )

    # ── 3. 1-D steady-state k(T) vs Kirchhoff transform ───────────────────────
    r_kt = run_case(bin_path, "--case", "slab_1d_kt", "--nx", "80", "--m", "4", "--b", "0.01", "--surface-correction", "true")
    ref_kt = [kirchhoff_steady(x, 1.0, 300.0, 400.0, 0.01) for x in r_kt["x"]]
    err_kt = rel_l2(r_kt["T"], ref_kt, base=300.0)
    results["data"]["slab_1d_kt"] = {"x": r_kt["x"], "T": r_kt["T"], "ref": ref_kt, "k": r_kt["k"], "rel_l2": err_kt}
    record("slab_1d_kt_kirchhoff", err_kt < 0.01, f"nx=80 m=4 b=0.01 rel_L2={err_kt:.4e}", err_kt, "< 1.0e-2")

    # ── 4. 2-D transient square plate vs analytic eigenmode ───────────────────
    plate_2d = []
    for nx in (16, 32, 64):
        r2 = run_case(bin_path, "--case", "plate_2d_transient", "--nx", str(nx), "--m", "3", "--fo", "0.05", "--surface-correction", "true")
        plate_2d.append(r2)
    rate_2d = fit_log_rate([d["delta"] for d in plate_2d], [d["rel_l2"] for d in plate_2d])
    results["data"]["plate_2d"] = plate_2d
    results["data"]["rate_2d"] = rate_2d
    record(
        "plate_2d_transient_analytic",
        plate_2d[2]["rel_l2"] < 0.055 and rate_2d > 0.85,
        f"nx=(16,32,64) L2={[round(d['rel_l2'], 4) for d in plate_2d]}, delta-rate={rate_2d:.3f}",
        plate_2d[2]["rel_l2"],
        "< 5.5% at nx=64 & rate > 0.85",
    )

    # ── 5. Thermoelastic free expansion & eigenstrain shrinkage ───────────────
    r_free_state = run_case(bin_path, "--case", "thermomech_free", "--model", "state", "--nu", "0.3", "--alpha", "2e-5", "--dT", "50", "--eig", "0.0", "--steps", "3000")
    r_free_bond = run_case(bin_path, "--case", "thermomech_free", "--model", "bond", "--nu", "0.25", "--alpha", "2e-5", "--dT", "50", "--eig", "0.0", "--steps", "3000")
    r_free_eig = run_case(bin_path, "--case", "thermomech_free", "--model", "state", "--nu", "0.3", "--alpha", "0.0", "--dT", "0.0", "--eig", "-0.005", "--steps", "3000")
    results["data"]["thermomech_free"] = {
        "state": r_free_state,
        "bond": r_free_bond,
        "eigenstrain_shrinkage": r_free_eig,
    }
    record("thermomech_free_state", r_free_state["max_rel_err"] < 5e-3, f"nu=0.3 rel_err={r_free_state['max_rel_err']:.4e}", r_free_state["max_rel_err"], "< 5.0e-3")
    record("thermomech_free_bond", r_free_bond["max_rel_err"] < 5e-3, f"nu=0.25 rel_err={r_free_bond['max_rel_err']:.4e}", r_free_bond["max_rel_err"], "< 5.0e-3")
    record("thermomech_free_eigenstrain_shrinkage", r_free_eig["max_rel_err"] < 5e-3, f"eig=-0.005 rel_err={r_free_eig['max_rel_err']:.4e}", r_free_eig["max_rel_err"], "< 5.0e-3")

    # ── 6. Constrained thermal & eigenstrain stress ───────────────────────────
    constrained_3d = []
    for nu in (0.0, 0.25, 0.3, 0.35):
        rc = run_case(bin_path, "--case", "thermomech_constrained", "--mode", "3d", "--nu", str(nu), "--alpha", "2e-5", "--dT", "50", "--eig", "0.0")
        constrained_3d.append(rc)
    rc_eig = run_case(bin_path, "--case", "thermomech_constrained", "--mode", "3d", "--nu", "0.3", "--alpha", "0.0", "--dT", "0.0", "--eig", "-0.005")
    rc_bar = run_case(bin_path, "--case", "thermomech_constrained", "--mode", "bar", "--nu", "0.3", "--alpha", "2e-5", "--dT", "50", "--eig", "0.0", "--steps", "4000")
    results["data"]["thermomech_constrained"] = {
        "3d_nu_sweep": constrained_3d,
        "3d_eigenstrain": rc_eig,
        "bar": rc_bar,
    }
    max_3d_err = max(d["rel_err"] for d in constrained_3d)
    record("thermomech_constrained_3d_nu_sweep", max_3d_err < 0.01, f"max rel_err across nu={{0,0.25,0.3,0.35}} = {max_3d_err:.4e}", max_3d_err, "< 1.0e-2")
    record("thermomech_constrained_3d_eigenstrain", rc_eig["rel_err"] < 0.01 and rc_eig["sigma"][0] > 0.0, f"sigma={rc_eig['sigma'][0]:.3e} Pa, expected={rc_eig['expected_sigma']:.3e} Pa, rel_err={rc_eig['rel_err']:.4e}", rc_eig["rel_err"], "< 1.0e-2 & tensile")
    bar_lat_err = abs(rc_bar["eps_lat"] - rc_bar["expected_lat"]) / abs(rc_bar["expected_lat"])
    record("thermomech_constrained_bar", rc_bar["rel_err"] < 0.05 and bar_lat_err < 0.05, f"sigma_xx rel_err={rc_bar['rel_err']:.4e}, eps_lat rel_err={bar_lat_err:.4e}", max(rc_bar["rel_err"], bar_lat_err), "< 5.0e-2")

    # ── 7. Insulated 3-D energy conservation with k(T) & surface correction ───
    r_ec = run_case(bin_path, "--case", "energy_conservation", "--steps", "2000")
    results["data"]["energy_conservation"] = r_ec
    record(
        "energy_conservation_insulated_3d_kt",
        r_ec["max_rel_drift"] < 1e-12 and r_ec["max_overshoot"] < 1e-12 and r_ec["spread_ratio"] < 0.7,
        f"max_rel_drift={r_ec['max_rel_drift']:.3e}, overshoot={r_ec['max_overshoot']:.3e}, spread_ratio={r_ec['spread_ratio']:.3f}",
        r_ec["max_rel_drift"],
        "< 1.0e-12",
    )

    results["wall_s"] = round(time.time() - t0, 2)
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    try:
        generate_plots(results)
    except ImportError:
        print("WARNING: matplotlib not available; skipping plot generation (re-run with --plot-only)", file=sys.stderr)

    n_fail = sum(1 for g in results["gates"].values() if g["status"] != "PASS")
    print(f"\nSummary: {len(results['gates']) - n_fail}/{len(results['gates'])} gates PASSED on {host} ({arch}) in {results['wall_s']}s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
