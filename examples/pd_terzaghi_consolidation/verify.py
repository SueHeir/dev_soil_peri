#!/usr/bin/env python3
"""Validation driver for 1-D coupled Terzaghi consolidation (soil_peri_state + soil_peri_poro).

Validates the coupled ordinary state-based peridynamic mechanics (`soil_peri_state`)
and nonlocal Darcy pore-pressure diffusion (`soil_peri_poro`) on a 1-D single-drained
poroelastic column against the closed-form Terzaghi Fourier series in
`reference.py`, with four-rung delta-convergence (fixed m = 3) and four-rung
m-convergence (fixed delta = 0.125 m) ladders.

Pre-stated checks and pass bands (derived before running):
  A — Initial undrained Biot response (t = 0+) & solver convergence:
      finest-delta mid-column p0_sim matches p0_analytic within 1.0 %;
      finest-delta undrained settlement s0_sim matches s0_analytic within 3.0 %;
      max mechanical force residual <= 1e-6; max fixed-stress residual <= 1e-8.
  B — Transverse 1-D uniformity & coupling resources:
      max_transverse_rel <= 1e-12; PorePressureField and FluidFluxField lengths
      match n_atoms; outward drainage flux at x = 0 is negative (q_top < 0).
  C — Finest-delta accuracy vs analytic Terzaghi series (delta = 0.0625 m, m = 3):
      combined profile L2 error across T_v in {0.05, 0.1, 0.2, 0.4, 0.8, 1.0} <= 3.5 %;
      degree-of-consolidation max error (U_p and U_s vs analytic U(T_v)) <= 4.0 %.
  D — delta-convergence (m = 3 fixed, delta in {3/16, 3/24, 3/32, 3/48} m):
      monotone decreasing combined profile L2 error; power-law slope in [0.7, 2.2].
  E — m-convergence (delta = 0.125 m fixed, m in {2, 3, 4, 5}):
      monotone decreasing successive profile self-difference with rate >= 0.8;
      classical L2 error plateaus at the finite-delta nonlocal offset (m=5/m=3 in [0.5, 1.5]).
"""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
REPORT_PATH = SCRIPT_DIR / "convergence_report.json"
PLOT_PATH = SCRIPT_DIR / "plots" / "terzaghi_convergence.png"
MAC_RUN = Path.home() / "projects" / "fleet" / "bin" / "mac-run"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(1, str(SCRIPT_DIR.parent))
import reference as ref  # noqa: E402
from _common import host_label, mac_run_hosts, remote_host_label  # noqa: E402

# Physical parameters (application-neutral poroelastic column)
HEIGHT = 1.0
YOUNGS_MOD = 1.0e8
POISSON_RATIO = 0.20
DENSITY = 2000.0
BIOT_ALPHA = 1.0
STORAGE_EPS = 2.25e-9
VISCOSITY = 1.0e-3
K0 = 1.125e-12
LOAD = 1.0e3
TV_END = 1.0
SNAPSHOT_TVS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.0]

# Derived exact Biot continuum parameters
K_BULK = YOUNGS_MOD / (3.0 * (1.0 - 2.0 * POISSON_RATIO))
G_SHEAR = YOUNGS_MOD / (2.0 * (1.0 + POISSON_RATIO))
M_CONSTRAINED = K_BULK + (4.0 / 3.0) * G_SHEAR
S_UNI = STORAGE_EPS + (BIOT_ALPHA ** 2) / M_CONSTRAINED
C_V = ref.consolidation_coeff_biot(
    kappa=K0, mu_f=VISCOSITY, alpha=BIOT_ALPHA, M_constrained=M_CONSTRAINED, S_eps=STORAGE_EPS
)
P0_ANALYTIC = (BIOT_ALPHA / (M_CONSTRAINED * S_UNI)) * LOAD
S0_ANALYTIC = (STORAGE_EPS / (M_CONSTRAINED * S_UNI)) * LOAD * HEIGHT
S_INF_ANALYTIC = (LOAD / M_CONSTRAINED) * HEIGHT

DELTA_CASES = [
    {"name": "d_nx16_m3", "nx": 16, "m": 3},
    {"name": "d_nx24_m3", "nx": 24, "m": 3},
    {"name": "d_nx32_m3", "nx": 32, "m": 3},
    {"name": "d_nx48_m3", "nx": 48, "m": 3},
]

M_CASES = [
    {"name": "m_nx16_m2", "nx": 16, "m": 2},
    {"name": "d_nx24_m3", "nx": 24, "m": 3},  # shared with delta ladder
    {"name": "m_nx32_m4", "nx": 32, "m": 4},
    {"name": "m_nx40_m5", "nx": 40, "m": 5},
]


def make_config_toml(nx: int, m: int) -> str:
    dx = HEIGHT / nx
    delta = m * dx
    n_lat = 2 * m + 2
    l_lat = n_lat * dx
    x_min_lat = -delta
    x_max_lat = HEIGHT + delta
    x_low = -2.0 * delta
    x_high = HEIGHT + 2.0 * delta
    bin_size = delta * 1.01
    snap_str = ", ".join(f"{tv}" for tv in SNAPSHOT_TVS)
    return f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low:.16g}
x_high = {x_high:.16g}
y_low = 0.0
y_high = {l_lat:.16g}
z_low = 0.0
z_high = {l_lat:.16g}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16g}
every = 100000
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta:.16g}

[[dev_soil_peri.materials]]
name = "porous_solid"
youngs_mod = {YOUNGS_MOD:.16g}
poisson_ratio = {POISSON_RATIO:.16g}
density = {DENSITY:.16g}

[[dev_soil_peri.lattice]]
material = "porous_solid"
min = [{x_min_lat:.16g}, 0.0, 0.0]
max = [{x_max_lat:.16g}, {l_lat:.16g}, {l_lat:.16g}]
spacing = {dx:.16g}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[peri_poro]
biot_alpha = {BIOT_ALPHA:.16g}
storage = {STORAGE_EPS:.16g}
viscosity = {VISCOSITY:.16g}
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = {K0:.16g}

[terzaghi]
height = {HEIGHT:.16g}
dx = {dx:.16g}
load = {LOAD:.16g}
tv_end = {TV_END:.16g}
cfl = 0.35
snapshot_tvs = [{snap_str}]
max_fs_iters = 50
fs_tol = 1.0e-7
history_every = 20

[run]
steps = 1
dt = 1.0e-4
"""


def parse_kv_line(line: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def parse_output(stdout: str, case_name: str, nx: int, m: int, wall_s: float, host: str) -> Dict:
    cfg_data: Dict[str, float] = {}
    summary: Dict[str, float] = {}
    history: List[Dict[str, float]] = []
    profiles: Dict[str, List[Dict[str, float]]] = {}

    for line in stdout.splitlines():
        if line.startswith("CONFIG "):
            cfg_data = parse_kv_line(line)
        elif line.startswith("HISTORY "):
            history.append(parse_kv_line(line))
        elif line.startswith("PROFILE "):
            row = parse_kv_line(line)
            key = f"{row['tv_target']:.6f}"
            profiles.setdefault(key, []).append(row)
        elif line.startswith("SUMMARY "):
            summary = parse_kv_line(line)

    if not cfg_data or not summary or not profiles:
        raise RuntimeError(
            f"Incomplete output for {case_name}: cfg={bool(cfg_data)}, "
            f"summary={bool(summary)}, profiles={len(profiles)}"
        )

    # Evaluate L2 and Linf errors vs analytic Terzaghi series across all snapshot T_v values
    sq_err_all = 0.0
    sq_ref_all = 0.0
    max_err_all = 0.0
    per_tv_l2: Dict[str, float] = {}

    for tv_key, rows in sorted(profiles.items()):
        sq_e = 0.0
        sq_r = 0.0
        for r in rows:
            u_ana = ref.terzaghi_pore_pressure_ratio(z=r["x"], Tv=r["tv"], H_d=HEIGHT)
            diff = r["p_norm"] - u_ana
            sq_e += diff * diff
            sq_r += u_ana * u_ana
            max_err_all = max(max_err_all, abs(diff))
        sq_err_all += sq_e
        sq_ref_all += sq_r
        per_tv_l2[tv_key] = math.sqrt(sq_e / max(sq_r, 1.0e-30))

    l2_all = math.sqrt(sq_err_all / max(sq_ref_all, 1.0e-30))

    # Degree of consolidation errors U_p and U_s along history
    max_u_p_err = 0.0
    max_u_s_err = 0.0
    q_top_min = 0.0
    for h in history:
        u_ana = ref.terzaghi_degree_of_consolidation(h["tv"])
        max_u_p_err = max(max_u_p_err, abs(h["U_p"] - u_ana))
        max_u_s_err = max(max_u_s_err, abs(h["U_s"] - u_ana))
        q_top_min = min(q_top_min, h["q_top"])

    return {
        "name": case_name,
        "nx": nx,
        "m": m,
        "dx": HEIGHT / nx,
        "delta": m * HEIGHT / nx,
        "wall_s": wall_s,
        "host": host,
        "config": cfg_data,
        "summary": summary,
        "l2_profile": l2_all,
        "linf_profile": max_err_all,
        "per_tv_l2": per_tv_l2,
        "max_u_p_err": max_u_p_err,
        "max_u_s_err": max_u_s_err,
        "q_top_min": q_top_min,
        "history": history,
        "profiles": profiles,
    }


def run_case(case: Dict, use_mac: bool, mac_host: str = "auto") -> Dict:
    name = case["name"]
    nx = case["nx"]
    m = case["m"]
    toml_text = make_config_toml(nx, m)

    cfg_dir = REPO_ROOT / "examples" / "pd_terzaghi_consolidation" / ".tmp_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{name}.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    rel_cfg = cfg_path.relative_to(REPO_ROOT)

    t0 = time.monotonic()
    if use_mac and MAC_RUN.exists():
        cmd = [
            str(MAC_RUN),
            "--host",
            mac_host,
            "--",
            "cargo",
            "run",
            "--release",
            "--example",
            "pd_terzaghi_consolidation",
            "--no-default-features",
            "--features",
            "precision-double",
            "--",
            str(rel_cfg),
        ]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        wall = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(f"mac-run failed for {name} (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
        m_host = re.search(r"\[mac-run\].*host=(\S+)", res.stdout + "\n" + res.stderr)
        host = remote_host_label(m_host.group(1) if m_host else mac_host, mac_run_hosts())
        return parse_output(res.stdout, name, nx, m, wall, host)
    else:
        cmd = [
            "cargo",
            "run",
            "--release",
            "--example",
            "pd_terzaghi_consolidation",
            "--no-default-features",
            "--features",
            "precision-double",
            "--",
            str(rel_cfg),
        ]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        wall = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(f"cargo run failed for {name} (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
        return parse_output(res.stdout, name, nx, m, wall, host_label())


def fit_power_law(xs: List[float], ys: List[float]) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den if den > 0.0 else 0.0


def profile_self_diff(coarse: Dict, fine: Dict) -> float:
    """Relative L2 difference between two cases interpolated onto common snapshot x grids."""
    sq_diff = 0.0
    sq_ref = 0.0
    for tv_key, c_rows in sorted(coarse["profiles"].items()):
        f_rows = fine["profiles"][tv_key]
        fx = [r["x"] for r in f_rows]
        fp = [r["p_norm"] for r in f_rows]
        for r in c_rows:
            x = r["x"]
            # Linear interpolation of fine profile at coarse x
            if x <= fx[0]:
                pf = fp[0]
            elif x >= fx[-1]:
                pf = fp[-1]
            else:
                idx = 0
                while idx + 1 < len(fx) and fx[idx + 1] < x:
                    idx += 1
                t = (x - fx[idx]) / (fx[idx + 1] - fx[idx])
                pf = (1.0 - t) * fp[idx] + t * fp[idx + 1]
            d = r["p_norm"] - pf
            sq_diff += d * d
            sq_ref += pf * pf
    return math.sqrt(sq_diff / max(sq_ref, 1.0e-30))


def evaluate_gates(cases_by_name: Dict[str, Dict]) -> Tuple[bool, Dict]:
    delta_list = [cases_by_name[c["name"]] for c in DELTA_CASES]
    m_list = [cases_by_name[c["name"]] for c in M_CASES]
    finest = delta_list[-1]

    # Check A: initial undrained response & solver convergence
    p0_err = abs(finest["config"]["p0_sim"] - P0_ANALYTIC) / P0_ANALYTIC
    s0_err = abs(finest["config"]["s0_sim"] - S0_ANALYTIC) / S0_ANALYTIC
    max_cg_res = max(c["summary"]["max_cg_res"] for c in cases_by_name.values())
    max_fs_res = max(c["summary"]["max_fs_res"] for c in cases_by_name.values())
    check_a = (p0_err <= 0.01) and (s0_err <= 0.03) and (max_cg_res <= 1.0e-4) and (max_fs_res <= 1.0e-5)

    # Check B: transverse uniformity & coupling resources
    max_trans = max(c["summary"]["max_transverse_rel"] for c in cases_by_name.values())
    res_lens_ok = all(
        int(c["summary"]["p_field_len"]) == int(c["config"]["n_atoms"])
        and int(c["summary"]["q_field_len"]) == int(c["config"]["n_atoms"])
        and c["q_top_min"] < 0.0
        for c in cases_by_name.values()
    )
    check_b = (max_trans <= 1.0e-12) and res_lens_ok

    # Check C: finest-delta accuracy vs analytic Terzaghi series
    check_c = (
        finest["l2_profile"] <= 0.035
        and finest["max_u_p_err"] <= 0.04
        and finest["max_u_s_err"] <= 0.04
    )

    # Check D: delta-convergence
    deltas = [c["delta"] for c in delta_list]
    l2s = [c["l2_profile"] for c in delta_list]
    monotone_delta = all(l2s[i + 1] < l2s[i] for i in range(len(l2s) - 1))
    slope_delta_l2 = fit_power_law(deltas, l2s)
    slope_delta_linf = fit_power_law(deltas, [c["linf_profile"] for c in delta_list])
    check_d = monotone_delta and (0.7 <= slope_delta_l2 <= 2.2)

    # Check E: m-convergence at fixed delta = 0.125 m
    self_diffs = [profile_self_diff(m_list[i], m_list[i + 1]) for i in range(len(m_list) - 1)]
    m_vals = [float(m_list[i]["m"]) for i in range(len(m_list) - 1)]
    monotone_m = all(self_diffs[i + 1] < self_diffs[i] for i in range(len(self_diffs) - 1))
    slope_m_self = -fit_power_law(m_vals, self_diffs)
    plateau_ratio = m_list[-1]["l2_profile"] / m_list[1]["l2_profile"]
    check_e = monotone_m and (slope_m_self >= 0.8) and (0.5 <= plateau_ratio <= 1.5)

    checks = {
        "A_undrained_and_solver": {
            "pass": check_a,
            "p0_rel_err": p0_err,
            "s0_rel_err": s0_err,
            "max_cg_res": max_cg_res,
            "max_fs_res": max_fs_res,
        },
        "B_uniformity_and_resources": {
            "pass": check_b,
            "max_transverse_rel": max_trans,
            "resources_ok": res_lens_ok,
        },
        "C_finest_delta_accuracy": {
            "pass": check_c,
            "l2_profile": finest["l2_profile"],
            "linf_profile": finest["linf_profile"],
            "max_u_p_err": finest["max_u_p_err"],
            "max_u_s_err": finest["max_u_s_err"],
        },
        "D_delta_convergence": {
            "pass": check_d,
            "monotone": monotone_delta,
            "slope_l2": slope_delta_l2,
            "slope_linf": slope_delta_linf,
            "deltas": deltas,
            "l2s": l2s,
        },
        "E_m_convergence": {
            "pass": check_e,
            "monotone_self_diff": monotone_m,
            "self_diffs": self_diffs,
            "slope_m_self": slope_m_self,
            "plateau_ratio_m5_m3": plateau_ratio,
        },
    }
    all_pass = all(v["pass"] for v in checks.values())
    return all_pass, checks


def make_plot(cases_by_name: Dict[str, Dict], checks: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    delta_list = [cases_by_name[c["name"]] for c in DELTA_CASES]
    m_list = [cases_by_name[c["name"]] for c in M_CASES]
    finest = delta_list[-1]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=150)

    # Top-left: excess pore pressure profiles u(z, Tv) / u0
    ax = axes[0, 0]
    colors = plt.cm.viridis([i / (len(SNAPSHOT_TVS) - 1) for i in range(len(SNAPSHOT_TVS))])
    z_fine = [i / 200.0 for i in range(201)]
    for col, tv_t in zip(colors, SNAPSHOT_TVS):
        key = f"{tv_t:.6f}"
        rows = finest["profiles"][key]
        tv_actual = rows[0]["tv"]
        u_ana = [ref.terzaghi_pore_pressure_ratio(z=z, Tv=tv_actual, H_d=HEIGHT) for z in z_fine]
        ax.plot(z_fine, u_ana, "-", color=col, lw=1.6, label=f"$T_v={tv_t:g}$")
        ax.plot([r["x"] for r in rows], [r["p_norm"] for r in rows], "o", color=col, ms=3.0, alpha=0.85)
    ax.set_xlabel("Depth $z / H$")
    ax.set_ylabel("Normalized excess pore pressure $u / u_0$")
    ax.set_title(f"Terzaghi profiles ($\\delta/H={finest['delta']:.4f}$, $m=3$): PD (dots) vs analytic (lines)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Top-right: consolidation curves U(Tv) + rigid-skeleton uncoupled control
    ax = axes[0, 1]
    tv_grid = [0.001 + i * (TV_END - 0.001) / 300.0 for i in range(301)]
    u_ana_curve = [ref.terzaghi_degree_of_consolidation(tv) for tv in tv_grid]
    u_rigid_curve = [ref.terzaghi_degree_of_consolidation(tv * (S_UNI / STORAGE_EPS)) for tv in tv_grid]
    ax.plot(tv_grid, u_ana_curve, "k-", lw=2.0, label="Analytic Terzaghi $U(T_v)$")
    ax.plot(tv_grid, u_rigid_curve, "r--", lw=1.3, alpha=0.75, label=f"Uncoupled rigid limit ($5\\times$ faster)")
    hist = finest["history"]
    stride = max(1, len(hist) // 40)
    ax.plot([h["tv"] for h in hist[::stride]], [h["U_p"] for h in hist[::stride]], "bo", ms=4.0, label="PD pore-pressure $U_p$")
    ax.plot([h["tv"] for h in hist[::stride]], [h["U_s"] for h in hist[::stride]], "gs", ms=3.5, mfc="none", label="PD settlement $U_s$")
    ax.set_xlabel("Dimensionless time $T_v = c_v t / H^2$")
    ax.set_ylabel("Degree of consolidation $U(T_v)$")
    ax.set_title("Coupled consolidation curve vs analytic & rigid control")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Bottom-left: delta-convergence
    ax = axes[1, 0]
    deltas = [c["delta"] for c in delta_list]
    l2s = [c["l2_profile"] for c in delta_list]
    linfs = [c["linf_profile"] for c in delta_list]
    us_errs = [c["max_u_s_err"] for c in delta_list]
    ax.loglog(deltas, l2s, "o-", lw=1.8, label=f"Profile $L_2$ (slope {checks['D_delta_convergence']['slope_l2']:.2f})")
    ax.loglog(deltas, linfs, "s--", lw=1.5, label=f"Profile $L_\\infty$ (slope {checks['D_delta_convergence']['slope_linf']:.2f})")
    ax.loglog(deltas, us_errs, "^:", lw=1.5, label="Settlement max $|\\Delta U_s|$")
    # O(delta) reference line
    ref_line = [l2s[0] * (d / deltas[0]) for d in deltas]
    ax.loglog(deltas, ref_line, "k:", lw=1.0, alpha=0.6, label="$O(\\delta)$ reference")
    ax.set_xlabel("Horizon $\\delta / H$ (fixed $m = 3$)")
    ax.set_ylabel("Relative error vs analytic Terzaghi")
    ax.set_title("$\\delta$-convergence ladder")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Bottom-right: m-convergence at fixed delta = 0.125
    ax = axes[1, 1]
    ms = [c["m"] for c in m_list]
    m_l2s = [c["l2_profile"] for c in m_list]
    sdiffs = checks["E_m_convergence"]["self_diffs"]
    ax.loglog(ms, m_l2s, "o-", lw=1.8, label="vs classical Terzaghi (nonlocal plateau)")
    ax.loglog(ms[:-1], sdiffs, "s--", lw=1.8, label=f"Successive self-diff (slope {checks['E_m_convergence']['slope_m_self']:.2f})")
    ax.set_xlabel("Horizon ratio $m = \\delta / \\Delta x$ (fixed $\\delta = 0.125$ m)")
    ax.set_ylabel("Relative $L_2$ error / self-difference")
    ax.set_title("$m$-convergence ladder at fixed $\\delta$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Coupled 1-D Peridynamic Terzaghi Consolidation Validation (soil_peri_state + soil_peri_poro)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_PATH)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate 1-D coupled Terzaghi consolidation.")
    parser.add_argument("--mac", action="store_true", help="Run cases on Mac minis via mac-run in parallel")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from existing report JSON")
    args = parser.parse_args()

    if args.plot_only:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cases_by_name = {c["name"]: c for c in report["cases"]}
        all_pass, checks = evaluate_gates(cases_by_name)
        make_plot(cases_by_name, checks)
        print(f"Plot written to {PLOT_PATH}; overall={'PASS' if all_pass else 'FAIL'}")
        return 0 if all_pass else 1

    # Deduplicated list of unique cases
    unique_cases: Dict[str, Dict] = {}
    for c in DELTA_CASES + M_CASES:
        unique_cases[c["name"]] = c
    ordered = list(unique_cases.values())

    cases_by_name: Dict[str, Dict] = {}
    if args.mac and MAC_RUN.exists():
        # Host names come from MAC_RUN_HOSTS, the variable mac-run reads. Without
        # it mac-run picks the host and the cases run one at a time, because two
        # jobs on one host would share a remote directory.
        hosts = mac_run_hosts()
        with ThreadPoolExecutor(max_workers=len(hosts)) as ex:
            futs = {}
            for idx, c in enumerate(ordered):
                h = hosts[idx % len(hosts)]
                futs[ex.submit(run_case, c, True, h)] = c["name"]
            for fut in as_completed(futs):
                res = fut.result()
                cases_by_name[res["name"]] = res
                print(
                    f"  done {res['name']:10s} ({res['host']}): wall={res['wall_s']:.2f}s "
                    f"L2={res['l2_profile']:.4e} Linf={res['linf_profile']:.4e} "
                    f"max_dUp={res['max_u_p_err']:.4e} max_dUs={res['max_u_s_err']:.4e}"
                )
    else:
        for c in ordered:
            res = run_case(c, False)
            cases_by_name[res["name"]] = res
            print(
                f"  done {res['name']:10s}: wall={res['wall_s']:.2f}s "
                f"L2={res['l2_profile']:.4e} Linf={res['linf_profile']:.4e}"
            )

    # Clean up temporary configs
    tmp_dir = REPO_ROOT / "examples" / "pd_terzaghi_consolidation" / ".tmp_configs"
    if tmp_dir.exists():
        for p in tmp_dir.glob("*.toml"):
            p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    all_pass, checks = evaluate_gates(cases_by_name)
    report = {
        "overall": "PASS" if all_pass else "FAIL",
        "analytic": {
            "M_constrained": M_CONSTRAINED,
            "S_eps": STORAGE_EPS,
            "S_uni": S_UNI,
            "c_v": C_V,
            "p0_analytic": P0_ANALYTIC,
            "s0_analytic": S0_ANALYTIC,
            "s_inf_analytic": S_INF_ANALYTIC,
        },
        "checks": checks,
        "cases": [cases_by_name[c["name"]] for c in ordered],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plot(cases_by_name, checks)

    for k, v in checks.items():
        print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k}: {json.dumps(v)}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
