#!/usr/bin/env python3
"""Validation driver for 2-D plane-strain Mandel consolidation (soil_peri_state + soil_peri_poro).

Validates coupled ordinary state-based peridynamics (`soil_peri_state`) and nonlocal
Darcy pore-pressure diffusion (`soil_peri_poro`) on Mandel's plane-strain poroelastic
slab against the closed-form Mandel/Cheng-Detournay/Abousleiman series in
`reference.py`, across a three-rung delta-refinement ladder (m = 3 fixed).

Pre-stated checks and pass bands (derived before running):
  A — Initial undrained Biot response (t = 0+) & solver convergence:
      finest-delta p0_sim matches p0_analytic within 1.5 %;
      finest-delta uz0_sim matches uz0_analytic within 3.0 %;
      max_load_err <= 1e-4; max_fs_res <= 1e-5; coupling resources populated.
  B — Mandel-Cryer non-monotonic pore-pressure overshoot:
      center pore pressure rises strictly above initial undrained pressure
      (peak_center_ratio > 1.05 on every rung) and matches the analytic peak
      ratio (1.1292) within 1.5 % on the finest rung.
  C — Finest-delta accuracy vs analytic Mandel series (delta/a = 0.09375, m = 3):
      combined pore-pressure profile L2 error across tau in {0.02, 0.05, 0.1,
      0.2, 0.4, 0.6} <= 4.5 %; top-platen vertical displacement u_z(b, tau)
      relative L2 error <= 3.5 %.
  D — Monotone delta-convergence (m = 3 fixed, delta/a in {3/16, 3/24, 3/32}):
      monotone decreasing combined profile L2 error and u_z L2 error across the
      three-rung refinement ladder.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
REPORT_PATH = SCRIPT_DIR / "convergence_report.json"
PLOT_PATH = SCRIPT_DIR / "plots" / "mandel_validation.png"
MAC_RUN = Path.home() / "projects" / "fleet" / "bin" / "mac-run"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(1, str(SCRIPT_DIR.parent))
import reference as ref  # noqa: E402
from _common import host_label, mac_run_hosts, remote_host_label  # noqa: E402

# Physical parameters (application-neutral plane-strain poroelastic slab)
HALF_WIDTH = 1.0
HALF_HEIGHT = 1.0
YOUNGS_MOD = 1.0e8
POISSON_RATIO = 0.0
DENSITY = 2000.0
BIOT_ALPHA = 1.0
STORAGE_EPS = 3.0e-9
VISCOSITY = 1.0e-3
K0 = 1.3e-12
HALF_LOAD = 1.0e3
TAU_END = 0.6
SNAPSHOT_TAUS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.6]

G_SHEAR = YOUNGS_MOD / (2.0 * (1.0 + POISSON_RATIO))
K_BULK = YOUNGS_MOD / (3.0 * (1.0 - 2.0 * POISSON_RATIO))
M_C = K_BULK + (4.0 / 3.0) * G_SHEAR
S_UNI = STORAGE_EPS + (BIOT_ALPHA ** 2) / M_C
K_U = K_BULK + (BIOT_ALPHA ** 2) / STORAGE_EPS
SKEMPTON_B = (K_U - K_BULK) / (BIOT_ALPHA * K_U)
NU_U = (3.0 * K_U - 2.0 * G_SHEAR) / (2.0 * (3.0 * K_U + G_SHEAR))
C_DIFF = (K0 / VISCOSITY) / S_UNI
P0_ANALYTIC = ref.undrained_pressure(HALF_LOAD, SKEMPTON_B, NU_U, HALF_WIDTH)
UZ0_ANALYTIC = ref.vertical_displacement(
    0.0, HALF_LOAD, G_SHEAR, POISSON_RATIO, NU_U, C_DIFF, HALF_WIDTH, HALF_HEIGHT, SKEMPTON_B
)
UZ_INF_ANALYTIC = -HALF_LOAD * (1.0 - POISSON_RATIO) * HALF_HEIGHT / (2.0 * G_SHEAR * HALF_WIDTH)

# Compute exact analytic Mandel-Cryer peak once
_ROOTS = ref.mandel_roots(80, POISSON_RATIO, NU_U)
ANALYTIC_PEAK_RATIO = 0.0
ANALYTIC_PEAK_TAU = 0.0
for _k in range(1, 300):
    _tau = 0.001 * _k
    _r = (
        ref.pore_pressure(
            0.0, _tau * HALF_WIDTH * HALF_WIDTH / C_DIFF, HALF_LOAD, G_SHEAR,
            POISSON_RATIO, NU_U, SKEMPTON_B, C_DIFF, HALF_WIDTH, roots=_ROOTS,
        )
        / P0_ANALYTIC
    )
    if _r > ANALYTIC_PEAK_RATIO:
        ANALYTIC_PEAK_RATIO = _r
        ANALYTIC_PEAK_TAU = _tau

CASES = [
    {"name": "mandel_n16_m3", "nx_half": 16, "m": 3},
    {"name": "mandel_n24_m3", "nx_half": 24, "m": 3},
    {"name": "mandel_n32_m3", "nx_half": 32, "m": 3},
]


def make_config_toml(nx_half: int, m: int) -> str:
    dx = HALF_WIDTH / nx_half
    delta = m * dx
    n_lat = 2 * m + 2
    l_lat = n_lat * dx
    x_min_lat = -(HALF_WIDTH + delta)
    x_max_lat = HALF_WIDTH + delta
    x_low = -(HALF_WIDTH + 2.0 * delta)
    x_high = HALF_WIDTH + 2.0 * delta
    bin_size = delta * 1.01
    snap_str = ", ".join(f"{tau}" for tau in SNAPSHOT_TAUS)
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

[mandel]
half_width = {HALF_WIDTH:.16g}
half_height = {HALF_HEIGHT:.16g}
dx = {dx:.16g}
half_load = {HALF_LOAD:.16g}
tau_end = {TAU_END:.16g}
cfl = 0.35
snapshot_taus = [{snap_str}]
max_fs_iters = 120
fs_tol = 1.0e-7
history_every = 10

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


def parse_output(stdout: str, case_name: str, nx_half: int, m: int, wall_s: float, host: str) -> Dict:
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
            key = f"{row['tau_target']:.6f}"
            profiles.setdefault(key, []).append(row)
        elif line.startswith("SUMMARY "):
            summary = parse_kv_line(line)

    if not cfg_data or not summary or not profiles:
        raise RuntimeError(f"Incomplete output for {case_name}")

    sq_err_all = 0.0
    sq_ref_all = 0.0
    for tau_key, rows in sorted(profiles.items()):
        t_val = rows[0]["tau"] * HALF_WIDTH * HALF_WIDTH / C_DIFF
        for r in rows:
            p_ana = (
                ref.pore_pressure(
                    r["x"], t_val, HALF_LOAD, G_SHEAR, POISSON_RATIO, NU_U,
                    SKEMPTON_B, C_DIFF, HALF_WIDTH, roots=_ROOTS,
                )
                / P0_ANALYTIC
            )
            diff = r["p_norm"] - p_ana
            sq_err_all += diff * diff
            sq_ref_all += p_ana * p_ana
    l2_profile = math.sqrt(sq_err_all / max(sq_ref_all, 1.0e-30))

    sq_uz_e = 0.0
    sq_uz_r = 0.0
    for h in history:
        t_val = h["tau"] * HALF_WIDTH * HALF_WIDTH / C_DIFF
        uz_ana = ref.vertical_displacement(
            t_val, HALF_LOAD, G_SHEAR, POISSON_RATIO, NU_U, C_DIFF,
            HALF_WIDTH, HALF_HEIGHT, SKEMPTON_B, roots=_ROOTS,
        )
        d = h["uz"] - uz_ana
        sq_uz_e += d * d
        sq_uz_r += uz_ana * uz_ana
    l2_uz = math.sqrt(sq_uz_e / max(sq_uz_r, 1.0e-30))

    return {
        "name": case_name,
        "nx_half": nx_half,
        "m": m,
        "dx": HALF_WIDTH / nx_half,
        "delta": m * HALF_WIDTH / nx_half,
        "wall_s": wall_s,
        "host": host,
        "config": cfg_data,
        "summary": summary,
        "l2_profile": l2_profile,
        "l2_uz": l2_uz,
        "history": history,
        "profiles": profiles,
    }


def run_case(case: Dict, use_mac: bool, mac_host: str = "auto") -> Dict:
    name = case["name"]
    nx_half = case["nx_half"]
    m = case["m"]
    cfg_dir = REPO_ROOT / "examples" / "pd_poroelastic_mandel" / ".tmp_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{name}.toml"
    cfg_path.write_text(make_config_toml(nx_half, m), encoding="utf-8")
    rel_cfg = cfg_path.relative_to(REPO_ROOT)

    t0 = time.monotonic()
    if use_mac and MAC_RUN.exists():
        cmd = [
            str(MAC_RUN), "--host", mac_host, "--",
            "cargo", "run", "--release", "--example", "pd_poroelastic_mandel",
            "--no-default-features", "--features", "precision-double",
            "--", str(rel_cfg),
        ]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        wall = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(f"mac-run failed for {name}:\n{res.stdout}\n{res.stderr}")
        m_host = re.search(r"\[mac-run\].*host=(\S+)", res.stdout + "\n" + res.stderr)
        host = remote_host_label(m_host.group(1) if m_host else mac_host, mac_run_hosts())
        return parse_output(res.stdout, name, nx_half, m, wall, host)
    else:
        cmd = [
            "cargo", "run", "--release", "--example", "pd_poroelastic_mandel",
            "--no-default-features", "--features", "precision-double",
            "--", str(rel_cfg),
        ]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        wall = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(f"cargo run failed for {name}:\n{res.stdout}\n{res.stderr}")
        return parse_output(res.stdout, name, nx_half, m, wall, host_label())


def fit_power_law(xs: List[float], ys: List[float]) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den if den > 0.0 else 0.0


def evaluate_gates(cases: List[Dict]) -> Tuple[bool, Dict]:
    finest = cases[-1]
    p0_err = abs(finest["config"]["p0_sim"] - P0_ANALYTIC) / P0_ANALYTIC
    uz0_err = abs(finest["config"]["uz0_sim"] - UZ0_ANALYTIC) / abs(UZ0_ANALYTIC)
    max_load_err = max(c["summary"]["max_load_err"] for c in cases)
    max_fs_res = max(c["summary"]["max_fs_res"] for c in cases)
    res_ok = all(
        int(c["summary"]["p_field_len"]) == int(c["config"]["n_atoms"])
        and int(c["summary"]["q_field_len"]) == int(c["config"]["n_atoms"])
        for c in cases
    )
    check_a = (p0_err <= 0.015) and (uz0_err <= 0.03) and (max_load_err <= 1.0e-4) and (max_fs_res <= 1.0e-5) and res_ok

    all_overshoot = all(c["summary"]["peak_center_ratio"] > 1.05 for c in cases)
    peak_err = abs(finest["summary"]["peak_center_ratio"] - ANALYTIC_PEAK_RATIO) / ANALYTIC_PEAK_RATIO
    check_b = all_overshoot and (peak_err <= 0.015)

    check_c = (finest["l2_profile"] <= 0.045) and (finest["l2_uz"] <= 0.035)

    l2_ps = [c["l2_profile"] for c in cases]
    l2_uzs = [c["l2_uz"] for c in cases]
    deltas = [c["delta"] for c in cases]
    monotone_p = all(l2_ps[i + 1] < l2_ps[i] for i in range(len(l2_ps) - 1))
    monotone_uz = all(l2_uzs[i + 1] < l2_uzs[i] for i in range(len(l2_uzs) - 1))
    slope_p = fit_power_law(deltas, l2_ps)
    slope_uz = fit_power_law(deltas, l2_uzs)
    check_d = monotone_p and monotone_uz

    checks = {
        "A_undrained_and_solver": {
            "pass": check_a,
            "p0_rel_err": p0_err,
            "uz0_rel_err": uz0_err,
            "max_load_err": max_load_err,
            "max_fs_res": max_fs_res,
            "resources_ok": res_ok,
        },
        "B_mandel_cryer_overshoot": {
            "pass": check_b,
            "analytic_peak_ratio": ANALYTIC_PEAK_RATIO,
            "finest_peak_ratio": finest["summary"]["peak_center_ratio"],
            "peak_rel_err": peak_err,
            "finest_peak_tau": finest["summary"]["peak_tau"],
        },
        "C_finest_delta_accuracy": {
            "pass": check_c,
            "l2_profile": finest["l2_profile"],
            "l2_uz": finest["l2_uz"],
        },
        "D_delta_convergence": {
            "pass": check_d,
            "monotone_p": monotone_p,
            "monotone_uz": monotone_uz,
            "slope_p": slope_p,
            "slope_uz": slope_uz,
            "deltas": deltas,
            "l2_ps": l2_ps,
            "l2_uzs": l2_uzs,
        },
    }
    return all(v["pass"] for v in checks.values()), checks


def make_plot(cases: List[Dict], checks: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    finest = cases[-1]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=150)

    # Panel 1: Mandel-Cryer center pore pressure history p(0, tau) / p0
    ax = axes[0]
    taus_fine = [0.001 + i * (TAU_END - 0.001) / 300.0 for i in range(301)]
    p_ana_c = [
        ref.pore_pressure(
            0.0, tau * HALF_WIDTH * HALF_WIDTH / C_DIFF, HALF_LOAD, G_SHEAR,
            POISSON_RATIO, NU_U, SKEMPTON_B, C_DIFF, HALF_WIDTH, roots=_ROOTS,
        ) / P0_ANALYTIC
        for tau in taus_fine
    ]
    ax.plot(taus_fine, p_ana_c, "k-", lw=2.0, label=f"Analytic (peak {ANALYTIC_PEAK_RATIO:.4f})")
    ax.axhline(1.0, color="gray", ls=":", lw=1.0, label="Initial undrained $p_0$")
    for c, ls in zip(cases, [":", "--", "-"]):
        hist = c["history"]
        ax.plot(
            [h["tau"] for h in hist],
            [h["p_center_norm"] for h in hist],
            ls, lw=1.6,
            label=f"PD $\\delta/a={c['delta']:.4f}$ (peak {c['summary']['peak_center_ratio']:.4f})",
        )
    ax.set_xlabel("Dimensionless time $\\tau = c t / a^2$")
    ax.set_ylabel("Center pressure $p(0, \\tau) / p_0$")
    ax.set_title("Mandel–Cryer pore-pressure overshoot")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Spatial profiles p(x, tau) / p0 on finest rung
    ax = axes[1]
    colors = plt.cm.viridis([i / (len(SNAPSHOT_TAUS) - 1) for i in range(len(SNAPSHOT_TAUS))])
    xs_fine = [-HALF_WIDTH + 2.0 * HALF_WIDTH * i / 200.0 for i in range(201)]
    for col, tau_t in zip(colors, SNAPSHOT_TAUS):
        key = f"{tau_t:.6f}"
        rows = finest["profiles"][key]
        t_val = rows[0]["tau"] * HALF_WIDTH * HALF_WIDTH / C_DIFF
        p_ana = [
            ref.pore_pressure(
                x, t_val, HALF_LOAD, G_SHEAR, POISSON_RATIO, NU_U,
                SKEMPTON_B, C_DIFF, HALF_WIDTH, roots=_ROOTS,
            ) / P0_ANALYTIC
            for x in xs_fine
        ]
        ax.plot(xs_fine, p_ana, "-", color=col, lw=1.5, label=f"$\\tau={tau_t:g}$")
        ax.plot([r["x"] for r in rows], [r["p_norm"] for r in rows], "o", color=col, ms=2.6, alpha=0.85)
    ax.set_xlabel("Horizontal position $x / a$")
    ax.set_ylabel("Normalized pore pressure $p / p_0$")
    ax.set_title(f"Spatial profiles ($\\delta/a={finest['delta']:.4f}$, $m=3$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # Panel 3: Top-platen settlement u_z(b, tau)
    ax = axes[2]
    uz_ana_curve = [
        ref.vertical_displacement(
            tau * HALF_WIDTH * HALF_WIDTH / C_DIFF, HALF_LOAD, G_SHEAR,
            POISSON_RATIO, NU_U, C_DIFF, HALF_WIDTH, HALF_HEIGHT, SKEMPTON_B, roots=_ROOTS,
        ) * 1.0e6
        for tau in taus_fine
    ]
    ax.plot(taus_fine, uz_ana_curve, "k-", lw=2.0, label="Analytic $u_z(b, \\tau)$")
    hist = finest["history"]
    stride = max(1, len(hist) // 35)
    ax.plot(
        [h["tau"] for h in hist[::stride]],
        [h["uz"] * 1.0e6 for h in hist[::stride]],
        "bo", ms=3.5, label=f"PD $\\delta/a={finest['delta']:.4f}$ ($L_2={100*finest['l2_uz']:.2f}\\%$)",
    )
    ax.axhline(UZ0_ANALYTIC * 1e6, color="gray", ls=":", lw=1.0, label="Undrained $u_z(0^+)$")
    ax.axhline(UZ_INF_ANALYTIC * 1e6, color="gray", ls="--", lw=1.0, label="Drained $u_z(\\infty)$")
    ax.set_xlabel("Dimensionless time $\\tau = c t / a^2$")
    ax.set_ylabel("Platen displacement $u_z(b, \\tau)$ [$\\mu$m]")
    ax.set_title("Rigid-platen settlement history")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle("Coupled 2-D Plane-Strain Peridynamic Mandel Consolidation (soil_peri_state + soil_peri_poro)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_PATH)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate 2-D Mandel poroelastic consolidation.")
    parser.add_argument("--mac", action="store_true", help="Run cases on Mac minis via mac-run in parallel")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from existing report JSON")
    args = parser.parse_args()

    if args.plot_only:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        all_pass, checks = evaluate_gates(report["cases"])
        make_plot(report["cases"], checks)
        print(f"Plot written to {PLOT_PATH}; overall={'PASS' if all_pass else 'FAIL'}")
        return 0 if all_pass else 1

    cases_by_name: Dict[str, Dict] = {}
    if args.mac and MAC_RUN.exists():
        # Host names come from MAC_RUN_HOSTS, the variable mac-run reads. Without
        # it mac-run picks the host and the cases run one at a time, because two
        # jobs on one host would share a remote directory.
        hosts = mac_run_hosts()
        with ThreadPoolExecutor(max_workers=len(hosts)) as ex:
            futs = {}
            for idx, c in enumerate(CASES):
                futs[ex.submit(run_case, c, True, hosts[idx % len(hosts)])] = c["name"]
            for fut in as_completed(futs):
                res = fut.result()
                cases_by_name[res["name"]] = res
                print(
                    f"  done {res['name']:14s} ({res['host']}): wall={res['wall_s']:.2f}s "
                    f"peak={res['summary']['peak_center_ratio']:.4f} L2_p={res['l2_profile']:.4e} "
                    f"L2_uz={res['l2_uz']:.4e}"
                )
    else:
        for c in CASES:
            res = run_case(c, False)
            cases_by_name[res["name"]] = res

    tmp_dir = REPO_ROOT / "examples" / "pd_poroelastic_mandel" / ".tmp_configs"
    if tmp_dir.exists():
        for p in tmp_dir.glob("*.toml"):
            p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    ordered = [cases_by_name[c["name"]] for c in CASES]
    all_pass, checks = evaluate_gates(ordered)
    report = {
        "overall": "PASS" if all_pass else "FAIL",
        "analytic": {
            "G": G_SHEAR,
            "nu": POISSON_RATIO,
            "nu_u": NU_U,
            "B": SKEMPTON_B,
            "c": C_DIFF,
            "p0_analytic": P0_ANALYTIC,
            "uz0_analytic": UZ0_ANALYTIC,
            "uz_inf_analytic": UZ_INF_ANALYTIC,
            "peak_ratio": ANALYTIC_PEAK_RATIO,
            "peak_tau": ANALYTIC_PEAK_TAU,
        },
        "checks": checks,
        "cases": ordered,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plot(ordered, checks)

    for k, v in checks.items():
        print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k}: {json.dumps(v)}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
