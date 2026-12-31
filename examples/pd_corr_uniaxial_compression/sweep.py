#!/usr/bin/env python3
"""Validation sweep for stabilised correspondence peridynamics (soil_peri_corr).

Gates covered (all pass bands derived and stated before running):
  A — Relaxation & equilibrium at 50% uniaxial compression (all rungs):
      resid_rel <= 1.0e-2, r_bal <= 2.0e-2, valid == nlocal (no inverted cells).
  B — 50% unconfined uniaxial compression accuracy vs closed-form Bonet & Wood
      compressible neo-Hookean solution at finest delta (1.8 mm, m = 3):
      |lam2_meas - lam2_exact| <= 1.0e-2,
      |sig11_int - sig11_exact| / |sig11_exact| <= 3.0e-2,
      |p11_collar - p11_exact| / |p11_exact| <= 5.0e-2,
      l2_rel <= 3.0e-2,
      and nonlinear departure from linear elasticity >= 15%.
  C — delta-convergence at 50% compression (m = 3 fixed, delta = 3.6, 2.4, 1.8 mm):
      monotone decrease of displacement L2 error (and/or collar PK1 error) with
      observed convergence rate reported.
  D — m-convergence at 50% compression (delta = 2.4 mm fixed, m = 2, 3, 4):
      monotone self-convergence of mid-span axial profile (self_rate >= 0.8) and
      bounded analytic error plateau (within 2x of m = 3).
  E — Random-perturbation zero-energy-mode test (3-D periodic 12x12x12 lattice):
      g = 0.0 (unstabilised) exhibits growth (u_growth >= 5.0, z_growth >= 5.0);
      g = 0.1 (stabilised) stays bounded (u_rms_max / u_rms_init <= 3.0,
      z_rms_max / z_rms_init <= 3.0, final u_rms ratio g=0.1 / g=0.0 <= 0.25,
      com_vel_max <= 1e-10 m/s, all_finite = True).
  F — Rigid-rotation objectivity (pure 53 deg rotation + superposed 53 deg
      rotation on 50% uniaxial compression with non-affine perturbation):
      pure_sig_rel <= 1e-12, pure_w_rel <= 1e-12, pure_f_max <= 1e-11,
      rot_err_{F,P,sig,W} <= 1e-11, rot_err_force <= 1e-10.
  G — Small-strain comparison with ordinary state-based LPS (soil_peri_state) on the
      free-standing bar at eps = -1e-4 (dx = 0.8 mm, delta = 2.4 mm, m = 3):
      both relax (resid_rel <= 1e-2), recover nu within 0.02 of 0.30, and agree
      with each other in nu_meas within 0.02.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from _common import host_label  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
OUT_DIR = HERE / "out"
PLOTS_DIR = HERE / "plots"
REPORT_PATH = HERE / "compression_report.json"

# Material parameters (application-neutral generic elastomer/solid).
E_YOUNGS = 1.0e9      # Pa
NU_POISSON = 0.30     # dimensionless
RHO_DENSITY = 1200.0  # kg/m^3

# Bar geometry [m]: L = 24 mm, H = W = 12 mm.
BAR_L = 0.024
BAR_H = 0.012
BAR_W = 0.012
LAMBDA_TARGET = 0.50


# ── Independent plain-Python Bonet & Wood (2008) neo-Hookean reference ────────

def lame_params(youngs: float = E_YOUNGS, nu: float = NU_POISSON) -> tuple[float, float]:
    lam = youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = youngs / (2.0 * (1.0 + nu))
    return lam, mu


def exact_unconfined_neo_hookean(
    lam1: float, youngs: float = E_YOUNGS, nu: float = NU_POISSON
) -> dict[str, float]:
    """Closed-form Bonet & Wood (2008) compressible neo-Hookean uniaxial stress."""
    lam, mu = lame_params(youngs, nu)
    x = max(lam1 ** (-2.0 * nu), 1.0e-6)  # x = lam2^2
    for _ in range(100):
        j = lam1 * x
        f = mu * (x - 1.0) + lam * math.log(j)
        df = mu + lam / x
        step = f / df
        x = max(x - step, 1.0e-12)
        if abs(step) < 1.0e-15 * x:
            break
    lam2 = math.sqrt(x)
    j = lam1 * x
    p11 = mu * (lam1 - 1.0 / lam1) + lam * math.log(j) / lam1
    sig11 = mu * (lam1 * lam1 - lam2 * lam2) / j
    sig22 = (mu * (lam2 * lam2 - 1.0) + lam * math.log(j)) / j
    return {
        "lam1": lam1,
        "lam2": lam2,
        "J": j,
        "p11": p11,
        "sig11": sig11,
        "sig22": sig22,
        "sig11_linear": youngs * (lam1 - 1.0),
    }


def c_p_wave(youngs: float = E_YOUNGS, nu: float = NU_POISSON, rho: float = RHO_DENSITY) -> float:
    lam, mu = lame_params(youngs, nu)
    return math.sqrt((lam + 2.0 * mu) / rho)


# ── Case generators ───────────────────────────────────────────────────────────

def make_bar_toml(
    dx: float,
    delta: float,
    *,
    mode: str = "uniaxial_compression",
    solver: str = "corr",
    lambda_target: float = LAMBDA_TARGET,
    ramp_stages: int = 5,
    stage_steps: int = 1200,
    ramp_steps: int = 200,
    g: float = 0.1,
    dt: float | None = None,
) -> str:
    cp = c_p_wave()
    if dt is None:
        # Conservative CFL for up to 50% finite compression (tangent wave speed ~2.2x c_P).
        dt = 0.11 * dx / cp
    total_steps = ramp_stages * stage_steps
    bin_size = delta * 1.15
    margin = max(2.5 * delta, 0.008)
    extra_section = ""
    if mode == "small_strain_lps" and solver == "lps":
        extra_section = """
[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"
"""
    else:
        extra_section = f"""
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = {g}
"""
    return f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-margin:.6f}
x_high = {BAR_L + margin:.6f}
y_low = {-margin:.6f}
y_high = {BAR_H + margin:.6f}
z_low = {-margin:.6f}
z_high = {BAR_W + margin:.6f}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.15
bin_size = {bin_size:.6f}
every = 1000000
sort_every = 0

[dev_soil_peri]
horizon = {delta:.6f}

[[dev_soil_peri.materials]]
name = "neo_hookean"
youngs_mod = {E_YOUNGS:.6e}
poisson_ratio = {NU_POISSON:.6f}
density = {RHO_DENSITY:.6f}

[[dev_soil_peri.lattice]]
material = "neo_hookean"
min = [0.0, 0.0, 0.0]
max = [{BAR_L:.6f}, {BAR_H:.6f}, {BAR_W:.6f}]
spacing = {dx:.6f}
{extra_section}
[bench]
mode = "{mode}"
solver = "{solver}"
min = [0.0, 0.0, 0.0]
max = [{BAR_L:.6f}, {BAR_H:.6f}, {BAR_W:.6f}]
lambda_target = {lambda_target:.8f}
collar = {delta:.6f}
ramp_stages = {ramp_stages}
stage_steps = {stage_steps}
ramp_steps = {ramp_steps}
report_every = {max(stage_steps // 2, 1)}

[run]
steps = {total_steps}
dt = {dt:.6e}
thermo = {stage_steps}
"""


def make_zem_toml(g: float, *, seed: int = 20261206, steps: int = 1500, dt: float = 2.0e-8) -> str:
    dx = 0.001
    delta = 0.003
    L = 0.012
    return f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = {L:.6f}
y_low = 0.0
y_high = {L:.6f}
z_low = 0.0
z_high = {L:.6f}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1000000
sort_every = 0

[dev_soil_peri]
horizon = {delta:.6f}

[[dev_soil_peri.materials]]
name = "neo_hookean"
youngs_mod = {E_YOUNGS:.6e}
poisson_ratio = {NU_POISSON:.6f}
density = {RHO_DENSITY:.6f}

[[dev_soil_peri.lattice]]
material = "neo_hookean"
min = [0.0, 0.0, 0.0]
max = [{L:.6f}, {L:.6f}, {L:.6f}]
spacing = {dx:.6f}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = {g}

[bench]
mode = "random_zero_energy"
min = [0.0, 0.0, 0.0]
max = [{L:.6f}, {L:.6f}, {L:.6f}]
seed = {seed}
disp_amp = 1.0e-7
vel_amp = 0.10
report_every = 25

[run]
steps = {steps}
dt = {dt:.6e}
thermo = 500
"""


def make_obj_toml(g: float = 0.1) -> str:
    dx = 0.001
    delta = 0.003
    L = 0.010
    return f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.010
x_high = 0.020
y_low = -0.010
y_high = 0.020
z_low = -0.010
z_high = 0.020
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1000000
sort_every = 0

[dev_soil_peri]
horizon = {delta:.6f}

[[dev_soil_peri.materials]]
name = "neo_hookean"
youngs_mod = {E_YOUNGS:.6e}
poisson_ratio = {NU_POISSON:.6f}
density = {RHO_DENSITY:.6f}

[[dev_soil_peri.lattice]]
material = "neo_hookean"
min = [0.0, 0.0, 0.0]
max = [{L:.6f}, {L:.6f}, {L:.6f}]
spacing = {dx:.6f}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = {g}

[bench]
mode = "objectivity_50pct"
min = [0.0, 0.0, 0.0]
max = [{L:.6f}, {L:.6f}, {L:.6f}]
lambda_target = {LAMBDA_TARGET:.6f}
seed = 20261206

[run]
steps = 1
dt = 1.0e-8
thermo = 1
"""


# ── Runners and parsers ───────────────────────────────────────────────────────

def binary_path() -> Path:
    return REPO_ROOT / "target" / "release" / "examples" / "pd_corr_uniaxial_compression"


def build_example() -> None:
    cmd = [
        "cargo", "build", "--release",
        "--example", "pd_corr_uniaxial_compression",
        "--no-default-features", "--features", "precision-double",
    ]
    print(f"[build] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run_case(name: str, toml_text: str, max_secs: int) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = OUT_DIR / f"{name}.toml"
    log_path = OUT_DIR / f"{name}.log"
    cfg_path.write_text(toml_text)
    t0 = time.monotonic()
    print(f"[run] {name} ...", flush=True)
    proc = subprocess.run(
        [str(binary_path()), str(cfg_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=max_secs,
    )
    dt = time.monotonic() - t0
    log_path.write_text(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""))
    if proc.returncode != 0:
        print(f"[FAIL] {name} exited with {proc.returncode} after {dt:.1f}s", flush=True)
        print(proc.stderr[-2000:], flush=True)
        raise RuntimeError(f"Case {name} failed with exit code {proc.returncode}")
    print(f"[done] {name} in {dt:.1f}s", flush=True)
    return log_path


def parse_kv(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if "/" in v and k == "valid":
            a, b = v.split("/", 1)
            out["valid_count"] = int(a)
            out["nlocal"] = int(b)
        elif v in ("true", "false"):
            out[k] = (v == "true")
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_bar_log(log_path: Path) -> dict[str, Any]:
    stages = []
    profile = []
    summary: dict[str, Any] = {}
    for line in log_path.read_text().splitlines():
        if line.startswith("STAGE "):
            stages.append(parse_kv(line))
        elif line.startswith("PROFILE "):
            profile.append(parse_kv(line))
        elif line.startswith("SUMMARY "):
            summary = parse_kv(line)
    if not summary:
        raise RuntimeError(f"No SUMMARY line found in {log_path}")
    return {"summary": summary, "stages": stages, "profile": profile}


def parse_zem_log(log_path: Path) -> dict[str, Any]:
    trace = []
    summary: dict[str, Any] = {}
    for line in log_path.read_text().splitlines():
        if line.startswith("ZEM_TRACE "):
            trace.append(parse_kv(line))
        elif line.startswith("ZEM_SUMMARY "):
            summary = parse_kv(line)
    if not summary:
        raise RuntimeError(f"No ZEM_SUMMARY line found in {log_path}")
    return {"summary": summary, "trace": trace}


def parse_obj_log(log_path: Path) -> dict[str, Any]:
    for line in log_path.read_text().splitlines():
        if line.startswith("OBJ_SUMMARY "):
            return parse_kv(line)
    raise RuntimeError(f"No OBJ_SUMMARY line found in {log_path}")


def profile_diff_l2(prof_coarse: list[dict[str, Any]], prof_fine: list[dict[str, Any]]) -> float:
    """L2 difference between two mid-span axial displacement profiles via linear interpolation."""
    xf = [p["x0"] for p in prof_fine]
    uf = [p["ux"] for p in prof_fine]
    num = 0.0
    den = 0.0
    for p in prof_coarse:
        x = p["x0"]
        u = p["ux"]
        if x < xf[0] - 1e-12 or x > xf[-1] + 1e-12:
            continue
        # Linear interpolation on prof_fine.
        u_interp = uf[0]
        if x >= xf[-1]:
            u_interp = uf[-1]
        else:
            for k in range(len(xf) - 1):
                if xf[k] <= x <= xf[k + 1]:
                    t = (x - xf[k]) / (xf[k + 1] - xf[k]) if xf[k + 1] > xf[k] else 0.0
                    u_interp = uf[k] + t * (uf[k + 1] - uf[k])
                    break
        num += (u - u_interp) ** 2
        den += u_interp ** 2
    return math.sqrt(num / den) if den > 0.0 else float("nan")


def fit_rate(xs: list[float], ys: list[float]) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(max(y, 1e-30)) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den if den > 0.0 else float("nan")


# ── Analysis & Gate Evaluation ────────────────────────────────────────────────

def evaluate_all() -> dict[str, Any]:
    ref50 = exact_unconfined_neo_hookean(LAMBDA_TARGET)

    delta_cases = [
        ("delta_3p6", 0.0012, 0.0036, 3.0),
        ("delta_2p4", 0.0008, 0.0024, 3.0),
        ("delta_1p8", 0.0006, 0.0018, 3.0),
    ]
    m_cases = [
        ("m_2", 0.0012, 0.0024, 2.0),
        ("delta_2p4", 0.0008, 0.0024, 3.0),
        ("m_4", 0.0006, 0.0024, 4.0),
    ]

    parsed: dict[str, Any] = {}
    for name in ["delta_3p6", "delta_2p4", "delta_1p8", "m_2", "m_4", "lps_corr", "lps_state"]:
        p = OUT_DIR / f"{name}.log"
        if p.exists():
            parsed[name] = parse_bar_log(p)
    for name in ["zem_g0", "zem_g0p1"]:
        p = OUT_DIR / f"{name}.log"
        if p.exists():
            parsed[name] = parse_zem_log(p)
    obj_p = OUT_DIR / "obj_50pct.log"
    if obj_p.exists():
        parsed["obj_50pct"] = parse_obj_log(obj_p)

    checks: dict[str, dict[str, Any]] = {}

    # Check A: Relaxation & equilibrium on all 50% compression rungs.
    comp_names = ["delta_3p6", "delta_2p4", "delta_1p8", "m_2", "m_4"]
    if all(n in parsed for n in comp_names):
        max_resid = max(parsed[n]["summary"]["resid_rel"] for n in comp_names)
        max_rbal = max(parsed[n]["summary"]["r_bal"] for n in comp_names)
        all_valid = all(
            parsed[n]["summary"]["valid_count"] == parsed[n]["summary"]["nlocal"]
            for n in comp_names
        )
        checks["A_relaxation"] = {
            "pass": (max_resid <= 1.0e-2 and max_rbal <= 2.0e-2 and all_valid),
            "max_resid_rel": max_resid,
            "max_r_bal": max_rbal,
            "all_valid": all_valid,
            "band": "resid_rel <= 1e-2, r_bal <= 2e-2, valid == nlocal",
        }

        # Check B: 50% uniaxial compression accuracy at finest delta (1.8 mm, m = 3).
        s_fine = parsed["delta_1p8"]["summary"]
        lam2_err = abs(s_fine["lam2_meas"] - ref50["lam2"])
        sig11_rel = abs(s_fine["sig11_int"] - ref50["sig11"]) / abs(ref50["sig11"])
        p11_col_rel = abs(s_fine["p11_collar"] - ref50["p11"]) / abs(ref50["p11"])
        p11_int_rel = abs(s_fine["p11_int"] - ref50["p11"]) / abs(ref50["p11"])
        l2_fine = s_fine["l2_rel"]
        nonlin_sep = abs(s_fine["sig11_int"] - ref50["sig11_linear"]) / abs(ref50["sig11"])
        checks["B_50pct_accuracy"] = {
            "pass": (
                lam2_err <= 1.0e-2
                and sig11_rel <= 3.0e-2
                and p11_col_rel <= 5.0e-2
                and l2_fine <= 3.0e-2
                and nonlin_sep >= 0.15
            ),
            "lam2_meas": s_fine["lam2_meas"],
            "lam2_exact": ref50["lam2"],
            "lam2_abs_err": lam2_err,
            "sig11_int": s_fine["sig11_int"],
            "sig11_exact": ref50["sig11"],
            "sig11_rel_err": sig11_rel,
            "p11_collar": s_fine["p11_collar"],
            "p11_int": s_fine["p11_int"],
            "p11_exact": ref50["p11"],
            "p11_collar_rel_err": p11_col_rel,
            "p11_int_rel_err": p11_int_rel,
            "l2_rel": l2_fine,
            "nonlin_sep_from_linear": nonlin_sep,
            "band": "lam2_err <= 1e-2, sig11_rel <= 3%, p11_collar_rel <= 5%, l2_rel <= 3%, nonlin_sep >= 15%",
        }

        # Check C: delta-convergence (m = 3 fixed, delta = 3.6, 2.4, 1.8 mm).
        d_vals = [c[2] for c in delta_cases]
        d_l2 = [parsed[c[0]]["summary"]["l2_rel"] for c in delta_cases]
        d_lam2 = [abs(parsed[c[0]]["summary"]["lam2_meas"] - ref50["lam2"]) for c in delta_cases]
        d_p11 = [
            abs(parsed[c[0]]["summary"]["p11_collar"] - ref50["p11"]) / abs(ref50["p11"])
            for c in delta_cases
        ]
        monotone_l2 = d_l2[0] > d_l2[1] > d_l2[2]
        rate_l2 = fit_rate(d_vals, d_l2)
        rate_lam2 = fit_rate(d_vals, d_lam2)
        rate_p11 = fit_rate(d_vals, d_p11)
        checks["C_delta_convergence"] = {
            "pass": (monotone_l2 and 0.5 <= rate_l2 <= 3.0),
            "deltas": d_vals,
            "l2_rel": d_l2,
            "lam2_abs_err": d_lam2,
            "p11_collar_rel_err": d_p11,
            "monotone_l2": monotone_l2,
            "rate_l2": rate_l2,
            "rate_lam2": rate_lam2,
            "rate_p11": rate_p11,
            "band": "monotone l2_rel decrease, rate_l2 in [0.5, 3.0]",
        }

        # Check D: m-convergence (delta = 2.4 mm fixed, m = 2, 3, 4).
        m_vals = [c[3] for c in m_cases]
        m_l2 = [parsed[c[0]]["summary"]["l2_rel"] for c in m_cases]
        diff_23 = profile_diff_l2(parsed["m_2"]["profile"], parsed["delta_2p4"]["profile"])
        diff_34 = profile_diff_l2(parsed["delta_2p4"]["profile"], parsed["m_4"]["profile"])
        dx_m = [0.0012, 0.0008]
        self_rate = math.log(diff_23 / max(diff_34, 1e-30)) / math.log(dx_m[0] / dx_m[1])
        plateau_ok = max(m_l2) <= 2.0 * m_l2[1]
        checks["D_m_convergence"] = {
            "pass": (diff_34 < diff_23 and self_rate >= 0.8 and plateau_ok),
            "m_vals": m_vals,
            "l2_rel": m_l2,
            "profile_diff_m2_m3": diff_23,
            "profile_diff_m3_m4": diff_34,
            "self_rate": self_rate,
            "plateau_ok": plateau_ok,
            "band": "monotone profile self-diff, self_rate >= 0.8, analytic plateau within 2x",
        }

    # Check E: Random-perturbation zero-energy-mode test.
    if "zem_g0" in parsed and "zem_g0p1" in parsed:
        z0 = parsed["zem_g0"]["summary"]
        zs = parsed["zem_g0p1"]["summary"]
        ratio_final = zs["u_rms_final"] / max(z0["u_rms_final"], 1e-30)
        u_bound = zs["u_rms_max"] / max(zs["u_rms_init"], 1e-30)
        z_bound = zs["z_rms_max"] / max(zs["z_rms_init"], 1e-30)
        checks["E_random_zero_energy"] = {
            "pass": (
                z0["u_growth"] >= 5.0
                and z0["z_growth"] >= 5.0
                and u_bound <= 3.0
                and z_bound <= 3.0
                and ratio_final <= 0.25
                and zs["com_vel_max"] <= 1.0e-10
                and zs["all_finite"]
                and z0["all_finite"]
            ),
            "g0_u_growth": z0["u_growth"],
            "g0_z_growth": z0["z_growth"],
            "g0_u_rms_final": z0["u_rms_final"],
            "g0p1_u_max_over_init": u_bound,
            "g0p1_z_max_over_init": z_bound,
            "g0p1_u_rms_final": zs["u_rms_final"],
            "final_u_ratio_stab_over_unstab": ratio_final,
            "g0p1_com_vel_max": zs["com_vel_max"],
            "band": "g=0 grows >= 5x; g=0.1 bounded <= 3x init and <= 0.25x unstabilised",
        }

    # Check F: Rigid-rotation objectivity under 50% compression + non-affine perturbation.
    if "obj_50pct" in parsed:
        o = parsed["obj_50pct"]
        checks["F_objectivity_50pct"] = {
            "pass": (
                o["pure_sig_rel"] <= 1.0e-12
                and o["pure_w_rel"] <= 1.0e-12
                and o["pure_f_max"] <= 1.0e-11
                and o["rot_err_F"] <= 1.0e-11
                and o["rot_err_P"] <= 1.0e-11
                and o["rot_err_sig"] <= 1.0e-11
                and o["rot_err_W"] <= 1.0e-11
                and o["rot_err_force"] <= 1.0e-10
            ),
            **o,
            "band": "pure <= 1e-12/1e-11, superposed F/P/sig/W <= 1e-11, force <= 1e-10",
        }

    # Check G: Small-strain comparison with ordinary state-based LPS (soil_peri_state).
    if "lps_corr" in parsed and "lps_state" in parsed:
        sc = parsed["lps_corr"]["summary"]
        sl = parsed["lps_state"]["summary"]
        eps = sc["lam1_cmd"] - 1.0  # -1e-4
        nu_corr = -(sc["lam2_meas"] - 1.0) / eps
        nu_lps = -(sl["lam2_meas"] - 1.0) / eps
        e_corr = sc["p11_collar"] / eps
        e_lps = sl["p11_collar"] / eps
        prof_diff = profile_diff_l2(parsed["lps_corr"]["profile"], parsed["lps_state"]["profile"])
        checks["G_small_strain_vs_lps"] = {
            "pass": (
                sc["resid_rel"] <= 1.0e-2
                and sl["resid_rel"] <= 1.0e-2
                and abs(nu_corr - NU_POISSON) <= 2.0e-2
                and abs(nu_lps - NU_POISSON) <= 2.0e-2
                and abs(nu_corr - nu_lps) <= 2.0e-2
                and prof_diff <= 2.0e-2
            ),
            "eps": eps,
            "nu_corr": nu_corr,
            "nu_lps": nu_lps,
            "nu_diff": abs(nu_corr - nu_lps),
            "e_corr_over_E": e_corr / E_YOUNGS,
            "e_lps_over_E": e_lps / E_YOUNGS,
            "l2_corr": sc["l2_rel"],
            "l2_lps": sl["l2_rel"],
            "profile_diff_corr_vs_lps": prof_diff,
            "resid_corr": sc["resid_rel"],
            "resid_lps": sl["resid_rel"],
            "band": "resid <= 1e-2, |nu - 0.30| <= 0.02, |nu_corr - nu_lps| <= 0.02, profile_diff <= 2%",
        }

    all_pass = bool(checks) and all(c["pass"] for c in checks.values())
    report = {
        "host": host_label(),
        "arch": platform.machine(),
        "material": {"E": E_YOUNGS, "nu": NU_POISSON, "rho": RHO_DENSITY},
        "ref_50pct": ref50,
        "all_pass": all_pass,
        "checks": checks,
        "cases": {
            k: (
                {
                    "summary": v["summary"],
                    "stages": v.get("stages", []),
                    "trace": v.get("trace", []),
                }
                if isinstance(v, dict) and "summary" in v
                else v
            )
            for k, v in parsed.items()
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


# ── Plotting ──────────────────────────────────────────────────────────────────

def make_plots(report: dict[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not in current python; re-invoking via uv run --with matplotlib", flush=True)
        subprocess.run(
            ["uv", "run", "--quiet", "--with", "matplotlib", "python", str(Path(__file__).resolve()), "--plot-only"],
            check=True,
        )
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = report["cases"]
    checks = report["checks"]

    # Plot 1: 50% uniaxial compression curve + delta-convergence + m-convergence
    if "delta_1p8" in cases and "C_delta_convergence" in checks and "D_m_convergence" in checks:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

        # Panel (a): Nonlinear uniaxial compression stress-strain curve up to 50%
        ax = axes[0]
        lam_grid = [1.0 - 0.50 * k / 100.0 for k in range(101)]
        eps_grid = [(1.0 - l) * 100.0 for l in lam_grid]
        p11_ex = [-exact_unconfined_neo_hookean(l)["p11"] / E_YOUNGS for l in lam_grid]
        sig11_ex = [-exact_unconfined_neo_hookean(l)["sig11"] / E_YOUNGS for l in lam_grid]
        lin_ex = [(1.0 - l) for l in lam_grid]

        ax.plot(eps_grid, p11_ex, "k-", lw=2.0, label="Bonet & Wood $-P_{11}/E$")
        ax.plot(eps_grid, sig11_ex, "b-", lw=2.0, label="Bonet & Wood $-\\sigma_{11}/E$")
        ax.plot(eps_grid, lin_ex, "k--", lw=1.2, alpha=0.6, label="Linear elasticity $|\\varepsilon|$")

        stages = cases["delta_1p8"]["stages"]
        eps_m = [(1.0 - s["lam1_cmd"]) * 100.0 for s in stages]
        p11_m = [-s["p11_collar"] / E_YOUNGS for s in stages]
        sig11_m = [-s["sig11_int"] / E_YOUNGS for s in stages]
        ax.plot(eps_m, p11_m, "ko", ms=6, label="soil_peri_corr collar $-P_{11}/E$")
        ax.plot(eps_m, sig11_m, "bs", ms=5.5, label="soil_peri_corr interior $-\\sigma_{11}/E$")
        ax.set_xlabel("Engineering compressive strain $1 - \\lambda_1$ [%]")
        ax.set_ylabel("Normalised compressive stress / $E$")
        ax.set_title("(a) 50% unconfined uniaxial compression")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

        # Panel (b): delta-convergence (m = 3 fixed)
        ax = axes[1]
        c = checks["C_delta_convergence"]
        dh = [d / BAR_H for d in c["deltas"]]
        ax.loglog(dh, c["l2_rel"], "o-", lw=2, ms=7, label=f"Disp. $L_2$ (rate {c['rate_l2']:.2f})")
        ax.loglog(dh, c["p11_collar_rel_err"], "s-", lw=2, ms=6.5, label=f"Collar $P_{{11}}$ (rate {c['rate_p11']:.2f})")
        ax.loglog(dh, c["lam2_abs_err"], "^-", lw=2, ms=6.5, label=f"$|\\lambda_2 - \\lambda_{{2,ex}}|$ (rate {c['rate_lam2']:.2f})")
        ax.axhline(0.03, color="gray", ls=":", lw=1.2, label="3% $L_2$ gate")
        ax.set_xlabel("$\\delta / H$ (fixed $m = 3$)")
        ax.set_ylabel("Error at $\\lambda_1 = 0.50$")
        ax.set_title("(b) $\\delta$-convergence at 50% strain")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")

        # Panel (c): m-convergence (delta = 2.4 mm fixed)
        ax = axes[2]
        d = checks["D_m_convergence"]
        ax.plot(d["m_vals"], d["l2_rel"], "o-", lw=2, ms=7, label="Analytic $L_2$ error (nonlocal plateau)")
        ax.plot([2.5, 3.5], [d["profile_diff_m2_m3"], d["profile_diff_m3_m4"]], "s--", lw=2, ms=7,
                label=f"Profile self-diff (rate {d['self_rate']:.2f})")
        ax.set_yscale("log")
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("$m = \\delta / \\Delta x$ (fixed $\\delta = 2.4$ mm)")
        ax.set_ylabel("Relative error / self-difference")
        ax.set_title("(c) $m$-convergence at 50% strain")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")

        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "uniaxial_50pct_convergence.png", dpi=160)
        plt.close(fig)

    # Plot 2: Random-perturbation zero-energy-mode test
    if "zem_g0" in cases and "zem_g0p1" in cases:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
        t0 = [p["t"] * 1e6 for p in cases["zem_g0"]["trace"]]
        u0_init = cases["zem_g0"]["summary"]["u_rms_init"]
        z0_init = cases["zem_g0"]["summary"]["z_rms_init"]
        u0 = [p["u_rms"] / u0_init for p in cases["zem_g0"]["trace"]]
        z0 = [p["z_rms"] / z0_init for p in cases["zem_g0"]["trace"]]

        ts = [p["t"] * 1e6 for p in cases["zem_g0p1"]["trace"]]
        us_init = cases["zem_g0p1"]["summary"]["u_rms_init"]
        zs_init = cases["zem_g0p1"]["summary"]["z_rms_init"]
        us = [p["u_rms"] / us_init for p in cases["zem_g0p1"]["trace"]]
        zs = [p["z_rms"] / zs_init for p in cases["zem_g0p1"]["trace"]]

        ax = axes[0]
        ax.plot(t0, u0, "r-", lw=2.0, label="Unstabilised ($g = 0.0$)")
        ax.plot(ts, us, "b-", lw=2.0, label="Stabilised ($g = 0.1$)")
        ax.axhline(3.0, color="b", ls=":", lw=1.2, label="Stabilised bound ($3\\times$)")
        ax.set_xlabel("Time [$\\mu$s]")
        ax.set_ylabel("$u_{\\mathrm{rms}}(t) / u_{\\mathrm{rms}}(0)$")
        ax.set_title("(a) Random perturbation: displacement RMS")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        ax = axes[1]
        ax.plot(t0, z0, "r-", lw=2.0, label="Unstabilised ($g = 0.0$)")
        ax.plot(ts, zs, "b-", lw=2.0, label="Stabilised ($g = 0.1$)")
        ax.axhline(3.0, color="b", ls=":", lw=1.2, label="Stabilised bound ($3\\times$)")
        ax.set_xlabel("Time [$\\mu$s]")
        ax.set_ylabel("$z_{\\mathrm{rms}}(t) / z_{\\mathrm{rms}}(0)$")
        ax.set_title("(b) Random perturbation: non-affine bond deviation")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "random_zem_stabilisation.png", dpi=160)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=["all", "delta", "m", "zem", "obj", "lps"],
        default="all",
        help="Subset of cases to run",
    )
    parser.add_argument("--plot-only", action="store_true", help="Only re-render plots from saved report")
    parser.add_argument("--no-build", action="store_true", help="Skip cargo build")
    parser.add_argument("--max-secs", type=int, default=1200, help="Per-case wall-clock cap [s]")
    args = parser.parse_args()

    if args.plot_only:
        report = json.loads(REPORT_PATH.read_text())
        make_plots(report)
        print("[plot-only] done")
        return 0

    if not args.no_build:
        build_example()

    if args.group in ("all", "delta"):
        run_case("delta_3p6", make_bar_toml(0.0012, 0.0036, stage_steps=1000, ramp_steps=150), args.max_secs)
        run_case("delta_2p4", make_bar_toml(0.0008, 0.0024, stage_steps=1200, ramp_steps=200), args.max_secs)
        run_case("delta_1p8", make_bar_toml(0.0006, 0.0018, stage_steps=1400, ramp_steps=250), args.max_secs)

    if args.group in ("all", "m"):
        run_case("m_2", make_bar_toml(0.0012, 0.0024, stage_steps=1000, ramp_steps=150), args.max_secs)
        if args.group == "all" and not (OUT_DIR / "delta_2p4.log").exists():
            run_case("delta_2p4", make_bar_toml(0.0008, 0.0024, stage_steps=1200, ramp_steps=200), args.max_secs)
        run_case("m_4", make_bar_toml(0.0006, 0.0024, stage_steps=1400, ramp_steps=250), args.max_secs)

    if args.group in ("all", "zem"):
        run_case("zem_g0", make_zem_toml(0.0), args.max_secs)
        run_case("zem_g0p1", make_zem_toml(0.1), args.max_secs)

    if args.group in ("all", "obj"):
        run_case("obj_50pct", make_obj_toml(0.1), args.max_secs)

    if args.group in ("all", "lps"):
        run_case(
            "lps_corr",
            make_bar_toml(0.0008, 0.0024, mode="small_strain_lps", solver="corr",
                          lambda_target=0.9999, ramp_stages=1, stage_steps=3000, ramp_steps=0),
            args.max_secs,
        )
        run_case(
            "lps_state",
            make_bar_toml(0.0008, 0.0024, mode="small_strain_lps", solver="lps",
                          lambda_target=0.9999, ramp_stages=1, stage_steps=3000, ramp_steps=0),
            args.max_secs,
        )

    report = evaluate_all()
    print("\n=== GATE SUMMARY ===")
    for k, v in report["checks"].items():
        status = "PASS" if v["pass"] else "FAIL"
        print(f"  {k}: {status}")
    if args.group == "all":
        make_plots(report)
        return 0 if report["all_pass"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
