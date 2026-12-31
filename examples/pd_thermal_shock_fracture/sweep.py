#!/usr/bin/env python3
"""Validation and convergence sweep for coupled transient thermal-shock fracture.

Drives `examples/pd_thermal_shock_fracture` (PeriThermalPlugin +
PeriThermoMechPlugin + PeriStatePlugin via ThermoMechDefaultPlugins) across:
  - uncracked thermoelastic control (delta = 3.0 mm, m = 3, dT = 62 K)
  - delta-convergence ladder (m = 3 fixed; delta = 4.5, 3.0, 2.25 mm; dT = 62 K)
  - m-convergence ladder (delta = 3.0 mm fixed; m = 2, 3, 4; dT = 62 K)
  - thermal-shock threshold bracket (sub-critical dT = 20 K < dT_c = 28.82 K vs
    super-critical dT = 62 K)
  - thermal-shock severity scaling (dT = 72 K initiates strictly earlier than
    dT = 62 K, matching the analytical onset-time shift)

Pass bands (stated prior to running):
  1. Griffith energy & thermal stability: |G0_analytic - G0| / G0 < 1e-6;
     discrete G0_measured within 15% at m = 3 and 5% at m = 4; explicit thermal
     stability ratio dt / dt_th_max < 0.5 on every case.
  2. Uncracked thermoelastic field (uncracked_62k, delta = 3.0 mm, m = 3,
     dT = 62 K at t = 10 us): T(x) matches Carslaw-Jaeger within 5% L2 of dT;
     virial sigma_yy(x) matches E*alpha*(T0 - T)/(1 - nu) within 10% L2 of
     sigma_th.
  3. Threshold bracket (delta = 3.0 mm, m = 3): sub-critical dT = 20 K stays
     dormant (no onset, final_tip_x <= a0 + 2*dx); super-critical dT = 62 K
     initiates after conductive delay and propagates monotonically by >= 3 mm
     past a0 along y = H/2 (>= 60% of newly damaged points within |y - y_mid|
     < 1.5*dx, 0 < v < c_R, max_damage_far < 0.05).
  4. Analytical onset time & severity scaling (delta = 3.0 mm, m = 3):
     t_onset(62 K) agrees with analytical t_onset*(62 K) = 25.02 us within 35%;
     t_onset(72 K) < t_onset(62 K) and agrees with t_onset*(72 K) = 18.51 us
     within 35%.
  5. delta-convergence (m = 3, delta = 4.5, 3.0, 2.25 mm): all 3 rungs initiate
     and propagate monotonically (>= 3 mm past a0) at sub-Rayleigh speed;
     pre-onset T(x) L2 error decreases monotonically with delta; finest-rung
     onset error <= 25% (or finest-pair onset diff <= 25%) and damage band
     width narrows or stays bounded with delta.
  6. m-convergence (delta = 3.0 mm, m = 2, 3, 4): all 3 rungs initiate and
     propagate monotonically (>= 3 mm past a0) at sub-Rayleigh speed;
     G0_measured error at m = 4 <= 5%; finest-pair onset-time diff
     |t(m=4) - t(m=3)| / t(m=3) <= 20%.

Usage:
  python3 examples/pd_thermal_shock_fracture/sweep.py
  python3 examples/pd_thermal_shock_fracture/sweep.py --case delta_4p5
  python3 examples/pd_thermal_shock_fracture/sweep.py --group delta
  python3 examples/pd_thermal_shock_fracture/sweep.py --analyze-only
  python3 examples/pd_thermal_shock_fracture/sweep.py --plot-only
"""

import argparse
from typing import Optional, Tuple
import csv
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
RUN_DIR = os.path.join(HERE, "runs")
PLOT_DIR = os.path.join(HERE, "plots")
REPORT_JSON = os.path.join(HERE, "thermal_shock_report.json")
EXAMPLE = "pd_thermal_shock_fracture"

sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

# Geometry (exact integer multiples of dx = 1.5, 1.0, 0.75 mm).
SLAB_X = 0.036
SLAB_Y = 0.036
Y_MID = 0.5 * SLAB_Y
A0 = 0.012

# Material: soda-lime glass (nu = 0.22 != 1/4) with scaled thermal diffusivity
# kappa = 3.00 m^2/s so t_th = a0^2 / kappa = 48.0 us ~ 7.7 * t_ac(W).
YOUNGS = 72.0e9
NU = 0.22
RHO = 2440.0
G0 = 135.0
ALPHA = 9.0e-6
CP = 1000.0
KAPPA = 3.00
COND = RHO * CP * KAPPA  # 7.320e6 W/(m*K)
T0 = 300.0
DAMPING = 3.0e4

DT_SUB = 20.0
DT_BASE = 62.0
DT_HIGH = 72.0


def build_cases(max_secs: float) -> dict:
    return {
        # --- Uncracked thermoelastic control (delta = 3.0 mm, m = 3, dT = 62 K) ---
        "uncracked_62k": dict(
            group="checks",
            delta=0.0030,
            dx=0.0010,
            slab_z=0.009,
            notch_len=0.0,
            dt_quench=DT_BASE,
            dt=4.0e-8,
            steps=300,
            thermo=50,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        # --- delta-convergence ladder (m = 3 fixed, dT = 62 K) ---
        "delta_4p5": dict(
            group="delta",
            delta=0.0045,
            dx=0.0015,
            slab_z=0.012,
            notch_len=A0,
            dt_quench=DT_BASE,
            dt=6.0e-8,
            steps=1400,
            thermo=25,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        "delta_3p0": dict(
            group="delta",
            delta=0.0030,
            dx=0.0010,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_BASE,
            dt=4.0e-8,
            steps=2100,
            thermo=30,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        "delta_2p25": dict(
            group="delta",
            delta=0.00225,
            dx=0.00075,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_BASE,
            dt=3.0e-8,
            steps=2800,
            thermo=40,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        # --- m-convergence ladder (delta = 3.0 mm fixed, dT = 62 K; m=3 reuses delta_3p0) ---
        "m_2": dict(
            group="m",
            delta=0.0030,
            dx=0.0015,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_BASE,
            dt=6.0e-8,
            steps=1400,
            thermo=25,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        "m_4": dict(
            group="m",
            delta=0.0030,
            dx=0.00075,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_BASE,
            dt=3.0e-8,
            steps=2800,
            thermo=40,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        # --- Threshold bracket & severity scaling (delta = 3.0 mm, m = 3) ---
        "subcrit_20k": dict(
            group="checks",
            delta=0.0030,
            dx=0.0010,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_SUB,
            dt=4.0e-8,
            steps=2100,
            thermo=50,
            profile_time=1.0e-5,
            max_secs=max_secs,
        ),
        "high_72k": dict(
            group="checks",
            delta=0.0030,
            dx=0.0010,
            slab_z=0.009,
            notch_len=A0,
            dt_quench=DT_HIGH,
            dt=4.0e-8,
            steps=2100,
            thermo=30,
            profile_time=8.0e-6,
            max_secs=max_secs,
        ),
    }


def write_config(name: str, c: dict) -> Tuple[str, str, str]:
    os.makedirs(RUN_DIR, exist_ok=True)
    cfg_path = os.path.join(RUN_DIR, f"{name}.toml")
    prof_path = os.path.join(RUN_DIR, f"{name}_profile.csv")
    field_path = os.path.join(RUN_DIR, f"{name}_field.csv")
    delta = c["delta"]
    dx = c["dx"]
    slab_z = c["slab_z"]
    s0 = ref.lps_critical_stretch(G0, YOUNGS, NU, delta)
    t_surf = T0 - c["dt_quench"]
    bin_size = max(1.2 * delta, 0.003)
    collar = 1.01 * dx

    text = f"""# Auto-generated thermal-shock fracture config: {name}
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = {SLAB_X + 0.002:.6f}
y_low = 0.0
y_high = {SLAB_Y:.6f}
z_low = 0.0
z_high = {slab_z:.6f}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = {bin_size:.6f}
every = 1

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"
damage_weighted_volume = "reference"

[peri_thermal]
dim = 3
conductivity = {COND:.6e}
specific_heat = {CP:.6f}
initial_temperature = {T0:.6f}
reference_temperature = {T0:.6f}
thermal_expansion = {ALPHA:.8e}
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = {collar:.6f}
depth = {collar:.6f}
value = {t_surf:.6f}
mode = "constant"

[dev_soil_peri]
horizon = {delta:.8f}

[[dev_soil_peri.materials]]
name = "glass"
youngs_mod = {YOUNGS:.6e}
poisson_ratio = {NU:.6f}
density = {RHO:.6f}
critical_stretch = {s0:.12e}

[[dev_soil_peri.lattice]]
material = "glass"
min = [0.0, 0.0, 0.0]
max = [{SLAB_X:.6f}, {SLAB_Y:.6f}, {slab_z:.6f}]
spacing = {dx:.8f}

[thermal_shock]
slab_x = {SLAB_X:.6f}
slab_y = {SLAB_Y:.6f}
slab_z = {slab_z:.6f}
dx = {dx:.8f}
notch_len = {c["notch_len"]:.6f}
fracture_energy = {G0:.6f}
crack_damage = 0.35
damping = {DAMPING:.6e}
thermo = {c["thermo"]}
profile_time = {c["profile_time"]:.6e}
profile_csv = "{os.path.relpath(prof_path, REPO)}"
field_csv = "{os.path.relpath(field_path, REPO)}"
max_secs = {c["max_secs"]:.1f}

[run]
steps = {c["steps"]}
dt = {c["dt"]:.8e}
thermo = {c["thermo"]}
"""
    with open(cfg_path, "w") as f:
        f.write(text)
    return cfg_path, prof_path, field_path


def run_case(name: str, c: dict, build: bool = True) -> int:
    cfg_path, _, _ = write_config(name, c)
    log_path = os.path.join(RUN_DIR, f"{name}.log")
    meta_path = os.path.join(RUN_DIR, f"{name}.meta.json")
    host = host_label()
    arch = f"{platform.machine()}-{platform.system().lower()}"

    if build:
        bcmd = [
            "cargo",
            "build",
            "--release",
            "--example",
            EXAMPLE,
            "--no-default-features",
            "--features",
            "precision-double",
        ]
        res = subprocess.run(bcmd, cwd=REPO)
        if res.returncode != 0:
            return res.returncode

    bin_path = os.path.join(REPO, "target", "release", "examples", EXAMPLE)
    rcmd = [bin_path, cfg_path]
    print(f"[sweep] running {name} on {host} ({arch}) ...", flush=True)
    with open(log_path, "w") as logf:
        res = subprocess.run(rcmd, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT)
    with open(meta_path, "w") as mf:
        json.dump(
            {
                "case": name,
                "host": host,
                "arch": arch,
                "returncode": res.returncode,
                "config": c,
            },
            mf,
            indent=2,
        )
    print(f"[sweep] {name} exited rc={res.returncode}", flush=True)
    with open(log_path) as logf:
        for line in logf:
            if line.startswith(("GRIFFITH ", "THERMAL_STABILITY ", "NOTCH ", "ONSET ", "SUMMARY ")):
                print("  " + line.strip(), flush=True)
    return res.returncode


def parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", line):
        k, v = m.group(1), m.group(2)
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def analyze_profile(prof_path: str, dt_quench: float) -> dict:
    if not os.path.exists(prof_path):
        return {}
    t_snap = None
    xs, ts, sigs = [], [], []
    with open(prof_path) as f:
        for line in f:
            if line.startswith("#"):
                m = re.search(r"time=([^\s]+)", line)
                if m:
                    t_snap = float(m.group(1))
                continue
            if line.startswith("x,"):
                continue
            parts = line.strip().split(",")
            if len(parts) >= 3:
                xs.append(float(parts[0]))
                ts.append(float(parts[1]))
                sigs.append(float(parts[2]))
    if not xs or t_snap is None:
        return {}

    sigma_th = YOUNGS * ALPHA * dt_quench / (1.0 - NU)
    t_exact = [ref.temperature_slab_cj(x, t_snap, SLAB_X, KAPPA, T0, dt_quench) for x in xs]
    s_exact = [
        ref.uncracked_stress_yy(x, t_snap, SLAB_X, KAPPA, YOUNGS, NU, ALPHA, dt_quench)
        for x in xs
    ]
    # Evaluate L2 over interior x >= 1.5*dx (excluding clamped surface cell).
    dx_est = xs[1] - xs[0] if len(xs) > 1 else 0.001
    t_err2, s_err2, cnt = 0.0, 0.0, 0
    for x, t_m, t_e, s_m, s_e in zip(xs, ts, t_exact, sigs, s_exact):
        if x < 1.2 * dx_est or x > SLAB_X - 1.2 * dx_est:
            continue
        t_err2 += ((t_m - t_e) / dt_quench) ** 2
        s_err2 += ((s_m - s_e) / sigma_th) ** 2
        cnt += 1
    return {
        "profile_time": t_snap,
        "temp_l2_rel": math.sqrt(t_err2 / cnt) if cnt else None,
        "stress_l2_rel": math.sqrt(s_err2 / cnt) if cnt else None,
        "n_bins": cnt,
        "x": xs,
        "T_sim": ts,
        "T_exact": t_exact,
        "sigma_sim": sigs,
        "sigma_exact": s_exact,
    }


def analyze_field(field_path: str, dx: float) -> dict:
    if not os.path.exists(field_path):
        return {}
    n_new_damaged = 0
    n_on_plane = 0
    with open(field_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = float(row["x"])
            y = float(row["y"])
            d = float(row["damage"])
            if x > A0 + dx and d > 0.35:
                n_new_damaged += 1
                if abs(y - Y_MID) < 1.5 * dx:
                    n_on_plane += 1
    return {
        "n_new_damaged": n_new_damaged,
        "on_plane_frac": (n_on_plane / n_new_damaged) if n_new_damaged > 0 else 0.0,
    }


def parse_case(name: str, c: dict) -> Optional[dict]:
    log_path = os.path.join(RUN_DIR, f"{name}.log")
    if not os.path.exists(log_path):
        return None
    meta_path = os.path.join(RUN_DIR, f"{name}.meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    griffith = {}
    stability = {}
    notch = {}
    onset = {}
    summary = {}
    rows = []

    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("GRIFFITH "):
                griffith = parse_kv(line)
            elif line.startswith("THERMAL_STABILITY "):
                stability = parse_kv(line)
            elif line.startswith("NOTCH "):
                notch = parse_kv(line)
            elif line.startswith("ONSET "):
                onset = parse_kv(line)
            elif line.startswith("CRACKROW "):
                rows.append(parse_kv(line))
            elif line.startswith("SUMMARY "):
                summary = parse_kv(line)

    # Compute mean propagation speed between first tip > a0 and peak tip.
    prop_speed = None
    monotone = True
    prev_tip = 0.0
    t0_p, x0_p, t1_p, x1_p = None, None, None, None
    for r in rows:
        tx = r.get("tip_x", 0.0)
        tm = r.get("time", 0.0)
        if tx < prev_tip - 1.5 * c["dx"]:
            monotone = False
        prev_tip = max(prev_tip, tx)
        if c["notch_len"] > 0.0 and tx > c["notch_len"]:
            if t0_p is None:
                t0_p, x0_p = tm, tx
            if x1_p is None or tx > x1_p:
                t1_p, x1_p = tm, tx
    if t0_p is not None and t1_p is not None and t1_p > t0_p and x1_p > x0_p:
        prop_speed = (x1_p - x0_p) / (t1_p - t0_p)

    prof = analyze_profile(os.path.join(RUN_DIR, f"{name}_profile.csv"), c["dt_quench"])
    field = analyze_field(os.path.join(RUN_DIR, f"{name}_field.csv"), c["dx"])

    t_onset_ref = ref.onset_time(
        A0, SLAB_X, SLAB_Y, KAPPA, YOUNGS, NU, ALPHA, G0, c["dt_quench"], True
    )
    t_onset_sim = onset.get("time")
    onset_rel_err = None
    if t_onset_ref is not None and t_onset_sim is not None:
        onset_rel_err = (t_onset_sim - t_onset_ref) / t_onset_ref

    return {
        "case": name,
        "group": c["group"],
        "host": meta.get("host", "unknown"),
        "arch": meta.get("arch", "unknown"),
        "delta": c["delta"],
        "dx": c["dx"],
        "m": round(c["delta"] / c["dx"]),
        "dt_quench": c["dt_quench"],
        "griffith": griffith,
        "stability": stability,
        "notch": notch,
        "onset_sim": t_onset_sim,
        "onset_ref": t_onset_ref,
        "onset_rel_err": onset_rel_err,
        "final_tip_x": summary.get("final_tip_x", prev_tip),
        "advance": max(0.0, summary.get("final_tip_x", prev_tip) - A0),
        "prop_speed": prop_speed,
        "monotone": monotone,
        "max_damage": summary.get("max_damage", 0.0),
        "max_damage_far": summary.get("max_damage_far", 0.0),
        "band_width": summary.get("band_width", 0.0),
        "wall_secs": summary.get("wall_secs", 0.0),
        "stop_reason": summary.get("stop_reason", "unknown"),
        "profile": prof,
        "field": field,
        "trajectory": [(r["time"], r["tip_x"]) for r in rows],
    }


def evaluate_gates(results: dict) -> dict:
    cr = ref.rayleigh_wave_speed(YOUNGS, NU, RHO)
    gates = {}

    # 1. Griffith energy & thermal stability
    g1_ok = True
    g1_notes = []
    for k, r in results.items():
        g = r["griffith"]
        st = r["stability"]
        if not g or not st:
            g1_ok = False
            g1_notes.append(f"{k}: missing GRIFFITH/THERMAL_STABILITY")
            continue
        an_err = abs(g["G0_analytic"] - G0) / G0
        if an_err >= 1e-6:
            g1_ok = False
            g1_notes.append(f"{k}: G0_analytic err={an_err:.2e}")
        if r["m"] == 3 and g["rel_err"] > 0.15:
            g1_ok = False
            g1_notes.append(f"{k}: m=3 G0_meas err={g['rel_err']*100:.2f}% > 15%")
        if r["m"] == 4 and g["rel_err"] > 0.05:
            g1_ok = False
            g1_notes.append(f"{k}: m=4 G0_meas err={g['rel_err']*100:.2f}% > 5%")
        if st["ratio"] >= 0.5:
            g1_ok = False
            g1_notes.append(f"{k}: dt/dt_th_max={st['ratio']:.3f} >= 0.5")
    gates["1_griffith_and_stability"] = {"pass": g1_ok, "notes": g1_notes}

    # 2. Uncracked thermoelastic field (uncracked_62k)
    u = results.get("uncracked_62k")
    b = results.get("delta_3p0")
    if u and u["profile"]:
        tl2 = u["profile"]["temp_l2_rel"]
        sl2 = u["profile"]["stress_l2_rel"]
        ok = (tl2 is not None and tl2 <= 0.05) and (sl2 is not None and sl2 <= 0.10)
        gates["2_preonset_thermoelastic_field"] = {
            "pass": ok,
            "temp_l2_rel": tl2,
            "stress_l2_rel": sl2,
        }
    else:
        gates["2_preonset_thermoelastic_field"] = {"pass": False, "notes": ["missing uncracked_62k profile"]}

    # 3. Threshold bracket (subcrit_20k vs delta_3p0)
    sub = results.get("subcrit_20k")
    if sub and b:
        sub_dormant = (sub["final_tip_x"] <= A0 + 2.0 * sub["dx"]) and (sub["onset_sim"] is None)
        base_prop = (
            b["onset_sim"] is not None
            and b["onset_sim"] > 0.0
            and b["advance"] >= 0.003
            and b["monotone"]
            and b["prop_speed"] is not None
            and 0.0 < b["prop_speed"] < cr
            and b["field"].get("on_plane_frac", 0.0) >= 0.60
            and b["max_damage_far"] < 0.05
        )
        gates["3_threshold_bracket"] = {
            "pass": sub_dormant and base_prop,
            "sub_dormant": sub_dormant,
            "sub_final_tip_x": sub["final_tip_x"],
            "base_advance_mm": b["advance"] * 1e3,
            "base_speed": b["prop_speed"],
            "base_on_plane_frac": b["field"].get("on_plane_frac"),
            "base_max_damage_far": b["max_damage_far"],
        }
    else:
        gates["3_threshold_bracket"] = {"pass": False, "notes": ["missing subcrit_20k or delta_3p0"]}

    # 4. Analytical onset time & severity scaling (delta_3p0 vs high_72k)
    hi = results.get("high_72k")
    if b and hi and b["onset_sim"] is not None and hi["onset_sim"] is not None:
        err_base = abs(b["onset_rel_err"])
        err_high = abs(hi["onset_rel_err"])
        earlier = hi["onset_sim"] < b["onset_sim"]
        ok = earlier and err_base <= 0.35 and err_high <= 0.35
        gates["4_onset_time_and_severity_scaling"] = {
            "pass": ok,
            "t_onset_62k_us": b["onset_sim"] * 1e6,
            "t_ref_62k_us": b["onset_ref"] * 1e6,
            "err_62k": b["onset_rel_err"],
            "t_onset_72k_us": hi["onset_sim"] * 1e6,
            "t_ref_72k_us": hi["onset_ref"] * 1e6,
            "err_72k": hi["onset_rel_err"],
            "earlier": earlier,
        }
    else:
        gates["4_onset_time_and_severity_scaling"] = {"pass": False, "notes": ["missing onset"]}

    # 5. delta-convergence (delta_4p5, delta_3p0, delta_2p25)
    d_keys = ["delta_4p5", "delta_3p0", "delta_2p25"]
    if all(k in results for k in d_keys):
        ds = [results[k] for k in d_keys]
        all_prop = all(
            r["onset_sim"] is not None
            and r["advance"] >= 0.003
            and r["monotone"]
            and r["prop_speed"] is not None
            and 0.0 < r["prop_speed"] < cr
            for r in ds
        )
        tl2s = [r["profile"].get("temp_l2_rel") for r in ds]
        t_mono = all(v is not None for v in tl2s) and (tl2s[0] >= tl2s[1] >= tl2s[2])
        finest_onset_err = abs(ds[2]["onset_rel_err"]) if ds[2]["onset_rel_err"] is not None else 1.0
        finest_pair_diff = (
            abs(ds[2]["onset_sim"] - ds[1]["onset_sim"]) / ds[1]["onset_sim"]
            if (ds[1]["onset_sim"] and ds[2]["onset_sim"])
            else 1.0
        )
        bw_ok = ds[2]["band_width"] <= ds[0]["band_width"] + 0.5 * ds[0]["dx"]
        ok = all_prop and t_mono and (finest_onset_err <= 0.25 or finest_pair_diff <= 0.25) and bw_ok
        gates["5_delta_convergence"] = {
            "pass": ok,
            "all_prop": all_prop,
            "temp_l2_ladder": tl2s,
            "temp_monotone": t_mono,
            "onset_us_ladder": [r["onset_sim"] * 1e6 if r["onset_sim"] else None for r in ds],
            "finest_onset_err": finest_onset_err,
            "finest_pair_diff": finest_pair_diff,
            "band_width_mm_ladder": [r["band_width"] * 1e3 for r in ds],
            "bw_ok": bw_ok,
        }
    else:
        gates["5_delta_convergence"] = {"pass": False, "notes": ["missing delta rungs"]}

    # 6. m-convergence (m_2, delta_3p0, m_4)
    m_keys = ["m_2", "delta_3p0", "m_4"]
    if all(k in results for k in m_keys):
        ms = [results[k] for k in m_keys]
        all_prop = all(
            r["onset_sim"] is not None
            and r["advance"] >= 0.003
            and r["monotone"]
            and r["prop_speed"] is not None
            and 0.0 < r["prop_speed"] < cr
            for r in ms
        )
        g0_m4_err = ms[2]["griffith"].get("rel_err", 1.0)
        finest_pair_diff = (
            abs(ms[2]["onset_sim"] - ms[1]["onset_sim"]) / ms[1]["onset_sim"]
            if (ms[1]["onset_sim"] and ms[2]["onset_sim"])
            else 1.0
        )
        ok = all_prop and g0_m4_err <= 0.05 and finest_pair_diff <= 0.20
        gates["6_m_convergence"] = {
            "pass": ok,
            "all_prop": all_prop,
            "g0_m4_err": g0_m4_err,
            "onset_us_ladder": [r["onset_sim"] * 1e6 if r["onset_sim"] else None for r in ms],
            "finest_pair_diff": finest_pair_diff,
        }
    else:
        gates["6_m_convergence"] = {"pass": False, "notes": ["missing m rungs"]}

    return gates


def make_plots(results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=150)

    # Panel A: Uncracked T(x) and sigma_yy(x) at t = 10 us (uncracked_62k)
    ax = axes[0, 0]
    u = results.get("uncracked_62k")
    if u and u["profile"]:
        p = u["profile"]
        x_mm = [x * 1e3 for x in p["x"]]
        ax.plot(x_mm, p["T_exact"], "k-", lw=2.0, label="Carslaw–Jaeger $T(x)$")
        ax.plot(x_mm, p["T_sim"], "o", ms=3.5, color="#1f77b4", label="PD $T(x)$ ($\\delta=3$ mm, $m=3$)")
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("Temperature $T$ [K]", color="#1f77b4")
        ax.tick_params(axis="y", labelcolor="#1f77b4")
        ax2 = ax.twinx()
        ax2.plot(x_mm, [s / 1e6 for s in p["sigma_exact"]], "k--", lw=1.6, label="Exact $\\sigma_{yy}(x)$")
        ax2.plot(x_mm, [s / 1e6 for s in p["sigma_sim"]], "s", ms=3.0, color="#d62728", alpha=0.8, label="PD virial $\\sigma_{yy}$")
        ax2.set_ylabel("Thermoelastic stress $\\sigma_{yy}$ [MPa]", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
        ax.axvline(A0 * 1e3, color="gray", ls=":", lw=1.2)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    ax.set_title("(a) Uncracked temperature & stress ($t = 10\\,\\mu$s, $\\Delta T = 62$ K)")
    ax.grid(alpha=0.25)

    # Panel B: Analytical K_I(a0, t) / K_Ic and simulated onset markers
    ax = axes[0, 1]
    kic = ref.fracture_toughness(YOUNGS, NU, G0)
    ts_us = [i * 0.5 for i in range(1, 169)]
    for dT, col, lbl in [
        (DT_HIGH, "#d62728", "$\\Delta T = 72$ K (high severity)"),
        (DT_BASE, "#1f77b4", "$\\Delta T = 62$ K (baseline)"),
        (DT_SUB, "#2ca02c", "$\\Delta T = 20$ K (sub-critical)"),
    ]:
        ki_rat = [
            ref.stress_intensity_factor(
                A0, t * 1e-6, SLAB_X, SLAB_Y, KAPPA, YOUNGS, NU, ALPHA, dT,
                include_periodic_shielding=True,
            ) / kic
            for t in ts_us
        ]
        ax.plot(ts_us, ki_rat, color=col, lw=2.0, label=lbl)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="$K_I / K_{Ic} = 1$")
    for key, col, mk in [("high_72k", "#d62728", "D"), ("delta_3p0", "#1f77b4", "o")]:
        r = results.get(key)
        if r and r["onset_sim"] is not None:
            ax.plot(r["onset_sim"] * 1e6, 1.0, mk, color=col, ms=8, mec="k", zorder=5)
    ax.set_xlabel("Time $t$ [$\\mu$s]")
    ax.set_ylabel("$K_I(a_0, t) / K_{Ic}$")
    ax.set_title("(b) Analytical $K_I(a_0, t) / K_{Ic}$ & simulated onset")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Crack tip trajectories across delta-ladder and threshold bracket
    ax = axes[1, 0]
    styles = [
        ("delta_4p5", "#ff7f0e", "--", "$\\delta=4.5$ mm ($m=3$)"),
        ("delta_3p0", "#1f77b4", "-", "$\\delta=3.0$ mm ($m=3$)"),
        ("delta_2p25", "#9467bd", "-", "$\\delta=2.25$ mm ($m=3$)"),
        ("high_72k", "#d62728", "-.", "$\\Delta T=72$ K ($\\delta=3$ mm)"),
        ("subcrit_20k", "#2ca02c", ":", "$\\Delta T=20$ K (dormant)"),
    ]
    for k, col, ls, lbl in styles:
        r = results.get(k)
        if r and r["trajectory"]:
            ts = [p[0] * 1e6 for p in r["trajectory"]]
            xs = [p[1] * 1e3 for p in r["trajectory"]]
            ax.plot(ts, xs, color=col, ls=ls, lw=1.8, label=lbl)
    ax.axhline(A0 * 1e3, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Time $t$ [$\\mu$s]")
    ax.set_ylabel("Crack tip $x_{\\mathrm{tip}}$ [mm]")
    ax.set_title("(c) Crack-tip advance ($\\delta$-ladder & severity bracket)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: delta- and m-convergence of onset time vs analytical reference
    ax = axes[1, 1]
    t_ref_40 = ref.onset_time(A0, SLAB_X, SLAB_Y, KAPPA, YOUNGS, NU, ALPHA, G0, DT_BASE, True) * 1e6
    d_keys = ["delta_4p5", "delta_3p0", "delta_2p25"]
    if all(k in results and results[k]["onset_sim"] for k in d_keys):
        ds = [results[k]["delta"] * 1e3 for k in d_keys]
        ts = [results[k]["onset_sim"] * 1e6 for k in d_keys]
        ax.plot(ds, ts, "o-", color="#1f77b4", lw=2.0, ms=7, label="$\\delta$-ladder ($m=3$)")
    m_keys = ["m_2", "delta_3p0", "m_4"]
    if all(k in results and results[k]["onset_sim"] for k in m_keys):
        ms_x = [3.0 + (results[k]["m"] - 3) * 0.12 for k in m_keys]
        ts_m = [results[k]["onset_sim"] * 1e6 for k in m_keys]
        ax.plot(ms_x, ts_m, "s--", color="#d62728", lw=1.6, ms=6.5, label="$m$-ladder ($\\delta=3$ mm, $m=2,3,4$)")
    ax.axhline(t_ref_40, color="k", ls="--", lw=1.5, label=f"Analytical $t_{{\\mathrm{{onset}}}}^* = {t_ref_40:.1f}\\,\\mu$s")
    ax.axhspan(0.75 * t_ref_40, 1.25 * t_ref_40, color="gray", alpha=0.12, label="$\\pm 25\\%$ band")
    ax.set_xlabel("Horizon $\\delta$ [mm] ($m$-ladder offset near 3 mm)")
    ax.set_ylabel("Crack-onset time $t_{\\mathrm{onset}}$ [$\\mu$s]")
    ax.set_title("(d) $\\delta$- and $m$-convergence of crack-onset time")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_png = os.path.join(PLOT_DIR, "thermal_shock_convergence.png")
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[sweep] wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", help="Run a single case by name")
    ap.add_argument("--group", choices=["delta", "m", "checks"], help="Run one group")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--max-secs", type=float, default=900.0)
    args = ap.parse_args()

    cases = build_cases(args.max_secs)

    if args.plot_only:
        data = json.load(open(REPORT_JSON))
        make_plots(data["cases"])
        return 0

    if not args.analyze_only:
        if args.case:
            selected = [args.case]
        elif args.group:
            selected = [k for k, v in cases.items() if v["group"] == args.group]
        else:
            selected = list(cases.keys())
        built = args.no_build
        for name in selected:
            rc = run_case(name, cases[name], build=not built)
            built = True
            if rc != 0:
                print(f"[sweep] ERROR: case {name} failed with rc={rc}", file=sys.stderr)
                return rc
        if args.case or args.group:
            return 0

    results = {}
    for name, c in cases.items():
        r = parse_case(name, c)
        if r is not None:
            results[name] = r

    gates = evaluate_gates(results)
    all_pass = all(g["pass"] for g in gates.values())
    report = {
        "overall_pass": all_pass,
        "reference": {
            "K_Ic_MPa_sqrt_m": ref.fracture_toughness(YOUNGS, NU, G0) / 1e6,
            "dT_c_periodic_K": ref.critical_quench_dt(A0, SLAB_Y, YOUNGS, NU, ALPHA, G0, True),
            "dT_c_halfspace_K": ref.critical_quench_dt(A0, SLAB_Y, YOUNGS, NU, ALPHA, G0, False),
            "t_onset_62k_us": ref.onset_time(A0, SLAB_X, SLAB_Y, KAPPA, YOUNGS, NU, ALPHA, G0, DT_BASE, True) * 1e6,
            "t_onset_72k_us": ref.onset_time(A0, SLAB_X, SLAB_Y, KAPPA, YOUNGS, NU, ALPHA, G0, DT_HIGH, True) * 1e6,
            "c_R_m_s": ref.rayleigh_wave_speed(YOUNGS, NU, RHO),
            "c_L_m_s": ref.longitudinal_wave_speed(YOUNGS, NU, RHO),
        },
        "gates": gates,
        "cases": results,
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== THERMAL-SHOCK FRACTURE VALIDATION SUMMARY ===")
    for k, g in gates.items():
        status = "PASS" if g["pass"] else "FAIL"
        print(f"  [{status}] {k}: {g}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")

    if results:
        make_plots(results)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
