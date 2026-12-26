#!/usr/bin/env python3
"""Validation sweep, gate evaluator, and SVG plot generator for the
1:1 Al2O3 ceramic water-quench thermal-shock benchmark.

Replicates Shao et al. (2011) JACS 94(9):2804-2807 and Jiang et al. (2012)
Acta Mater. 60(11):4540-4550, comparing hierarchical crack spacing d(a) vs
penetration depth a against Bahr et al. (2010) JMPS & Bourdin et al. (2014) PRL.

Usage:
  python3 examples/pd_ceramic_water_quench/sweep.py                # full sweep
  python3 examples/pd_ceramic_water_quench/sweep.py --group checks # uncracked + subcrit
  python3 examples/pd_ceramic_water_quench/sweep.py --group quench # 280/380/480/580 K
  python3 examples/pd_ceramic_water_quench/sweep.py --group refine # dx=0.175 mm check
  python3 examples/pd_ceramic_water_quench/sweep.py --case quench_380k
  python3 examples/pd_ceramic_water_quench/sweep.py --analyze-only
  python3 examples/pd_ceramic_water_quench/sweep.py --plot-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
RUNS_DIR = SCRIPT_DIR / "runs"
PLOTS_DIR = SCRIPT_DIR / "plots"
REPORT_PATH = SCRIPT_DIR / "ceramic_quench_report.json"

sys.path.insert(0, str(SCRIPT_DIR))
import reference as ref  # noqa: E402


# Time-similarity scale factor S: k_sim = S * k_phys, h_sim = S * h_phys.
# Preserves Biot number Bi = h*H/k and Fourier number Fo = kappa*t/H^2 identically
# (t_phys = S * t_sim) while keeping t_th(H) ~ 270 * t_ac(H) (quasi-static).
TIME_SCALE = 2.0e4


@dataclass(frozen=True)
class CaseSpec:
    name: str
    group: str
    dT: float
    dx: float
    slab_x: float
    slab_y: float
    m_ratio: int
    steps: int
    dt: float
    damping: float
    fracture: bool
    noise_frac: float
    profile_time: float
    max_secs: float = 900.0

    @property
    def delta(self) -> float:
        return self.m_ratio * self.dx

    @property
    def slab_z(self) -> float:
        # 2*m + 1 planes in periodic z so a point's horizon never wraps onto itself.
        return (2 * self.m_ratio + 1) * self.dx


CASES: List[CaseSpec] = [
    CaseSpec(
        name="uncracked_380k",
        group="checks",
        dT=380.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=1200,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=False,
        noise_frac=0.0,
        profile_time=5.0e-6,
    ),
    CaseSpec(
        name="subcrit_40k",
        group="checks",
        dT=40.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=2500,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
    ),
    CaseSpec(
        name="quench_280k",
        group="quench",
        dT=280.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=4000,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
    ),
    CaseSpec(
        name="quench_380k",
        group="quench",
        dT=380.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=4000,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
    ),
    CaseSpec(
        name="quench_480k",
        group="quench",
        dT=480.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=4000,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
    ),
    CaseSpec(
        name="quench_580k",
        group="quench",
        dT=580.0,
        dx=0.000245,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=4000,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
    ),
    CaseSpec(
        name="refine_380k",
        group="refine",
        dT=380.0,
        dx=0.000175,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=5714,
        dt=3.5e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
        # Generous cap: gate 6 requires the full 5714 steps (t_sim = 20 us,
        # matched to quench_380k). A capped run is reported, never compared.
        max_secs=5400.0,
    ),
    # m-refinement of the fracture case at fixed horizon delta = H/6 = 0.8167 mm.
    # delta = 0.735 mm cannot be used: H/dx = 6.67 m is an integer only for m
    # divisible by 3. At delta = H/6, H/dx = 18 (m = 3) and 24 (m = 4) exactly.
    # Both run to t_sim = 20 us, matched to quench_380k.
    CaseSpec(
        name="mref3_380k",
        group="mrefine",
        dT=380.0,
        dx=0.0049 / 18.0,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=4000,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
        max_secs=5400.0,
    ),
    CaseSpec(
        name="mref4_380k",
        group="mrefine",
        dT=380.0,
        dx=0.0049 / 24.0,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=4,
        steps=5000,
        dt=4.0e-9,
        damping=2.5e5,
        fracture=True,
        noise_frac=0.05,
        profile_time=0.0,
        max_secs=5400.0,
    ),
    # Uncracked Robin thermoelastic field: delta-refinement at fixed m = 3
    # (delta = 0.735 -> 0.525 -> 0.3675 mm) and m-refinement at fixed
    # delta = H/6 = 0.8167 mm (m = 3 -> 4). Each dumps its profile at t_sim = 5 us
    # (dt divides 5 us exactly), the same Fo = 0.0369 as uncracked_380k.
    CaseSpec(
        name="uncracked_380k_d0525",
        group="converge",
        dT=380.0,
        dx=0.000175,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=1920,
        dt=3.125e-9,
        damping=2.5e5,
        fracture=False,
        noise_frac=0.0,
        profile_time=5.0e-6,
        max_secs=5400.0,
    ),
    CaseSpec(
        name="uncracked_380k_d03675",
        group="converge",
        dT=380.0,
        dx=0.0001225,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=2400,
        dt=2.5e-9,
        damping=2.5e5,
        fracture=False,
        noise_frac=0.0,
        profile_time=5.0e-6,
        max_secs=5400.0,
    ),
    CaseSpec(
        name="uncracked_380k_m3_d0817",
        group="converge",
        dT=380.0,
        dx=0.0049 / 18.0,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=3,
        steps=1200,
        dt=5.0e-9,
        damping=2.5e5,
        fracture=False,
        noise_frac=0.0,
        profile_time=5.0e-6,
        max_secs=5400.0,
    ),
    CaseSpec(
        name="uncracked_380k_m4_d0817",
        group="converge",
        dT=380.0,
        dx=0.0049 / 24.0,
        slab_x=0.0245,
        slab_y=0.0049,
        m_ratio=4,
        steps=1500,
        dt=4.0e-9,
        damping=2.5e5,
        fracture=False,
        noise_frac=0.0,
        profile_time=5.0e-6,
        max_secs=5400.0,
    ),
]

CASE_MAP = {c.name: c for c in CASES}


def write_case_config(spec: CaseSpec) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = RUNS_DIR / f"{spec.name}.toml"
    profile_csv = RUNS_DIR / f"{spec.name}_profile.csv"
    field_csv = RUNS_DIR / f"{spec.name}_field.csv"

    E = ref.ALUMINA["E"]
    nu = ref.ALUMINA["nu"]
    rho = ref.ALUMINA["rho"]
    alpha = ref.ALUMINA["alpha"]
    G_c = ref.ALUMINA["G_c"]
    k_sim = TIME_SCALE * ref.ALUMINA["k_phys"]
    h_sim = TIME_SCALE * ref.ALUMINA["h_phys"]
    c_p = ref.ALUMINA["c_p"]
    T_bath = ref.ALUMINA["T_bath"]
    T_0 = T_bath + spec.dT

    K = ref.bulk_modulus(E, nu)
    delta = spec.delta
    s0_line = (
        f"critical_stretch = {ref.lps_critical_stretch(G_c, K, delta):.16e}"
        if spec.fracture
        else "# elastic control (no bond breakage)"
    )
    pad = max(0.001, 2.0 * delta)
    bin_size = 1.2 * delta
    profile_rel = str(profile_csv.relative_to(REPO_ROOT)) if spec.profile_time > 0.0 else ""
    field_rel = str(field_csv.relative_to(REPO_ROOT))

    text = f"""# Auto-generated config for {spec.name}
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-pad!r}
x_high = {spec.slab_x + pad!r}
y_low = {-pad!r}
y_high = {spec.slab_y + pad!r}
z_low = 0.0
z_high = {spec.slab_z!r}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = {bin_size!r}
every = 1

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"
damage_weighted_volume = "reference"

[peri_thermal]
dim = 3
conductivity = {k_sim:.6e}
specific_heat = {c_p:.4f}
initial_temperature = {T_0:.4f}
reference_temperature = {T_0:.4f}
thermal_expansion = {alpha:.6e}
surface_correction = true
conduct_across_broken_bonds = true

[[peri_thermal.convective_layers]]
axis = 1
side = "low"
face = 0.0
depth = {spec.delta / 3.0!r}
heat_transfer_coeff = {h_sim:.6e}
ambient_temperature = {T_bath:.4f}
cell_size = {spec.dx!r}

[dev_soil_peri]
horizon = {delta!r}

[[dev_soil_peri.materials]]
name = "alumina"
youngs_mod = {E:.6e}
poisson_ratio = {nu:.4f}
density = {rho:.2f}
{s0_line}

[[dev_soil_peri.lattice]]
material = "alumina"
min = [0.0, 0.0, 0.0]
max = [{spec.slab_x!r}, {spec.slab_y!r}, {spec.slab_z!r}]
spacing = {spec.dx!r}

[ceramic_quench]
slab_x = {spec.slab_x!r}
slab_y = {spec.slab_y!r}
slab_z = {spec.slab_z!r}
dx = {spec.dx!r}
fracture_energy = {G_c:.4f}
crack_damage = 0.35
damping = {spec.damping:.6e}
eigenstrain_noise_frac = {spec.noise_frac:.6f}
noise_seed = 20120520
thermo = 200
profile_time = {spec.profile_time:.6e}
profile_csv = "{profile_rel}"
field_csv = "{field_rel}"
max_secs = {spec.max_secs:.1f}

[run]
steps = {spec.steps}
dt = {spec.dt:.6e}
thermo = 200
"""
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def parse_kv_line(line: str) -> Dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line))


def run_case(spec: CaseSpec, bin_path: Path) -> Dict[str, Any]:
    cfg_path = write_case_config(spec)
    log_path = RUNS_DIR / f"{spec.name}.log"
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(bin_path), str(cfg_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    wall = time.monotonic() - t0
    log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Case {spec.name} failed with rc={proc.returncode}:\n{proc.stderr[-800:]}")
    meta = {
        "host": os.environ.get("MAC_RUN_HOST", socket.gethostname()),
        "arch": f"{platform.machine()}-{platform.system().lower()}",
        "wall_secs": round(wall, 2),
    }
    meta_path = RUNS_DIR / f"{spec.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return parse_case_results(spec)


def parse_case_results(spec: CaseSpec) -> Dict[str, Any]:
    log_path = RUNS_DIR / f"{spec.name}.log"
    if not log_path.exists():
        return {"name": spec.name, "status": "missing"}
    text = log_path.read_text(encoding="utf-8")
    griffith: Dict[str, float] = {}
    stability: Dict[str, float] = {}
    summary: Dict[str, Any] = {}
    for line in text.splitlines():
        if line.startswith("GRIFFITH_CHECK"):
            kv = parse_kv_line(line)
            griffith = {k: float(v) for k, v in kv.items()}
        elif line.startswith("THERMAL_STABILITY"):
            kv = parse_kv_line(line)
            stability = {k: float(v) for k, v in kv.items()}
        elif line.startswith("SUMMARY"):
            kv = parse_kv_line(line)
            for k, v in kv.items():
                try:
                    summary[k] = float(v)
                except ValueError:
                    summary[k] = v

    meta_path = RUNS_DIR / f"{spec.name}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    res: Dict[str, Any] = {
        "name": spec.name,
        "group": spec.group,
        "dT": spec.dT,
        "dx_mm": spec.dx * 1e3,
        "delta_mm": spec.delta * 1e3,
        "m": spec.m_ratio,
        "slab_x_mm": spec.slab_x * 1e3,
        "slab_y_mm": spec.slab_y * 1e3,
        "fracture": spec.fracture,
        "griffith": griffith,
        "stability": stability,
        "summary": summary,
        "meta": meta,
        "steps_planned": spec.steps,
        "dt": spec.dt,
        # Physical end time actually reached (SUMMARY steps_run * dt) and
        # whether the run finished its planned step count (not a wall cap).
        "t_end_sim": float(summary.get("steps_run", 0.0)) * spec.dt,
        "completed": summary.get("stop_reason") == "steps_completed",
    }

    # Uncracked profile comparison against Carslaw & Jaeger Sec. 3.10 Robin solution
    profile_csv = RUNS_DIR / f"{spec.name}_profile.csv"
    if spec.profile_time > 0.0 and profile_csv.exists():
        ys, t_sim, s_sim = [], [], []
        t_dump = spec.profile_time
        with profile_csv.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    m = re.search(r"time=([0-9.eE+-]+)", line)
                    if m:
                        t_dump = float(m.group(1))
                    continue
                if line.startswith("y,"):
                    continue
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    ys.append(float(parts[0]))
                    t_sim.append(float(parts[1]))
                    s_sim.append(float(parts[2]))
        k_sim = TIME_SCALE * ref.ALUMINA["k_phys"]
        h_sim = TIME_SCALE * ref.ALUMINA["h_phys"]
        kappa_sim = k_sim / (ref.ALUMINA["rho"] * ref.ALUMINA["c_p"])
        T_bath = ref.ALUMINA["T_bath"]
        T_0 = T_bath + spec.dT
        t_ref, s_ref = ref.uncracked_slab_stress_xx(
            ys, t_dump, spec.slab_y, T_0, T_bath, kappa_sim, h_sim, k_sim,
            ref.ALUMINA["E"], ref.ALUMINA["nu"], ref.ALUMINA["alpha"],
        )
        t_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(t_sim, t_ref)) / max(len(ys), 1)) / spec.dT
        s_peak = max(abs(v) for v in s_ref) if s_ref else 1.0
        # Gated metric (pre-registered before the first run): sigma_xx L2 over
        # the interior dx <= y <= H - dx. A later revision of this sweep
        # switched the gated interior to delta <= y <= H - delta after the runs
        # had been seen, which turned gate 7's delta-stress condition from FAIL
        # into PASS. That was post-hoc loosening, so it was reverted: the
        # delta-interior value is reported only as an ungated diagnostic
        # (sigma_xx_l2_rel_delta_interior). The virial stress of rows within
        # one horizon of a face uses a truncated family; see README, gate 7.
        def _interior_l2(excl: float) -> float:
            idx = [k for k, y in enumerate(ys) if y >= excl and y <= spec.slab_y - excl]
            if not idx:
                return math.inf
            return math.sqrt(sum((s_sim[k] - s_ref[k]) ** 2 for k in idx) / len(idx)) / s_peak

        s_l2 = _interior_l2(spec.dx)
        s_l2_delta = _interior_l2(spec.delta)
        res["profile_check"] = {
            "time_sim": t_dump,
            "time_phys": t_dump * TIME_SCALE,
            "T_l2_rel": t_l2,
            "sigma_xx_l2_rel": s_l2,
            "sigma_xx_l2_rel_delta_interior": s_l2_delta,
            "sigma_xx_peak_mpa": s_peak * 1e-6,
        }

    # Crack-network extraction from final mid-thickness field CSV
    field_csv = RUNS_DIR / f"{spec.name}_field.csv"
    if field_csv.exists():
        stats = ref.analyze_crack_network(
            field_csv, spec.slab_x, spec.slab_y, spec.dx, crack_damage=0.45
        )
        res["crack_network"] = {
            "n_surface_cracks": stats.n_surface_cracks,
            "n_deep_cracks": stats.n_deep_cracks,
            "mean_surface_spacing_mm": (
                stats.mean_surface_spacing_mm if math.isfinite(stats.mean_surface_spacing_mm) else None
            ),
            "deep_spacing_mm": (
                stats.deep_spacing_mm if math.isfinite(stats.deep_spacing_mm) else None
            ),
            "coarsening_ratio": stats.coarsening_ratio,
            "max_depth_mm": stats.max_depth_mm,
            "mean_depth_mm": stats.mean_depth_mm,
            "eff_length_mm": stats.eff_length_mm,
            "depths_mm": [round(d, 3) for d in stats.depths_mm],
            "profile_a_mm": [round(a, 3) for a in stats.profile_a_mm],
            "profile_n_cracks": stats.profile_n_cracks,
            "profile_spacing_mm": [
                round(d, 3) if math.isfinite(d) else None for d in stats.profile_spacing_mm
            ],
        }
    return res


def evaluate_gates(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    gates: List[Dict[str, Any]] = []
    H_mm = ref.ALUMINA["H"] * 1e3

    # Gate 1: Griffith fracture energy & explicit thermal stability
    g1_ok = True
    g1_notes = []
    for name, r in results.items():
        if r.get("status") == "missing":
            g1_ok = False
            g1_notes.append(f"{name}: missing")
            continue
        stab = r.get("stability", {})
        ratio = stab.get("ratio", math.inf)
        if ratio >= 0.5:
            g1_ok = False
            g1_notes.append(f"{name}: dt/dt_th={ratio:.3f} >= 0.5")
        if r.get("fracture"):
            g = r.get("griffith", {})
            g_an = g.get("G0_analytic", 0.0)
            g_tg = g.get("G0_target", 42.47)
            g_me = g.get("G0_measured", 0.0)
            if abs(g_an - g_tg) / g_tg >= 1e-6:
                g1_ok = False
                g1_notes.append(f"{name}: G0_analytic err")
            if abs(g_me - g_tg) / g_tg > 0.15:
                g1_ok = False
                g1_notes.append(f"{name}: G0_meas={g_me:.2f} (>15% off {g_tg})")
    gates.append({
        "id": 1,
        "name": "Griffith energy & explicit thermal stability",
        "pass": g1_ok,
        "detail": "; ".join(g1_notes) if g1_notes else "all G0 and dt/dt_th < 0.5 within band",
    })

    # Gate 2: Uncracked convective thermoelastic field
    u = results.get("uncracked_380k", {})
    pc = u.get("profile_check", {})
    t_l2 = pc.get("T_l2_rel", math.inf)
    s_l2 = pc.get("sigma_xx_l2_rel", math.inf)
    g2_ok = (t_l2 <= 0.05) and (s_l2 <= 0.15)
    gates.append({
        "id": 2,
        "name": "Uncracked convective thermoelastic field (Carslaw-Jaeger Sec. 3.10)",
        "pass": g2_ok,
        "detail": f"T L2={t_l2*100:.2f}% (<=5%), sigma_xx L2={s_l2*100:.2f}% (<=15%)",
    })

    # Gate 3: Threshold bracket & finite-size arrest
    sub = results.get("subcrit_40k", {})
    sub_dmg = sub.get("summary", {}).get("max_damage", math.inf)
    sub_ok = sub_dmg == 0.0
    quench_names = ["quench_280k", "quench_380k", "quench_480k", "quench_580k"]
    q_arrest_ok = True
    q_notes = [f"subcrit_40k max_damage={sub_dmg:.4f}"]
    for qn in quench_names:
        cn = results.get(qn, {}).get("crack_network", {})
        ns = cn.get("n_surface_cracks", 0)
        md = cn.get("max_depth_mm", 0.0)
        if ns < 3 or md <= 0.0 or md >= H_mm:
            q_arrest_ok = False
        q_notes.append(f"{qn}: n_surf={ns}, a_max={md:.2f}mm")
    gates.append({
        "id": 3,
        "name": "Threshold bracket & finite-size crack arrest (0 < a_max < H)",
        "pass": sub_ok and q_arrest_ok,
        "detail": "; ".join(q_notes),
    })

    # Gate 4: Jiang (2012) & Shao (2011) dT-scaling (crack density & penetration depth)
    cn280 = results.get("quench_280k", {}).get("crack_network", {})
    cn380 = results.get("quench_380k", {}).get("crack_network", {})
    cn480 = results.get("quench_480k", {}).get("crack_network", {})
    cn580 = results.get("quench_580k", {}).get("crack_network", {})
    n_seq = [cn.get("n_surface_cracks", 0) for cn in (cn280, cn380, cn480, cn580)]
    d_seq = [cn.get("mean_surface_spacing_mm") or math.inf for cn in (cn280, cn380, cn480, cn580)]
    a_seq = [cn.get("max_depth_mm", 0.0) for cn in (cn280, cn380, cn480, cn580)]
    g4_ok = (
        n_seq[-1] > n_seq[0]
        and d_seq[-1] < d_seq[0]
        and a_seq[-1] > a_seq[0]
        and a_seq[2] >= a_seq[0]
    )
    gates.append({
        "id": 4,
        "name": "Qualitative dT trend (spacing decreases, depth increases); direction only, measured values are gates 9-10",
        "pass": g4_ok,
        "detail": (
            f"n_surf={n_seq}, d_surf_mm={[round(x, 2) for x in d_seq]}, "
            f"a_max_mm={[round(x, 2) for x in a_seq]}"
        ),
    })

    # Gate 5: Hierarchical crack coarsening / selective arrest (period doubling)
    ratios = [
        (qn, results.get(qn, {}).get("crack_network", {}).get("coarsening_ratio", 0.0))
        for qn in ("quench_380k", "quench_480k", "quench_580k")
    ]
    g5_ok = all(r > 1.25 for _, r in ratios)
    gates.append({
        "id": 5,
        "name": "Hierarchical selective arrest / coarsening (d_deep / d_surf > 1.25)",
        "pass": g5_ok,
        "detail": ", ".join(f"{qn}: {r:.2f}x" for qn, r in ratios),
    })

    def _refinement_gate(gid: int, name: str, fine: str, coarse: str) -> Dict[str, Any]:
        """Fracture refinement gate: fine vs coarse case at the SAME physical
        time. A run stopped by its wall-clock cap is WITHHELD, never compared."""
        rf = results.get(fine, {})
        rc = results.get(coarse, {})
        if rf.get("status") == "missing" or rc.get("status") == "missing":
            return {"id": gid, "name": name, "pass": False, "status": "WITHHELD",
                    "detail": f"{fine} or {coarse} not run"}
        tf, tc = rf.get("t_end_sim", 0.0), rc.get("t_end_sim", 0.0)
        dt_tol = max(rf.get("dt", 0.0), rc.get("dt", 0.0))
        if not (rf.get("completed") and rc.get("completed")) or abs(tf - tc) > dt_tol:
            return {"id": gid, "name": name, "pass": False, "status": "WITHHELD",
                    "detail": (f"not at matched physical time: {fine} t={tf*1e6:.3f} us "
                               f"({rf.get('summary', {}).get('stop_reason')}), {coarse} "
                               f"t={tc*1e6:.3f} us ({rc.get('summary', {}).get('stop_reason')})")}
        cf = rf.get("crack_network", {})
        cc = rc.get("crack_network", {})
        f_ns = cf.get("n_surface_cracks", 0)
        f_cr = cf.get("coarsening_ratio", 0.0)
        f_am = cf.get("max_depth_mm", 0.0)
        c_am = cc.get("max_depth_mm", 0.0)
        diff = abs(f_am - c_am) / c_am if c_am > 0.0 else math.inf
        ok = (f_ns >= 3) and (f_cr > 1.25) and (0.0 < f_am < H_mm) and (diff <= 0.35)
        return {
            "id": gid, "name": name, "pass": ok, "status": "PASS" if ok else "FAIL",
            "detail": (
                f"t_sim={tf*1e6:.3f} vs {tc*1e6:.3f} us; {fine}: n_surf={f_ns}, "
                f"d_surf={cf.get('mean_surface_spacing_mm') or float('nan'):.2f}mm, "
                f"coarsening={f_cr:.2f}x, a_max={f_am:.2f}mm; {coarse}: "
                f"n_surf={cc.get('n_surface_cracks', 0)}, "
                f"d_surf={cc.get('mean_surface_spacing_mm') or float('nan'):.2f}mm, "
                f"coarsening={cc.get('coarsening_ratio', 0.0):.2f}x, a_max={c_am:.2f}mm "
                f"(a_max diff={diff*100:.1f}%, <=35%)"
            ),
        }

    # Gate 6: delta-refinement at fixed m = 3 (refine_380k vs quench_380k),
    # compared only at matched t_sim = 20 us.
    gates.append(_refinement_gate(
        6, "Horizon refinement at matched t_sim (dx=0.175 vs 0.245 mm, m=3, dT=380 K)",
        "refine_380k", "quench_380k"))

    # Gate 7: uncracked Robin thermoelastic field under delta- and m-refinement.
    # Bands (set before running): every case within the gate-2 bands; T and
    # sigma_xx L2 errors strictly decrease as delta shrinks at m = 3; the T
    # error does not increase from m = 3 to m = 4 at fixed delta = H/6.
    d_series = ["uncracked_380k", "uncracked_380k_d0525", "uncracked_380k_d03675"]
    m_series = ["uncracked_380k_m3_d0817", "uncracked_380k_m4_d0817"]
    pcs = {n: results.get(n, {}).get("profile_check") for n in d_series + m_series}
    if any(v is None for v in pcs.values()):
        miss = [n for n, v in pcs.items() if v is None]
        gates.append({"id": 7, "name": "Uncracked Robin field delta- and m-convergence",
                      "pass": False, "status": "WITHHELD", "detail": f"missing: {miss}"})
    else:
        eT = [pcs[n]["T_l2_rel"] for n in d_series]
        eS = [pcs[n]["sigma_xx_l2_rel"] for n in d_series]
        mT = [pcs[n]["T_l2_rel"] for n in m_series]
        mS = [pcs[n]["sigma_xx_l2_rel"] for n in m_series]
        deltas = [results[n]["delta_mm"] for n in d_series]
        in_band = all(pcs[n]["T_l2_rel"] <= 0.05 and pcs[n]["sigma_xx_l2_rel"] <= 0.15 for n in pcs)
        d_mono = all(eT[i + 1] < eT[i] and eS[i + 1] < eS[i] for i in range(len(eT) - 1))
        m_ok = mT[1] <= mT[0]
        orders = [math.log(eT[i] / eT[i + 1]) / math.log(deltas[i] / deltas[i + 1])
                  for i in range(len(eT) - 1)]
        ok = in_band and d_mono and m_ok
        gates.append({
            "id": 7, "name": "Uncracked Robin field delta- and m-convergence",
            "pass": ok, "status": "PASS" if ok else "FAIL",
            "detail": (
                f"m=3, delta={deltas} mm: T L2={[round(100*e, 3) for e in eT]}% "
                f"(observed order {[round(o, 2) for o in orders]}), sigma L2="
                f"{[round(100*e, 3) for e in eS]}%; delta=0.817 mm, m=3->4: T L2="
                f"{[round(100*e, 3) for e in mT]}%, sigma L2={[round(100*e, 3) for e in mS]}% "
                f"(sigma L2 over dx-interior, gated; ungated delta-interior diagnostic: "
                f"{[round(100*pcs[n].get('sigma_xx_l2_rel_delta_interior', math.nan), 3) for n in d_series + m_series]}%)"
            ),
        })

    # Gate 8: m-refinement of the fracture case at fixed delta = H/6.
    gates.append(_refinement_gate(
        8, "m-refinement at matched t_sim (m=4 vs m=3 at delta=0.817 mm, dT=380 K)",
        "mref4_380k", "mref3_380k"))

    # Gates 9 and 10: quantitative comparison with the water-quench experiments.
    # Experimental numbers (see reference.py EXPERIMENT_*):
    #   Jiang et al. (2012) as tabulated by its co-authors Li, Song & Jiang
    #   (ICF13, 2013) Tables 2-3: mean surface crack spacing s and mean
    #   longest-crack length p, both normalised by the 5 mm semi-width.
    #   Shao et al. (2011) Table I: mean depth a/H (H = 9.8 mm plate width) of
    #   "long" cracks (a/H > 0.3), with its standard deviation.
    # Bands (fixed before these gates were first evaluated):
    #   gate 9: depth. a_max within 16% of Jiang p at every dT (16% = 2x the
    #     largest relative s.d. in Shao Table I, 0.029/0.366); mean depth of
    #     model cracks deeper than 0.3*9.8 mm within 2 s.d. of Shao's mean at
    #     each dT where Shao reports one.
    #   gate 10: spacing. d_surf within a factor 1.5 of Jiang s at every dT
    #     (no experimental scatter is reported for s).
    exp_dts = [280, 380, 480, 580]
    g9_ok, g9_notes, g10_ok, g10_notes = True, [], True, []
    for dt_k in exp_dts:
        cn = results.get(f"quench_{dt_k}k", {}).get("crack_network")
        if not cn:
            g9_ok = g10_ok = False
            g9_notes.append(f"dT={dt_k}: missing")
            continue
        p_exp = ref.EXPERIMENT_JIANG2012_LONGEST_MM[dt_k]
        a_max = cn.get("max_depth_mm", 0.0)
        e = a_max / p_exp - 1.0
        ok = abs(e) <= 0.16
        g9_ok &= ok
        g9_notes.append(f"dT={dt_k}: a_max={a_max:.2f} vs Jiang p={p_exp:.2f} mm ({e*100:+.1f}%, {'ok' if ok else 'OUT'})")
        if dt_k in ref.EXPERIMENT_SHAO2011_LONG_CRACK:
            m_ah, sd_ah = ref.EXPERIMENT_SHAO2011_LONG_CRACK[dt_k]
            long_cut = 0.3 * ref.EXPERIMENT_PLATE_WIDTH_MM
            longs = [a for a in cn.get("depths_mm", []) if a > long_cut]
            if longs:
                a_mod = sum(longs) / len(longs) / ref.EXPERIMENT_PLATE_WIDTH_MM
                ok2 = abs(a_mod - m_ah) <= 2.0 * sd_ah
                g9_notes.append(f"long-crack a/H={a_mod:.3f} (n={len(longs)}) vs Shao {m_ah:.3f}+-{sd_ah:.3f} ({'ok' if ok2 else 'OUT'})")
            else:
                ok2 = False
                g9_notes.append(f"no model crack deeper than {long_cut:.2f} mm vs Shao {m_ah:.3f} (OUT)")
            g9_ok &= ok2
        s_exp = ref.EXPERIMENT_JIANG2012_SPACING_MM[dt_k]
        d_s = cn.get("mean_surface_spacing_mm") or math.inf
        ratio = d_s / s_exp
        ok3 = (1.0 / 1.5) <= ratio <= 1.5
        g10_ok &= ok3
        g10_notes.append(f"dT={dt_k}: d_surf={d_s:.2f} vs Jiang s={s_exp:.2f} mm ({ratio:.2f}x, {'ok' if ok3 else 'OUT'})")
    rcn = results.get("refine_380k", {}).get("crack_network")
    if rcn:
        g10_notes.append(
            f"(not gated) refine_380k delta=0.525 mm: d_surf={rcn.get('mean_surface_spacing_mm') or math.inf:.2f} mm "
            f"({(rcn.get('mean_surface_spacing_mm') or math.inf) / ref.EXPERIMENT_JIANG2012_SPACING_MM[380]:.2f}x)"
        )
    gates.append({"id": 9, "name": "Crack penetration depth vs Jiang 2012 / Shao 2011 experiments",
                  "pass": g9_ok, "detail": "; ".join(g9_notes)})
    gates.append({"id": 10, "name": "Surface crack spacing vs Jiang 2012 experiment",
                  "pass": g10_ok, "detail": "; ".join(g10_notes)})

    for g in gates:
        g.setdefault("status", "PASS" if g["pass"] else "FAIL")
    n_pass = sum(1 for g in gates if g["pass"])
    return {
        "overall_pass": n_pass == len(gates),
        "passed": n_pass,
        "total": len(gates),
        "gates": gates,
    }


def _svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _damage_color(d: float) -> str:
    """Maps damage in [0, 1] to a clean blue -> amber -> crimson color scale."""
    d = max(0.0, min(1.0, d))
    if d < 0.15:
        return "#eef2f7"
    if d < 0.35:
        t = (d - 0.15) / 0.20
        r = int(238 + t * (245 - 238))
        g = int(242 + t * (196 - 242))
        b = int(247 + t * (105 - 247))
        return f"#{r:02x}{g:02x}{b:02x}"
    t = (d - 0.35) / 0.65
    r = int(230 - t * 65)
    g = int(120 - t * 105)
    b = int(40 - t * 25)
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_crack_patterns_svg(report: Dict[str, Any]) -> Path:
    """Generates a 4-panel SVG showing emergent hierarchical crack patterns
    across dT = 280, 380, 480, 580 K (analogous to Jiang 2012 / Shao 2011)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "ceramic_quench_crack_patterns.svg"
    cases = ["quench_280k", "quench_380k", "quench_480k", "quench_580k"]
    W, H_svg = 920, 620
    margin_l, margin_r = 68, 28
    panel_w = W - margin_l - margin_r
    panel_h = 112
    gap = 30
    top0 = 54

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H_svg}" viewBox="0 0 {W} {H_svg}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="460" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111">'
        'Al2O3 Water-Quench Hierarchical Crack Patterns vs Quench Severity (Shao 2011 / Jiang 2012)</text>',
    ]

    for idx, cname in enumerate(cases):
        spec = CASE_MAP[cname]
        r = report["cases"].get(cname, {})
        cn = r.get("crack_network", {})
        y0 = top0 + idx * (panel_h + gap)
        # Panel title
        title = (
            f"dT = {int(spec.dT)} K  |  n_surf = {cn.get('n_surface_cracks', 0)}, "
            f"d_surf = {cn.get('mean_surface_spacing_mm') or 0:.2f} mm, "
            f"d_deep = {cn.get('deep_spacing_mm') or 0:.2f} mm "
            f"({cn.get('coarsening_ratio', 1.0):.2f}x), "
            f"a_max = {cn.get('max_depth_mm', 0.0):.2f} mm"
        )
        elems.append(
            f'<text x="{margin_l}" y="{y0 - 7}" font-family="sans-serif" font-size="12" fill="#222">'
            f'{_svg_escape(title)}</text>'
        )
        elems.append(
            f'<rect x="{margin_l}" y="{y0}" width="{panel_w}" height="{panel_h}" '
            f'fill="#eef2f7" stroke="#333" stroke-width="1"/>'
        )

        field_csv = RUNS_DIR / f"{cname}_field.csv"
        if field_csv.exists():
            xs, ys, _ts, ds = ref.load_field_csv(field_csv)
            if xs:
                x_min, y_min = min(xs), min(ys)
                nx = int(round((max(xs) - x_min) / spec.dx)) + 1
                ny = int(round((max(ys) - y_min) / spec.dx)) + 1
                cw = panel_w / nx
                ch = panel_h / ny
                for x, y, d in zip(xs, ys, ds):
                    if d < 0.15:
                        continue
                    c = int(round((x - x_min) / spec.dx))
                    row = int(round((y - y_min) / spec.dx))
                    # y = 0 (quenched face) at bottom of panel, y = H (midplane) at top
                    px = margin_l + c * cw
                    py = y0 + panel_h - (row + 1) * ch
                    elems.append(
                        f'<rect x="{px:.2f}" y="{py:.2f}" width="{cw + 0.4:.2f}" height="{ch + 0.4:.2f}" '
                        f'fill="{_damage_color(d)}"/>'
                    )
        # Y-axis labels (0 and H=4.9 mm)
        elems.append(
            f'<text x="{margin_l - 8}" y="{y0 + panel_h}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#444">0</text>'
        )
        elems.append(
            f'<text x="{margin_l - 8}" y="{y0 + 10}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#444">4.9</text>'
        )
        elems.append(
            f'<text x="16" y="{y0 + panel_h / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#444" '
            f'transform="rotate(-90 16 {y0 + panel_h / 2:.1f})">y [mm]</text>'
        )

    # Bottom X-axis label
    yb = top0 + 4 * (panel_h + gap) - gap + 18
    elems.append(
        f'<text x="{margin_l + panel_w / 2:.1f}" y="{yb}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#222">'
        f'x along quenched face [0 to 24.5 mm] (bottom = quenched face y=0, top = symmetry midplane y=4.9 mm)</text>'
    )
    elems.append("</svg>")
    out.write_text("\n".join(elems), encoding="utf-8")
    return out


def generate_scaling_summary_svg(report: Dict[str, Any]) -> Path:
    """Generates a 3-panel quantitative summary SVG:
    (a) Uncracked T(y) & sigma_xx(y) vs Carslaw & Jaeger Sec. 3.10 Robin reference;
    (b) Hierarchical spacing d(a) vs depth a compared against Bahr (2010) / Bourdin (2014);
    (c) Surface crack spacing & max penetration depth vs quench delta-T (Jiang 2012 / Shao 2011).
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "ceramic_quench_scaling.svg"
    W, H_svg = 1140, 390
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H_svg}" viewBox="0 0 {W} {H_svg}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="570" y="26" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold" fill="#111">'
        'Al2O3 Ceramic Water-Quench Validation: Thermoelastic Profile, Hierarchical Coarsening &amp; dT-Scaling</text>',
    ]

    # Helper to draw axes box
    def box(x0: float, y0: float, w: float, h: float, title: str, xlabel: str, ylabel: str) -> None:
        elems.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fafbfd" stroke="#333" stroke-width="1"/>')
        elems.append(f'<text x="{x0 + w/2:.1f}" y="{y0 - 8}" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#222">{_svg_escape(title)}</text>')
        elems.append(f'<text x="{x0 + w/2:.1f}" y="{y0 + h + 32}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333">{_svg_escape(xlabel)}</text>')
        elems.append(f'<text x="{x0 - 38}" y="{y0 + h/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333" transform="rotate(-90 {x0 - 38} {y0 + h/2:.1f})">{_svg_escape(ylabel)}</text>')

    pw, ph = 300, 260
    py0 = 64

    # Panel (a): Uncracked T(y) vs Carslaw & Jaeger
    px0 = 62
    box(px0, py0, pw, ph, "(a) Uncracked Robin Quench T(y)", "depth y [mm]", "T [K]")
    prof_csv = RUNS_DIR / "uncracked_380k_profile.csv"
    if prof_csv.exists():
        ys, t_sim = [], []
        t_dump = 5.0e-6
        with prof_csv.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    m = re.search(r"time=([0-9.eE+-]+)", line)
                    if m:
                        t_dump = float(m.group(1))
                    continue
                if line.startswith("y,"):
                    continue
                parts = line.strip().split(",")
                ys.append(float(parts[0]))
                t_sim.append(float(parts[1]))
        k_sim = TIME_SCALE * ref.ALUMINA["k_phys"]
        h_sim = TIME_SCALE * ref.ALUMINA["h_phys"]
        kappa_sim = k_sim / (ref.ALUMINA["rho"] * ref.ALUMINA["c_p"])
        t_ref, _ = ref.carslaw_jaeger_robin_slab(
            ys, t_dump, ref.ALUMINA["H"], ref.ALUMINA["T_bath"] + 380.0,
            ref.ALUMINA["T_bath"], kappa_sim, h_sim, k_sim,
        )
        t_lo, t_hi = 300.0, 690.0
        pts = " ".join(
            f"{px0 + (y / ref.ALUMINA['H']) * pw:.1f},{py0 + ph - ((tr - t_lo) / (t_hi - t_lo)) * ph:.1f}"
            for y, tr in zip(ys, t_ref)
        )
        elems.append(f'<polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
        for y, ts in zip(ys, t_sim):
            cx = px0 + (y / ref.ALUMINA["H"]) * pw
            cy = py0 + ph - ((ts - t_lo) / (t_hi - t_lo)) * ph
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#d62728"/>')
        elems.append(f'<text x="{px0 + 12}" y="{py0 + 20}" font-family="sans-serif" font-size="10" fill="#1f77b4">— Carslaw-Jaeger Sec. 3.10</text>')
        elems.append(f'<text x="{px0 + 12}" y="{py0 + 34}" font-family="sans-serif" font-size="10" fill="#d62728">● PD (ConvectiveLayer)</text>')

    # Panel (b): Hierarchical spacing d(a) vs depth a
    px1 = 434
    box(px1, py0, pw, ph, "(b) Hierarchical Spacing d(a) vs Depth a", "penetration depth a [mm]", "mean spacing d(a) [mm]")
    a_max_axis = 4.9
    d_max_axis = 12.0
    # Bahr et al. (2010) / Bourdin (2014) linear coarsening reference d = 1.5 a
    bahr_pts = " ".join(
        f"{px1 + (a / a_max_axis) * pw:.1f},{py0 + ph - (min(1.5 * a, d_max_axis) / d_max_axis) * ph:.1f}"
        for a in (0.0, 1.0, 2.0, 3.0, 4.0, 4.9)
    )
    elems.append(f'<polyline points="{bahr_pts}" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="5,4"/>')
    colors = {"quench_280k": "#2ca02c", "quench_380k": "#1f77b4", "quench_480k": "#ff7f0e", "quench_580k": "#d62728"}
    for idx_c, (cname, col) in enumerate(colors.items()):
        cn = report["cases"].get(cname, {}).get("crack_network", {})
        pa = cn.get("profile_a_mm", [])
        pd_mm = cn.get("profile_spacing_mm", [])
        valid = [(a, d) for a, d in zip(pa, pd_mm) if d is not None and d <= d_max_axis]
        if valid:
            pts = " ".join(
                f"{px1 + (a / a_max_axis) * pw:.1f},{py0 + ph - (d / d_max_axis) * ph:.1f}"
                for a, d in valid
            )
            elems.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        lbl = f"{int(CASE_MAP[cname].dT)} K"
        elems.append(f'<text x="{px1 + 10}" y="{py0 + 18 + idx_c * 14}" font-family="sans-serif" font-size="10" fill="{col}">— {lbl}</text>')
    elems.append(f'<text x="{px1 + 10}" y="{py0 + 76}" font-family="sans-serif" font-size="10" fill="#555">-- d = 1.5a (Bahr 2010)</text>')

    # Panel (c): Spacing & Max Depth vs delta-T
    px2 = 806
    box(px2, py0, pw, ph, "(c) Spacing &amp; Max Depth vs Quench dT", "quench dT [K]", "length [mm]")
    dts = [280.0, 380.0, 480.0, 580.0]
    y_max_c = 6.0
    d_vals = [report["cases"].get(f"quench_{int(dt)}k", {}).get("crack_network", {}).get("mean_surface_spacing_mm") or 0.0 for dt in dts]
    a_vals = [report["cases"].get(f"quench_{int(dt)}k", {}).get("crack_network", {}).get("max_depth_mm", 0.0) for dt in dts]
    pts_d = " ".join(
        f"{px2 + ((dt - 250.0) / 360.0) * pw:.1f},{py0 + ph - (min(v, y_max_c) / y_max_c) * ph:.1f}"
        for dt, v in zip(dts, d_vals)
    )
    pts_a = " ".join(
        f"{px2 + ((dt - 250.0) / 360.0) * pw:.1f},{py0 + ph - (min(v, y_max_c) / y_max_c) * ph:.1f}"
        for dt, v in zip(dts, a_vals)
    )
    elems.append(f'<polyline points="{pts_d}" fill="none" stroke="#1f77b4" stroke-width="2.2"/>')
    elems.append(f'<polyline points="{pts_a}" fill="none" stroke="#d62728" stroke-width="2.2"/>')
    for dt, vd, va in zip(dts, d_vals, a_vals):
        cx = px2 + ((dt - 250.0) / 360.0) * pw
        elems.append(f'<circle cx="{cx:.1f}" cy="{py0 + ph - (min(vd, y_max_c) / y_max_c) * ph:.1f}" r="4" fill="#1f77b4"/>')
        elems.append(f'<circle cx="{cx:.1f}" cy="{py0 + ph - (min(va, y_max_c) / y_max_c) * ph:.1f}" r="4" fill="#d62728"/>')
    # Half-height H = 4.9 mm arrest ceiling
    yh = py0 + ph - (4.9 / y_max_c) * ph
    elems.append(f'<line x1="{px2}" y1="{yh:.1f}" x2="{px2 + pw}" y2="{yh:.1f}" stroke="#777" stroke-dasharray="4,3"/>')
    elems.append(f'<text x="{px2 + 8}" y="{yh - 4:.1f}" font-family="sans-serif" font-size="9" fill="#555">midplane H = 4.9 mm</text>')
    # Experimental points (open markers): Jiang 2012 spacing s and longest
    # crack p (via Li, Song & Jiang ICF13 Tables 2-3), Shao 2011 Table I mean
    # long-crack depth (a/H * 9.8 mm) with +-1 s.d. bars.
    def _xy(dt: float, v: float) -> Tuple[float, float]:
        return (px2 + ((dt - 250.0) / 360.0) * pw, py0 + ph - (min(v, y_max_c) / y_max_c) * ph)

    for dt, v in ref.EXPERIMENT_JIANG2012_SPACING_MM.items():
        cx, cy = _xy(dt, v)
        elems.append(f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" fill="none" stroke="#1f77b4" stroke-width="1.6"/>')
    for dt, v in ref.EXPERIMENT_JIANG2012_LONGEST_MM.items():
        cx, cy = _xy(dt, v)
        elems.append(f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" fill="none" stroke="#d62728" stroke-width="1.6"/>')
    for dt, (m_ah, sd_ah) in ref.EXPERIMENT_SHAO2011_LONG_CRACK.items():
        w_mm = ref.EXPERIMENT_PLATE_WIDTH_MM
        cx, cy = _xy(dt, m_ah * w_mm)
        _, ylo = _xy(dt, (m_ah - sd_ah) * w_mm)
        _, yhi = _xy(dt, (m_ah + sd_ah) * w_mm)
        elems.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="#9467bd" stroke-width="1.2"/>')
        elems.append(f'<polygon points="{cx:.1f},{cy - 5:.1f} {cx - 4.5:.1f},{cy + 3.5:.1f} {cx + 4.5:.1f},{cy + 3.5:.1f}" fill="none" stroke="#9467bd" stroke-width="1.6"/>')
    elems.append(f'<text x="{px2 + 12}" y="{py0 + 20}" font-family="sans-serif" font-size="10" fill="#1f77b4">● model d_surf  □ Jiang 2012 s</text>')
    elems.append(f'<text x="{px2 + 12}" y="{py0 + 34}" font-family="sans-serif" font-size="10" fill="#d62728">● model a_max  □ Jiang 2012 longest p</text>')
    elems.append(f'<text x="{px2 + 12}" y="{py0 + 48}" font-family="sans-serif" font-size="10" fill="#9467bd">△ Shao 2011 long-crack depth ±1 s.d.</text>')

    elems.append("</svg>")
    out.write_text("\n".join(elems), encoding="utf-8")
    return out


def build_binary() -> Path:
    cmd = [
        "cargo", "build", "--release",
        "--example", "pd_ceramic_water_quench",
        "--no-default-features", "--features", "precision-double",
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return REPO_ROOT / "target" / "release" / "examples" / "pd_ceramic_water_quench"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--group", choices=["all", "checks", "quench", "refine", "mrefine", "converge"], default="all")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="cases to run concurrently")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        p1 = generate_crack_patterns_svg(report)
        p2 = generate_scaling_summary_svg(report)
        print(f"Plots written: {p1}, {p2}")
        return 0

    if not args.analyze_only:
        if args.case:
            selected = [CASE_MAP[c] for c in args.case]
        elif args.group == "all":
            selected = list(CASES)
        else:
            selected = [c for c in CASES if c.group == args.group]

        bin_path = (
            REPO_ROOT / "target" / "release" / "examples" / "pd_ceramic_water_quench"
            if args.no_build
            else build_binary()
        )
        def _run_one(spec: CaseSpec) -> Tuple[str, Optional[Dict[str, Any]], str]:
            print(f"=== Running {spec.name} (dT={spec.dT} K, dx={spec.dx*1e3:.5f} mm, "
                  f"m={spec.m_ratio}) ===", flush=True)
            try:
                return spec.name, run_case(spec, bin_path), ""
            except Exception as exc:  # report every case, even if one fails
                return spec.name, None, str(exc)

        # Cases are independent single-process runs; --jobs N runs N at once.
        failed: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            for name, r, err in pool.map(_run_one, selected):
                if r is None:
                    failed.append(name)
                    print(f"  {name} FAILED: {err[-400:]}", flush=True)
                    continue
                cn = r.get("crack_network", {})
                print(
                    f"  {name} done in {r.get('meta', {}).get('wall_secs', 0)}s | "
                    f"stop={r.get('summary', {}).get('stop_reason')} "
                    f"n_surf={cn.get('n_surface_cracks', 0)}, "
                    f"a_max={cn.get('max_depth_mm', 0.0):.2f}mm, "
                    f"coarsening={cn.get('coarsening_ratio', 1.0):.2f}x",
                    flush=True,
                )
        if failed:
            print(f"FAILED CASES: {failed}", flush=True)

    # Always assemble full report from all available case logs/CSVs
    all_results = {c.name: parse_case_results(c) for c in CASES}
    gate_eval = evaluate_gates(all_results)
    report = {
        "benchmark": "pd_ceramic_water_quench",
        "material": ref.ALUMINA,
        "time_scale": TIME_SCALE,
        "cases": all_results,
        "evaluation": gate_eval,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== GATE SUMMARY ===")
    for g in gate_eval["gates"]:
        tag = g["status"]
        print(f"  [{tag}] Gate {g['id']}: {g['name']} -- {g['detail']}")
    print(f"OVERALL: {gate_eval['passed']}/{gate_eval['total']} PASS")

    if all(all_results[c.name].get("status") != "missing" for c in CASES):
        p1 = generate_crack_patterns_svg(report)
        p2 = generate_scaling_summary_svg(report)
        print(f"Plots written: {p1}, {p2}")

    return 0 if gate_eval["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
