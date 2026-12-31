#!/usr/bin/env python3
"""Validation and convergence sweep for ordinary state-based (LPS) mode-I fracture.

Drives `examples/st_plate_fracture` across:
  - delta-convergence ladder (m = 3 fixed; delta = 4.5, 3.0, 2.25 mm)
  - m-convergence ladder (delta = 3.0 mm fixed; m = 2, 3, 4)
  - Griffith threshold bracket (sub-critical vs super-critical pre-strain)
  - non-quarter Poisson's ratio check (nu = 0.30 in addition to nu = 0.22 glass)
  - thermal-stretch-aware fracture checks (stress-free expansion -> 0 damage;
    sub-critical constrained cooling -> dormant; super-critical constrained
    cooling -> bond breakage)

Pass bands (stated prior to running):
  1. Griffith relation: |G0_analytic - G0| / G0 < 1e-6; discrete G0_measured at
     m = 3 within 15% of G0; discrete G0_measured at m = 4 within 5% of G0.
  2. Baseline mode-I crack (nu = 0.22, delta = 3.0 mm, m = 3): monotone tip
     advance > 15 mm, sub-Rayleigh mean speed 0 < v < c_R (~3150 m/s), straight
     mode-I path (>= 55% of damaged points within |y - y_mid| < 1.5*dx, span
     >= 60% of plate width).
  3. Emergent Griffith threshold: sub-critical prestrain (1.5e-4) leaves tip
     dormant (<= a0 + 2*dx) while super-critical (4.2e-4) propagates > 15 mm.
  4. Arbitrary Poisson's ratio (nu = 0.30): discrete G0 within 15% of G0,
     monotone sub-Rayleigh propagation > 15 mm.
  5. delta-convergence (m = 3): all 3 rungs propagate monotonically at
     sub-Rayleigh speed; finest-pair speed difference <= 25%; damage band width
     narrows or stays bounded as delta decreases.
  6. m-convergence (delta = 3.0 mm): all 3 rungs propagate monotonically at
     sub-Rayleigh speed; G0_measured error at m = 4 <= 5%; finest-pair speed
     difference |v(m=4) - v(m=3)| / v(m=3) <= 20%.
  7. Thermal-stretch-aware fracture: stress-free thermal expansion at 2*s0
     gives max_damage == 0.0; sub-critical constrained cooling (-0.5*s0) stays
     dormant; super-critical constrained cooling (-1.5*s0) fractures bonds
     (max_damage >= 0.5).

Usage:
  python3 examples/st_plate_fracture/sweep.py                    # run all & analyze
  python3 examples/st_plate_fracture/sweep.py --group delta      # run one group
  python3 examples/st_plate_fracture/sweep.py --case delta_2p25  # run one case
  python3 examples/st_plate_fracture/sweep.py --analyze-only     # parse logs & plot
  python3 examples/st_plate_fracture/sweep.py --plot-only        # re-render plot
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
RUN_DIR = os.path.join(HERE, "runs")
PLOT_DIR = os.path.join(HERE, "plots")
REPORT_JSON = os.path.join(HERE, "fracture_report.json")
EXAMPLE = "st_plate_fracture"

# Common plate geometry (exact integer multiples of dx = 1.5, 1.0, 0.75 mm).
PLATE_X = 0.045
PLATE_Y = 0.036
PLATE_Z = 0.012
Y_MID = 0.5 * PLATE_Y
A0 = 0.018
GRIP = 0.003

# Soda-lime glass baseline (Ha & Bobaru 2010): E = 72 GPa, nu = 0.22, rho = 2440 kg/m^3, G0 = 135 J/m^2.
YOUNGS = 72.0e9
RHO = 2440.0
G0 = 135.0
NU_GLASS = 0.22
PRESTRAIN_SUPER = 4.2e-4
PRESTRAIN_SUB = 1.5e-4


def bulk_modulus(youngs, nu):
    return youngs / (3.0 * (1.0 - 2.0 * nu))


def shear_modulus(youngs, nu):
    return youngs / (2.0 * (1.0 + nu))


def rayleigh_speed(youngs, nu, rho):
    mu = shear_modulus(youngs, nu)
    cs = math.sqrt(mu / rho)
    # Bergmann approximation for Rayleigh wave speed ratio c_R / c_s
    return cs * (0.862 + 1.14 * nu) / (1.0 + nu)


def lps_s0(g0, youngs, nu, delta):
    k = bulk_modulus(youngs, nu)
    return math.sqrt(5.0 * g0 / (9.0 * k * delta))


def build_cases(max_secs):
    s0_3p0 = lps_s0(G0, YOUNGS, NU_GLASS, 0.003)
    return {
        # --- delta-convergence ladder (m = 3 fixed, nu = 0.22) ---
        "delta_4p5": dict(
            group="delta",
            delta=0.0045,
            dx=0.0015,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUPER,
            dt=3.0e-8,
            steps=2000,
            thermo=40,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "delta_3p0": dict(
            group="delta",
            delta=0.0030,
            dx=0.0010,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUPER,
            dt=2.0e-8,
            steps=3000,
            thermo=50,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "delta_2p25": dict(
            group="delta",
            delta=0.00225,
            dx=0.00075,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUPER,
            dt=1.5e-8,
            steps=4000,
            thermo=60,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        # --- m-convergence ladder (delta = 3.0 mm fixed, nu = 0.22; m=3 reuses delta_3p0) ---
        "m_2": dict(
            group="m",
            delta=0.0030,
            dx=0.0015,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUPER,
            dt=3.0e-8,
            steps=2000,
            thermo=40,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "m_4": dict(
            group="m",
            delta=0.0030,
            dx=0.00075,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUPER,
            dt=1.5e-8,
            steps=4000,
            thermo=60,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        # --- threshold, arbitrary nu, and thermal-stretch-aware fracture checks ---
        "subcrit": dict(
            group="checks",
            delta=0.0030,
            dx=0.0010,
            nu=NU_GLASS,
            prestrain=PRESTRAIN_SUB,
            dt=2.0e-8,
            steps=1500,
            thermo=100,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "nu_030": dict(
            group="checks",
            delta=0.0030,
            dx=0.0010,
            nu=0.30,
            prestrain=PRESTRAIN_SUPER,
            dt=2.0e-8,
            steps=3000,
            thermo=50,
            notch_len=A0,
            thermal_stretch=0.0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "thermal_free": dict(
            group="checks",
            delta=0.0030,
            dx=0.0015,
            nu=NU_GLASS,
            prestrain=0.0,
            dt=3.0e-8,
            steps=50,
            thermo=25,
            notch_len=0.0,
            thermal_stretch=2.0 * s0_3p0,
            free_thermal=True,
            max_secs=max_secs,
        ),
        "thermal_subcrit": dict(
            group="checks",
            delta=0.0030,
            dx=0.0015,
            nu=NU_GLASS,
            prestrain=0.0,
            dt=3.0e-8,
            steps=100,
            thermo=25,
            notch_len=A0,
            thermal_stretch=-0.5 * s0_3p0,
            free_thermal=False,
            max_secs=max_secs,
        ),
        "thermal_shock": dict(
            group="checks",
            delta=0.0030,
            dx=0.0015,
            nu=NU_GLASS,
            prestrain=0.0,
            dt=3.0e-8,
            steps=100,
            thermo=25,
            notch_len=A0,
            thermal_stretch=-1.5 * s0_3p0,
            free_thermal=False,
            max_secs=max_secs,
        ),
    }


def write_case_config(name, cfg):
    os.makedirs(RUN_DIR, exist_ok=True)
    delta = cfg["delta"]
    dx = cfg["dx"]
    nu = cfg["nu"]
    s0 = lps_s0(G0, YOUNGS, nu, delta)
    bin_size = delta + 0.5 * dx + 0.0002
    field_csv = os.path.relpath(os.path.join(RUN_DIR, f"{name}_field.csv"), REPO)
    toml_path = os.path.join(RUN_DIR, f"{name}.toml")
    if cfg["free_thermal"]:
        z_low, z_high, bz = -0.002, PLATE_Z + 0.002, "fixed"
    else:
        z_low, z_high, bz = 0.0, PLATE_Z, "periodic"
    text = f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = {PLATE_X + 0.002:.6f}
y_low = -0.002
y_high = {PLATE_Y + 0.002:.6f}
z_low = {z_low:.6f}
z_high = {z_high:.6f}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "{bz}"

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

[dev_soil_peri]
horizon = {delta:.6f}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = {YOUNGS:.6e}
poisson_ratio = {nu:.6f}
density = {RHO:.6f}
critical_stretch = {s0:.12e}

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{PLATE_X:.6f}, {PLATE_Y:.6f}, {PLATE_Z:.6f}]
spacing = {dx:.6f}

[plate_fracture]
plate_x = {PLATE_X:.6f}
plate_y = {PLATE_Y:.6f}
plate_z = {PLATE_Z:.6f}
dx = {dx:.6f}
notch_len = {cfg["notch_len"]:.6f}
grip = {GRIP:.6f}
prestrain = {cfg["prestrain"]:.12e}
fracture_energy = {G0:.6f}
crack_damage = 0.35
thermal_stretch = {cfg["thermal_stretch"]:.12e}
free_thermal_expansion = {"true" if cfg["free_thermal"] else "false"}
thermo = {cfg["thermo"]}
field_csv = "{field_csv}"
max_secs = {cfg["max_secs"]:.1f}

[run]
steps = {cfg["steps"]}
dt = {cfg["dt"]:.12e}
thermo = {cfg["thermo"]}
"""
    with open(toml_path, "w") as f:
        f.write(text)
    return toml_path


def build_binary():
    cmd = [
        "cargo",
        "build",
        "--release",
        "--no-default-features",
        "--features",
        "precision-double",
        "--example",
        EXAMPLE,
    ]
    r = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit("BUILD FAILED")


def run_case(name, cfg):
    toml_path = write_case_config(name, cfg)
    log_path = os.path.join(RUN_DIR, f"{name}.log")
    bin_path = os.path.join(REPO, "target", "release", "examples", EXAMPLE)
    if not os.path.exists(bin_path):
        build_binary()
    host = host_label()
    arch = f"{platform.machine()}-{platform.system().lower()}"
    print(f"[{name}] running on {host} ({arch}) delta={cfg['delta']*1e3:.2f}mm dx={cfg['dx']*1e3:.2f}mm nu={cfg['nu']}...")
    r = subprocess.run([bin_path, toml_path], cwd=REPO, text=True, capture_output=True)
    header = f"HOST={host} ARCH={arch}\n"
    with open(log_path, "w") as f:
        f.write(header)
        f.write(r.stdout)
        if r.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(r.stderr)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit(f"CASE {name} FAILED (rc={r.returncode})")
    print(f"[{name}] done -> {os.path.relpath(log_path, REPO)}")


def parse_log(name, cfg):
    log_path = os.path.join(RUN_DIR, f"{name}.log")
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        text = f.read()

    host_m = re.search(r"HOST=(\S+)\s+ARCH=(\S+)", text)
    host = host_m.group(1) if host_m else "unknown"
    arch = host_m.group(2) if host_m else "unknown"

    g_m = re.search(
        r"GRIFFITH s0=([\d.eE+-]+) K=([\d.eE+-]+) nu=([\d.eE+-]+) delta=([\d.eE+-]+) "
        r"G0_target=([\d.eE+-]+) G0_analytic=([\d.eE+-]+) G0_measured=([\d.eE+-]+) rel_err=([\d.eE+-]+)",
        text,
    )
    griffith = None
    if g_m:
        griffith = dict(
            s0=float(g_m.group(1)),
            K=float(g_m.group(2)),
            nu=float(g_m.group(3)),
            delta=float(g_m.group(4)),
            G0_target=float(g_m.group(5)),
            G0_analytic=float(g_m.group(6)),
            G0_measured=float(g_m.group(7)),
            rel_err=float(g_m.group(8)),
        )

    rows = []
    for m in re.finditer(
        r"CRACKROW step=(\d+) time=([\d.eE+-]+) tip_x=([\d.eE+-]+) n_crack=(\d+) "
        r"sum_damage=([\d.eE+-]+) max_damage=([\d.eE+-]+) band_width=([\d.eE+-]+) ke=([\d.eE+-]+)",
        text,
    ):
        rows.append(
            dict(
                step=int(m.group(1)),
                t=float(m.group(2)),
                tip=float(m.group(3)),
                ncrack=int(m.group(4)),
                sumd=float(m.group(5)),
                maxd=float(m.group(6)),
                band_width=float(m.group(7)),
                ke=float(m.group(8)),
            )
        )

    sum_m = re.search(
        r"SUMMARY stop_reason=(\S+) steps_run=(\d+) wall_secs=([\d.eE+-]+) "
        r"final_tip_x=([\d.eE+-]+) max_damage=([\d.eE+-]+) sum_damage=([\d.eE+-]+) band_width=([\d.eE+-]+)",
        text,
    )
    summary = None
    if sum_m:
        summary = dict(
            stop_reason=sum_m.group(1),
            steps_run=int(sum_m.group(2)),
            wall_secs=float(sum_m.group(3)),
            final_tip_x=float(sum_m.group(4)),
            max_damage=float(sum_m.group(5)),
            sum_damage=float(sum_m.group(6)),
            band_width=float(sum_m.group(7)),
        )

    tips = [r["tip"] for r in rows]
    monotone = all(b >= a - 1e-9 for a, b in zip(tips, tips[1:])) if len(tips) >= 2 else True
    prop = [r for r in rows if A0 + 1.5 * cfg["dx"] < r["tip"] < PLATE_X - 2.0 * cfg["dx"]]
    speed = None
    if len(prop) >= 2 and prop[-1]["t"] > prop[0]["t"]:
        speed = (prop[-1]["tip"] - prop[0]["tip"]) / (prop[-1]["t"] - prop[0]["t"])

    # Field metrics (if CSV present)
    field_csv = os.path.join(RUN_DIR, f"{name}_field.csv")
    frac_on = None
    span = None
    if os.path.exists(field_csv):
        hi = []
        with open(field_csv) as f:
            next(f, None)
            for line in f:
                x, y, d = (float(v) for v in line.split(","))
                if d > 0.35:
                    hi.append((x, y))
        if hi:
            on = [(x, y) for x, y in hi if abs(y - Y_MID) < 1.5 * cfg["dx"]]
            frac_on = len(on) / len(hi)
            span = (max(x for x, _ in on) - min(x for x, _ in on)) if on else 0.0

    return dict(
        name=name,
        host=host,
        arch=arch,
        delta=cfg["delta"],
        dx=cfg["dx"],
        m=round(cfg["delta"] / cfg["dx"], 4),
        nu=cfg["nu"],
        prestrain=cfg["prestrain"],
        thermal_stretch=cfg["thermal_stretch"],
        griffith=griffith,
        summary=summary,
        rows=rows,
        monotone=monotone,
        speed=speed,
        c_rayleigh=rayleigh_speed(YOUNGS, cfg["nu"], RHO),
        frac_on=frac_on,
        span=span,
    )


def make_plot(report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        # Retry via uv if system python3 lacks matplotlib
        if os.environ.get("ST_PLOT_RETRY") != "1":
            env = dict(os.environ, ST_PLOT_RETRY="1")
            r = subprocess.run(
                ["uv", "run", "--quiet", "--with", "matplotlib", "python", __file__, "--plot-only"],
                cwd=REPO,
                env=env,
            )
            if r.returncode == 0:
                return os.path.join(PLOT_DIR, "fracture_convergence.png")
        print("WARNING: matplotlib unavailable; skipping plot generation")
        return None

    cases = report["cases"]
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    (ax1, ax2), (ax3, ax4) = axes

    # Panel 1: delta-convergence crack-tip trajectories (m = 3 fixed)
    for key, label, color in [
        ("delta_4p5", "delta=4.5 mm (m=3)", "#1f77b4"),
        ("delta_3p0", "delta=3.0 mm (m=3)", "#ff7f0e"),
        ("delta_2p25", "delta=2.25 mm (m=3)", "#2ca02c"),
    ]:
        c = cases.get(key)
        if c and c["rows"]:
            ts = [r["t"] * 1e6 for r in c["rows"]]
            xs = [(r["tip"] - A0) * 1e3 for r in c["rows"]]
            v_str = f", v={c['speed']:.0f} m/s" if c["speed"] else ""
            ax1.plot(ts, xs, "o-", ms=3, lw=1.6, color=color, label=f"{label}{v_str}")
    ax1.set_title("delta-convergence (m = 3, nu = 0.22)", fontsize=10.5)
    ax1.set_xlabel("time [us]")
    ax1.set_ylabel("crack extension a(t) - a0 [mm]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    # Panel 2: m-convergence crack-tip trajectories (delta = 3.0 mm fixed)
    for key, label, color in [
        ("m_2", "m=2 (dx=1.5 mm)", "#9467bd"),
        ("delta_3p0", "m=3 (dx=1.0 mm)", "#ff7f0e"),
        ("m_4", "m=4 (dx=0.75 mm)", "#d62728"),
    ]:
        c = cases.get(key)
        if c and c["rows"]:
            ts = [r["t"] * 1e6 for r in c["rows"]]
            xs = [(r["tip"] - A0) * 1e3 for r in c["rows"]]
            v_str = f", v={c['speed']:.0f} m/s" if c["speed"] else ""
            ax2.plot(ts, xs, "s-", ms=3, lw=1.6, color=color, label=f"{label}{v_str}")
    ax2.set_title("m-convergence (delta = 3.0 mm, nu = 0.22)", fontsize=10.5)
    ax2.set_xlabel("time [us]")
    ax2.set_ylabel("crack extension a(t) - a0 [mm]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")

    # Panel 3: Discrete Griffith G0 convergence across m = 2, 3, 4
    m_keys = [("m_2", 2), ("delta_3p0", 3), ("m_4", 4)]
    ms, g_vals = [], []
    for k, m_val in m_keys:
        c = cases.get(k)
        if c and c["griffith"]:
            ms.append(m_val)
            g_vals.append(c["griffith"]["G0_measured"])
    ax3.axhspan(0.95 * G0, 1.05 * G0, color="#d9ead3", alpha=0.7, label="+/-5% band")
    ax3.axhline(G0, color="#1f77b4", lw=1.8, ls="--", label=f"analytic G0 = {G0:.0f} J/m^2")
    if ms:
        ax3.plot(ms, g_vals, "o-", color="#d62728", ms=7, lw=2.0, label="discrete LPS bond sum")
        for m_val, gv in zip(ms, g_vals):
            ax3.annotate(
                f"{gv:.1f}\n({100*(gv-G0)/G0:+.1f}%)",
                (m_val, gv),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
    ax3.set_title("Discrete LPS Griffith energy vs m (delta = 3.0 mm)", fontsize=10.5)
    ax3.set_xlabel("horizon ratio m = delta / dx")
    ax3.set_ylabel("G0_measured [J/m^2]")
    ax3.set_xticks([2, 3, 4])
    ax3.set_ylim(0.75 * G0, 1.15 * G0)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8, loc="lower right")

    # Panel 4: Baseline final damage field (mid-thickness slice of delta_3p0)
    field_pts = report.get("baseline_field")
    if field_pts:
        xs = [p[0] * 1e3 for p in field_pts]
        ys = [p[1] * 1e3 for p in field_pts]
        ds = [p[2] for p in field_pts]
    else:
        xs, ys, ds = [], [], []
        field_csv = os.path.join(RUN_DIR, "delta_3p0_field.csv")
        if os.path.exists(field_csv):
            with open(field_csv) as f:
                next(f, None)
                for line in f:
                    x, y, d = (float(v) for v in line.split(","))
                    xs.append(x * 1e3)
                    ys.append(y * 1e3)
                    ds.append(d)
    if xs:
        sc = ax4.scatter(xs, ys, c=ds, s=9, cmap="inferno", vmin=0.0, vmax=1.0)
        ax4.axhline(Y_MID * 1e3, color="c", lw=0.7, ls="--")
        ax4.axvline(A0 * 1e3, color="w", lw=0.7, ls=":")
        fig.colorbar(sc, ax=ax4, label="damage")
    ax4.set_title("Baseline damage field (nu = 0.22, delta = 3 mm, m = 3)", fontsize=10.5)
    ax4.set_xlabel("x [mm]")
    ax4.set_ylabel("y [mm]")
    ax4.set_aspect("equal")

    fig.tight_layout()
    out_png = os.path.join(PLOT_DIR, "fracture_convergence.png")
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"wrote {os.path.relpath(out_png, REPO)}")
    return out_png


def analyze(all_cases):
    parsed = {}
    missing = []
    for name, cfg in all_cases.items():
        res = parse_log(name, cfg)
        if res is None:
            missing.append(name)
        else:
            parsed[name] = res

    if missing:
        sys.exit(f"MISSING LOGS FOR CASES: {', '.join(missing)}")

    checks = []

    # 1. Griffith relation
    b = parsed["delta_3p0"]
    m4 = parsed["m_4"]
    rt_ok = all(
        abs(c["griffith"]["G0_analytic"] - G0) / G0 < 1e-6
        for c in parsed.values()
        if c["griffith"]
    )
    g3_err = b["griffith"]["rel_err"]
    g4_err = m4["griffith"]["rel_err"]
    ok1 = rt_ok and g3_err <= 0.15 and g4_err <= 0.05
    checks.append(
        dict(
            name="1. Griffith s0<->G0 relation & m-convergence",
            passed=ok1,
            detail=(
                f"round-trip ok={rt_ok}; G0_meas(m=3)={b['griffith']['G0_measured']:.2f} "
                f"(err {100*g3_err:.2f}%, band <=15%); G0_meas(m=4)={m4['griffith']['G0_measured']:.2f} "
                f"(err {100*g4_err:.2f}%, band <=5%)"
            ),
        )
    )

    # 2. Baseline mode-I crack propagation (nu = 0.22, delta = 3.0 mm, m = 3)
    b_tip = b["summary"]["final_tip_x"]
    b_adv = b_tip - A0
    b_v = b["speed"] or -1.0
    b_cr = b["c_rayleigh"]
    b_frac = b["frac_on"] or 0.0
    b_span = b["span"] or 0.0
    ok2 = (
        b["monotone"]
        and b_adv > 0.015
        and 0.0 < b_v < b_cr
        and b_frac >= 0.55
        and b_span >= 0.60 * PLATE_X
    )
    checks.append(
        dict(
            name="2. Baseline mode-I crack (nu=0.22, delta=3mm, m=3)",
            passed=ok2,
            detail=(
                f"tip={b_tip*1e3:.1f}mm (adv={b_adv*1e3:.1f}mm), monotone={b['monotone']}, "
                f"v={b_v:.0f} m/s (< c_R={b_cr:.0f}), on_plane={100*b_frac:.1f}%, "
                f"span={b_span*1e3:.1f}mm"
            ),
        )
    )

    # 3. Emergent Griffith threshold
    sub = parsed["subcrit"]
    sub_tip = sub["summary"]["final_tip_x"]
    ok3 = sub_tip <= A0 + 2.0 * sub["dx"] and b_adv > 0.015
    checks.append(
        dict(
            name="3. Emergent Griffith threshold",
            passed=ok3,
            detail=(
                f"sub-critical eps={PRESTRAIN_SUB:.1e} tip={sub_tip*1e3:.1f}mm (dormant <= {(A0+2*sub['dx'])*1e3:.1f}mm); "
                f"super-critical eps={PRESTRAIN_SUPER:.1e} tip={b_tip*1e3:.1f}mm"
            ),
        )
    )

    # 4. Non-quarter Poisson's ratio (nu = 0.30)
    n30 = parsed["nu_030"]
    n30_tip = n30["summary"]["final_tip_x"]
    n30_v = n30["speed"] or -1.0
    n30_cr = n30["c_rayleigh"]
    n30_gerr = n30["griffith"]["rel_err"]
    ok4 = (
        n30_gerr <= 0.15
        and n30["monotone"]
        and (n30_tip - A0) > 0.015
        and 0.0 < n30_v < n30_cr
    )
    checks.append(
        dict(
            name="4. Non-quarter Poisson's ratio (nu=0.30)",
            passed=ok4,
            detail=(
                f"G0_meas={n30['griffith']['G0_measured']:.2f} (err {100*n30_gerr:.2f}%), "
                f"tip={n30_tip*1e3:.1f}mm, v={n30_v:.0f} m/s (< c_R={n30_cr:.0f})"
            ),
        )
    )

    # 5. delta-convergence ladder (m = 3 fixed)
    d45 = parsed["delta_4p5"]
    d30 = parsed["delta_3p0"]
    d225 = parsed["delta_2p25"]
    d_rungs = [d45, d30, d225]
    d_all_prop = all(
        c["monotone"]
        and (c["summary"]["final_tip_x"] - A0) > 0.015
        and c["speed"] is not None
        and 0.0 < c["speed"] < c["c_rayleigh"]
        for c in d_rungs
    )
    v_diff_delta = (
        abs(d225["speed"] - d30["speed"]) / d30["speed"]
        if (d225["speed"] and d30["speed"])
        else 1.0
    )
    bw45 = d45["summary"]["band_width"]
    bw30 = d30["summary"]["band_width"]
    bw225 = d225["summary"]["band_width"]
    bw_ok = bw225 <= bw45 + 1e-4
    ok5 = d_all_prop and v_diff_delta <= 0.25 and bw_ok
    checks.append(
        dict(
            name="5. delta-convergence ladder (m=3, delta=4.5/3.0/2.25 mm)",
            passed=ok5,
            detail=(
                f"speeds={[round(c['speed'] or -1, 1) for c in d_rungs]} m/s "
                f"(fine rel diff {100*v_diff_delta:.1f}%, band <=25%); "
                f"band_width={[round(x*1e3, 2) for x in (bw45, bw30, bw225)]} mm"
            ),
        )
    )

    # 6. m-convergence ladder (delta = 3.0 mm fixed)
    m2 = parsed["m_2"]
    m3 = parsed["delta_3p0"]
    m_rungs = [m2, m3, m4]
    m_all_prop = all(
        c["monotone"]
        and (c["summary"]["final_tip_x"] - A0) > 0.015
        and c["speed"] is not None
        and 0.0 < c["speed"] < c["c_rayleigh"]
        for c in m_rungs
    )
    v_diff_m = (
        abs(m4["speed"] - m3["speed"]) / m3["speed"]
        if (m4["speed"] and m3["speed"])
        else 1.0
    )
    ok6 = m_all_prop and g4_err <= 0.05 and v_diff_m <= 0.20
    checks.append(
        dict(
            name="6. m-convergence ladder (delta=3.0 mm, m=2/3/4)",
            passed=ok6,
            detail=(
                f"speeds={[round(c['speed'] or -1, 1) for c in m_rungs]} m/s "
                f"(m=3->4 rel diff {100*v_diff_m:.1f}%, band <=20%); "
                f"G0_err={[round(100*c['griffith']['rel_err'], 2) for c in m_rungs]}%"
            ),
        )
    )

    # 7. Thermal-stretch-aware fracture
    tf = parsed["thermal_free"]
    tsub = parsed["thermal_subcrit"]
    tsh = parsed["thermal_shock"]
    ok7 = (
        tf["summary"]["max_damage"] == 0.0
        and tsub["summary"]["final_tip_x"] <= A0 + 2.0 * tsub["dx"]
        and tsh["summary"]["max_damage"] >= 0.5
    )
    checks.append(
        dict(
            name="7. Thermal-stretch-aware mechanical_stretch fracture",
            passed=ok7,
            detail=(
                f"free_exp(2*s0) max_damage={tf['summary']['max_damage']:.4f}; "
                f"subcrit_cool(-0.5*s0) tip={tsub['summary']['final_tip_x']*1e3:.1f}mm; "
                f"shock_cool(-1.5*s0) max_damage={tsh['summary']['max_damage']:.4f}"
            ),
        )
    )

    baseline_field = []
    field_csv = os.path.join(RUN_DIR, "delta_3p0_field.csv")
    if os.path.exists(field_csv):
        with open(field_csv) as f:
            next(f, None)
            for line in f:
                x, y, d = (float(v) for v in line.split(","))
                baseline_field.append([round(x, 6), round(y, 6), round(d, 5)])

    report = dict(
        cases={
            k: {kk: vv for kk, vv in v.items() if kk != "rows"}
            | {"rows": v["rows"]}
            for k, v in parsed.items()
        },
        baseline_field=baseline_field,
        checks=checks,
        all_passed=all(c["passed"] for c in checks),
    )
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {os.path.relpath(REPORT_JSON, REPO)}")

    make_plot(report)

    print("\n--- st_plate_fracture checks ---")
    npass = 0
    for c in checks:
        tag = "  PASS  " if c["passed"] else "  FAIL  "
        print(f"{tag}{c['name']}: {c['detail']}")
        if c["passed"]:
            npass += 1
    print(f"\n{npass}/{len(checks)} checks passed")
    sys.exit(0 if npass == len(checks) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["delta", "m", "checks"], default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--max-secs", type=float, default=600.0)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        with open(REPORT_JSON) as f:
            report = json.load(f)
        make_plot(report)
        return

    all_cases = build_cases(args.max_secs)

    if args.analyze_only:
        analyze(all_cases)
        return

    if args.case:
        if args.case not in all_cases:
            sys.exit(f"unknown case {args.case}; choices: {', '.join(all_cases)}")
        build_binary()
        run_case(args.case, all_cases[args.case])
        return

    if args.group:
        build_binary()
        for name, cfg in all_cases.items():
            if cfg["group"] == args.group:
                run_case(name, cfg)
        return

    # Full run + analysis
    build_binary()
    for name, cfg in all_cases.items():
        run_case(name, cfg)
    analyze(all_cases)


if __name__ == "__main__":
    main()
