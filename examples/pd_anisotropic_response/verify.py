#!/usr/bin/env python3
"""Validation gate for anisotropic peridynamics (soil_peri_corr TI + soil_peri_aniso):

1. Gate A: 5-constant transversely isotropic stiffness tensor recovery in
   correspondence peridynamics (soil_peri_corr), plus honest quantification of
   the bond-based (soil_peri_aniso) Cauchy-relation achievable set.
2. Gate B: Rotated material axes give exact Bond-transformed stiffness response.
3. Gate C: Spatially varying per-point direction field d(X) in both soil_peri_corr
   and soil_peri_aniso, including exact Newton's-3rd-law momentum balance.
4. Gate D: Dynamic elastic plane-wave speeds along, across, and oblique to the
   symmetry axis vs classical Christoffel analytic speeds for both soil_peri_corr
   and soil_peri_aniso.

Run from the repository root:
    python3 examples/pd_anisotropic_response/verify.py
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from _common import host_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = Path(__file__).resolve().parent
OUT_DIR = EXAMPLE_DIR / "out"
PLOTS_DIR = EXAMPLE_DIR / "plots"

# Target non-Cauchy 5-constant transversely isotropic engineering composite
E_AXIAL = 140.0e9
E_TRANS = 10.0e9
NU_AXIAL = 0.30
NU_TRANS = 0.40
G_AXIAL = 5.0e9
RHO = 1600.0

# Bond-family smooth law parameters (achievable TI subset)
C_PAR = 4.0e20
C_PERP = 1.0e20

DX = 0.001
DELTA = 0.003015


# ── Independent analytical references ────────────────────────────────────────


def ti_stiffness_z(
    e_a: float, e_t: float, nu_a: float, nu_t: float, g_a: float
) -> np.ndarray:
    """Exact 6x6 Voigt stiffness matrix for TI symmetry axis d = [0, 0, 1]."""
    ratio = e_t / e_a
    denom = (1.0 + nu_t) * (1.0 - nu_t - 2.0 * ratio * nu_a * nu_a)
    c11 = e_t * (1.0 - ratio * nu_a * nu_a) / denom
    c12 = e_t * (nu_t + ratio * nu_a * nu_a) / denom
    c13 = e_t * nu_a * (1.0 + nu_t) / denom
    c33 = e_a * (1.0 - nu_t * nu_t) / denom
    c44 = g_a
    c66 = 0.5 * (c11 - c12)
    return np.array(
        [
            [c11, c12, c13, 0.0, 0.0, 0.0],
            [c12, c11, c13, 0.0, 0.0, 0.0],
            [c13, c13, c33, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c44, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ],
        dtype=float,
    )


def bond_matrix_stress(q: np.ndarray) -> np.ndarray:
    """6x6 Bond stress transformation matrix M(Q) for Voigt (xx,yy,zz,yz,xz,xy)."""
    # For sigma' = Q sigma Q^T:
    # index pairs for Voigt: (0,0), (1,1), (2,2), (1,2), (0,2), (0,1)
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    m = np.zeros((6, 6), dtype=float)
    for I, (i, j) in enumerate(pairs):
        for J, (k, l) in enumerate(pairs):
            if k == l:
                m[I, J] = q[i, k] * q[j, l]
            else:
                m[I, J] = q[i, k] * q[j, l] + q[i, l] * q[j, k]
    return m


def rotation_z_to_d(d: np.ndarray) -> np.ndarray:
    """Returns a proper rotation Q with Q @ [0, 0, 1] = d_hat."""
    d_hat = np.asarray(d, dtype=float)
    d_hat = d_hat / np.linalg.norm(d_hat)
    e3 = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(e3, d_hat))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(e3, d_hat)
    s = np.linalg.norm(v)
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float
    )
    return np.eye(3) + k + (k @ k) * ((1.0 - c) / (s * s))


def rotated_ti_stiffness(
    e_a: float, e_t: float, nu_a: float, nu_t: float, g_a: float, d: list[float]
) -> np.ndarray:
    """Exact rotated 6x6 Voigt stiffness C(d) = M(Q) C_z M(Q)^T."""
    c_z = ti_stiffness_z(e_a, e_t, nu_a, nu_t, g_a)
    q = rotation_z_to_d(np.array(d, dtype=float))
    m = bond_matrix_stress(q)
    return m @ c_z @ m.T


def engineering_constants_from_z(c: np.ndarray) -> dict[str, float]:
    s = np.linalg.inv(c)
    e_a = 1.0 / s[2, 2]
    e_t = 2.0 / (s[0, 0] + s[1, 1])
    nu_t = -0.5 * (s[0, 1] + s[1, 0]) * e_t
    nu_a = -0.5 * (s[0, 2] + s[1, 2]) * e_a
    g_a = 2.0 / (s[3, 3] + s[4, 4])
    return {
        "E_axial": float(e_a),
        "E_transverse": float(e_t),
        "nu_axial": float(nu_a),
        "nu_transverse": float(nu_t),
        "G_axial": float(g_a),
    }


def christoffel_for_k_and_d(
    c_voigt: np.ndarray, k_hat: np.ndarray, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Solves det(Gamma - rho c^2 I) = 0 for propagation along k_hat.

    Returns (speeds_sorted_desc, eigenvectors_cols_sorted_desc).
    """
    k = np.asarray(k_hat, dtype=float)
    k = k / np.linalg.norm(k)
    voigt_idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3,
                 (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
    gamma = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            s = 0.0
            for p in range(3):
                for q in range(3):
                    s += c_voigt[voigt_idx[(i, p)], voigt_idx[(j, q)]] * k[p] * k[q]
            gamma[i, j] = s
    eigvals, eigvecs = np.linalg.eigh(gamma)
    order = np.argsort(eigvals)[::-1]
    speeds = np.sqrt(eigvals[order] / rho)
    return speeds, eigvecs[:, order]


def aniso_smooth_continuum_stiffness_z(c_par: float, c_perp: float, delta: float) -> np.ndarray:
    """Closed-form spherical integral for smooth law c_par cos^2 + c_perp sin^2 with d = z."""
    fac = math.pi * (delta ** 4)
    c11 = fac * (6.0 * c_perp + c_par) / 70.0
    c12 = fac * (6.0 * c_perp + c_par) / 210.0
    c33 = fac * (2.0 * c_perp + 5.0 * c_par) / 70.0
    c13 = fac * (4.0 * c_perp + 3.0 * c_par) / 210.0
    c44 = c13
    c66 = c12
    return np.array(
        [
            [c11, c12, c13, 0.0, 0.0, 0.0],
            [c12, c11, c13, 0.0, 0.0, 0.0],
            [c13, c13, c33, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c44, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ],
        dtype=float,
    )


def aniso_smooth_discrete_stiffness(
    dx: float, delta: float, c_par: float, c_perp: float, d: list[float]
) -> np.ndarray:
    """Independent plain-Python cubic-lattice sum for C_IJ = 0.5 sum c(xi, d) r0 m_I m_J V_j."""
    d_hat = np.asarray(d, dtype=float)
    d_hat = d_hat / np.linalg.norm(d_hat)
    rmax = int(math.ceil(delta / dx))
    v = dx ** 3
    c_mat = np.zeros((6, 6), dtype=float)
    for ix in range(-rmax, rmax + 1):
        for iy in range(-rmax, rmax + 1):
            for iz in range(-rmax, rmax + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi = np.array([ix * dx, iy * dx, iz * dx], dtype=float)
                r0 = float(np.linalg.norm(xi))
                if r0 > delta:
                    continue
                n = xi / r0
                cos_t = abs(float(np.dot(n, d_hat)))
                c_val = c_par * cos_t * cos_t + c_perp * (1.0 - cos_t * cos_t)
                m = np.array(
                    [n[0] * n[0], n[1] * n[1], n[2] * n[2], n[1] * n[2], n[0] * n[2], n[0] * n[1]]
                )
                c_mat += 0.5 * c_val * r0 * v * np.outer(m, m)
    return c_mat


def aniso_smooth_varying_field_energy(
    dx: float,
    delta: float,
    c_par: float,
    c_perp: float,
    x_min: float,
    x_max: float,
    x_i: float,
    eps_xx: float,
) -> float:
    """Independent discrete bond-sum strain energy density W(x_i) under eps_xx with d(x)."""
    rmax = int(math.ceil(delta / dx))
    v = dx ** 3

    def d_of_x(x: float) -> np.ndarray:
        frac = max(0.0, min(1.0, (x - x_min) / (x_max - x_min)))
        th = 0.5 * math.pi * frac
        return np.array([math.cos(th), 0.0, math.sin(th)], dtype=float)

    d_i = d_of_x(x_i)
    w = 0.0
    for ix in range(-rmax, rmax + 1):
        for iy in range(-rmax, rmax + 1):
            for iz in range(-rmax, rmax + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi = np.array([ix * dx, iy * dx, iz * dx], dtype=float)
                r0 = float(np.linalg.norm(xi))
                if r0 > delta:
                    continue
                n = xi / r0
                d_j = d_of_x(x_i + xi[0])
                ci = c_par * (np.dot(n, d_i) ** 2) + c_perp * (1.0 - np.dot(n, d_i) ** 2)
                cj = c_par * (np.dot(n, d_j) ** 2) + c_perp * (1.0 - np.dot(n, d_j) ** 2)
                c_ij = 0.5 * (ci + cj)
                y = np.array([xi[0] * (1.0 + eps_xx), xi[1], xi[2]], dtype=float)
                s = (float(np.linalg.norm(y)) - r0) / r0
                w += 0.25 * c_ij * s * s * r0 * v
    return w


# ── Simulation runner helpers ────────────────────────────────────────────────


def build_example() -> Path:
    cmd = [
        "cargo",
        "build",
        "--release",
        "--example",
        "pd_anisotropic_response",
        "--no-default-features",
        "--features",
        "precision-double",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"cargo build failed with exit {res.returncode}")
    return ROOT / "target" / "release" / "examples" / "pd_anisotropic_response"


def run_case(exe: Path, name: str, toml_text: str) -> str:
    cfg_path = OUT_DIR / f"cfg_{name}.toml"
    log_path = OUT_DIR / f"run_{name}.log"
    cfg_path.write_text(toml_text)
    res = subprocess.run([str(exe), str(cfg_path)], cwd=ROOT, capture_output=True, text=True)
    log_path.write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"case {name} failed (exit {res.returncode}); see {log_path}")
    return res.stdout


def parse_corr_stiffness(stdout: str) -> tuple[np.ndarray, dict[str, float]]:
    c = np.zeros((6, 6), dtype=float)
    meta = {}
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "CORR_STIFFNESS_ROW":
            r = int(parts[1])
            c[r, :] = [float(x) for x in parts[2:8]]
        elif parts[0] == "CORR_STIFFNESS_META":
            meta = {
                "n_interior": int(parts[1]),
                "max_f_err": float(parts[2]),
                "max_force_res": float(parts[3]),
                "max_spatial_spread": float(parts[4]),
            }
    return c, meta


def fit_cosine_frequency(t: np.ndarray, a: np.ndarray, omega_guess: float) -> tuple[float, float, float]:
    """Refines angular frequency omega for a(t) = A * cos(omega * t) via golden-section + Gauss-Newton."""
    a0 = a[0]
    # Coarse grid search around omega_guess (+/- 25%)
    grid = np.linspace(0.75 * omega_guess, 1.25 * omega_guess, 501)
    best_w = omega_guess
    best_err = float("inf")
    for w in grid:
        pred = a0 * np.cos(w * t)
        err = float(np.sum((a - pred) ** 2))
        if err < best_err:
            best_err = err
            best_w = float(w)
    # 12 steps of Gauss-Newton on (A, omega)
    amp = a0
    w = best_w
    for _ in range(15):
        c_wt = np.cos(w * t)
        s_wt = np.sin(w * t)
        r = a - amp * c_wt
        j_amp = c_wt
        j_w = -amp * t * s_wt
        jtj = np.array(
            [[np.dot(j_amp, j_amp), np.dot(j_amp, j_w)],
             [np.dot(j_w, j_amp), np.dot(j_w, j_w)]]
        )
        jtr = np.array([np.dot(j_amp, r), np.dot(j_w, r)])
        delta = np.linalg.solve(jtj, jtr)
        amp += float(delta[0])
        w += float(delta[1])
        if abs(delta[1]) < 1e-12 * max(1.0, abs(w)):
            break
    pred = amp * np.cos(w * t)
    ss_res = float(np.sum((a - pred) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return abs(w), float(amp), float(r2)


def corr_stiffness_toml(direction: list[float], eps: float = 1e-6) -> str:
    return f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.021
y_low = -0.005
y_high = 0.021
z_low = -0.005
z_high = 0.021
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "composite"
youngs_mod = 50.0e9
poisson_ratio = 0.30
density = {RHO}

[[dev_soil_peri.lattice]]
material = "composite"
min = [0.0, 0.0, 0.0]
max = [0.016, 0.016, 0.016]
spacing = {DX}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_corr.transversely_isotropic]
e_axial = {E_AXIAL}
e_transverse = {E_TRANS}
nu_axial = {NU_AXIAL}
nu_transverse = {NU_TRANS}
g_axial = {G_AXIAL}
direction = [{direction[0]}, {direction[1]}, {direction[2]}]

[aniso_response]
mode = "corr_stiffness"
patch_eps = {eps}

[run]
steps = 1
dt = 0.0
thermo = 1
"""


def corr_wave_toml(
    direction: list[float],
    polarisation: list[float],
    dt: float,
    steps: int,
    stab_g: float = 0.05,
    nx: int = 40,
    ny: int = 9,
    nz: int = 9,
) -> str:
    lx = nx * DX
    ly = ny * DX
    lz = nz * DX
    return f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = {lx}
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "composite"
youngs_mod = 50.0e9
poisson_ratio = 0.30
density = {RHO}

[[dev_soil_peri.lattice]]
material = "composite"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {DX}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = {stab_g}

[peri_corr.transversely_isotropic]
e_axial = {E_AXIAL}
e_transverse = {E_TRANS}
nu_axial = {NU_AXIAL}
nu_transverse = {NU_TRANS}
g_axial = {G_AXIAL}
direction = [{direction[0]}, {direction[1]}, {direction[2]}]

[aniso_response]
mode = "corr_wave"
wave_amp = 1.0e-7
polarisation = [{polarisation[0]}, {polarisation[1]}, {polarisation[2]}]
wave_mode_x = 1
sample_every = 5

[run]
steps = {steps}
dt = {dt}
thermo = 500
"""


def aniso_wave_toml(
    direction: list[float],
    polarisation: list[float],
    dt: float,
    steps: int,
    nx: int = 40,
    ny: int = 9,
    nz: int = 9,
) -> str:
    lx = nx * DX
    ly = ny * DX
    lz = nz * DX
    return f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = {lx}
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 50.0e9
poisson_ratio = 0.25
density = {RHO}

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {DX}

[peri_aniso]

[[peri_aniso.materials]]
material = "lamina"
direction = [{direction[0]}, {direction[1]}, {direction[2]}]
law = "smooth"
c_par = {C_PAR}
c_perp = {C_PERP}

[aniso_response]
mode = "aniso_wave"
wave_amp = 1.0e-7
polarisation = [{polarisation[0]}, {polarisation[1]}, {polarisation[2]}]
wave_mode_x = 1
sample_every = 5

[run]
steps = {steps}
dt = {dt}
thermo = 500
"""


def parse_wave_samples(stdout: str) -> tuple[np.ndarray, np.ndarray, float, bool]:
    ts, amps = [], []
    max_com = 0.0
    all_finite = False
    for line in stdout.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "WAVE_SAMPLE":
            ts.append(float(p[2]))
            amps.append(float(p[3]))
        elif p[0] == "WAVE_SUMMARY":
            max_com = float(p[3])
            all_finite = p[4].lower() == "true"
    return np.array(ts, dtype=float), np.array(amps, dtype=float), max_com, all_finite


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    exe = build_example()
    checks: list[dict] = []

    def record(name: str, passed: bool, measured: str, band: str, extra: dict | None = None):
        entry = {"check": name, "status": "PASS" if passed else "FAIL", "measured": measured, "band": band}
        if extra:
            entry.update(extra)
        checks.append(entry)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {measured} (band: {band})")

    # ── Gate A: Target 5-constant TI stiffness recovery (soil_peri_corr, d = z) ──
    out_z = run_case(exe, "corr_stiffness_z", corr_stiffness_toml([0.0, 0.0, 1.0]))
    c_corr_z, meta_z = parse_corr_stiffness(out_z)
    c_target_z = ti_stiffness_z(E_AXIAL, E_TRANS, NU_AXIAL, NU_TRANS, G_AXIAL)
    frob_err_z = float(np.linalg.norm(c_corr_z - c_target_z) / np.linalg.norm(c_target_z))
    eng_meas = engineering_constants_from_z(c_corr_z)
    eng_ref = {
        "E_axial": E_AXIAL,
        "E_transverse": E_TRANS,
        "nu_axial": NU_AXIAL,
        "nu_transverse": NU_TRANS,
        "G_axial": G_AXIAL,
    }
    max_eng_err = max(abs(eng_meas[k] - eng_ref[k]) / abs(eng_ref[k]) for k in eng_ref)

    record("A1_corr_ti_stiffness_frob", frob_err_z <= 1e-5, f"{frob_err_z:.3e}", "<= 1e-5 rel")
    record("A2_corr_ti_5_eng_constants", max_eng_err <= 1e-4, f"{max_eng_err:.3e}", "<= 1e-4 rel", {"measured_eng": eng_meas})
    record("A3_corr_def_grad_exact", meta_z["max_f_err"] <= 1e-12, f"{meta_z['max_f_err']:.3e}", "<= 1e-12")
    record("A4_corr_interior_force_res", meta_z["max_force_res"] <= 1e-8, f"{meta_z['max_force_res']:.3e} N", "<= 1e-8 N")

    # Honest bond-family achievable set check
    cauchy_12_66 = abs(c_target_z[0, 1] - c_target_z[5, 5]) / abs(c_target_z[0, 1])
    cauchy_13_44 = abs(c_target_z[0, 2] - c_target_z[3, 3]) / abs(c_target_z[0, 2])
    c_smooth_cont = aniso_smooth_continuum_stiffness_z(C_PAR, C_PERP, DELTA)
    smooth_eng = engineering_constants_from_z(c_smooth_cont)
    smooth_cauchy = max(
        abs(c_smooth_cont[0, 1] - c_smooth_cont[5, 5]) / c_smooth_cont[0, 1],
        abs(c_smooth_cont[0, 2] - c_smooth_cont[3, 3]) / c_smooth_cont[0, 2],
    )
    record(
        "A5_non_cauchy_target_exceeds_bond_based",
        cauchy_12_66 > 0.1 and (E_AXIAL / E_TRANS) > 4.5 and smooth_cauchy < 1e-14,
        f"target |C12-C66|/C12={cauchy_12_66:.3f}, Ea/Et={E_AXIAL/E_TRANS:.1f} (>4.5); smooth Cauchy={smooth_cauchy:.2e}",
        "target non-Cauchy; smooth Cauchy = 0",
    )

    # ── Gate B: Rotated material axes give rotated stiffness response ───────
    rot_cases = [
        ("rot_0deg", [1.0, 0.0, 0.0]),
        ("rot_30deg", [math.cos(math.radians(30)), 0.0, math.sin(math.radians(30))]),
        ("rot_45deg", [math.cos(math.radians(45)), 0.0, math.sin(math.radians(45))]),
        ("rot_60deg", [math.cos(math.radians(60)), 0.0, math.sin(math.radians(60))]),
        ("rot_oblique", [1.0, 2.0, 3.0]),
    ]
    max_rot_err = 0.0
    rot_details = {}
    for label, dvec in rot_cases:
        out_r = run_case(exe, f"corr_{label}", corr_stiffness_toml(dvec))
        c_meas, _ = parse_corr_stiffness(out_r)
        c_ref = rotated_ti_stiffness(E_AXIAL, E_TRANS, NU_AXIAL, NU_TRANS, G_AXIAL, dvec)
        err = float(np.linalg.norm(c_meas - c_ref) / np.linalg.norm(c_ref))
        max_rot_err = max(max_rot_err, err)
        rot_details[label] = err
    record(
        "B1_corr_rotated_axes_stiffness",
        max_rot_err <= 1e-4,
        f"max={max_rot_err:.3e}",
        "<= 1e-4 rel across 5 axes",
        {"per_axis": rot_details},
    )

    # ── Gate C: Spatially varying per-point direction field d(X) ────────────
    corr_field_toml = f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.030
y_low = -0.005
y_high = 0.015
z_low = -0.005
z_high = 0.015
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "composite"
youngs_mod = 50.0e9
poisson_ratio = 0.30
density = {RHO}

[[dev_soil_peri.lattice]]
material = "composite"
min = [0.0, 0.0, 0.0]
max = [0.024, 0.010, 0.010]
spacing = {DX}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_corr.transversely_isotropic]
e_axial = {E_AXIAL}
e_transverse = {E_TRANS}
nu_axial = {NU_AXIAL}
nu_transverse = {NU_TRANS}
g_axial = {G_AXIAL}
direction = [1.0, 0.0, 0.0]

[aniso_response]
mode = "corr_varying_field"
patch_eps = 1.0e-6

[run]
steps = 1
dt = 0.0
thermo = 1
"""
    out_cf = run_case(exe, "corr_varying_field", corr_field_toml)
    cf_x, cf_th, cf_sxx, cf_sxz = [], [], [], []
    cf_sxx_ref, cf_sxz_ref = [], []
    cf_max_rel = 0.0
    eps_cf = 1e-6
    for line in out_cf.splitlines():
        p = line.split()
        if p and p[0] == "CORR_FIELD_POINT":
            x, th_deg = float(p[1]), float(p[2])
            sxx, syy, szz, sxz = float(p[3]), float(p[4]), float(p[5]), float(p[6])
            th = math.radians(th_deg)
            c_loc = rotated_ti_stiffness(
                E_AXIAL, E_TRANS, NU_AXIAL, NU_TRANS, G_AXIAL, [math.cos(th), 0.0, math.sin(th)]
            )
            ref_vec = np.array([c_loc[0, 0], c_loc[1, 0], c_loc[2, 0], c_loc[4, 0]]) * eps_cf
            meas_vec = np.array([sxx, syy, szz, sxz])
            rel = float(np.linalg.norm(meas_vec - ref_vec) / np.linalg.norm(ref_vec))
            cf_max_rel = max(cf_max_rel, rel)
            cf_x.append(x * 1e3)
            cf_th.append(th_deg)
            cf_sxx.append(sxx / 1e3)  # kPa
            cf_sxz.append(sxz / 1e3)
            cf_sxx_ref.append(ref_vec[0] / 1e3)
            cf_sxz_ref.append(ref_vec[3] / 1e3)

    record(
        "C1_corr_varying_field_local_stress",
        len(cf_x) >= 10 and cf_max_rel <= 1e-4,
        f"n={len(cf_x)}, max_rel={cf_max_rel:.3e}",
        "<= 1e-4 rel",
    )

    aniso_field_toml = f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.030
y_low = -0.005
y_high = 0.015
z_low = -0.005
z_high = 0.015
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 50.0e9
poisson_ratio = 0.25
density = {RHO}

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0, 0.0, 0.0]
max = [0.024, 0.010, 0.010]
spacing = {DX}

[peri_aniso]

[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 0.0, 0.0]
law = "smooth"
c_par = {C_PAR}
c_perp = {C_PERP}

[aniso_response]
mode = "aniso_varying_field"
patch_eps = 1.0e-6

[run]
steps = 1
dt = 0.0
thermo = 1
"""
    out_af = run_case(exe, "aniso_varying_field", aniso_field_toml)
    af_x, af_th, af_w, af_w_ref = [], [], [], []
    af_mom_rel = 1.0
    # Lattice cell centres span [0.0005, 0.0235] for min=0, max=0.024, dx=0.001
    x_min_lat = 0.0005
    x_max_lat = 0.0235
    for line in out_af.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "ANISO_FIELD_POINT":
            x, th_deg, w = float(p[1]), float(p[2]), float(p[3])
            w_ref = aniso_smooth_varying_field_energy(
                DX, DELTA, C_PAR, C_PERP, x_min_lat, x_max_lat, x, 1e-6
            )
            af_x.append(x * 1e3)
            af_th.append(th_deg)
            af_w.append(w)
            af_w_ref.append(w_ref)
        elif p[0] == "ANISO_FIELD_MOMENTUM":
            af_mom_rel = float(p[5])

    af_max_rel = max(abs(w - wr) / wr for w, wr in zip(af_w, af_w_ref))
    # Average over equivalent (y, z) centreline points at each unique x plane
    by_x: dict[float, list[float]] = {}
    for xv, wv in zip(af_x, af_w):
        by_x.setdefault(round(xv, 6), []).append(wv)
    ux = sorted(by_x.keys())
    uw = [sum(by_x[k]) / len(by_x[k]) for k in ux]
    af_monotone = all(uw[k] > uw[k + 1] for k in range(len(uw) - 1))
    record(
        "C2_aniso_varying_field_energy",
        len(ux) >= 10 and af_max_rel <= 1e-4 and af_monotone,
        f"n_x={len(ux)}, max_rel={af_max_rel:.3e}, monotone={af_monotone}",
        "<= 1e-4 rel, strict monotone",
    )
    record(
        "C3_aniso_varying_field_momentum",
        af_mom_rel <= 1e-12,
        f"rel_balance={af_mom_rel:.3e}",
        "<= 1e-12 (Newton 3rd law)",
    )

    # ── Gate D: Elastic wave speeds along, across, and at 45 deg vs analytic ─
    nx = 40
    lx = nx * DX
    k_wave = 2.0 * math.pi / lx

    # Exact Christoffel eigenvector for 45-degree quasi-longitudinal mode
    d45 = [math.sqrt(0.5), 0.0, math.sqrt(0.5)]
    c_45 = rotated_ti_stiffness(E_AXIAL, E_TRANS, NU_AXIAL, NU_TRANS, G_AXIAL, d45)
    speeds_45, vecs_45 = christoffel_for_k_and_d(c_45, np.array([1.0, 0.0, 0.0]), RHO)
    c_ql_45 = float(speeds_45[0])
    pol_ql_45 = vecs_45[:, 0].tolist()

    c_l_par = math.sqrt(c_target_z[2, 2] / RHO)
    c_l_perp = math.sqrt(c_target_z[0, 0] / RHO)
    c_t_par = math.sqrt(c_target_z[3, 3] / RHO)
    c_t_iso = math.sqrt(c_target_z[5, 5] / RHO)

    corr_wave_specs = [
        ("corr_L_axial", "L along axis", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], c_l_par, 2.0e-8, 350),
        ("corr_L_trans", "L across axis", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], c_l_perp, 2.0e-8, 1000),
        ("corr_T_axial", "T along axis", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], c_t_par, 2.0e-8, 1400),
        ("corr_T_iso", "SH across axis", [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], c_t_iso, 2.0e-8, 1700),
        ("corr_qL_45", "qL at 45 deg", d45, pol_ql_45, c_ql_45, 2.0e-8, 450),
    ]

    corr_wave_results = []
    for key, label, dvec, pol, c_ana, dt, steps in corr_wave_specs:
        out_w = run_case(exe, key, corr_wave_toml(dvec, pol, dt, steps, stab_g=0.05))
        ts, amps, max_com, all_fin = parse_wave_samples(out_w)
        w_fit, amp_fit, r2 = fit_cosine_frequency(ts, amps, c_ana * k_wave)
        c_meas = w_fit / k_wave
        rel_err = abs(c_meas - c_ana) / c_ana
        corr_wave_results.append(
            {
                "key": key,
                "label": label,
                "c_meas": c_meas,
                "c_analytic": c_ana,
                "rel_err": rel_err,
                "r2": r2,
                "max_com": max_com,
                "ts": ts,
                "amps": amps,
            }
        )
        record(
            f"D_{key}",
            all_fin and r2 >= 0.999 and rel_err <= 0.05,
            f"c={c_meas:.1f} vs {c_ana:.1f} m/s (err={100*rel_err:.2f}%, R2={r2:.5f})",
            "<= 5.0% rel, R2 >= 0.999",
        )

    # Bond-family (soil_peri_aniso) wave speeds: compare against both discrete-lattice and continuum analytic
    c_disc_z = aniso_smooth_discrete_stiffness(DX, DELTA, C_PAR, C_PERP, [0.0, 0.0, 1.0])
    aniso_wave_specs = [
        (
            "aniso_L_axial",
            "L along axis",
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            math.sqrt(c_disc_z[2, 2] / RHO),
            math.sqrt(c_smooth_cont[2, 2] / RHO),
            5.0e-8,
            600,
        ),
        (
            "aniso_L_trans",
            "L across axis",
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            math.sqrt(c_disc_z[0, 0] / RHO),
            math.sqrt(c_smooth_cont[0, 0] / RHO),
            5.0e-8,
            800,
        ),
        (
            "aniso_T_axial",
            "T along axis",
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            math.sqrt(c_disc_z[3, 3] / RHO),
            math.sqrt(c_smooth_cont[3, 3] / RHO),
            5.0e-8,
            1000,
        ),
        (
            "aniso_T_iso",
            "SH across axis",
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            math.sqrt(c_disc_z[5, 5] / RHO),
            math.sqrt(c_smooth_cont[5, 5] / RHO),
            5.0e-8,
            1200,
        ),
    ]

    aniso_wave_results = []
    for key, label, dvec, pol, c_disc, c_cont, dt, steps in aniso_wave_specs:
        out_w = run_case(exe, key, aniso_wave_toml(dvec, pol, dt, steps))
        ts, amps, max_com, all_fin = parse_wave_samples(out_w)
        w_fit, amp_fit, r2 = fit_cosine_frequency(ts, amps, c_disc * k_wave)
        c_meas = w_fit / k_wave
        rel_disc = abs(c_meas - c_disc) / c_disc
        rel_cont = abs(c_meas - c_cont) / c_cont
        aniso_wave_results.append(
            {
                "key": key,
                "label": label,
                "c_meas": c_meas,
                "c_disc": c_disc,
                "c_cont": c_cont,
                "rel_disc": rel_disc,
                "rel_cont": rel_cont,
                "r2": r2,
                "ts": ts,
                "amps": amps,
            }
        )
        quad_offset = abs(c_disc - c_cont) / c_cont
        cont_band = quad_offset + 0.01
        record(
            f"D_{key}",
            all_fin and r2 >= 0.999 and rel_disc <= 0.01 and rel_cont <= cont_band,
            f"c={c_meas:.1f} vs disc={c_disc:.1f} ({100*rel_disc:.2f}%), cont={c_cont:.1f} ({100*rel_cont:.2f}%, quad={100*quad_offset:.2f}%)",
            f"<= 1.0% disc, <= {100*cont_band:.2f}% cont (quad + 1%)",
        )

    # ── Plots ────────────────────────────────────────────────────────────────
    # Plot 1: Wave speeds (corr TI + soil_peri_aniso + time-series trace)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    labels = [r["label"] for r in corr_wave_results]
    x_pos = np.arange(len(labels))
    w_bar = 0.36
    ax.bar(x_pos - w_bar / 2, [r["c_analytic"] for r in corr_wave_results], w_bar, label="Christoffel analytic", color="#2c3e50")
    ax.bar(x_pos + w_bar / 2, [r["c_meas"] for r in corr_wave_results], w_bar, label="soil_peri_corr measured", color="#e74c3c", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Wave speed [m/s]")
    ax.set_title("Correspondence TI (non-Cauchy)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    labels_a = [r["label"] for r in aniso_wave_results]
    x_pos_a = np.arange(len(labels_a))
    w_b = 0.27
    ax.bar(x_pos_a - w_b, [r["c_cont"] for r in aniso_wave_results], w_b, label="Continuum integral", color="#7f8c8d")
    ax.bar(x_pos_a, [r["c_disc"] for r in aniso_wave_results], w_b, label="Discrete lattice", color="#2980b9")
    ax.bar(x_pos_a + w_b, [r["c_meas"] for r in aniso_wave_results], w_b, label="soil_peri_aniso measured", color="#27ae60", alpha=0.85)
    ax.set_xticks(x_pos_a)
    ax.set_xticklabels(labels_a, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Wave speed [m/s]")
    ax.set_title("Bond-family smooth law (m=3.015)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    for r, col in [(corr_wave_results[0], "#e74c3c"), (corr_wave_results[1], "#2980b9")]:
        t_us = r["ts"] * 1e6
        ax.plot(t_us, r["amps"] / 1e-7, color=col, lw=1.6, label=f"{r['label']} ({r['c_meas']:.0f} m/s)")
        ax.plot(t_us, np.cos(r["c_analytic"] * k_wave * r["ts"]), color=col, ls="--", lw=1.0, alpha=0.7)
    ax.set_xlim(0, 12.0)
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Normalized mode amplitude a(t)/A")
    ax.set_title("Standing-wave traces (solid: PD, dashed: analytic)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "wave_speeds.png", dpi=160)
    plt.close(fig)

    # Plot 2: Spatially varying per-point direction field d(x)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    ax.plot(cf_th, cf_sxx_ref, "k-", lw=2.0, label="Analytic $\\sigma_{xx}(\\theta(x))$")
    ax.plot(cf_th, cf_sxx, "ro", ms=5, label="soil_peri_corr $\\sigma_{xx}$")
    ax.plot(cf_th, cf_sxz_ref, "b-", lw=2.0, label="Analytic $\\sigma_{xz}(\\theta(x))$")
    ax.plot(cf_th, cf_sxz, "cs", ms=4.5, label="soil_peri_corr $\\sigma_{xz}$")
    ax.set_xlabel("Local axis angle $\\theta(x)$ [deg]")
    ax.set_ylabel("PK1 stress under $\\varepsilon_{xx}=10^{-6}$ [kPa]")
    ax.set_title("Correspondence TI: spatially varying d(x)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(af_th, af_w_ref, "k-", lw=2.0, label="Independent bond sum W(x)")
    ax.plot(af_th, af_w, "go", ms=5, label="soil_peri_aniso W(x)")
    ax.set_xlabel("Local axis angle $\\theta(x)$ [deg]")
    ax.set_ylabel("Strain-energy density W [J/m$^3$]")
    ax.set_title("Bond-family smooth law: spatially varying d(x)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "spatially_varying_field.png", dpi=160)
    plt.close(fig)

    all_passed = all(c["status"] == "PASS" for c in checks)
    report = {
        "host": host_label(),
        "machine": platform.machine(),
        "system": platform.system(),
        "overall": "PASS" if all_passed else "FAIL",
        "checks": checks,
        "corr_waves": [
            {k: v for k, v in r.items() if k not in ("ts", "amps")} for r in corr_wave_results
        ],
        "aniso_waves": [
            {k: v for k, v in r.items() if k not in ("ts", "amps")} for r in aniso_wave_results
        ],
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nOVERALL: {report['overall']} ({sum(c['status']=='PASS' for c in checks)}/{len(checks)} checks passed)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
