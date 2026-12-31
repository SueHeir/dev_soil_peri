#!/usr/bin/env python3
"""
Validation sweep for general 9-constant orthotropic correspondence peridynamics
(`crates/soil_peri_corr`, built-in `"orthotropic"` law in `ConstitutiveLawRegistry`).

Uses only the Python standard library for all continuum reference calculations
and gate checks; `matplotlib` is imported lazily only for plotting.

Checks:
  A — 3-D homogeneous patch test across 6 orientations (0°, 15°, 30°, 45°, 60°,
      general 3-D oblique frame): 6×6 stiffness vs independent Bond transformation,
      recovery of all 9 engineering constants (E1, E2, E3, nu12, nu13, nu23,
      G12, G13, G23), and explicit verification that all 3 Cauchy relations are
      lifted.
  B — Spatially varying per-point orthonormal frame field (d1(x), d2(x)) local
      stress + Newton-3rd-law momentum conservation, plus finite-strain 3-D
      objectivity (with active stabilisation) and material frame equivariance.
  C — Relaxation, force balance, and point validity across all 9 uniaxial bar runs.
  D — Off-axis free-standing 3-D uniaxial tension strip (theta in {0, 30, 45, 60, 90} deg):
      E_x(theta), both distinct lateral Poisson's ratios nu_xy(theta) & nu_xz(theta),
      extension-shear coupling eta_{xy,x}(theta), and displacement L2 error.
  E — delta-convergence ladder at off-axis theta = 30 deg (m = 3 fixed,
      delta in {4.5, 3.0, 2.25} mm).
  F — m-convergence ladder at off-axis theta = 30 deg (delta = 3.0 mm fixed,
      m in {2, 3, 4}).

Usage:
  python3 examples/pd_corr_orthotropic/sweep.py
  python3 examples/pd_corr_orthotropic/sweep.py --plot-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from _common import host_label  # noqa: E402

# ── Paths & Material Parameters ──────────────────────────────────────────────

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parent.parent
REPORT_PATH = EXAMPLE_DIR / "orthotropic_report.json"
PLOTS_DIR = EXAMPLE_DIR / "plots"
PLOT_PATH = PLOTS_DIR / "orthotropic_validation.png"

# Generic strongly orthotropic 9-constant material (E1 != E2 != E3, non-Cauchy).
MAT = {
    "e1": 120.0e9,
    "e2": 24.0e9,
    "e3": 10.0e9,
    "nu12": 0.28,
    "nu13": 0.32,
    "nu23": 0.40,
    "g12": 7.5e9,
    "g13": 5.0e9,
    "g23": 3.0e9,
    "rho": 1600.0,
}

BAR_L = 0.024
BAR_H = 0.0096
BAR_W = 0.0096
BAR_STRAIN = 1.0e-4

# ── Plain-Python Matrix Helpers ──────────────────────────────────────────────


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for k in range(k_len):
                s += A[i][k] * B[k][j]
            out[i][j] = s
    return out


def mat_transpose(A: list[list[float]]) -> list[list[float]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_inv(A: list[list[float]]) -> list[list[float]]:
    n = len(A)
    aug = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) <= 1e-300:
            raise ValueError("singular matrix")
        inv_d = 1.0 / diag
        for j in range(2 * n):
            aug[col][j] *= inv_d
        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            if f != 0.0:
                for j in range(2 * n):
                    aug[r][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


def frob_norm(A: list[list[float]]) -> float:
    return math.sqrt(sum(v * v for row in A for v in row))


def frob_diff(A: list[list[float]], B: list[list[float]]) -> float:
    return math.sqrt(
        sum(
            (A[i][j] - B[i][j]) ** 2
            for i in range(len(A))
            for j in range(len(A[0]))
        )
    )


# ── Independent Plain-Python Orthotropic Continuum Reference ─────────────────


def local_compliance_voigt(m: dict[str, float]) -> list[list[float]]:
    """6x6 compliance matrix S in Voigt ordering (11, 22, 33, 23, 13, 12)."""
    e1, e2, e3 = m["e1"], m["e2"], m["e3"]
    nu12, nu13, nu23 = m["nu12"], m["nu13"], m["nu23"]
    g12, g13, g23 = m["g12"], m["g13"], m["g23"]
    S = [[0.0] * 6 for _ in range(6)]
    S[0][0] = 1.0 / e1
    S[1][1] = 1.0 / e2
    S[2][2] = 1.0 / e3
    S[0][1] = S[1][0] = -nu12 / e1
    S[0][2] = S[2][0] = -nu13 / e1
    S[1][2] = S[2][1] = -nu23 / e2
    S[3][3] = 1.0 / g23
    S[4][4] = 1.0 / g13
    S[5][5] = 1.0 / g12
    return S


def local_stiffness_voigt(m: dict[str, float]) -> list[list[float]]:
    return mat_inv(local_compliance_voigt(m))


def orthonormal_frame(d1: list[float], d2: list[float]) -> list[list[float]]:
    """Proper orthogonal Q = [e1, e2, e3] whose columns are orthonormal axes."""
    n1 = math.sqrt(sum(x * x for x in d1))
    e1 = [x / n1 for x in d1]
    proj = sum(d2[i] * e1[i] for i in range(3))
    u2 = [d2[i] - proj * e1[i] for i in range(3)]
    n2 = math.sqrt(sum(x * x for x in u2))
    e2 = [x / n2 for x in u2]
    e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ]
    return [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ]


def bond_matrix(Q: list[list[float]]) -> list[list[float]]:
    """6x6 Bond stress transformation matrix M(Q) for Voigt (xx,yy,zz,yz,xz,xy).

    Maps local stress voigt vector sigma_loc -> sigma_glob = M(Q) sigma_loc,
    so C_glob = M(Q) C_loc M(Q)^T (Auld 1973; Ting 1996).
    """
    a = Q
    M = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            M[i][j] = a[i][j] * a[i][j]
    pairs = [(1, 2), (0, 2), (0, 1)]
    for i in range(3):
        for col, (p, q) in enumerate(pairs, start=3):
            M[i][col] = 2.0 * a[i][p] * a[i][q]
    for row, (i, j) in enumerate(pairs, start=3):
        for col in range(3):
            M[row][col] = a[i][col] * a[j][col]
    for row, (i, j) in enumerate(pairs, start=3):
        for col, (p, q) in enumerate(pairs, start=3):
            M[row][col] = a[i][p] * a[j][q] + a[i][q] * a[j][p]
    return M


def rotated_stiffness(
    m: dict[str, float], d1: list[float], d2: list[float]
) -> list[list[float]]:
    Q = orthonormal_frame(d1, d2)
    M = bond_matrix(Q)
    C_loc = local_stiffness_voigt(m)
    return mat_mul(mat_mul(M, C_loc), mat_transpose(M))


def off_axis_uniaxial_exact(m: dict[str, float], theta_deg: float) -> dict[str, float]:
    """Exact 3-D continuum uniaxial stress response along x for rotation theta about z."""
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)
    C_glob = rotated_stiffness(m, [c, s, 0.0], [-s, c, 0.0])
    S_glob = mat_inv(C_glob)
    s11 = S_glob[0][0]
    return {
        "E_x": 1.0 / s11,
        "nu_xy": -S_glob[1][0] / s11,
        "nu_xz": -S_glob[2][0] / s11,
        "eta_xy_x": S_glob[5][0] / s11,
    }


def engineering_constants_from_stiffness(C: list[list[float]]) -> dict[str, float]:
    S = mat_inv(C)
    e1 = 1.0 / S[0][0]
    e2 = 1.0 / S[1][1]
    e3 = 1.0 / S[2][2]
    nu12 = -S[0][1] * e1
    nu13 = -S[0][2] * e1
    nu23 = -S[1][2] * e2
    g23 = 1.0 / S[3][3]
    g13 = 1.0 / S[4][4]
    g12 = 1.0 / S[5][5]
    return {
        "e1": e1,
        "e2": e2,
        "e3": e3,
        "nu12": nu12,
        "nu13": nu13,
        "nu23": nu23,
        "g12": g12,
        "g13": g13,
        "g23": g23,
    }


def gauge_displacement_l2(
    moments: dict[str, float], strain: float, exact: dict[str, float]
) -> float:
    """Exact relative L2 displacement error in the central gauge region."""
    a = strain
    b = exact["eta_xy_x"] * strain
    c = -exact["nu_xy"] * strain
    d = -exact["nu_xz"] * strain
    norm_ex_sq = (
        (a * a + b * b) * moments["sum_rx_sq"]
        + c * c * moments["sum_ry_sq"]
        + d * d * moments["sum_rz_sq"]
        + 2.0 * b * c * moments["sum_rx_ry"]
    )
    dot_u_ex = (
        a * moments["sum_ux_rx"]
        + b * moments["sum_uy_rx"]
        + c * moments["sum_uy_ry"]
        + d * moments["sum_uz_rz"]
    )
    err_sq = max(0.0, moments["sum_u_sq"] - 2.0 * dot_u_ex + norm_ex_sq)
    return math.sqrt(err_sq / norm_ex_sq)


def interp_linear(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


def profile_self_diff(prof_a: list[list[float]], prof_b: list[list[float]]) -> float:
    """Relative L2 difference between centerline uy(x) profiles interpolated onto prof_a's x grid."""
    xa = [p[0] for p in prof_a]
    uya = [p[2] for p in prof_a]
    xb = [p[0] for p in prof_b]
    uyb = [p[2] for p in prof_b]
    uyb_interp = [interp_linear(x, xb, uyb) for x in xa]
    denom = math.sqrt(sum(v * v for v in uyb_interp))
    if denom <= 0.0:
        return 0.0
    num = math.sqrt(sum((uya[i] - uyb_interp[i]) ** 2 for i in range(len(xa))))
    return num / denom


def fit_log_slope(xs: list[float], ys: list[float]) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    num = sum((lx[i] - mx) * (ly[i] - my) for i in range(n))
    den = sum((lx[i] - mx) ** 2 for i in range(n))
    return num / den


# ── TOML Generators & Driver Invocation ──────────────────────────────────────


def make_patch_toml() -> str:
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
skin_fraction = 1.15
bin_size = 0.0036
every = 1000000
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "ortho_solid"
youngs_mod = 24.0e9
poisson_ratio = 0.30
density = {MAT["rho"]}

[[dev_soil_peri.lattice]]
material = "ortho_solid"
min = [0.0, 0.0, 0.0]
max = [0.016, 0.016, 0.016]
spacing = 0.001

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[[peri_corr.materials]]
material = "ortho_solid"
law = "orthotropic"
e1 = {MAT["e1"]}
e2 = {MAT["e2"]}
e3 = {MAT["e3"]}
nu12 = {MAT["nu12"]}
nu13 = {MAT["nu13"]}
nu23 = {MAT["nu23"]}
g12 = {MAT["g12"]}
g13 = {MAT["g13"]}
g23 = {MAT["g23"]}

[bench]
mode = "patch"

[run]
steps = 1
dt = 0.0
thermo = 1
"""


def make_uniaxial_toml(
    theta_deg: float, dx: float, delta: float, dt: float, steps: int
) -> str:
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)
    pad = max(0.008, 2.0 * delta)
    bin_size = max(delta + 0.6 * dx, 1.05 * delta)
    return f"""
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-pad:.6f}
x_high = {BAR_L + pad:.6f}
y_low = {-pad:.6f}
y_high = {BAR_H + pad:.6f}
z_low = {-pad:.6f}
z_high = {BAR_W + pad:.6f}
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
name = "ortho_solid"
youngs_mod = 24.0e9
poisson_ratio = 0.30
density = {MAT["rho"]}

[[dev_soil_peri.lattice]]
material = "ortho_solid"
min = [0.0, 0.0, 0.0]
max = [{BAR_L:.6f}, {BAR_H:.6f}, {BAR_W:.6f}]
spacing = {dx:.6f}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[[peri_corr.materials]]
material = "ortho_solid"
law = "orthotropic"
e1 = {MAT["e1"]}
e2 = {MAT["e2"]}
e3 = {MAT["e3"]}
nu12 = {MAT["nu12"]}
nu13 = {MAT["nu13"]}
nu23 = {MAT["nu23"]}
g12 = {MAT["g12"]}
g13 = {MAT["g13"]}
g23 = {MAT["g23"]}
d1 = [{c:.16e}, {s:.16e}, 0.0]
d2 = [{-s:.16e}, {c:.16e}, 0.0]

[bench]
mode = "uniaxial"
min = [0.0, 0.0, 0.0]
max = [{BAR_L:.6f}, {BAR_H:.6f}, {BAR_W:.6f}]
strain = {BAR_STRAIN:.12e}
collar = {delta:.6f}
theta_deg = {theta_deg:.6f}
report_every = {max(1, steps // 5)}

[run]
steps = {steps}
dt = {dt:.12e}
thermo = {steps}
"""


def build_binary() -> Path:
    cmd = [
        "cargo",
        "build",
        "--release",
        "--example",
        "pd_corr_orthotropic",
        "--no-default-features",
        "--features",
        "precision-double",
    ]
    print(f"[build] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cargo build failed with exit code {res.returncode}")
    exe = REPO_ROOT / "target" / "release" / "examples" / "pd_corr_orthotropic"
    if not exe.exists():
        raise FileNotFoundError(f"expected binary at {exe}")
    return exe


def run_case(exe: Path, name: str, toml_text: str, timeout_s: int = 1800) -> dict:
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=f"_{name}.toml", delete=False
    ) as fh:
        fh.write(toml_text)
        cfg_path = Path(fh.name)
    try:
        proc = subprocess.run(
            [str(exe), str(cfg_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    finally:
        cfg_path.unlink(missing_ok=True)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"case '{name}' failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("ORTHO_JSON:"):
            payload = json.loads(line.split("ORTHO_JSON:", 1)[1].strip())
            payload["wall_s"] = elapsed
            print(f"  [done] {name:<12s} wall={elapsed:5.2f}s", flush=True)
            return payload
    raise RuntimeError(
        f"case '{name}' produced no ORTHO_JSON line:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ── Evaluation & Gates ───────────────────────────────────────────────────────


def evaluate_report(raw: dict) -> tuple[dict, bool]:
    checks: list[dict] = []

    def record(cid: str, desc: str, passed: bool, detail: str) -> None:
        checks.append(
            {"id": cid, "description": desc, "passed": bool(passed), "detail": detail}
        )
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {cid}: {desc} — {detail}", flush=True)

    # ── Check A: Homogeneous Patch & 9-Constant Recovery ──
    patch = raw["patch"]
    max_f_err = 0.0
    max_force_res = 0.0
    max_c_rel = 0.0
    c_rel_by_orient = {}
    c0_pd = None
    for o in patch["orientations"]:
        C_pd = o["c_voigt"]
        C_ex = rotated_stiffness(MAT, o["d1"], o["d2"])
        rel = frob_diff(C_pd, C_ex) / frob_norm(C_ex)
        c_rel_by_orient[o["label"]] = rel
        max_c_rel = max(max_c_rel, rel)
        max_f_err = max(max_f_err, o["max_f_err"])
        max_force_res = max(max_force_res, o["max_force_res"])
        if o["label"] == "deg_0":
            c0_pd = C_pd

    rec_consts = engineering_constants_from_stiffness(c0_pd)
    const_rel = {
        k: abs(rec_consts[k] - MAT[k]) / abs(MAT[k])
        for k in ("e1", "e2", "e3", "nu12", "nu13", "nu23", "g12", "g13", "g23")
    }
    max_const_rel = max(const_rel.values())
    cauchy_12_66 = abs(c0_pd[0][1] - c0_pd[5][5]) / abs(c0_pd[0][1])
    cauchy_13_55 = abs(c0_pd[0][2] - c0_pd[4][4]) / abs(c0_pd[4][4])
    cauchy_23_44 = abs(c0_pd[1][2] - c0_pd[3][3]) / abs(c0_pd[1][2])

    record(
        "A1",
        "Patch 6x6 stiffness vs Bond rotation (6 orientations incl. 3-D oblique)",
        max_c_rel <= 1e-4 and max_f_err <= 1e-12 and max_force_res <= 1e-8,
        f"max_C_rel={max_c_rel:.3e}, max_F_err={max_f_err:.3e}, max_force={max_force_res:.3e} N",
    )
    record(
        "A2",
        "All 9 engineering constants recovered & Cauchy relations lifted",
        max_const_rel <= 1e-4
        and cauchy_12_66 > 0.10
        and cauchy_13_55 > 0.03
        and cauchy_23_44 > 0.25,
        f"max_9const_rel={max_const_rel:.3e}, non-Cauchy=({cauchy_12_66:.3f}, {cauchy_13_55:.3f}, {cauchy_23_44:.3f})",
    )

    # ── Check B: Spatially Varying Frame Field & Objectivity ──
    vf = patch["varying_field"]
    obj = patch["objectivity"]
    record(
        "B1",
        "Spatially varying orthonormal frame field (d1(x), d2(x)) & momentum balance",
        vf["max_pk1_rel_err"] <= 1e-4 and vf["momentum_rel"] <= 1e-12,
        f"pk1_rel={vf['max_pk1_rel_err']:.3e}, momentum_rel={vf['momentum_rel']:.3e}",
    )
    record(
        "B2",
        "Finite-strain 3-D objectivity (active T_stab) & material frame equivariance",
        obj["f_err"] <= 1e-10
        and obj["p_err"] <= 1e-10
        and obj["force_err"] <= 1e-10
        and obj["equivariance_p_err"] <= 1e-11,
        f"F={obj['f_err']:.2e}, P={obj['p_err']:.2e}, force={obj['force_err']:.2e}, equiv_P={obj['equivariance_p_err']:.2e}",
    )

    # ── Enrich all uniaxial runs with exact continuum comparison ──
    bar_names = [
        "angle_0",
        "angle_30",
        "angle_45",
        "angle_60",
        "angle_90",
        "delta_3p6",
        "delta_1p8",
        "m_2",
        "m_4",
    ]
    bar_metrics = {}
    max_resid = 0.0
    max_rbal = 0.0
    all_valid = True
    for name in bar_names:
        r = raw["bars"][name]
        ex = off_axis_uniaxial_exact(MAT, r["theta_deg"])
        l2 = gauge_displacement_l2(r["gauge_moments"], r["strain"], ex)
        e_int_rel = abs(r["e_x_interior"] - ex["E_x"]) / ex["E_x"]
        e_col_rel = abs(r["e_x_collar"] - ex["E_x"]) / ex["E_x"]
        nu_xy_err = abs(r["nu_xy"] - ex["nu_xy"])
        nu_xz_err = abs(r["nu_xz"] - ex["nu_xz"])
        eta_err = abs(r["eta_xy_x"] - ex["eta_xy_x"])
        bar_metrics[name] = {
            "theta_deg": r["theta_deg"],
            "dx": r["dx"],
            "delta": r["delta"],
            "m": r["m"],
            "nlocal": r["nlocal"],
            "valid": r["valid"],
            "resid_rel": r["resid_rel"],
            "r_bal": r["r_bal"],
            "E_x_exact": ex["E_x"],
            "E_x_interior": r["e_x_interior"],
            "E_x_collar": r["e_x_collar"],
            "E_x_int_rel": e_int_rel,
            "E_x_col_rel": e_col_rel,
            "nu_xy_exact": ex["nu_xy"],
            "nu_xy": r["nu_xy"],
            "nu_xy_err": nu_xy_err,
            "nu_xz_exact": ex["nu_xz"],
            "nu_xz": r["nu_xz"],
            "nu_xz_err": nu_xz_err,
            "eta_exact": ex["eta_xy_x"],
            "eta": r["eta_xy_x"],
            "eta_err": eta_err,
            "L2_rel": l2,
            "wall_s": r["wall_s"],
        }
        max_resid = max(max_resid, r["resid_rel"])
        max_rbal = max(max_rbal, r["r_bal"])
        if r["valid"] != r["nlocal"]:
            all_valid = False

    record(
        "C1",
        "Relaxation, force balance & point validity across all 9 uniaxial runs",
        all_valid and max_resid <= 1e-2 and max_rbal <= 2e-2,
        f"all_valid={all_valid}, max_resid_rel={max_resid:.3e}, max_r_bal={max_rbal:.3e}",
    )

    # ── Check D: Off-Axis Orientation Sweep (0, 30, 45, 60, 90 deg) ──
    angle_names = ["angle_0", "angle_30", "angle_45", "angle_60", "angle_90"]
    max_e_int_ang = max(bar_metrics[k]["E_x_int_rel"] for k in angle_names)
    max_nu_xy_ang = max(bar_metrics[k]["nu_xy_err"] for k in angle_names)
    max_nu_xz_ang = max(bar_metrics[k]["nu_xz_err"] for k in angle_names)
    max_eta_ang = max(bar_metrics[k]["eta_err"] for k in angle_names)
    max_l2_ang = max(bar_metrics[k]["L2_rel"] for k in angle_names)
    nu_split_0 = abs(bar_metrics["angle_0"]["nu_xy"] - bar_metrics["angle_0"]["nu_xz"])
    eta_30 = abs(bar_metrics["angle_30"]["eta"])
    record(
        "D1",
        "Off-axis uniaxial strip (0..90 deg): E_x, distinct nu_xy/nu_xz, eta_{xy,x}, L2",
        max_e_int_ang <= 0.03
        and max_nu_xy_ang <= 0.025
        and max_nu_xz_ang <= 0.025
        and max_eta_ang <= 0.05
        and max_l2_ang <= 0.05
        and nu_split_0 >= 0.02
        and eta_30 > 0.3,
        (
            f"max_E_int={max_e_int_ang*100:.2f}%, max_dnu_xy={max_nu_xy_ang:.4f}, "
            f"max_dnu_xz={max_nu_xz_ang:.4f}, max_deta={max_eta_ang:.4f}, "
            f"max_L2={max_l2_ang*100:.2f}%, |nu_xy-nu_xz|(0°)={nu_split_0:.4f}, |eta(30°)|={eta_30:.3f}"
        ),
    )

    # ── Check E: delta-convergence ladder (theta = 30 deg, m = 3) ──
    d_keys = ["delta_3p6", "angle_30", "delta_1p8"]
    deltas = [bar_metrics[k]["delta"] for k in d_keys]
    d_l2 = [bar_metrics[k]["L2_rel"] for k in d_keys]
    d_ecol = [bar_metrics[k]["E_x_col_rel"] for k in d_keys]
    d_eint = [bar_metrics[k]["E_x_int_rel"] for k in d_keys]
    rate_l2 = fit_log_slope(deltas, d_l2)
    rate_ecol = fit_log_slope(deltas, d_ecol)
    d_mono_l2 = d_l2[0] > d_l2[1] > d_l2[2]
    d_mono_ecol = d_ecol[0] > d_ecol[1] > d_ecol[2]
    record(
        "E1",
        "delta-convergence ladder at theta=30 deg (m=3, delta=3.6, 2.4, 1.8 mm)",
        d_mono_l2
        and d_mono_ecol
        and (0.5 <= rate_l2 <= 3.0)
        and d_eint[-1] <= 0.02
        and d_l2[-1] <= 0.03,
        (
            f"L2={[round(v*100, 2) for v in d_l2]}% (rate={rate_l2:.2f}), "
            f"E_col={[round(v*100, 2) for v in d_ecol]}% (rate={rate_ecol:.2f}), "
            f"finest E_int={d_eint[-1]*100:.2f}%"
        ),
    )

    # ── Check F: m-convergence ladder (theta = 30 deg, delta = 2.4 mm) ──
    m_keys = ["m_2", "angle_30", "m_4"]
    ms = [bar_metrics[k]["m"] for k in m_keys]
    m_l2 = [bar_metrics[k]["L2_rel"] for k in m_keys]
    diff_23 = profile_self_diff(
        raw["bars"]["m_2"]["profile"], raw["bars"]["angle_30"]["profile"]
    )
    diff_34 = profile_self_diff(
        raw["bars"]["angle_30"]["profile"], raw["bars"]["m_4"]["profile"]
    )
    self_rate = math.log(diff_23 / diff_34) / math.log(3.0 / 2.0) if diff_34 > 0 else 0.0
    m_plateau_ratio = max(m_l2) / min(m_l2)
    record(
        "F1",
        "m-convergence ladder at theta=30 deg (delta=2.4 mm, m=2, 3, 4)",
        diff_34 < diff_23 and self_rate >= 0.8 and m_plateau_ratio <= 2.0,
        (
            f"L2_plateau={[round(v*100, 2) for v in m_l2]}% (ratio={m_plateau_ratio:.2f}), "
            f"profile_self_diff=({diff_23:.3e} -> {diff_34:.3e}, rate={self_rate:.2f})"
        ),
    )

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "host": raw["host"],
        "arch": raw["arch"],
        "os": raw["os"],
        "material": MAT,
        "patch_summary": {
            "c_rel_by_orient": c_rel_by_orient,
            "recovered_constants": rec_consts,
            "const_rel_err": const_rel,
            "non_cauchy_ratios": {
                "c12_vs_c66": cauchy_12_66,
                "c13_vs_c55": cauchy_13_55,
                "c23_vs_c44": cauchy_23_44,
            },
            "varying_field": vf,
            "objectivity": obj,
        },
        "bars": bar_metrics,
        "delta_convergence": {
            "deltas_mm": [d * 1e3 for d in deltas],
            "L2_rel": d_l2,
            "E_x_col_rel": d_ecol,
            "E_x_int_rel": d_eint,
            "rate_L2": rate_l2,
            "rate_E_col": rate_ecol,
        },
        "m_convergence": {
            "ms": ms,
            "L2_rel": m_l2,
            "profile_diff_23": diff_23,
            "profile_diff_34": diff_34,
            "self_rate": self_rate,
        },
        "checks": checks,
        "all_passed": all_passed,
    }
    return summary, all_passed


# ── Plotting ─────────────────────────────────────────────────────────────────


def make_plots(summary: dict, require_matplotlib: bool = False) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        if require_matplotlib:
            raise
        print("[plot] matplotlib not installed on this host; skipping plot generation (run --plot-only where matplotlib is available)", flush=True)
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), dpi=150)

    # Panel 1: Off-axis Young's modulus E_x(theta)
    ax = axes[0, 0]
    thetas_cont = [0.5 * i for i in range(181)]
    ex_cont = [off_axis_uniaxial_exact(MAT, th)["E_x"] * 1e-9 for th in thetas_cont]
    angle_keys = ["angle_0", "angle_30", "angle_45", "angle_60", "angle_90"]
    th_pts = [summary["bars"][k]["theta_deg"] for k in angle_keys]
    e_int_pts = [summary["bars"][k]["E_x_interior"] * 1e-9 for k in angle_keys]
    e_col_pts = [summary["bars"][k]["E_x_collar"] * 1e-9 for k in angle_keys]
    ax.plot(thetas_cont, ex_cont, "k-", lw=1.8, label="3-D orthotropic continuum")
    ax.plot(th_pts, e_int_pts, "o", ms=7, color="#1f77b4", label="soil_peri_corr interior")
    ax.plot(th_pts, e_col_pts, "s", ms=6, mfc="none", color="#d62728", label="soil_peri_corr collar")
    ax.set_xlabel("Off-axis angle θ [deg]")
    ax.set_ylabel("Apparent modulus $E_x(\\theta)$ [GPa]")
    ax.set_title("Off-axis uniaxial modulus ($\\delta = 2.4$ mm, $m = 3$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Distinct lateral Poisson ratios & extension-shear coupling
    ax = axes[0, 1]
    nuxy_c = [off_axis_uniaxial_exact(MAT, th)["nu_xy"] for th in thetas_cont]
    nuxz_c = [off_axis_uniaxial_exact(MAT, th)["nu_xz"] for th in thetas_cont]
    eta_c = [off_axis_uniaxial_exact(MAT, th)["eta_xy_x"] for th in thetas_cont]
    ax.plot(thetas_cont, nuxy_c, "-", color="#1f77b4", lw=1.6, label="$\\nu_{xy}(\\theta)$ exact")
    ax.plot(thetas_cont, nuxz_c, "--", color="#2ca02c", lw=1.6, label="$\\nu_{xz}(\\theta)$ exact")
    ax.plot(thetas_cont, eta_c, "-.", color="#ff7f0e", lw=1.6, label="$\\eta_{xy,x}(\\theta)$ exact")
    ax.plot(th_pts, [summary["bars"][k]["nu_xy"] for k in angle_keys], "o", color="#1f77b4", ms=6)
    ax.plot(th_pts, [summary["bars"][k]["nu_xz"] for k in angle_keys], "^", color="#2ca02c", ms=6)
    ax.plot(th_pts, [summary["bars"][k]["eta"] for k in angle_keys], "s", color="#ff7f0e", ms=6)
    ax.axhline(0.0, color="gray", lw=0.7)
    ax.set_xlabel("Off-axis angle θ [deg]")
    ax.set_ylabel("Strain ratio")
    ax.set_title("3-D lateral contraction ($\\nu_{xy} \\neq \\nu_{xz}$) & shear coupling")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Panel 3: delta-convergence at theta = 30 deg, m = 3
    ax = axes[1, 0]
    dc = summary["delta_convergence"]
    ds = dc["deltas_mm"]
    ax.loglog(
        ds,
        [v * 100.0 for v in dc["L2_rel"]],
        "o-",
        color="#1f77b4",
        lw=1.8,
        label=f"Disp. $L_2$ (rate {dc['rate_L2']:.2f})",
    )
    ax.loglog(
        ds,
        [v * 100.0 for v in dc["E_x_col_rel"]],
        "s-",
        color="#d62728",
        lw=1.8,
        label=f"Collar $E_x$ (rate {dc['rate_E_col']:.2f})",
    )
    ax.loglog(
        ds,
        [v * 100.0 for v in dc["E_x_int_rel"]],
        "^-",
        color="#2ca02c",
        lw=1.6,
        label="Interior $E_x$",
    )
    ref_y = [(dc["L2_rel"][1] * 100.0) * (d / ds[1]) for d in ds]
    ax.loglog(ds, ref_y, "k:", lw=1.2, label="$O(\\delta)$ reference")
    ax.set_xlabel("Horizon $\\delta$ [mm] (fixed $m = 3$)")
    ax.set_ylabel("Relative error [%]")
    ax.set_title("$\\delta$-convergence at $\\theta = 30^\\circ$ ($m = 3$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: m-convergence at theta = 30 deg, delta = 3.0 mm
    ax = axes[1, 1]
    mc = summary["m_convergence"]
    ax.plot(
        mc["ms"],
        [v * 100.0 for v in mc["L2_rel"]],
        "o-",
        color="#1f77b4",
        lw=1.8,
        label="Disp. $L_2$ vs local continuum [%]",
    )
    ax2 = ax.twinx()
    ax2.semilogy(
        [2.5, 3.5],
        [mc["profile_diff_23"], mc["profile_diff_34"]],
        "s--",
        color="#9467bd",
        lw=1.8,
        label=f"$u_y(x)$ self-diff (rate {mc['self_rate']:.2f})",
    )
    ax.set_xlabel("Horizon ratio $m = \\delta / \\Delta x$ (fixed $\\delta = 2.4$ mm)")
    ax.set_ylabel("Continuum $L_2$ error [%]", color="#1f77b4")
    ax2.set_ylabel("Centerline $u_y(x)$ self-diff", color="#9467bd")
    ax.set_title("$m$-convergence at $\\theta = 30^\\circ$ ($\\delta = 2.4$ mm)")
    ax.set_xticks(mc["ms"])
    ax.grid(True, alpha=0.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.suptitle(
        f"9-Constant Orthotropic Correspondence Peridynamics Validation "
        f"({summary['host']}, {summary['arch']})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {PLOT_PATH}", flush=True)


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate plots from existing orthotropic_report.json without running Rust.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent case workers (default: 4).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated subset of case names to run (skips full gate evaluation).",
    )
    args = parser.parse_args()

    if args.plot_only:
        summary = json.loads(REPORT_PATH.read_text())
        make_plots(summary, require_matplotlib=True)
        return 0 if summary.get("all_passed") else 1

    exe = build_binary()

    # Define all 10 independent cases in LPT order (heaviest first) for high parallelism.
    # Total physical relaxation time T >= 280 us for off-axis shear-flexure equilibrium.
    cases: list[tuple[str, str]] = [
        ("m_4", make_uniaxial_toml(30.0, 0.0006, 0.0024, 2.6e-8, 11000)),
        ("delta_1p8", make_uniaxial_toml(30.0, 0.0006, 0.0018, 2.6e-8, 11000)),
        ("angle_30", make_uniaxial_toml(30.0, 0.0008, 0.0024, 3.5e-8, 9000)),
        ("angle_0", make_uniaxial_toml(0.0, 0.0008, 0.0024, 3.5e-8, 6000)),
        ("angle_45", make_uniaxial_toml(45.0, 0.0008, 0.0024, 3.5e-8, 9000)),
        ("angle_60", make_uniaxial_toml(60.0, 0.0008, 0.0024, 3.5e-8, 9000)),
        ("angle_90", make_uniaxial_toml(90.0, 0.0008, 0.0024, 3.5e-8, 6000)),
        ("delta_3p6", make_uniaxial_toml(30.0, 0.0012, 0.0036, 5.0e-8, 6000)),
        ("m_2", make_uniaxial_toml(30.0, 0.0012, 0.0024, 5.0e-8, 6000)),
        ("patch", make_patch_toml()),
    ]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        cases = [(n, t) for n, t in cases if n in wanted]

    print(
        f"[sweep] launching {len(cases)} cases with max_workers={args.workers}",
        flush=True,
    )
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(run_case, exe, name, toml_txt): name
            for name, toml_txt in cases
        }
        for fut in as_completed(futs):
            name = futs[fut]
            results[name] = fut.result()

    if args.only:
        for name, r in results.items():
            if name == "patch":
                mf = max(o["max_force_res"] for o in r["orientations"])
                print(f"  [only] patch: max_force_res={mf:.3e} N", flush=True)
            else:
                ex = off_axis_uniaxial_exact(MAT, r["theta_deg"])
                l2 = gauge_displacement_l2(r["gauge_moments"], r["strain"], ex)
                print(
                    f"  [only] {name}: resid_rel={r['resid_rel']:.3e} "
                    f"E_int_rel={abs(r['e_x_interior']-ex['E_x'])/ex['E_x']*100:.2f}% "
                    f"E_col_rel={abs(r['e_x_collar']-ex['E_x'])/ex['E_x']*100:.2f}% "
                    f"L2={l2*100:.2f}% eta={r['eta_xy_x']:.4f} (ex={ex['eta_xy_x']:.4f})",
                    flush=True,
                )
        return 0

    raw = {
        "host": host_label(),
        "arch": platform.machine(),
        "os": platform.system(),
        "patch": results["patch"],
        "bars": {k: v for k, v in results.items() if k != "patch"},
    }

    print("[gates] evaluating against independent continuum reference:", flush=True)
    summary, all_passed = evaluate_report(raw)
    REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[report] wrote {REPORT_PATH}", flush=True)
    make_plots(summary, require_matplotlib=False)

    print(
        f"[result] {'ALL GATES PASSED' if all_passed else 'ONE OR MORE GATES FAILED'} "
        f"({sum(c['passed'] for c in summary['checks'])}/{len(summary['checks'])})",
        flush=True,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
