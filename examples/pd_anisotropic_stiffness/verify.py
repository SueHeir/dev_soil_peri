#!/usr/bin/env python3
"""Validation gate for anisotropic bond-based effective stiffness recovery.

Verifies that homogeneous affine strains applied to an interior 3D cubic point
cloud recover the effective 6x6 stiffness tensor and engineering constants from
`soil_peri_aniso::effective` (`effective.rs`) for all three directional micromodulus
laws (`isotropic`, `smooth` transversely isotropic, and `fiber_matrix`).

Pre-stated checks and pass bands (derived from physics and numerical analysis;
never relaxed after seeing numbers):

  A. CONTINUUM EFFECTIVE.RS VS CLOSED-FORM SPHERICAL INTEGRALS (d = [0, 0, 1]):
     Independently evaluates the exact closed-form spherical integrals over S^2
     for all three laws and compares against `soil_peri_aniso::effective::stiffness_tensor`:
     - `isotropic` (`c = 18 K / (pi delta^4)`): <= 1e-12 rel Frobenius, and
       exact K, E = 1.5 K, G = 0.6 K, nu = 0.25 to <= 1e-12 rel.
     - `smooth` (`c_par cos^2 + c_perp sin^2`): <= 1e-12 rel Frobenius, and
       engineering constants match compliance inversion to <= 1e-12 rel.
     - `fiber_matrix` (`c_matrix + c_fiber` for |cos(theta)| >= cos_tol):
       <= 1e-2 rel Frobenius (bounded by O(1/n_theta) Gauss-Legendre error on
       the step discontinuity at n_theta = 512).

  B. DISCRETE INTERIOR CLOUD VS INDEPENDENT PYTHON LATTICE SUM (all 3 laws, all m):
     Independently sums C_lat_IJ = (1/2) sum_{0 < |xi| <= delta} c(xi, d) |xi| m_I m_J dx^3
     in plain Python without calling Rust:
     - ||C_pd - C_lat_py||_F / ||C_lat_py||_F <= 1e-5 rel (central-difference
       polarization cancels O(eps) terms, leaving O(eps_mach / eps) ~ 1e-9).
     - Spatial uniformity of strain-energy density across all interior points:
       w_spread_rel <= 1e-8 (bounded by IEEE 754 f64 cancellation in
       (|x_j - x_i| - r0) / r0 at eps = 1e-6: ~10 * eps_mach / eps ~ 2e-9).

  C. DISCRETE RECOVERY OF EFFECTIVE.RS ACROSS m-LADDER (m = 2.015, 3.015, 4.015, 5.015, 6.015):
     Compares the discrete interior cloud stiffness C_pd against C_eff from
     `effective.rs` for all three laws:
     - At m = 6.015:
       * `isotropic`:    <= 5.0e-2 rel Frobenius, |nu_pd - 0.25| <= 2.0e-2.
       * `smooth`:       <= 5.0e-2 rel Frobenius, all 5 engineering constants
                         within <= 6.0e-2 rel of effective.rs, E_axial > E_trans.
       * `fiber_matrix`: <= 1.0e-1 rel Frobenius (discontinuous cone sampling on
                         a cubic lattice), E_axial > E_trans, C33 > C11.
     - Convergence: error at m = 6.015 is strictly smaller than at m = 2.015 for
       all three laws.

  D. STRUCTURAL INVARIANTS OF RECOVERED C_pd (all 3 laws):
     - Positive definiteness: all 6 eigenvalues of C_pd strictly positive.
     - Central-force Cauchy relations (C12=C66, C13=C55, C23=C44): <= 1e-5 rel.
     - Transverse-isotropy symmetries (C11=C22, C13=C23, C44=C55, zero
       shear-normal and shear-shear couplings) for d = [0, 0, 1]: <= 1e-8 rel.
     - Axis permutation invariance (`smooth`, m = 3.015, d = x, y, z):
       C_xx(d=x) == C_yy(d=y) == C_zz(d=z) to <= 1e-12 rel.

  E. INTERIOR LINEAR PATCH TEST (all 3 laws, all m):
     - Maximum interior force residual |F|_interior_max <= 1e-9 N abs across all
       21 homogeneous affine strain modes.

WEAKNESS, stated plainly.  This is a single-process homogeneous-deformation
patch test: the deformation is imposed affinely rather than solved dynamically
with free boundaries, and `PeriAtom::ref_pos` is not forwarded across MPI ghosts
so multi-rank execution is not claimed.  Because the bond-based path uses full
cubic cell volumes dx^3 with a sharp horizon cutoff |xi| <= delta, the discrete
cloud stiffness carries an O(1/m) Gauss-sphere discretization error relative to
the continuum spherical integral in `effective.rs`, and `effective.rs` uses
unsplit Gauss-Legendre quadrature which has O(1/n_theta) error on the step
discontinuity of the `fiber_matrix` law.

Run from the repository root:
  python3 examples/pd_anisotropic_stiffness/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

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
EXAMPLE = "pd_anisotropic_stiffness"
OUTDIR = os.path.join(HERE, "out")

# --- Pre-stated pass bands (never relaxed after seeing numbers) -------------
TOL_CONT_SMOOTH = 1.0e-12      # A: effective.rs vs closed-form (isotropic & smooth)
TOL_CONT_FIBER = 1.0e-2        # A: effective.rs vs closed-form (fiber_matrix step at n_theta=512)
TOL_DISC_INDEP = 1.0e-5        # B: discrete C_pd vs independent Python lattice sum
TOL_UNIFORMITY = 1.0e-8        # B: interior energy density spread (f64 floor ~10*eps_mach/eps)
TOL_REC_ISO_FINE = 5.0e-2      # C: isotropic C_pd vs C_eff at finest m
TOL_REC_ISO_NU_FINE = 2.0e-2   # C: isotropic |nu_pd - 0.25| at finest m
TOL_REC_SMOOTH_FINE = 5.0e-2   # C: smooth C_pd vs C_eff at finest m
TOL_REC_SMOOTH_ENG_FINE = 6.0e-2 # C: smooth engineering constants vs effective.rs at finest m
TOL_REC_FIBER_FINE = 1.0e-1    # C: fiber_matrix C_pd vs C_eff at finest m
TOL_CAUCHY_DISC = 1.0e-5       # D: discrete central-force Cauchy relations
TOL_TI_SYM = 1.0e-8            # D: discrete TI symmetries for d = [0, 0, 1]
TOL_AXIS_PERM = 1.0e-12        # D: axis permutation invariance (d = x, y, z)
TOL_PATCH_ABS = 1.0e-9         # E: interior linear patch-test force residual [N]

# --- Material & lattice parameters ------------------------------------------
DX = 0.001                     # 1 mm lattice spacing
E_ISO = 1.5e11                 # Pa -> K_bb = 2E/3 = 100 GPa
K_ISO = 2.0 * E_ISO / 3.0
C_PAR = 4.0e20                 # N/m^6 (smooth parallel)
C_PERP = 1.0e20                # N/m^6 (smooth perpendicular)
C_FIBER = 3.0e20               # N/m^6 (fiber bonus)
C_MATRIX = 1.0e20              # N/m^6 (matrix baseline)
COS_TOL = 0.8                  # half-cone angle arccos(0.8) = 36.87 deg
M_LADDER = [2.015, 3.015, 4.015, 5.015, 6.015]
QUAD_N_THETA = 512
QUAD_N_PHI = 128


# --- Pure-Python linear algebra helpers -------------------------------------

def frob_norm(mat):
    return math.sqrt(sum(v * v for row in mat for v in row))


def rel_frob_err(a, b):
    diff = [[a[i][j] - b[i][j] for j in range(6)] for i in range(6)]
    return frob_norm(diff) / frob_norm(b)


def invert_6x6(a):
    aug = [list(a[r]) + [1.0 if r == c else 0.0 for c in range(6)] for r in range(6)]
    for col in range(6):
        piv = max(range(col, 6), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-30:
            raise ValueError("singular 6x6 matrix")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = 1.0 / aug[col][col]
        aug[col] = [x * inv_p for x in aug[col]]
        for r in range(6):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * aug[col][j] for j in range(12)]
    return [row[6:] for row in aug]


def engineering_constants_z(c):
    s = invert_6x6(c)
    e_axial = 1.0 / s[2][2]
    e_trans = 2.0 / (s[0][0] + s[1][1])
    nu_t = -0.5 * (s[0][1] + s[1][0]) * e_trans
    nu_a = -0.5 * (s[0][2] + s[1][2]) * e_axial
    g_axial = 2.0 / (s[3][3] + s[4][4])
    return (e_axial, e_trans, nu_t, nu_a, g_axial)


def min_eigenvalue_sym_6x6(a):
    """Jacobi eigenvalue algorithm for a 6x6 real symmetric matrix."""
    m = [list(row) for row in a]
    for _ in range(100):
        # Find largest off-diagonal element
        p, q, max_val = 0, 1, 0.0
        for i in range(6):
            for j in range(i + 1, 6):
                if abs(m[i][j]) > max_val:
                    max_val = abs(m[i][j])
                    p, q = i, j
        if max_val < 1e-15 * max(1.0, max(abs(m[i][i]) for i in range(6))):
            break
        diff = m[q][q] - m[p][p]
        if abs(m[p][q]) < 1e-30 * abs(diff):
            t = m[p][q] / diff
        else:
            phi = diff / (2.0 * m[p][q])
            t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
            if phi < 0.0:
                t = -t
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        h = t * m[p][q]
        m[p][p] -= h
        m[q][q] += h
        m[p][q] = m[q][p] = 0.0
        for r in range(6):
            if r != p and r != q:
                mrp, mrq = m[r][p], m[r][q]
                m[r][p] = m[p][r] = mrp - s * (mrq + tau * mrp)
                m[r][q] = m[q][r] = mrq + s * (mrp - tau * mrq)
    return min(m[i][i] for i in range(6))


# --- Independent closed-form continuum references (d = [0, 0, 1]) -----------

def closed_form_isotropic(bulk):
    c11 = 1.8 * bulk
    c12 = 0.6 * bulk
    c = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            c[i][j] = c11 if i == j else c12
    for i in range(3, 6):
        c[i][i] = c12
    return c


def closed_form_smooth_z(c_par, c_perp, delta):
    fac = math.pi * (delta ** 4)
    c11 = fac * (6.0 * c_perp + c_par) / 70.0
    c12 = fac * (6.0 * c_perp + c_par) / 210.0
    c33 = fac * (2.0 * c_perp + 5.0 * c_par) / 70.0
    c13 = fac * (4.0 * c_perp + 3.0 * c_par) / 210.0
    return [
        [c11, c12, c13, 0.0, 0.0, 0.0],
        [c12, c11, c13, 0.0, 0.0, 0.0],
        [c13, c13, c33, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c13, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c13, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, c12],
    ]


def closed_form_fiber_matrix_z(c_fiber, c_matrix, cos_tol, delta):
    """Exact spherical integral of c_matrix + c_fiber * 1_{|u| >= cos_tol}."""
    fac = math.pi * (delta ** 4)
    # Matrix isotropic contribution
    c11_m = fac * c_matrix / 10.0
    c12_m = fac * c_matrix / 30.0
    # Fiber cap contribution: I_k = 2 * (1 - u0^{k+1}) / (k + 1)
    u0 = cos_tol
    i0 = 2.0 * (1.0 - u0)
    i2 = (2.0 / 3.0) * (1.0 - u0 ** 3)
    i4 = (2.0 / 5.0) * (1.0 - u0 ** 5)
    c33_f = (fac / 4.0) * c_fiber * i4
    c13_f = (fac / 8.0) * c_fiber * (i2 - i4)
    c11_f = (3.0 * fac / 32.0) * c_fiber * (i0 - 2.0 * i2 + i4)
    c12_f = (fac / 32.0) * c_fiber * (i0 - 2.0 * i2 + i4)

    c11 = c11_m + c11_f
    c12 = c12_m + c12_f
    c33 = c11_m + c33_f
    c13 = c12_m + c13_f
    return [
        [c11, c12, c13, 0.0, 0.0, 0.0],
        [c12, c11, c13, 0.0, 0.0, 0.0],
        [c13, c13, c33, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c13, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c13, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, c12],
    ]


# --- Independent plain-Python discrete lattice sum --------------------------

def eval_law_py(law_spec, xi, d_hat):
    kind = law_spec["law"]
    if kind == "isotropic":
        return law_spec["c"]
    r = math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2])
    cos_t = min(1.0, abs(xi[0] * d_hat[0] + xi[1] * d_hat[1] + xi[2] * d_hat[2]) / r)
    if kind == "smooth":
        c2 = cos_t * cos_t
        return law_spec["c_par"] * c2 + law_spec["c_perp"] * (1.0 - c2)
    if kind == "fiber_matrix":
        return (
            law_spec["c_matrix"] + law_spec["c_fiber"]
            if cos_t >= law_spec["cos_tol"]
            else law_spec["c_matrix"]
        )
    raise ValueError(f"unknown law: {kind}")


def independent_lattice_stiffness(law_spec, direction, dx, delta):
    """Plain-Python discrete cubic-lattice sum for small-strain effective C."""
    dn = math.sqrt(sum(x * x for x in direction))
    d_hat = [x / dn for x in direction]
    kmax = int(math.floor(delta / dx)) + 1
    vol = dx ** 3
    c_mat = [[0.0] * 6 for _ in range(6)]
    nbonds = 0
    for ix in range(-kmax, kmax + 1):
        for iy in range(-kmax, kmax + 1):
            for iz in range(-kmax, kmax + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                xi = [ix * dx, iy * dx, iz * dx]
                r = math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2])
                if r > delta:
                    continue
                nbonds += 1
                n = [xi[0] / r, xi[1] / r, xi[2] / r]
                c_val = eval_law_py(law_spec, xi, d_hat)
                w = 0.5 * c_val * r * vol
                m = [n[0] * n[0], n[1] * n[1], n[2] * n[2], n[1] * n[2], n[0] * n[2], n[0] * n[1]]
                for i in range(6):
                    wi = w * m[i]
                    for j in range(i, 6):
                        c_mat[i][j] += wi * m[j]
    for i in range(6):
        for j in range(i + 1, 6):
            c_mat[j][i] = c_mat[i][j]
    return c_mat, nbonds


# --- Symmetry and Cauchy-relation residuals ---------------------------------

def cauchy_residual(c):
    scale = frob_norm(c)
    return max(abs(c[0][1] - c[5][5]), abs(c[0][2] - c[4][4]), abs(c[1][2] - c[3][3])) / scale


def ti_symmetry_residual_z(c):
    scale = frob_norm(c)
    errs = [
        abs(c[0][0] - c[1][1]),
        abs(c[0][2] - c[1][2]),
        abs(c[3][3] - c[4][4]),
    ]
    for i in range(6):
        for j in range(6):
            nonzero = (i < 3 and j < 3) or (i >= 3 and i == j)
            if not nonzero:
                errs.append(abs(c[i][j]))
    return max(errs) / scale


# --- Config generation, execution, and parsing ------------------------------

def write_case_config(path, m_ratio, direction, law_spec):
    delta = m_ratio * DX
    # Need distance > delta from each face -> at least 2*ceil(m) + 3 points per side
    n_side = 2 * int(math.ceil(m_ratio)) + 4
    extent = n_side * DX
    pad = 5.0 * DX
    bin_size = delta * 1.05

    if law_spec["law"] == "isotropic":
        law_block = 'law = "isotropic"\n'
    elif law_spec["law"] == "smooth":
        law_block = (
            'law = "smooth"\n'
            f'c_par = {law_spec["c_par"]:.17e}\n'
            f'c_perp = {law_spec["c_perp"]:.17e}\n'
        )
    elif law_spec["law"] == "fiber_matrix":
        law_block = (
            'law = "fiber_matrix"\n'
            f'c_fiber = {law_spec["c_fiber"]:.17e}\n'
            f'c_matrix = {law_spec["c_matrix"]:.17e}\n'
            f'cos_tol = {law_spec["cos_tol"]:.17e}\n'
        )
    else:
        raise ValueError(f"unknown law: {law_spec}")

    text = f"""[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {-pad:.6f}
x_high = {extent + pad:.6f}
y_low = {-pad:.6f}
y_high = {extent + pad:.6f}
z_low = {-pad:.6f}
z_high = {extent + pad:.6f}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.6f}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta:.9f}

[[dev_soil_peri.materials]]
name = "aniso_solid"
youngs_mod = {E_ISO:.17e}
density = 7850.0

[[dev_soil_peri.lattice]]
material = "aniso_solid"
min = [0.0, 0.0, 0.0]
max = [{extent:.6f}, {extent:.6f}, {extent:.6f}]
spacing = {DX:.6f}

[peri_aniso]
[[peri_aniso.materials]]
material = "aniso_solid"
direction = [{direction[0]:.17e}, {direction[1]:.17e}, {direction[2]:.17e}]
{law_block}
[output]
dir = "examples/pd_anisotropic_stiffness/out"

[run]
steps = 1
dt = 0.0
thermo = 1
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def parse_output(stdout):
    data = {"c_pd": [None] * 6, "c_eff": [None] * 6}
    kv_re = re.compile(r"(\w+)=([-+0-9.eE]+)")
    for line in stdout.splitlines():
        if line.startswith("MESH "):
            data["mesh"] = {k: float(v) for k, v in kv_re.findall(line)}
        elif line.startswith("UNIFORMITY "):
            data["uniformity"] = {k: float(v) for k, v in kv_re.findall(line)}
        elif line.startswith("PATCHTEST "):
            data["patchtest"] = {k: float(v) for k, v in kv_re.findall(line)}
        elif line.startswith("CPD_ROW "):
            vals = {k: float(v) for k, v in kv_re.findall(line)}
            r = int(vals["row"])
            data["c_pd"][r] = [vals[f"c{j}"] for j in range(6)]
        elif line.startswith("CEFF_ROW "):
            vals = {k: float(v) for k, v in kv_re.findall(line)}
            r = int(vals["row"])
            data["c_eff"][r] = [vals[f"c{j}"] for j in range(6)]
        elif line.startswith("ENG_PD "):
            data["eng_pd"] = {k: float(v) for k, v in kv_re.findall(line)}
        elif line.startswith("ENG_EFF "):
            data["eng_eff"] = {k: float(v) for k, v in kv_re.findall(line)}
        elif line.strip() == "STIFFNESS_DONE":
            data["done"] = True
    if not data.get("done"):
        raise RuntimeError("driver output missing STIFFNESS_DONE sentinel")
    return data


def build_example():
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
    res = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, timeout=1800)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"cargo build failed with exit code {res.returncode}")
    bin_path = os.path.join(REPO, "target", "release", "examples", EXAMPLE)
    if not os.path.exists(bin_path):
        raise RuntimeError(f"built binary not found at {bin_path}")
    return bin_path


def run_case(bin_path, tag, m_ratio, direction, law_spec):
    cfg_path = os.path.join(OUTDIR, f"cfg_{tag}.toml")
    log_path = os.path.join(OUTDIR, f"run_{tag}.log")
    write_case_config(cfg_path, m_ratio, direction, law_spec)
    env = dict(os.environ)
    env["QUAD_N_THETA"] = str(QUAD_N_THETA)
    env["QUAD_N_PHI"] = str(QUAD_N_PHI)
    res = subprocess.run(
        [bin_path, cfg_path], cwd=REPO, text=True, capture_output=True, timeout=600, env=env
    )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(res.stdout)
        if res.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"case {tag} failed (rc={res.returncode}); see {log_path}")
    return parse_output(res.stdout)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    bin_path = build_example()

    checks = []
    report = {"host": host_label(), "cases": {}, "checks": checks}

    def record(name, passed, detail):
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # Define the three directional micromodulus laws
    laws = {
        "isotropic": lambda delta: {
            "law": "isotropic",
            "c": 18.0 * K_ISO / (math.pi * (delta ** 4)),
        },
        "smooth": lambda delta: {
            "law": "smooth",
            "c_par": C_PAR,
            "c_perp": C_PERP,
        },
        "fiber_matrix": lambda delta: {
            "law": "fiber_matrix",
            "c_fiber": C_FIBER,
            "c_matrix": C_MATRIX,
            "cos_tol": COS_TOL,
        },
    }

    # Run the m-ladder for all three laws with d = [0, 0, 1]
    z_axis = [0.0, 0.0, 1.0]
    ladder_results = {name: {} for name in laws}

    for law_name, law_fn in laws.items():
        for m in M_LADDER:
            delta = m * DX
            spec = law_fn(delta)
            tag = f"{law_name}_m{str(m).replace('.', '_')}"
            parsed = run_case(bin_path, tag, m, z_axis, spec)
            c_lat_py, nbonds_py = independent_lattice_stiffness(spec, z_axis, DX, delta)

            err_disc_py = rel_frob_err(parsed["c_pd"], c_lat_py)
            err_disc_eff = rel_frob_err(parsed["c_pd"], parsed["c_eff"])
            c_cauchy = cauchy_residual(parsed["c_pd"])
            c_ti_sym = ti_symmetry_residual_z(parsed["c_pd"])
            min_eig = min_eigenvalue_sym_6x6(parsed["c_pd"])
            spread = parsed["uniformity"]["w_spread_rel"]
            f_patch = parsed["patchtest"]["f_interior_max"]

            entry = {
                "m": m,
                "delta": delta,
                "npoints": int(parsed["mesh"]["npoints"]),
                "n_interior": int(parsed["mesh"]["n_interior"]),
                "nbonds_interior": int(parsed["mesh"]["nbonds_interior"]),
                "nbonds_py": nbonds_py,
                "err_disc_vs_py": err_disc_py,
                "err_disc_vs_eff": err_disc_eff,
                "cauchy_res": c_cauchy,
                "ti_sym_res": c_ti_sym,
                "min_eig": min_eig,
                "w_spread_rel": spread,
                "f_interior_max": f_patch,
                "eng_pd": parsed["eng_pd"],
                "eng_eff": parsed["eng_eff"],
                "c_pd": parsed["c_pd"],
                "c_eff": parsed["c_eff"],
            }
            ladder_results[law_name][m] = entry
            report["cases"][tag] = entry

    # --- CHECK A: effective.rs vs closed-form spherical integrals (at m = 3.015) ---
    m_ref = 3.015
    delta_ref = m_ref * DX

    c_iso_exact = closed_form_isotropic(K_ISO)
    err_iso_cont = rel_frob_err(ladder_results["isotropic"][m_ref]["c_eff"], c_iso_exact)
    eng_iso_eff = ladder_results["isotropic"][m_ref]["eng_eff"]
    eng_iso_err = max(
        abs(eng_iso_eff["e_axial"] - 1.5 * K_ISO) / (1.5 * K_ISO),
        abs(eng_iso_eff["e_trans"] - 1.5 * K_ISO) / (1.5 * K_ISO),
        abs(eng_iso_eff["g_axial"] - 0.6 * K_ISO) / (0.6 * K_ISO),
        abs(eng_iso_eff["nu_t"] - 0.25) / 0.25,
        abs(eng_iso_eff["nu_a"] - 0.25) / 0.25,
    )
    record(
        "A1_effective_isotropic_closed_form",
        err_iso_cont <= TOL_CONT_SMOOTH and eng_iso_err <= TOL_CONT_SMOOTH,
        f"frob_rel={err_iso_cont:.3e} eng_rel={eng_iso_err:.3e} (band <= {TOL_CONT_SMOOTH:.1e})",
    )

    c_smooth_exact = closed_form_smooth_z(C_PAR, C_PERP, delta_ref)
    err_smooth_cont = rel_frob_err(ladder_results["smooth"][m_ref]["c_eff"], c_smooth_exact)
    eng_smooth_exact = engineering_constants_z(c_smooth_exact)
    eng_smooth_eff = ladder_results["smooth"][m_ref]["eng_eff"]
    eng_smooth_err = max(
        abs(eng_smooth_eff["e_axial"] - eng_smooth_exact[0]) / abs(eng_smooth_exact[0]),
        abs(eng_smooth_eff["e_trans"] - eng_smooth_exact[1]) / abs(eng_smooth_exact[1]),
        abs(eng_smooth_eff["nu_t"] - eng_smooth_exact[2]) / abs(eng_smooth_exact[2]),
        abs(eng_smooth_eff["nu_a"] - eng_smooth_exact[3]) / abs(eng_smooth_exact[3]),
        abs(eng_smooth_eff["g_axial"] - eng_smooth_exact[4]) / abs(eng_smooth_exact[4]),
    )
    record(
        "A2_effective_smooth_closed_form",
        err_smooth_cont <= TOL_CONT_SMOOTH and eng_smooth_err <= TOL_CONT_SMOOTH,
        f"frob_rel={err_smooth_cont:.3e} eng_rel={eng_smooth_err:.3e} (band <= {TOL_CONT_SMOOTH:.1e})",
    )

    c_fiber_exact = closed_form_fiber_matrix_z(C_FIBER, C_MATRIX, COS_TOL, delta_ref)
    err_fiber_cont = rel_frob_err(ladder_results["fiber_matrix"][m_ref]["c_eff"], c_fiber_exact)
    record(
        "A3_effective_fiber_matrix_closed_form",
        err_fiber_cont <= TOL_CONT_FIBER,
        f"frob_rel={err_fiber_cont:.3e} at n_theta={QUAD_N_THETA} (band <= {TOL_CONT_FIBER:.1e})",
    )

    # --- CHECK B: discrete C_pd vs independent Python lattice sum & uniformity ---
    worst_disc_py = 0.0
    worst_spread = 0.0
    bonds_ok = True
    for law_name in laws:
        for m in M_LADDER:
            e = ladder_results[law_name][m]
            worst_disc_py = max(worst_disc_py, e["err_disc_vs_py"])
            worst_spread = max(worst_spread, e["w_spread_rel"])
            if e["nbonds_interior"] != e["nbonds_py"]:
                bonds_ok = False
    record(
        "B1_discrete_vs_independent_python_sum",
        bonds_ok and worst_disc_py <= TOL_DISC_INDEP,
        f"max_frob_rel={worst_disc_py:.3e} bonds_match={bonds_ok} (band <= {TOL_DISC_INDEP:.1e})",
    )
    record(
        "B2_interior_energy_uniformity",
        worst_spread <= TOL_UNIFORMITY,
        f"max_w_spread_rel={worst_spread:.3e} (band <= {TOL_UNIFORMITY:.1e})",
    )

    # --- CHECK C: discrete recovery of effective.rs across m-ladder ---
    m_min, m_max = M_LADDER[0], M_LADDER[-1]

    # C1: isotropic
    iso_fine = ladder_results["isotropic"][m_max]
    iso_nu_err = max(abs(iso_fine["eng_pd"]["nu_t"] - 0.25), abs(iso_fine["eng_pd"]["nu_a"] - 0.25))
    iso_ladder_str = " -> ".join(f"{ladder_results['isotropic'][m]['err_disc_vs_eff']:.4f}" for m in M_LADDER)
    iso_improved = iso_fine["err_disc_vs_eff"] < ladder_results["isotropic"][m_min]["err_disc_vs_eff"]
    record(
        "C1_recovery_isotropic_m_ladder",
        iso_fine["err_disc_vs_eff"] <= TOL_REC_ISO_FINE and iso_nu_err <= TOL_REC_ISO_NU_FINE and iso_improved,
        f"frob_rel(m={m_max})={iso_fine['err_disc_vs_eff']:.4e} (<= {TOL_REC_ISO_FINE:.1e}), "
        f"|nu-0.25|={iso_nu_err:.4e} (<= {TOL_REC_ISO_NU_FINE:.1e}), ladder=[{iso_ladder_str}]",
    )

    # C2: smooth
    sm_fine = ladder_results["smooth"][m_max]
    sm_eng_err = max(
        abs(sm_fine["eng_pd"][k] - sm_fine["eng_eff"][k]) / abs(sm_fine["eng_eff"][k])
        for k in ("e_axial", "e_trans", "nu_t", "nu_a", "g_axial")
    )
    sm_stiff = sm_fine["eng_pd"]["e_axial"] > sm_fine["eng_pd"]["e_trans"] and sm_fine["c_pd"][2][2] > sm_fine["c_pd"][0][0]
    sm_ladder_str = " -> ".join(f"{ladder_results['smooth'][m]['err_disc_vs_eff']:.4f}" for m in M_LADDER)
    sm_improved = sm_fine["err_disc_vs_eff"] < ladder_results["smooth"][m_min]["err_disc_vs_eff"]
    record(
        "C2_recovery_smooth_m_ladder",
        sm_fine["err_disc_vs_eff"] <= TOL_REC_SMOOTH_FINE
        and sm_eng_err <= TOL_REC_SMOOTH_ENG_FINE
        and sm_stiff
        and sm_improved,
        f"frob_rel(m={m_max})={sm_fine['err_disc_vs_eff']:.4e} (<= {TOL_REC_SMOOTH_FINE:.1e}), "
        f"max_eng_rel={sm_eng_err:.4e} (<= {TOL_REC_SMOOTH_ENG_FINE:.1e}), "
        f"Ea/Et={sm_fine['eng_pd']['e_axial'] / sm_fine['eng_pd']['e_trans']:.4f} "
        f"(eff={sm_fine['eng_eff']['e_axial'] / sm_fine['eng_eff']['e_trans']:.4f}), ladder=[{sm_ladder_str}]",
    )

    # C3: fiber_matrix
    fm_fine = ladder_results["fiber_matrix"][m_max]
    fm_stiff = fm_fine["eng_pd"]["e_axial"] > fm_fine["eng_pd"]["e_trans"] and fm_fine["c_pd"][2][2] > fm_fine["c_pd"][0][0]
    fm_ladder_str = " -> ".join(f"{ladder_results['fiber_matrix'][m]['err_disc_vs_eff']:.4f}" for m in M_LADDER)
    fm_improved = fm_fine["err_disc_vs_eff"] < ladder_results["fiber_matrix"][m_min]["err_disc_vs_eff"]
    record(
        "C3_recovery_fiber_matrix_m_ladder",
        fm_fine["err_disc_vs_eff"] <= TOL_REC_FIBER_FINE and fm_stiff and fm_improved,
        f"frob_rel(m={m_max})={fm_fine['err_disc_vs_eff']:.4e} (<= {TOL_REC_FIBER_FINE:.1e}), "
        f"Ea/Et={fm_fine['eng_pd']['e_axial'] / fm_fine['eng_pd']['e_trans']:.4f} "
        f"(eff={fm_fine['eng_eff']['e_axial'] / fm_fine['eng_eff']['e_trans']:.4f}), ladder=[{fm_ladder_str}]",
    )

    # --- CHECK D: structural invariants ---
    min_eig_all = min(ladder_results[l][m]["min_eig"] for l in laws for m in M_LADDER)
    worst_cauchy = max(ladder_results[l][m]["cauchy_res"] for l in laws for m in M_LADDER)
    worst_ti_sym = max(ladder_results[l][m]["ti_sym_res"] for l in laws for m in M_LADDER)
    record(
        "D1_positive_definite_all_cases",
        min_eig_all > 0.0,
        f"min_eigenvalue={min_eig_all:.3e} (> 0)",
    )
    record(
        "D2_discrete_cauchy_relations",
        worst_cauchy <= TOL_CAUCHY_DISC,
        f"max_cauchy_rel={worst_cauchy:.3e} (band <= {TOL_CAUCHY_DISC:.1e})",
    )
    record(
        "D3_discrete_ti_symmetry_z",
        worst_ti_sym <= TOL_TI_SYM,
        f"max_ti_sym_rel={worst_ti_sym:.3e} (band <= {TOL_TI_SYM:.1e})",
    )

    # D4: axis permutation invariance (smooth, m = 3.015, d = x, y, z)
    sm_spec = laws["smooth"](delta_ref)
    run_x = run_case(bin_path, "smooth_dir_x", m_ref, [1.0, 0.0, 0.0], sm_spec)
    run_y = run_case(bin_path, "smooth_dir_y", m_ref, [0.0, 1.0, 0.0], sm_spec)
    c_zz = ladder_results["smooth"][m_ref]["c_pd"][2][2]
    c_xx = run_x["c_pd"][0][0]
    c_yy = run_y["c_pd"][1][1]
    perm_err = max(abs(c_xx - c_zz), abs(c_yy - c_zz)) / c_zz
    report["axis_permutation"] = {"c_xx_dx": c_xx, "c_yy_dy": c_yy, "c_zz_dz": c_zz, "rel_err": perm_err}
    record(
        "D4_axis_permutation_invariance",
        perm_err <= TOL_AXIS_PERM,
        f"max_rel_diff={perm_err:.3e} (band <= {TOL_AXIS_PERM:.1e})",
    )

    # --- CHECK E: interior linear patch test ---
    worst_patch = max(
        max(ladder_results[l][m]["f_interior_max"] for l in laws for m in M_LADDER),
        run_x["patchtest"]["f_interior_max"],
        run_y["patchtest"]["f_interior_max"],
    )
    record(
        "E1_interior_linear_patch_test",
        worst_patch <= TOL_PATCH_ABS,
        f"max_f_interior={worst_patch:.3e} N (band <= {TOL_PATCH_ABS:.1e} N)",
    )

    all_passed = all(c["passed"] for c in checks)
    report["all_passed"] = all_passed
    report_path = os.path.join(OUTDIR, "stiffness_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport written to {report_path}")
    if all_passed:
        print("ALL CHECKS PASSED")
        return 0
    print("VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
