#!/usr/bin/env python3
"""Classical anisotropic elasticity reference formulas for validating
direction-dependent peridynamic models.

Provides pure Python 3 standard-library implementations of:
  (a) Orthotropic lamina in plane stress: compliance S, reduced stiffness Q,
      transformed reduced stiffness Qbar(theta), and off-axis modulus E_x(theta).
  (b) Transversely isotropic 3D Voigt 6x6 compliance/stiffness from five
      engineering constants and inverse recovery via Gauss-Jordan elimination.
  (c) Bond-based peridynamic Cauchy-relation checks (C12=C66, C13=C55, C23=C44)
      and residual metrics.

Usage:
  python3 reference.py selftest
  python3 reference.py table [--section all|lamina|ti|cauchy] [...]
"""

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Sequence, Tuple

Matrix = List[List[float]]


def _cos_sin_deg(theta_deg: float) -> Tuple[float, float]:
    """Return (cos(theta), sin(theta)) for theta in degrees.

    Multiples of 90 degrees return exact values (-1.0, 0.0, 1.0) to avoid
    floating-point drift at cardinal orientations.
    """
    rem = theta_deg % 360.0
    if rem == 0.0:
        return 1.0, 0.0
    if rem == 90.0:
        return 0.0, 1.0
    if rem == 180.0:
        return -1.0, 0.0
    if rem == 270.0:
        return 0.0, -1.0
    rad = math.radians(theta_deg)
    return math.cos(rad), math.sin(rad)


def _validate_lamina_constants(
    E1: float, E2: float, nu12: float, G12: float
) -> float:
    """Validate plane-stress orthotropic constants and return delta = 1 - nu12*nu21."""
    if E1 <= 0.0 or E2 <= 0.0 or G12 <= 0.0:
        raise ValueError("E1, E2, and G12 must be strictly positive.")
    nu21 = nu12 * (E2 / E1)
    delta = 1.0 - nu12 * nu21
    if delta <= 0.0:
        raise ValueError(
            f"Thermodynamic stability violated: 1 - nu12*nu21 = {delta:.6e} <= 0."
        )
    return delta


def _validate_ti_constants(
    Ep: float, Ea: float, nu_p: float, nu_ap: float, Ga: float
) -> float:
    """Validate 3D transversely isotropic engineering constants and return Gp.

    Isotropy plane is the 1-2 plane; symmetry axis is the 3-axis.
    Stability requires Ep > 0, Ea > 0, Ga > 0, nu_p > -1, and
    1 - nu_p - 2 * nu_ap^2 * (Ep / Ea) > 0.
    """
    if Ep <= 0.0 or Ea <= 0.0 or Ga <= 0.0:
        raise ValueError("Ep, Ea, and Ga must be strictly positive.")
    if nu_p <= -1.0:
        raise ValueError("nu_p must be strictly greater than -1.")
    det_factor = 1.0 - nu_p - 2.0 * (nu_ap * nu_ap) * (Ep / Ea)
    if det_factor <= 0.0:
        raise ValueError(
            "Thermodynamic stability violated: "
            f"1 - nu_p - 2*nu_ap^2*(Ep/Ea) = {det_factor:.6e} <= 0."
        )
    return Ep / (2.0 * (1.0 + nu_p))


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    """Multiply two compatible dense matrices A (m x k) and B (k x n)."""
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    if len(b) != k:
        raise ValueError("Incompatible matrix dimensions for multiplication.")
    return [
        [sum(a[i][p] * b[p][j] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def gauss_jordan_inverse(matrix: Matrix, pivot_tol: float = 1e-15) -> Matrix:
    """Invert a square matrix using Gauss-Jordan elimination with partial pivoting.

    Formula:
      Row-reduce the augmented matrix [A | I] -> [I | A^{-1}] via elementary
      row operations with column-wise partial pivoting.

    Source:
      Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007),
      Numerical Recipes: The Art of Scientific Computing, 3rd ed., Cambridge
      University Press, Section 2.1, ISBN 978-0521880688.
    """
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be non-empty and square.")

    scale = max(abs(float(val)) for row in matrix for val in row)
    if scale == 0.0:
        raise ValueError("Zero matrix is singular.")

    aug = [
        [float(matrix[i][j]) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]

    for col in range(n):
        pivot_row = col
        max_val = abs(aug[col][col])
        for r in range(col + 1, n):
            val = abs(aug[r][col])
            if val > max_val:
                max_val = val
                pivot_row = r
        if max_val <= pivot_tol * scale:
            raise ValueError(
                "Matrix is singular or ill-conditioned "
                f"(pivot {max_val:.3e} <= {pivot_tol * scale:.3e})."
            )
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        inv_pivot = 1.0 / aug[col][col]
        row_col = aug[col]
        for j in range(2 * n):
            row_col[j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for j in range(2 * n):
                    row_r[j] -= factor * row_col[j]

    return [row[n:] for row in aug]


def lamina_compliance(E1: float, E2: float, nu12: float, G12: float) -> Matrix:
    """Plane-stress compliance matrix S (3x3) for an orthotropic lamina.

    Voigt ordering: [eps_1, eps_2, gamma_12]^T = S [sigma_1, sigma_2, tau_12]^T.

    Formulas:
      S11 = 1 / E1
      S22 = 1 / E2
      S12 = S21 = -nu12 / E1 = -nu21 / E2
      S66 = 1 / G12

    Source:
      Jones, R. M. (1999), Mechanics of Composite Materials, 2nd ed.,
      Taylor & Francis, Ch. 2 (Sections 2.4 & 2.5), ISBN 978-1560327127.
    """
    _validate_lamina_constants(E1, E2, nu12, G12)
    s11 = 1.0 / E1
    s22 = 1.0 / E2
    s12 = -nu12 / E1
    s66 = 1.0 / G12
    return [
        [s11, s12, 0.0],
        [s12, s22, 0.0],
        [0.0, 0.0, s66],
    ]


def lamina_reduced_stiffness(
    E1: float, E2: float, nu12: float, G12: float
) -> Matrix:
    """Plane-stress reduced stiffness matrix Q (3x3) for an orthotropic lamina.

    Voigt ordering: [sigma_1, sigma_2, tau_12]^T = Q [eps_1, eps_2, gamma_12]^T.

    Formulas:
      nu21 = nu12 * (E2 / E1)
      delta = 1 - nu12 * nu21
      Q11 = E1 / delta
      Q22 = E2 / delta
      Q12 = Q21 = nu12 * E2 / delta = nu21 * E1 / delta
      Q66 = G12

    Source:
      Jones, R. M. (1999), Mechanics of Composite Materials, 2nd ed.,
      Taylor & Francis, Ch. 2 (Sections 2.4 & 2.5), ISBN 978-1560327127.
    """
    delta = _validate_lamina_constants(E1, E2, nu12, G12)
    q11 = E1 / delta
    q22 = E2 / delta
    q12 = nu12 * E2 / delta
    q66 = float(G12)
    return [
        [q11, q12, 0.0],
        [q12, q22, 0.0],
        [0.0, 0.0, q66],
    ]


def lamina_transformed_stiffness(
    E1: float, E2: float, nu12: float, G12: float, theta_deg: float
) -> Matrix:
    """Transformed reduced stiffness matrix Qbar(theta) (3x3) in plane stress.

    Angle theta_deg is measured counterclockwise from the global x-axis to the
    material 1-axis. Let m = cos(theta), n = sin(theta).

    Formulas:
      Qbar11 = Q11 m^4 + 2 (Q12 + 2 Q66) m^2 n^2 + Q22 n^4
      Qbar12 = (Q11 + Q22 - 4 Q66) m^2 n^2 + Q12 (m^4 + n^4)
      Qbar22 = Q11 n^4 + 2 (Q12 + 2 Q66) m^2 n^2 + Q22 m^4
      Qbar16 = (Q11 - Q12 - 2 Q66) m^3 n + (Q12 - Q22 + 2 Q66) m n^3
      Qbar26 = (Q11 - Q12 - 2 Q66) m n^3 + (Q12 - Q22 + 2 Q66) m^3 n
      Qbar66 = (Q11 + Q22 - 2 Q12 - 2 Q66) m^2 n^2 + Q66 (m^4 + n^4)

    Source:
      Jones, R. M. (1999), Mechanics of Composite Materials, 2nd ed.,
      Taylor & Francis, Ch. 2 (Section 2.6), ISBN 978-1560327127.
    """
    q = lamina_reduced_stiffness(E1, E2, nu12, G12)
    q11, q12, q22, q66 = q[0][0], q[0][1], q[1][1], q[2][2]
    m, n = _cos_sin_deg(theta_deg)
    m2, n2 = m * m, n * n
    m4, n4 = m2 * m2, n2 * n2
    m2n2 = m2 * n2
    m3n = m2 * m * n
    mn3 = m * n2 * n

    qb11 = q11 * m4 + 2.0 * (q12 + 2.0 * q66) * m2n2 + q22 * n4
    qb12 = (q11 + q22 - 4.0 * q66) * m2n2 + q12 * (m4 + n4)
    qb22 = q11 * n4 + 2.0 * (q12 + 2.0 * q66) * m2n2 + q22 * m4
    qb16 = (q11 - q12 - 2.0 * q66) * m3n + (q12 - q22 + 2.0 * q66) * mn3
    qb26 = (q11 - q12 - 2.0 * q66) * mn3 + (q12 - q22 + 2.0 * q66) * m3n
    qb66 = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * m2n2 + q66 * (m4 + n4)

    return [
        [qb11, qb12, qb16],
        [qb12, qb22, qb26],
        [qb16, qb26, qb66],
    ]


def off_axis_modulus(
    E1: float, E2: float, nu12: float, G12: float, theta_deg: float
) -> float:
    """Effective off-axis Young's modulus E_x(theta) of an orthotropic lamina.

    Formula:
      1 / E_x(theta) = cos^4(theta) / E1
                       + (1 / G12 - 2 * nu12 / E1) * sin^2(theta) * cos^2(theta)
                       + sin^4(theta) / E2

    Source:
      Jones, R. M. (1999), Mechanics of Composite Materials, 2nd ed.,
      Taylor & Francis, Ch. 2 (Section 2.6), ISBN 978-1560327127.
    """
    _validate_lamina_constants(E1, E2, nu12, G12)
    c, s = _cos_sin_deg(theta_deg)
    if s == 0.0:
        return float(E1)
    if c == 0.0:
        return float(E2)
    c2 = c * c
    s2 = s * s
    inv_ex = (
        (c2 * c2) / E1
        + (1.0 / G12 - 2.0 * nu12 / E1) * s2 * c2
        + (s2 * s2) / E2
    )
    return 1.0 / inv_ex


def ti_compliance_6x6(
    Ep: float, Ea: float, nu_p: float, nu_ap: float, Ga: float
) -> Matrix:
    """Voigt 6x6 compliance matrix S for a 3D transversely isotropic solid.

    Convention: 1-2 plane is the plane of isotropy; 3-axis is the symmetry axis.
    Voigt order: [11, 22, 33, 23, 13, 12] with engineering shear strains.
    Parameters:
      Ep    : in-plane Young's modulus (E1 = E2 = Ep)
      Ea    : axial Young's modulus along symmetry axis (E3 = Ea)
      nu_p  : in-plane Poisson's ratio (nu12 = nu21 = nu_p)
      nu_ap : axial-to-plane Poisson's ratio (nu31 = nu32 = nu_ap; -eps_1/eps_3
              under uniaxial stress sigma_3), so S13 = S23 = -nu_ap / Ea
      Ga    : out-of-plane shear modulus (G13 = G23 = Ga)

    Formulas:
      Gp = Ep / (2 * (1 + nu_p))
      S11 = S22 = 1 / Ep,   S33 = 1 / Ea
      S12 = -nu_p / Ep,     S13 = S23 = -nu_ap / Ea
      S44 = S55 = 1 / Ga,   S66 = 1 / Gp

    Source:
      Ting, T. C. T. (1996), Anisotropic Elasticity: Theory and Applications,
      Oxford University Press, Ch. 2, ISBN 978-0195074475,
      doi:10.1093/oso/9780195074475.001.0001;
      Bower, A. F. (2009), Applied Mechanics of Solids, CRC Press, Section 3.2.14,
      ISBN 978-1439802472, doi:10.1201/9781439802489.
    """
    Gp = _validate_ti_constants(Ep, Ea, nu_p, nu_ap, Ga)
    s11 = 1.0 / Ep
    s33 = 1.0 / Ea
    s12 = -nu_p / Ep
    s13 = -nu_ap / Ea
    s44 = 1.0 / Ga
    s66 = 1.0 / Gp
    return [
        [s11, s12, s13, 0.0, 0.0, 0.0],
        [s12, s11, s13, 0.0, 0.0, 0.0],
        [s13, s13, s33, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, s44, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, s44, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, s66],
    ]


def ti_stiffness_6x6(
    Ep: float, Ea: float, nu_p: float, nu_ap: float, Ga: float
) -> Matrix:
    """Voigt 6x6 stiffness matrix C for a 3D transversely isotropic solid.

    Formula:
      C = S^{-1}, computed via Gauss-Jordan inversion of the 6x6 compliance
      matrix S(Ep, Ea, nu_p, nu_ap, Ga) in Voigt order [11, 22, 33, 23, 13, 12].

    Source:
      Ting, T. C. T. (1996), Anisotropic Elasticity: Theory and Applications,
      Oxford University Press, Ch. 2, ISBN 978-0195074475,
      doi:10.1093/oso/9780195074475.001.0001;
      Bower, A. F. (2009), Applied Mechanics of Solids, CRC Press, Section 3.2.14,
      ISBN 978-1439802472, doi:10.1201/9781439802489.
    """
    s = ti_compliance_6x6(Ep, Ea, nu_p, nu_ap, Ga)
    return gauss_jordan_inverse(s)


def ti_constants_from_stiffness(C: Matrix) -> Dict[str, float]:
    """Recover the five transversely isotropic engineering constants from C (6x6).

    Formulas:
      S = C^{-1} (via Gauss-Jordan inversion)
      Ep    = 1 / S11
      Ea    = 1 / S33
      nu_p  = -S12 * Ep
      nu_ap = -S13 * Ea
      Ga    = 1 / S44
      Gp    = 1 / S66  (derived: Ep / (2 * (1 + nu_p)))
      nu_pa = -S13 * Ep = nu_ap * (Ep / Ea)  (derived)

    Source:
      Ting, T. C. T. (1996), Anisotropic Elasticity: Theory and Applications,
      Oxford University Press, Ch. 2, ISBN 978-0195074475,
      doi:10.1093/oso/9780195074475.001.0001;
      Bower, A. F. (2009), Applied Mechanics of Solids, CRC Press, Section 3.2.14,
      ISBN 978-1439802472, doi:10.1201/9781439802489.
    """
    if len(C) != 6 or any(len(row) != 6 for row in C):
        raise ValueError("Stiffness matrix C must be 6x6.")
    s = gauss_jordan_inverse(C)
    Ep = 1.0 / s[0][0]
    Ea = 1.0 / s[2][2]
    nu_p = -s[0][1] * Ep
    nu_ap = -s[0][2] * Ea
    Ga = 1.0 / s[3][3]
    Gp = 1.0 / s[5][5]
    nu_pa = -s[0][2] * Ep
    return {
        "Ep": Ep,
        "Ea": Ea,
        "nu_p": nu_p,
        "nu_ap": nu_ap,
        "Ga": Ga,
        "Gp": Gp,
        "nu_pa": nu_pa,
    }


def isotropic_stiffness_6x6(E: float, nu: float) -> Matrix:
    """Construct Voigt 6x6 stiffness matrix for an isotropic 3D solid via TI helper.

    Formulas:
      Ep = Ea = E, nu_p = nu_ap = nu, Ga = Gp = E / (2 * (1 + nu)).

    Source:
      Bower, A. F. (2009), Applied Mechanics of Solids, CRC Press,
      Sections 3.2.4-3.2.5 and 3.2.14, ISBN 978-1439802472,
      doi:10.1201/9781439802489.
    """
    if E <= 0.0:
        raise ValueError("E must be strictly positive.")
    if not (-1.0 < nu < 0.5):
        raise ValueError("Isotropic Poisson's ratio must satisfy -1 < nu < 0.5.")
    G = E / (2.0 * (1.0 + nu))
    return ti_stiffness_6x6(E, E, nu, nu, G)


def check_cauchy_relations(C: Matrix, tol: float = 1e-12) -> Dict[str, Any]:
    """Check the 3D bond-based Cauchy-relation constraints on a Voigt 6x6 stiffness C.

    In central-force / bond-based peridynamic elasticity, full index symmetry
    C_{ijkl} = C_{ikjl} enforces the Cauchy relations in Voigt notation
    [11, 22, 33, 23, 13, 12]:
      C12 = C66   (C[0][1] == C[5][5])
      C13 = C55   (C[0][2] == C[4][4])
      C23 = C44   (C[1][2] == C[3][3])

    Residual metrics:
      r1 = C12 - C66,  r2 = C13 - C55,  r3 = C23 - C44
      max_abs_residual = max(|r1|, |r2|, |r3|)
      l2_residual      = sqrt(r1^2 + r2^2 + r3^2)
      frobenius_norm   = sqrt(sum_{i,j} C_{ij}^2)
      max_rel_residual = max_abs_residual / frobenius_norm
      l2_rel_residual  = l2_residual / frobenius_norm

    For an isotropic 3D solid, these reduce to lambda = mu, i.e., nu = 1/4.

    Source:
      Silling, S. A. (2000), "Reformulation of elasticity theory for
      discontinuities and long-range forces", J. Mech. Phys. Solids 48(1),
      175-209, doi:10.1016/S0022-5096(99)00029-0;
      Love, A. E. H. (1927), A Treatise on the Mathematical Theory of Elasticity,
      4th ed., Cambridge University Press (Historical Introduction & Note B).
    """
    if len(C) != 6 or any(len(row) != 6 for row in C):
        raise ValueError("Stiffness matrix C must be 6x6.")

    frob = math.sqrt(sum(C[i][j] * C[i][j] for i in range(6) for j in range(6)))
    denom = frob if frob > 0.0 else 1.0

    pairs = [
        ("C12_eq_C66", C[0][1], C[5][5]),
        ("C13_eq_C55", C[0][2], C[4][4]),
        ("C23_eq_C44", C[1][2], C[3][3]),
    ]

    relations: Dict[str, Dict[str, Any]] = {}
    diffs: List[float] = []
    for name, lhs, rhs in pairs:
        diff = lhs - rhs
        abs_res = abs(diff)
        rel_res = abs_res / denom
        diffs.append(diff)
        relations[name] = {
            "lhs": lhs,
            "rhs": rhs,
            "diff": diff,
            "abs_residual": abs_res,
            "rel_residual": rel_res,
            "satisfied": rel_res <= tol,
        }

    max_abs = max(abs(d) for d in diffs)
    l2_abs = math.sqrt(sum(d * d for d in diffs))
    max_rel = max_abs / denom
    l2_rel = l2_abs / denom

    return {
        "satisfied": max_rel <= tol,
        "tolerance": tol,
        "relations": relations,
        "max_abs_residual": max_abs,
        "l2_residual": l2_abs,
        "frobenius_norm": frob,
        "max_rel_residual": max_rel,
        "l2_rel_residual": l2_rel,
    }


def _max_matrix_diff(a: Matrix, b: Matrix) -> float:
    return max(
        abs(a[i][j] - b[i][j])
        for i in range(len(a))
        for j in range(len(a[0]))
    )


def _max_asymmetry(a: Matrix) -> float:
    n = len(a)
    return max(abs(a[i][j] - a[j][i]) for i in range(n) for j in range(n))


def selftest() -> bool:
    """Run self-verification checks with explicit tolerances.

    Prints one PASS or FAIL line per check and raises AssertionError if any
    check fails.
    """
    tol = 1e-12
    E1, E2, nu12, G12 = 140.0, 10.0, 0.3, 5.0
    test_angles = [0.0, 15.0, 30.0, 37.5, 45.0, 60.0, 90.0, 123.4]

    checks: List[Tuple[str, Any]] = []

    def check_ex_cardinal() -> str:
        ex0 = off_axis_modulus(E1, E2, nu12, G12, 0.0)
        ex90 = off_axis_modulus(E1, E2, nu12, G12, 90.0)
        assert ex0 == E1, f"E_x(0)={ex0} != E1={E1}"
        assert ex90 == E2, f"E_x(90)={ex90} != E2={E2}"
        return f"E_x(0)={ex0} == E1, E_x(90)={ex90} == E2 (exact)"

    def check_qbar_zero() -> str:
        q = lamina_reduced_stiffness(E1, E2, nu12, G12)
        qbar0 = lamina_transformed_stiffness(E1, E2, nu12, G12, 0.0)
        diff = _max_matrix_diff(qbar0, q)
        assert diff == 0.0, f"max|Qbar(0) - Q| = {diff:.3e} != 0"
        return f"max|Qbar(0) - Q| = {diff:.3e} (exact)"

    def check_qbar_symmetry() -> str:
        max_asym = 0.0
        for ang in test_angles:
            qb = lamina_transformed_stiffness(E1, E2, nu12, G12, ang)
            max_asym = max(max_asym, _max_asymmetry(qb))
        assert max_asym <= tol, f"max|Qbar - Qbar^T| = {max_asym:.3e} > {tol:.1e}"
        return f"max|Qbar - Qbar^T| = {max_asym:.3e} <= {tol:.1e}"

    def check_qbar_180_invariance() -> str:
        max_diff = 0.0
        for ang in test_angles:
            qb = lamina_transformed_stiffness(E1, E2, nu12, G12, ang)
            qb180 = lamina_transformed_stiffness(E1, E2, nu12, G12, ang + 180.0)
            max_diff = max(max_diff, _max_matrix_diff(qb, qb180))
        assert max_diff <= tol, (
            f"max|Qbar(theta+180) - Qbar(theta)| = {max_diff:.3e} > {tol:.1e}"
        )
        return f"max|Qbar(theta+180) - Qbar(theta)| = {max_diff:.3e} <= {tol:.1e}"

    def check_lamina_consistency() -> str:
        q = lamina_reduced_stiffness(E1, E2, nu12, G12)
        s = lamina_compliance(E1, E2, nu12, G12)
        eye3 = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        qs_err = _max_matrix_diff(mat_mul(q, s), eye3)
        assert qs_err <= tol, f"max|Q*S - I| = {qs_err:.3e} > {tol:.1e}"
        max_ex_err = 0.0
        for ang in test_angles:
            qb = lamina_transformed_stiffness(E1, E2, nu12, G12, ang)
            sb = gauss_jordan_inverse(qb)
            ex_from_sb = 1.0 / sb[0][0]
            ex_direct = off_axis_modulus(E1, E2, nu12, G12, ang)
            max_ex_err = max(
                max_ex_err, abs(ex_from_sb - ex_direct) / abs(ex_direct)
            )
        assert max_ex_err <= tol, (
            f"max rel|1/Sbar11 - E_x| = {max_ex_err:.3e} > {tol:.1e}"
        )
        return f"max|Q*S-I|={qs_err:.3e}, max rel|1/Sbar11-E_x|={max_ex_err:.3e} <= {tol:.1e}"

    def check_ti_round_trip() -> str:
        inp = {
            "Ep": 25.0,
            "Ea": 10.0,
            "nu_p": 0.22,
            "nu_ap": 0.18,
            "Ga": 4.5,
        }
        s = ti_compliance_6x6(**inp)
        c = ti_stiffness_6x6(**inp)
        eye6 = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
        cs_err = _max_matrix_diff(mat_mul(c, s), eye6)
        assert cs_err <= tol, f"max|C*S - I| = {cs_err:.3e} > {tol:.1e}"
        c_asym = _max_asymmetry(c)
        assert c_asym <= tol, f"max|C - C^T| = {c_asym:.3e} > {tol:.1e}"
        rec = ti_constants_from_stiffness(c)
        max_err = max(abs(rec[k] - inp[k]) for k in inp)
        assert max_err <= tol, (
            f"TI round-trip max abs error = {max_err:.3e} > {tol:.1e}"
        )
        return f"6x6 round-trip max err = {max_err:.3e}, |C*S-I| = {cs_err:.3e} <= {tol:.1e}"

    def check_cauchy_isotropic() -> str:
        c_quarter = isotropic_stiffness_6x6(E=10.0, nu=0.25)
        res_quarter = check_cauchy_relations(c_quarter, tol=tol)
        assert res_quarter["satisfied"] is True, (
            f"nu=1/4 failed Cauchy check: rel_res={res_quarter['max_rel_residual']:.3e}"
        )
        assert res_quarter["max_abs_residual"] <= tol, (
            f"nu=1/4 abs_res={res_quarter['max_abs_residual']:.3e} > {tol:.1e}"
        )

        c_03 = isotropic_stiffness_6x6(E=10.0, nu=0.3)
        res_03 = check_cauchy_relations(c_03, tol=tol)
        assert res_03["satisfied"] is False, (
            "nu=0.3 unexpectedly satisfied Cauchy relations"
        )
        for rel_name, rel_data in res_03["relations"].items():
            assert rel_data["satisfied"] is False, (
                f"nu=0.3 unexpectedly satisfied {rel_name}"
            )
        return (
            f"nu=0.25 rel_res={res_quarter['max_rel_residual']:.3e} (satisfied), "
            f"nu=0.3 rel_res={res_03['max_rel_residual']:.3e} (violated)"
        )

    checks = [
        ("off_axis_modulus_cardinal_exact", check_ex_cardinal),
        ("qbar_zero_equals_q", check_qbar_zero),
        ("qbar_symmetry", check_qbar_symmetry),
        ("qbar_180_degree_invariance", check_qbar_180_invariance),
        ("lamina_q_s_and_off_axis_consistency", check_lamina_consistency),
        ("ti_6x6_round_trip", check_ti_round_trip),
        ("cauchy_relations_isotropic_quarter_vs_0p3", check_cauchy_isotropic),
    ]

    failures = 0
    for name, fn in checks:
        try:
            detail = fn()
            print(f"PASS: {name} ({detail})")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL: {name} ({exc})")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL: {name} (unexpected {type(exc).__name__}: {exc})")

    if failures > 0:
        raise AssertionError(f"{failures} of {len(checks)} selftest checks failed.")
    return True


def build_table(args: argparse.Namespace) -> Dict[str, Any]:
    """Build JSON-serializable reference value table for CLI `table` subcommand."""
    out: Dict[str, Any] = {}
    angles = [float(x.strip()) for x in args.angles.split(",") if x.strip()]

    if args.section in ("all", "lamina"):
        q = lamina_reduced_stiffness(args.E1, args.E2, args.nu12, args.G12)
        s = lamina_compliance(args.E1, args.E2, args.nu12, args.G12)
        off_axis = []
        for ang in angles:
            off_axis.append(
                {
                    "theta_deg": ang,
                    "E_x": off_axis_modulus(
                        args.E1, args.E2, args.nu12, args.G12, ang
                    ),
                    "Qbar": lamina_transformed_stiffness(
                        args.E1, args.E2, args.nu12, args.G12, ang
                    ),
                }
            )
        out["lamina"] = {
            "inputs": {
                "E1": args.E1,
                "E2": args.E2,
                "nu12": args.nu12,
                "nu21": args.nu12 * (args.E2 / args.E1),
                "G12": args.G12,
            },
            "Q": q,
            "S": s,
            "off_axis": off_axis,
        }

    if args.section in ("all", "ti", "cauchy"):
        s_ti = ti_compliance_6x6(
            args.Ep, args.Ea, args.nu_p, args.nu_ap, args.Ga
        )
        c_ti = ti_stiffness_6x6(
            args.Ep, args.Ea, args.nu_p, args.nu_ap, args.Ga
        )
        rec = ti_constants_from_stiffness(c_ti)
        cauchy_ti = check_cauchy_relations(c_ti, tol=args.tol)

        if args.section in ("all", "ti"):
            out["transversely_isotropic"] = {
                "inputs": {
                    "Ep": args.Ep,
                    "Ea": args.Ea,
                    "nu_p": args.nu_p,
                    "nu_ap": args.nu_ap,
                    "Ga": args.Ga,
                },
                "S": s_ti,
                "C": c_ti,
                "recovered_constants": rec,
                "cauchy": cauchy_ti,
            }

        if args.section in ("all", "cauchy"):
            out["cauchy"] = {
                "transversely_isotropic": cauchy_ti,
                "isotropic_nu_0p25": check_cauchy_relations(
                    isotropic_stiffness_6x6(E=10.0, nu=0.25), tol=args.tol
                ),
                "isotropic_nu_0p30": check_cauchy_relations(
                    isotropic_stiffness_6x6(E=10.0, nu=0.3), tol=args.tol
                ),
            }

    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Classical anisotropic elasticity references for validating "
            "direction-dependent peridynamic models."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "selftest", help="Run self-verification checks and exit nonzero on failure."
    )

    p_table = subparsers.add_parser(
        "table", help="Print JSON reference values for lamina, TI, and Cauchy checks."
    )
    p_table.add_argument(
        "--section",
        choices=["all", "lamina", "ti", "cauchy"],
        default="all",
        help="Which reference section(s) to emit (default: all).",
    )
    p_table.add_argument("--E1", type=float, default=140.0, help="Lamina E1.")
    p_table.add_argument("--E2", type=float, default=10.0, help="Lamina E2.")
    p_table.add_argument("--nu12", type=float, default=0.3, help="Lamina nu12.")
    p_table.add_argument("--G12", type=float, default=5.0, help="Lamina G12.")
    p_table.add_argument(
        "--angles",
        type=str,
        default="0,15,30,45,60,75,90",
        help="Comma-separated off-axis angles in degrees.",
    )
    p_table.add_argument("--Ep", type=float, default=20.0, help="TI in-plane Ep.")
    p_table.add_argument("--Ea", type=float, default=10.0, help="TI axial Ea.")
    p_table.add_argument(
        "--nu-p", type=float, default=0.25, help="TI in-plane Poisson's ratio nu_p."
    )
    p_table.add_argument(
        "--nu-ap",
        type=float,
        default=0.2,
        help="TI axial-to-plane Poisson's ratio nu_ap (nu31).",
    )
    p_table.add_argument(
        "--Ga", type=float, default=4.0, help="TI out-of-plane shear modulus Ga."
    )
    p_table.add_argument(
        "--tol",
        type=float,
        default=1e-12,
        help="Relative tolerance for Cauchy relation checks (default: 1e-12).",
    )

    return parser


def main(argv: Sequence[str] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "selftest":
        try:
            selftest()
        except AssertionError:
            return 1
        return 0

    if args.command == "table":
        data = build_table(args)
        print(json.dumps(data, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
