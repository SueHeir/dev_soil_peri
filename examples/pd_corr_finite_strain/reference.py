"""Independent analytic reference for compressible neo-Hookean correspondence
peridynamics under homogeneous finite and small-strain deformations.

Implements the Bonet & Wood (2008) compressible neo-Hookean constitutive model
directly in plain Python (standard library only, never calling Rust):

    W(F)     = (mu / 2) * (tr(F^T F) - 3) - mu * ln(J) + (lam / 2) * (ln(J))^2
    P(F)     = mu * (F - F^{-T}) + lam * ln(J) * F^{-T}
    sigma(F) = (1 / J) * P(F) * F^T
             = (mu / J) * (F * F^T - I) + (lam * ln(J) / J) * I

where J = det(F) > 0, lam = E * nu / ((1 + nu) * (1 - 2 * nu)), and
mu = E / (2 * (1 + nu)).

Primary references:
- Bonet, J., & Wood, R. D. (2008), *Nonlinear Continuum Mechanics for Finite
  Element Analysis* (2nd ed.), Cambridge University Press, Ch. 6 (Section 6.4.3),
  ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
- Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
  "Peridynamic States and Constitutive Modeling", *Journal of Elasticity* 88(2),
  151-184, doi:10.1007/s10659-007-9125-1.
"""

import math


def lame_parameters(youngs: float, nu: float):
    """Return (lam, mu, bulk) from Young's modulus E and Poisson's ratio nu."""
    lam = youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = youngs / (2.0 * (1.0 + nu))
    bulk = youngs / (3.0 * (1.0 - 2.0 * nu))
    return lam, mu, bulk


def mat_mul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat_transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def mat_det(a) -> float:
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def mat_frob(a) -> float:
    return math.sqrt(sum(a[i][j] * a[i][j] for i in range(3) for j in range(3)))


def mat_sub(a, b):
    return [[a[i][j] - b[i][j] for j in range(3)] for i in range(3)]


def mat_trace(a) -> float:
    return a[0][0] + a[1][1] + a[2][2]


def mat_inv(a):
    d = mat_det(a)
    if abs(d) <= 1e-30:
        raise ValueError("singular 3x3 matrix")
    inv_d = 1.0 / d
    return [
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_d,
        ],
    ]


def neo_hookean_energy(f, lam: float, mu: float) -> float:
    j = mat_det(f)
    if j <= 0.0:
        raise ValueError(f"non-positive Jacobian det(F) = {j}")
    c = mat_mul(mat_transpose(f), f)
    i1 = mat_trace(c)
    ln_j = math.log(j)
    return 0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lam * ln_j * ln_j


def neo_hookean_pk1(f, lam: float, mu: float):
    j = mat_det(f)
    if j <= 0.0:
        raise ValueError(f"non-positive Jacobian det(F) = {j}")
    f_inv_t = mat_transpose(mat_inv(f))
    coeff = lam * math.log(j) - mu
    return [
        [mu * f[i][k] + coeff * f_inv_t[i][k] for k in range(3)]
        for i in range(3)
    ]


def neo_hookean_cauchy(f, lam: float, mu: float):
    """Cauchy stress sigma = (mu/J)*(B - I) + (lam*ln(J)/J)*I, B = F F^T."""
    j = mat_det(f)
    if j <= 0.0:
        raise ValueError(f"non-positive Jacobian det(F) = {j}")
    b = mat_mul(f, mat_transpose(f))
    ln_j = math.log(j)
    inv_j = 1.0 / j
    sigma = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for k in range(3):
            delta_ik = 1.0 if i == k else 0.0
            sigma[i][k] = inv_j * (mu * (b[i][k] - delta_ik) + lam * ln_j * delta_ik)
    return sigma


def confined_uniaxial_cauchy(lam1: float, lam: float, mu: float):
    """Closed-form neo-Hookean Cauchy stress for F = diag(lam1, 1, 1)."""
    ln_j = math.log(lam1)
    s11 = (mu * (lam1 * lam1 - 1.0) + lam * ln_j) / lam1
    s_lat = (lam * ln_j) / lam1
    return [
        [s11, 0.0, 0.0],
        [0.0, s_lat, 0.0],
        [0.0, 0.0, s_lat],
    ]


def unconfined_lateral_stretch(lam1: float, lam: float, mu: float) -> float:
    """Solve mu*(lam2^2 - 1) + lam*ln(lam1 * lam2^2) = 0 for lam2 > 0."""
    if lam1 <= 0.0:
        raise ValueError("lam1 must be positive")
    # Initial guess from small-strain Poisson effect: lam2 ~ lam1^(-nu)
    nu = lam / (2.0 * (lam + mu))
    lam2 = lam1 ** (-nu)
    for _ in range(60):
        j = lam1 * lam2 * lam2
        fval = mu * (lam2 * lam2 - 1.0) + lam * math.log(j)
        df = 2.0 * mu * lam2 + 2.0 * lam / lam2
        step = fval / df
        lam2 -= step
        if abs(step) <= 1e-15 * max(1.0, lam2):
            break
    return lam2


def unconfined_uniaxial_cauchy(lam1: float, lam: float, mu: float):
    """Closed-form neo-Hookean Cauchy stress for F = diag(lam1, lam2, lam2)
    with zero lateral Cauchy stress (sigma_22 = sigma_33 = 0)."""
    lam2 = unconfined_lateral_stretch(lam1, lam, mu)
    j = lam1 * lam2 * lam2
    s11 = mu * (lam1 * lam1 - lam2 * lam2) / j
    return lam2, [
        [s11, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def simple_shear_cauchy(gamma: float, mu: float):
    """Closed-form neo-Hookean Cauchy stress for F = I + gamma * e_1 (x) e_2.

    J = 1 (isochoric), so sigma = mu * (B - I):
        sigma_11 = mu * gamma^2   (Poynting normal stress)
        sigma_12 = sigma_21 = mu * gamma
        all other components = 0.
    """
    return [
        [mu * gamma * gamma, mu * gamma, 0.0],
        [mu * gamma, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def linear_elastic_cauchy(f, lam: float, mu: float):
    """Small-strain linear-elastic Cauchy stress from eps = sym(F - I)."""
    h = [[f[i][j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    eps = [[0.5 * (h[i][j] + h[j][i]) for j in range(3)] for i in range(3)]
    tr_e = mat_trace(eps)
    return [
        [
            lam * tr_e * (1.0 if i == j else 0.0) + 2.0 * mu * eps[i][j]
            for j in range(3)
        ]
        for i in range(3)
    ]


def linear_elastic_energy(f, lam: float, mu: float) -> float:
    """Small-strain linear-elastic strain energy density W = (1/2) sigma : eps."""
    h = [[f[i][j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    eps = [[0.5 * (h[i][j] + h[j][i]) for j in range(3)] for i in range(3)]
    sigma = linear_elastic_cauchy(f, lam, mu)
    return 0.5 * sum(sigma[i][j] * eps[i][j] for i in range(3) for j in range(3))


def rodrigues_rotation(axis, angle: float):
    norm = math.sqrt(sum(c * c for c in axis))
    ux, uy, uz = (c / norm for c in axis)
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
        [t * uy * ux + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
        [t * uz * ux - s * uy, t * uz * uy + s * ux, t * uz * uz + c],
    ]


if __name__ == "__main__":
    # Self-consistency smoke check of the closed-form formulas vs general formula.
    lam, mu, _ = lame_parameters(1.0e9, 0.30)
    for l1 in (0.75, 1.25, 1.50):
        f_conf = [[l1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        assert mat_frob(mat_sub(neo_hookean_cauchy(f_conf, lam, mu),
                                confined_uniaxial_cauchy(l1, lam, mu))) < 1e-6
        l2, s_unconf = unconfined_uniaxial_cauchy(l1, lam, mu)
        f_unconf = [[l1, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l2]]
        assert mat_frob(mat_sub(neo_hookean_cauchy(f_unconf, lam, mu),
                                s_unconf)) < 1e-6
    for g in (0.10, 0.25, 0.50):
        f_sh = [[1.0, g, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        assert mat_frob(mat_sub(neo_hookean_cauchy(f_sh, lam, mu),
                                simple_shear_cauchy(g, mu))) < 1e-6
    print("reference.py self-check OK")
