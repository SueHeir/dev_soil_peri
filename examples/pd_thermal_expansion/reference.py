#!/usr/bin/env python3
"""Classical linear thermoelastic analytic reference solutions.

Public, application-neutral reference script for verifying peridynamic
thermal-strain coupling (for example in dev_soil_peri). Uses only the
Python 3 standard library.

CLI usage:
    python3 reference.py selftest
    python3 reference.py table --E 1000 --nu 0.25 --alpha 1e-5 --dT 50 --L 1.0
"""

import argparse
import json
import math
import sys


def _validate_elastic_constants(E, nu):
    """Validate isotropic linear elastic constants E and nu."""
    if E <= 0.0:
        raise ValueError(f"Young's modulus E must be positive, got {E}")
    if not (-1.0 < nu < 0.5):
        raise ValueError(
            f"Poisson's ratio nu must satisfy -1 < nu < 0.5, got {nu}"
        )


def thermoelastic_stress_3d(E, nu, alpha, dT, strain_voigt):
    """Compute 3D isotropic linear thermoelastic Cauchy stress (Voigt form).

    Formula (Duhamel-Neumann constitutive law):
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        sigma_ij = 2 * mu * eps_ij + lam * eps_kk * delta_ij
                   - (3 * lam + 2 * mu) * alpha * dT * delta_ij
        where 3 * lam + 2 * mu = E / (1 - 2 * nu).

    Voigt strain ordering: [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]
    with engineering shear strains gamma_ij = 2 * eps_ij.
    Voigt stress ordering: [sig_xx, sig_yy, sig_zz, sig_yz, sig_xz, sig_xy].

    Source:
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13, ISBN 978-0070647206;
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796.
    """
    _validate_elastic_constants(E, nu)
    if len(strain_voigt) != 6:
        raise ValueError("strain_voigt must have length 6")
    exx, eyy, ezz, gyz, gxz, gxy = strain_voigt
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    trace = exx + eyy + ezz
    thermal_pressure = (E / (1.0 - 2.0 * nu)) * alpha * dT
    sxx = 2.0 * mu * exx + lam * trace - thermal_pressure
    syy = 2.0 * mu * eyy + lam * trace - thermal_pressure
    szz = 2.0 * mu * ezz + lam * trace - thermal_pressure
    syz = mu * gyz
    sxz = mu * gxz
    sxy = mu * gxy
    return [sxx, syy, szz, syz, sxz, sxy]


def free_block_uniform_dt(x, x0, alpha, dT):
    """(a) Free 3D thermoelastic block under uniform temperature change dT.

    Formula:
        u_i(x) = alpha * dT * (x_i - x0_i),  i = 1, 2, 3
        eps_ij = alpha * dT * delta_ij
        sigma_ij = 0

    Boundary conditions: traction-free on all surfaces (sigma * n = 0),
    rigid-body translation fixed at x = x0 (u(x0) = 0).

    Source:
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796;
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13, ISBN 978-0070647206.
    """
    if len(x) != 3 or len(x0) != 3:
        raise ValueError("x and x0 must be 3-component coordinates")
    u = [alpha * dT * (x[i] - x0[i]) for i in range(3)]
    eps_th = alpha * dT
    return {
        "displacement": u,
        "strain_voigt": [eps_th, eps_th, eps_th, 0.0, 0.0, 0.0],
        "stress_voigt": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }


def fixed_bar_uniform_dt(E, alpha, dT, x=0.0, L=1.0, nu=None):
    """(b) 1D bar fixed at both ends (x=0, x=L) under uniform dT.

    Formula:
        u(x) = 0
        eps_xx = 0
        sigma_xx = -E * alpha * dT
        If lateral surfaces are free (uniaxial stress, sigma_yy = sigma_zz = 0):
            eps_yy = eps_zz = (1 + nu) * alpha * dT

    Boundary conditions: u(0) = 0, u(L) = 0.

    Source:
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13, ISBN 978-0070647206;
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796.
    """
    if E <= 0.0:
        raise ValueError(f"Young's modulus E must be positive, got {E}")
    if L <= 0.0:
        raise ValueError(f"Bar length L must be positive, got {L}")
    if not (0.0 <= x <= L):
        raise ValueError(f"Coordinate x={x} must lie in [0, {L}]")
    result = {
        "x": float(x),
        "u": 0.0,
        "eps_xx": 0.0,
        "sigma_xx": -E * alpha * dT,
    }
    if nu is not None:
        _validate_elastic_constants(E, nu)
        result["eps_lateral"] = (1.0 + nu) * alpha * dT
    return result


def fixed_free_bar_linear_dt(alpha, dT0, g, x):
    """(c) 1D bar fixed at x=0, free at x=L, linear temperature dT(x) = dT0 + g*x.

    Formula:
        dT(x) = dT0 + g * x
        u(x) = alpha * (dT0 * x + 0.5 * g * x^2)
        eps_xx(x) = du/dx = alpha * (dT0 + g * x)
        sigma_xx(x) = E * (eps_xx(x) - alpha * dT(x)) = 0

    Boundary conditions: u(0) = 0, sigma_xx(L) = 0.

    Source:
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796.
    """
    dT = dT0 + g * x
    u = alpha * (dT0 * x + 0.5 * g * x * x)
    return {
        "x": float(x),
        "dT": dT,
        "u": u,
        "eps_xx": alpha * dT,
        "sigma_xx": 0.0,
    }


def constrained_3d_uniform_dt(E, nu, alpha, dT):
    """(d.1) Fully constrained 3D body under uniform temperature change dT.

    Formula:
        u_i = 0,  eps_ij = 0
        sigma_xx = sigma_yy = sigma_zz = -E * alpha * dT / (1 - 2 * nu)
        sigma_yz = sigma_xz = sigma_xy = 0

    Note: reduces to the fixed-fixed bar axial stress -E * alpha * dT at nu = 0.

    Source:
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13, ISBN 978-0070647206;
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796.
    """
    _validate_elastic_constants(E, nu)
    sigma_h = -E * alpha * dT / (1.0 - 2.0 * nu)
    return {
        "displacement": [0.0, 0.0, 0.0],
        "strain_voigt": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "stress_voigt": [sigma_h, sigma_h, sigma_h, 0.0, 0.0, 0.0],
        "hydrostatic_stress": sigma_h,
    }


def constrained_plane_stress_biaxial_uniform_dt(E, nu, alpha, dT):
    """(d.2) Biaxially constrained plane-stress body under uniform dT.

    Formula (u_x = u_y = 0, eps_xx = eps_yy = 0, sigma_zz = 0):
        sigma_xx = sigma_yy = -E * alpha * dT / (1 - nu)
        sigma_zz = 0
        eps_zz = ((1 + nu) / (1 - nu)) * alpha * dT

    Note: reduces to the fixed-fixed bar axial stress -E * alpha * dT at nu = 0.

    Source:
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13, ISBN 978-0070647206;
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 8, ISBN 978-0471086796.
    """
    _validate_elastic_constants(E, nu)
    sigma_b = -E * alpha * dT / (1.0 - nu)
    eps_zz = ((1.0 + nu) / (1.0 - nu)) * alpha * dT
    return {
        "in_plane_displacement": [0.0, 0.0],
        "strain_voigt": [0.0, 0.0, eps_zz, 0.0, 0.0, 0.0],
        "stress_voigt": [sigma_b, sigma_b, 0.0, 0.0, 0.0, 0.0],
        "biaxial_stress": sigma_b,
    }


def solid_sphere_radial_dt(E, nu, alpha, R, r, dT_surface, dT_center=None):
    """(e) Free solid sphere of radius R with steady radial temperature dT(r).

    Temperature profile (steady conduction with uniform volumetric heat source;
    reduces to uniform temperature dT_surface when dT_center == dT_surface):
        dT(r) = dT_surface + (dT_center - dT_surface) * (1 - (r / R)^2)

    Define the spherical mean integral:
        I(r) = (1 / r^3) * integral_0^r dT(s) * s^2 ds
             = dT_center / 3 - (dT_center - dT_surface) * (r / R)^2 / 5
        I(R) = (2 * dT_center + 3 * dT_surface) / 15

    Formula (traction-free surface sigma_rr(R) = 0, regular at r = 0):
        u_r(r) = alpha * r * (((1 + nu) / (1 - nu)) * I(r)
                              + 2 * ((1 - 2 * nu) / (1 - nu)) * I(R))
        eps_rr(r) = du_r/dr
                  = alpha * (((1 + nu) / (1 - nu)) * (dT(r) - 2 * I(r))
                             + 2 * ((1 - 2 * nu) / (1 - nu)) * I(R))
        eps_tt(r) = u_r(r) / r
                  = alpha * (((1 + nu) / (1 - nu)) * I(r)
                             + 2 * ((1 - 2 * nu) / (1 - nu)) * I(R))
        sigma_rr(r) = (2 * E * alpha / (1 - nu)) * (I(R) - I(r))
        sigma_tt(r) = (E * alpha / (1 - nu)) * (2 * I(R) + I(r) - dT(r))

    Special case (uniform dT = dT_surface = dT_center):
        u_r(r) = alpha * dT * r,  sigma_rr(r) = sigma_tt(r) = 0.

    Source:
        Timoshenko, S. P., & Goodier, J. N. (1970), Theory of Elasticity, 3rd ed.,
        McGraw-Hill, Ch. 13 (Section 136, "The Sphere", pp. 416-418),
        ISBN 978-0070647206;
        Boley, B. A., & Weiner, J. H. (1960), Theory of Thermal Stresses,
        John Wiley & Sons, Ch. 9 (Section 9.14), ISBN 978-0471086796.
    """
    _validate_elastic_constants(E, nu)
    if R <= 0.0:
        raise ValueError(f"Sphere radius R must be positive, got {R}")
    if not (0.0 <= r <= R):
        raise ValueError(f"Radius r={r} must lie in [0, {R}]")
    if dT_center is None:
        dT_center = dT_surface

    delta = dT_center - dT_surface
    rho = r / R
    dT = dT_surface + delta * (1.0 - rho * rho)
    I_r = dT_center / 3.0 - delta * (rho * rho) / 5.0
    I_R = (2.0 * dT_center + 3.0 * dT_surface) / 15.0

    c_int = (1.0 + nu) / (1.0 - nu)
    c_bc = 2.0 * (1.0 - 2.0 * nu) / (1.0 - nu)

    eps_tt = alpha * (c_int * I_r + c_bc * I_R)
    eps_rr = alpha * (c_int * (dT - 2.0 * I_r) + c_bc * I_R)
    u_r = r * eps_tt
    sigma_rr = (2.0 * E * alpha / (1.0 - nu)) * (I_R - I_r)
    sigma_tt = (E * alpha / (1.0 - nu)) * (2.0 * I_R + I_r - dT)

    return {
        "r": float(r),
        "dT": dT,
        "u_r": u_r,
        "eps_rr": eps_rr,
        "eps_tt": eps_tt,
        "sigma_rr": sigma_rr,
        "sigma_tt": sigma_tt,
    }


def _check_free_block(tol):
    E, nu, alpha, dT, L = 1000.0, 0.25, 1.0e-5, 50.0, 2.0
    x0 = (0.0, 0.0, 0.0)
    h = 1.0e-5

    # Rigid-body reference point BC
    u0 = free_block_uniform_dt(x0, x0, alpha, dT)["displacement"]
    for comp in u0:
        assert abs(comp) <= tol, f"u(x0) nonzero: {u0}"

    # Finite-difference strain and constitutive stress at interior point
    pt = (0.7, 1.1, 0.4)

    def strain_fd(p):
        grad = [[0.0] * 3 for _ in range(3)]
        for j in range(3):
            p_plus = list(p)
            p_minus = list(p)
            p_plus[j] += h
            p_minus[j] -= h
            u_plus = free_block_uniform_dt(p_plus, x0, alpha, dT)["displacement"]
            u_minus = free_block_uniform_dt(p_minus, x0, alpha, dT)["displacement"]
            for i in range(3):
                grad[i][j] = (u_plus[i] - u_minus[i]) / (2.0 * h)
        return [
            grad[0][0],
            grad[1][1],
            grad[2][2],
            grad[1][2] + grad[2][1],
            grad[0][2] + grad[2][0],
            grad[0][1] + grad[1][0],
        ]

    eps_fd = strain_fd(pt)
    expected_eps = [alpha * dT, alpha * dT, alpha * dT, 0.0, 0.0, 0.0]
    for a, b in zip(eps_fd, expected_eps):
        assert abs(a - b) <= tol, f"FD strain mismatch: {eps_fd} vs {expected_eps}"

    sig_fd = thermoelastic_stress_3d(E, nu, alpha, dT, eps_fd)
    for s in sig_fd:
        assert abs(s) <= tol, f"Free block stress nonzero: {sig_fd}"

    # Equilibrium div(sigma) = 0 by central FD on analytic stress field
    h_eq = 1.0e-4
    for i in range(3):
        div_i = 0.0
        for j in range(3):
            p_plus = list(pt)
            p_minus = list(pt)
            p_plus[j] += h_eq
            p_minus[j] -= h_eq
            s_plus = free_block_uniform_dt(p_plus, x0, alpha, dT)["stress_voigt"]
            s_minus = free_block_uniform_dt(p_minus, x0, alpha, dT)["stress_voigt"]
            idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3,
                   (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}[(i, j)]
            div_i += (s_plus[idx] - s_minus[idx]) / (2.0 * h_eq)
        assert abs(div_i) <= tol, f"Free block equilibrium residual {div_i}"

    # Traction-free BCs on all 6 faces of [0, L]^3
    face_points = [
        (0.0, 0.5 * L, 0.5 * L),
        (L, 0.5 * L, 0.5 * L),
        (0.5 * L, 0.0, 0.5 * L),
        (0.5 * L, L, 0.5 * L),
        (0.5 * L, 0.5 * L, 0.0),
        (0.5 * L, 0.5 * L, L),
    ]
    for fp in face_points:
        s = free_block_uniform_dt(fp, x0, alpha, dT)["stress_voigt"]
        for comp in s:
            assert abs(comp) <= tol, f"Face traction nonzero at {fp}: {s}"


def _check_fixed_bar(tol):
    E, nu, alpha, dT, L = 1000.0, 0.25, 1.0e-5, 50.0, 2.0
    h = 1.0e-4

    # Essential BCs at x=0 and x=L
    r0 = fixed_bar_uniform_dt(E, alpha, dT, x=0.0, L=L, nu=nu)
    rL = fixed_bar_uniform_dt(E, alpha, dT, x=L, L=L, nu=nu)
    assert abs(r0["u"]) <= tol, f"u(0) nonzero: {r0['u']}"
    assert abs(rL["u"]) <= tol, f"u(L) nonzero: {rL['u']}"

    # Interior FD strain, constitutive law, and equilibrium
    x = 0.8
    u_plus = fixed_bar_uniform_dt(E, alpha, dT, x=x + h, L=L)["u"]
    u_minus = fixed_bar_uniform_dt(E, alpha, dT, x=x - h, L=L)["u"]
    du_dx = (u_plus - u_minus) / (2.0 * h)
    sig_fd = E * (du_dx - alpha * dT)
    sig_ref = fixed_bar_uniform_dt(E, alpha, dT, x=x, L=L, nu=nu)["sigma_xx"]
    assert abs(sig_fd - sig_ref) <= tol, f"Bar stress mismatch: {sig_fd} vs {sig_ref}"
    assert abs(sig_ref - (-E * alpha * dT)) <= tol

    s_plus = fixed_bar_uniform_dt(E, alpha, dT, x=x + h, L=L)["sigma_xx"]
    s_minus = fixed_bar_uniform_dt(E, alpha, dT, x=x - h, L=L)["sigma_xx"]
    ds_dx = (s_plus - s_minus) / (2.0 * h)
    assert abs(ds_dx) <= tol, f"Bar equilibrium residual: {ds_dx}"

    # 3D uniaxial-stress constitutive consistency with lateral free strain
    eps_lat = r0["eps_lateral"]
    s3d = thermoelastic_stress_3d(E, nu, alpha, dT, [0.0, eps_lat, eps_lat, 0.0, 0.0, 0.0])
    assert abs(s3d[0] - sig_ref) <= tol, f"3D axial stress mismatch: {s3d[0]} vs {sig_ref}"
    for comp in s3d[1:]:
        assert abs(comp) <= tol, f"3D lateral/shear stress nonzero: {s3d}"


def _check_fixed_free_bar_linear_dt(tol):
    E, alpha, dT0, g, L = 1000.0, 1.0e-5, 20.0, 15.0, 2.0
    h = 1.0e-4

    # Essential BC at x=0 and natural traction-free BC at x=L
    r0 = fixed_free_bar_linear_dt(alpha, dT0, g, 0.0)
    rL = fixed_free_bar_linear_dt(alpha, dT0, g, L)
    assert abs(r0["u"]) <= tol, f"u(0) nonzero: {r0['u']}"
    assert abs(rL["sigma_xx"]) <= tol, f"sigma_xx(L) nonzero: {rL['sigma_xx']}"

    # Interior FD strain, stress, and equilibrium
    for x in (0.3, 1.0, 1.7):
        u_plus = fixed_free_bar_linear_dt(alpha, dT0, g, x + h)["u"]
        u_minus = fixed_free_bar_linear_dt(alpha, dT0, g, x - h)["u"]
        du_dx = (u_plus - u_minus) / (2.0 * h)
        dT_x = dT0 + g * x
        assert abs(du_dx - alpha * dT_x) <= tol, (
            f"FD strain mismatch at x={x}: {du_dx} vs {alpha * dT_x}"
        )
        sig_fd = E * (du_dx - alpha * dT_x)
        assert abs(sig_fd) <= tol, f"FD stress nonzero at x={x}: {sig_fd}"

        s_plus = fixed_free_bar_linear_dt(alpha, dT0, g, x + h)["sigma_xx"]
        s_minus = fixed_free_bar_linear_dt(alpha, dT0, g, x - h)["sigma_xx"]
        ds_dx = (s_plus - s_minus) / (2.0 * h)
        assert abs(ds_dx) <= tol, f"Equilibrium residual at x={x}: {ds_dx}"


def _check_constrained_3d_and_biaxial(tol):
    E, nu, alpha, dT = 1000.0, 0.25, 1.0e-5, 50.0
    h = 1.0e-4

    # 3D fully constrained
    c3d = constrained_3d_uniform_dt(E, nu, alpha, dT)
    for comp in c3d["displacement"]:
        assert abs(comp) <= tol, f"3D constrained displacement nonzero: {c3d['displacement']}"
    sig_3d_check = thermoelastic_stress_3d(E, nu, alpha, dT, c3d["strain_voigt"])
    for a, b in zip(sig_3d_check, c3d["stress_voigt"]):
        assert abs(a - b) <= tol, f"3D constitutive mismatch: {sig_3d_check} vs {c3d['stress_voigt']}"
    # Constant stress satisfies equilibrium by FD
    s_plus = constrained_3d_uniform_dt(E, nu, alpha, dT)["stress_voigt"]
    s_minus = constrained_3d_uniform_dt(E, nu, alpha, dT)["stress_voigt"]
    for a, b in zip(s_plus, s_minus):
        assert abs((a - b) / (2.0 * h)) <= tol

    # Plane-stress biaxial
    biax = constrained_plane_stress_biaxial_uniform_dt(E, nu, alpha, dT)
    for comp in biax["in_plane_displacement"]:
        assert abs(comp) <= tol
    sig_biax_check = thermoelastic_stress_3d(E, nu, alpha, dT, biax["strain_voigt"])
    for a, b in zip(sig_biax_check, biax["stress_voigt"]):
        assert abs(a - b) <= tol, f"Biaxial constitutive mismatch: {sig_biax_check} vs {biax['stress_voigt']}"
    assert abs(biax["stress_voigt"][2]) <= tol, "Plane-stress sigma_zz must be zero"

    # Consistency at nu = 0 equals fixed-fixed bar
    bar_sig = fixed_bar_uniform_dt(E, alpha, dT)["sigma_xx"]
    c3d_nu0 = constrained_3d_uniform_dt(E, 0.0, alpha, dT)["hydrostatic_stress"]
    biax_nu0 = constrained_plane_stress_biaxial_uniform_dt(E, 0.0, alpha, dT)["biaxial_stress"]
    assert abs(c3d_nu0 - bar_sig) <= tol, f"3D nu=0 ({c3d_nu0}) != bar ({bar_sig})"
    assert abs(biax_nu0 - bar_sig) <= tol, f"Biaxial nu=0 ({biax_nu0}) != bar ({bar_sig})"


def _check_solid_sphere_uniform_dt(tol):
    E, nu, alpha, dT, R = 1000.0, 0.25, 1.0e-5, 50.0, 1.0
    h = 1.0e-5

    # Center symmetry BC and free surface BC
    r0 = solid_sphere_radial_dt(E, nu, alpha, R, 0.0, dT)
    rR = solid_sphere_radial_dt(E, nu, alpha, R, R, dT)
    assert abs(r0["u_r"]) <= tol, f"Sphere u_r(0) nonzero: {r0['u_r']}"
    assert abs(rR["sigma_rr"]) <= tol, f"Sphere free surface sigma_rr(R) nonzero: {rR['sigma_rr']}"
    assert abs(rR["sigma_tt"]) <= tol, f"Uniform sphere sigma_tt(R) nonzero: {rR['sigma_tt']}"

    for r in (0.25, 0.5, 0.75):
        res = solid_sphere_radial_dt(E, nu, alpha, R, r, dT)
        assert abs(res["u_r"] - alpha * dT * r) <= tol
        u_plus = solid_sphere_radial_dt(E, nu, alpha, R, r + h, dT)["u_r"]
        u_minus = solid_sphere_radial_dt(E, nu, alpha, R, r - h, dT)["u_r"]
        eps_rr_fd = (u_plus - u_minus) / (2.0 * h)
        eps_tt_fd = res["u_r"] / r
        sig_fd = thermoelastic_stress_3d(
            E, nu, alpha, dT, [eps_rr_fd, eps_tt_fd, eps_tt_fd, 0.0, 0.0, 0.0]
        )
        assert abs(sig_fd[0]) <= tol, f"Uniform sphere FD sigma_rr nonzero: {sig_fd[0]}"
        assert abs(sig_fd[1]) <= tol, f"Uniform sphere FD sigma_tt nonzero: {sig_fd[1]}"

        h_eq = 1.0e-4
        s_plus = solid_sphere_radial_dt(E, nu, alpha, R, r + h_eq, dT)["sigma_rr"]
        s_minus = solid_sphere_radial_dt(E, nu, alpha, R, r - h_eq, dT)["sigma_rr"]
        eq_res = (s_plus - s_minus) / (2.0 * h_eq) + (2.0 / r) * (res["sigma_rr"] - res["sigma_tt"])
        assert abs(eq_res) <= tol, f"Uniform sphere equilibrium residual: {eq_res}"


def _check_solid_sphere_radial_dt(tol):
    E, nu, alpha, R = 1000.0, 0.25, 1.0e-5, 1.0
    dT_surface, dT_center = 20.0, 80.0
    h = 1.0e-5
    h_eq = 1.0e-4

    # Center BC and isotropy at r=0; traction-free BC at r=R
    r0 = solid_sphere_radial_dt(E, nu, alpha, R, 0.0, dT_surface, dT_center)
    rR = solid_sphere_radial_dt(E, nu, alpha, R, R, dT_surface, dT_center)
    assert abs(r0["u_r"]) <= tol, f"Radial sphere u_r(0) nonzero: {r0['u_r']}"
    assert abs(r0["sigma_rr"] - r0["sigma_tt"]) <= tol, (
        f"Radial sphere non-isotropic at center: {r0['sigma_rr']} vs {r0['sigma_tt']}"
    )
    assert abs(rR["sigma_rr"]) <= tol, f"Radial sphere sigma_rr(R) nonzero: {rR['sigma_rr']}"

    for r in (0.2, 0.5, 0.8):
        res = solid_sphere_radial_dt(E, nu, alpha, R, r, dT_surface, dT_center)
        u_plus = solid_sphere_radial_dt(E, nu, alpha, R, r + h, dT_surface, dT_center)["u_r"]
        u_minus = solid_sphere_radial_dt(E, nu, alpha, R, r - h, dT_surface, dT_center)["u_r"]
        eps_rr_fd = (u_plus - u_minus) / (2.0 * h)
        eps_tt_fd = res["u_r"] / r
        assert abs(eps_rr_fd - res["eps_rr"]) <= tol, (
            f"Radial sphere FD eps_rr mismatch at r={r}: {eps_rr_fd} vs {res['eps_rr']}"
        )
        assert abs(eps_tt_fd - res["eps_tt"]) <= tol

        sig_fd = thermoelastic_stress_3d(
            E, nu, alpha, res["dT"], [eps_rr_fd, eps_tt_fd, eps_tt_fd, 0.0, 0.0, 0.0]
        )
        assert abs(sig_fd[0] - res["sigma_rr"]) <= tol, (
            f"Radial sphere FD sigma_rr mismatch at r={r}: {sig_fd[0]} vs {res['sigma_rr']}"
        )
        assert abs(sig_fd[1] - res["sigma_tt"]) <= tol, (
            f"Radial sphere FD sigma_tt mismatch at r={r}: {sig_fd[1]} vs {res['sigma_tt']}"
        )

        # Spherical radial equilibrium: d(sigma_rr)/dr + (2/r)*(sigma_rr - sigma_tt) = 0
        s_plus = solid_sphere_radial_dt(
            E, nu, alpha, R, r + h_eq, dT_surface, dT_center
        )["sigma_rr"]
        s_minus = solid_sphere_radial_dt(
            E, nu, alpha, R, r - h_eq, dT_surface, dT_center
        )["sigma_rr"]
        d_srr_dr = (s_plus - s_minus) / (2.0 * h_eq)
        eq_res = d_srr_dr + (2.0 / r) * (res["sigma_rr"] - res["sigma_tt"])
        assert abs(eq_res) <= tol, (
            f"Radial sphere equilibrium residual at r={r}: {eq_res}"
        )


def selftest(tol=1.0e-8):
    """Run all finite-difference equilibrium, BC, and consistency checks.

    Prints a PASS/FAIL line for each check and raises AssertionError if any
    check fails within the given tolerance (default 1e-8).
    """
    checks = [
        ("a_free_block_uniform_dt", _check_free_block),
        ("b_fixed_bar_uniform_dt", _check_fixed_bar),
        ("c_fixed_free_bar_linear_dt", _check_fixed_free_bar_linear_dt),
        ("d_constrained_3d_biaxial_and_nu0", _check_constrained_3d_and_biaxial),
        ("e1_solid_sphere_uniform_dt", _check_solid_sphere_uniform_dt),
        ("e2_solid_sphere_radial_dt", _check_solid_sphere_radial_dt),
    ]
    failures = 0
    for name, fn in checks:
        try:
            fn(tol)
            print(f"PASS: {name} (tol={tol:g})")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL: {name}: {exc}")
    if failures:
        raise AssertionError(f"{failures} of {len(checks)} selftest check(s) failed")
    return True


def build_reference_table(E, nu, alpha, dT, L, g=None, dT_center=None, n_points=5):
    """Generate a JSON-serializable table of analytic reference values."""
    _validate_elastic_constants(E, nu)
    if L <= 0.0:
        raise ValueError(f"Length L must be positive, got {L}")
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")
    if g is None:
        g = dT / L
    if dT_center is None:
        dT_center = 2.0 * dT

    xs = [L * i / (n_points - 1) for i in range(n_points)]
    return {
        "parameters": {
            "E": E,
            "nu": nu,
            "alpha": alpha,
            "dT": dT,
            "L": L,
            "g": g,
            "dT_center": dT_center,
        },
        "a_free_block_uniform_dt": {
            "corner_L_L_L": free_block_uniform_dt((L, L, L), (0.0, 0.0, 0.0), alpha, dT),
            "midpoint": free_block_uniform_dt(
                (0.5 * L, 0.5 * L, 0.5 * L), (0.0, 0.0, 0.0), alpha, dT
            ),
        },
        "b_fixed_bar_uniform_dt": fixed_bar_uniform_dt(E, alpha, dT, x=0.5 * L, L=L, nu=nu),
        "c_fixed_free_bar_linear_dt": [
            fixed_free_bar_linear_dt(alpha, dT, g, x) for x in xs
        ],
        "d_constrained_3d_uniform_dt": constrained_3d_uniform_dt(E, nu, alpha, dT),
        "d_constrained_plane_stress_biaxial_uniform_dt": (
            constrained_plane_stress_biaxial_uniform_dt(E, nu, alpha, dT)
        ),
        "e_solid_sphere_uniform_dt": [
            solid_sphere_radial_dt(E, nu, alpha, L, r, dT) for r in xs
        ],
        "e_solid_sphere_radial_dt": [
            solid_sphere_radial_dt(E, nu, alpha, L, r, dT, dT_center) for r in xs
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Classical linear thermoelastic analytic reference solutions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_self = subparsers.add_parser(
        "selftest", help="Run analytic equilibrium, BC, and consistency self-tests."
    )
    p_self.add_argument(
        "--tol", type=float, default=1.0e-8, help="Absolute/FD check tolerance."
    )

    p_table = subparsers.add_parser(
        "table", help="Print JSON table of reference values for given parameters."
    )
    p_table.add_argument("--E", type=float, default=1000.0, help="Young's modulus E.")
    p_table.add_argument("--nu", type=float, default=0.25, help="Poisson's ratio nu.")
    p_table.add_argument(
        "--alpha", type=float, default=1.0e-5, help="Linear thermal expansion coefficient."
    )
    p_table.add_argument(
        "--dT", type=float, default=50.0, help="Uniform/surface temperature change dT."
    )
    p_table.add_argument(
        "--L", type=float, default=1.0, help="Characteristic length / sphere radius L."
    )
    p_table.add_argument(
        "--g", type=float, default=None, help="Linear temperature gradient for case (c)."
    )
    p_table.add_argument(
        "--dT-center",
        type=float,
        default=None,
        help="Center temperature change for parabolic solid sphere case (e).",
    )
    p_table.add_argument(
        "--n-points", type=int, default=5, help="Number of sample points along [0, L]."
    )

    args = parser.parse_args(argv)

    if args.command == "selftest":
        try:
            selftest(tol=args.tol)
        except AssertionError:
            return 1
        return 0

    if args.command == "table":
        table = build_reference_table(
            E=args.E,
            nu=args.nu,
            alpha=args.alpha,
            dT=args.dT,
            L=args.L,
            g=args.g,
            dT_center=args.dT_center,
            n_points=args.n_points,
        )
        print(json.dumps(table, indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
