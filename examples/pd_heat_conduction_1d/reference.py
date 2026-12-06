#!/usr/bin/env python3
"""Classical (local) 1D heat-conduction analytic references for dev_soil_peri.

Provides application-neutral local continuum reference solutions to validate
nonlocal peridynamic 1D heat-conduction models in the horizon -> 0 limit:

1. Transient 1D slab (0 < x < L), uniform initial temperature T1, isothermal
   faces held at T0 for t > 0: Fourier sine series with explicit truncation
   error bound, plus a pure-Python explicit finite-difference (FTCS) solver.
2. Transient semi-infinite body (x > 0), uniform initial temperature T1, face
   at x = 0 held at T0 for t > 0: complementary error function (erfc) solution.
3. Steady 1D slab (0 <= x <= L) with faces at Ta, Tb and linear temperature-
   dependent conductivity k(T) = k0 * (1 + b * (T - Ta)): exact profile via
   the Kirchhoff transform.

Python 3 standard library only (math, json, argparse, sys, typing).
"""

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Sequence, Tuple


def slab_fourier_temperature(
    x: float,
    t: float,
    L: float,
    alpha: float,
    T0: float,
    T1: float,
    n_terms: int = 100,
) -> Tuple[float, float]:
    """Transient 1D slab temperature via truncated Fourier sine series.

    Solves dT/dt = alpha * d2T/dx2 on 0 < x < L, t > 0, with initial condition
    T(x, 0) = T1 and boundary conditions T(0, t) = T(L, t) = T0.

    Formula:
        T(x, t) = T0 + (4 * (T1 - T0) / pi) * sum_{m=0}^{N-1} [
            (1 / (2*m + 1)) * sin((2*m + 1) * pi * x / L)
            * exp(-((2*m + 1) * pi)^2 * Fo)
        ]
    where Fo = alpha * t / L^2 is the Fourier number and N = n_terms.

    Truncation error bound (|T_exact - T_N| <= err_bound):
        For Fo > 0, with k_N = 2*N + 1 and a = pi^2 * Fo, bounding |sin(.)| <= 1
        and the decreasing tail by its first term plus half the integral:
            err_bound = (4 * |T1 - T0| / pi) * (exp(-a * k_N^2) / k_N)
                        * (1 + 1 / (4 * a * k_N))
        For Fo == 0 and 0 < x < L, by Abel summation (Dirichlet bound):
            err_bound = 4 * |T1 - T0| / (pi * k_N * sin(pi * x / L))

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Sections 3.3-3.4, ISBN 978-0198533689.

    Args:
        x: Spatial coordinate in [0, L].
        t: Time (>= 0).
        L: Slab thickness (> 0).
        alpha: Thermal diffusivity (> 0).
        T0: Boundary temperature at x = 0 and x = L.
        T1: Uniform initial temperature.
        n_terms: Number of odd Fourier harmonics (m = 0 .. n_terms - 1).

    Returns:
        Tuple (T, err_bound) of the truncated series value and an upper bound
        on the truncation error.
    """
    if L <= 0.0:
        raise ValueError("L must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if not (0.0 <= x <= L):
        raise ValueError("x must lie in [0, L]")
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")

    fo = alpha * t / (L * L)
    pi = math.pi
    theta = pi * x / L
    pi2_fo = pi * pi * fo

    series_sum = 0.0
    for m in range(n_terms):
        k = 2 * m + 1
        exponent = -k * k * pi2_fo
        if exponent < -750.0:
            break
        series_sum += (math.sin(k * theta) / k) * math.exp(exponent)

    temp = T0 + (4.0 * (T1 - T0) / pi) * series_sum

    k_next = 2 * n_terms + 1
    delta_T = abs(T1 - T0)
    if delta_T == 0.0 or x == 0.0 or x == L:
        err_bound = 0.0
    elif fo > 0.0:
        exp_arg = -k_next * k_next * pi2_fo
        if exp_arg < -750.0:
            err_bound = 0.0
        else:
            err_bound = (
                (4.0 * delta_T / pi)
                * (math.exp(exp_arg) / k_next)
                * (1.0 + 1.0 / (4.0 * pi2_fo * k_next))
            )
    else:
        err_bound = (4.0 * delta_T) / (pi * k_next * math.sin(theta))

    return temp, err_bound


def slab_fourier_heat_flux(
    x: float,
    t: float,
    L: float,
    alpha: float,
    k_cond: float,
    T0: float,
    T1: float,
    n_terms: int = 100,
) -> float:
    """Transient 1D slab conductive heat flux q(x, t) = -k * dT/dx.

    Formula (term-by-term derivative of the Fourier sine series for t > 0):
        q(x, t) = -(4 * k_cond * (T1 - T0) / L) * sum_{m=0}^{N-1} [
            cos((2*m + 1) * pi * x / L) * exp(-((2*m + 1) * pi)^2 * Fo)
        ]
    where Fo = alpha * t / L^2.

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Sections 3.3-3.4, ISBN 978-0198533689.

    Args:
        x: Spatial coordinate in [0, L].
        t: Time (> 0).
        L: Slab thickness (> 0).
        alpha: Thermal diffusivity (> 0).
        k_cond: Constant thermal conductivity (> 0).
        T0: Boundary temperature at x = 0 and x = L.
        T1: Uniform initial temperature.
        n_terms: Number of odd Fourier harmonics.

    Returns:
        Heat flux q(x, t) in the +x direction.
    """
    if L <= 0.0:
        raise ValueError("L must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if k_cond <= 0.0:
        raise ValueError("k_cond must be positive")
    if t <= 0.0:
        raise ValueError("t must be strictly positive for heat flux series")
    if not (0.0 <= x <= L):
        raise ValueError("x must lie in [0, L]")
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")

    fo = alpha * t / (L * L)
    pi = math.pi
    theta = pi * x / L
    pi2_fo = pi * pi * fo

    series_sum = 0.0
    for m in range(n_terms):
        k = 2 * m + 1
        exponent = -k * k * pi2_fo
        if exponent < -750.0:
            break
        series_sum += math.cos(k * theta) * math.exp(exponent)

    return -(4.0 * k_cond * (T1 - T0) / L) * series_sum


def semi_infinite_erfc_temperature(
    x: float,
    t: float,
    alpha: float,
    T0: float,
    T1: float,
) -> float:
    """Transient semi-infinite 1D conduction via the complementary error function.

    Solves dT/dt = alpha * d2T/dx2 on x > 0, t > 0, with initial condition
    T(x, 0) = T1, boundary condition T(0, t) = T0, and T(inf, t) = T1.

    Formula:
        T(x, t) = T1 - (T1 - T0) * erfc(x / (2 * sqrt(alpha * t)))
    evaluated using math.erfc.

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Section 2.4, ISBN 978-0198533689.

    Args:
        x: Distance from the face (>= 0).
        t: Time (>= 0).
        alpha: Thermal diffusivity (> 0).
        T0: Face temperature at x = 0 for t > 0.
        T1: Uniform initial temperature.

    Returns:
        Temperature T(x, t).
    """
    if x < 0.0:
        raise ValueError("x must be non-negative")
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if t == 0.0:
        return T0 if x == 0.0 else T1

    eta = x / (2.0 * math.sqrt(alpha * t))
    return T1 - (T1 - T0) * math.erfc(eta)


def kirchhoff_conductivity(T: float, Ta: float, k0: float, b: float) -> float:
    """Linear temperature-dependent thermal conductivity.

    Formula:
        k(T) = k0 * (1 + b * (T - Ta))

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Section 1.6 (variable conductivity /
        Kirchhoff transformation), ISBN 978-0198533689.
    """
    return k0 * (1.0 + b * (T - Ta))


def kirchhoff_steady_slab_temperature(
    x: float,
    L: float,
    Ta: float,
    Tb: float,
    k0: float,
    b: float,
) -> float:
    """Exact steady 1D slab profile for k(T) = k0 * (1 + b * (T - Ta)).

    Solves d/dx (k(T) * dT/dx) = 0 on 0 <= x <= L with T(0) = Ta, T(L) = Tb.

    Formula (Kirchhoff transform):
        Psi(T) = integral_{Ta}^{T} k(tau) dtau
               = k0 * ((T - Ta) + (b / 2) * (T - Ta)^2)
        d2Psi/dx2 = 0  =>  Psi(x) = (x / L) * Psi(Tb).
    Setting dT = T(x) - Ta, dTb = Tb - Ta, and phi = (x / L) * (dTb + 0.5*b*dTb^2),
    the quadratic (b / 2) * dT^2 + dT - phi = 0 has the physical branch
    (rationalized to avoid cancellation as b -> 0):
        T(x) = Ta + (2 * phi) / (1 + sqrt(1 + 2 * b * phi))
    which reduces smoothly to T(x) = Ta + (x / L) * (Tb - Ta) when b = 0.

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Section 1.6 (Kirchhoff transformation,
        pp. 10-11), ISBN 978-0198533689.

    Args:
        x: Spatial coordinate in [0, L].
        L: Slab thickness (> 0).
        Ta: Temperature at x = 0.
        Tb: Temperature at x = L.
        k0: Reference conductivity k(Ta) (> 0).
        b: Linear temperature coefficient (must satisfy 1 + b*(Tb - Ta) > 0).

    Returns:
        Exact steady-state temperature T(x).
    """
    if L <= 0.0:
        raise ValueError("L must be positive")
    if not (0.0 <= x <= L):
        raise ValueError("x must lie in [0, L]")
    if k0 <= 0.0:
        raise ValueError("k0 must be positive")

    dTb = Tb - Ta
    if 1.0 + b * dTb <= 0.0:
        raise ValueError("Conductivity k(T) must remain strictly positive on [Ta, Tb]")

    xi = x / L
    phi = xi * (dTb + 0.5 * b * dTb * dTb)
    disc = 1.0 + 2.0 * b * phi
    if disc < 0.0:
        raise ValueError("Negative discriminant in Kirchhoff quadratic inversion")

    dT = (2.0 * phi) / (1.0 + math.sqrt(disc))
    return Ta + dT


def kirchhoff_steady_slab_flux(
    L: float,
    Ta: float,
    Tb: float,
    k0: float,
    b: float,
) -> float:
    """Constant steady-state heat flux q = -k(T) * dT/dx across the Kirchhoff slab.

    Formula:
        q = -dPsi/dx = -(k0 / L) * ((Tb - Ta) + (b / 2) * (Tb - Ta)^2)

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Section 1.6 (Kirchhoff transformation,
        pp. 10-11), ISBN 978-0198533689.

    Args:
        L: Slab thickness (> 0).
        Ta: Temperature at x = 0.
        Tb: Temperature at x = L.
        k0: Reference conductivity k(Ta) (> 0).
        b: Linear temperature coefficient (must satisfy 1 + b*(Tb - Ta) > 0).

    Returns:
        Constant heat flux q in the +x direction.
    """
    if L <= 0.0:
        raise ValueError("L must be positive")
    if k0 <= 0.0:
        raise ValueError("k0 must be positive")

    dTb = Tb - Ta
    if 1.0 + b * dTb <= 0.0:
        raise ValueError("Conductivity k(T) must remain strictly positive on [Ta, Tb]")

    return -(k0 / L) * (dTb + 0.5 * b * dTb * dTb)


def slab_explicit_fd_solver(
    L: float,
    alpha: float,
    T0: float,
    T1: float,
    times: Sequence[float],
    n_nodes: int = 201,
    r_max: float = 0.4,
) -> Tuple[List[float], Dict[float, List[float]]]:
    """Pure-Python explicit FTCS finite-difference solver for the 1D transient slab.

    Discretizes dT/dt = alpha * d2T/dx2 on n_nodes uniform nodes x_i = i * dx
    (dx = L / (n_nodes - 1)) with Dirichlet faces T_0 = T_{n-1} = T0 and
    interior initial value T_i = T1:
        T_i^{n+1} = (1 - 2*r) * T_i^n + r * (T_{i-1}^n + T_{i+1}^n)
    where r = alpha * dt / dx^2 <= r_max <= 0.5 for stability.

    Source:
        Smith, G. D. (1985), Numerical Solution of Partial Differential Equations:
        Finite Difference Methods, 3rd ed., Oxford University Press, Ch. 2,
        ISBN 978-0198596509 (explicit forward-time central-space scheme).

    Args:
        L: Slab thickness (> 0).
        alpha: Thermal diffusivity (> 0).
        T0: Boundary temperature at x = 0 and x = L.
        T1: Uniform initial interior temperature.
        times: Output times (>= 0) at which snapshots are recorded.
        n_nodes: Total number of uniform grid nodes (default 201).
        r_max: Maximum diffusion number alpha * dt / dx^2 in (0, 0.5].

    Returns:
        Tuple (xs, snapshots) where xs is the list of node coordinates and
        snapshots maps each requested float time to its nodal temperature list.
    """
    if L <= 0.0:
        raise ValueError("L must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if n_nodes < 3:
        raise ValueError("n_nodes must be >= 3")
    if not (0.0 < r_max <= 0.5):
        raise ValueError("r_max must lie in (0, 0.5] for FTCS stability")

    sorted_times = sorted({float(t) for t in times})
    if any(t < 0.0 for t in sorted_times):
        raise ValueError("All requested times must be non-negative")

    dx = L / (n_nodes - 1)
    xs = [i * dx for i in range(n_nodes)]
    T = [T1] * n_nodes
    T[0] = T0
    T[-1] = T0
    T_next = [0.0] * n_nodes
    T_next[0] = T0
    T_next[-1] = T0

    dt_max = r_max * dx * dx / alpha
    snapshots: Dict[float, List[float]] = {}
    t_cur = 0.0
    last_interior = n_nodes - 1

    for t_target in sorted_times:
        dt_span = t_target - t_cur
        if dt_span > 0.0:
            n_steps = max(1, math.ceil(dt_span / dt_max))
            dt = dt_span / n_steps
            r = alpha * dt / (dx * dx)
            one_minus_2r = 1.0 - 2.0 * r
            for _ in range(n_steps):
                for i in range(1, last_interior):
                    T_next[i] = one_minus_2r * T[i] + r * (T[i - 1] + T[i + 1])
                T, T_next = T_next, T
            t_cur = t_target
        snapshots[t_target] = list(T)

    return xs, snapshots


def _simpson_integral(values: Sequence[float], dx: float) -> float:
    """Composite Simpson's rule for an odd number of uniformly spaced samples."""
    n = len(values) - 1
    if n < 2 or n % 2 != 0:
        raise ValueError("Simpson's rule requires an odd number of samples >= 3")
    odd_sum = sum(values[1:n:2])
    even_sum = sum(values[2:n:2])
    return (dx / 3.0) * (values[0] + values[-1] + 4.0 * odd_sum + 2.0 * even_sum)


def _check_series_t_to_0() -> str:
    L = 1.0
    alpha = 1.0
    T0 = 20.0
    T1 = 100.0
    t = 1.0e-4
    n_terms = 200
    tol = 1.0e-6
    max_err = 0.0
    max_bound = 0.0
    for x in (0.2 * L, 0.5 * L, 0.8 * L):
        temp, bound = slab_fourier_temperature(x, t, L, alpha, T0, T1, n_terms=n_terms)
        err = abs(temp - T1)
        max_err = max(max_err, err)
        max_bound = max(max_bound, bound)
        assert err < tol, f"at x={x}: |T - T1| = {err:.3e} >= {tol:.1e}"
        assert bound < tol, f"at x={x}: truncation bound {bound:.3e} >= {tol:.1e}"
    return f"max |T - T1| = {max_err:.3e}, max trunc bound = {max_bound:.3e} < {tol:.1e}"


def _check_series_vs_fd() -> str:
    L = 1.0
    alpha = 1.0
    T0 = 20.0
    T1 = 100.0
    fo_list = (0.05, 0.2)
    times = [fo * L * L / alpha for fo in fo_list]
    tol = 1.0e-3
    xs, snapshots = slab_explicit_fd_solver(
        L=L, alpha=alpha, T0=T0, T1=T1, times=times, n_nodes=201, r_max=0.4
    )
    details = []
    for fo, t in zip(fo_list, times):
        T_fd = snapshots[t]
        T_ana = [
            slab_fourier_temperature(x, t, L, alpha, T0, T1, n_terms=100)[0]
            for x in xs
        ]
        rel_linf = max(abs(a - b) for a, b in zip(T_fd, T_ana)) / abs(T1 - T0)
        l2_num = math.sqrt(sum((a - b) ** 2 for a, b in zip(T_fd, T_ana)))
        l2_den = math.sqrt(sum((b - T0) ** 2 for b in T_ana))
        rel_l2 = l2_num / l2_den
        assert rel_linf < tol, f"Fo={fo}: rel Linf err {rel_linf:.3e} >= {tol:.1e}"
        assert rel_l2 < tol, f"Fo={fo}: rel L2 err {rel_l2:.3e} >= {tol:.1e}"
        details.append(f"Fo={fo}: Linf={rel_linf:.3e}, L2={rel_l2:.3e}")
    return "; ".join(details) + f" < {tol:.1e}"


def _check_slab_matches_erfc() -> str:
    L = 1.0
    alpha = 1.0
    T0 = 20.0
    T1 = 100.0
    t = 1.0e-3
    tol = 1.0e-6
    max_diff = 0.0
    for x in (0.005, 0.01, 0.02, 0.05, 0.1):
        T_slab, bound = slab_fourier_temperature(x, t, L, alpha, T0, T1, n_terms=100)
        T_semi = semi_infinite_erfc_temperature(x, t, alpha, T0, T1)
        diff = abs(T_slab - T_semi)
        max_diff = max(max_diff, diff)
        assert bound < tol, f"at x={x}: truncation bound {bound:.3e} >= {tol:.1e}"
        assert diff < tol, f"at x={x}: |T_slab - T_erfc| = {diff:.3e} >= {tol:.1e}"
    return f"max |T_slab - T_erfc| = {max_diff:.3e} < {tol:.1e}"


def _check_kirchhoff_bc_and_linear() -> str:
    L = 2.0
    Ta = 20.0
    Tb = 120.0
    k0 = 1.5
    tol = 1.0e-12
    max_bc_err = 0.0
    for b in (0.01, -0.005, 0.0):
        T_left = kirchhoff_steady_slab_temperature(0.0, L, Ta, Tb, k0, b)
        T_right = kirchhoff_steady_slab_temperature(L, L, Ta, Tb, k0, b)
        err_l = abs(T_left - Ta)
        err_r = abs(T_right - Tb)
        max_bc_err = max(max_bc_err, err_l, err_r)
        assert err_l < tol, f"b={b}: |T(0) - Ta| = {err_l:.3e} >= {tol:.1e}"
        assert err_r < tol, f"b={b}: |T(L) - Tb| = {err_r:.3e} >= {tol:.1e}"

    max_lin_err = 0.0
    for frac in (0.0, 0.2, 0.5, 0.75, 1.0):
        x = frac * L
        T_val = kirchhoff_steady_slab_temperature(x, L, Ta, Tb, k0, b=0.0)
        T_lin = Ta + frac * (Tb - Ta)
        err = abs(T_val - T_lin)
        max_lin_err = max(max_lin_err, err)
        assert err < tol, f"b=0 at x={x}: |T - T_lin| = {err:.3e} >= {tol:.1e}"

    return f"max BC err = {max_bc_err:.3e}, max linear err = {max_lin_err:.3e} < {tol:.1e}"


def _check_energy_flux_continuity() -> str:
    # 1. Steady Kirchhoff slab: q(x) = -k(T) dT/dx is constant across [0, L].
    L = 2.0
    Ta = 20.0
    Tb = 120.0
    k0 = 1.5
    b = 0.01
    h = 1.0e-6 * L
    tol_steady = 1.0e-7
    q_exact = kirchhoff_steady_slab_flux(L, Ta, Tb, k0, b)
    max_q_rel_err = 0.0
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
        x = frac * L
        Tc = kirchhoff_steady_slab_temperature(x, L, Ta, Tb, k0, b)
        Tp = kirchhoff_steady_slab_temperature(x + h, L, Ta, Tb, k0, b)
        Tm = kirchhoff_steady_slab_temperature(x - h, L, Ta, Tb, k0, b)
        dT_dx = (Tp - Tm) / (2.0 * h)
        q_num = -kirchhoff_conductivity(Tc, Ta, k0, b) * dT_dx
        rel_err = abs(q_num - q_exact) / abs(q_exact)
        max_q_rel_err = max(max_q_rel_err, rel_err)
        assert rel_err < tol_steady, (
            f"Kirchhoff flux continuity at x={x}: rel err {rel_err:.3e} >= {tol_steady:.1e}"
        )

    T_0 = kirchhoff_steady_slab_temperature(0.0, L, Ta, Tb, k0, b)
    T_h = kirchhoff_steady_slab_temperature(h, L, Ta, Tb, k0, b)
    T_2h = kirchhoff_steady_slab_temperature(2.0 * h, L, Ta, Tb, k0, b)
    q_left = -kirchhoff_conductivity(T_0, Ta, k0, b) * (-3.0 * T_0 + 4.0 * T_h - T_2h) / (2.0 * h)

    T_L = kirchhoff_steady_slab_temperature(L, L, Ta, Tb, k0, b)
    T_Lm = kirchhoff_steady_slab_temperature(L - h, L, Ta, Tb, k0, b)
    T_L2m = kirchhoff_steady_slab_temperature(L - 2.0 * h, L, Ta, Tb, k0, b)
    q_right = -kirchhoff_conductivity(T_L, Ta, k0, b) * (3.0 * T_L - 4.0 * T_Lm + T_L2m) / (2.0 * h)
    face_rel_err = abs(q_left - q_right) / abs(q_exact)
    assert face_rel_err < tol_steady, (
        f"Kirchhoff face flux balance: rel err {face_rel_err:.3e} >= {tol_steady:.1e}"
    )

    # 2. Transient slab global energy balance: -dE/dt = (alpha/k) * (q(L,t) - q(0,t)).
    Ls = 1.0
    alpha = 1.0
    k_cond = 2.5
    T0 = 20.0
    T1 = 100.0
    t_mid = 0.1
    ht = 1.0e-5
    n_pts = 201
    dx = Ls / (n_pts - 1)
    xs = [i * dx for i in range(n_pts)]
    E_minus = _simpson_integral(
        [slab_fourier_temperature(x, t_mid - ht, Ls, alpha, T0, T1, 100)[0] - T0 for x in xs],
        dx,
    )
    E_plus = _simpson_integral(
        [slab_fourier_temperature(x, t_mid + ht, Ls, alpha, T0, T1, 100)[0] - T0 for x in xs],
        dx,
    )
    dE_dt = (E_plus - E_minus) / (2.0 * ht)
    q_l_t = slab_fourier_heat_flux(0.0, t_mid, Ls, alpha, k_cond, T0, T1, 100)
    q_r_t = slab_fourier_heat_flux(Ls, t_mid, Ls, alpha, k_cond, T0, T1, 100)
    net_outflow = (alpha / k_cond) * (q_r_t - q_l_t)
    tol_transient = 1.0e-6
    rel_energy_err = abs(-dE_dt - net_outflow) / abs(net_outflow)
    assert rel_energy_err < tol_transient, (
        f"Transient energy balance: rel err {rel_energy_err:.3e} >= {tol_transient:.1e}"
    )

    return (
        f"steady max rel err = {max(max_q_rel_err, face_rel_err):.3e} < {tol_steady:.1e}; "
        f"transient energy rel err = {rel_energy_err:.3e} < {tol_transient:.1e}"
    )


def selftest(verbose: bool = True) -> None:
    """Run all verification checks with explicit tolerances.

    Prints PASS/FAIL lines when verbose=True and raises AssertionError if any
    check fails.
    """
    checks = [
        ("series_t_to_0_interior", _check_series_t_to_0),
        ("series_vs_fd_fo_0.05_0.2", _check_series_vs_fd),
        ("slab_early_matches_erfc", _check_slab_matches_erfc),
        ("kirchhoff_bc_and_linear_limit", _check_kirchhoff_bc_and_linear),
        ("energy_heat_flux_continuity", _check_energy_flux_continuity),
    ]
    failures: List[Tuple[str, str]] = []
    for name, fn in checks:
        try:
            detail = fn()
            if verbose:
                print(f"PASS: {name} ({detail})")
        except AssertionError as exc:
            failures.append((name, str(exc)))
            if verbose:
                print(f"FAIL: {name} ({exc})")

    assert not failures, (
        f"{len(failures)} selftest check(s) failed: "
        + ", ".join(f"{name}: {msg}" for name, msg in failures)
    )


def build_reference_table(args: argparse.Namespace) -> Dict[str, Any]:
    """Construct a JSON-serializable table of reference values for the CLI."""
    if args.nx < 2:
        raise ValueError("--nx must be >= 2")

    xs = [args.L * i / (args.nx - 1) for i in range(args.nx)]
    out: Dict[str, Any] = {"case": args.case}

    if args.case in ("all", "slab"):
        fo_list = args.Fo if args.Fo else [0.05, 0.2]
        slab_profiles = []
        for fo in fo_list:
            t = fo * args.L * args.L / args.alpha
            rows = []
            for x in xs:
                temp, err_bound = slab_fourier_temperature(
                    x, t, args.L, args.alpha, args.T0, args.T1, n_terms=args.n_terms
                )
                rows.append({"x": x, "T": temp, "truncation_error_bound": err_bound})
            slab_profiles.append({"Fo": fo, "t": t, "profile": rows})
        out["slab"] = {
            "L": args.L,
            "alpha": args.alpha,
            "T0": args.T0,
            "T1": args.T1,
            "n_terms": args.n_terms,
            "profiles": slab_profiles,
        }

    if args.case in ("all", "semi_infinite"):
        t_semi = (
            args.t
            if args.t is not None
            else (args.Fo[0] if args.Fo else 0.05) * args.L * args.L / args.alpha
        )
        semi_rows = [
            {
                "x": x,
                "T": semi_infinite_erfc_temperature(x, t_semi, args.alpha, args.T0, args.T1),
            }
            for x in xs
        ]
        out["semi_infinite"] = {
            "alpha": args.alpha,
            "T0": args.T0,
            "T1": args.T1,
            "t": t_semi,
            "profile": semi_rows,
        }

    if args.case in ("all", "kirchhoff"):
        q_const = kirchhoff_steady_slab_flux(args.L, args.Ta, args.Tb, args.k0, args.b)
        kirch_rows = []
        for x in xs:
            temp = kirchhoff_steady_slab_temperature(
                x, args.L, args.Ta, args.Tb, args.k0, args.b
            )
            kirch_rows.append(
                {
                    "x": x,
                    "T": temp,
                    "k": kirchhoff_conductivity(temp, args.Ta, args.k0, args.b),
                }
            )
        out["kirchhoff"] = {
            "L": args.L,
            "Ta": args.Ta,
            "Tb": args.Tb,
            "k0": args.k0,
            "b": args.b,
            "heat_flux": q_const,
            "profile": kirch_rows,
        }

    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classical 1D heat-conduction analytic reference solutions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "selftest",
        help="Run verification checks, print PASS/FAIL lines, exit nonzero on failure.",
    )

    table_p = subparsers.add_parser(
        "table",
        help="Print JSON table of reference values.",
    )
    table_p.add_argument(
        "--case",
        choices=("all", "slab", "semi_infinite", "kirchhoff"),
        default="all",
        help="Reference case to output (default: all).",
    )
    table_p.add_argument("--L", type=float, default=1.0, help="Slab thickness L.")
    table_p.add_argument("--alpha", type=float, default=1.0, help="Thermal diffusivity.")
    table_p.add_argument("--T0", type=float, default=0.0, help="Boundary temperature T0.")
    table_p.add_argument("--T1", type=float, default=1.0, help="Initial temperature T1.")
    table_p.add_argument(
        "--Fo",
        type=float,
        nargs="+",
        default=[0.05, 0.2],
        help="Fourier number(s) for transient slab profiles.",
    )
    table_p.add_argument(
        "--t",
        type=float,
        default=None,
        help="Time for semi-infinite profile (defaults to first Fo * L^2 / alpha).",
    )
    table_p.add_argument(
        "--n-terms", type=int, default=100, help="Number of Fourier series terms."
    )
    table_p.add_argument(
        "--nx", type=int, default=11, help="Number of spatial sample points in [0, L]."
    )
    table_p.add_argument("--Ta", type=float, default=0.0, help="Kirchhoff face temperature Ta.")
    table_p.add_argument("--Tb", type=float, default=1.0, help="Kirchhoff face temperature Tb.")
    table_p.add_argument("--k0", type=float, default=1.0, help="Reference conductivity k0.")
    table_p.add_argument("--b", type=float, default=0.5, help="Conductivity coefficient b.")
    table_p.add_argument("--indent", type=int, default=2, help="JSON indentation level.")

    return parser


def main(argv: Sequence[str] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "selftest":
        try:
            selftest(verbose=True)
        except AssertionError:
            return 1
        return 0
    if args.command == "table":
        data = build_reference_table(args)
        print(json.dumps(data, indent=args.indent))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
