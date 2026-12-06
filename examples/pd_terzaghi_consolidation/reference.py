#!/usr/bin/env python3
"""Classical analytic reference solutions for 1D poroelastic verification.

Public, application-neutral reference script for dev_soil_peri using only the
Python 3 standard library. Provides:
  (a) 1D linear pressure diffusion in a semi-infinite column with drained surface.
  (b) Terzaghi 1D consolidation of a finite layer (single- or double-drained):
      excess pore pressure series, average degree of consolidation, settlement,
      and consolidation coefficient in both soil-mechanics and Biot forms.
  (c) A pure-Python implicit finite-difference solver for cross-verification.
  (d) CLI entrypoints: `selftest` and `table`.
"""

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


def semi_infinite_pressure(z: float, t: float, c: float, p0: float = 1.0) -> float:
    """1D linear pressure diffusion in a semi-infinite column with drained surface.

    Formula:
        p(z, t) = p0 * erf(z / (2 * sqrt(c * t)))

    Boundary / initial conditions:
        p(0, t) = 0 for t > 0,  p(z, 0) = p0 for z > 0.

    Source:
        Carslaw, H. S., & Jaeger, J. C. (1959), Conduction of Heat in Solids,
        2nd ed., Oxford University Press, Section 2.4, ISBN 978-0198533689;
        Wang, H. F. (2000), Theory of Linear Poroelasticity, Princeton
        University Press, Ch. 4, ISBN 978-0691037462,
        doi:10.1515/9781400885688.
    """
    if z < 0.0:
        raise ValueError("Depth z must be non-negative.")
    if t < 0.0:
        raise ValueError("Time t must be non-negative.")
    if c <= 0.0:
        raise ValueError("Diffusivity c must be positive.")
    if z == 0.0:
        return 0.0
    if t == 0.0:
        return float(p0)
    return float(p0) * math.erf(z / (2.0 * math.sqrt(c * t)))


def drainage_length(H: float, double_drained: bool = False) -> float:
    """Drainage path length H_d for a consolidating layer of thickness H.

    Formula:
        H_d = H / 2  if drained at both top and bottom faces,
        H_d = H      if drained at top face only.

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if H <= 0.0:
        raise ValueError("Layer thickness H must be positive.")
    return 0.5 * H if double_drained else float(H)


def time_factor(c_v: float, t: float, H_d: float) -> float:
    """Dimensionless Terzaghi time factor T_v.

    Formula:
        T_v = c_v * t / H_d^2

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if c_v <= 0.0:
        raise ValueError("Consolidation coefficient c_v must be positive.")
    if t < 0.0:
        raise ValueError("Time t must be non-negative.")
    if H_d <= 0.0:
        raise ValueError("Drainage length H_d must be positive.")
    return c_v * t / (H_d * H_d)


def terzaghi_pore_pressure_ratio(
    z: float,
    Tv: float,
    H_d: float,
    double_drained: bool = False,
    n_terms: Optional[int] = None,
    max_terms: int = 10000,
) -> float:
    """Normalized excess pore pressure u(z, t) / u0 from Terzaghi Fourier series.

    Formula:
        u(z, t) / u0 = sum_{m=0}^{inf} (2 / M) * sin(M * z / H_d) * exp(-M^2 * T_v),
        M = pi * (2 * m + 1) / 2.

    Domain:
        Single-drained (top drained at z=0, impermeable base at z=H_d): 0 <= z <= H_d.
        Double-drained (drained at z=0 and z=2*H_d=H): 0 <= z <= 2*H_d.

    Source:
        Terzaghi, K. (1925), Erdbaumechanik auf bodenphysikalischer Grundlage,
        Franz Deuticke, Vienna; Terzaghi, K. (1943), Theoretical Soil Mechanics,
        John Wiley & Sons, Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if H_d <= 0.0:
        raise ValueError("Drainage length H_d must be positive.")
    if Tv < 0.0:
        raise ValueError("Time factor Tv must be non-negative.")
    H = 2.0 * H_d if double_drained else H_d
    tol = 1e-14 * H_d
    if z < -tol or z > H + tol:
        raise ValueError(f"Depth z={z} outside [0, {H}].")
    z_clamped = min(max(z, 0.0), H)

    if z_clamped == 0.0:
        return 0.0
    if double_drained and abs(z_clamped - H) <= tol:
        return 0.0
    if Tv == 0.0:
        return 1.0

    limit = max_terms if n_terms is None else n_terms
    if limit < 1:
        raise ValueError("Number of series terms must be >= 1.")

    z_ratio = z_clamped / H_d
    total = 0.0
    for m in range(limit):
        M = 0.5 * math.pi * (2 * m + 1)
        exponent = M * M * Tv
        if n_terms is None and exponent > 50.0:
            break
        total += (2.0 / M) * math.sin(M * z_ratio) * math.exp(-exponent)
    return total


def terzaghi_pore_pressure(
    z: float,
    t: float,
    H: float,
    c_v: float,
    u0: float = 1.0,
    double_drained: bool = False,
    n_terms: Optional[int] = None,
) -> float:
    """Excess pore pressure u(z, t) for 1D Terzaghi consolidation.

    Formula:
        u(z, t) = u0 * sum_{m=0}^{inf} (2 / M) * sin(M * z / H_d) * exp(-M^2 * T_v),
        H_d = H / 2 (double-drained) or H (single-drained), T_v = c_v * t / H_d^2.

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    H_d = drainage_length(H, double_drained=double_drained)
    Tv = time_factor(c_v, t, H_d)
    return float(u0) * terzaghi_pore_pressure_ratio(
        z=z,
        Tv=Tv,
        H_d=H_d,
        double_drained=double_drained,
        n_terms=n_terms,
    )


def terzaghi_degree_of_consolidation(
    Tv: float,
    n_terms: Optional[int] = None,
    max_terms: int = 10000,
) -> float:
    """Average degree of consolidation U(T_v) for 1D Terzaghi consolidation.

    Formula:
        U(T_v) = 1 - sum_{m=0}^{inf} (2 / M^2) * exp(-M^2 * T_v),
        M = pi * (2 * m + 1) / 2.

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if Tv < 0.0:
        raise ValueError("Time factor Tv must be non-negative.")
    if Tv == 0.0:
        return 0.0
    limit = max_terms if n_terms is None else n_terms
    if limit < 1:
        raise ValueError("Number of series terms must be >= 1.")

    residual = 0.0
    for m in range(limit):
        M = 0.5 * math.pi * (2 * m + 1)
        exponent = M * M * Tv
        if n_terms is None and exponent > 50.0:
            break
        residual += (2.0 / (M * M)) * math.exp(-exponent)
    return 1.0 - residual


def terzaghi_early_time_U(Tv: float) -> float:
    """Early-time asymptotic approximation for average degree of consolidation.

    Formula:
        U(T_v) ~= sqrt(4 * T_v / pi)  for small T_v (e.g. T_v < 0.05).

    Source:
        Knappett, J. A., & Craig, R. F. (2012), Craig's Soil Mechanics, 8th ed.,
        Spon Press / CRC Press, Ch. 4, ISBN 978-0415561266; Terzaghi, K. (1943),
        Theoretical Soil Mechanics, Ch. XIII, doi:10.1002/9780470172766.
    """
    if Tv < 0.0:
        raise ValueError("Time factor Tv must be non-negative.")
    return math.sqrt(4.0 * Tv / math.pi)


def terzaghi_final_settlement(H: float, m_v: float, load: float) -> float:
    """Final 1D consolidation settlement s_final.

    Formula:
        s_final = m_v * H * load

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if H <= 0.0:
        raise ValueError("Layer thickness H must be positive.")
    if m_v <= 0.0:
        raise ValueError("Volume compressibility m_v must be positive.")
    return m_v * H * load


def terzaghi_settlement(
    t: float,
    H: float,
    c_v: float,
    m_v: float,
    load: float,
    double_drained: bool = False,
    n_terms: Optional[int] = None,
) -> float:
    """Time-dependent 1D consolidation settlement s(t).

    Formula:
        s(t) = U(T_v) * s_final,
        s_final = m_v * H * load,  T_v = c_v * t / H_d^2.

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    H_d = drainage_length(H, double_drained=double_drained)
    Tv = time_factor(c_v, t, H_d)
    U = terzaghi_degree_of_consolidation(Tv, n_terms=n_terms)
    return U * terzaghi_final_settlement(H, m_v, load)


def consolidation_coeff_soil(k_hydraulic: float, gamma_w: float, m_v: float) -> float:
    """Soil-mechanics coefficient of consolidation c_v.

    Formula:
        c_v = k / (gamma_w * m_v)

    where k is hydraulic conductivity [m/s], gamma_w is fluid unit weight [N/m^3],
    and m_v = 1 / M_constrained is coefficient of volume compressibility [1/Pa].

    Source:
        Terzaghi, K. (1943), Theoretical Soil Mechanics, John Wiley & Sons,
        Ch. XIII (Articles 97-102), ISBN 978-0471853053,
        doi:10.1002/9780470172766.
    """
    if k_hydraulic <= 0.0:
        raise ValueError("Hydraulic conductivity k_hydraulic must be positive.")
    if gamma_w <= 0.0:
        raise ValueError("Fluid unit weight gamma_w must be positive.")
    if m_v <= 0.0:
        raise ValueError("Volume compressibility m_v must be positive.")
    return k_hydraulic / (gamma_w * m_v)


def biot_storage_constant_strain(
    porosity: float,
    K_f: float,
    K_s: float = math.inf,
    alpha: float = 1.0,
) -> float:
    """Constrained specific storage S_eps = 1 / M_biot at constant strain.

    Formula:
        S_eps = phi / K_f + (alpha - phi) / K_s

    where phi is porosity, K_f is fluid bulk modulus [Pa], K_s is solid grain
    bulk modulus [Pa], and alpha is the Biot-Willis coefficient.

    Source:
        Biot, M. A. (1941), "General Theory of Three-Dimensional Consolidation",
        J. Appl. Phys. 12(2), 155-164, doi:10.1063/1.1712886;
        Wang, H. F. (2000), Theory of Linear Poroelasticity, Princeton
        University Press, Ch. 3, ISBN 978-0691037462,
        doi:10.1515/9781400885688.
    """
    if not (0.0 <= porosity <= 1.0):
        raise ValueError("Porosity must lie in [0, 1].")
    if K_f <= 0.0:
        raise ValueError("Fluid bulk modulus K_f must be positive.")
    if K_s <= 0.0:
        raise ValueError("Solid grain bulk modulus K_s must be positive.")
    if alpha < porosity:
        raise ValueError("Biot-Willis coefficient alpha must be >= porosity.")
    grain_term = 0.0 if math.isinf(K_s) else (alpha - porosity) / K_s
    return porosity / K_f + grain_term


def consolidation_coeff_biot(
    kappa: float,
    mu_f: float,
    alpha: float,
    M_constrained: float,
    S_eps: Optional[float] = None,
    M_biot: Optional[float] = None,
) -> float:
    """Biot poroelastic 1D consolidation coefficient (hydraulic diffusivity) c_v.

    Formula:
        c_v = (kappa / mu_f) / S_uni,
        S_uni = S_eps + alpha^2 / M_constrained,

    where kappa is intrinsic permeability [m^2], mu_f is fluid dynamic viscosity
    [Pa*s], alpha is Biot-Willis coefficient, M_constrained = K_d + (4/3)*G is
    drained constrained (oedometric) modulus [Pa], and S_eps = 1 / M_biot is
    specific storage at constant strain [1/Pa].

    In the incompressible fluid/grain limit (S_eps = 0, alpha = 1) with
    k = kappa * gamma_w / mu_f and m_v = 1 / M_constrained, this reduces to
    c_v = k / (gamma_w * m_v).

    Source:
        Biot, M. A. (1941), "General Theory of Three-Dimensional Consolidation",
        J. Appl. Phys. 12(2), 155-164, doi:10.1063/1.1712886;
        Wang, H. F. (2000), Theory of Linear Poroelasticity, Princeton
        University Press, Ch. 3-4, ISBN 978-0691037462,
        doi:10.1515/9781400885688;
        Verruijt, A. (2013), Theory and Problems of Poroelasticity, Delft
        University of Technology (open-access monograph, Ch. 2).
    """
    if kappa <= 0.0:
        raise ValueError("Intrinsic permeability kappa must be positive.")
    if mu_f <= 0.0:
        raise ValueError("Fluid viscosity mu_f must be positive.")
    if alpha <= 0.0:
        raise ValueError("Biot-Willis coefficient alpha must be positive.")
    if M_constrained <= 0.0:
        raise ValueError("Constrained modulus M_constrained must be positive.")
    if S_eps is not None and M_biot is not None:
        raise ValueError("Specify at most one of S_eps or M_biot.")
    if M_biot is not None:
        if M_biot <= 0.0:
            raise ValueError("Biot modulus M_biot must be positive.")
        storage_eps = 0.0 if math.isinf(M_biot) else 1.0 / M_biot
    elif S_eps is not None:
        if S_eps < 0.0:
            raise ValueError("Specific storage S_eps must be non-negative.")
        storage_eps = S_eps
    else:
        storage_eps = 0.0

    S_uni = storage_eps + (alpha * alpha) / M_constrained
    return (kappa / mu_f) / S_uni


def _solve_tridiagonal(
    lower: Sequence[float],
    diag: Sequence[float],
    upper: Sequence[float],
    rhs: Sequence[float],
) -> List[float]:
    """Solve tridiagonal linear system A x = rhs via the Thomas algorithm.

    Source:
        Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007),
        Numerical Recipes: The Art of Scientific Computing, 3rd ed., Cambridge
        University Press, Section 2.4 (tridiagonal systems / Thomas algorithm),
        ISBN 978-0521880688.
    """
    n = len(diag)
    if n == 0:
        return []
    if n == 1:
        return [rhs[0] / diag[0]]
    c_prime = [0.0] * n
    d_prime = [0.0] * n
    c_prime[0] = upper[0] / diag[0]
    d_prime[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def solve_terzaghi_implicit_fd(
    Tv: float,
    n_cells: int = 100,
    n_steps: int = 500,
    double_drained: bool = False,
) -> Tuple[List[float], List[float]]:
    """Pure-Python backward-Euler implicit finite-difference solver for 1D diffusion.

    Solves:
        du / dT_v = d^2 u / dZ^2
    with Z = z / H_d in [0, 1] (single-drained: u(0)=0, du/dZ(1)=0) or
    Z in [0, 2] (double-drained: u(0)=0, u(2)=0) and initial condition u=1
    on the interior.

    Source:
        Smith, G. D. (1985), Numerical Solution of Partial Differential Equations:
        Finite Difference Methods, 3rd ed., Oxford University Press, Ch. 2,
        ISBN 978-0198596509 (backward-Euler central-difference scheme with
        ghost-node Neumann reflection at Z=1).
    """
    if Tv < 0.0:
        raise ValueError("Time factor Tv must be non-negative.")
    if n_cells < 2:
        raise ValueError("n_cells must be >= 2.")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")

    L = 2.0 if double_drained else 1.0
    dZ = L / n_cells
    z_grid = [i * dZ for i in range(n_cells + 1)]

    if Tv == 0.0:
        u_init = [
            0.0 if (i == 0 or (double_drained and i == n_cells)) else 1.0
            for i in range(n_cells + 1)
        ]
        return z_grid, u_init

    dTv = Tv / n_steps
    r = dTv / (dZ * dZ)

    if not double_drained:
        m = n_cells
        u = [1.0] * m
        lower = [-r] * m
        lower[0] = 0.0
        lower[m - 1] = -2.0 * r
        diag = [1.0 + 2.0 * r] * m
        upper = [-r] * m
        upper[m - 1] = 0.0
        for _ in range(n_steps):
            u = _solve_tridiagonal(lower, diag, upper, u)
        return z_grid, [0.0] + u

    m = n_cells - 1
    u = [1.0] * m
    lower = [-r] * m
    lower[0] = 0.0
    diag = [1.0 + 2.0 * r] * m
    upper = [-r] * m
    upper[m - 1] = 0.0
    for _ in range(n_steps):
        u = _solve_tridiagonal(lower, diag, upper, u)
    return z_grid, [0.0] + u + [0.0]


def selftest(verbose: bool = True) -> bool:
    """Run verification checks with explicit tolerances and assert all pass."""
    results: List[Tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        if verbose:
            status = "PASS" if ok else "FAIL"
            print(f"{status}: {name} ({detail})")

    # 1. U(Tv) vs sqrt(4 Tv / pi) for Tv < 0.05 within 1e-3
    early_tvs = [0.001, 0.005, 0.01, 0.02, 0.04, 0.049]
    max_early_err = max(
        abs(terzaghi_degree_of_consolidation(tv) - terzaghi_early_time_U(tv))
        for tv in early_tvs
    )
    record(
        "U_early_time_asymptotic",
        max_early_err < 1e-3,
        f"max_err={max_early_err:.3e}, tol=1e-3",
    )

    # 2. U(Tv) -> 1 at large Tv:
    # Note: mathematically 1 - U(3.0) = (8/pi^2)*exp(-3*pi^2/4) ~= 4.9437e-4,
    # while 1 - U(4.0) ~= 4.1925e-5 < 1e-4.
    u_tv3 = terzaghi_degree_of_consolidation(3.0)
    u_tv3_asymp = 1.0 - (8.0 / (math.pi * math.pi)) * math.exp(
        -3.0 * 0.25 * math.pi * math.pi
    )
    err_tv3_asymp = abs(u_tv3 - u_tv3_asymp)
    err_tv3_one = abs(u_tv3 - 1.0)
    u_tv4 = terzaghi_degree_of_consolidation(4.0)
    err_tv4_one = abs(u_tv4 - 1.0)
    record(
        "U_large_Tv_convergence",
        err_tv3_one < 5e-4 and err_tv3_asymp < 1e-12 and err_tv4_one < 1e-4,
        (
            f"1-U(3)={err_tv3_one:.3e} (tol=5e-4, exact_1term_err={err_tv3_asymp:.2e}), "
            f"1-U(4)={err_tv4_one:.3e} (tol=1e-4)"
        ),
    )

    # 3. U(0.197) ~= 0.5 within 1e-3
    u_50 = terzaghi_degree_of_consolidation(0.197)
    err_u50 = abs(u_50 - 0.5)
    record(
        "U_at_Tv_0p197_half",
        err_u50 < 1e-3,
        f"U(0.197)={u_50:.6f}, err={err_u50:.3e}, tol=1e-3",
    )

    # 4. Series at Tv = 1e-4 interior equals 1 within 1e-6
    interior_z = [0.2, 0.5, 0.8, 1.0]
    max_init_err = max(
        abs(terzaghi_pore_pressure_ratio(z, 1e-4, H_d=1.0) - 1.0)
        for z in interior_z
    )
    record(
        "series_Tv_1e-4_interior_unity",
        max_init_err < 1e-6,
        f"max_err={max_init_err:.3e}, tol=1e-6",
    )

    # 5. Series vs pure-Python implicit finite-difference solver within 2e-3
    tv_fd = 0.2
    z_single, u_fd_single = solve_terzaghi_implicit_fd(
        tv_fd, n_cells=100, n_steps=500, double_drained=False
    )
    max_fd_err_single = max(
        abs(
            u_num
            - terzaghi_pore_pressure_ratio(
                z_val, tv_fd, H_d=1.0, double_drained=False
            )
        )
        for z_val, u_num in zip(z_single, u_fd_single)
    )
    z_double, u_fd_double = solve_terzaghi_implicit_fd(
        tv_fd, n_cells=100, n_steps=500, double_drained=True
    )
    max_fd_err_double = max(
        abs(
            u_num
            - terzaghi_pore_pressure_ratio(
                z_val, tv_fd, H_d=1.0, double_drained=True
            )
        )
        for z_val, u_num in zip(z_double, u_fd_double)
    )
    max_fd_err = max(max_fd_err_single, max_fd_err_double)
    record(
        "series_vs_implicit_fd",
        max_fd_err < 2e-3,
        (
            f"single_err={max_fd_err_single:.3e}, "
            f"double_err={max_fd_err_double:.3e}, tol=2e-3"
        ),
    )

    # 6. Semi-infinite diffusion matches early-time Terzaghi near drained boundary
    max_semi_err = max(
        abs(
            semi_infinite_pressure(z_val, t=1e-4, c=1.0, p0=1.0)
            - terzaghi_pore_pressure_ratio(z_val, Tv=1e-4, H_d=1.0)
        )
        for z_val in (0.01, 0.02, 0.05)
    )
    record(
        "semi_infinite_vs_early_terzaghi",
        max_semi_err < 1e-6,
        f"max_err={max_semi_err:.3e}, tol=1e-6",
    )

    # 7. Biot c_v reduces to soil-mechanics c_v in incompressible limit
    kappa = 1e-13
    mu_f = 1e-3
    gamma_w = 9810.0
    k_hyd = kappa * gamma_w / mu_f
    M_oed = 1e7
    m_v = 1.0 / M_oed
    cv_soil = consolidation_coeff_soil(k_hyd, gamma_w, m_v)
    cv_biot = consolidation_coeff_biot(kappa, mu_f, alpha=1.0, M_constrained=M_oed, S_eps=0.0)
    rel_cv_err = abs(cv_biot - cv_soil) / cv_soil
    record(
        "biot_reduces_to_soil_cv",
        rel_cv_err < 1e-12,
        f"cv_soil={cv_soil:.6e}, cv_biot={cv_biot:.6e}, rel_err={rel_cv_err:.2e}",
    )

    failed = [name for name, ok, _ in results if not ok]
    assert not failed, f"Selftest failed checks: {', '.join(failed)}"
    return True


def _parse_float_list(raw: str) -> List[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def build_table(args: argparse.Namespace) -> Dict[str, Any]:
    """Build JSON-serializable reference table for the requested case."""
    out: Dict[str, Any] = {"case": args.case}

    if args.case in ("terzaghi", "all"):
        H_d = drainage_length(args.H, double_drained=args.double_drained)
        s_final = terzaghi_final_settlement(args.H, args.mv, args.load)
        tv_list = _parse_float_list(args.tv)
        z_fracs = _parse_float_list(args.z_frac)
        rows = []
        for tv in tv_list:
            t_val = tv * H_d * H_d / args.cv
            U_val = terzaghi_degree_of_consolidation(tv)
            profile = [
                {
                    "z": zf * args.H,
                    "z_over_H": zf,
                    "u_over_u0": terzaghi_pore_pressure_ratio(
                        zf * args.H,
                        tv,
                        H_d,
                        double_drained=args.double_drained,
                    ),
                }
                for zf in z_fracs
            ]
            rows.append(
                {
                    "Tv": tv,
                    "t": t_val,
                    "U": U_val,
                    "settlement": U_val * s_final,
                    "profile": profile,
                }
            )
        out["terzaghi"] = {
            "H": args.H,
            "H_d": H_d,
            "double_drained": args.double_drained,
            "c_v": args.cv,
            "m_v": args.mv,
            "load": args.load,
            "s_final": s_final,
            "rows": rows,
        }

    if args.case in ("semi_infinite", "all"):
        t_list = _parse_float_list(args.t)
        z_list = _parse_float_list(args.z)
        rows = []
        for t_val in t_list:
            rows.append(
                {
                    "t": t_val,
                    "profile": [
                        {
                            "z": z_val,
                            "p": semi_infinite_pressure(
                                z_val, t_val, args.cv, p0=args.p0
                            ),
                        }
                        for z_val in z_list
                    ],
                }
            )
        out["semi_infinite"] = {
            "c": args.cv,
            "p0": args.p0,
            "rows": rows,
        }

    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analytic reference solutions for 1D poroelastic consolidation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "selftest",
        help="Run verification checks, print PASS/FAIL lines, exit nonzero on failure.",
    )

    table_p = subparsers.add_parser(
        "table",
        help="Print JSON table of analytic reference values.",
    )
    table_p.add_argument(
        "--case",
        choices=["terzaghi", "semi_infinite", "all"],
        default="terzaghi",
        help="Reference problem to tabulate (default: terzaghi).",
    )
    table_p.add_argument(
        "--tv",
        default="0.001,0.01,0.05,0.1,0.197,0.5,1.0,2.0,3.0",
        help="Comma-separated Terzaghi time factors Tv.",
    )
    table_p.add_argument(
        "--z-frac",
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated depth fractions z/H for Terzaghi profiles.",
    )
    table_p.add_argument(
        "--double-drained",
        action="store_true",
        help="Use double-drained layer (H_d = H/2) instead of top-drained only.",
    )
    table_p.add_argument("--H", type=float, default=1.0, help="Layer thickness H [m].")
    table_p.add_argument(
        "--cv", type=float, default=1.0, help="Consolidation diffusivity c_v [m^2/s]."
    )
    table_p.add_argument(
        "--mv", type=float, default=1e-6, help="Volume compressibility m_v [1/Pa]."
    )
    table_p.add_argument(
        "--load", type=float, default=1e5, help="Applied vertical load [Pa]."
    )
    table_p.add_argument(
        "--p0", type=float, default=1.0, help="Initial pressure p0 for semi-infinite case."
    )
    table_p.add_argument(
        "--t", default="0.01,0.1,1.0", help="Comma-separated times t for semi-infinite case."
    )
    table_p.add_argument(
        "--z", default="0.0,0.1,0.25,0.5,1.0", help="Comma-separated depths z for semi-infinite case."
    )
    table_p.add_argument(
        "--indent", type=int, default=2, help="JSON indentation level (default: 2)."
    )

    args = parser.parse_args(argv)

    if args.command == "selftest":
        try:
            selftest(verbose=True)
        except AssertionError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "table":
        data = build_table(args)
        print(json.dumps(data, indent=args.indent))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
