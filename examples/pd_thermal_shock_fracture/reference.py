#!/usr/bin/env python3
"""Independent analytical thermoelastic and fracture-mechanics reference for
coupled transient thermal-shock fracture of an edge-cracked plane-strain slab.

Problem statement
-----------------
A 3-D linear-elastic brittle slab occupies x in [0, W], periodic in y (period H)
and z (plane strain: eps_zz = 0), initially stress-free at uniform temperature
T_0. At t = 0:
  - The face x = 0 is quenched to T_s = T_0 - dT (dT > 0) and is traction-free.
  - The face x = W is thermally insulated (dT/dx = 0) and traction-free.
  - A straight surface edge flaw of depth a_0 lies on y = H / 2, x in [0, a_0].

Analytical components
---------------------
1. 1-D transient heat conduction in a finite insulated slab (Carslaw & Jaeger
   1959, Sec. 3.4):
       Theta(x, t) = (T_0 - T(x, t)) / dT
                   = 1 - (4/pi) sum_{n=0}^inf (1/(2n+1))
                       sin((2n+1) pi x / (2W)) exp(-((2n+1) pi)^2 kappa t / (4 W^2))
2. Exact uncracked plane-strain, periodic-y thermoelastic stress:
       sigma_yy^(0)(x, t) = (E * alpha / (1 - nu)) * (T_0 - T(x, t))
   (with sigma_xx = 0, eps_yy = eps_zz = 0).
3. Transient Mode-I stress intensity factor K_I(a, t) via Bueckner weight-function
   superposition (Bueckner 1970; Hartranft & Sih 1973; Tada, Paris & Irwin 2000,
   Sec. 8.1) with Bowie (1973) / Tada, Paris & Irwin (2000, Sec. 15.1) periodic
   edge-crack array shielding factor F_per(a / H):
       K_I(a, t) = [F_per(a/H) / F_hs] * int_0^a m_hs(x; a) sigma_yy^(0)(x, t) dx
   where F_hs = 1.1215 is the single edge crack half-space geometry factor.
4. Critical thermal shock dT_c (K_I(a_0, inf) = K_Ic) and transient crack-onset
   time t_onset*(dT) solving K_I(a_0, t_onset*) = K_Ic = sqrt(E' G_0), where
   E' = E / (1 - nu^2).

Primary citations
-----------------
- Carslaw, H. S. & Jaeger, J. C. (1959), Conduction of Heat in Solids, 2nd ed.,
  Oxford University Press, Sec. 3.4.
- Bueckner, H. F. (1970), Z. Angew. Math. Mech. 50, 529-546.
- Bowie, O. L. (1973), in Mechanics of Fracture Vol. 1 (ed. G. C. Sih), Noordhoff.
- Bahr, H.-A., Fischer, G. & Weiss, H.-J. (1986), J. Mater. Sci. 21, 2716-2720.
- Tada, H., Paris, P. C. & Irwin, G. R. (2000), The Stress Analysis of Cracks
  Handbook, 3rd ed., ASME Press, Sec. 8.1 & Sec. 15.1.
"""

import math
from typing import Optional


F_HALFSPACE = 1.1215


def bulk_modulus(youngs: float, nu: float) -> float:
    return youngs / (3.0 * (1.0 - 2.0 * nu))


def shear_modulus(youngs: float, nu: float) -> float:
    return youngs / (2.0 * (1.0 + nu))


def plane_strain_modulus(youngs: float, nu: float) -> float:
    return youngs / (1.0 - nu * nu)


def longitudinal_wave_speed(youngs: float, nu: float, rho: float) -> float:
    return math.sqrt(
        youngs * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))
    )


def rayleigh_wave_speed(youngs: float, nu: float, rho: float) -> float:
    cs = math.sqrt(shear_modulus(youngs, nu) / rho)
    return cs * (0.862 + 1.14 * nu) / (1.0 + nu)


def fracture_toughness(youngs: float, nu: float, g0: float) -> float:
    """Plane-strain Mode-I fracture toughness K_Ic = sqrt(E' * G_0) [Pa*m^(1/2)]."""
    return math.sqrt(plane_strain_modulus(youngs, nu) * g0)


def lps_critical_stretch(g0: float, youngs: float, nu: float, delta: float) -> float:
    """3-D LPS critical stretch for inverse-length influence: G_0 = (9/5) K delta s_0^2."""
    k = bulk_modulus(youngs, nu)
    return math.sqrt(5.0 * g0 / (9.0 * k * delta))


def theta_slab_cj(x: float, t: float, width: float, kappa: float, nterms: int = 250) -> float:
    """Dimensionless cooling Theta(x, t) = (T_0 - T(x, t)) / dT in [0, 1].

    Carslaw & Jaeger (1959, Sec. 3.4) slab x in [0, W] with T(0, t) = T_s and
    dT/dx(W, t) = 0.
    """
    if x <= 0.0:
        return 1.0
    if t <= 0.0:
        return 0.0
    if x > width:
        x = width
    s = 0.0
    inv_4w2 = 1.0 / (4.0 * width * width)
    for n in range(nterms):
        k = 2 * n + 1
        arg = (k * math.pi) ** 2 * kappa * t * inv_4w2
        if arg > 60.0:
            break
        s += (1.0 / k) * math.sin(k * math.pi * x / (2.0 * width)) * math.exp(-arg)
    val = 1.0 - (4.0 / math.pi) * s
    return max(0.0, min(1.0, val))


def temperature_slab_cj(
    x: float, t: float, width: float, kappa: float, t0: float, dt_quench: float
) -> float:
    """Exact transient temperature T(x, t) [K] for a quenched insulated slab."""
    return t0 - dt_quench * theta_slab_cj(x, t, width, kappa)


def uncracked_stress_yy(
    x: float,
    t: float,
    width: float,
    kappa: float,
    youngs: float,
    nu: float,
    alpha: float,
    dt_quench: float,
) -> float:
    """Exact uncracked plane-strain, periodic-y tensile stress sigma_yy^(0)(x, t) [Pa]."""
    sigma_th = youngs * alpha * dt_quench / (1.0 - nu)
    return sigma_th * theta_slab_cj(x, t, width, kappa)


def periodic_edge_crack_factor(a_over_h: float) -> float:
    """Geometry factor F_per(a / H) = K_I / (sigma_0 * sqrt(pi * a)) for a
    periodic array of parallel edge cracks of depth a and spacing H in a
    half-space under uniform tension sigma_0 (Bowie 1973; Benthem & Koiter;
    Tada, Paris & Irwin 2000, Sec. 15.1).

    Exact limits:
      s -> 0:   F_per(s) -> 1.1215  (single edge crack in half-space)
      s -> inf: F_per(s) -> 1 / sqrt(2 * pi * s)  (K_I -> sigma_0 * sqrt(H / 2))
    """
    if a_over_h <= 0.0:
        return F_HALFSPACE
    s = a_over_h
    g_per = math.sqrt(math.tanh(2.0 * math.pi * (F_HALFSPACE * F_HALFSPACE) * s))
    return g_per / math.sqrt(2.0 * math.pi * s)


def stress_intensity_factor(
    a: float,
    t: float,
    width: float,
    height: float,
    kappa: float,
    youngs: float,
    nu: float,
    alpha: float,
    dt_quench: float,
    n_quad: int = 400,
    include_periodic_shielding: bool = True,
) -> float:
    """Transient Mode-I stress intensity factor K_I(a, t) [Pa*m^(1/2)].

    When `include_periodic_shielding` is True and `height > 0`, evaluates the
    periodic edge-crack strip weight function (Tada, Paris & Irwin 2000, Sec.
    4.10 & Sec. 15.1; Bahr, Fischer & Weiss 1986):
        m_strip(c; H) = 2 * sqrt(2 / H) * exp(-2*pi*c/H) / sqrt(1 - exp(-4*pi*c/H))
    where c = a - x, normalized by the Bowie / Benthem-Koiter free-edge factor
    g_per(a/H) / ((2/pi) * arccos(exp(-2*pi*a/H))) so it reproduces BOTH:
      (1) the exact Irwin-Bueckner sqrt(2 / (pi * c)) tip singularity,
      (2) exponential periodic-array shielding exp(-2*pi*c/H) of remote crack faces,
      (3) exact uniform-stress limits 1.1215*sigma*sqrt(pi*a) (a << H) and
          sigma*sqrt(H/2) (a >> H).

    When `include_periodic_shielding` is False, evaluates the single-edge-crack
    half-space weight function (Tada, Paris & Irwin 2000, Sec. 8.1).
    """
    if a <= 0.0 or t <= 0.0 or dt_quench <= 0.0:
        return 0.0
    sigma_th = youngs * alpha * dt_quench / (1.0 - nu)
    if include_periodic_shielding and height > 0.0:
        s = a / height
        u_min = math.exp(-2.0 * math.pi * s)
        th_max = math.acos(u_min)
        g_per = math.sqrt(math.tanh(2.0 * math.pi * (F_HALFSPACE * F_HALFSPACE) * s))
        edge_norm = g_per / ((2.0 / math.pi) * th_max)
        dth = th_max / n_quad
        acc = 0.0
        for i in range(n_quad):
            th = (i + 0.5) * dth
            u = math.cos(th)
            c = -(height / (2.0 * math.pi)) * math.log(u)
            x = a - c
            acc += theta_slab_cj(x, t, width, kappa) * dth
        return edge_norm * sigma_th * (math.sqrt(2.0 * height) / math.pi) * acc

    dphi = (0.5 * math.pi) / n_quad
    acc = 0.0
    for i in range(n_quad):
        phi = (i + 0.5) * dphi
        xi = math.cos(phi)
        x = a * xi
        xi2 = xi * xi
        f = (1.0 - xi2) * (
            0.2945
            - 0.3912 * xi2
            + 0.7685 * xi2 * xi2
            - 0.9942 * xi2 * xi2 * xi2
            + 0.5094 * xi2 * xi2 * xi2 * xi2
        )
        theta = theta_slab_cj(x, t, width, kappa)
        acc += (1.0 + f) * theta
    return sigma_th * (2.0 * math.sqrt(a / math.pi)) * acc * dphi


def critical_quench_dt(
    a0: float,
    height: float,
    youngs: float,
    nu: float,
    alpha: float,
    g0: float,
    include_periodic_shielding: bool = True,
) -> float:
    """Minimum quench temperature drop dT_c [K] for crack initiation at t -> inf."""
    kic = fracture_toughness(youngs, nu, g0)
    f_geom = (
        periodic_edge_crack_factor(a0 / height)
        if (include_periodic_shielding and height > 0.0)
        else F_HALFSPACE
    )
    sigma_per_k = youngs * alpha / (1.0 - nu)
    return kic / (f_geom * sigma_per_k * math.sqrt(math.pi * a0))


def onset_time(
    a0: float,
    width: float,
    height: float,
    kappa: float,
    youngs: float,
    nu: float,
    alpha: float,
    g0: float,
    dt_quench: float,
    include_periodic_shielding: bool = True,
) -> Optional[float]:
    """Analytical crack-onset time t_onset* [s] where K_I(a0, t) = K_Ic.

    Returns None if dt_quench <= critical_quench_dt (sub-critical).
    """
    dt_c = critical_quench_dt(
        a0, height, youngs, nu, alpha, g0, include_periodic_shielding
    )
    if dt_quench <= dt_c:
        return None
    kic = fracture_toughness(youngs, nu, g0)

    def ki(t: float) -> float:
        return stress_intensity_factor(
            a0,
            t,
            width,
            height,
            kappa,
            youngs,
            nu,
            alpha,
            dt_quench,
            include_periodic_shielding=include_periodic_shielding,
        )

    t_lo = 0.0
    t_hi = a0 * a0 / kappa
    while ki(t_hi) < kic:
        t_hi *= 2.0
        if t_hi > 1e6 * a0 * a0 / kappa:
            return None

    for _ in range(80):
        t_mid = 0.5 * (t_lo + t_hi)
        if ki(t_mid) < kic:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return 0.5 * (t_lo + t_hi)


if __name__ == "__main__":
    W = 0.036
    H = 0.036
    A0 = 0.012
    KAPPA = 3.00
    E = 72.0e9
    NU = 0.22
    ALPHA = 9.0e-6
    G0 = 135.0
    kic = fracture_toughness(E, NU, G0)
    dt_c_per = critical_quench_dt(A0, H, E, NU, ALPHA, G0, True)
    dt_c_hs = critical_quench_dt(A0, H, E, NU, ALPHA, G0, False)
    print(f"K_Ic = {kic/1e6:.4f} MPa*sqrt(m)")
    print(f"dT_c (periodic H={H*1e3:.0f} mm) = {dt_c_per:.2f} K  (half-space = {dt_c_hs:.2f} K)")
    for dT in [20.0, 62.0, 72.0]:
        t_on = onset_time(A0, W, H, KAPPA, E, NU, ALPHA, G0, dT, True)
        if t_on is None:
            print(f"dT = {dT:5.1f} K: SUB-CRITICAL (no initiation)")
        else:
            tau = KAPPA * t_on / (A0 * A0)
            print(f"dT = {dT:5.1f} K: t_onset* = {t_on*1e6:6.2f} us  (Fo_a = {tau:.4f})")
