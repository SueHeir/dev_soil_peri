#!/usr/bin/env python3
"""Independent one-point lattice quadrature of the LPS geometric response.

This module is a *second, independent implementation* of the two geometric
integrals the ordinary state-based (linear peridynamic solid) model of
Silling, Epton, Weckner, Xu & Askari, J. Elasticity 88 (2007) 151-184, builds
its energy from:

    m     = integral_H  omega(|xi|) |xi|^2  dV
    theta = (3/m) integral_H omega(|xi|) |xi| e  dV
    dev   = (1/m) integral_H omega(|xi|) (e - theta |xi| / 3)^2  dV

evaluated on a uniform cubic lattice with the one-point rule and the linear
partial-volume weight, for a *family-complete* (interior) point.  It is written
from the definitions in plain Python and never calls into the Rust crate, so
agreement between the two is evidence and not a tautology.

The small-strain bond extension of a homogeneous strain eps is

    e = xi^T eps xi / |xi|

which is what the solver's `probe_reference_family` also uses for its surface
probes, and what the affine deformation in `main.rs` produces to O(eps^2).

The continuum limits this converges to, for reference:

    theta -> tr(eps)
    dev   -> (1/15) * (deviatoric engineering shear)^2 for a pure shear, and in
             general  dev -> (2/15) * eps^d : eps^d  * ... see `continuum_dev`.
"""
import math

PLANES = ((0, 1), (1, 2), (2, 0))


def omega(r, delta, kind="inverse_length"):
    if kind == "constant":
        return 1.0
    if kind == "inverse_length":
        return 1.0 / r
    if kind == "linear_decay":
        return max(0.0, 1.0 - r / delta)
    raise ValueError(kind)


def partial_volume_fraction(r, delta, dx, scheme="linear"):
    if scheme == "none":
        return 1.0 if r <= delta else 0.0
    if scheme == "linear":
        if r <= delta - 0.5 * dx:
            return 1.0
        if r < delta + 0.5 * dx:
            return (delta + 0.5 * dx - r) / dx
        return 0.0
    raise ValueError(scheme)


def interior_family(m_ratio, dx=1.0, scheme="linear"):
    """Reference bonds of a family-complete point on a cubic lattice."""
    delta = m_ratio * dx
    n = int(math.ceil(m_ratio)) + 2
    bonds = []
    for ix in range(-n, n + 1):
        for iy in range(-n, n + 1):
            for iz in range(-n, n + 1):
                if ix == iy == iz == 0:
                    continue
                p = (ix * dx, iy * dx, iz * dx)
                r = math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2)
                frac = partial_volume_fraction(r, delta, dx, scheme)
                if frac <= 0.0:
                    continue
                bonds.append((p, r, frac * dx ** 3))
    return bonds, delta


def weighted_volume(bonds, delta, kind="inverse_length"):
    return sum(omega(r, delta, kind) * r * r * vol for _, r, vol in bonds)


def response(strain, m_ratio, dx=1.0, kind="inverse_length", scheme="linear",
             weighted_volume_mode="discrete"):
    """(theta, dev) of an interior point under homogeneous `strain` (3x3)."""
    bonds, delta = interior_family(m_ratio, dx, scheme)
    md = weighted_volume(bonds, delta, kind)
    if weighted_volume_mode == "discrete":
        m_used = md
    elif weighted_volume_mode == "analytic":
        m_used = analytic_weighted_volume(delta, kind)
    else:
        raise ValueError(weighted_volume_mode)

    def ext(p, r):
        # e = xi^T eps xi / |xi|
        s = 0.0
        for a in range(3):
            for b in range(3):
                s += strain[a][b] * p[a] * p[b]
        return s / r

    acc = sum(omega(r, delta, kind) * r * ext(p, r) * vol for p, r, vol in bonds)
    theta = 3.0 * acc / m_used
    dev = 0.0
    for p, r, vol in bonds:
        ed = ext(p, r) - theta * r / 3.0
        dev += omega(r, delta, kind) * ed * ed * vol
    return theta, dev / m_used


def analytic_weighted_volume(delta, kind="inverse_length"):
    if kind == "constant":
        return 4.0 * math.pi * delta ** 5 / 5.0
    if kind == "inverse_length":
        return math.pi * delta ** 4
    if kind == "linear_decay":
        return 2.0 * math.pi * delta ** 5 / 15.0
    raise ValueError(kind)


def response_exact(strain, m_ratio, dx=1.0, kind="inverse_length",
                   scheme="linear", weighted_volume_mode="discrete"):
    """(theta, dev) under the *exact finite* affine deformation y = (I+eps) x.

    `response` above uses the small-strain extension e = xi^T eps xi / |xi|,
    which is the textbook linearisation.  The solver does not: it moves every
    point to x + eps x and then measures e = |y_j - y_i| - |xi|, so it carries
    the O(eps^2) geometric nonlinearity of the exact bond extension.  For a
    hydrostatic strain the two agree identically (y = (1+eps)|xi| exactly), but
    for shear and uniaxial strain they differ by a relative O(eps/2), which at
    eps = 1e-6 is 5e-7 -- far above f64 roundoff and therefore something a tight
    comparison must account for rather than absorb.

    This function reproduces what the solver computes, so the two can be
    compared at the floating-point floor.
    """
    bonds, delta = interior_family(m_ratio, dx, scheme)
    md = weighted_volume(bonds, delta, kind)
    m_used = (md if weighted_volume_mode == "discrete"
              else analytic_weighted_volume(delta, kind))

    def ext(p, r):
        y = [p[a] + sum(strain[a][b] * p[b] for b in range(3))
             for a in range(3)]
        return math.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2) - r

    acc = sum(omega(r, delta, kind) * r * ext(p, r) * vol for p, r, vol in bonds)
    theta = 3.0 * acc / m_used
    dev = 0.0
    for p, r, vol in bonds:
        ed = ext(p, r) - theta * r / 3.0
        dev += omega(r, delta, kind) * ed * ed * vol
    return theta, dev / m_used


def continuum_dev(strain):
    """Continuum limit of `dev`, i.e. (2/15) eps^d : eps^d.

    In the continuum the LPS deviatoric term is
        (1/m) int omega (e^d)^2 dV  ->  (2/15) eps^d : eps^d
    where eps^d is the deviatoric part of the strain, which is exactly what
    makes  W_dev = (15 mu / 2) * dev = mu eps^d : eps^d  the classical
    deviatoric strain-energy density.
    """
    tr = strain[0][0] + strain[1][1] + strain[2][2]
    dd = 0.0
    for a in range(3):
        for b in range(3):
            d = strain[a][b] - (tr / 3.0 if a == b else 0.0)
            dd += d * d
    return (2.0 / 15.0) * dd


def classical_energy(strain, k, mu):
    """W = (1/2) K (tr eps)^2 + mu eps^d : eps^d."""
    tr = strain[0][0] + strain[1][1] + strain[2][2]
    dd = 0.0
    for a in range(3):
        for b in range(3):
            d = strain[a][b] - (tr / 3.0 if a == b else 0.0)
            dd += d * d
    return 0.5 * k * tr * tr + mu * dd


if __name__ == "__main__":
    e = 1.0e-6
    cases = {
        "hydrostatic": [[e, 0, 0], [0, e, 0], [0, 0, e]],
        "shear_xy": [[0, e, 0], [e, 0, 0], [0, 0, 0]],
        "uniaxial_x": [[e, 0, 0], [0, 0, 0], [0, 0, 0]],
    }
    for m in (2.0, 3.0, 4.0, 5.0):
        print(f"--- m = delta/dx = {m}")
        for name, s in cases.items():
            th, dv = response(s, m)
            cdv = continuum_dev(s)
            ratio = dv / cdv if cdv > 0 else float("nan")
            print(f"  {name:12s} theta={th:.12e} dev={dv:.12e} dev/continuum={ratio:.9f}")
