#!/usr/bin/env python3
"""Independent analytical reference and crack-network analyzer for
1:1 Al2O3 ceramic water-quench thermal-shock fracture (pure Python stdlib).

Primary citations:
- Shao, Y., Zhang, Y., Xu, X., Zhou, Z., Li, W. & Liu, B. (2011),
  "Effect of Crack Pattern on the Residual Strength of Ceramics After Quenching",
  J. Am. Ceram. Soc. 94(9), 2804-2807, doi:10.1111/j.1551-2916.2011.04728.x.
- Jiang, C. P., Wu, X. F., Li, J., Song, F., Shao, Y. F., Xu, X. H. & Yan, P. (2012),
  "A study of the mechanism of formation and numerical simulations of crack
  patterns in ceramics subjected to thermal shock",
  Acta Mater. 60(11), 4540-4550, doi:10.1016/j.actamat.2012.05.020.
- Bahr, H.-A., Weiss, H.-J., Bahr, U., Hofmann, M., Fischer, G., Lampenscherf, S.
  & Balke, H. (2010), "Scaling behavior of thermal shock crack patterns and
  tunneling cracks driven by cooling or drying",
  J. Mech. Phys. Solids 58(9), 1411-1429, doi:10.1016/j.jmps.2010.05.005.
- Bourdin, B., Marigo, J.-J., Maurini, C. & Sicsic, P. (2014),
  "Morphogenesis and propagation of complex cracks induced by thermal shocks",
  Phys. Rev. Lett. 112, 014301 (arXiv:1310.0501),
  doi:10.1103/PhysRevLett.112.014301.
- Carslaw, H. S. & Jaeger, J. C. (1959), Conduction of Heat in Solids, 2nd ed.,
  Oxford University Press, Sec. 3.10 (convective slab).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


# Dense Al2O3 ceramic properties (Shao et al. 2011 JACS / Bourdin et al. 2014 PRL;
# thermal transport & convective quenching per Jiang et al. 2012 Acta Mater.).
ALUMINA = {
    "E": 340.0e9,          # Young's modulus [Pa] (Shao 2011 / Bourdin 2014)
    "nu": 0.22,            # Poisson's ratio [-]
    "rho": 3980.0,         # Density [kg/m^3] (Jiang 2012)
    "alpha": 8.0e-6,       # Linear thermal expansion [1/K] (Shao 2011 / Bourdin 2014)
    "G_c": 42.47,          # Critical fracture energy [J/m^2] (Shao 2011 / Bourdin 2014)
    "sigma_c": 342.2e6,    # Tensile strength [Pa] (Shao 2011 / Bourdin 2014)
    "k_phys": 31.0,        # Thermal conductivity [W/(m*K)] (Jiang 2012)
    "c_p": 880.0,          # Specific heat [J/(kg*K)] (Jiang 2012)
    "h_phys": 5.0e4,       # Water-quench convective HTC [W/(m^2*K)] (Jiang 2012)
    "H": 4.9e-3,           # Half-height of 9.8 mm slab [m] (Shao 2011 / Jiang 2012)
    "T_bath": 293.15,      # Water bath temperature 20 C [K]
}


def bulk_modulus(E: float, nu: float) -> float:
    return E / (3.0 * (1.0 - 2.0 * nu))


def lps_critical_stretch(G_c: float, K: float, delta: float) -> float:
    """3-D LPS inverse-length critical stretch s0 = sqrt(5 G_c / (9 K delta))."""
    return math.sqrt(5.0 * G_c / (9.0 * K * delta))


def griffith_length(G_c: float, E: float, alpha: float, dT: float) -> float:
    """Characteristic Griffith thermal-shock length l_0 = G_c / (E * alpha^2 * dT^2)."""
    return G_c / (E * (alpha * dT) ** 2)


def robin_eigenvalues(bi: float, n_roots: int = 80) -> List[float]:
    """First `n_roots` positive roots of lambda * tan(lambda) = Bi via bisection."""
    roots: List[float] = []
    for m in range(n_roots):
        lo = m * math.pi + 1e-12
        hi = (m + 0.5) * math.pi - 1e-12
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mid * math.tan(mid) - bi < 0.0:
                lo = mid
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))
    return roots


def carslaw_jaeger_robin_slab(
    ys: Sequence[float],
    t: float,
    H: float,
    T0: float,
    T_bath: float,
    kappa: float,
    h: float,
    k: float,
    n_roots: int = 80,
) -> Tuple[List[float], float]:
    """Exact Carslaw & Jaeger (1959) Sec. 3.10 transient 1-D convective slab.

    Convective cooling at y = 0: k * dT/dy(0, t) = h * (T(0, t) - T_bath).
    Insulated symmetry plane at y = H: dT/dy(H, t) = 0.
    Returns (T(y, t) list, T_mean(t)).
    """
    bi = h * H / k
    fo = kappa * t / (H * H)
    if fo <= 0.0:
        return [float(T0) for _ in ys], float(T0)
    roots = robin_eigenvalues(bi, n_roots=n_roots)
    modes = []
    theta_mean = 0.0
    for lam in roots:
        c_n = 2.0 * math.sin(lam) / (lam + math.sin(lam) * math.cos(lam))
        decay = math.exp(-(lam * lam) * fo)
        w = c_n * decay
        modes.append((lam, w))
        theta_mean += w * math.sin(lam) / lam

    dT = T0 - T_bath
    temps = []
    for y in ys:
        eta = 1.0 - y / H
        theta = sum(w * math.cos(lam * eta) for lam, w in modes)
        temps.append(T_bath + dT * theta)
    return temps, T_bath + dT * theta_mean


# Experimental water-quench data for dense Al2O3 plates (1 mm x 9.8-10 mm x
# 50 mm, both long narrow faces quenched into 20 C water). Keys are dT in K.
#
# Shao, Y. et al. (2011) J. Am. Ceram. Soc. 94(9) 2804-2807, Table I
# ("Long Crack Depth and Density of Ceramic Sheet Quenched in Water at
# Different dT"): mean a/H and s.d. of cracks with a/H > 0.3, H = 9.8 mm.
# Read from the published PDF (IMECH institutional repository copy).
EXPERIMENT_PLATE_WIDTH_MM = 9.8
EXPERIMENT_SHAO2011_LONG_CRACK = {
    250: (0.326, 0.019),
    280: (0.334, 0.028),
    300: (0.342, 0.026),
    330: (0.351, 0.022),
    380: (0.366, 0.029),
    580: (0.373, 0.021),
}
# Jiang, C.P. et al. (2012) Acta Mater. 60(11) 4540-4550 experiments, as
# tabulated ("test" columns) by co-authors Li, J., Song, F. & Jiang, C.P.
# (2013) "Cracking simulation of ceramic materials under thermal shock by a
# non-local fracture model", ICF13, Beijing, Tables 2 and 3: mean surface
# crack spacing s/L2 and mean longest-crack length p/L2, L2 = 5 mm semi-width,
# T0 = 300/400/500/600 C into 20 C water (dT = 280/380/480/580 K). The
# primary Jiang (2012) paper itself was not accessible (paywalled); these are
# its numbers as quoted by its own authors.
_JIANG_L2_MM = 5.0
EXPERIMENT_JIANG2012_SPACING_MM = {
    280: 0.32 * _JIANG_L2_MM,
    380: 0.16 * _JIANG_L2_MM,
    480: 0.142 * _JIANG_L2_MM,
    580: 0.12 * _JIANG_L2_MM,
}
EXPERIMENT_JIANG2012_LONGEST_MM = {
    280: 0.72 * _JIANG_L2_MM,
    380: 0.72 * _JIANG_L2_MM,
    480: 0.78 * _JIANG_L2_MM,
    580: 0.80 * _JIANG_L2_MM,
}


def uncracked_slab_stress_xx(
    ys: Sequence[float],
    t: float,
    H: float,
    T0: float,
    T_bath: float,
    kappa: float,
    h: float,
    k: float,
    E: float,
    nu: float,
    alpha: float,
) -> Tuple[List[float], List[float]]:
    """Exact uncracked traction-free plane-strain thermoelastic stress:
    sigma_xx(y, t) = E * alpha / (1 - nu) * (T_mean(t) - T(y, t)).
    """
    temps, t_mean = carslaw_jaeger_robin_slab(ys, t, H, T0, T_bath, kappa, h, k)
    pref = E * alpha / (1.0 - nu)
    stresses = [pref * (t_mean - t_val) for t_val in temps]
    return temps, stresses


def bahr_scaling_spacing(a: float, coeff: float = 1.5) -> float:
    """Self-similar period-doubling scaling law d(a) ~ coeff * a
    (Bahr et al. 2010 JMPS; Bourdin et al. 2014 PRL Fig. 1c)."""
    return coeff * a


@dataclass
class CrackNetworkStats:
    n_surface_cracks: int
    n_deep_cracks: int
    mean_surface_spacing_mm: float
    deep_spacing_mm: float
    coarsening_ratio: float
    max_depth_mm: float
    mean_depth_mm: float
    depths_mm: List[float]
    profile_a_mm: List[float]
    profile_n_cracks: List[int]
    profile_spacing_mm: List[float]
    eff_length_mm: float


def load_field_csv(path: Path) -> Tuple[List[float], List[float], List[float], List[float]]:
    xs, ys, ts, ds = [], [], [], []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            ts.append(float(row["temperature"]))
            ds.append(float(row["damage"]))
    return xs, ys, ts, ds


def analyze_crack_network(
    field_csv: Path,
    slab_x: float,
    slab_y: float,
    dx: float,
    crack_damage: float = 0.45,
    end_margin_cells: int = 2,
) -> CrackNetworkStats:
    """Extracts discrete vertical thermal-shock cracks and hierarchical
    spacing d(a) vs penetration depth a from the final mid-thickness field CSV.

    Following Bourdin et al. (2014) PRL Fig. 1(c) & Fig. 2, rows with >60%
    damaged width form the near-surface distributed-damage zone (depth D*),
    above which localized cracks emerge with spacing d_surf and selectively
    arrest (coarsening to d_deep > d_surf) before arresting at a_max < H.
    """
    xs, ys, _ts, ds = load_field_csv(field_csv)
    if not xs:
        return CrackNetworkStats(0, 0, math.inf, math.inf, 1.0, 0.0, 0.0, [], [], [], [], 0.0)

    x_min = min(xs)
    y_min = min(ys)
    ixs = [int(round((x - x_min) / dx)) for x in xs]
    iys = [int(round((y - y_min) / dx)) for y in ys]
    nx = max(ixs) + 1
    ny = max(iys) + 1
    grid = [[0.0] * nx for _ in range(ny)]
    counts = [[0] * nx for _ in range(ny)]
    for k in range(len(xs)):
        grid[iys[k]][ixs[k]] += ds[k]
        counts[iys[k]][ixs[k]] += 1
    for r in range(ny):
        for c in range(nx):
            if counts[r][c] > 0:
                grid[r][c] /= counts[r][c]

    x_lo = min(end_margin_cells, nx // 4)
    x_hi = max(nx - end_margin_cells, x_lo + 1)
    sub_nx = x_hi - x_lo
    eff_len = sub_nx * dx
    cracked = [[grid[r][x_lo + c] >= crack_damage for c in range(sub_nx)] for r in range(ny)]

    # Row-by-row crack count n(a), damaged fraction, and spacing d(a) = L_eff / n(a).
    profile_a_mm: List[float] = []
    profile_n: List[int] = []
    profile_d_mm: List[float] = []
    profile_frac: List[float] = []
    for r in range(ny):
        row = cracked[r]
        frac = sum(1 for v in row if v) / max(sub_nx, 1)
        profile_frac.append(frac)
        runs: List[Tuple[int, int]] = []
        in_run = False
        start = 0
        for c in range(sub_nx):
            if row[c] and not in_run:
                in_run = True
                start = c
            elif not row[c] and in_run:
                in_run = False
                runs.append((start, c - 1))
        if in_run:
            runs.append((start, sub_nx - 1))
        merged: List[Tuple[int, int]] = []
        for s_c, e_c in runs:
            if merged and s_c - merged[-1][1] <= 2:
                merged[-1] = (merged[-1][0], e_c)
            else:
                merged.append((s_c, e_c))
        n_r = len(merged)
        profile_a_mm.append((r + 0.5) * dx * 1e3)
        profile_n.append(n_r)
        # Only report spacing for localized-crack rows (outside distributed damage band)
        if n_r > 0 and frac <= 0.60:
            profile_d_mm.append(eff_len * 1e3 / n_r)
        else:
            profile_d_mm.append(math.inf)

    # Identify distributed-damage zone top row r_dist (last contiguous row with frac > 0.60)
    r_dist = -1
    for r in range(ny):
        if profile_frac[r] > 0.60:
            r_dist = r
        else:
            break

    # Localized-crack rows strictly above the distributed-damage zone
    loc_rows = [r for r in range(r_dist + 1, ny) if profile_n[r] > 0]
    if not loc_rows:
        return CrackNetworkStats(
            0, 0, math.inf, math.inf, 1.0, 0.0, 0.0, [],
            profile_a_mm, profile_n, profile_d_mm, eff_len * 1e3,
        )

    # Measure individual localized crack depths as 8-connected components above r_dist
    visited = [[False] * sub_nx for _ in range(ny)]
    crack_depths: List[float] = []
    r_start = r_dist + 1
    for r in range(r_start, ny):
        for c in range(sub_nx):
            if not cracked[r][c] or visited[r][c]:
                continue
            stack = [(r, c)]
            visited[r][c] = True
            min_r, max_r = r, r
            while stack:
                rr, cc = stack.pop()
                if rr < min_r:
                    min_r = rr
                if rr > max_r:
                    max_r = rr
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = rr + dr, cc + dc
                        if r_start <= nr < ny and 0 <= nc < sub_nx and cracked[nr][nc] and not visited[nr][nc]:
                            visited[nr][nc] = True
                            stack.append((nr, nc))
            if min_r <= r_start + 2:
                crack_depths.append((max_r + 0.5) * dx)

    # Initial localized crack count: peak n_r in first 3 rows above distributed zone
    n_surf = max(profile_n[r] for r in loc_rows[:3])
    max_row = loc_rows[-1]
    max_depth = (max_row + 0.5) * dx
    mean_depth = (sum(crack_depths) / len(crack_depths)) if crack_depths else max_depth

    # Deep surviving crack count: row at 75% of the localized propagation span
    deep_row = r_start + int(round(0.75 * (max_row - r_start)))
    deep_row = min(max_row, max(r_start, deep_row))
    n_deep = profile_n[deep_row]

    d_surf_mm = (eff_len * 1e3 / n_surf) if n_surf > 0 else math.inf
    d_deep_mm = (eff_len * 1e3 / n_deep) if n_deep > 0 else math.inf
    coarsening = (
        (d_deep_mm / d_surf_mm)
        if (math.isfinite(d_surf_mm) and math.isfinite(d_deep_mm) and d_surf_mm > 0.0)
        else 1.0
    )

    return CrackNetworkStats(
        n_surface_cracks=n_surf,
        n_deep_cracks=n_deep,
        mean_surface_spacing_mm=d_surf_mm,
        deep_spacing_mm=d_deep_mm,
        coarsening_ratio=coarsening,
        max_depth_mm=max_depth * 1e3,
        mean_depth_mm=mean_depth * 1e3,
        depths_mm=[d * 1e3 for d in crack_depths],
        profile_a_mm=profile_a_mm,
        profile_n_cracks=profile_n,
        profile_spacing_mm=profile_d_mm,
        eff_length_mm=eff_len * 1e3,
    )


if __name__ == "__main__":
    K = bulk_modulus(ALUMINA["E"], ALUMINA["nu"])
    delta = 0.735e-3
    s0 = lps_critical_stretch(ALUMINA["G_c"], K, delta)
    bi = ALUMINA["h_phys"] * ALUMINA["H"] / ALUMINA["k_phys"]
    print(f"Al2O3: E={ALUMINA['E']/1e9:.1f} GPa, nu={ALUMINA['nu']}, K={K/1e9:.2f} GPa")
    print(f"  G_c={ALUMINA['G_c']} J/m^2, Bi={bi:.4f}, s0(delta=0.735mm)={s0:.6e}")
    for dT in (60, 280, 380, 480, 580):
        l0 = griffith_length(ALUMINA["G_c"], ALUMINA["E"], ALUMINA["alpha"], dT)
        print(f"  dT={dT:3d} K: l_0={l0*1e6:6.2f} um, alpha*dT={ALUMINA['alpha']*dT:.4e}")
