# Incompressible-fluid & high-$\beta$ Terzaghi consolidation (`pd_terzaghi_undrained`)

Validates `soil_peri_poro`'s fixed-stress implicit backward-Euler solver
([`PoroCouplingScheme::FixedStressImplicit`] / [`fixed_stress_implicit_iteration`])
and undrained-split coupling ([`PoroCouplingScheme::UndrainedExplicit`]) on
classical 1-D Terzaghi consolidation in the **incompressible-fluid limit**
($S_\varepsilon = 0$, $\beta = \alpha^2 / (S_\varepsilon M) = \infty$) and
across the explicit drained-split stability ceiling ($\beta = 1$), against
[`examples/pd_terzaghi_consolidation/reference.py`](../pd_terzaghi_consolidation/reference.py)
without relaxing pass bands.

| | |
|---|---|
| **Evidence tier** | Analytical Fourier-series reference (`reference.py`, independently cross-checked against a pure-Python implicit finite-difference solver) |
| **Independent reference** | [`examples/pd_terzaghi_consolidation/reference.py`](../pd_terzaghi_consolidation/reference.py) — Terzaghi 1-D consolidation series for excess pore pressure $u(z, t)/u_0$, average degree of consolidation $U(T_v)$, settlement $s(t)$, and Biot diffusivity $c_v$ |
| **Primary citations** | K. Terzaghi, *Erdbaumechanik auf bodenphysikalischer Grundlage* (1925) & *Theoretical Soil Mechanics* (1943); M. A. Biot, *General Theory of Three-Dimensional Consolidation*, **J. Appl. Phys. 12** (1941) 155–164; S. A. Silling et al., *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184; S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*, **J. Comput. Phys. 265** (2014) 71–96; J. Kim, H. A. Tchelepi & R. Juanes, *Stability and convergence of sequential methods for coupled flow and geomechanics*, **Comput. Methods Appl. Mech. Engrg. 200** (2011) 2094–2116 |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`); multi-rank MPI verification of `PeriPoroPlugin` (including `UndrainedExplicit` and `FixedStressImplicit` MPI PCG) lives in [`pd_poro_mpi_invariance`](../pd_poro_mpi_invariance/) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `Darwin/arm64`, `wall = 375 s` for the full 12-case suite) |

![Incompressible-fluid Terzaghi consolidation validation](plots/terzaghi_undrained_validation.svg)

## Problem formulation

A 1-D oedometric saturated poroelastic column ($z \in [0, H]$, $H = 1.0\ \text{m}$)
carries a constant compressive vertical surcharge $q = 10\ \text{kPa}$ with
elastic constants $E = 10\ \text{MPa}$, $\nu = 0.2$ ($K_d = 5.556\ \text{MPa}$,
$M = K_d + \frac{4}{3}\mu = 11.111\ \text{MPa}$), Biot coefficient $\alpha = 1.0$,
and fluid dynamic viscosity $\mu_f = 10^{-3}\ \text{Pa}\cdot\text{s}$.

In the exact incompressible-fluid Terzaghi limit ($S_\varepsilon = 0$, $\beta = \infty$):

```text
S_uni       = alpha^2 / M                  = 9.0e-8 Pa^-1
c_v         = (kappa / mu_f) / S_uni       = 2.0 m^2/s   (kappa = 1.8e-10 m^2)
p_0         = q / alpha                    = 10.0 kPa
s_undrained = 0.0 m
s_final     = q * H / M                    = 9.0e-4 m
U_s(T_v)    = s(T_v) / s_final
```

Explicit drained-split stepping (`DrainedExplicit`) is stable only for
$\beta = \alpha^2 / (S_\varepsilon M) < 1$ (Kim et al. 2011) and is undefined
at $S_\varepsilon = 0$. `FixedStressImplicit` adds stabilization storage
$S_{\text{stab}} = \alpha^2 / K_{\text{stab}}$ (default $K_{\text{stab}} = K_d$)
and solves the backward-Euler Darcy step matrix-free via Jacobi-preconditioned
Conjugate Gradient (`fixed_stress_implicit_iteration`), remaining unconditionally
stable for all $\beta \in [0, \infty]$ and all $\Delta t > 0$. `UndrainedExplicit`
freezes fluid content $\zeta = S_\varepsilon p + \alpha \theta$ during mechanics
and remains stable for all finite $\beta > 0$ (verified at $\beta = 2.0 > 1$).

## Checks, pass bands, and measured results

Measured on `Elizabeths-Mac-Mini-2` (`Darwin/arm64`, `wall = 375 s`). All pass
bands match or tighten `pd_terzaghi_consolidation` (none relaxed).

| check | band | measured | status |
|---|---|---|---|
| A — `reference.py selftest` & Biot $c_v$ at $S_\varepsilon = 0$ | exit 0; `< 1e-12` rel | exit 0; `0.00e+00` rel | PASS |
| B — single-drained $S_\varepsilon = 0$ `p/p_0` `L₂` (all / $T_v \ge 0.5$) | `≤ 0.035` / `≤ 0.015` | `0.0224` / `0.0094` | PASS |
| B — single-drained $S_\varepsilon = 0$ `p/p_0` `L_∞` | `≤ 0.050` | `0.0419` | PASS |
| C — single-drained $S_\varepsilon = 0$ `\|U_p - U_ref\|` | `≤ 0.025` | `0.0134` | PASS |
| C — single-drained $S_\varepsilon = 0$ `\|s - s_ref\|/s_f` (all / $T_v = 1.5$) | `≤ 0.035` / `≤ 0.015` | `0.0158` / `0.0106` | PASS |
| C — single-drained $S_\varepsilon = 0$ `\|U_s - U_ref\|` ($T_v \ge 0.197$) | `≤ 0.060` | `0.0158` | PASS |
| C — single-drained mechanical equilibrium `resid_rel` | `≤ 1.0e-4` | `9.999e-7` | PASS |
| D — double-drained $S_\varepsilon = 0$ `p/p_0` `L₂` (all / $T_v \ge 0.5$) | `≤ 0.045` / `≤ 0.020` | `0.0250` / `0.0127` | PASS |
| D — double-drained $S_\varepsilon = 0$ `p/p_0` `L_∞` | `≤ 0.065` | `0.0566` | PASS |
| D — double-drained midplane symmetry `\|p(z) - p(H-z)\|/p_0` | `≤ 1.0e-2` | `5.440e-11` | PASS |
| E — double-drained $S_\varepsilon = 0$ `\|U_p - U_ref\|` | `≤ 0.025` | `0.0152` | PASS |
| E — double-drained $S_\varepsilon = 0$ `\|s - s_ref\|/s_f` (all / $T_v = 1.5$) | `≤ 0.045` / `≤ 0.020` | `0.0190` / `0.0115` | PASS |
| E — double-drained $S_\varepsilon = 0$ `\|U_s - U_ref\|` ($T_v \ge 0.197$) | `≤ 0.070` | `0.0190` | PASS |
| E — drainage-length scaling `t_double(0.5) / t_single(0.5)` | `0.25 ± 0.01` | `0.250000` | PASS |
| F — `FixedStressImplicit` $\beta$-sweep ($\beta \in \{0.5, 2, 10, 100, \infty\}$) | `p_L2 ≤ 0.025`, `s_rel ≤ 0.025` | `p_L2`: `0.0098–0.0117`; `s_rel`: `0.0109–0.0132` | PASS |
| F — `DrainedExplicit` at $\beta = 2.0 > 1$ (quasi-static) | diverges | `diverged = True` | PASS |
| F — `UndrainedExplicit` at $\beta = 2.0 > 1$ (dynamic) | stable; `p_L2 ≤ 0.035` | `diverged = False`; `p_L2 = 0.0102`, `s_rel = 0.0300` | PASS |
| G — $\delta$-convergence at $S_\varepsilon = 0$ ($m = 3$, $\delta/H = 0.250, 0.167, 0.125$) | monotone in `p_L2` and `s_rel` | `p_L2`: `0.0174 → 0.0126 → 0.0098`; `s_rel`: `0.0190 → 0.0156 → 0.0132` | PASS |

## Where this test is weak

- **1-D lateral invariance via centerline projection.** Lateral 1-D oedometric
  symmetry is enforced by projecting centerline `(u_z, θ, p)` across a
  `(2m + 1) × (2m + 1)` collar rather than through periodic SOIL ghost images.
- **Constant permeability and linear elasticity.** Strain-dependent
  permeability (`KozenyCarman`, `Exponential`) and bond breakage are not
  exercised here (strain-dependent permeability is validated in
  [`pd_strain_permeability`](../pd_strain_permeability/) and under MPI in
  [`pd_poro_mpi_invariance`](../pd_poro_mpi_invariance/)).
- **Single-process only.** Multi-rank MPI halo exchange for `PeriPoroPlugin`
  (including `UndrainedExplicit` and `FixedStressImplicit` MPI PCG) is verified
  separately in [`pd_poro_mpi_invariance`](../pd_poro_mpi_invariance/).

## Running it

```bash
python3 examples/pd_terzaghi_undrained/verify.py
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`terzaghi_undrained_report.json`](terzaghi_undrained_report.json)
and [`plots/terzaghi_undrained_validation.svg`](plots/terzaghi_undrained_validation.svg).
