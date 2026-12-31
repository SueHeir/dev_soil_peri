# Strain-dependent permeability feedback in a compressed porous column

Verifies the strain-dependent permeability feedback loop in `soil_peri_poro`
(`PeriStatePlugin` + `PeriPoroPlugin`) for a compressed 3-D porous column
draining axially through its ends. Compares `PermeabilityLaw::KozenyCarman` and
`PermeabilityLaw::Exponential` — plus `PermeabilityLaw::Constant` as an
uncompressed-permeability control and a time-varying compression ramp — against
an independently coded 1-D Crank-Nicolson finite-difference solver in
[`verify.py`](verify.py).

| | |
|---|---|
| **Evidence tier** | Numerical verification against an independent 1-D continuum finite-difference solver (self-checked against the exact Fourier series for constant `k`) |
| **Independent reference** | Pure-Python 1-D Crank-Nicolson finite-volume/finite-difference solver in [`verify.py`](verify.py) (200 cells, 400 steps, harmonic-mean face permeability) |
| **Primary citations** | P. C. Carman, *Fluid flow through granular beds*, **Trans. Inst. Chem. Eng. 15** (1937) 150–166 (Kozeny-Carman relation); M. A. Biot, *General Theory of Three-Dimensional Consolidation*, **J. Appl. Phys. 12(2)** (1941) 155–164 (poroelastic diffusion); S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*, **J. Comput. Phys. 265** (2014) 71–96 (nonlocal diffusion kernel and fictitious mirror boundary conditions) |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`) |

## Problem setup

A porous column of free axial length `L = 24 mm` (`H_d = L / 2 = 12 mm`) and
lateral core `9 mm × 9 mm` is discretized on a 3-D cubic lattice (`dx = 1.0 mm`,
horizon `delta = 3.5 mm`, `m = 3.5`, `partial_volume = "none"`), flanked by
nonlocal boundary collars of width `4 dx > delta` on all six faces:

- **Axial faces (`x = 0`, `x = L`):** drained Dirichlet boundaries `p = 0`,
  enforced via Oterkus-Madenci-Agwai (2014) odd reflection
  `p_collar = -p_mirror`.
- **Lateral faces (`y`, `z`):** impermeable Neumann boundaries `dp/dn = 0`,
  enforced via even reflection `p_collar = +p_mirror`, reducing the 3-D column
  cleanly to 1-D axial drainage without lateral free-surface diffusivity loss.

The free column starts at uniform excess pore pressure `p_0 = 1.0 MPa`
(`k_0 = 1.0e-12 m^2`, `mu = 1.0e-3 Pa·s`, `S = 1.0e-6 Pa^-1`, so
`D_0 = k_0 / (mu S) = 1.0e-3 m^2/s`) and is subjected to a smooth, `C^1`
prescribed 1-D uniaxial compressive strain field (`u_y = u_z = 0`):

```text
eps_v(x, t) = -alpha(t) * [eps0 + eps1 * sin(pi * x / L)],   eps0 = 0.02, eps1 = 0.06
```

which compresses the column by 2% at the drained ends and 8% at mid-column.
Each step, `PeriStatePlugin` computes the per-point dilatation `theta_i` from
the deformed positions, `PeriPoroPlugin::poro_update_mobility` evaluates the
configured `PermeabilityLaw` at `theta_i`, and `PeriPoroPlugin::poro_darcy_update`
advances `p` via explicit nonlocal Darcy diffusion with harmonic-mean bond
mobility `c_ij = 2 c_i c_j / (c_i + c_j)`. All runs integrate to
`t_end = 0.072 s` (`T_v = D_0 t_end / H_d^2 = 0.50`).

Four permeability/loading configurations are compared at `dx = 1.0 mm`, plus a
`delta`-refined Kozeny-Carman case at `dx = 0.75 mm` (`delta = 2.625 mm`, fixed
`m = 3.5`):

- **`constant`** (control): `k(eps_v) = k_0`.
- **`kozeny_carman`** (`phi_0 = 0.20`): mid-column permeability drops to
  `k_mid / k_0 ≈ 0.248` (~4× reduction).
- **`exponential`** (`beta = 15.0`): mid-column permeability drops to
  `k_mid / k_0 ≈ 0.312` (~3.2× reduction).
- **`kc_ramp`**: Kozeny-Carman with `alpha(t) = min(1, t / (0.5 * t_end))`,
  verifying that `poro_update_mobility` updates mobility live every step.

![Strain-dependent permeability validation](plots/strain_permeability_validation.png)

*Left: final centerline pore-pressure profiles at `T_v = 0.50` for peridynamics
(open markers) against the 1-D Crank-Nicolson finite-difference reference
(solid curves). Right: mid-column pressure decay `p(L/2, t) / p_0` versus `T_v`;
the dynamic ramp curve (red) initially tracks the fast constant-`k` decay and
bends upward as compression throttles permeability.*

## Checks, pass bands, and measured results

Every band is stated in [`verify.py`](verify.py)'s docstring and derived
*a priori* before running. Latest run on `macos-arm64-b` (`aarch64-apple-darwin`,
54 s wall time including release build): **ALL CHECKS PASSED**.

| check | band | measured | status |
|---|---|---|---|
| `0/fd-self` — 1-D FD vs exact Fourier series | `L2_rel <= 1.0e-3` | `3.467e-5` | PASS |
| `A1/theta` — PD `theta(x)` vs prescribed `eps_v(x)` | `L2_rel <= 3.0e-2` | `2.573e-2` (`2.046e-2` fine) | PASS |
| `A2/mob` — PD `c_i` vs `micro_mobility(k(theta_i))` | `rel <= 1.0e-12` | `0.000e+0` | PASS |
| `B/const-L2` — constant-`k` control vs 1-D FD | `L2_rel <= 5.0e-2` | `1.428e-2` (`p_mid/p0 = 0.3753` vs `0.3708`) | PASS |
| `C1/kc-L2` — Kozeny-Carman vs 1-D FD | `L2_rel <= 6.0e-2` | `9.925e-3` (`p_mid/p0 = 0.7618` vs `0.7671`) | PASS |
| `C2/kc-feedback` — drainage throttling `(p_KC - p_const)/p0` | `>= +0.20` | `+0.3866` (`k_mid/k0 = 0.2475`) | PASS |
| `D1/exp-L2` — Exponential vs 1-D FD | `L2_rel <= 6.0e-2` | `8.593e-3` (`p_mid/p0 = 0.7217` vs `0.7237`) | PASS |
| `D2/exp-feedback` — drainage throttling `(p_exp - p_const)/p0` | `>= +0.15` | `+0.3465` (`k_mid/k0 = 0.3115`) | PASS |
| `E1/ramp-L2` — dynamic ramp vs time-varying 1-D FD | `L2_rel <= 6.0e-2` | `9.614e-3` (`p_mid/p0 = 0.6747` vs `0.6782`) | PASS |
| `E2/ramp-order` — `p_const < p_ramp < p_KC` margins | `>= 0.05` each | `+0.2995`, `+0.0871` | PASS |
| `F/delta-refine` — Kozeny-Carman error falls with `delta` | monotone `<` | `9.925e-3 -> 6.162e-3` (rate `1.66`) | PASS |

## Where this test is weak

- **Prescribed kinematics (one-way mechanical coupling).** The compressive
  displacement `u_x(x, t)` is imposed rather than solved from Biot
  effective-stress momentum balance (`apply_effective_stress = false`,
  `couple_dilatation_rate = false`). This cleanly isolates the
  strain → dilatation → permeability → Darcy-diffusion feedback loop, but does
  not validate full two-way hydro-mechanical consolidation under an applied
  stress boundary condition.
- **Small-strain vs finite-extension dilatation offset.** Under 8% uniaxial
  compression (`u_y = u_z = 0`), `soil_peri_state`'s exact bond extension
  `e = |y_ij| - |xi_ij|` differs from linearised `eps_x` by
  `+eps_x^2 / 5 ≈ +1.6%` relative, plus `O((delta/L)^2)` nonlocal curvature
  averaging of the sinusoidal strain profile (~2.6% total in `theta`, falling
  to 2.0% at `dx = 0.75 mm`).
- **Two-rung `delta`-refinement check.** Check F verifies monotone error
  reduction across two horizons (`3.5 mm -> 2.625 mm`); a full three-rung
  convergence-rate ladder is not run here.
- **Unmodified `partial_volume = "none"`.** Because `soil_peri_poro::darcy::micro_mobility`
  uses the analytic full-ball denominator `pi * delta^4` while `soil_peri_state`
  cuts bonds at `r <= delta`, `partial_volume = "linear"` systematically
  under-integrates the 3-D Darcy kernel by ~10%; this benchmark therefore uses
  `partial_volume = "none"` at `m = 3.5` (where the discrete 3-D lattice
  quadrature error is `-0.64%`).
- **Single-process only.** No multi-rank MPI comparison is performed.

## Running it

```bash
$BENCH_PYTHON examples/pd_strain_permeability/verify.py
```

Exit code 0 = all checks passed. Raw logs and `strain_permeability_report.json`
are written to `examples/pd_strain_permeability/out/`;
`verify.py --plot-only` regenerates `plots/strain_permeability_validation.png`
from the JSON report. `verify.py --check` (what `examples/ci_validation.py`
runs) applies every gate with the same exit code but skips the plot, so a
verification run never rewrites the committed PNG.
