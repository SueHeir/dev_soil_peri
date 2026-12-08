# Rigid-skeleton 1-D nonlocal Darcy pressure diffusion: δ- and m-convergence

Validates the constant-kernel nonlocal Darcy pore-pressure diffusion solver in
`soil_peri_poro` on a rigid porous skeleton against the classical semi-infinite 1-D
error-function solution, with four-rung δ-convergence and four-rung
m-convergence ladders.

| | |
|---|---|
| **Evidence tier** | Analytical — convergence study against a closed-form continuum solution |
| **Independent reference** | Semi-infinite 1-D linear diffusion: `p(x, t) = p_left + (p_right − p_left) · erf(x / (2√(Dt)))` with `D = k₀ / (μS)`, evaluated with Python stdlib `math.erf` |
| **Primary citations** | M. A. Biot, *General Theory of Three-Dimensional Consolidation*, **J. Appl. Phys. 12(2)** (1941) 155–164; H. S. Carslaw & J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford University Press (1959); H. F. Wang, *Theory of Linear Poroelasticity*, Princeton University Press (2000); S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*, **J. Comput. Phys. 265** (2014) 71–96; F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu, *Convergence, adaptive refinement, and scaling in 1D peridynamics*, **Int. J. Numer. Meth. Engng 77(6)** (2009) 852–877 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`) |

## Problem setup

A 3-D uniform lattice spans `x ∈ [−δ, L + δ]` with `L = 1.0 m`, periodic in `y`
and `z` over transverse width `L_y = L_z = (2m + 2) Δx > 2(δ + Δx/2)` so every
material point carries a complete 3-D spherical horizon in `y` and `z` with zero
lateral surface effect.

The skeleton is held identically rigid: no mechanical time integrator is
registered, `couple_dilatation_rate = false`, `apply_effective_stress = false`,
and `soil_peri_poro::poro_darcy_update` (preceded by `soil_peri_state::state_ghost_sync`
for periodic ghosts) advances `PeriPoroAtom::pore_pressure` explicitly with
`dim = "three"`, `partial_volume = "linear"`, and constant permeability:

- `k₀ = 1.0e-12 m²`, `μ = 1.0e-3 Pa·s`, `S = 1.0e-8 Pa⁻¹` → `D = 0.1 m²/s`
- Interior `x ∈ [0, L]` initialized at `p_right = 1.0e5 Pa`
- Nonlocal Dirichlet collars of thickness `δ` held via `fixed_pressure = 1.0` at
  `p_left = 0 Pa` on `x < 0` and `p_right = 1.0e5 Pa` on `x > L`
- End time `t_end = 0.1 s` → diffusion length `2√(D t_end) = 0.2 m`, so
  `erfc(L / (2√(D t_end))) = erfc(5) = 1.54 × 10⁻¹²` (finite-domain truncation
  at `x = L` is negligible)

## Convergence ladders

| ladder | held fixed | refined | expected behaviour |
|---|---|---|---|
| **δ-convergence** | `m = δ / Δx = 3` | `δ ∈ {1/16, 1/32, 1/64, 1/128} m` | the nonlocal operator and Dirichlet collar approach the classical local PDE; error against `erf` falls monotonically |
| **m-convergence** | `δ = 1/16 m` | `m ∈ {2, 3, 4, 6}` (fixed `dt = 1.25e-3 s`) | refines the one-point quadrature of a **fixed** nonlocal problem; error against classical `erf` plateaus at the finite-δ nonlocal offset while successive-difference self-convergence falls |

![Nonlocal Darcy diffusion convergence](plots/convergence.png)

*Top left: 1-D pore-pressure profiles at `t = 0.10 s` across the δ-ladder vs
`erf(x / 2√(Dt))`. Top right: pointwise error vs `erf` showing the `O(δ)`
Dirichlet-collar shift near `x = 0` and the sign-crossing cusp where it meets
the small fixed-`m = 3` bulk quadrature diffusivity bias. Bottom left:
δ-convergence (`L₂` slope `0.974`, `L∞` slope `0.998`). Bottom right:
m-convergence at fixed `δ = 1/16 m` (classical error plateaus at `~2.8 %`,
successive self-difference drops at slope `2.036`).*

## Pre-stated checks, pass bands, and measured results

Every band is stated in [`verify.py`](verify.py)'s docstring and derived before
running. All 7 cases ran on Apple Silicon (`Darwin/arm64`: δ-ladder on
`Elizabeths-Mac-Mini`, m-ladder on `Elizabeths-Mac-Mini-2`); analysis and
plotting ran on `elizabeth-hpc` (`Linux/x86_64`).

| check | pre-stated band | measured | status |
|---|---|---|---|
| A — stability, max principle & rigid skeleton | `dt < dt_crit`, `p ∈ [0, p_right] ± 1e-12 Δp`, `max_disp == 0` | `max(dt/dt_crit) = 0.3795`, `p ∈ [1.901e3, 1.000e5] Pa`, `max_disp = 0.0` | **PASS** |
| B — transverse 1-D uniformity | `max_transverse_rel ≤ 1.0e-12` | `1.455e-16` | **PASS** |
| C — collar enforcement & far-field | `collar ≤ 1.0e-14`, `far_field (x ≥ 0.9 L) ≤ 1.0e-6` | `collar = 0.0`, `far_field = 3.228e-9` | **PASS** |
| D — finest-δ accuracy (`δ = 1/128 m`) | `L₂ ≤ 2.0e-2`, `L∞ ≤ 4.0e-2` | `L₂ = 3.752e-3`, `L∞ = 1.166e-2` | **PASS** |
| E — δ-convergence rate (`m = 3`) | monotone `L₂`, slope in `[0.8, 2.2]` | monotone, `L₂` slope `0.974`, `L∞` slope `0.998` | **PASS** |
| F — m-convergence (`δ = 1/16 m`) | monotone self-diff, rate `≥ 0.8`; plateau ratio `m=6/m=3` in `[0.25, 2.0]` | monotone, self-rate `2.036`, plateau ratio `1.059` | **PASS** |

### Per-case ledger

| case | `δ` [m] | `m` | points | steps | `L₂` vs `erf` | `L∞` vs `erf` | wall [s] | host |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `d1_16_m3` | `0.0625` | 3 | 3,456 | 80 | `2.656e-2` | `9.285e-2` | 0.81 | `Elizabeths-Mac-Mini` |
| `d1_32_m3` | `0.03125` | 3 | 6,528 | 320 | `1.151e-2` | `4.659e-2` | 3.95 | `Elizabeths-Mac-Mini` |
| `d1_64_m3` | `0.015625` | 3 | 12,672 | 1,280 | `4.774e-3` | `2.331e-2` | 27.69 | `Elizabeths-Mac-Mini` |
| `d1_128_m3` | `0.0078125` | 3 | 24,960 | 5,120 | `3.752e-3` | `1.166e-2` | 222.15 | `Elizabeths-Mac-Mini` |
| `d1_16_m2` | `0.0625` | 2 | 1,296 | 80 | `2.605e-2` | `9.373e-2` | 0.28 | `Elizabeths-Mac-Mini-2` |
| `d1_16_m4` | `0.0625` | 4 | 7,200 | 80 | `2.784e-2` | `9.456e-2` | 3.31 | `Elizabeths-Mac-Mini-2` |
| `d1_16_m6` | `0.0625` | 6 | 21,168 | 80 | `2.813e-2` | `9.619e-2` | 27.39 | `Elizabeths-Mac-Mini-2` |

## Where this test is weak

- **Fixed-`m = 3` bulk quadrature floor in the δ-ladder.** Holding `m = 3` fixed
  fixes the 3-D one-point linear partial-volume quadrature error of the bulk
  Darcy diffusivity (~1–2 %); once the `O(δ)` Dirichlet-collar shift drops below
  that floor (between `δ = 1/64 m` and `δ = 1/128 m`), the bulk `L₂` error
  begins to level off (visible in the bottom-left and top-right panels). True
  asymptotic convergence to zero `L₂` error requires refining both `δ → 0` and
  `m → ∞`.
- **Flat Dirichlet collar introduces `O(δ)` boundary-layer error.** Holding
  `p = p_left` uniformly over `x ∈ [−δ, 0)` shifts the effective zero-pressure
  plane into the collar by `O(δ)`, limiting the δ-convergence rate to first
  order (`~1.0`) rather than the `O(δ²)` bulk dispersion rate of an odd-reflected
  collar. This intentionally exercises `PeriPoroAtom::fixed_pressure` as shipped.
- **Rigid skeleton and constant permeability only.** `couple_dilatation_rate`
  and `apply_effective_stress` are off, and `PermeabilityLaw::Constant` is used.
  Hydro-mechanical coupling and strain-dependent permeability are validated by
  separate examples (`pd_terzaghi_consolidation`, `pd_poroelastic_mandel`, and
  strain-dependent permeability gates).
- **Single-process throughout.** No multi-rank MPI decomposition invariance is
  claimed here.

## Running it

```bash
$BENCH_PYTHON examples/pd_pressure_diffusion_1d/verify.py
```

Or split the two ladders concurrently and merge:

```bash
python3 examples/pd_pressure_diffusion_1d/verify.py --group delta --rerun &
python3 examples/pd_pressure_diffusion_1d/verify.py --group m --rerun &
wait
python3 examples/pd_pressure_diffusion_1d/verify.py
```

`verify.py --plot-only` re-renders [`plots/convergence.png`](plots/convergence.png)
from [`convergence_report.json`](convergence_report.json) without re-running
simulations.
