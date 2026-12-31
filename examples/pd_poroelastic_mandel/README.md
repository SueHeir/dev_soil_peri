# 2-D plane-strain Mandel consolidation (`soil_peri_state` + `soil_peri_poro`)

Validates coupled 2-D plane-strain poroelasticity (`soil_peri_state` ordinary
state-based LPS mechanics + `soil_peri_poro` nonlocal Darcy diffusion and Biot
effective stress) on Mandel's benchmark against the closed-form analytical
series in [`reference.py`](reference.py), including the non-monotonic
**Mandel–Cryer** center pore-pressure overshoot and a three-rung
`δ`-refinement ladder (`m = 3` fixed).

| | |
|---|---|
| **Evidence tier** | Analytical — coupled 2-D plane-strain poroelastic benchmark against closed-form series |
| **Independent reference** | Mandel (1953) / Cheng & Detournay (1988) / Abousleiman et al. (1996) series for `p(x, t)` and top-platen displacement `u_z(b, t)`, evaluated by [`reference.py`](reference.py) (stdlib-only Python) |
| **Primary citations** | M. A. Biot (1941), *J. Appl. Phys.* 12(2), 155–164; J. Mandel (1953), *Géotechnique* 3(7), 287–299, doi:10.1680/geot.1953.3.7.287; A. H.-D. Cheng & E. Detournay (1988), *Int. J. Numer. Anal. Methods Geomech.* 12(5), 551–572, doi:10.1002/nag.1610120508; Y. Abousleiman, A. H.-D. Cheng, L. Cui, E. Detournay & J.-C. Roegiers (1996), *Géotechnique* 46(2), 187–195, doi:10.1680/geot.1996.46.2.187; S. A. Silling et al. (2007), *J. Elasticity* 88, 151–184; A. Katiyar et al. (2014), *J. Comput. Phys.* 261, 209–229; H. Ouchi et al. (2015), *Comput. Mech.* 55(3), 561–576; S. Oterkus, E. Madenci & E. Oterkus (2017), *Eng. Geol.* 225, 19–28 |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

## Problem setup

A 3-D poroelastic slab spans `x ∈ [−a, a]` with half-width `a = 1.0 m`,
flanked by drained lateral collars `|x| ∈ (a, a + δ]` held at `p = 0`
(`fixed_pressure = 1.0`). The `y`-direction is periodic with `u_y = 0` (plane
strain `ε_yy = 0`), and the `z`-direction is periodic with a spatially uniform
vertical strain `ε_zz(t)` enforcing the rigid, frictionless, impermeable
platen condition under constant total vertical compressive load `2F` per unit
out-of-plane length (`mean_x σ_zz = −F / a`, evaluated via the peridynamic
virial stress `effective_stress::virial_stress`).

Material parameters:
- `E = 1.0e8 Pa`, `ν = 0.0` → `G = 5.0e7 Pa`, `K = 3.3333e7 Pa`, `M_c = 1.0e8 Pa`
- `α = 1.0`, `S_ε = 3.0e-9 Pa⁻¹` → Skempton `B = 10/11 = 0.9091`, undrained `ν_u = 30/69 = 0.4348`
- `k₀ = 1.3e-12 m²`, `μ = 1.0e-3 Pa·s` → consolidation diffusivity `c = 0.1 m²/s`
- Half-load `F = 1.0e3 N/m`, half-height `b = 1.0 m`, end time `τ_end = c t / a² = 0.6`

![Mandel validation](plots/mandel_validation.png)

*Left: center pore pressure `p(0, τ) / p₀` exhibiting the non-monotonic
Mandel–Cryer overshoot (`1.1223` vs analytic `1.1292`) across the three-rung
`δ`-ladder. Center: spatial pore-pressure profiles `p(x, τ) / p₀` on the
finest rung (`δ/a = 0.09375`, `m = 3`) vs the exact series. Right: rigid-platen
vertical settlement `u_z(b, τ)` from the undrained limit to the drained limit.*

## Pre-stated checks, pass bands, and measured results

All 3 cases ran on Apple Silicon (`arm64-darwin`, `macos-arm64-a` and `macos-arm64-b`).

| check | pre-stated band | measured | status |
|---|---|---|---|
| A — undrained `t = 0+` response, solver & resources | `p₀ ≤ 1.5%`, `u_z0 ≤ 3.0%`, `load_err ≤ 1e-4`, `fs_res ≤ 1e-5`, resources populated | `p₀ = 0.52%`, `u_z0 = 1.95%`, `load_err = 2.50e-6`, `fs_res = 2.18e-7`, `resources_ok = true` | **PASS** |
| B — Mandel–Cryer overshoot | `peak > 1.05` on all rungs; finest peak within `1.5%` of `1.1292` | `peak = 1.1223` at `τ = 0.0814` (`0.61%` error vs `1.1292` at `τ = 0.0780`) | **PASS** |
| C — finest-`δ` accuracy (`δ/a = 0.09375`, `m = 3`) | `L₂(p) ≤ 4.5%`, `L₂(u_z) ≤ 3.5%` | `L₂(p) = 3.76%`, `L₂(u_z) = 2.48%` | **PASS** |
| D — monotone `δ`-convergence (`m = 3`) | monotone decreasing `L₂(p)` and `L₂(u_z)` | `L₂(p)`: `7.54% → 5.03% → 3.76%` (slope `1.002`); `L₂(u_z)`: `3.65% → 2.88% → 2.48%` | **PASS** |

### Per-case ledger

| case | `δ / a` | `m` | `peak p(0)/p₀` | `L₂(p)` | `L₂(u_z)` | wall [s] | host |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandel_n16_m3` | `0.1875` | 3 | `1.1207` | `7.537e-2` | `3.654e-2` | 14.04 | `macos-arm64-a` |
| `mandel_n24_m3` | `0.1250` | 3 | `1.1212` | `5.032e-2` | `2.879e-2` | 27.41 | `macos-arm64-b` |
| `mandel_n32_m3` | `0.09375` | 3 | `1.1223` | `3.763e-2` | `2.479e-2` | 27.06 | `macos-arm64-a` |

## Where this test is weak

- **Flat drained lateral collars limit `δ`-convergence to first order.** Holding
  `p = 0` uniformly across `|x| ∈ (a, a + δ]` shifts the effective drained
  plane outward by `O(δ)`, yielding `O(δ)` convergence (`slope_p = 1.002`)
  rather than `O(δ²)`.
- **Periodic `z` enforces exact frictionless platens by symmetry.** Because
  Mandel's solution is independent of `z`, the driver enforces the rigid
  frictionless impermeable platen condition via uniform periodic `z`-strain
  `ε_zz(t)` and global virial stress balance rather than discretizing a finite
  `z`-height with explicit top/bottom contact plates.
- **Fixed `m = 3` quadrature floor in `u_z`.** The discrete `m = 3` LPS
  shear/bulk quadrature introduces a small ~1.5–2% compliance offset in `u_z`,
  which slows the apparent `u_z` `δ`-slope (`0.56`) compared to `p` (`1.00`).
- **Single-process and constant permeability only.** Multi-rank MPI and
  strain-dependent permeability are covered by separate tests.

## Running it

```bash
$BENCH_PYTHON examples/pd_poroelastic_mandel/verify.py
# or on the Mac fleet:
$BENCH_PYTHON examples/pd_poroelastic_mandel/verify.py --mac
```
