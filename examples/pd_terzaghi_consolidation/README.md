# Coupled poroelastic Terzaghi consolidation (1D column)

Validates coupled ordinary state-based peridynamic mechanics
([`peri_state`](../../crates/peri_state)) and nonlocal Darcy pore-pressure
diffusion with Biot effective stress ([`peri_poro`](../../crates/peri_poro)) on
classical 1-D consolidation of a saturated poroelastic column under constant
vertical surcharge, for both **single-drained** (`H_d = H`) and
**double-drained** (`H_d = H / 2`) boundary conditions.

| | |
|---|---|
| **Evidence tier** | Analytical Fourier-series reference (`reference.py`, independently cross-checked against a pure-Python implicit finite-difference solver) |
| **Independent reference** | [`reference.py`](reference.py) — Terzaghi 1-D consolidation series for excess pore pressure `u(z, t)/u_0`, degree of consolidation `U(T_v)`, settlement `s(t)`, and Biot diffusivity `c_v` |
| **Primary citations** | K. Terzaghi, *Erdbaumechanik auf bodenphysikalischer Grundlage* (1925) & *Theoretical Soil Mechanics* (1943); M. A. Biot, *General Theory of Three-Dimensional Consolidation*, **J. Appl. Phys. 12** (1941) 155–164; S. A. Silling et al., *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184; S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*, **J. Comput. Phys. 265** (2014) 71–96; J. Kim, H. A. Tchelepi & R. Juanes, *Stability and convergence of sequential methods for coupled flow and geomechanics*, **Comput. Methods Appl. Mech. Engrg. 200** (2011) 2094–2116 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`), asserted in `main.rs` |

![Terzaghi consolidation validation](plots/terzaghi_validation.svg)

## Problem formulation

A 1-D oedometric column (`u_x = u_y = 0`, `z in [0, H]`, `H = 1.0 m`) carries a
constant compressive surcharge `q = 10 kPa` with elastic constants `E = 10 MPa`,
`ν = 0.2` (`M_constrained = K + 4/3 μ = 11.111 MPa`), Biot coefficient
`α = 1.0`, specific storage `S_ε = 1.8e-7 Pa⁻¹` (`= 2 / M_constrained`),
intrinsic permeability `κ = 5.4e-10 m²`, and fluid viscosity `μ_f = 1e-3 Pa·s`.

In Biot's 1-D consolidation theory:

```text
S_uni       = S_ε + α² / M_constrained   = 2.7e-7 Pa⁻¹
c_v         = (κ / μ_f) / S_uni          = 2.0 m²/s
T_v         = c_v t / H_d²
p_0         = (α / (S_uni M_constrained)) q = 3333.33 Pa
s_undrained = (S_ε / S_uni) (q H / M_constrained) = 6.0e-4 m
s_final     = q H / M_constrained                 = 9.0e-4 m
s(t)        = s_undrained + U(T_v) (s_final - s_undrained)
```

Because `peri_poro` advances pore pressure with an explicit drained split
(`S_ε dp/dt = L(p) - α dθ/dt`), sequential stability requires
`β = α² / (S_ε M_constrained) < 1` (Kim et al. 2011). Setting `β = 0.5` keeps
explicit integration provably stable while ensuring the mechanical
dilatation-rate term contributes **1/3 of the total uniaxial storage `S_uni`**
(a 50% shift in `c_v` relative to uncoupled diffusion).

Two independent measures of the average degree of consolidation are reported:

- `U_p(T_v) = 1 - (1 / (p_0 H)) ∫_0^H p(z, t) dz` (integrated pore pressure)
- `U_s(T_v) = (s(t) - s_undrained) / (s_final - s_undrained)` (consolidation settlement)

## Checks, pass bands, and measured results

Measured on `Elizabeths-Mac-Mini` (`Darwin/arm64`, `wall = 246 s` for the full
6-case suite). Every pass band is derived before the run in
[`verify.py`](verify.py).

| check | band | measured | status |
|---|---|---|---|
| A — `reference.py selftest` & Biot `c_v` | exit 0; `< 1e-12` rel | exit 0; `c_v = 2.0 m²/s` | PASS |
| B — single-drained `p/p_0` `L₂` (all / `T_v ≥ 0.5`) | `≤ 0.035` / `≤ 0.015` | `0.0279` / `0.0117` (`0.0017` at `T_v = 1.5`) | PASS |
| B — single-drained `p/p_0` `L_∞` | `≤ 0.050` | `0.0372` (`0.0025` at `T_v = 1.5`) | PASS |
| C — single-drained `\|U_p - U_ref\|` | `≤ 0.025` | `0.0213` (`0.0014` at `T_v = 1.5`) | PASS |
| C — single-drained settlement `\|s - s_ref\|/s_f` (all / `T_v = 1.5`) | `≤ 0.035` / `≤ 0.015` | `0.0230` / `0.0087` | PASS |
| C — single-drained `\|U_s - U_ref\|` (`T_v ≥ 0.197`) | `≤ 0.060` | `0.0497` (`0.0262` at `T_v = 1.5`) | PASS |
| C — single-drained equilibrium `resid_rel` (all / `T_v ≥ 0.197`) | `≤ 1e-2` / `≤ 1e-4` | `1.82e-3` / `1.95e-5` (`6.27e-7` at `T_v = 1.5`) | PASS |
| D — double-drained `p/p_0` `L₂` (all / `T_v ≥ 0.5`) | `≤ 0.045` / `≤ 0.020` | `0.0240` / `0.0084` (`0.0011` at `T_v = 1.5`) | PASS |
| D — double-drained `p/p_0` `L_∞` | `≤ 0.065` | `0.0416` (`0.0018` at `T_v = 1.5`) | PASS |
| D — double-drained midplane symmetry `\|p(z) - p(H-z)\|/p_0` | `≤ 1.0e-2` | `4.41e-12` | PASS |
| E — double-drained `\|U_p - U_ref\|` | `≤ 0.025` | `0.0129` (`0.0008` at `T_v = 1.5`) | PASS |
| E — double-drained settlement `\|s - s_ref\|/s_f` (all / `T_v = 1.5`) | `≤ 0.045` / `≤ 0.020` | `0.0216` / `0.0091` | PASS |
| E — double-drained `\|U_s - U_ref\|` (`T_v ≥ 0.197`) | `≤ 0.070` | `0.0482` (`0.0273` at `T_v = 1.5`) | PASS |
| E — drainage-length scaling `t_double(0.5) / t_single(0.5)` | `0.25 ± 0.01` | `0.25000` | PASS |
| F — two-way Biot coupling (`couple_dilatation_rate = false` vs `true`) | `U_p` match `≤ 0.030`; sep `≥ 0.08` | `0.8799` vs `0.8726` (`+0.0073`); sep `+0.1070` (analytic `+0.1053`) | PASS |
| G — `m`-convergence (`δ = H/6` fixed, `m = 2, 3, 4`) | monotone in `p_L2` and `\|s_rel\|` | `p_L2`: `0.0510 → 0.0181 → 0.0116` (rate `2.13`); `\|s_rel\|`: `0.0293 → 0.0189 → 0.0185` | PASS |

## Where this test is weak

- **Compressible storage regime (`β = 0.5`).** Explicit drained-split time
  stepping in `peri_poro` is stable only for `β = α²/(S_ε M_constrained) < 1`;
  the classical incompressible-fluid Terzaghi limit (`S_ε → 0`, `β → ∞`)
  requires an undrained split or implicit pressure solve and is not exercised
  here.
- **Discrete lattice quadrature floor at `m = 3`.** `darcy::micro_mobility`
  calibrates `c` against the analytic 3-D sphere integral `πδ⁴`, giving a
  `+6.22%` discrete diffusivity offset at `m = 3` (shrinking at `O(1/m²)`, as
  confirmed by check G). Similarly, the 3-D LPS uniaxial constrained modulus is
  `+0.86%` stiffer than continuum `M` at `m = 3`, which is amplified `3×` in
  `U_s = (s - s_u)/(s_f - s_u)` at `β = 0.5`.
- **1-D lateral periodicity via centerline projection.** Because `peri_state` and
  `peri_poro` resolve bond partners by global tag without minimum-image
  wrapping, lateral 1-D oedometric invariance is enforced by projecting the
  centerline `(u_z, v_z, θ, m, p)` across a `(2m + 1) × (2m + 1)` lattice rather
  than through periodic SOIL ghosts.
- **Constant permeability and linear elasticity.** Strain-dependent
  permeability (`PermeabilityLaw::KozenyCarman`, `Exponential`) and bond
  breakage are not exercised by this gate.
- **Single-process only.** Multi-rank MPI halo exchange of `pore_pressure` and
  `mobility` (`#[forward]`) is not validated here.

## Running it

```bash
$BENCH_PYTHON examples/pd_terzaghi_consolidation/verify.py
```

Exit code 0 = all checks passed. The verifier writes measured metrics to
`out/terzaghi_report.json`, raw logs to `out/run_*.log`, and regenerates
`plots/terzaghi_validation.svg`.
