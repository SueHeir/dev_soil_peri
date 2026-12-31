# 1-D coupled Terzaghi consolidation: δ- and m-convergence (`soil_peri_state` + `soil_peri_poro`)

Validates two-way coupled ordinary state-based peridynamics (`soil_peri_state`) and
nonlocal Darcy pore-pressure diffusion (`soil_peri_poro`) on a 1-D single-drained
poroelastic column against the closed-form Terzaghi Fourier series in
[`reference.py`](reference.py), with four-rung `δ`-convergence (`m = 3` fixed)
and four-rung `m`-convergence (`δ = 0.125 m` fixed) ladders.

| | |
|---|---|
| **Evidence tier** | Analytical — coupled 1-D poroelastic convergence study against closed-form Fourier series |
| **Independent reference** | Terzaghi (1925, 1943) / Biot (1941) excess pore-pressure series `u(z, t) / u₀` and degree of consolidation `U(T_v)` with Biot diffusivity `c_v = (k₀ / μ) / (S_ε + α² / M_c)`, evaluated by [`reference.py`](reference.py) (stdlib-only Python) |
| **Primary citations** | K. Terzaghi (1925), *Erdbaumechanik auf bodenphysikalischer Grundlage*; K. Terzaghi (1943), *Theoretical Soil Mechanics*, Wiley; M. A. Biot (1941), *J. Appl. Phys.* 12(2), 155–164; H. F. Wang (2000), *Theory of Linear Poroelasticity*, Princeton University Press; S. A. Silling et al. (2007), *J. Elasticity* 88, 151–184; F. Bobaru et al. (2009), *Int. J. Numer. Meth. Engng* 77(6), 852–877; A. Katiyar et al. (2014), *J. Comput. Phys.* 261, 209–229; S. Oterkus, E. Madenci & A. Agwai (2014), *J. Comput. Phys.* 265, 71–96; H. Ouchi et al. (2015), *Comput. Mech.* 55(3), 561–576; S. Oterkus, E. Madenci & E. Oterkus (2017), *Eng. Geol.* 225, 19–28 |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

## Problem setup

A 3-D uniform lattice spans `x ∈ [−δ, H + δ]` with physical column height
`H = 1.0 m` (`x ∈ [0, H]`), periodic in `y` and `z` over width
`L_y = L_z = (2m + 2) Δx` (enforcing uniaxial strain `u_y = u_z = 0` with
complete lateral spherical horizons).

- **Top drained/loaded collar (`x ∈ [−δ, 0)`):** `p = 0` (`fixed_pressure = 1.0`),
  carrying total compressive overburden traction `σ₀ = 1.0e3 Pa`.
- **Impermeable rigid base collar (`x ∈ (H, H + δ]`):** clamped `u_x = 0` and
  even pore-pressure reflection `p(H + s) = p(H − s)` (`∂p/∂x = 0` at `x = H`).
- **Material parameters:** `E = 1.0e8 Pa`, `ν = 0.20` (`ν ≠ 0.25`, exercising
  `soil_peri_state`), `M_c = K + (4/3)G = 1.1111e8 Pa`, `α = 1.0`,
  `S_ε = 2.25e-9 Pa⁻¹`, `k₀ = 1.125e-12 m²`, `μ = 1.0e-3 Pa·s`.
- **Strong two-way coupling:** `S_uni = S_ε + α² / M_c = 1.125e-8 Pa⁻¹ = 5 S_ε`,
  so the coupled consolidation diffusivity `c_v = 0.1 m²/s` is **5× slower** than
  rigid-skeleton diffusion (`D_rigid = 0.5 m²/s`), and undrained initial excess
  pore pressure is `p₀ = 0.80 σ₀ = 800 Pa`.

![Terzaghi consolidation convergence](plots/terzaghi_convergence.png)

*Top left: excess pore-pressure profiles `u(z, T_v) / u₀` across `T_v ∈ [0.05, 1.0]`
on the finest `δ`-rung (`δ = 0.0625 m`, `m = 3`) vs the analytic Fourier series.
Top right: consolidation curves `U_p(T_v)` (from mean pore pressure) and
`U_s(T_v)` (from surface settlement) vs analytic `U(T_v)` and the uncoupled
rigid-skeleton limit (`5×` faster). Bottom left: `δ`-convergence (`L₂` slope
`1.050`, `L∞` slope `0.971`). Bottom right: `m`-convergence at fixed
`δ = 0.125 m` (classical error plateaus at the finite-`δ` nonlocal offset;
successive self-difference drops at slope `2.731`).*

## Pre-stated checks, pass bands, and measured results

All 7 cases ran on Apple Silicon (`arm64-darwin`, `macos-arm64-a` and `macos-arm64-b`).

| check | pre-stated band | measured | status |
|---|---|---|---|
| A — undrained `t = 0+` response & solver residuals | `p₀ ≤ 1.0%`, `s₀ ≤ 3.0%`, `max_cg_res ≤ 1e-4`, `max_fs_res ≤ 1e-5` | `p₀ = 0.17%`, `s₀ = 1.02%`, `max_cg_res = 4.44e-6`, `max_fs_res = 5.13e-7` | **PASS** |
| B — transverse uniformity & coupling resources | `max_transverse_rel ≤ 1e-12`, resources populated, `q_top < 0` | `0.0`, `p_field_len == q_field_len == n_atoms`, `q_top < 0` | **PASS** |
| C — finest-`δ` accuracy (`δ = 0.0625 m`, `m = 3`) | `L₂ ≤ 3.5%`, `max |ΔU_p| ≤ 4.0%`, `max |ΔU_s| ≤ 4.0%` | `L₂ = 2.48%`, `L∞ = 4.32%`, `max |ΔU_p| = 1.27%`, `max |ΔU_s| = 2.58%` | **PASS** |
| D — `δ`-convergence (`m = 3` fixed) | monotone `L₂`, slope in `[0.7, 2.2]` | monotone, `L₂` slope `1.050`, `L∞` slope `0.971` | **PASS** |
| E — `m`-convergence (`δ = 0.125 m` fixed) | monotone self-diff, rate `≥ 0.8`, plateau `m=5/m=3 ∈ [0.5, 1.5]` | monotone, self-rate `2.731`, plateau ratio `0.988` | **PASS** |

### Per-case ledger

| case | `δ / H` | `m` | `L₂` profile | `L∞` profile | `max |ΔU_p|` | `max |ΔU_s|` | wall [s] | host |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `d_nx16_m3` | `0.1875` | 3 | `7.876e-2` | `1.256e-1` | `4.150e-2` | `6.802e-2` | 11.76 | `macos-arm64-a` |
| `d_nx24_m3` | `0.1250` | 3 | `5.204e-2` | `8.508e-2` | `2.711e-2` | `4.773e-2` | 15.59 | `macos-arm64-b` |
| `d_nx32_m3` | `0.09375` | 3 | `3.850e-2` | `6.444e-2` | `1.990e-2` | `3.700e-2` | 16.17 | `macos-arm64-a` |
| `d_nx48_m3` | `0.0625` | 3 | `2.484e-2` | `4.322e-2` | `1.270e-2` | `2.585e-2` | 34.57 | `macos-arm64-b` |
| `m_nx16_m2` | `0.1250` | 2 | `5.008e-2` | `8.885e-2` | `2.413e-2` | `6.607e-2` | 1.45 | `macos-arm64-a` |
| `m_nx32_m4` | `0.1250` | 4 | `5.232e-2` | `8.515e-2` | `2.768e-2` | `4.089e-2` | 34.43 | `macos-arm64-b` |
| `m_nx40_m5` | `0.1250` | 5 | `5.141e-2` | `8.540e-2` | `2.726e-2` | `3.789e-2` | 39.96 | `macos-arm64-a` |

## Where this test is weak

- **Flat Dirichlet collar limits `δ`-convergence to first order.** Holding `p = 0`
  uniformly across `x ∈ [−δ, 0)` shifts the effective drained boundary by
  `O(δ)`, yielding `O(δ)` convergence (`slope_l2 = 1.050`) rather than `O(δ²)`.
- **Linearized small-strain staggered solver.** Mechanical equilibrium uses a
  precomputed central-difference discrete `soil_peri_state` stiffness matrix inside
  a fixed-stress staggered loop (`load = 1e3 Pa`, strain `~1e-5`); large-strain
  consolidation would require nonlinear updates.
- **Constant permeability and single-process only.** Strain-dependent
  permeability is validated in `pd_strain_permeability`, and multi-rank MPI
  decomposition invariance is not tested here.

## Running it

```bash
$BENCH_PYTHON examples/pd_terzaghi_consolidation/verify.py
# or on the Mac fleet:
$BENCH_PYTHON examples/pd_terzaghi_consolidation/verify.py --mac
```
