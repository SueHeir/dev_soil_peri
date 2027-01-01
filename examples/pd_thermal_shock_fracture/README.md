# Coupled transient thermal-shock fracture: δ- and m-convergence

**Coupled transient thermo-mechanical fracture gate for `dev_soil_peri` (`PeriThermalPlugin` + `PeriThermoMechPlugin` + `PeriStatePlugin` via `ThermoMechDefaultPlugins`).** A 3-D plane-strain brittle elastic slab (`36 × 36 × 9 mm`, `12 mm` thick at `δ = 4.5 mm`, periodic in `y` and `z`, mechanically traction-free at `x = 0` and `x = W`) carries a straight surface edge flaw of depth `a₀ = 12 mm` along the mid-plane `y = H / 2`. At `t = 0`, the stress-free slab at uniform `T₀ = 300 K` is quenched on `x = 0` to `T_s = T₀ − ΔT` via `PeriThermalPlugin`'s `FixedLayer` Dirichlet boundary (`dim = 3`, `surface_correction = true`), while `x = W` is thermally insulated. Conductive heat extraction builds constrained tensile stress `σ_yy(x, t) = E α (T₀ − T(x, t)) / (1 − ν)` across the flaw, driving `K_I(a₀, t)` past `K_Ic = √(E' G₀)` so that critical-stretch LPS bond breakage (`s_mech = s − s_th > s₀`) initiates and propagates a mode-I crack along `y = H / 2`.

| | |
|---|---|
| **Evidence tier** | Coupled multiphysics validation + `δ`- and `m`-convergence study + uncracked thermoelastic field check + threshold bracket + severity scaling |
| **Independent reference** | Carslaw–Jaeger 1-D transient insulated-slab temperature `T(x, t)`, exact plane-strain thermoelastic stress `σ_yy^(0)(x, t) = E α (T₀ − T)/(1 − ν)`, periodic edge-crack strip weight-function Mode-I stress intensity factor `K_I(a₀, t)`, critical quench `ΔT_c`, and analytical crack-onset time `t_onset*(ΔT)` in [`reference.py`](reference.py) |
| **Primary citations** | Carslaw & Jaeger, **Conduction of Heat in Solids**, 2nd ed. (1959) §3.4; Bueckner, **ZAMM 50** (1970) 529–546; Bowie (1973) in *Mechanics of Fracture* Vol. 1; Bahr, Fischer & Weiss, **J. Mater. Sci. 21** (1986) 2716–2720; Tada, Paris & Irwin, **The Stress Analysis of Cracks Handbook**, 3rd ed. (2000) §4.10 & §15.1; Silling et al., **J. Elasticity 88** (2007) 151–184; Bobaru & Duangpanya, **Int. J. Heat Mass Transf. 53** (2010) 4047–4059; Oterkus, Madenci & Agwai, **J. Mech. Phys. Solids 64** (2014) 1–23 |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

Material (soda-lime glass elastic/fracture constants at its physical Poisson's ratio `ν = 0.22 ≠ ¼`, with scaled thermal diffusivity `κ = 3.00 m²/s` so the flaw-scale thermal diffusion time `t_th = a₀² / κ = 48.0 µs` is `7.7×` the full-slab acoustic transit time `W / c_L = 6.20 µs`, enabling a single monolithic explicit timestep `Δt_th = Δt_mech` well below both mechanical and thermal CFL limits):
`E = 72 GPa`, `ν = 0.22` (`K = 42.857 GPa`, `E' = 75.662 GPa`), `ρ = 2440 kg/m³`, `α = 9.0e-6 K⁻¹`, `G₀ = 135 J/m²` (`K_Ic = 3.1960 MPa·m¹/²`, `c_R ≈ 3172 m/s`, `c_L ≈ 5804 m/s`), `c_p = 1000 J/(kg·K)`, `k = 7.32e6 W/(m·K)`. Light mass-proportional viscous damping (`γ = 3.0e4 s⁻¹`) attenuates the `t = 0⁺` step-quench acoustic ringing. Mechanical quadrature: `influence = "inverse_length"`, `partial_volume = "linear"`, `weighted_volume = "discrete"`, `surface_correction = "energy"`, `damage_weighted_volume = "reference"`.

Analytical reference thresholds for `W = H = 36 mm`, `a₀ = 12 mm`, `κ = 3.00 m²/s`:
- Periodic-array critical thermal shock: `ΔT_c = 28.82 K` (single-crack half-space `17.67 K`).
- Baseline (`ΔT = 62 K`): `t_onset* = 25.02 µs`.
- High severity (`ΔT = 72 K`): `t_onset* = 18.51 µs`.
- Sub-critical control (`ΔT = 20 K < ΔT_c`): no initiation (`K_I(a₀, t) < K_Ic` for all `t > 0`).

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py) prior to running:

| # | check | pass band |
|---|---|---|
| 1 | Griffith energy & thermal stability | `\|G₀_analytic − G₀\| / G₀ < 1e-6`; discrete `G₀_measured` within `15%` at `m = 3` and `5%` at `m = 4`; explicit thermal stability ratio `dt / dt_th_max < 0.5` on every case |
| 2 | Uncracked thermoelastic field (`uncracked_62k`, `t = 10 µs`) | `T(x)` matches Carslaw–Jaeger within `5%` L2 of `ΔT`; virial `σ_yy(x)` matches `E α (T₀ − T)/(1 − ν)` within `10%` L2 of `σ_th` |
| 3 | Thermal-shock threshold bracket (`δ = 3 mm`, `m = 3`) | sub-critical `ΔT = 20 K` stays dormant (no onset, `final_tip_x ≤ a₀ + 2 Δx`); super-critical `ΔT = 62 K` initiates after conductive delay and propagates monotonically by `≥ 3 mm` past `a₀` along `y = H/2` (`≥ 60%` of newly damaged points within `\|y − y_mid\| < 1.5 Δx`, `0 < v < c_R`, `max_damage_far < 0.05`) |
| 4 | Analytical onset time & severity scaling (`δ = 3 mm`, `m = 3`) | `t_onset(62 K)` within `35%` of `25.02 µs`; `t_onset(72 K) < t_onset(62 K)` and within `35%` of `18.51 µs` |
| 5 | `δ`-convergence (`m = 3`, `δ = 4.5, 3.0, 2.25 mm`, `ΔT = 62 K`) | all 3 rungs initiate and propagate monotonically (`≥ 3 mm`) at sub-Rayleigh speed; pre-onset `T(x)` L2 error decreases monotonically with `δ`; finest-rung onset error `≤ 25%` (or finest-pair diff `≤ 25%`); damage band width narrows or stays bounded with `δ` |
| 6 | `m`-convergence (`δ = 3.0 mm`, `m = 2, 3, 4`, `ΔT = 62 K`) | all 3 rungs initiate and propagate monotonically (`≥ 3 mm`) at sub-Rayleigh speed; `G₀_measured` error at `m = 4` `≤ 5%`; finest-pair onset-time diff `\|t(m=4) − t(m=3)\| / t(m=3) ≤ 20%` |

## Latest committed run (`x86_64-linux`)

![Thermal-shock fracture convergence summary](plots/thermal_shock_convergence.png)

All **6/6 checks PASS** (recorded in [`thermal_shock_report.json`](thermal_shock_report.json)):

| case | `δ` [mm] | `Δx` [mm] | `m` | `ΔT` [K] | `G₀_meas` [J/m²] (err) | `dt/dt_th` | `T` L2 | `t_onset` [µs] (err) | `final_tip` [mm] | `v` [m/s] | `bw` [mm] | wall [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncracked_62k` | 3.00 | 1.00 | 3 | 62 | 136.38 (+1.02%) | 0.159 | 0.73% | — (`σ_yy` L2 = 3.60%) | — | — | 0.00 | 251.8 |
| `delta_4p5` | 4.50 | 1.50 | 3 | 62 | 136.49 (+1.11%) | 0.106 | 1.20% | 25.80 (+3.13%) | 15.75 | 111.1 | 1.50 | 453.9 |
| `delta_3p0` | 3.00 | 1.00 | 3 | 62 | 136.34 (+0.99%) | 0.159 | 0.71% | 24.88 (−0.55%) | 16.50 | 92.6 | 1.00 | 1668.9 |
| `delta_2p25` | 2.25 | 0.75 | 3 | 62 | 136.28 (+0.95%) | 0.211 | 0.53% | 24.45 (−2.27%) | 16.88 | 107.1 | 0.75 | 5136.7 |
| `m_2` | 3.00 | 1.50 | 2 | 62 | 137.26 (+1.67%) | 0.214 | 2.72% | 34.86 (+39.35%) | 15.75 | 105.3 | 1.50 | 133.3 |
| `m_4` | 3.00 | 0.75 | 4 | 62 | 135.62 (+0.46%) | 0.124 | 2.18% | 25.08 (+0.25%) | 16.88 | 98.7 | 0.75 | 9557.8 |
| `subcrit_20k` | 3.00 | 1.00 | 3 | 20 | 136.34 (+0.99%) | 0.159 | 0.71% | — (dormant) | 11.50 | — | 0.00 | 1660.6 |
| `high_72k` | 3.00 | 1.00 | 3 | 72 | 136.34 (+0.99%) | 0.159 | 0.78% | 21.68 (+17.11%) | 19.50 | 126.8 | 1.00 | 1712.5 |

These results weight conduction by the partial-volume fraction. Without the weight,
the same machine gave a baseline onset of `25.20 µs`, a `T` L2 of `1.38%`, and failed
check 5, because the `δ = 4.5 mm` rung started at `33.18 µs` and advanced only `2.25 mm`.

- **Uncracked thermoelastic field (`uncracked_62k`, `t = 10 µs`):** temperature matches Carslaw–Jaeger to `0.73%` L2 and virial stress `σ_yy` matches `E α (T₀ − T)/(1 − ν)` to `3.60%` L2.
- **Analytical onset & severity scaling:** baseline (`62 K`) initiates at `24.88 µs` vs `25.02 µs` (`-0.55%`); high severity (`72 K`) initiates earlier at `21.68 µs` vs `18.51 µs` (`+17.11%`) and propagates further (`19.50 mm` vs `16.50 mm`); sub-critical (`20 K < ΔT_c = 28.82 K`) stays dormant.
- **`δ`-convergence (`m = 3`):** `T` L2 decreases monotonically (`1.20% → 0.71% → 0.53%`); onset is `25.80 → 24.88 → 24.45 µs` (`1.73%` finest-pair diff, `-2.27%` vs analytical); damage band width narrows with `δ` (`1.50 → 1.00 → 0.75 mm`).
- **`m`-convergence (`δ = 3.0 mm`):** discrete Griffith energy converges (`+1.67% → +0.99% → +0.46%`); onset is `34.86 → 24.88 → 25.08 µs` (`0.80%` finest-pair diff). `T` L2 is not monotone in `m` (`2.72% → 0.71% → 2.18%`); no check covers this.

## Where this test is weak

- **The real toughness is not the stated `135 J/m²`:** `s₀` comes from `G₀ = (9/5) K δ s₀²`, which holds only at `ν = ¼`. At `ν = 0.22` the toughness of a slowly growing crack is about 9 to 12 % higher. The Griffith check uses the same relation and cannot show this. The analytical onset times use `135 J/m²`.
- **Scaled thermal diffusivity (`κ = 3.00 m²/s`) and viscous damping (`γ = 3.0e4 s⁻¹`):** physical glass has `κ ≈ 5e-7 m²/s`, which would require `O(10⁹)` explicit mechanical steps. Scaling `κ` keeps the thermal-to-acoustic timescale ratio at `t_th / t_ac(W) = 7.7` (`t_onset / t_ac(W) ≈ 3.0–4.0`), so mild residual quench acoustic waves (`~4%` in `σ_yy`) are still present at `t = 10 µs` and contribute to the `+17.1%` onset lag on `high_72k` (where `t_onset* = 18.5 µs` is only `3.0 t_ac`).
- **Three rungs per ladder** is the minimum to observe convergence and does not guard against a single outlier rung.
- **Periodic-edge weight function approximation:** `reference.py` scales the exact semi-infinite periodic-strip weight function (`Tada, Paris & Irwin §4.10`) by the Bowie / Benthem–Koiter free-edge factor `g_per(a/H)` rather than solving a full 2-D finite-width BEM/FEM thermoelastic elasticity problem for `a/W = 1/3`; finite back-face magnification at `W = 36 mm` is not included.
- **Discrete onset definition (`d_ahead ≥ 0.25`):** defining initiation at the first lattice point strictly ahead of `a₀` reaching `damage ≥ 0.25` introduces an `O(Δx)` quantization offset relative to the continuum Griffith onset `K_I = K_Ic`.
- **Single-process only:** multi-rank MPI invariance of coupled thermal-shock fracture is not exercised by this gate (elastic/thermal/thermo-mechanical MPI invariance are gated separately in `pd_state_mpi_invariance`, `pd_thermal_mpi_invariance`, and `pd_thermomech_mpi_invariance`).
- **Constant thermal conductivity `k` and adiabatic crack faces:** `k(T)` temperature dependence is not exercised simultaneously with fracture here, and broken bonds are automatically adiabatic (no radiative/convective heat transfer across open crack faces).

## Running it

```bash
python3 examples/pd_thermal_shock_fracture/sweep.py
```

Individual cases or groups can be run concurrently and merged:

```bash
python3 examples/pd_thermal_shock_fracture/sweep.py --group delta
python3 examples/pd_thermal_shock_fracture/sweep.py --group m
python3 examples/pd_thermal_shock_fracture/sweep.py --group checks
python3 examples/pd_thermal_shock_fracture/sweep.py --analyze-only
```

Re-render [`plots/thermal_shock_convergence.png`](plots/thermal_shock_convergence.png) from [`thermal_shock_report.json`](thermal_shock_report.json) without re-running simulations:

```bash
python3 examples/pd_thermal_shock_fracture/sweep.py --plot-only
```
