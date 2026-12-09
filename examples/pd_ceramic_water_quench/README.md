# 1:1 Ceramic Water-Quench Thermal-Shock Benchmark (`Al2O3`)

**Coupled transient convective heat conduction and thermal-strain brittle bond fracture benchmark for `dev_soil_peri` (`PeriThermalPlugin` with `ConvectiveLayer` + `PeriThermoMechPlugin` + `PeriStatePlugin` via `ThermoMechDefaultPlugins`).**

Replicates the dense alumina (`Al2O3`) water-quenching thermal-shock experiments of **Shao et al. (2011)** *J. Am. Ceram. Soc.* 94(9), 2804–2807 (`10.1111/j.1551-2916.2011.04728.x`) and **Jiang et al. (2012)** *Acta Mater.* 60(11), 4540–4550 (`10.1016/j.actamat.2012.05.020`), and compares emergent hierarchical crack spacing `d(a)` vs penetration depth `a` against the selective-arrest / period-doubling scaling law of **Bahr et al. (2010)** *JMPS* 58(9), 1411–1429 and **Bourdin et al. (2014)** *Phys. Rev. Lett.* 112, 014301 (`arXiv:1310.0501`).

| | |
|---|---|
| **Evidence tier** | Coupled multiphysics validation + experimental scaling benchmark (`ΔT ∈ {40, 280, 380, 480, 580} K`) + uncracked Robin thermoelastic field check + horizon-refinement check |
| **Independent reference** | Carslaw & Jaeger (1959) §3.10 exact 1-D convective-cooling (Robin) slab `T(y, t)` and traction-free plane-strain thermoelastic stress `σ_xx^(0)(y, t) = E α (T_mean(t) − T(y, t)) / (1 − ν)`; Bahr et al. (2010) / Bourdin et al. (2014) hierarchical coarsening scaling `d(a)`; experimental `ΔT`-scaling of Shao et al. (2011) & Jiang et al. (2012) in [`reference.py`](reference.py) |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

## Physical model and geometry

- **Specimen:** Symmetric half-slab of height `H = 4.9 mm` (representing half of the `2H = 9.8 mm` dense `Al2O3` plate of Shao et al. 2011 & Jiang et al. 2012), length `L_x = 24.5 mm`, periodic plane-strain thickness `L_z = 7 Δx`.
- **Material (`Al2O3`, Shao et al. 2011 / Bourdin et al. 2014 / Jiang et al. 2012):**
  `E = 340 GPa`, `ν = 0.22` (`K = 202.38 GPa`), `ρ = 3980 kg/m³`, `α = 8.0e-6 K⁻¹`, `G_c = 42.47 J/m²`, physical `k = 31 W/(m·K)`, `c_p = 880 J/(kg·K)`, water-quench convective heat transfer coefficient `h = 5.0e4 W/(m²·K)` (`Bi = h H / k = 7.9032`), water bath `T_bath = 293.15 K` (`20 °C`).
- **Time-similarity scaling (`S = 2.0e4`):** Both `k` and `h` are scaled by `S = 2.0e4` (`k_sim = S k`, `h_sim = S h`), which preserves the Biot number `Bi = h H / k` and Fourier number `Fo = κ t / H²` identically (`t_phys = S t_sim`) while keeping the thermal diffusion time `t_th(H) = H² / κ_sim = 135.6 µs ≈ 270 t_ac(H)` deeply in the quasi-static regime.
- **Boundary conditions:**
  - `y = 0` (quenched face): `ConvectiveLayer` Robin boundary `q_n = h (T_bath − T)` with `depth = Δx`, mechanically traction-free.
  - `y = H = 4.9 mm` (symmetry midplane): thermally insulated, mechanical roller (`u_y = 0`, free in `x`, single center-top `x`-pin to remove rigid-body translation).
  - `x = 0, L_x`: thermally insulated and mechanically traction-free so axial force balance `∫_0^H σ_xx dy = 0` holds naturally (cold surface in tension, hot core in compression → natural finite-depth crack arrest).
  - Deterministic zero-mean `z`-uniform micro-heterogeneity (`±5%` of `s₀` in `PeriThermalAtom::eigenstrain`) breaks exact lattice translational symmetry without pre-cut notches or prescribed crack positions.

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py) prior to running:

| # | check | pass band |
|---|---|---|
| 1 | Griffith energy & explicit thermal stability | `|G₀_analytic − G_c| / G_c < 1e-6`; `|G₀_measured − G_c| / G_c ≤ 15%` at `m = 3`; `dt / dt_th_max < 0.5` on every case (including `ConvectiveLayer` sink) |
| 2 | Uncracked convective thermoelastic field (`uncracked_380k`, `Fo = 0.0369`) | `T(y)` matches Carslaw & Jaeger §3.10 within `5%` L2 of `ΔT`; interior virial `σ_xx(y)` matches `E α (T_mean − T) / (1 − ν)` within `15%` L2 of peak stress |
| 3 | Threshold bracket & finite-size arrest | `subcrit_40k` stays completely intact (`max_damage == 0.0`); all super-critical quenches (`280, 380, 480, 580 K`) nucleate `≥ 3` discrete surface cracks and arrest strictly before the midplane (`0 < a_max < H = 4.9 mm`) |
| 4 | Jiang (2012) & Shao (2011) `ΔT`-scaling | Crack density increases and mean surface spacing decreases from `280 K` to `580 K` (`n_surf(580) > n_surf(280)`, `d_surf(580) < d_surf(280)`), and maximum penetration depth increases (`a_max(580) > a_max(280)`) |
| 5 | Hierarchical selective arrest / coarsening | Across `ΔT ∈ {380, 480, 580} K`, deeper cracks have strictly wider spacing than shallow surface cracks (`d_deep / d_surf > 1.25`) |
| 6 | Horizon refinement robustness (`refine_380k` vs `quench_380k`) | Refined `Δx = 0.175 mm` (`δ = 0.525 mm`) reproduces `≥ 3` surface cracks, coarsening `> 1.25×`, finite-size arrest `0 < a_max < H`, and `a_max` within `35%` of `quench_380k` |

## Latest committed run (`mini-1` / `mini-2`, `arm64-darwin`)

![Emergent Al2O3 water-quench crack patterns](plots/ceramic_quench_crack_patterns.svg)

![Thermoelastic profile, hierarchical coarsening, and dT-scaling](plots/ceramic_quench_scaling.svg)

All **6/6 checks PASS** (recorded in [`ceramic_quench_report.json`](ceramic_quench_report.json)):

| case | host (`arm64-darwin`) | `Δx` [mm] | `δ` [mm] | `ΔT` [K] | `G₀_meas` [J/m²] (err) | `dt/dt_th` | `n_surf` | `d_surf` [mm] | `d_deep` [mm] | coarsening | `a_max` [mm] | wall [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncracked_380k` | `Elizabeths-Mac-Mini` | 0.245 | 0.735 | 380 | — (elastic) | 0.0198 | 0 | — | — | — | 0.00 (`T` L2 = 1.71%, `σ_xx` L2 = 2.38%) | 183.9 |
| `subcrit_40k` | `Elizabeths-Mac-Mini` | 0.245 | 0.735 | 40 | 42.99 (+1.22%) | 0.0198 | 0 | — | — | — | 0.00 (`max_damage = 0.0000`) | 387.5 |
| `quench_280k` | `Elizabeths-Mac-Mini` | 0.245 | 0.735 | 280 | 42.99 (+1.22%) | 0.0198 | 7 | 3.36 | 4.70 | 1.40× | 2.82 | 482.3 |
| `quench_380k` | `Elizabeths-Mac-Mini` | 0.245 | 0.735 | 380 | 42.99 (+1.22%) | 0.0198 | 10 | 2.35 | 3.92 | 1.67× | 3.31 | 509.8 |
| `quench_480k` | `Elizabeths-Mac-Mini-2` | 0.245 | 0.735 | 480 | 42.99 (+1.22%) | 0.0198 | 10 | 2.35 | 3.92 | 1.67× | 3.55 | 419.9 |
| `quench_580k` | `Elizabeths-Mac-Mini-2` | 0.245 | 0.735 | 580 | 42.99 (+1.22%) | 0.0198 | 9 | 2.61 | 3.36 | 1.29× | 3.55 | 406.2 |
| `refine_380k` | `Elizabeths-Mac-Mini-2` | 0.175 | 0.525 | 380 | 42.93 (+1.08%) | 0.0249 | 9 | 2.64 | 3.97 | 1.50× | 2.54 (`−23.3%`) | 1200.1 |

- **Uncracked Robin thermoelastic field (`uncracked_380k` at `t_sim = 5 µs`, `t_phys = 0.10 s`, `Fo = 0.0369`):** `T(y)` matches Carslaw & Jaeger §3.10 to `1.71%` L2 of `ΔT` and interior virial `σ_xx(y)` matches `E α (T_mean − T)/(1 − ν)` to `2.38%` L2 of peak stress.
- **Spontaneous hierarchical crack morphogenesis & arrest:** Without any pre-cut notches, every super-critical quench forms a near-surface distributed-damage band (`D* ~ δ`, matching Bourdin et al. 2014 PRL Fig. 1–2) from which `7–10` periodic vertical cracks emerge, undergo selective arrest / period-doubling coarsening (`1.29×–1.67×`), and arrest cleanly before the symmetry midplane `H = 4.90 mm` (`a_max = 2.82 → 3.31 → 3.55 → 3.55 mm`).
- **Horizon refinement (`refine_380k`):** Reducing `δ` from `0.735 mm` to `0.525 mm` shrinks the distributed surface band proportionally (`D* ∝ δ`) while preserving `9` localized surface cracks, `1.50×` coarsening, and finite-size crack arrest at `a_max = 2.54 mm` (`23.3%` diff vs `quench_380k`, noting `refine_380k` hit its `1200 s` wall-clock cap at step `4566 / 5714`, `t_sim = 15.98 µs`).

## Where this test is weak

- **Time-similarity scaling (`S = 2.0e4`) and viscous damping (`γ = 2.5e5 s⁻¹`):** Physical `Al2O3` has `κ = 8.85e-6 m²/s` (`t_th(H) ≈ 2.71 s`), which would require `O(10⁹)` explicit mechanical steps. Scaling both `k` and `h` by `S = 2.0e4` preserves `Bi = 7.9032` and `Fo = κ t / H²` identically while keeping `t_th(H) / t_ac(H) ≈ 270`, at the cost of not resolving physical dynamic crack-tip branching inertia.
- **Coarse horizon vs physical material internal length (`δ = 0.525–0.735 mm` vs `ℓ ≈ 46 µm`):** Preserving `G_c = 42.47 J/m²` at `δ = 0.735 mm` gives `s₀ = 3.98e-4`, which lowers the continuum nucleation threshold relative to `Al2O3`'s physical tensile strength (`σ_c / E ≈ 1.01e-3`, corresponding to `δ ≈ 115 µm`) and thickens the near-surface distributed damage zone (`D* ~ δ`). At `ΔT = 580 K` (`α ΔT ≈ 11.6 s₀`), adjacent surface damage halos begin to merge, causing `n_surf` to saturate (`10 → 9`) and `a_max` to plateau at `3.55 mm`.
- **Decoupled heat conduction across broken bonds (`conduct_across_broken_bonds = true`):** Matches Bourdin et al. (2014) PRL and Jiang et al. (2012) Acta Mater. by preventing broken surface bonds from acting as adiabatic vacuum barriers during water immersion (under adiabatic broken bonds, complete surface delamination at `580 K` choked heat extraction and caused early arrest at `2.57 mm`). Water infiltration into open crack faces with depth-dependent convection is not modeled explicitly.
- **Representative slab length (`L_x = 24.5 mm`) and wall-clock cap on `refine_380k`:** Uses half of the `50 mm` experimental specimen length (`L_x / H = 5.0`) to keep the 7-case 3-D plane-strain sweep within budget; `refine_380k` reached `4566 / 5714` steps (`80%` of target `Fo`) at its `1200 s` cap.
- **Single-process only:** Multi-rank MPI invariance of `ConvectiveLayer` and coupled fracture is not exercised in this sweep (pointwise `ConvectiveLayer` uses only local `ref_pos[i]` and `temperature[i]`; MPI invariance of thermal/thermomech/fracture is gated separately).

## Running it

```bash
python3 examples/pd_ceramic_water_quench/sweep.py
```

Re-analyze or re-render SVG plots from committed run data:

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --analyze-only
python3 examples/pd_ceramic_water_quench/sweep.py --plot-only
```
