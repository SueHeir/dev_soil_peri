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

## Latest committed run

*(Populated after sweep completes.)*

## Running it

```bash
python3 examples/pd_ceramic_water_quench/sweep.py
```

Re-analyze or re-render SVG plots from committed run data:

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --analyze-only
python3 examples/pd_ceramic_water_quench/sweep.py --plot-only
```
