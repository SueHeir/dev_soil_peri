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

**Overall: PASS (6/6 gates)** — run on `Elizabeths-Mac-Mini` and `Elizabeths-Mac-Mini-2` (`arm64-darwin`, single-process `--no-default-features --features precision-double`). Full machine-readable output is committed in [`ceramic_quench_report.json`](ceramic_quench_report.json), with final mid-thickness field and profile CSVs in [`runs/`](runs/).

**Reproducibility check (2026-12-09):** I reran `uncracked_380k`, `subcrit_40k`, `quench_280k` and `quench_380k` on a loaded `Elizabeths-Mac-Mini-2`. All four finished their full step counts and wrote mid-thickness field CSVs byte-identical to the committed ones. `quench_480k` and `quench_580k` were not rerun because no Mac slot was free in time. For `refine_380k`, see the gate 6 load caveat under Limitations. Under that load `quench_380k` took `833.9 s` of its `900 s` cap, so a busier host could also truncate the fixed-step cases.

### Gate results

| # | check | result | status |
|---|---|---|---|
| 1 | Griffith energy & explicit thermal stability | `G₀_analytic = 42.47 J/m²` (exact), `G₀_measured = 42.99 J/m²` (`+1.22%` at `dx = 0.245 mm`) / `42.93 J/m²` (`+1.08%` at `dx = 0.175 mm`, band `≤ 15%`); `dt / dt_th_max = 0.0198` (`dx = 0.245 mm`) / `0.0249` (`dx = 0.175 mm`, band `< 0.5`) | **PASS** |
| 2 | Uncracked convective thermoelastic field (`uncracked_380k`, `Fo = 0.0369`) | `T(y)` L2 error `1.71%` (band `≤ 5%`); interior virial `σ_xx(y)` L2 error `2.38%` of `648.2 MPa` peak (band `≤ 15%`) | **PASS** |
| 3 | Threshold bracket & finite-size arrest | `subcrit_40k` intact (`max_damage = 0.0000`); all four super-critical quenches nucleate `7–10` discrete cracks and arrest strictly before midplane (`a_max = 2.82–3.55 mm < 4.90 mm`) | **PASS** |
| 4 | Jiang (2012) & Shao (2011) `ΔT`-scaling | `n_surf = [7, 10, 10, 9]`, `d_surf = [3.36, 2.35, 2.35, 2.61] mm`, `a_max = [2.82, 3.31, 3.55, 3.55] mm` (`n_surf(580) > n_surf(280)`, `d_surf(580) < d_surf(280)`, `a_max(580) > a_max(280)`) | **PASS** |
| 5 | Hierarchical selective arrest / coarsening | `d_deep / d_surf = 1.67×` (`380 K`), `1.67×` (`480 K`), `1.29×` (`580 K`) (and `1.40×` at `280 K`; band `> 1.25×`) | **PASS** |
| 6 | Horizon refinement robustness (`refine_380k` vs `quench_380k`) | `dx = 0.175 mm` (`δ = 0.525 mm`): `n_surf = 11`, `d_surf = 2.16 mm`, `d_deep = 3.40 mm` (`1.57×` coarsening), `a_max = 2.54 mm` vs `3.31 mm` (`23.3%` diff, band `≤ 35%`) | **PASS** |

### Per-case summary

| case | `ΔT` [K] | `dx` [mm] | steps | stop reason | host (`arm64-darwin`) | wall [s] | `n_surf` | `d_surf` [mm] | `d_deep` [mm] | coarsening | `a_max` [mm] |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| `uncracked_380k` | 380 | 0.245 | 1200 | `steps_completed` | `Elizabeths-Mac-Mini` | 183.8 | 0 | — | — | 1.00× | 0.00 |
| `subcrit_40k` | 40 | 0.245 | 2500 | `steps_completed` | `Elizabeths-Mac-Mini` | 413.4 | 0 | — | — | 1.00× | 0.00 |
| `quench_280k` | 280 | 0.245 | 4000 | `steps_completed` | `Elizabeths-Mac-Mini` | 600.2 | 7 | 3.36 | 4.70 | 1.40× | 2.82 |
| `quench_380k` | 380 | 0.245 | 4000 | `steps_completed` | `Elizabeths-Mac-Mini` | 577.8 | 10 | 2.35 | 3.92 | 1.67× | 3.31 |
| `quench_480k` | 480 | 0.245 | 4000 | `steps_completed` | `Elizabeths-Mac-Mini-2` | 550.1 | 10 | 2.35 | 3.92 | 1.67× | 3.55 |
| `quench_580k` | 580 | 0.245 | 4000 | `steps_completed` | `Elizabeths-Mac-Mini-2` | 564.9 | 9 | 2.61 | 3.36 | 1.29× | 3.55 |
| `refine_380k` | 380 | 0.175 | 3906 | `wall_clock_cap` | `Elizabeths-Mac-Mini-2` | 1200.3 | 11 | 2.16 | 3.40 | 1.57× | 2.54 |

### Plots

- [`plots/ceramic_quench_crack_patterns.svg`](plots/ceramic_quench_crack_patterns.svg) — emergent hierarchical crack patterns across `ΔT ∈ {280, 380, 480, 580} K`.
- [`plots/ceramic_quench_scaling.svg`](plots/ceramic_quench_scaling.svg) — (a) uncracked Robin `T(y)` vs Carslaw & Jaeger §3.10, (b) hierarchical spacing `d(a)` vs depth `a` against Bahr (2010) / Bourdin (2014), and (c) surface spacing and max penetration depth vs quench `ΔT`.

## Limitations and honest weaknesses

- **Wall-clock cap on `refine_380k`:** At `dx = 0.175 mm` (`27,440` points), `refine_380k` reached its `1200 s` wall-clock cap at `3906 / 5714` steps (`t_sim = 13.67 µs` vs `20.0 µs` for the `dx = 0.245 mm` cases), which accounts for part of its shallower `a_max = 2.54 mm` relative to `quench_380k` (`3.31 mm`, `23.3%` diff).
- **Gate 6 depends on host load:** `refine_380k` stops on wall-clock time rather than a step count, so its end state depends on how busy the Mac is. A 2026-12-09 rerun on a loaded `Elizabeths-Mac-Mini` (other fleet jobs in all slots) reached `4288 / 5714` steps instead of the committed `3906`. The crack network changed from `n_surf = 11`, `1.57×` coarsening, `a_max = 2.54 mm` to `n_surf = 14`, `2.00×`, `a_max = 2.89 mm` (`12.7%` vs `quench_380k`). Gate 6 would still pass on those numbers, but its reported values are not reproducible bit-for-bit. A fixed step budget, rather than a wall-clock cap, would make the gate deterministic.
- **Near-surface distributed-damage zone at high `ΔT`:** On the `dx = 0.245 mm` (`δ = 0.735 mm`) lattice, the near-surface distributed-damage zone (`> 60%` damaged width) deepens with `ΔT` (up to `~2.08 mm` at `580 K`), slightly merging adjacent surface cracks (`n_surf = 9` at `580 K` vs `10` at `380–480 K`) and moderating the measured coarsening ratio to `1.29×`. Refining `δ` narrows this surface zone (`0.79 mm` at `dx = 0.175 mm` vs `1.35 mm` at `dx = 0.245 mm` for `380 K`).
- **Constant properties and time-similarity scaling:** Both `k` and `h` are scaled by `S = 2.0e4` (preserving `Bi` and `Fo` in the quasi-static regime `t_th(H) ≈ 270 t_ac(H)`) with constant `h = 5.0e4 W/(m²·K)` and temperature-independent `Al2O3` properties rather than a boiling-curve `h(T)` or `k(T)`.
- **Heat conduction across broken bonds:** `conduct_across_broken_bonds = true` models fluid-filled/closed-crack thermal transport across broken mechanical bonds rather than insulating vacuum cracks.

## Running it

```bash
python3 examples/pd_ceramic_water_quench/sweep.py
```

Re-render the SVG plots from the committed report (`ceramic_quench_report.json`):

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --plot-only
```

Re-evaluate the gates from per-case run logs (`runs/<case>.log` and
`runs/<case>_meta.json`, written by a full sweep):

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --analyze-only
```

`--analyze-only` parses the per-case logs, not the committed field CSVs. On a
checkout without those logs it reports every case as `missing` and `0/6`, and
it overwrites `ceramic_quench_report.json`, so run the full sweep first.

**Full-suite runtime:** `examples/ci_validation.py --suite full` runs this
sweep serially (about 4,090 s of simulation wall-clock on the committed run),
which exceeds that driver's default `PERI_CI_BENCH_TIMEOUT=3600`. Set
`PERI_CI_BENCH_TIMEOUT=7200` (or `0`) for the full suite. The default smoke
suite does not include this benchmark.
