# 1:1 Ceramic Water-Quench Thermal-Shock Benchmark (`Al2O3`)

**Coupled transient convective heat conduction and thermal-strain brittle bond fracture benchmark for `dev_soil_peri` (`PeriThermalPlugin` with `ConvectiveLayer` + `PeriThermoMechPlugin` + `PeriStatePlugin` via `ThermoMechDefaultPlugins`).**

Models the dense alumina (`Al2O3`) water-quenching thermal-shock experiments of **Shao et al. (2011)** *J. Am. Ceram. Soc.* 94(9), 2804–2807 (`10.1111/j.1551-2916.2011.04728.x`) and **Jiang et al. (2012)** *Acta Mater.* 60(11), 4540–4550 (`10.1016/j.actamat.2012.05.020`), and checks the emergent hierarchical crack network qualitatively against the selective-arrest / period-doubling picture of **Bahr et al. (2010)** *JMPS* 58(9), 1411–1429 and **Bourdin et al. (2014)** *Phys. Rev. Lett.* 112, 014301 (`arXiv:1310.0501`).

| | |
|---|---|
| **Evidence tier** | Coupled multiphysics validation. Analytic checks: uncracked Robin thermoelastic field, with `δ`- and `m`-convergence of that field and of the `ConvectiveLayer` BC itself (1-D unit tests). Fracture: `δ`- and `m`-refinement at matched physical time. Comparison with the Shao (2011) / Jiang (2012) experiments is **qualitative only**: no measured crack spacing or depth is compared (see [Experimental comparison](#experimental-comparison-withheld)). |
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

Every band is stated in [`sweep.py`](sweep.py) (gates) or in
`crates/soil_peri_thermal/src/plugin.rs` (Robin BC unit tests) and was fixed
before the runs reported here. Gates 1–6 keep the bands of the previous
revision unchanged. Gate 6 gained a matched-time precondition, and gates 7 and 8
are new.

| # | check | pass band |
|---|---|---|
| 1 | Griffith energy & explicit thermal stability | `|G₀_analytic − G_c| / G_c < 1e-6`; `|G₀_measured − G_c| / G_c ≤ 15%`; `dt / dt_th_max < 0.5` on every case (including `ConvectiveLayer` sink) |
| 2 | Uncracked convective thermoelastic field (`uncracked_380k`, `Fo = 0.0369`) | `T(y)` matches Carslaw & Jaeger §3.10 within `5%` L2 of `ΔT`; interior virial `σ_xx(y)` matches `E α (T_mean − T) / (1 − ν)` within `15%` L2 of peak stress |
| 3 | Threshold bracket & finite-size arrest | `subcrit_40k` stays completely intact (`max_damage == 0.0`); all super-critical quenches (`280, 380, 480, 580 K`) nucleate `≥ 3` discrete surface cracks and arrest strictly before the midplane (`0 < a_max < H = 4.9 mm`) |
| 4 | Qualitative `ΔT` trend (Shao 2011 / Jiang 2012 direction only) | `n_surf(580) > n_surf(280)`, `d_surf(580) < d_surf(280)`, `a_max(580) > a_max(280)`. This checks the **direction** of the trend only. No measured spacing or depth is compared. |
| 5 | Hierarchical selective arrest / coarsening | Across `ΔT ∈ {380, 480, 580} K`, `d_deep / d_surf > 1.25` |
| 6 | `δ`-refinement of fracture at **matched physical time** (`refine_380k`, `dx = 0.175 mm`, vs `quench_380k`, `dx = 0.245 mm`, both `m = 3`) | Both runs must finish their planned steps and end within one `dt` of `t_sim = 20 µs`, otherwise **WITHHELD**. Then: refined `n_surf ≥ 3`, coarsening `> 1.25×`, `0 < a_max < H`, `a_max` within `35%` of `quench_380k` |
| 7 | Uncracked Robin field under `δ`- and `m`-refinement | Every case within the gate-2 bands. At `m = 3`, `δ = 0.735 → 0.525 → 0.3675 mm`: `T` **and** `σ_xx` L2 errors strictly decrease. At fixed `δ = H/6 = 0.817 mm`, `m = 3 → 4`: `T` L2 error does not increase. |
| 8 | `m`-refinement of fracture at matched physical time (`mref4_380k`, `m = 4`, vs `mref3_380k`, `m = 3`, both `δ = H/6 = 0.817 mm`) | Same criteria as gate 6 |

The `m`-pair uses `δ = H/6` rather than the production `δ = 0.735 mm`. At
`δ = 0.735 mm`, `H/dx = 6.67 m` is an integer only when `m` is a multiple of 3,
and `m = 6` is out of reach on this budget. At `δ = H/6`, `H/dx = 18` (`m = 3`)
and `24` (`m = 4`) exactly.

### `ConvectiveLayer` Robin BC: `δ`- and `m`-convergence (unit tests)

These tests are in `crates/soil_peri_thermal/src/plugin.rs`. They use a 1-D
bond-based slab with the Robin face at `x = 0` (`ConvectiveLayer`, depth `= dx`)
and an insulated face at `x = 1`, with `Bi = 2` and `Fo = 0.3`. The reference is
the exact Carslaw & Jaeger §3.10 series. The error is the RMS over points,
divided by `T0 − T_inf`.

| test | runs | result | band | status |
|---|---|---|---|---|
| `convective_layer_robin_converges_under_delta_refinement` | `m = 3`, `n = 25, 50, 100, 200` (`δ = 3/n`) | L2 `8.54e-3 → 4.57e-3 → 2.38e-3 → 1.21e-3`; observed order `0.90, 0.94, 0.97` | strictly decreasing, order `≥ 0.7` | **PASS** |
| `convective_layer_robin_converges_under_m_refinement` | `δ = 0.06`, `m = 3, 6, 12` vs `m = 24` reference | RMS difference to `m = 24`: `3.04e-2 → 2.33e-2 → 1.37e-2` (observed orders `0.38`, `0.76`). L2 vs Carslaw–Jaeger: `4.57e-3, 3.56e-3, 1.25e-2` | difference strictly decreasing; each `m ∈ {3, 6, 12}` `< 2.5%` | **PASS** |
| `convective_layer_cools_slab_and_matches_carslaw_jaeger_robin` (existing) | `m = 3`, `n = 50` | L2 `4.57e-3` | `< 2.5%` | **PASS** |

**Weakness found by the `m` test:** at fixed `δ`, the error against the
*local* solution grows with `m`. At `m = 24` the error is `2.61%`, outside the
`2.5%` single-resolution band. The `m = 24` run is the reference, not a banded
case, so the test still passes, but the trend is real. The layer depth is tied
to `dx`, so as `m → ∞` at fixed `δ` the whole convective sink collapses into a
layer much thinner than the horizon. The nonlocal conduction cannot feed that
layer, and the face is under-cooled. Under `δ`-refinement at fixed `m` (the
production use) the layer and the horizon shrink together, and the BC converges
at first order. Tying the layer depth to `δ` would probably fix the `m`
behaviour, but that is a library change and is recorded as a follow-up, not
made here.

## Latest committed run

{RESULTS}

## Experimental comparison (WITHHELD)

No measured crack spacing or penetration depth from Shao et al. (2011) or
Jiang et al. (2012) is compared here. The tabulated experimental numbers were
not available for this revision:

- Neither primary paper is in the literature collection used by the fleet.
- Bourdin et al. (2014) (`arXiv:1310.0501v2`, read in full) gives the
  experiment as a `1 mm × 9.8 mm × 50 mm` slab at `ΔT = 380 °C` only
  ([8, Fig. 5(d)] there). Its experimental spacing-vs-depth data appear only
  as a plot (Fig. 1(c)), with no tabulated values. No `ΔT`-dependence of
  measured spacing or depth is reported there.
- Jiang et al. (2012) is cited there without numbers.

Reading values off the plot would be digitising, not a source, so it was not
done. Gate 4 therefore checks only the direction of the `ΔT` trend, and gate 5
checks only that coarsening exists. Neither is a quantitative replication.

There is also a model-form difference. Bourdin et al. treat the `1 mm`-thick
slab as 2-D **plane stress**, quenched through its thin faces. This benchmark
uses a periodic **plane-strain** strip of thickness `(2m + 1) Δx`. Even with
digitised data, absolute spacings would carry that modelling offset.

## Limitations and honest weaknesses

- **No quantitative experimental replication** (see above).
- **`ConvectiveLayer` is not `m`-consistent at fixed `δ`** (see the unit-test
  section above). The benchmark uses `m = 3`, where the uncracked field is
  within `1.3–1.9%` (`T`) of Carslaw & Jaeger.
- **`σ_xx` under `δ`-refinement:** see gate 7. The interior virial-stress error
  is dominated by the discrete virial at the free surface and at the insulated
  midplane, not by the temperature field.
- **Fracture refinement is a robustness check, not convergence.** Crack
  networks from a heterogeneous (`±5%` eigenstrain noise) brittle PD lattice do
  not converge pointwise under refinement. Gates 6 and 8 check statistics
  (count, coarsening, depth) at matched time, with bands fixed before the runs.
- **Near-surface distributed-damage zone at high `ΔT`:** On the `dx = 0.245 mm`
  (`δ = 0.735 mm`) lattice, the near-surface distributed-damage zone (`> 60%`
  damaged width) deepens with `ΔT` (up to `~2.08 mm` at `580 K`). Adjacent
  surface cracks partly merge (`n_surf = 9` at `580 K` vs `10` at `380–480 K`),
  and the measured coarsening ratio drops to `1.29×`.
- **Constant properties and time-similarity scaling:** Both `k` and `h` are
  scaled by `S = 2.0e4`, which preserves `Bi` and `Fo` in the quasi-static
  regime `t_th(H) ≈ 270 t_ac(H)`. `h = 5.0e4 W/(m²·K)` is constant, and the
  `Al2O3` properties are temperature-independent. There is no boiling-curve
  `h(T)` and no `k(T)`.
- **Heat conduction across broken bonds:** `conduct_across_broken_bonds = true`
  models fluid-filled or closed cracks that still conduct heat, not insulating
  vacuum cracks.
- **Mixed hosts:** see the per-case table. Some refinement cases ran on
  `elizabeth-hpc` (`x86_64-linux`) because both Macs had no free slot. Wall
  times from different hosts are not comparable.

## Running it

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --jobs 4          # all 13 cases, 4 at a time
python3 examples/pd_ceramic_water_quench/sweep.py --group converge  # uncracked delta/m refinement
python3 examples/pd_ceramic_water_quench/sweep.py --group mrefine   # fracture m-refinement pair
```

Re-render the SVG plots from the committed report (`ceramic_quench_report.json`):

```bash
python3 examples/pd_ceramic_water_quench/sweep.py --plot-only
```

`--analyze-only` re-evaluates the gates from per-case run logs
(`runs/<case>.log`, `runs/<case>_meta.json`). The repo `.gitignore` excludes
`*.log` and these JSON files, so they exist only after a local sweep. On a clean
checkout `--analyze-only` reports every case as missing and overwrites
`ceramic_quench_report.json`. The committed report and field/profile CSVs are
the record.

The Robin BC convergence unit tests run with the workspace tests:

```bash
cargo test -p soil_peri_thermal --lib convective_layer -- --nocapture
```

**Full-suite runtime:** `examples/ci_validation.py --suite full` runs this
sweep serially (`--jobs 1`). With the refinement cases this is several hours of
single-core time (the longest case, `mref4_380k`, is about an hour on an M-series
Mac), well over that driver's default `PERI_CI_BENCH_TIMEOUT=3600`. Set
`PERI_CI_BENCH_TIMEOUT=0` for the full suite. The default smoke suite does not
include this benchmark.
