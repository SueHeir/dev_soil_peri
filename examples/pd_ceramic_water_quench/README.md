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

Full 13-case sweep, 2026-12-09, regenerated from scratch on the rebased branch.
Cases were split across both Mac minis (`--jobs 4` on `mini-2`, `--jobs 9` on
`mini-1`), one single-threaded process per case, built with
`--no-default-features --features precision-double`. Every case ran its full
planned step count (`stop_reason = steps_completed`). No case hit its
wall-clock cap. Record: [`ceramic_quench_report.json`](ceramic_quench_report.json),
per-case field and profile CSVs in [`runs/`](runs/).

**Overall: 7 / 8 gates PASS, gate 7 FAIL.**

| # | status | result |
|---|---|---|
| 1 | **PASS** | `G₀_measured` error `+1.22%` (`δ = 0.735 mm`), `+1.08%` (`0.525 mm`), `+1.28%` (`0.817 mm`, `m = 3`), `+0.74%` (`0.817 mm`, `m = 4`); `G₀_analytic` exact. `dt / dt_th_max = 0.015–0.034` on every case |
| 2 | **PASS** | `uncracked_380k`: `T` L2 `1.71%` (band `5%`), interior `σ_xx` L2 `2.38%` (band `15%`), peak `σ_xx = 648 MPa` |
| 3 | **PASS** | `subcrit_40k` `max_damage = 0.0`; `n_surf = 7, 10, 10, 9`, `a_max = 2.82, 3.31, 3.55, 3.55 mm` (`< H = 4.9 mm`) at `ΔT = 280, 380, 480, 580 K` |
| 4 | **PASS** | `n_surf 7 → 9`, `d_surf 3.36 → 2.61 mm`, `a_max 2.82 → 3.55 mm` from `280` to `580 K`. The trend is not monotone in between: `d_surf` is `2.35 mm` at `380` and `480 K` and rises to `2.61 mm` at `580 K` |
| 5 | **PASS** | coarsening `d_deep / d_surf = 1.67×, 1.67×, 1.29×` at `380, 480, 580 K` (band `> 1.25×`) |
| 6 | **PASS** | matched `t_sim = 19.999` vs `20.000 µs`. `refine_380k` (`dx = 0.175 mm`): `n_surf = 15`, `d_surf = 1.59 mm`, coarsening `2.50×`, `a_max = 3.24 mm`. `quench_380k`: `n_surf = 10`, `d_surf = 2.35 mm`, `1.67×`, `a_max = 3.31 mm`. `a_max` diff `2.1%` (band `35%`) |
| 7 | **FAIL** | see below |
| 8 | **PASS** | matched `t_sim = 20.000 µs`. `mref4_380k` (`m = 4`): `n_surf = 9`, `d_surf = 2.63 mm`, `1.80×`, `a_max = 3.37 mm`. `mref3_380k` (`m = 3`): `n_surf = 8`, `d_surf = 2.93 mm`, `1.33×`, `a_max = 3.13 mm`. `a_max` diff `7.6%` (band `35%`) |

### Gate 7 (FAIL): uncracked Robin field under refinement

| case | `δ` (mm) | `m` | `T` L2 | `σ_xx` L2 |
|---|---|---|---|---|
| `uncracked_380k` | 0.735 | 3 | 1.709% | 2.376% |
| `uncracked_380k_d0525` | 0.525 | 3 | 1.268% | 2.487% |
| `uncracked_380k_d03675` | 0.3675 | 3 | 0.964% | 2.433% |
| `uncracked_380k_m3_d0817` | 0.817 | 3 | 1.910% | 2.271% |
| `uncracked_380k_m4_d0817` | 0.817 | 4 | 2.354% | 1.472% |

Every case is inside the gate-2 bands (`T ≤ 5%`, `σ_xx ≤ 15%`). Two of the
three convergence conditions fail:

- **`δ`-refinement, temperature: converges.** `T` L2 falls
  `1.71 → 1.27 → 0.96%`, observed order `0.89`, then `0.77`.
- **`δ`-refinement, stress: does not converge.** `σ_xx` L2 is flat at about
  `2.4%` (`2.38 → 2.49 → 2.43%`). It is not strictly decreasing, so the gate
  fails. The temperature error halves while the stress error does not move.
  So this error floor comes from the stress evaluation, not from the heat
  solution. The most likely source is the discrete virial stress near the free
  surface and the insulated midplane, where the PD family is truncated. This
  has not been isolated.
- **`m`-refinement at fixed `δ = H/6`, temperature: gets worse.** `T` L2 rises
  from `1.91%` (`m = 3`) to `2.35%` (`m = 4`), so "does not increase" fails.
  This is the same `ConvectiveLayer` weakness the 1-D unit test found (see
  above). The layer depth is `dx`, so at fixed `δ` a larger `m` puts the whole
  convective sink into a thinner layer, and the face is under-cooled. The
  `σ_xx` error does fall at `m = 4` (`2.27 → 1.47%`), but that is not what the
  gate tests.

The bands were fixed before these runs and have not been changed.

### Per-case runs

| case | host | wall (s) | steps | `t_end` (µs) | `max_damage` |
|---|---|---|---|---|---|
| `uncracked_380k` | `Elizabeths-Mac-Mini` | 249.9 | 1200 | 6.0 | 0 |
| `subcrit_40k` | `Elizabeths-Mac-Mini` | 486.7 | 2500 | 12.5 | 0 |
| `quench_280k` | `Elizabeths-Mac-Mini` | 674.7 | 4000 | 20.0 | 0.804 |
| `quench_380k` | `Elizabeths-Mac-Mini` | 659.8 | 4000 | 20.0 | 0.869 |
| `quench_480k` | `Elizabeths-Mac-Mini` | 646.7 | 4000 | 20.0 | 0.916 |
| `quench_580k` | `Elizabeths-Mac-Mini` | 634.5 | 4000 | 20.0 | 0.972 |
| `refine_380k` | `Elizabeths-Mac-Mini-2` | 2384.7 | 5714 | 19.999 | 0.879 |
| `mref3_380k` | `Elizabeths-Mac-Mini-2` | 736.8 | 4000 | 20.0 | 0.965 |
| `mref4_380k` | `Elizabeths-Mac-Mini-2` | 3505.2 | 5000 | 20.0 | 0.965 |
| `uncracked_380k_d0525` | `Elizabeths-Mac-Mini` | 711.8 | 1920 | 6.0 | 0 |
| `uncracked_380k_d03675` | `Elizabeths-Mac-Mini-2` | 2327.5 | 2400 | 6.0 | 0 |
| `uncracked_380k_m3_d0817` | `Elizabeths-Mac-Mini` | 205.0 | 1200 | 6.0 | 0 |
| `uncracked_380k_m4_d0817` | `Elizabeths-Mac-Mini` | 924.6 | 1500 | 6.0 | 0 |

All hosts are `arm64-darwin` (Apple M6). The wall times are from Macs shared
with other fleet jobs, so treat them as indicative only. The quench cases and
the previously committed uncracked profiles were reproduced **bit-identically**
by this fresh rerun: their CSVs are unchanged in git.
`refine_380k_field.csv` changed because the previous run stopped at its
wall-clock cap at step `3906 / 5714`, and this run completed. `mref4_380k` and
`uncracked_380k_d03675` are new.

`uncracked_380k_d0525` writes its profile at `t_sim = 5.003 µs`, one step
(`3.125 ns`) after the nominal `5 µs`, because of a floating-point step-count
rounding. Its Fourier number is therefore `0.06%` later than the other cases.
The reference is evaluated at the same `t_sim`, so the error is still
consistent.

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
  section above). The 2-D benchmark shows the same thing: at `δ = H/6`, the
  `T` error grows from `1.91%` (`m = 3`) to `2.35%` (`m = 4`), which fails
  gate 7. The production cases use `m = 3`, where the uncracked `T` field is
  within `0.96–1.91%` of Carslaw & Jaeger.
- **`σ_xx` does not converge under `δ`-refinement** (gate 7 FAIL). The
  interior virial-stress error stays at about `2.4%` for `δ = 0.735 → 0.3675 mm`,
  while the `T` error falls at order `0.8–0.9`. The error is well inside the
  `15%` band, but it is an error floor, not convergence. Its source (the
  truncated-family virial near the free surface and the midplane is the
  likeliest) has not been isolated.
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
- **Hosts:** every case in the committed record ran on the two Apple M6 Mac
  minis (`arm64-darwin`), and both were shared with other jobs. Wall times are
  indicative only. They are not comparable with x86_64 runs, or with each other
  under different load.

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
