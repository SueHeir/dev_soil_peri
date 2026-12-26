# 1:1 Ceramic Water-Quench Thermal-Shock Benchmark (`Al2O3`)

**Coupled transient convective heat conduction and thermal-strain brittle bond fracture benchmark for `dev_soil_peri` (`PeriThermalPlugin` with `ConvectiveLayer` + `PeriThermoMechPlugin` + `PeriStatePlugin` via `ThermoMechDefaultPlugins`).**

Models the dense alumina (`Al2O3`) water-quenching thermal-shock experiments of **Shao et al. (2011)** *J. Am. Ceram. Soc.* 94(9), 2804–2807 (`10.1111/j.1551-2916.2011.04728.x`) and **Jiang et al. (2012)** *Acta Mater.* 60(11), 4540–4550 (`10.1016/j.actamat.2012.05.020`), and checks the emergent hierarchical crack network qualitatively against the selective-arrest / period-doubling picture of **Bahr et al. (2010)** *JMPS* 58(9), 1411–1429 and **Bourdin et al. (2014)** *Phys. Rev. Lett.* 112, 014301 (`arXiv:1310.0501`).

| | |
|---|---|
| **Evidence tier** | Coupled multiphysics validation. Analytic checks: uncracked Robin thermoelastic field, with `δ`- and `m`-convergence of that field and of the `ConvectiveLayer` BC itself (1-D unit tests). Fracture: `δ`- and `m`-refinement at matched physical time. Experiment: measured crack penetration depth and surface crack spacing against `ΔT` from Shao et al. (2011) Table I and Jiang et al. (2012) (gates 9–10, see [Experimental comparison](#experimental-comparison-gates-9-10)). |
| **Independent reference** | Carslaw & Jaeger (1959) §3.10 exact 1-D convective-cooling (Robin) slab `T(y, t)` and traction-free plane-strain thermoelastic stress `σ_xx^(0)(y, t) = E α (T_mean(t) − T(y, t)) / (1 − ν)`; Bahr et al. (2010) / Bourdin et al. (2014) hierarchical coarsening scaling `d(a)`; measured long-crack depth (Shao et al. 2011, Table I) and mean surface spacing / longest-crack length (Jiang et al. 2012, as tabulated by its co-authors Li, Song & Jiang, ICF13 2013, Tables 2–3), transcribed in [`reference.py`](reference.py) |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

## Physical model and geometry

- **Specimen:** Symmetric half-slab of height `H = 4.9 mm` (representing half of the `2H = 9.8 mm` dense `Al2O3` plate of Shao et al. 2011 & Jiang et al. 2012), length `L_x = 24.5 mm`, periodic plane-strain thickness `L_z = 7 Δx`.
- **Material (`Al2O3`, Shao et al. 2011 / Bourdin et al. 2014 / Jiang et al. 2012):**
  `E = 340 GPa`, `ν = 0.22` (`K = 202.38 GPa`), `ρ = 3980 kg/m³`, `α = 8.0e-6 K⁻¹`, `G_c = 42.47 J/m²`, physical `k = 31 W/(m·K)`, `c_p = 880 J/(kg·K)`, water-quench convective heat transfer coefficient `h = 5.0e4 W/(m²·K)` (`Bi = h H / k = 7.9032`), water bath `T_bath = 293.15 K` (`20 °C`).
- **Time-similarity scaling (`S = 2.0e4`):** Both `k` and `h` are scaled by `S = 2.0e4` (`k_sim = S k`, `h_sim = S h`), which preserves the Biot number `Bi = h H / k` and Fourier number `Fo = κ t / H²` identically (`t_phys = S t_sim`) while keeping the thermal diffusion time `t_th(H) = H² / κ_sim = 135.6 µs ≈ 270 t_ac(H)` deeply in the quasi-static regime.
- **Boundary conditions:**
  - `y = 0` (quenched face): `ConvectiveLayer` Robin boundary `q_n = h (T_bath − T)` with horizon-scaled depth `δ/3` and cell-overlap weighting (`cell_size = Δx`, see [below](#convectivelayer-robin-bc-δ--and-m-convergence-unit-tests)). At `m = 3` this is exactly the one-plane `depth = Δx` layer, so every `m = 3` case is unchanged bit-for-bit. Mechanically traction-free.
  - `y = H = 4.9 mm` (symmetry midplane): thermally insulated, mechanical roller (`u_y = 0`, free in `x`, single center-top `x`-pin to remove rigid-body translation).
  - `x = 0, L_x`: thermally insulated and mechanically traction-free so axial force balance `∫_0^H σ_xx dy = 0` holds naturally (cold surface in tension, hot core in compression → natural finite-depth crack arrest).
  - Deterministic zero-mean `z`-uniform micro-heterogeneity (`±5%` of `s₀` in `PeriThermalAtom::eigenstrain`) breaks exact lattice translational symmetry without pre-cut notches or prescribed crack positions.

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py) (gates) or in
`crates/soil_peri_thermal/src/plugin.rs` (Robin BC unit tests) and was fixed
before the runs reported here. No band of the previous revision was changed.
Two things did change in this revision, and both are listed here so a reviewer
can judge them:

- **Gate 2/7 `σ_xx` interior region: unchanged (`1·dx`).** An intermediate
  revision switched the gated interior to exclude one horizon `δ` instead of
  one `dx`, after the runs had been seen. That turned gate 7's `δ`-stress
  condition from FAIL into PASS, so it was post-hoc loosening, and review
  rejected it. It has been **reverted**: the gated metric is again the
  pre-registered `dx ≤ y ≤ H − dx` interior (`sigma_xx_l2_rel` in the
  report). The `δ`-interior value is still computed, as the **ungated**
  diagnostic `sigma_xx_l2_rel_delta_interior`, because it shows where the
  error comes from (see
  [Gate 7](#gate-7-uncracked-robin-field-under-refinement)). It decides no
  gate.
- **Gates 9 and 10 are new.** They compare measured crack depth and spacing
  with the experiments. Their bands are stated in the table and in `sweep.py`
  with their derivation. They were written down after the model's crack
  statistics of the previous revision were already known (those statistics are
  unchanged here), so they are not blind. Both gates FAIL somewhere.

| # | check | pass band |
|---|---|---|
| 1 | Griffith energy & explicit thermal stability | `|G₀_analytic − G_c| / G_c < 1e-6`; `|G₀_measured − G_c| / G_c ≤ 15%`; `dt / dt_th_max < 0.5` on every case (including `ConvectiveLayer` sink) |
| 2 | Uncracked convective thermoelastic field (`uncracked_380k`, `Fo = 0.0369`) | `T(y)` matches Carslaw & Jaeger §3.10 within `5%` L2 of `ΔT`; interior (`dx ≤ y ≤ H − dx`) virial `σ_xx(y)` matches `E α (T_mean − T) / (1 − ν)` within `15%` L2 of peak stress |
| 3 | Threshold bracket & finite-size arrest | `subcrit_40k` stays completely intact (`max_damage == 0.0`); all super-critical quenches (`280, 380, 480, 580 K`) nucleate `≥ 3` discrete surface cracks and arrest strictly before the midplane (`0 < a_max < H = 4.9 mm`) |
| 4 | Qualitative `ΔT` trend (Shao 2011 / Jiang 2012 direction only) | `n_surf(580) > n_surf(280)`, `d_surf(580) < d_surf(280)`, `a_max(580) > a_max(280)`. This checks the **direction** of the trend only. Measured values are gates 9–10. |
| 5 | Hierarchical selective arrest / coarsening | Across `ΔT ∈ {380, 480, 580} K`, `d_deep / d_surf > 1.25` |
| 6 | `δ`-refinement of fracture at **matched physical time** (`refine_380k`, `dx = 0.175 mm`, vs `quench_380k`, `dx = 0.245 mm`, both `m = 3`) | Both runs must finish their planned steps and end within one `dt` of `t_sim = 20 µs`, otherwise **WITHHELD**. Then: refined `n_surf ≥ 3`, coarsening `> 1.25×`, `0 < a_max < H`, `a_max` within `35%` of `quench_380k` |
| 7 | Uncracked Robin field under `δ`- and `m`-refinement | Every case within the gate-2 bands. At `m = 3`, `δ = 0.735 → 0.525 → 0.3675 mm`: `T` **and** `σ_xx` L2 errors strictly decrease. At fixed `δ = H/6 = 0.817 mm`, `m = 3 → 4`: `T` L2 error does not increase. |
| 8 | `m`-refinement of fracture at matched physical time (`mref4_380k`, `m = 4`, vs `mref3_380k`, `m = 3`, both `δ = H/6 = 0.817 mm`) | Same criteria as gate 6 |
| 9 | Crack penetration depth vs experiment (`ΔT = 280, 380, 480, 580 K`) | `a_max` within `±16%` of Jiang (2012) mean longest-crack length `p` at every `ΔT`, and at each `ΔT` where Shao (2011) Table I gives one, the mean depth of model cracks with `a > 0.3 × 9.8 mm` within `±2 s.d.` of Shao's mean. `16%` is twice the largest relative s.d. in Shao's Table I (`0.029 / 0.366`). |
| 10 | Surface crack spacing vs experiment | `d_surf` within a factor `1.5` of Jiang (2012) mean surface spacing `s` at every `ΔT` (no experimental scatter is reported for `s`, so the band is a deliberately loose factor) |

The `m`-pair uses `δ = H/6` rather than the production `δ = 0.735 mm`. At
`δ = 0.735 mm`, `H/dx = 6.67 m` is an integer only when `m` is a multiple of 3,
and `m = 6` is out of reach on this budget. At `δ = H/6`, `H/dx = 18` (`m = 3`)
and `24` (`m = 4`) exactly.

### `ConvectiveLayer` Robin BC: `δ`- and `m`-convergence (unit tests)

**What was wrong.** The previous revision used a `depth = dx` layer. That layer
is tied to the grid, not to the horizon. Under `m`-refinement at fixed `δ`, the
whole convective sink collapses into a layer much thinner than the horizon. The
nonlocal conduction cannot feed that layer, and the face is under-cooled. In
1-D the error against Carslaw & Jaeger grows from `0.46%` at `m = 3` to `2.61%`
at `m = 24`. In 2-D it made the `T` error rise from `m = 3` to `m = 4`, which
failed gate 7.

**The fix (library, `soil_peri_thermal::ConvectiveLayer`).** There is a new
optional field `cell_size`, set with `with_cell_size(dx)` or `cell_size = ...`
in TOML. When `cell_size > 0`, point `i` receives the sink weighted by
`ConvectiveLayer::weight`: the fraction of its lattice slab
`[s_i − dx/2, s_i + dx/2]` that lies in `[0, depth]`. The summed sink per unit
face area is then exactly `h (T_inf − T)` for any `depth`, not only for a whole
number of planes. That lets `depth` be a fixed fraction of `δ`, so the layer
keeps its physical thickness as `m` grows. Weights within `1e-9` of 0 or 1 are
snapped, so a whole-plane depth reproduces the old rule bit-for-bit. The
default (`cell_size = 0`) is the old point-membership rule, so existing
configurations are unchanged. This benchmark uses `depth = δ/3`, which equals
`dx` at the production `m = 3`.

The tests are in `crates/soil_peri_thermal/src/plugin.rs` (1-D) and
`boundary.rs` (weights). The 1-D tests use a bond-based slab with the Robin face
at `x = 0` and an insulated face at `x = 1`, with `Bi = 2` and `Fo = 0.3`. The
reference is the exact Carslaw & Jaeger §3.10 series. The error is the RMS over
points, divided by `T0 − T_inf`. Results are from `cargo test --release -p
soil_peri_thermal -- convective --nocapture` on `mini-1`.

| test | layer | runs | result | band | status |
|---|---|---|---|---|---|
| `convective_layer_horizon_scaled_depth_is_m_consistent` (new) | `δ/3`, weighted | `δ = 0.06`, `m = 3, 4, 6, 12, 24` | L2 vs CJ `0.457, 0.663, 0.495, 0.514, 0.523%`. RMS difference to `m = 24` for `m = 3, 6, 12`: `9.94e-4 → 4.01e-4 → 1.29e-4` | every `m` `< 1%`; difference to `m = 24` strictly decreasing over `m = 3, 6, 12` | **PASS** |
| `convective_layer_horizon_scaled_depth_converges_under_delta_refinement` (new) | `δ/3`, weighted (`4dx/3`, not a whole plane) | `m = 4`, `n = 25 … 200` | L2 `1.475e-2 → 8.00e-3 → 4.19e-3 → 2.14e-3`, orders `0.88, 0.93, 0.97` | strictly decreasing, order `≥ 0.7` | **PASS** |
| `convective_layer_cell_overlap_weights_are_conservative` (new) | weights only | depths `0.1 … 0.437`, both sides | `Σ w dx = depth` to `1e-12`; whole-plane depth equals legacy weights exactly | exact | **PASS** |
| `convective_layer_robin_converges_under_delta_refinement` | `dx` (legacy) | `m = 3`, `n = 25 … 200` | L2 `8.54e-3 → 4.57e-3 → 2.38e-3 → 1.21e-3`, orders `0.90, 0.94, 0.97` | strictly decreasing, order `≥ 0.7` | **PASS** |
| `convective_layer_robin_converges_under_m_refinement` | `dx` (legacy) | `δ = 0.06`, `m = 3, 6, 12` vs `24` | difference to `m = 24`: `3.04e-2 → 2.33e-2 → 1.37e-2`. L2 vs CJ `0.457, 0.356, 1.25%` (`m = 24`: `2.61%`) | difference decreasing; each `< 2.5%` | **PASS** |
| `convective_layer_cools_slab_and_matches_carslaw_jaeger_robin` | `dx` (legacy) | `m = 3`, `n = 50` | L2 `4.57e-3` | `< 2.5%` | **PASS** |

The bands of the two new 1-D tests were chosen from a NumPy prototype of the
same 1-D scheme, run before the Rust tests. They are not blind.

The horizon-scaled layer is `m`-consistent in the sense that matters: the
error stays bounded and the solution self-converges as `m` grows. Its error is
**not monotone** in `m`. At `m = 4` it is `0.663%`, above both `m = 3` and
`m = 6`. In 1-D, `m = 3 → 4` therefore goes the wrong way, and gate 7 tests
exactly that step in 2-D (see below).

## Latest committed run

Full 13-case sweep, 2026-12-09, rerun from scratch for this revision with
the code unchanged (only the gate metric in `sweep.py` was restored). All 13
cases ran on `mini-2` in two batches (`--jobs 8`, then `--jobs 5`), because
`mini-1` had no free slot. Each case was one single-threaded process, built with
`--no-default-features --features precision-double`. Every case ran its full
planned step count (`stop_reason = steps_completed`). No case hit its
wall-clock cap. **All 13 field and profile CSVs reproduced the previously
committed files byte for byte.** Record:
[`ceramic_quench_report.json`](ceramic_quench_report.json), per-case field and
profile CSVs in [`runs/`](runs/).

(When the horizon-scaled `ConvectiveLayer` was introduced, every `m = 3` case
reproduced the old `depth = dx` result bit-for-bit, because at `m = 3`,
`δ/3 = dx`. Only the three `m = 4` files changed then.)

**Overall: 7 / 10 gates PASS. Gate 7 FAILs on its `σ_xx` `δ`-condition and its
`m`-condition, and gates 9 and 10 (experiment) FAIL.**

| # | status | result |
|---|---|---|
| 1 | **PASS** | `G₀_measured` error `+1.22%` (`δ = 0.735 mm`), `+1.08%` (`0.525 mm`), `+1.28%` (`0.817 mm`, `m = 3`), `+0.74%` (`0.817 mm`, `m = 4`); `G₀_analytic` exact. `dt / dt_th_max = 0.014–0.034` on every case |
| 2 | **PASS** | `uncracked_380k`: `T` L2 `1.71%` (band `5%`), interior (`dx ≤ y ≤ H − dx`) `σ_xx` L2 `2.38%` (band `15%`; ungated `δ`-interior diagnostic `1.23%`), peak `σ_xx = 648 MPa` |
| 3 | **PASS** | `subcrit_40k` `max_damage = 0.0`; `n_surf = 7, 10, 10, 9`, `a_max = 2.82, 3.31, 3.55, 3.55 mm` (`< H = 4.9 mm`) at `ΔT = 280, 380, 480, 580 K` |
| 4 | **PASS** | `n_surf 7 → 9`, `d_surf 3.36 → 2.61 mm`, `a_max 2.82 → 3.55 mm` from `280` to `580 K`. The trend is not monotone in between: `d_surf` is `2.35 mm` at `380` and `480 K` and rises to `2.61 mm` at `580 K` |
| 5 | **PASS** | coarsening `d_deep / d_surf = 1.67×, 1.67×, 1.29×` at `380, 480, 580 K` (band `> 1.25×`) |
| 6 | **PASS** | matched `t_sim = 19.999` vs `20.000 µs`. `refine_380k` (`dx = 0.175 mm`): `n_surf = 15`, `d_surf = 1.59 mm`, coarsening `2.50×`, `a_max = 3.24 mm`. `quench_380k`: `n_surf = 10`, `d_surf = 2.35 mm`, `1.67×`, `a_max = 3.31 mm`. `a_max` diff `2.1%` (band `35%`) |
| 7 | **FAIL** | `δ`-condition on `T` PASSes; `δ`-condition on `σ_xx` and `m`-condition FAIL; see below |
| 8 | **PASS** | matched `t_sim = 20.000 µs`. `mref4_380k` (`m = 4`): `n_surf = 10`, `d_surf = 2.37 mm`, `1.43×`, `a_max = 3.37 mm`. `mref3_380k` (`m = 3`): `n_surf = 8`, `d_surf = 2.93 mm`, `1.33×`, `a_max = 3.13 mm`. `a_max` diff `7.6%` (band `35%`) |
| 9 | **FAIL** | depth within `8–11%` of experiment at `380–580 K`; `−22%` at `280 K`. See [Experimental comparison](#experimental-comparison-gates-9-10) |
| 10 | **FAIL** | surface spacing `2.1–4.4×` the measured one at every `ΔT` |

### Gate 7: uncracked Robin field under refinement

| case | `δ` (mm) | `m` | `T` L2 | `σ_xx` L2, `1·dx`-interior (gated) | `σ_xx` L2, `δ`-interior (ungated diagnostic) |
|---|---|---|---|---|---|
| `uncracked_380k` | 0.735 | 3 | 1.709% | 2.376% | 1.230% |
| `uncracked_380k_d0525` | 0.525 | 3 | 1.268% | 2.487% | 0.998% |
| `uncracked_380k_d03675` | 0.3675 | 3 | 0.964% | 2.433% | 0.819% |
| `uncracked_380k_m3_d0817` | 0.817 | 3 | 1.910% | 2.271% | 1.383% |
| `uncracked_380k_m4_d0817` | 0.817 | 4 | 2.329% | 4.994% | 2.184% |

Every case is inside the gate-2 bands.

- **`δ`-refinement, temperature: PASS.** `T` L2 falls `1.71 → 1.27 → 0.96%`
  (observed order `0.89`, `0.77`).
- **`δ`-refinement, stress: FAIL.** The gated `1·dx`-interior `σ_xx` error
  goes `2.38 → 2.49 → 2.43%`. It is flat, not strictly decreasing, so the
  condition fails. Diagnosis (it does not change the verdict): the rows at
  `dx ≤ y < δ` are in the norm. Their virial stress is computed from a family truncated by the free face (or the
  midplane), and at fixed `m` the error of those rows **grows** as `δ`
  shrinks. At `y = 1.5 dx` it goes from `+6.7%` (`δ = 0.735 mm`) to `+13.0%`
  (`0.3675 mm`), because the stress gradient across one horizon steepens. That
  growth cancels the interior's convergence. Inside `δ ≤ y ≤ H − δ` the
  error is below about `3%` row by row, and the ungated `δ`-interior
  diagnostic falls `1.23 → 1.00 → 0.82%`. That region was chosen after the
  results were seen, so it is a diagnosis, not a pass. The boundary-layer
  behaviour is a real limitation of the virial-stress estimate (see
  [Limitations](#limitations-and-honest-weaknesses)). It is neither fixed nor
  excluded from the gate. Fixing it (for example, a surface-corrected stress
  estimate near free faces) is a follow-up, and a changed gate metric would
  need approval before it is used.
- **`m`-refinement at fixed `δ = H/6`, temperature: FAIL.** `T` L2 goes from
  `1.91%` (`m = 3`) to `2.33%` (`m = 4`), against `2.35%` with the old
  `depth = dx` layer. **The horizon-scaled Robin layer did not fix this
  condition in 2-D.** The per-row error shows why. At `m = 4` the field is
  `2–5%` too cold in the band `δ ≤ y ≤ 2δ`, which lies **outside** the
  convective layer (depth `δ/3`). Inside the layer (`y < δ`) the RMS error is
  the same at both `m` (`3.65%` vs `3.55%`). So the remaining `m`-error comes
  from the nonlocal conduction near the face, most likely its surface
  correction, not from the Robin BC. The `m = 3` error is also partly smaller
  by cancellation: its rows alternate in sign (`−4.9, +3.6, −1.6%` in the
  first three). The 1-D unit test shows the same non-monotone `m = 3 → 4`
  step (`0.457 → 0.663%`) for a layer that does self-converge as
  `m = 3, 6, 12 → 24`. A single `m = 3 → 4` step against the **local**
  solution therefore cannot separate a convergent scheme from a non-convergent
  one. The gate's condition was not changed. It FAILs, and the follow-up is an
  `m = 3, 4, 5, 6` self-convergence series at fixed `δ`, which is out of
  this run's budget (`m = 5` is about `5×` the cost of `m = 4`).
- `σ_xx` at `m = 4` also got worse with the new layer (`1.47% → 4.99%`
  on the gated `1·dx` interior; `2.18%` on the ungated `δ`-interior). This condition is not
  gated, and it is recorded here so the `m = 4` result is not read as better
  than it is.

### Per-case runs

| case | host | wall (s) | steps | `t_end` (µs) | `max_damage` |
|---|---|---|---|---|---|
| `uncracked_380k` | `Elizabeths-Mac-Mini-2` | 312.99 | 1200 | 6.0 | 0 |
| `subcrit_40k` | `Elizabeths-Mac-Mini-2` | 573.71 | 2500 | 12.5 | 0 |
| `quench_280k` | `Elizabeths-Mac-Mini-2` | 752.5 | 4000 | 20.0 | 0.804 |
| `quench_380k` | `Elizabeths-Mac-Mini-2` | 734.97 | 4000 | 20.0 | 0.869 |
| `quench_480k` | `Elizabeths-Mac-Mini-2` | 725.97 | 4000 | 20.0 | 0.916 |
| `quench_580k` | `Elizabeths-Mac-Mini-2` | 715.6 | 4000 | 20.0 | 0.972 |
| `refine_380k` | `Elizabeths-Mac-Mini-2` | 1555.55 | 5714 | 19.999 | 0.879 |
| `mref3_380k` | `Elizabeths-Mac-Mini-2` | 630.81 | 4000 | 20.0 | 0.965 |
| `mref4_380k` | `Elizabeths-Mac-Mini-2` | 2522.91 | 5000 | 20.0 | 0.943 |
| `uncracked_380k_d0525` | `Elizabeths-Mac-Mini-2` | 653.97 | 1920 | 6.0 | 0 |
| `uncracked_380k_d03675` | `Elizabeths-Mac-Mini-2` | 1508.49 | 2400 | 6.0 | 0 |
| `uncracked_380k_m3_d0817` | `Elizabeths-Mac-Mini-2` | 255.91 | 1200 | 6.0 | 0 |
| `uncracked_380k_m4_d0817` | `Elizabeths-Mac-Mini-2` | 889.87 | 1500 | 6.0 | 0 |

All hosts are `arm64-darwin` (Apple M6). The Mac was shared with other fleet
jobs during the run, so treat the wall times as indicative only.

`uncracked_380k_d0525` writes its profile at `t_sim = 5.003 µs`, one step
(`3.125 ns`) after the nominal `5 µs`, because of a floating-point step-count
rounding. Its Fourier number is therefore `0.06%` later than the other cases.
The reference is evaluated at the same `t_sim`, so the error is still
consistent.

## Experimental comparison (gates 9-10)

### Sources and what was actually read

- **Shao et al. (2011)**, *J. Am. Ceram. Soc.* 94(9) 2804–2807: read in full
  from the authors' institute repository copy. The plates were Al₂O₃ (about 4%
  porosity), `1.0 mm × 9.8 mm × 50 mm`, stacked and wired so that only the two
  `1 mm × 50 mm` faces see the water. They were dropped into 20 °C water, with
  4 specimens per `ΔT` and the end 10 mm excluded. Critical `ΔT ≈ 230 K`.
  **Table I** gives the mean depth `a/H` (`H = 9.8 mm`) of "long" cracks
  (`a/H > 0.3`) as `0.326 ± 0.019, 0.334 ± 0.028, 0.342 ± 0.026,
  0.351 ± 0.022, 0.366 ± 0.029, 0.373 ± 0.021` at
  `ΔT = 250, 280, 300, 330, 380, 580 K`. Its "Count" row
  (`22, 37, 44, 53, 69, 87`) has no stated counting length or specimen
  count, so it is not compared.
- **Jiang et al. (2012)**, *Acta Mater.* 60(11) 4540–4550: the paper itself
  is paywalled and was **not** accessed. Its experimental numbers are taken
  from the "test" columns of Tables 2–3 of Li, Song & Jiang (2013), *Cracking
  simulation of ceramic materials under thermal shock by a non-local fracture
  model*, 13th Int. Conf. Fracture, Beijing. Two of those three authors are
  authors of Jiang (2012), and the tables attribute these values to Jiang
  (2012). The plates were 99% Al₂O₃, `50 × 10 × 1 mm`, quenched from
  `T0 = 300–600 °C` into 20 °C water. Values are normalised by the semi-width
  `L2 = 5 mm`.
  - Mean surface spacing `s/L2 = 0.32, 0.184, 0.16, 0.142, 0.12`, that is
    `1.60, 0.92, 0.80, 0.71, 0.60 mm`.
  - Mean longest-crack length `p/L2 = 0.72, 0.74, 0.72, 0.78, 0.80`, that is
    `3.6, 3.7, 3.6, 3.9, 4.0 mm`.
  - These are at `ΔT = 280, 330, 380, 480, 580 K`. The `330 K` point has no
    model case.

All numbers are typed into [`reference.py`](reference.py) (`EXPERIMENT_*`) with
these citations. Nothing was digitised from a plot.

### Result

| `ΔT` (K) | model `a_max` (mm) | Jiang `p` (mm) | diff | model long-crack `a/H` (n) | Shao `a/H` ± s.d. | model `d_surf` (mm) | Jiang `s` (mm) | ratio |
|---|---|---|---|---|---|---|---|---|
| 280 | 2.82 | 3.60 | **−21.7%** | none deeper than 2.94 mm | 0.334 ± 0.028 | 3.36 | 1.60 | **2.10×** |
| 380 | 3.31 | 3.60 | −8.1% | 0.322 (5) | 0.366 ± 0.029 | 2.35 | 0.80 | **2.94×** |
| 480 | 3.55 | 3.90 | −8.9% | — | — | 2.35 | 0.71 | **3.31×** |
| 580 | 3.55 | 4.00 | −11.2% | 0.341 (8) | 0.373 ± 0.021 | 2.61 | 0.60 | **4.36×** |

- **Gate 9 (depth): FAIL.** Penetration depth is within `8–11%` of the
  experiment at `380–580 K`, and the long-crack mean depth is within
  `2 s.d.` of Shao's at `380` and `580 K`. At `280 K`, close to the
  `≈ 230 K` threshold, the model cracks are too shallow. `a_max` is `22%`
  below Jiang's, and no model crack reaches Shao's long-crack cut of
  `2.94 mm`. The model also under-predicts depth at every `ΔT`; it never
  over-predicts.
- **Gate 10 (spacing): FAIL at every `ΔT`.** The model's surface crack
  spacing is `2.1–4.4×` the measured one, and the gap widens with `ΔT`. The
  measured spacing falls `2.7×` from `280` to `580 K`; the model's falls only
  `1.3×`. The most likely main cause is resolution. On the production lattice
  (`dx = 0.245 mm`, `δ = 0.735 mm`) two surface cracks need at least about one
  horizon between them, and the measured spacing at `≥ 380 K` (`0.60–0.80 mm`)
  is about one horizon. The `δ`-refined run supports this but does not prove it.
  `refine_380k` (`δ = 0.525 mm`) gives `d_surf = 1.59 mm` (`1.98×` Jiang's),
  against `2.35 mm` (`2.94×`) at `δ = 0.735 mm`. A convergence study of the
  spacing that reaches the measured value has not been run.

**Model-form differences, for interpreting these numbers:**

- The experiments are `1 mm`-thick plates, essentially plane stress. This model
  is a periodic plane-strain strip.
- The properties are Bourdin et al. (2014)'s set communicated by Shao's group
  (`E = 340 GPa`, `G_c = 42.47 J/m²`). Li, Song & Jiang used
  `E = 370 GPa`, `G = 24.3 J/m²` for the same experiments.
- `h = 5 × 10⁴ W/(m²·K)` is constant. Li, Song & Jiang tuned that value to
  fit the measured spacing, and the literature range they cite is
  `10⁴–10⁵`. There is no boiling curve.
- The measured spacing counts every surface crack, including the short
  `a/H < 0.1` ones (`< 1 mm`). The model's `d_surf` counts localized cracks
  above its near-surface distributed-damage zone, and that zone hides those
  short cracks.

## Limitations and honest weaknesses

- **Experimental replication is partial** (gates 9–10). Depth agrees within `8–11%` at `ΔT ≥ 380 K` and is too shallow near threshold. Surface spacing is `2–4×` too coarse at every `ΔT`.
- **The `T` field does not pass the `m = 3 → 4` step at fixed `δ`** (gate 7,
  also FAIL). With the horizon-scaled `ConvectiveLayer` the error still rises,
  `1.91% → 2.33%`. The excess sits at `δ ≤ y ≤ 2δ`, outside the convective
  layer, so it is a near-face conduction effect that this revision did not
  isolate. The production cases use `m = 3`, where the uncracked `T` field is
  within `0.96–1.91%` of Carslaw & Jaeger.
- **The legacy `ConvectiveLayer` (`cell_size = 0`, `depth = dx`) is still not
  `m`-consistent.** It remains the default so that existing configurations do
  not change. Configurations that refine `m` should set `cell_size` and a
  horizon-scaled `depth`.
- **The virial `σ_xx` within one horizon of a boundary is not a convergent
  pointwise estimate.** At fixed `m` its error grows as `δ` shrinks (`+6.7% →
  +13.0%` at `y = 1.5 dx`). Gates 2 and 7 keep that layer in the norm (they
  exclude only `1·dx`), which is why gate 7's `δ`-stress condition FAILs
  (`2.38 → 2.49 → 2.43%`, flat). Any use of near-face PD stress, for example
  to predict crack initiation, inherits this.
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

**Not in the green CI suite.** This sweep exits `1` because gates 7, 9 and 10
FAIL, and its 13 cases take about 3.3 h of single-core time in total (the longest
case, `mref4_380k`, took `2523 s` on `mini-2`).
It is therefore listed in `DOCUMENTED_EXCLUSIONS` in
`examples/ci_validation.py` as an expected-fail benchmark, not in
`FULL_DRIVERS`, and neither `--suite smoke` nor `--suite full` runs it. Run it
manually as shown above.
