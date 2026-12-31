# `pd_thermal_mpi_invariance` — MPI decomposition invariance for `soil_peri_thermal`

Closes the MPI verification gap for bond-based peridynamic heat conduction
(`soil_peri_thermal`): prior thermal verification and validation gates
(`th_insulated_block`, `pd_heat_conduction_1d`, `pd_heat_kt_slab`) run
single-process only, leaving distributed forward halo synchronisation
(`thermal_ghost_sync`, backed by `soil_core::forward_comm_borders`) of
`PeriThermalAtom`'s three `#[forward]` columns (`temperature`, `conductivity`,
`surface_correction`) untested under multi-rank domain decomposition.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact discrete conservation of total thermal energy `E(t) = Σ_i (ρ c)_i V_i T_i(t) = E(0)` on an insulated 3-D domain and exact atom/tag/family identity; multi-rank transient trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | Insulated: `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2`; `FixedLayer` + periodic `y`/`z` + `z`-split: `1×1×1`, `1×1×2`, `2×1×2`, `2×2×2`; `FixedLayerMode::Mirror` across rank cut + `FluxLayer` + `heat_source`: `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2`; migrating-point `Mirror` + `FluxLayer` + non-forwarded `heat_capacity`/`heat_source`: `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2` via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `macos-arm64-a` (`arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D insulated cubic block (`16 × 16 × 16 = 4096` material points,
`Δx = 1 mm`, `δ = 3 mm`, `m = 3`, all six faces free/insulated,
`surface_correction = true`) is evolved for `400` explicit forward-Euler steps
(`Δt = 2×10⁻³ s`, `Δt / Δt_max = 0.070`, `T_end = 0.8 s`) through
`ThermalDefaultPlugins` (`PeriThermalPlugin`).

The initial condition combines a strongly non-uniform 3-D temperature field
(`T(x, y, z, 0)` spanning `408.7 K` after step 1 and relaxing to `229.0 K` by
step 400, with steep gradients across `x = L_x / 2`, `y = L_y / 2`, and
`z = L_z / 2`) with
spatially varying thermal conductivity `k(x, y, z) ∈ [30, 100] W/(m·K)` and
volumetric heat capacity `(ρ c)(x, y, z)`. Because all six faces are free,
`build_thermal_families` produces non-unity axis-wise surface correction
factors (up to `4.09` near edges/corners) that vary across the rank
boundaries. With stationary points and `[neighbor] check = true`, SOIL builds
ghost borders once on step 0 and does not rebuild them on steps `1..400`,
making `thermal_ghost_sync` (`soil_core::forward_comm_borders`) the sole
mechanism propagating:

- `surface_correction` computed in `build_thermal_families` to ghost rows on
  step 0 before the first heat-rate evaluation;
- `conductivity` to ghost rows for pairwise `harmonic_conductivity` across
  rank boundaries;
- the evolving `temperature` field to ghost rows on every explicit step.

The identical problem is run under four decompositions of the same box
(`L_x = L_y = L_z = 16 mm`; every subdomain width is at least
`8 Δx = 8 mm > 2 δ = 6 mm`):

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`macos-arm64-b`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | none (serial reference) | `2.74 s` |
| `n2` | `2×1×1` | 2 | `x = 0.008 m` | `1.78 s` |
| `n4` | `2×2×1` | 4 | `x = 0.008 m` and `y = 0.008 m` | `1.69 s` |
| `n8` | `2×2×2` | 8 | `x = 0.008 m`, `y = 0.008 m`, and `z = 0.008 m` | `2.32 s` |

A second scenario (`fixed_layer_periodic_zsplit`) runs a `16 × 16 × 16 = 4096`
point block (`Δx = 1 mm`, `δ = 3.001 mm`, periodic in `y` and `z`, free in `x`,
`surface_correction = true`, `200` explicit steps at `Δt = 2×10⁻³ s`,
`Δt / Δt_max = 0.060`) with two volumetric `FixedLayer` Dirichlet collars
(`x ≤ 0.003 m` clamped to `450 K`, `x ≥ 0.013 m` clamped to `250 K`, `1536`
clamped points total, verified to span all ranks on every decomposition) across
`z`-axis and full 3-D `2×2×2` rank splits so each `FixedLayer` spans multiple
ranks and periodic bonds exercise `ThermalTagIndex` ghost indexing across both
single-rank periodic self-wrapping and cross-rank periodic halo exchange:

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`macos-arm64-b`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | none (serial reference; self-wrapped periodic `y`/`z`) | `3.30 s` |
| `n2z` | `1×1×2` | 2 | `z = 0.008 m` (splits both `FixedLayer`s + periodic `z`) | `2.02 s` |
| `n4xz` | `2×1×2` | 4 | `x = 0.008 m` and `z = 0.008 m` (splits `FixedLayer`s + periodic `z`) | `2.26 s` |
| `n8` | `2×2×2` | 8 | `x`, `y`, `z = 0.008 m` (splits each `FixedLayer` across 4 ranks + periodic `y`/`z`) | `2.79 s` |

A third scenario (`mirror_flux_source`) runs an `11 × 16 × 16 = 2816` point
block on `x ∈ [0.005, 0.016] m`, `y, z ∈ [0, 0.016] m` (`Δx = 1 mm`,
`δ = 3.001 mm`, periodic in `y` and `z`, free in `x`,
`surface_correction = true`, `200` explicit steps at `Δt = 2×10⁻³ s`,
`Δt / Δt_max = 0.060`) combining:

- a `FixedLayerMode::Mirror` collar on `Side::Low` at `face = 0.008 m`
  (`depth = 0.003 m`, `T_face = 450 K`, `768` collar points) whose face plane
  coincides with the `x = 0.008 m` MPI domain split so low-`x` ranks own
  *only* collar points and depend strictly on cross-rank ghost mirror partners
  from high-`x` ranks (`FixedLayerTable::build_with_ghosts`);
- a `FluxLayer` Neumann collar on `Side::High` at `face = 0.016 m`
  (`depth = 0.003 m`, inward heat flux `q_s = 2.5×10⁵ W/m²`, split across
  high-`x` ranks on `2×2×1` and `2×2×2`);
- a non-zero spatially varying volumetric `heat_source(x, y, z)` (peak
  `3.96×10⁷ W/m³`) spanning all interior ranks.

| tag | grid | ranks | cross-rank mirror pairs | wall time (`macos-arm64-b`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | `0 / 768` (serial reference; all partners local) | `1.87 s` |
| `n2` | `2×1×1` | 2 | `768 / 768` (rank 0 collar-only; ghost mirrors from rank 1) | `1.69 s` |
| `n4` | `2×2×1` | 4 | `768 / 768` (2 collar-only ranks; `FluxLayer` + `heat_source` split across `y`) | `1.61 s` |
| `n8` | `2×2×2` | 8 | `768 / 768` (4 collar-only ranks; `FluxLayer` + `heat_source` split across `y`/`z`) | `1.96 s` |

A fourth scenario (`migrating_mirror_flux_source`) runs an `11 × 16 × 16 = 2816`
point block on `x ∈ [0.006, 0.017] m`, `y, z ∈ [0, 0.016] m` inside a
`0.020 × 0.016 × 0.016 m` box (`Δx = 1 mm`, `δ = 3.001 mm`, `skin_fraction = 1.25`,
`every = 0`, `check = true`, periodic in `y` and `z`, free in `x`,
`surface_correction = true`, `200` explicit steps at `Δt = 2×10⁻³ s`,
`Δt / Δt_max = 0.055`) with uniform drift velocity
`v = (0.005, 0.0125, −0.010) m/s` (total displacement `(+2, +5, −4) mm`),
combining:

- a `FixedLayerMode::Mirror` collar on `Side::Low` at `face = 0.009 m`
  (`depth = 0.003 m`, `T_face = 450 K`, `768` collar points) whose collar and
  interior mirror partners migrate across the `x = 0.010 m`, `y = 0.008 m`, and
  `z = 0.008 m` MPI rank cuts as well as periodic `y`/`z` faces, triggering
  `9` displacement-driven SOIL `exchange()` + `borders()` full rebuilds and
  dynamic `FixedLayerTable` rebuilds (`thermal_rebuild_fixed_layers`) using
  `#[forward]` `PeriAtom::ref_pos`;
- a `FluxLayer` Neumann collar on `Side::High` at `face = 0.017 m`
  (`depth = 0.003 m`, inward heat flux `q_s = 2.5×10⁵ W/m²`) whose points
  migrate across `y` and `z` rank cuts;
- spatially varying non-forwarded `PeriThermalAtom::heat_capacity` and
  `PeriThermalAtom::heat_source` (peak `3.43×10⁷ W/m³`) verifying `AtomData`
  exchange packing across rank migrations.

| tag | grid | ranks | `FixedLayerTable` rebuilds | migrated points (total / mirror collar / `FluxLayer`) | wall time (`macos-arm64-a`) |
|---|---|---|---:|---:|---:|
| `n1` | `1×1×1` | 1 | `9` | `0 / 0 / 0` (serial reference) | `0.72 s` |
| `n2` | `2×1×1` | 2 | `9` | `512 / 256 / 0` | `0.61 s` |
| `n4` | `2×2×1` | 4 | `9` | `1952 / 576 / 480` | `0.97 s` |
| `n8` | `2×2×2` | 8 | `9` | `2384 / 672 / 624` | `2.65 s` |

## Measured results

All four `insulated` decompositions produce exact `4096` material points,
`365,696` reference family entries, `all_finite = true` at every sampled step,
and identical thermal relaxation (`T_spread: 408.69 K → 228.95 K`,
`E_0 = 4931.83 J`, `T_eq = 299.28 K`, final `‖q̇‖_L2 = 9.286×10⁹ W/m³`).

Serial (`1×1×1`) relative energy drift: `7.008e-15` (gate `≤ 1e-12`).

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `energy_drift_rel` | `≤ 1.0e-12` | `2.213e-15` | `1.291e-15` | `5.532e-16` | PASS |
| `energy_delta_rel` | `≤ 1.0e-12` | `3.688e-15` | `5.164e-15` | `4.242e-15` | PASS |
| `t_min_abs` [K] | `≤ 1.0e-11` | `2.842e-14` | `2.842e-14` | `2.842e-14` | PASS |
| `t_max_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | `5.684e-14` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `2.363e-15` | `2.726e-15` | `2.181e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `1.400e-15` | `1.600e-15` | `1.600e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | `5.684e-14` | PASS |
| `atom_temp_rel` | `≤ 1.0e-12` | `1.326e-16` | `1.326e-16` | `1.326e-16` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `2.104e-14` | `2.104e-14` | `2.104e-14` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `1.831e-15` | `1.831e-15` | `1.831e-15` | PASS |

### `fixed_layer_periodic_zsplit` (`16 × 16 × 16 = 4096` points, `463,872` family entries, `1536` clamped points)

| check | pass gate | `1×1×2` vs `1×1×1` | `2×1×2` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `fixed_layer_clamp_abs` [K] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_min_abs` [K] | `≤ 1.0e-11` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_max_abs` [K] | `≤ 1.0e-11` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `1.683e-15` | `1.683e-15` | `1.346e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `2.037e-15` | `2.010e-15` | `1.855e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | `5.684e-14` | PASS |
| `atom_temp_rel` | `≤ 1.0e-12` | `1.263e-16` | `1.263e-16` | `1.263e-16` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `3.829e-15` | `3.829e-15` | `3.788e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `1.422e-15` | `1.422e-15` | `1.422e-15` | PASS |

### `mirror_flux_source` (`11 × 16 × 16 = 2816` points, `307,712` family entries, `768` cross-rank mirror pairs, `FluxLayer` + `heat_source`)

Serial (`1×1×1`) odd-reflection error `mirror_relation_abs = 0.000e+00` (`max |T - T_face| = 132.48 K`, `max |q_src| = 3.96×10⁷ W/m³`). On `2×1×1`, `2×2×1`, and `2×2×2`, `any_rank_has_ghost_mirror = true` and all `768 / 768` mirror pairs span the `x = 0.008 m` rank cut.

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `mirror_relation_abs` [K] | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_min_abs` [K] | `≤ 1.0e-11` | `2.842e-14` | `2.842e-14` | `2.842e-14` | PASS |
| `t_max_abs` [K] | `≤ 1.0e-11` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `2.276e-15` | `2.244e-15` | `1.820e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `2.082e-15` | `2.272e-15` | `2.461e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `1.137e-13` | `1.137e-13` | `1.137e-13` | PASS |
| `atom_temp_rel` | `≤ 1.0e-12` | `1.952e-16` | `1.952e-16` | `1.952e-16` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_source_abs` [W/m³] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `3.268e-15` | `3.045e-15` | `3.045e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `1.481e-15` | `1.481e-15` | `1.481e-15` | PASS |

### `migrating_mirror_flux_source` (`11 × 16 × 16 = 2816` points, `307,712` family entries, `9` dynamic `FixedLayerTable` rebuilds, up to `2384` migrated points)

Serial (`1×1×1`) odd-reflection error `mirror_relation_abs = 0.000e+00` (`max |T - T_face| = 119.55 K`, `max |q_src| = 3.43×10⁷ W/m³`, `fixed_layer_rebuilds = 9`). On `2×1×1`, `2×2×1`, and `2×2×2`, `any_rank_has_ghost_mirror = true` before and after migration, `fixed_layer_rebuilds = 9`, and non-forwarded `heat_capacity` and `heat_source` survive cross-rank `AtomData` exchange packing bit-for-bit.

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `mirror_relation_abs` [K] | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_min_abs` [K] | `≤ 1.0e-11` | `2.842e-14` | `2.842e-14` | `2.842e-14` | PASS |
| `t_max_abs` [K] | `≤ 1.0e-11` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `2.364e-15` | `1.349e-15` | `1.349e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `1.697e-15` | `2.610e-15` | `2.349e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `1.137e-13` | `1.137e-13` | `1.137e-13` | PASS |
| `atom_temp_rel` | `≤ 1.0e-12` | `1.996e-16` | `1.996e-16` | `1.996e-16` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_cap_rel` | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_source_abs` [W/m³] | `≤ 1.0e-14` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `3.087e-15` | `3.087e-15` | `3.087e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `1.490e-15` | `1.490e-15` | `1.490e-15` | PASS |

![soil_peri_thermal MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, cross-rank particle migration, and domain
  decomposition preserve the serial algorithm, not that the thermal model
  matches continuum theory; physical validation lives in
  [`pd_heat_conduction_1d`](../pd_heat_conduction_1d/) and
  [`pd_heat_kt_slab`](../pd_heat_kt_slab/).
- **Rigid-body drift rather than coupled finite-strain deformation.** The
  migrating scenario uses a prescribed uniform drift velocity rather than a
  coupled mechanical solver, so bond breakage and large non-affine distortion
  combined with thermal migration are not exercised here.

## Running it

```bash
# Full 1/2/4/8-rank MPI verification gate:
$BENCH_PYTHON examples/pd_thermal_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_thermal_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
