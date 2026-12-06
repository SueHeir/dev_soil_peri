# `pd_thermal_mpi_invariance` — MPI decomposition invariance for `peri_thermal`

Closes the MPI verification gap for bond-based peridynamic heat conduction
(`peri_thermal`): prior thermal verification and validation gates
(`th_insulated_block`, `pd_heat_conduction_1d`, `pd_heat_kt_slab`) run
single-process only, leaving distributed forward halo synchronisation
(`thermal_ghost_sync`, backed by `soil_core::forward_comm_borders`) of
`PeriThermalAtom`'s three `#[forward]` columns (`temperature`, `conductivity`,
`surface_correction`) untested under multi-rank domain decomposition.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact discrete conservation of total thermal energy `E(t) = Σ_i (ρ c)_i V_i T_i(t) = E(0)` on an insulated 3-D domain and exact atom/tag/family identity; multi-rank transient trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | Insulated: `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2`; `FixedLayer` + periodic `y`/`z` + `z`-split: `1×1×1`, `1×1×2`, `2×1×2`, `2×2×2` via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11) |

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

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`mini-1`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | none (serial reference) | `2.75 s` |
| `n2` | `2×1×1` | 2 | `x = 0.008 m` | `1.83 s` |
| `n4` | `2×2×1` | 4 | `x = 0.008 m` and `y = 0.008 m` | `1.90 s` |
| `n8` | `2×2×2` | 8 | `x = 0.008 m`, `y = 0.008 m`, and `z = 0.008 m` | `2.42 s` |

A second scenario (`fixed_layer_periodic_zsplit`) runs a `16 × 16 × 16 = 4096`
point block (`Δx = 1 mm`, `δ = 3.001 mm`, periodic in `y` and `z`, free in `x`,
`surface_correction = true`, `200` explicit steps at `Δt = 2×10⁻³ s`,
`Δt / Δt_max = 0.060`) with two volumetric `FixedLayer` Dirichlet collars
(`x ≤ 0.003 m` clamped to `450 K`, `x ≥ 0.013 m` clamped to `250 K`, `1536`
clamped points total, verified to span all ranks on every decomposition) across
`z`-axis and full 3-D `2×2×2` rank splits so each `FixedLayer` spans multiple
ranks and periodic bonds exercise `ThermalTagIndex` ghost indexing across both
single-rank periodic self-wrapping and cross-rank periodic halo exchange:

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`mini-1`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | none (serial reference; self-wrapped periodic `y`/`z`) | `3.45 s` |
| `n2z` | `1×1×2` | 2 | `z = 0.008 m` (splits both `FixedLayer`s + periodic `z`) | `2.01 s` |
| `n4xz` | `2×1×2` | 4 | `x = 0.008 m` and `z = 0.008 m` (splits `FixedLayer`s + periodic `z`) | `2.29 s` |
| `n8` | `2×2×2` | 8 | `x`, `y`, `z = 0.008 m` (splits each `FixedLayer` across 4 ranks + periodic `y`/`z`) | `2.88 s` |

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

![peri_thermal MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange and domain decomposition preserve the serial
  algorithm, not that the thermal model matches continuum theory; physical
  validation lives in [`pd_heat_conduction_1d`](../pd_heat_conduction_1d/) and
  [`pd_heat_kt_slab`](../pd_heat_kt_slab/).
- **Stationary points without cross-rank particle migration.** Points do not
  advect across rank boundaries; `AtomData` exchange packing of non-forwarded
  thermal columns (`heat_capacity`, `heat_source`, `heat_rate`) under coupled
  large-deformation migration is not exercised here.
- **No `FluxLayer` or volumetric `heat_source` coverage.** While `FixedLayer`
  cross-rank clamping, periodic `y`/`z` wrapping, `ThermalTagIndex` periodic
  ghost indexing, and `z`-axis / 8-rank `2×2×2` splits (`1×1×2`, `2×1×2`,
  `2×2×2`) are covered, `FluxLayer` and non-zero `heat_source` are not
  exercised in this gate.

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
