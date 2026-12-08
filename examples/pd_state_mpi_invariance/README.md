# `pd_state_mpi_invariance` — MPI decomposition invariance for `soil_peri_state`

Verifies distributed MPI decomposition invariance for ordinary state-based
peridynamics (`soil_peri_state`, linear peridynamic solid), covering all five
`#[forward]` columns of `PeriStateAtom` (`theta`, `weighted_volume`,
`surface_dilatation`, `surface_deviatoric`, `surface_directional`),
heterogeneous multi-material (`ntypes = 2`) per-type discrete-bulk
surface-correction collective reductions, multi-axis cross-rank particle
migration, and full 3-D `2×2×2` (8-rank) splits including the `z` axis.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a free-standing/periodic body (`P(t) = P(0)`) and exact atom/tag/type/family/interior-count identity; multi-rank trajectories are compared against the `1×1×1` reference to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), `2×2×1` (4 ranks), and `2×2×2` (8 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D heterogeneous two-material elastic prism (`16 × 16 × 16 = 4096` material
points, `ntypes = 2`, `Δx = 1 mm`, `δ = 3 mm`, `m = 3`) with periodic `x`
boundaries (`x ∈ [0, 16 mm]`) and free surfaces on `y` and `z` (padded fixed
box `y ∈ [-4, 19 mm]`, `z ∈ [-4, 19 mm]`, half-width `11.5 mm > 2(δ + Δx/2) = 7 mm`)
is evolved for `400` Velocity-Verlet steps (`Δt = 2×10⁻⁸ s`, `T = 8.0 μs`,
exceeding one subdomain P-wave transit) under `PeriStatePlugin`
(`influence = "inverse_length"`, `partial_volume = "linear"`,
`surface_correction = "energy"`):

- **Material 0 (`lps_stiff`):** `E = 1.5 GPa`, `ν = 0.32 ≠ ¼`, `ρ = 1500 kg/m³`
  on `z ∈ [0, 7 mm]` (`1792` points).
- **Material 1 (`lps_soft`):** `E = 0.8 GPa`, `ν = 0.28 ≠ ¼`, `ρ = 1100 kg/m³`
  on `z ∈ [7, 16 mm]` (`2304` points).

Asymmetric `y`/`z` padding places the `2×2×2` rank boundaries at `y = 7.5 mm`
and `z = 7.5 mm`, so at `t = 0` lower-`z` ranks own 100% `lps_stiff` (zero
`lps_soft` points) and upper-`z` ranks own 100% `lps_soft` (zero `lps_stiff`
points), maximally stressing the per-type `all_reduce_min_f64` and
`all_reduce_sum_f64` collective reductions in `apply_energy_surface_correction`
(`1600` interior points and `2496` surface-skin points globally, `616,512`
reference family entries).

A uniform rigid-body drift velocity `v_drift = [250, 200, 200] m/s` is
superposed on the smooth 3-D non-affine perturbation, advecting points by
`[2.0, 1.6, 1.6] Δx` across `x`, `y`, and `z` rank boundaries (`1024` / `1216`
/ `1396` migrated atoms on `2×1×1` / `2×2×1` / `2×2×2`), carrying `lps_stiff`
points across `z = 7.5 mm` into upper-`z` ranks while staying inside the padded
fixed box (`max y, z ≈ 17.3 mm < 19 mm`).

Three surface-correction / weighted-volume combinations are executed across the
full 1/2/4/8-rank ladder:

- **`discrete` (`weighted_volume = "discrete"`, `surface_correction = "energy"`):**
  `theta` varies dynamically, `weighted_volume` varies across the free-surface
  skin (`m ∈ [9.867×10⁻¹¹, 2.703×10⁻¹⁰]`), and `surface_deviatoric` varies
  (`g_dev ∈ [0.9670, 1.2868]`, `g_dil = 1.0`).
- **`analytic` (`weighted_volume = "analytic"`, `surface_correction = "energy"`):**
  `theta` varies dynamically, `surface_dilatation` varies strongly across the
  free-surface skin (`g_dil ∈ [1.0000, 7.5047]`), and `surface_deviatoric`
  varies (`g_dev ∈ [1.0000, 3.3851]`, `m = πδ⁴ = 2.545×10⁻¹⁰`).
- **`directional` (`weighted_volume = "discrete"`, `surface_correction = "directional"`):**
  solves the per-point 3×3 directional bond-weight system against the
  MPI-reduced per-type discrete-bulk `m_max`, producing non-trivial
  `surface_directional` weights (`c_dir ∈ [0.8112, 3.3498]`, `1600` interior
  points at `[1, 1, 1]`, effective `m = 2.703×10⁻¹⁰`) that are forwarded across
  rank halos and migrated across `x`/`y`/`z` rank boundaries.

## Measured results

With `[neighbor] every = 1`, `check = false`, `sort_every = 0`, the only
difference across decompositions is floating-point reduction order.

| mode | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n8` (`2×2×2`) | migrated (`n2`/`n4`/`n8`) | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|---:|---:|
| `discrete` (`energy`) | `7.02 s` | `5.13 s` | `5.32 s` | `6.72 s` | `1024 / 1216 / 1396` | `2.489e-14` |
| `analytic` (`energy`) | `7.12 s` | `5.30 s` | `5.30 s` | `6.58 s` | `1024 / 1216 / 1396` | `2.402e-14` |
| `directional` (`discrete`) | `8.01 s` | `5.67 s` | `5.64 s` | `6.97 s` | `1024 / 1216 / 1396` | `2.385e-14` |

### `weighted_volume = "discrete"` (`KE_end = 376.9 J`, `‖θ‖_L2 = 2.005`, `‖f‖_L2 = 2453.4 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `atom_type_mismatch` / `family_entries` / `n_interior_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `9.830e-15` | `5.407e-15` | `1.923e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `2.393e-14` | `2.328e-14` | `2.155e-14` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `5.574e-15` | `4.369e-15` | `4.363e-15` | PASS |
| `theta_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.832e-15` | `1.906e-15` | `1.560e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.321e-15` | `2.466e-15` | `2.321e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.390e-17` | `1.263e-17` | `1.263e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `2.115e-14` | `2.104e-14` | `2.104e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.081e-13` | `9.237e-14` | `9.237e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `5.659e-14` | `5.971e-14` | `5.971e-14` | PASS |
| `atom_weighted_volume_rel` | `≤ 1.0e-12` | `1.530e-15` | `1.530e-15` | `1.530e-15` | PASS |
| `atom_surface_dilatation_rel` | `≤ 1.0e-12` | `6.661e-16` | `6.661e-16` | `6.661e-16` | PASS |
| `atom_surface_deviatoric_rel` | `≤ 1.0e-12` | `1.898e-15` | `3.106e-15` | `3.106e-15` | PASS |

### `weighted_volume = "analytic"` (`KE_end = 378.9 J`, `‖θ‖_L2 = 2.017`, `‖f‖_L2 = 3236.1 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `atom_type_mismatch` / `family_entries` / `n_interior_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `8.452e-15` | `6.028e-15` | `1.790e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `2.393e-14` | `2.328e-14` | `2.155e-14` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `5.554e-15` | `4.503e-15` | `4.353e-15` | PASS |
| `theta_l2_rel` (trajectory max) | `≤ 1.0e-11` | `5.078e-15` | `4.748e-15` | `5.133e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.724e-14` | `1.054e-14` | `1.054e-14` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.844e-17` | `1.737e-17` | `1.737e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `3.133e-14` | `3.045e-14` | `3.045e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `8.068e-14` | `7.298e-14` | `7.298e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `5.730e-14` | `3.928e-14` | `3.928e-14` | PASS |
| `atom_weighted_volume_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_surface_dilatation_rel` | `≤ 1.0e-12` | `1.657e-14` | `1.692e-14` | `1.692e-14` | PASS |
| `atom_surface_deviatoric_rel` | `≤ 1.0e-12` | `1.889e-14` | `1.259e-14` | `1.259e-14` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |

### `surface_correction = "directional"` (`weighted_volume = "discrete"`, `KE_end = 376.4 J`, `‖θ‖_L2 = 1.838`, `‖f‖_L2 = 2573.6 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `atom_type_mismatch` / `family_entries` / `n_interior_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `9.579e-15` | `5.828e-15` | `2.047e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `2.393e-14` | `2.328e-14` | `2.155e-14` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `3.155e-15` | `2.704e-15` | `2.253e-15` | PASS |
| `theta_l2_rel` (trajectory max) | `≤ 1.0e-11` | `3.742e-15` | `2.954e-15` | `3.348e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.699e-15` | `2.969e-15` | `2.969e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.390e-17` | `1.390e-17` | `1.390e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `2.490e-14` | `2.490e-14` | `2.490e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `8.704e-14` | `8.704e-14` | `8.704e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `7.340e-14` | `7.340e-14` | `7.340e-14` | PASS |
| `atom_weighted_volume_rel` | `≤ 1.0e-12` | `7.651e-16` | `7.651e-16` | `7.651e-16` | PASS |
| `atom_surface_dilatation_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_surface_deviatoric_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `8.952e-16` | `8.952e-16` | `8.952e-16` | PASS |

![soil_peri_state MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, migration packing, and cross-rank reductions
  preserve the serial algorithm, not that the LPS constitutive model is
  physically accurate; physical validation lives in
  [`st_moduli_recovery`](../st_moduli_recovery/),
  [`st_bar_convergence`](../st_bar_convergence/), and
  [`st_bond_based_equivalence`](../st_bond_based_equivalence/).
- **Elastic bonds only.** No dynamic bond breakage occurs during the 400 steps.
- **No empty ranks.** All 8 ranks under `2×2×2` own non-zero atoms throughout
  (though each rank starts with zero atoms of one of the two material types).

## Running it

```bash
# Full 1/2/4/8-rank MPI verification gate (discrete + analytic modes):
$BENCH_PYTHON examples/pd_state_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_state_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
