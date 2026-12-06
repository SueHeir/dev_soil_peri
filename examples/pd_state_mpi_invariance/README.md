# `pd_state_mpi_invariance` — MPI decomposition invariance for `peri_state`

Closes the MPI verification gap for ordinary state-based peridynamics
(`peri_state`, linear peridynamic solid): prior state-based gates
(`st_moduli_recovery`, `st_bar_convergence`, `st_bond_based_equivalence`) run
single-process only, leaving distributed halo synchronisation of `PeriStateAtom`'s
four `#[forward]` columns (`theta`, `weighted_volume`, `surface_dilatation`,
`surface_deviatoric`) and the cross-rank discrete-bulk surface-correction
reductions untested under multi-rank domain decomposition.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a free-standing/periodic body (`P(t) = P(0)`) and exact atom/tag/family/interior-count identity; multi-rank trajectories are compared against the `1×1×1` reference to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), and `2×2×1` (4 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D elastic prism (`16 × 16 × 10 = 2560` material points, `Δx = 1 mm`,
`δ = 3 mm`, `m = 3`, `E = 1 GPa`, `ν = 0.30 ≠ ¼`, `ρ = 1200 kg/m³`) with
periodic `x` boundaries (`x ∈ [0, 16 mm]`) and free surfaces on `y` and `z`
(padded fixed box `y ∈ [-2, 17 mm]`, `z ∈ [-1, 11 mm]`) is evolved for `400`
Velocity-Verlet steps (`Δt = 2×10⁻⁸ s`, `T = 8.0 μs`, exceeding one subdomain
P-wave transit) under `PeriStatePlugin` (`influence = "inverse_length"`,
`partial_volume = "linear"`, `surface_correction = "energy"`).

Choosing `ν = 0.30` ensures `3K − 5μ ≠ 0` so dilatation `θ` actively drives
the force state across rank boundaries, and asymmetric `y` padding places the
`2×2×1` rank boundary at `y = 7.5 mm` (`7` vs `9` lattice layers), giving
ranks unequal interior/surface-skin point counts in the discrete-bulk
surface-correction reductions (`640` interior points and `1920` surface-skin
points globally, `364,992` reference family entries).

Both `weighted_volume = "discrete"` and `weighted_volume = "analytic"` are
executed across the full 1/2/4-rank ladder so all four forwarded
`PeriStateAtom` fields vary non-trivially across rank boundaries:

- **`discrete` mode:** `theta` varies dynamically, `weighted_volume` varies
  across the free-surface skin (`m ∈ [9.867×10⁻¹¹, 2.703×10⁻¹⁰]`), and
  `surface_deviatoric` varies (`g_dev ∈ [0.9670, 1.2868]`, `g_dil = 1.0`).
- **`analytic` mode:** `theta` varies dynamically, `surface_dilatation` varies
  strongly across the free-surface skin (`g_dil ∈ [1.0000, 7.5047]`), and
  `surface_deviatoric` varies (`g_dev ∈ [1.0000, 3.3851]`,
  `m = πδ⁴ = 2.545×10⁻¹⁰`).

## Defects uncovered and fixed

Running this gate against the pre-fix `crates/peri_state` exposed three defects:

1. **Missing periodic minimum-image wrapping in `compute_dilatation` and
   `state_force_on_point` (and `collect_existing_family`):** `scan_family`
   wrapped periodic axes via minimum-image convention, but `state_dilatation`
   and `state_based_force` subtracted raw coordinates `atoms.pos[j] - atoms.pos[i]`
   after `TagIndex` lookup. Under `2×1×1` and `2×2×1` splits of a periodic axis,
   periodic-boundary bonds saw an un-wrapped `±L_x` jump, causing momentum drift
   of `59.01 N·s` (`discrete`) / `81.40 N·s` (`analytic`) and `99.8%` KE error.
   Fixed by adding domain-aware `compute_dilatation_in_domain` /
   `state_force_on_point_in_domain` with minimum-image wrapping and wiring
   `state_dilatation`, `state_based_force`, and `collect_existing_family` through
   them.
2. **Non-collective early returns before MPI reductions in `build_state_families`:**
   `if nlocal == 0` and local readiness checks returned before collective
   `all_reduce_min_f64` / `all_reduce_sum_f64` calls in
   `apply_energy_surface_correction` and family-entry reporting. Replaced with
   collective guards so an empty rank cannot deadlock.
3. **Missing step-0 ghost sync in `PeriStateDataPlugin`:** added
   `state_ghost_sync` immediately after `build_state_families` in
   `ParticleSimScheduleSet::Neighbor` (matching `PeriCorrDataPlugin` and
   `PeriAnisoDataPlugin`) so `weighted_volume` and surface-correction factors
   are populated on ghost rows immediately after family construction.

## Measured results

With `[neighbor] every = 1`, `check = false`, `sort_every = 0`, the only
difference across decompositions is floating-point reduction order.

| mode | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|
| `discrete` | `4.82 s` | `3.24 s` | `3.01 s` | `2.148e-16` |
| `analytic` | `4.97 s` | `3.35 s` | `3.48 s` | `1.406e-16` |

### `weighted_volume = "discrete"` (`KE_end = 2.786 J`, `‖θ‖_L2 = 1.775`, `‖f‖_L2 = 1756.3 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `n_interior_mismatch` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `5.419e-16` | `5.554e-16` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `3.971e-16` | `4.055e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `5.494e-15` | `6.203e-15` | PASS |
| `theta_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.912e-15` | `1.912e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.279e-15` | `2.685e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `8.684e-18` | `1.215e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `5.458e-14` | `6.712e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.288e-13` | `1.301e-13` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `4.640e-14` | `4.722e-14` | PASS |
| `atom_weighted_volume_rel` | `≤ 1.0e-12` | `1.148e-15` | `1.148e-15` | PASS |
| `atom_surface_dilatation_rel` | `≤ 1.0e-12` | `6.661e-16` | `6.661e-16` | PASS |
| `atom_surface_deviatoric_rel` | `≤ 1.0e-12` | `1.553e-15` | `3.279e-15` | PASS |

### `weighted_volume = "analytic"` (`KE_end = 3.558 J`, `‖θ‖_L2 = 1.704`, `‖f‖_L2 = 2664.7 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `n_interior_mismatch` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `5.958e-16` | `5.841e-16` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `4.724e-16` | `4.553e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `1.451e-14` | `7.239e-15` | PASS |
| `theta_l2_rel` (trajectory max) | `≤ 1.0e-11` | `4.051e-15` | `3.596e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.616e-14` | `7.010e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.399e-17` | `1.227e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `8.572e-14` | `5.945e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `5.863e-14` | `6.210e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `4.452e-14` | `2.569e-14` | PASS |
| `atom_weighted_volume_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_surface_dilatation_rel` | `≤ 1.0e-12` | `1.278e-14` | `8.285e-15` | PASS |
| `atom_surface_deviatoric_rel` | `≤ 1.0e-12` | `6.691e-15` | `1.443e-15` | PASS |

![peri_state MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange and cross-rank reductions preserve the serial
  algorithm, not that the LPS constitutive model is physically accurate;
  physical validation lives in [`st_moduli_recovery`](../st_moduli_recovery/),
  [`st_bar_convergence`](../st_bar_convergence/), and
  [`st_bond_based_equivalence`](../st_bond_based_equivalence/).
- **Halo exchange without cross-rank particle migration.** Displacements stay
  below half a lattice spacing (`max |u| ≈ 0.23 mm < 0.5 mm`), so atoms do not
  migrate across rank boundaries during the 400 steps.
- **Single material type.** The multi-type loop in
  `apply_energy_surface_correction` is exercised for one material (`ntypes = 1`)
  rather than a heterogeneous multi-material interface.
- **3-D `z`-axis split not included.** The ladder covers `1×1×1`, `2×1×1`, and
  `2×2×1` (`x` and `y` boundaries); a `2×2×2` (8-rank) split requires a thicker
  `z` extent (`L_z ≥ 16 Δx`).

## Running it

```bash
# Full 1/2/4-rank MPI verification gate (discrete + analytic modes):
$BENCH_PYTHON examples/pd_state_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_state_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
