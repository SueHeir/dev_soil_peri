# `pd_poro_mpi_invariance` — 1/2/4/8-rank MPI decomposition invariance for `soil_peri_poro`

Verifies coupled peridynamic poroelasticity (`soil_peri_poro`, `PeriPoroPlugin`)
across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` MPI decompositions with active
cross-rank particle migration across `x`, `y`, and `z` rank boundaries:
distributed forward halo synchronisation of `PeriPoroAtom`'s two `#[forward]`
columns (`pore_pressure` and `mobility`), cross-rank `AtomData` migration of
all `PeriPoroAtom` columns, periodic minimum-image wrapping in
`poro_effective_stress_force`, collective bulk discrete-moment reduction in
`build_poro_mobility_norm`, and MPI matrix-free Jacobi-PCG backward-Euler
solves.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a periodic/free-surface body (`P(t) = P(0)`) and exact atom/tag/family identity; multi-rank trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), `2×2×1` (4 ranks), and `2×2×2` (8 ranks, full 3-D split including `z`) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `Darwin/arm64`, Open MPI 5.0.11) |

## What it proves

A 3-D poroelastic prism (`16 × 16 × 8 = 2048` material points, `Δx = 1 mm`,
`δ = 3 mm`, `m = 3`, `E = 100 MPa`, `ν = 0.30 ≠ ¼`, `ρ = 1200 kg/m³`,
`α = 1.0`, `S_ε = 0.5 / M` so `β = 2.0 > 1`) with periodic `x` boundaries
(`x ∈ [0, 16 mm]`) and free `y`/`z` surfaces (asymmetric `y` padding
`y ∈ [-2, 17 mm]` so `2×2×1`/`2×2×2` splits `y` into `7` vs `9` lattice layers,
and `z ∈ [-1, 9 mm]` so `2×2×2` splits `z` into `4` vs `4` layers) is evolved
for `100` steps (`Δt = 1×10⁻⁷ s`) under `PeriStatePlugin` + `PeriPoroPlugin` +
`VelocityVerletPlugin` with exponential strain-dependent permeability
(`k(θ) = k₀ exp(25 θ)`) and a superposed rigid-body drift velocity
`v_drift = [120, 110, 80] m/s` driving `256` / `480` / `676` cross-rank
particle migrations on `2×1×1` / `2×2×1` / `2×2×2`.

Both `surface_correction = "energy"` and `surface_correction = "directional"`
are gated across both `undrained_explicit` and `fixed_stress_implicit` coupling
schemes over the full 1/2/4/8-rank ladder so that:

- **`pore_pressure`** varies strongly across `x = 8 mm`, `y = 7.5 mm`, and
  `z = 4 mm` rank boundaries and drives both Biot effective-stress forces and
  nonlocal Darcy fluxes across halos;
- **`mobility`** varies dynamically in space and time (`mob_max / mob_min` of
  `7.44` / `15.06` under `energy` and `8.94` / `16.27` under `directional`) via
  `poro_update_mobility` and crosses rank boundaries via `peri_state_ghost_sync`;
- **`surface_directional`** weights (`max = 3.3498` near free `y`/`z` faces
  under `surface_correction = "directional"`) are forwarded across halos and
  consumed consistently by both `soil_peri_state` and `poro_effective_stress_force`;
- **Cross-rank particle migration** exercises `AtomData` packing/unpacking of
  all `PeriPoroAtom` and `PeriStateAtom` columns (`pore_pressure`, `storage`,
  `mobility`, `pressure_rate`, `prev_theta`, `prev_pressure`, `fixed_pressure`,
  `reference_moment`, `fluid_flux`, `flux_divergence`, `surface_directional`)
  across `x`, `y`, and `z` rank boundaries (`256` / `480` / `676` migrated
  atoms);
- **`poro_effective_stress_force`** applies periodic minimum-image wrapping to
  both deformed bond vectors `y_ij` and reference bond vectors `xi_ref` across
  the periodic `x` boundary split by `2×1×1`, `2×2×1`, and `2×2×2`;
- **`fixed_stress_implicit`** exercises matrix-free Jacobi-preconditioned
  Conjugate Gradient (`step_darcy_pressure_implicit`) with `forward_comm_overlap`
  halo exchange on every matvec and `all_reduce_sum_f64` dot products.

## Measured results

All four decompositions across both surface-correction modes and both coupling
schemes produce exact `2048` material points, `281,152` reference family
entries, and `all_finite = true` at every sampled step.

| surface correction | scheme | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n8` (`2×2×2`) | migrated (`n2`/`n4`/`n8`) | `mob_max/mob_min` | `max sdir` | `n1` mom. drift [N·s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `energy` | `undrained_explicit` | `1.68 s` | `1.13 s` | `1.05 s` | `1.89 s` | `256` / `480` / `676` | `7.44` | `1.0000` | `1.192e-15` |
| `energy` | `fixed_stress_implicit` | `2.82 s` | `2.06 s` | `1.76 s` | `2.60 s` | `256` / `480` / `676` | `15.06` | `1.0000` | `1.366e-15` |
| `directional` | `undrained_explicit` | `1.78 s` | `1.22 s` | `1.11 s` | `1.94 s` | `256` / `480` / `676` | `8.94` | `3.3498` | `1.249e-15` |
| `directional` | `fixed_stress_implicit` | `3.01 s` | `2.16 s` | `1.81 s` | `2.64 s` | `256` / `480` / `676` | `16.27` | `3.3498` | `9.538e-16` |

### `surface_correction = "energy"` — `undrained_explicit` (`β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `n_migrated` | `> 0` | `256` | `480` | `676` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `5.148e-16` | `4.079e-16` | `1.388e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `2.102e-15` | `2.102e-15` | `2.452e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.914e-15` | `1.723e-15` | `1.723e-15` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-12` | `1.919e-15` | `2.399e-15` | `2.239e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `5.276e-18` | `5.276e-18` | `5.276e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `7.014e-15` | `6.450e-15` | `7.021e-15` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `4.882e-14` | `5.301e-14` | `5.223e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `5.136e-14` | `4.984e-14` | `5.079e-14` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-11` | `4.575e-14` | `4.566e-14` | `4.511e-14` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-12` | `2.355e-14` | `2.286e-14` | `2.344e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-10` | `6.236e-13` | `6.348e-13` | `8.789e-13` | PASS |

### `surface_correction = "energy"` — `fixed_stress_implicit` (MPI Jacobi-PCG, `β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `n_migrated` | `> 0` | `256` | `480` | `676` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `6.231e-16` | `4.309e-16` | `1.665e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-10` | `3.513e-15` | `3.162e-15` | `2.635e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-10` | `1.822e-15` | `1.886e-15` | `1.617e-15` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.919e-15` | `2.399e-15` | `2.239e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `7.152e-18` | `7.152e-18` | `7.152e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-10` | `1.105e-14` | `1.104e-14` | `1.104e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-10` | `3.032e-13` | `3.044e-13` | `3.013e-13` | PASS |
| `atom_theta_rel` | `≤ 1.0e-10` | `6.952e-14` | `6.962e-14` | `6.908e-14` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-10` | `1.377e-13` | `1.380e-13` | `1.366e-13` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-11` | `1.899e-14` | `1.903e-14` | `1.968e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-9` | `6.425e-13` | `6.462e-13` | `6.477e-13` | PASS |

### `surface_correction = "directional"` — `undrained_explicit` (`β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `n_migrated` | `> 0` | `256` | `480` | `676` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `7.427e-16` | `5.095e-16` | `1.388e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `1.754e-15` | `1.933e-15` | `1.933e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.308e-15` | `1.319e-15` | `1.507e-15` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-12` | `8.782e-16` | `1.098e-15` | `1.150e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `6.939e-18` | `6.939e-18` | `6.939e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.164e-14` | `1.164e-14` | `1.164e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `7.540e-14` | `7.570e-14` | `7.788e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `8.986e-14` | `8.921e-14` | `8.989e-14` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `9.915e-16` | `9.399e-16` | `8.842e-16` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-11` | `7.391e-14` | `7.444e-14` | `7.635e-14` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-12` | `3.306e-14` | `3.273e-14` | `3.306e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-10` | `1.366e-12` | `1.387e-12` | `1.404e-12` | PASS |

### `surface_correction = "directional"` — `fixed_stress_implicit` (MPI Jacobi-PCG, `β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `n_migrated` | `> 0` | `256` | `480` | `676` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `6.231e-16` | `5.057e-16` | `1.241e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-10` | `1.405e-15` | `1.933e-15` | `1.933e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-10` | `4.854e-15` | `5.041e-15` | `4.854e-15` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-11` | `9.735e-16` | `1.246e-15` | `1.168e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `5.204e-18` | `5.204e-18` | `5.204e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-10` | `1.243e-14` | `1.242e-14` | `1.243e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-10` | `2.153e-13` | `2.149e-13` | `2.152e-13` | PASS |
| `atom_theta_rel` | `≤ 1.0e-10` | `5.954e-14` | `5.944e-14` | `5.953e-14` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `9.915e-16` | `9.399e-16` | `8.842e-16` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-10` | `1.208e-13` | `1.206e-13` | `1.207e-13` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-11` | `1.932e-14` | `1.929e-14` | `1.932e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-9` | `4.890e-13` | `4.889e-13` | `7.157e-13` | PASS |

![soil_peri_poro MPI decomposition deltas](plots/mpi_decomposition_deltas.svg)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, periodic wrapping, cross-rank migration,
  collective reductions, and MPI PCG preserve the serial algorithm; physical
  validation lives in
  [`pd_pressure_diffusion_1d`](../pd_pressure_diffusion_1d/),
  [`pd_strain_permeability`](../pd_strain_permeability/),
  [`pd_terzaghi_consolidation`](../pd_terzaghi_consolidation/),
  [`pd_terzaghi_undrained`](../pd_terzaghi_undrained/), and
  [`pd_poroelastic_mandel`](../pd_poroelastic_mandel/).
- **No Dirichlet/mirror collar BCs active under MPI.** All boundaries are
  periodic (`x`) or free (`y`, `z`); distributed mirror-collar BCs are not
  exercised here.

## Running it

```bash
# Full 1/2/4/8-rank MPI verification gate:
python3 examples/pd_poro_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
python3 examples/pd_poro_mpi_invariance/sweep.py --plot-only
```
