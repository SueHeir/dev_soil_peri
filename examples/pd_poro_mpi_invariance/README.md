# `pd_poro_mpi_invariance` — MPI decomposition invariance for `peri_poro`

Closes the MPI verification gap for coupled peridynamic poroelasticity
(`peri_poro`, `PeriPoroPlugin`): verifies distributed forward halo
synchronisation of `PeriPoroAtom`'s two `#[forward]` columns (`pore_pressure`
and `mobility`), periodic minimum-image wrapping in `poro_effective_stress_force`,
collective bulk discrete-moment reduction in `build_poro_mobility_norm`, and
MPI matrix-free Jacobi-PCG backward-Euler solves across `1×1×1`, `2×1×1`, and
`2×2×1` decompositions.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a periodic/free-surface body (`P(t) = P(0)`) and exact atom/tag/family identity; multi-rank trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), and `2×2×1` (4 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `Darwin/arm64`, Open MPI 5.0.11) |

## What it proves

A 3-D poroelastic prism (`16 × 16 × 8 = 2048` material points, `Δx = 1 mm`,
`δ = 3 mm`, `m = 3`, `E = 100 MPa`, `ν = 0.30 ≠ ¼`, `ρ = 1200 kg/m³`,
`α = 1.0`, `S_ε = 0.5 / M` so `β = 2.0 > 1`) with periodic `x` boundaries
(`x ∈ [0, 16 mm]`) and free `y`/`z` surfaces (asymmetric `y` padding
`y ∈ [-2, 17 mm]` so `2×2×1` splits `y` into `7` vs `9` lattice layers) is
evolved for `100` steps (`Δt = 1×10⁻⁷ s`) under `PeriStatePlugin` +
`PeriPoroPlugin` + `VelocityVerletPlugin` with exponential strain-dependent
permeability (`k(θ) = k₀ exp(25 θ)`).

Both `undrained_explicit` and `fixed_stress_implicit` coupling schemes are
executed across the full 1/2/4-rank ladder so that:

- **`pore_pressure`** varies strongly across `x = 8 mm` and `y = 7.5 mm` rank
  boundaries and drives both Biot effective-stress forces and nonlocal Darcy
  fluxes across halos;
- **`mobility`** varies dynamically in space and time (`mob_max / mob_min = 7.44`
  for `undrained_explicit`, `15.06` for `fixed_stress_implicit`) via
  `poro_update_mobility` and crosses rank boundaries via `peri_state_ghost_sync`;
- **`poro_effective_stress_force`** applies periodic minimum-image wrapping
  across the periodic `x` boundary split by `2×1×1` and `2×2×1`;
- **`fixed_stress_implicit`** exercises matrix-free Jacobi-preconditioned
  Conjugate Gradient (`step_darcy_pressure_implicit`) with `forward_comm_overlap`
  halo exchange on every matvec and `all_reduce_sum_f64` dot products.

## Defect uncovered and fixed

Before this gate, `poro_force_on_point` subtracted raw coordinates
`atoms.pos[j] - atoms.pos[i]` without periodic minimum-image wrapping along
periodic axes. Adding `poro_force_on_point_in_domain` and
`compute_poro_forces_in_domain` and wiring `poro_effective_stress_force` to
`Domain` eliminates the unwrapped `±L` jump on periodic bonds.

## Measured results

All three decompositions produce exact `2048` material points, `281,152`
reference family entries, and `all_finite = true` at every sampled step.

| scheme | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `mob_max/mob_min` | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|---:|
| `undrained_explicit` | `2.60 s` | `2.61 s` | `3.89 s` | `7.44` | `2.105e-17` |
| `fixed_stress_implicit` | `5.13 s` | `4.97 s` | `6.94 s` | `15.06` | `1.398e-17` |

### `undrained_explicit` (`β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `5.595e-17` | `5.681e-17` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `2.784e-15` | `3.956e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-11` | `9.570e-16` | `9.793e-16` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-12` | `2.202e-15` | `2.399e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `3.476e-18` | `3.469e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `3.024e-14` | `2.950e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `4.142e-14` | `3.840e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `3.699e-14` | `3.534e-14` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-11` | `2.597e-14` | `2.761e-14` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-12` | `1.374e-14` | `1.281e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-10` | `6.539e-13` | `6.833e-13` | PASS |

### `fixed_stress_implicit` (MPI Jacobi-PCG, `β = 2.0`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `5.117e-17` | `5.856e-17` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-10` | `3.928e-15` | `6.664e-15` | PASS |
| `p_l2_rel` (trajectory max) | `≤ 1.0e-10` | `2.745e-15` | `3.530e-15` | PASS |
| `mob_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.919e-15` | `2.399e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `3.879e-18` | `3.879e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-10` | `6.516e-14` | `6.508e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-10` | `1.520e-13` | `9.186e-14` | PASS |
| `atom_theta_rel` | `≤ 1.0e-10` | `3.370e-14` | `2.369e-14` | PASS |
| `atom_pore_pressure_rel` | `≤ 1.0e-10` | `7.283e-14` | `4.897e-14` | PASS |
| `atom_mobility_rel` | `≤ 1.0e-11` | `1.258e-14` | `1.371e-14` | PASS |
| `atom_pressure_rate_rel` | `≤ 1.0e-9` | `2.754e-13` | `2.746e-13` | PASS |

![peri_poro MPI decomposition deltas](plots/mpi_decomposition_deltas.svg)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, periodic wrapping, collective reductions, and
  MPI PCG preserve the serial algorithm; physical validation lives in
  [`pd_pressure_diffusion_1d`](../pd_pressure_diffusion_1d/),
  [`pd_strain_permeability`](../pd_strain_permeability/), and
  [`pd_terzaghi_undrained`](../pd_terzaghi_undrained/).
- **No Dirichlet/mirror collar BCs or cross-rank particle migration.**
  Displacements stay below half a lattice spacing (`max |u| < 0.5 Δx`), so
  atoms do not migrate across rank boundaries during the 100 steps.
- **No `z`-axis rank split.** Covers `1×1×1`, `2×1×1`, and `2×2×1` (`x` and
  `y` splits); a `2×2×2` split requires a thicker `z` extent (`L_z ≥ 16 Δx`).

## Running it

```bash
# Full 1/2/4-rank MPI verification gate:
python3 examples/pd_poro_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
python3 examples/pd_poro_mpi_invariance/sweep.py --plot-only
```
