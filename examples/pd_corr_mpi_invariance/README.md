# `pd_corr_mpi_invariance` — MPI decomposition invariance for `peri_corr`

Closes the MPI verification gap for non-ordinary state-based (correspondence)
peridynamics (`peri_corr`): prior correspondence gates (`pd_corr_finite_strain`,
`pd_corr_zero_energy`) run single-process only, leaving distributed halo
synchronisation of `PeriCorrAtom`'s four `#[forward]` columns (`def_grad`,
`pk_inv`, `ref_pos`, `valid`) untested under multi-rank domain decomposition.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a periodic box (`P(t) = P(0)`) and exact atom/tag/family identity; multi-rank trajectories are compared against the `1×1×1` reference to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), and `2×2×1` (4 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D periodic cubic lattice (`16 × 16 × 8 = 2048` material points,
`Δx = 1 mm`, `δ = 3 mm`, `m = 3`, compressible neo-Hookean `E = 1 GPa`,
`ν = 0.30`, `ρ = 1200 kg/m³`) is evolved for `400` Velocity-Verlet steps
(`Δt = 2×10⁻⁸ s`, `T = 8.0 μs`, exceeding one subdomain P-wave transit) under
stabilised correspondence dynamics (`PeriCorrPlugin` with
`influence = "inverse_length"`, `partial_volume = "linear"`,
`stabilisation_coeff = 0.1`).

The initial condition superposes a coupled 3-D non-affine finite-strain wave
(`A = 1.5×10⁻⁴ m`, `V = 15 m/s`, producing `‖F − I‖_F` RMS `≈ 0.051` and
`max |u| ≈ 0.238 mm`) with a 3-D checkerboard perturbation (`A_hg = 10⁻⁵ m`,
`V_hg = 5 m/s`), ensuring that across every rank boundary:

- `def_grad` (`F`) varies spatially and is forwarded to ghosts for partner
  stabilisation force evaluation `T_stab(j, -ξ_ij, -y_ij)`;
- `pk_inv` (`P(F) K⁻¹`) varies nonlinearly across all nine components and is
  forwarded to ghosts for partner correspondence force evaluation `T_corr(j)`;
- `ref_pos` is forwarded to ghosts for reference bond vectors `ξ_ij`;
- `valid` is forwarded to ghosts and checked on every bond in
  `correspondence_force`.

The identical problem is run under three decompositions of the same box
(`L_x = 16 mm`, `L_y = 16 mm`, `L_z = 8 mm`; every subdomain width is at least
`8 Δx = 8 mm > 2(δ + Δx/2) = 7 mm`):

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`mini-2`) |
|---|---|---|---|---:|
| `n1` | `1×1×1` | 1 | none (serial reference) | `8.54 s` |
| `n2` | `2×1×1` | 2 | `x = 0.008 m` | `5.94 s` |
| `n4` | `2×2×1` | 4 | `x = 0.008 m` and `y = 0.008 m` | `6.17 s` |

## Measured results

With `[neighbor] every = 1`, `check = false`, `sort_every = 0`, the only
difference across decompositions is floating-point reduction order. All 2048
points remain valid (`n_valid = 2048`) with `364,544` reference family entries
and `all_finite = true` on every rank count (`KE_end = 0.8054 J`,
`‖F − I‖_L2 = 2.295`, `‖P K⁻¹‖_L2 = 4.021×10¹⁹`, `‖f‖_L2 = 1297.5 N`).

Serial (`1×1×1`) momentum drift: `1.142e-16 N·s` (gate `≤ 1e-12 N·s`).

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | PASS |
| `valid_mismatch` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `8.000e-17` | `5.538e-17` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `8.656e-17` | `8.514e-17` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `4.292e-15` | `4.635e-15` | PASS |
| `f_dev_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.868e-15` | `2.076e-15` | PASS |
| `pk_inv_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.458e-15` | `2.094e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `1.802e-15` | `1.755e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `8.674e-18` | `8.674e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.616e-13` | `1.630e-13` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `9.089e-14` | `9.124e-14` | PASS |
| `atom_def_grad_abs` | `≤ 1.0e-11` | `2.824e-15` | `2.825e-15` | PASS |
| `atom_pk_inv_rel` | `≤ 1.0e-11` | `2.962e-14` | `3.077e-14` | PASS |

![peri_corr MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange and domain decomposition preserve the serial
  algorithm, not that the correspondence constitutive model is physically
  accurate; physical validation lives in [`pd_corr_finite_strain`](../pd_corr_finite_strain/)
  and [`pd_corr_zero_energy`](../pd_corr_zero_energy/).
- **Periodic cubic lattice without free surfaces or bond breakage.** Every point
  has a complete family and `valid == 1.0` throughout; the `valid == 0.0` branch
  (singular `K` or `det(F) ≤ 0` near a severely distorted or broken region) is
  not triggered on ghost rows here.
- **Halo exchange without cross-rank particle migration.** Displacements stay
  below half a lattice spacing (`max |u| ≈ 0.24 mm < 0.5 mm`), so atoms do not
  migrate across rank boundaries during the 400 steps; `AtomData` exchange
  packing of `k_inv` and `shape_trace` under large bulk advection across rank
  boundaries is not exercised here.
- **3-D `z`-axis split not included.** The ladder covers `1×1×1`, `2×1×1`, and
  `2×2×1` (`x` and `y` boundaries); a `2×2×2` (8-rank) split requires `L_z ≥ 16 Δx`
  and is left for a larger run.

## Running it

```bash
# Full 1/2/4-rank MPI verification gate:
$BENCH_PYTHON examples/pd_corr_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_corr_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
