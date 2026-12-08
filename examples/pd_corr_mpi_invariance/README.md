# `pd_corr_mpi_invariance` — MPI decomposition invariance for `soil_peri_corr`

Verifies distributed MPI decomposition invariance for non-ordinary state-based
(correspondence) peridynamics (`soil_peri_corr`), covering all four `#[forward]`
halo columns (`def_grad`, `pk_inv`, `ref_pos`, `valid`), cross-rank `AtomData`
exchange of local-only columns (`k_inv`, `shape_trace`), the `valid == 0`
ghost-partner branch, and full 3-D `2×2×2` (8-rank) domain splits including
the `z` axis.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a periodic box (`P(t) = P(0)`) and exact atom/tag/family/validity identity; multi-rank trajectories are compared against the `1×1×1` reference to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), `2×2×1` (4 ranks), and `2×2×2` (8 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D periodic cubic lattice (`16 × 16 × 16 = 4096` material points,
`Δx = 1 mm`, `δ = 3 mm`, `m = 3`, compressible neo-Hookean `E = 1 GPa`,
`ν = 0.30`, `ρ = 1200 kg/m³`) is evolved for `400` Velocity-Verlet steps
(`Δt = 2×10⁻⁸ s`, `T = 8.0 μs`, exceeding one subdomain P-wave transit) under
stabilised correspondence dynamics (`PeriCorrPlugin` with
`influence = "inverse_length"`, `partial_volume = "linear"`,
`stabilisation_coeff = 0.1`). Every subdomain width under `1×1×1`, `2×1×1`,
`2×2×1`, and `2×2×2` is at least `8 Δx = 8 mm > 2(δ + Δx/2) = 7 mm`.

Two cases are run across the full 1/2/4/8-rank ladder:

1. **`baseline`:** Coupled 3-D non-affine finite-strain wave
   (`A = 1.5×10⁻⁴ m`, `V = 15 m/s`) plus 3-D checkerboard perturbation
   (`A_hg = 10⁻⁵ m`, `V_hg = 5 m/s`), zero rigid-body drift, all `4096` points
   valid (`n_valid = 4096`). Exercises forward halo sync of `def_grad`,
   `pk_inv`, `ref_pos`, and `valid` across `x`, `y`, and `z` rank boundaries.
2. **`migration_and_invalid`:** Same perturbation plus uniform rigid-body drift
   `v_drift = [250, 200, 150] m/s` (advecting particles by `[2.0, 1.6, 1.2] Δx`
   across `x`, `y`, and `z` rank boundaries so `1024` / `1788` / `2076` atoms
   migrate between ranks on `2×1×1` / `2×2×1` / `2×2×2`, directly exercising
   `AtomData` exchange packing/unpacking of `k_inv`, `shape_trace`, and
   `BondStore`), and severing outgoing bonds on `12` deterministic points
   adjacent to the `x = 8 mm`, `y = 8 mm`, and `z = 8 mm` rank-split planes so
   those points evaluate `F_i = 0 ⇒ valid = 0` (`n_valid = 4084`) while their
   cross-rank neighbours still hold intact bonds and must execute the
   `corr.valid[j] <= 0.0` ghost branch in `corr_force_on_point`.

## Measured results

With `[neighbor] every = 1`, `check = false`, `sort_every = 0`, the only
difference across decompositions is floating-point reduction order. Both cases
record `729,088` reference family entries and `all_finite = true` on every rank
count.

| case | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n8` (`2×2×2`) | migrated (`n2`/`n4`/`n8`) | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | `20.37 s` | `13.33 s` | `13.79 s` | `15.31 s` | `0 / 0 / 0` | `4.130e-16` |
| `migration_and_invalid` | `21.75 s` | `16.02 s` | `13.43 s` | `16.89 s` | `1024 / 1788 / 2076` | `1.161e-14` |

### `baseline` (`n_valid = 4096`, `KE_end = 1.116 J`, `‖F − I‖_L2 = 3.242`, `‖f‖_L2 = 1715.8 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `valid_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `3.006e-16` | `2.283e-16` | `1.039e-16` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `4.555e-16` | `4.143e-16` | `3.995e-16` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `3.950e-15` | `4.310e-15` | `3.232e-15` | PASS |
| `f_dev_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.997e-15` | `2.997e-15` | `3.388e-15` | PASS |
| `pk_inv_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.426e-15` | `2.839e-15` | `2.625e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.763e-15` | `2.417e-15` | `2.763e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.399e-17` | `1.230e-17` | `1.401e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.247e-13` | `1.254e-13` | `1.264e-13` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.881e-13` | `1.663e-13` | `1.908e-13` | PASS |
| `atom_def_grad_abs` | `≤ 1.0e-11` | `3.272e-15` | `3.272e-15` | `3.392e-15` | PASS |
| `atom_pk_inv_rel` | `≤ 1.0e-11` | `4.229e-14` | `4.376e-14` | `4.061e-14` | PASS |
| `atom_k_inv_rel` | `≤ 1.0e-12` | `1.279e-15` | `1.279e-15` | `1.279e-15` | PASS |
| `atom_shape_trace_rel` | `≤ 1.0e-12` | `1.148e-15` | `1.148e-15` | `1.148e-15` | PASS |

### `migration_and_invalid` (`n_valid = 4084`, `12` invalid seeds, `KE_end = 308.3 J`, `‖f‖_L2 = 1710.4 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `valid_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `9.940e-15` | `2.857e-15` | `2.118e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `1.271e-14` | `8.776e-15` | `7.328e-15` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `4.762e-15` | `3.663e-15` | `3.326e-15` | PASS |
| `f_dev_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.475e-15` | `2.996e-15` | `2.996e-15` | PASS |
| `pk_inv_l2_rel` (trajectory max) | `≤ 1.0e-11` | `3.295e-15` | `3.403e-15` | `3.203e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.529e-15` | `2.335e-15` | `2.529e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.026e-17` | `1.012e-17` | `1.059e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `2.159e-14` | `2.169e-14` | `2.139e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.456e-13` | `1.415e-13` | `1.487e-13` | PASS |
| `atom_def_grad_abs` | `≤ 1.0e-11` | `2.807e-15` | `3.455e-15` | `3.258e-15` | PASS |
| `atom_pk_inv_rel` | `≤ 1.0e-11` | `3.785e-14` | `4.627e-14` | `4.138e-14` | PASS |
| `atom_k_inv_rel` | `≤ 1.0e-12` | `1.279e-15` | `1.279e-15` | `1.279e-15` | PASS |
| `atom_shape_trace_rel` | `≤ 1.0e-12` | `1.148e-15` | `1.148e-15` | `1.148e-15` | PASS |

![soil_peri_corr MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, migration packing, and domain decomposition
  preserve the serial algorithm, not that the correspondence constitutive model
  is physically accurate; physical validation lives in
  [`pd_corr_finite_strain`](../pd_corr_finite_strain/) and
  [`pd_corr_zero_energy`](../pd_corr_zero_energy/).
- **Periodic cubic lattice without free surfaces or dynamic bond breakage.**
  The `valid == 0` ghost branch is triggered deterministically by severing
  outgoing bonds on 12 boundary-adjacent points at `t = 0` rather than by
  dynamic crack propagation or free-surface distortion.
- **Single isotropic material (`ntypes = 1`).** Multi-material correspondence
  interfaces and per-point anisotropic direction fields are not exercised here.

## Running it

```bash
# Full 1/2/4/8-rank MPI verification gate (baseline + migration/invalid-ghost):
$BENCH_PYTHON examples/pd_corr_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_corr_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
