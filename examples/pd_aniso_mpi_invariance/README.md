# `pd_aniso_mpi_invariance` — MPI decomposition invariance for spatially varying anisotropic direction fields

Verifies distributed MPI decomposition invariance for spatially varying 3-D
material direction and orthonormal frame fields in both anisotropic
peridynamics crates on `dev_soil_peri`:

- **`soil_peri_aniso` (`aniso_bond`):** `PeriAnisoPlugin` with smooth directional
  micromodulus (`c_par = 4×10²⁰`, `c_perp = 1×10²⁰ N/m⁶`,
  `partial_volume = "linear"`), exercising `#[forward]` halo exchange and
  cross-rank `AtomData` migration of `PeriAnisoAtom::direction`,
  `PeriAnisoAtom::ref_pos`, and `PeriAnisoAtom::surface_correction`.
- **`soil_peri_corr` (`corr_ti`):** `PeriCorrPlugin` with 5-constant transversely
  isotropic elasticity (`[peri_corr.transversely_isotropic]`,
  `stabilisation_coeff = 0.1`, `influence = "inverse_length"`,
  `partial_volume = "linear"`), exercising `#[forward]` halo exchange and
  cross-rank `AtomData` migration of `PeriCorrAtom::direction`, `ref_pos`,
  `def_grad`, `pk_inv`, `valid`, `k_inv`, and `shape_trace`.
- **`soil_peri_corr` (`corr_ortho`):** `PeriCorrPlugin` with built-in 9-constant
  orthotropic elasticity (`[[peri_corr.materials]]`, `law = "orthotropic"`,
  `stabilisation_coeff = 0.1`, `influence = "inverse_length"`,
  `partial_volume = "linear"`) and a spatially varying 3-D right-handed
  orthonormal frame field `(d1(X), d2(X))` (`set_corr_frame_field`), explicitly
  gating `#[forward]` halo exchange and cross-rank `AtomData` migration of
  `PeriCorrAtom::direction2` alongside `direction`, `ref_pos`, `def_grad`,
  `pk_inv`, `valid`, `k_inv`, and `shape_trace`.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact conservation of global linear momentum on a periodic box (`P(t) = P(0)`, confirming Newton's 3rd law across spatially varying `d(X)` rank boundaries) and exact atom/tag/family/direction identity; multi-rank trajectories are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), `2×2×1` (4 ranks), and `2×2×2` (8 ranks, `z`-split) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D periodic cubic lattice (`16 × 16 × 16 = 4096` material points,
`Δx = 1 mm`, `δ = 3 mm`, `m = 3`, `ρ = 1600 kg/m³`) is initialised with a
smooth 3-D periodic unit direction field `d(X)` varying across all three
coordinate axes (`max |‖d‖ − 1| ≤ 2.22×10⁻¹⁶`, component standard deviations
`[0.669, 0.670, 0.321]`), a coupled 3-D non-affine wave plus checkerboard
perturbation, and a uniform rigid-body drift velocity that advects hundreds to
thousands of points across `x`, `y`, and `z` rank boundaries over `400`
Velocity-Verlet steps. Every subdomain width under `1×1×1`, `2×1×1`, `2×2×1`,
and `2×2×2` is at least `8 Δx = 8 mm > 2(δ + Δx/2) = 7 mm`, so halo exchange
spans only immediate neighbour ranks with unique minimum-image wrapping.

Three cases are run across the full 1/2/4/8-rank ladder:

1. **`aniso_bond` (`soil_peri_aniso`):** Smooth directional micromodulus law
   (`c_par = 4×10²⁰`, `c_perp = 1×10²⁰ N/m⁶`, `4:1` stiffness contrast),
   `Δt = 2×10⁻⁸ s` (`T = 8.0 μs`), drift `v_drift = [250, 200, 150] m/s`
   driving `1024` / `1781` / `2071` cross-rank particle migrations on
   `2×1×1` / `2×2×1` / `2×2×2`.
2. **`corr_ti` (`soil_peri_corr`):** 5-constant transversely isotropic correspondence
   law (`E_a = 140 GPa`, `E_t = 10 GPa`, `ν_a = 0.30`, `ν_t = 0.40`,
   `G_a = 5 GPa`, `g = 0.1`), `Δt = 1×10⁻⁸ s` (`T = 4.0 μs`), drift
   `v_drift = [350, 280, 220] m/s` driving `519` / `967` / `1357` cross-rank
   particle migrations on `2×1×1` / `2×2×1` / `2×2×2`.
3. **`corr_ortho` (`soil_peri_corr`, built-in `law = "orthotropic"`):** 9-constant
   orthotropic correspondence law (`E_1 = 120 GPa`, `E_2 = 24 GPa`,
   `E_3 = 10 GPa`, `ν_12 = 0.28`, `ν_13 = 0.32`, `ν_23 = 0.40`,
   `G_12 = 7.5 GPa`, `G_13 = 5.0 GPa`, `G_23 = 3.0 GPa`, `g = 0.1`) with a
   smooth 3-D periodic orthonormal frame field `(d1(X), d2(X))` having an
   independent spatially varying roll angle `ψ(X)` around `d1(X)`
   (`max |‖d2‖ − 1| ≤ 2.22×10⁻¹⁶`, `max |d1·d2| ≤ 1.39×10⁻¹⁶`, `d2` component
   standard deviations `[0.523, 0.522, 0.672]`), `Δt = 1×10⁻⁸ s` (`T = 4.0 μs`),
   drift `v_drift = [350, 280, 220] m/s` driving `520` / `968` / `1359`
   cross-rank particle migrations and `37,122` / `56,348` / `84,580` ghost halo
   entries on `2×1×1` / `2×2×1` / `2×2×2`.

## Measured results

With `[neighbor] every = 1`, `check = false`, `sort_every = 0`, the only
difference across decompositions is floating-point reduction order. All three
cases record `729,088` reference family entries and `all_finite = true` on
every rank count.

| case | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n8` (`2×2×2`) | migrated (`n2`/`n4`/`n8`) | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|---:|---:|
| `aniso_bond` | `20.75 s` | `18.25 s` | `22.47 s` | `27.26 s` | `1024 / 1781 / 2071` | `1.140e-14` |
| `corr_ti` | `22.34 s` | `19.92 s` | `27.84 s` | `34.00 s` | `519 / 967 / 1357` | `1.643e-14` |
| `corr_ortho` | `21.17 s` | `13.77 s` | `12.87 s` | `16.69 s` | `520 / 968 / 1359` | `1.469e-14` |

### `aniso_bond` (`soil_peri_aniso`, `KE_end = 424.2 J`, `‖f‖_L2 = 7478.8 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `1.275e-14` | `8.449e-15` | `6.504e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `1.262e-14` | `9.733e-15` | `9.436e-15` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `6.788e-15` | `6.005e-15` | `5.613e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.797e-15` | `2.214e-15` | `1.824e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_dir_abs` | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `1.980e-17` | `1.970e-17` | `2.135e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `6.880e-14` | `7.137e-14` | `6.210e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `3.387e-13` | `3.328e-13` | `3.767e-13` | PASS |

### `corr_ti` (`soil_peri_corr` TI, `n_valid = 4096`, `KE_end = 952.7 J`, `‖F − I‖_L2 = 3.087`, `‖f‖_L2 = 75321.5 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `valid_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `9.870e-15` | `9.750e-15` | `3.140e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `1.203e-14` | `1.464e-14` | `9.017e-15` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `2.710e-15` | `2.333e-15` | `2.399e-15` | PASS |
| `f_dev_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.997e-15` | `3.312e-15` | `3.388e-15` | PASS |
| `pk_inv_l2_rel` (trajectory max) | `≤ 1.0e-11` | `3.403e-15` | `3.486e-15` | `3.704e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `4.116e-15` | `3.675e-15` | `3.969e-15` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_dir_abs` | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `2.429e-17` | `2.453e-17` | `2.459e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `6.761e-14` | `7.723e-14` | `7.984e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.252e-13` | `1.262e-13` | `1.258e-13` | PASS |
| `atom_def_grad_abs` | `≤ 1.0e-11` | `3.567e-15` | `3.339e-15` | `3.557e-15` | PASS |
| `atom_pk_inv_rel` | `≤ 1.0e-11` | `4.232e-14` | `3.508e-14` | `3.798e-14` | PASS |
| `atom_k_inv_rel` | `≤ 1.0e-12` | `1.279e-15` | `1.279e-15` | `1.279e-15` | PASS |
| `atom_shape_trace_rel` | `≤ 1.0e-12` | `1.148e-15` | `1.148e-15` | `1.148e-15` | PASS |

### `corr_ortho` (`soil_peri_corr` built-in `law = "orthotropic"`, `n_valid = 4096`, `KE_end = 981.8 J`, `‖F − I‖_L2 = 2.914`, `‖f‖_L2 = 59156.6 N`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | `2×2×2` vs `1×1×1` | status |
|---|---:|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` / `valid_mismatch` | `0` | `0` | `0` | `0` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `1.040e-14` | `9.702e-15` | `3.301e-15` | PASS |
| `momentum_delta` [N·s] | `≤ 1.0e-12` | `1.203e-14` | `1.464e-14` | `8.694e-15` | PASS |
| `ke_rel` (trajectory max) | `≤ 1.0e-11` | `3.277e-15` | `3.394e-15` | `3.394e-15` | PASS |
| `f_dev_l2_rel` (trajectory max) | `≤ 1.0e-11` | `2.997e-15` | `2.997e-15` | `3.388e-15` | PASS |
| `pk_inv_l2_rel` (trajectory max) | `≤ 1.0e-11` | `5.010e-15` | `4.731e-15` | `5.149e-15` | PASS |
| `force_l2_rel` (trajectory max) | `≤ 1.0e-11` | `3.330e-15` | `2.976e-15` | `4.094e-15` | PASS |
| `ghost_dir_abs` (halo `d1`) | `≤ 1.0e-14` | `2.719e-16` | `2.719e-16` | `2.719e-16` | PASS |
| `ghost_dir2_abs` (halo `d2`) | `≤ 1.0e-14` | `3.422e-16` | `3.422e-16` | `3.422e-16` | PASS |
| `atom_ref_pos_abs` [m] | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_dir_abs` (`d1`) | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_dir2_abs` (`d2`) | `≤ 1.0e-15` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `2.262e-17` | `2.033e-17` | `1.957e-17` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `6.942e-14` | `6.997e-14` | `8.174e-14` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.612e-13` | `1.423e-13` | `1.402e-13` | PASS |
| `atom_def_grad_abs` | `≤ 1.0e-11` | `3.517e-15` | `3.240e-15` | `3.323e-15` | PASS |
| `atom_pk_inv_rel` | `≤ 1.0e-11` | `5.275e-14` | `5.674e-14` | `5.289e-14` | PASS |
| `atom_k_inv_rel` | `≤ 1.0e-12` | `1.279e-15` | `1.279e-15` | `1.279e-15` | PASS |
| `atom_shape_trace_rel` | `≤ 1.0e-12` | `1.148e-15` | `1.148e-15` | `1.148e-15` | PASS |

![Spatially varying anisotropic direction field MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange, migration packing, and domain decomposition
  preserve the serial algorithm, not that the anisotropic constitutive models
  are physically accurate; physical validation lives in
  [`pd_anisotropic_response`](../pd_anisotropic_response/),
  [`pd_anisotropic_stiffness`](../pd_anisotropic_stiffness/), and
  [`pd_anisotropic_off_axis`](../pd_anisotropic_off_axis/).
- **Periodic cubic lattice without free surfaces or dynamic bond breakage.**
  `surface_correction = "none"` on `aniso_bond` (uniform interior factors
  `[1, 1, 1]`), and both cases stay elastic without critical-stretch fracture.
- **Single material type (`ntypes = 1`).** Multi-material anisotropic interfaces
  and `FiberMatrix` discrete-bond laws are not exercised here.

## Running it

```bash
# Full 1/2/4/8-rank MPI verification gate (aniso_bond + corr_ti + corr_ortho):
$BENCH_PYTHON examples/pd_aniso_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_aniso_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
