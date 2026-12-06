# dev_soil_peri Numerical and Software Verification

This document records evidence that `dev_soil_peri` is parallel-correct,
reproducible, and wired through its public SOIL/GRASS plugin interfaces as
intended. These checks are release gates for numerical and software integrity,
not independent physical validation against experiment or continuum theory.

Scientific validation and analytical/reference comparisons live in
[`VALIDATION.md`](VALIDATION.md).

## MPI decomposition invariance

### Correspondence peridynamics (`peri_corr`) 1/2/4/8-rank halo sync, migration, and `valid == 0` ghost branch

[`pd_corr_mpi_invariance`](pd_corr_mpi_invariance/README.md) compares identical
3-D periodic stabilised neo-Hookean correspondence runs (`PeriCorrPlugin`,
`g = 0.1`, `16 × 16 × 16 = 4096` points, `400` Velocity-Verlet steps) across
`1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` (8-rank `z`-split) MPI decompositions
for two cases: `baseline` (all `4096` points valid, zero drift) and
`migration_and_invalid` (uniform rigid-body drift `[250, 200, 150] m/s` driving
`1024`/`1788`/`2076` cross-rank particle migrations on `n2`/`n4`/`n8` to
exercise `AtomData` exchange of local-only `k_inv`/`shape_trace`, plus `12`
boundary-adjacent points with severed outgoing bonds so `valid == 0` exercises
the `corr.valid[j] <= 0.0` ghost branch). It checks exact atom/tag,
family-entry, and `valid` identity, global momentum conservation, trajectory
`KE`/`F`/`P K⁻¹`/`force` norms, and per-atom final-step agreement of
`def_grad`, `pk_inv`, `ref_pos`, `valid`, `k_inv`, `shape_trace`, `pos`, `vel`,
and `force` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact periodic momentum invariant).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `baseline`: `n1` `20.37 s`, `n2` `13.33 s`, `n4` `13.79 s`,
  `n8` `15.31 s`; `migration_and_invalid`: `n1` `21.75 s`, `n2` `16.02 s`,
  `n4` `13.43 s`, `n8` `16.89 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries` (`729,088`), `valid_mismatch`, and `atom_ref_pos_abs` across
  both cases and `2×1×1`/`2×2×1`/`2×2×2`; worst-case per-atom deltas are
  `pos 1.40e-17 m` (gate `1e-12`), `vel rel 1.26e-13` (gate `1e-11`),
  `force rel 1.91e-13` (gate `1e-11`), `def_grad 3.45e-15` (gate `1e-11`),
  `pk_inv rel 4.63e-14` (gate `1e-11`), `k_inv rel 1.28e-15` (gate `1e-12`),
  and `shape_trace rel 1.15e-15` (gate `1e-12`); momentum drift
  `≤ 1.16e-14 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses a single isotropic material (`ntypes = 1`) on a periodic lattice without
  free surfaces or dynamic crack propagation (`valid == 0` is seeded at `t = 0`).

![peri_corr MPI decomposition deltas](pd_corr_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Bond-based reference family and fracture decomposition checks

- [`peri_family_consistency`](peri_family_consistency/README.md) compares
  `1×1×1` vs `2×1×1` SOIL neighbour/halo-backed reference-family construction,
  deterministic notch breakage, damage sum, and crack span.
- [`bb_plate_fracture`](bb_plate_fracture/README.md) includes
  `verify_decomposition.py`, which reruns the serial fracture gate and then
  compares `1×1×1` vs `2×1×1` trajectories within a stated f64 reduction
  envelope.

### Peridynamic heat conduction (`peri_thermal`) 1/2/4-rank halo sync

[`pd_thermal_mpi_invariance`](pd_thermal_mpi_invariance/README.md) compares
identical 3-D insulated, heterogeneous, surface-corrected peridynamic heat
conduction runs (`PeriThermalPlugin` / `ThermalDefaultPlugins`,
`16 × 16 × 8 = 2048` points, `m = 3`, `400` explicit forward-Euler steps,
`[neighbor] check = true` on stationary points so `thermal_ghost_sync` is the
sole cross-rank update path after step 0) across `1×1×1`, `2×1×1`, and `2×2×1`
MPI decompositions. It verifies exact atom/tag and family-entry identity,
discrete thermal energy conservation `E(t) = E(0)`, transient trajectory
`T_min`/`T_max`/`T_rms`/`‖q̇‖_L2`, and per-atom final-step agreement of all
three forwarded `PeriThermalAtom` fields (`temperature`, `conductivity`,
`surface_correction`) plus `heat_rate` and `ref_pos` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact insulated discrete energy
  conservation).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`,
  Open MPI 5.0.11) — `n1`: `1.19 s`, `n2`: `0.84 s`, `n4`: `0.90 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `atom_ref_pos_abs`, and `atom_cond_abs`; discrete energy
  drift `≤ 2.21e-15` on `n1` and `≤ 1.11e-15` on `n2`/`n4` (gate `1e-12`);
  worst-case trajectory and per-atom deltas across `2×1×1` and `2×2×1` are
  `energy_delta_rel 2.21e-15` (gate `1e-12`), `t_rms_rel 2.04e-15` (gate
  `1e-12`), `heat_rate_l2_rel 1.30e-15` (gate `1e-11`), `atom_temp_abs 5.68e-14 K`
  (`rel 1.35e-16`, gates `1e-11` / `1e-12`), `atom_heat_rate_rel 1.95e-14`
  (gate `1e-11`), and `atom_surf_corr_abs 1.83e-15` (gate `1e-13`). No
  halo-sync defects were found in `peri_thermal`.
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses an insulated stationary block without `FixedLayer` Dirichlet collars,
  volumetric heat sources, periodic boundaries, or cross-rank particle
  migration; covers `x` and `y` rank splits (`1×1×1`, `2×1×1`, `2×2×1`) but not
  a `z` split.

![peri_thermal MPI decomposition deltas](pd_thermal_mpi_invariance/plots/mpi_decomposition_deltas.png)
### Ordinary state-based peridynamics (`peri_state`) 1/2/4/8-rank multi-material halo sync, reductions, and migration

[`pd_state_mpi_invariance`](pd_state_mpi_invariance/README.md) compares
identical 3-D heterogeneous two-material (`ntypes = 2`) linear peridynamic
solid (LPS) runs (`PeriStatePlugin`, `lps_stiff` `ν = 0.32` + `lps_soft`
`ν = 0.28`, `16 × 16 × 16 = 4096` points, periodic `x` with padded free
`y`/`z` surfaces, `surface_correction = "energy"`, `400` Velocity-Verlet steps
with rigid-body drift `[250, 200, 200] m/s` driving `1024`/`1216`/`1396`
cross-rank migrations) across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` (8-rank
`z`-split) MPI decompositions for both `weighted_volume = "discrete"` and
`weighted_volume = "analytic"`. It exercises `state_ghost_sync` forward
exchange of all four `PeriStateAtom` fields (`theta`, `weighted_volume`,
`surface_dilatation`, `surface_deviatoric`), per-type discrete-bulk
surface-correction collective reductions (where each `2×2×2` rank starts with
zero atoms of the other material), cross-rank particle migration across `x`,
`y`, and `z` boundaries, exact atom/tag/type/family/interior-count identity,
and global linear momentum conservation.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact linear momentum invariant).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `discrete`: `n1` `10.84 s`, `n2` `6.90 s`, `n4` `5.94 s`,
  `n8` `19.21 s`; `analytic`: `n1` `11.54 s`, `n2` `8.67 s`, `n4` `7.74 s`,
  `n8` `29.75 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `atom_type_mismatch`, `family_entries` (`616,512`), and `n_interior`
  (`1600`); worst-case per-atom deltas across `discrete`/`analytic` and
  `2×1×1`/`2×2×1`/`2×2×2` are `pos 1.84e-17 m` (gate `1e-12`),
  `vel rel 3.13e-14` (gate `1e-11`), `force rel 1.08e-13` (gate `1e-11`),
  `theta rel 5.97e-14` (gate `1e-11`), `weighted_volume rel 1.53e-15` (gate
  `1e-12`), `surface_dilatation rel 1.69e-14` (gate `1e-12`), and
  `surface_deviatoric rel 1.89e-14` (gate `1e-12`); momentum drift
  `≤ 2.49e-14 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses elastic bonds without dynamic fracture and keeps all 8 ranks non-empty.

![peri_state MPI decomposition deltas](pd_state_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Spatially varying anisotropic direction fields (`pd_aniso_mpi_invariance`)

- **Status:** **WITHHELD** on `main` — `PeriAnisoAtom::direction` (and
  `#[forward] PeriAnisoAtom::ref_pos`) and `PeriCorrAtom::direction` are not
  present on `main` yet (they live on unmerged branch
  `auto/cfd-peri-anisotropic-bonds`, commit `b4a52ea`). Add the 1/2/4-rank
  `examples/pd_aniso_mpi_invariance/` gate once `cfd-peri-anisotropic-bonds`
  merges to `main`.
