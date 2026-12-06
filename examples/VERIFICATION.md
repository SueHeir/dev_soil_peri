# dev_soil_peri Numerical and Software Verification

This document records evidence that `dev_soil_peri` is parallel-correct,
reproducible, and wired through its public SOIL/GRASS plugin interfaces as
intended. These checks are release gates for numerical and software integrity,
not independent physical validation against experiment or continuum theory.

Scientific validation and analytical/reference comparisons live in
[`VALIDATION.md`](VALIDATION.md).

## MPI decomposition invariance

### Correspondence peridynamics (`peri_corr`) 1/2/4-rank halo sync

[`pd_corr_mpi_invariance`](pd_corr_mpi_invariance/README.md) compares identical
3-D periodic stabilised neo-Hookean correspondence runs (`PeriCorrPlugin`,
`g = 0.1`, `16 × 16 × 8 = 2048` points, `400` Velocity-Verlet steps) across
`1×1×1`, `2×1×1`, and `2×2×1` MPI decompositions. It checks exact atom/tag,
family-entry, and `valid` identity, global momentum conservation, trajectory
`KE`/`F`/`P K⁻¹`/`force` norms, and per-atom final-step agreement of all four
forwarded `PeriCorrAtom` fields (`def_grad`, `pk_inv`, `ref_pos`, `valid`) plus
`pos`, `vel`, and `force` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact periodic momentum invariant).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`,
  Open MPI 5.0.11) — `n1`: `8.54 s`, `n2`: `5.94 s`, `n4`: `6.17 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `valid_mismatch`, and `atom_ref_pos_abs`; worst-case
  per-atom deltas across `2×1×1` and `2×2×1` are `pos 8.67e-18 m` (gate
  `1e-12`), `vel rel 1.63e-13` (gate `1e-11`), `force rel 9.12e-14` (gate
  `1e-11`), `def_grad 2.82e-15` (gate `1e-11`), and `pk_inv rel 3.08e-14`
  (gate `1e-11`); momentum drift `≤ 1.14e-16 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses a periodic lattice without free surfaces, bond breakage (`valid == 0`
  ghost branch), or cross-rank particle migration (`max |u| < 0.5 Δx`); covers
  `x` and `y` rank splits (`1×1×1`, `2×1×1`, `2×2×1`) but not a `z` split.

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
### Ordinary state-based peridynamics (`peri_state`) 1/2/4-rank halo sync and surface-correction reductions

[`pd_state_mpi_invariance`](pd_state_mpi_invariance/README.md) compares
identical 3-D linear peridynamic solid (LPS) runs (`PeriStatePlugin`,
`ν = 0.30 ≠ ¼`, `16 × 16 × 10 = 2560` points, periodic `x` with free `y`/`z`
surfaces and asymmetric `y` padding, `surface_correction = "energy"`, `400`
Velocity-Verlet steps) across `1×1×1`, `2×1×1`, and `2×2×1` MPI decompositions
for both `weighted_volume = "discrete"` and `weighted_volume = "analytic"`. It
exercises `state_ghost_sync` forward exchange of all four `PeriStateAtom`
fields (`theta`, `weighted_volume`, `surface_dilatation`, `surface_deviatoric`)
and rank-count invariance of the discrete-bulk surface-correction collective
reductions, alongside exact atom/tag/family/interior-count identity and global
linear momentum conservation.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact linear momentum invariant).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `discrete`: `n1` `4.82 s`, `n2` `3.24 s`, `n4` `3.01 s`;
  `analytic`: `n1` `4.97 s`, `n2` `3.35 s`, `n4` `3.48 s`.
- **Result:** **PASS** (after fixing missing periodic minimum-image wrapping in
  `compute_dilatation` / `state_force_on_point` / `collect_existing_family`,
  non-collective early returns before MPI reductions in `build_state_families`,
  and missing step-0 ghost sync in `PeriStateDataPlugin`). Exact `0` mismatch
  on `atom_count`, `tag_mismatch`, `family_entries` (`364,992`), and
  `n_interior` (`640`); worst-case per-atom deltas across `discrete`/`analytic`
  and `2×1×1`/`2×2×1` are `pos 1.40e-17 m` (gate `1e-12`), `vel rel 8.57e-14`
  (gate `1e-11`), `force rel 1.30e-13` (gate `1e-11`), `theta rel 4.72e-14`
  (gate `1e-11`), `weighted_volume rel 1.15e-15` (gate `1e-12`),
  `surface_dilatation rel 1.28e-14` (gate `1e-12`), and
  `surface_deviatoric rel 6.69e-15` (gate `1e-12`); momentum drift
  `≤ 5.96e-16 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses a single material type (`ntypes = 1`), stays below cross-rank particle
  migration (`max |u| < 0.5 Δx`), and covers `x`/`y` rank splits (`1×1×1`,
  `2×1×1`, `2×2×1`) without a `z` split.

![peri_state MPI decomposition deltas](pd_state_mpi_invariance/plots/mpi_decomposition_deltas.png)
