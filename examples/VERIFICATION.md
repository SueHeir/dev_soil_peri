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

### Peridynamic heat conduction (`peri_thermal`) 1/2/4/8-rank halo sync, `FixedLayer` clamping, and periodic `z`-split

[`pd_thermal_mpi_invariance`](pd_thermal_mpi_invariance/README.md) compares
identical 3-D heterogeneous, surface-corrected peridynamic heat conduction runs
(`PeriThermalPlugin` / `ThermalDefaultPlugins`, `[neighbor] check = true` on
stationary points so `thermal_ghost_sync` is the sole cross-rank update path
after step 0) across the `1/2/4/8`-rank MPI decomposition ladder for two
`16 × 16 × 16 = 4096`-point scenarios: (1) `insulated` (`m = 3`, all six faces
free, `400` explicit forward-Euler steps across `1×1×1`, `2×1×1`, `2×2×1`, and
`2×2×2`) and (2) `fixed_layer_periodic_zsplit` (periodic `y`/`z`, free `x`, two
`FixedLayer` Dirichlet collars at `450 K` and `250 K` with `1536` clamped
points verified across all ranks, `200` explicit steps across `1×1×1`, `1×1×2`,
`2×1×2`, and `2×2×2` to exercise `FixedLayer` cross-rank clamping and periodic
ghost indexing in `ThermalTagIndex`). It verifies exact atom/tag and
family-entry identity, discrete thermal energy conservation `E(t) = E(0)`
(insulated), exact `FixedLayer` clamping, transient trajectory
`T_min`/`T_max`/`T_rms`/`‖q̇‖_L2`, and per-atom final-step agreement of all
three forwarded `PeriThermalAtom` fields (`temperature`, `conductivity`,
`surface_correction`) plus `heat_rate` and `ref_pos` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact insulated discrete energy
  conservation and exact `FixedLayer` clamping).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `insulated` (`16×16×16`, `4096` points, `365,696` family
  entries): `n1` `2.75 s`, `n2` `1.83 s`, `n4` `1.90 s`, `n8` `2.42 s`;
  `fixed_layer_periodic_zsplit` (`16×16×16`, `4096` points, `463,872` family
  entries, `1536` clamped points): `n1` `3.45 s`, `n2z` `2.01 s`,
  `n4xz` `2.29 s`, `n8` `2.88 s`.
- **Result:** **PASS** on both scenarios across 1/2/4/8 ranks. `insulated`
  (`2×1×1`, `2×2×1`, `2×2×2`): exact `0` mismatch on `atom_count`,
  `tag_mismatch`, `family_entries`, `atom_ref_pos_abs`, and `atom_cond_abs`;
  discrete energy drift `≤ 7.01e-15` on `n1` and `≤ 2.21e-15` on `n2`/`n4`/`n8`
  (gate `1e-12`); worst-case deltas `energy_delta_rel 5.16e-15` (gate `1e-12`),
  `t_min_abs 2.84e-14 K`, `t_max_abs 5.68e-14 K`, `t_rms_rel 2.73e-15` (gate
  `1e-12`), `heat_rate_l2_rel 1.60e-15` (gate `1e-11`), `atom_temp_abs
  5.68e-14 K` (`rel 1.33e-16`), `atom_heat_rate_rel 2.10e-14`,
  `atom_surf_corr_abs 1.83e-15`. `fixed_layer_periodic_zsplit` (`1×1×2`,
  `2×1×2`, `2×2×2`): exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `fixed_layer_clamp_abs` (`0.000e+00`, spanning all 2/4/8
  ranks), `t_min_abs`, `t_max_abs`, `atom_ref_pos_abs`, and `atom_cond_abs`;
  worst-case deltas `t_rms_rel 1.68e-15`, `heat_rate_l2_rel 2.04e-15`,
  `atom_temp_abs 5.68e-14 K` (`rel 1.26e-16`), `atom_heat_rate_rel 3.83e-15`,
  `atom_surf_corr_abs 1.42e-15`.
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses stationary points without cross-rank particle migration, and does not
  exercise `FluxLayer` or volumetric `heat_source`.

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
### Coupled state-based thermo-mechanics (`peri_thermal` + `peri_state`) 1/2/4-rank halo sync

[`pd_thermomech_mpi_invariance`](pd_thermomech_mpi_invariance/README.md) compares
identical 3-D coupled thermoelastic prism runs (`ThermoMechDefaultPlugins`,
`ν = 0.30 ≠ ¼`, `16 × 16 × 10 = 2560` points, periodic `x` with free `y`/`z`
faces and asymmetric `y` padding, `ConductivityLaw::Linear`, space- and
temperature-dependent `EigenstrainHook`, thermal and state surface correction,
`300` coupled explicit steps) across `1×1×1`, `2×1×1`, and `2×2×1` MPI
decompositions. It verifies cross-rank halo forwarding of all five `#[forward]`
`PeriThermalAtom` fields (`temperature`, `conductivity`, `surface_correction`,
`eigenstrain`, `inelastic_theta`) together with `PeriStateAtom` fields,
discrete thermal energy conservation, global linear momentum conservation, and
the promoted `peri_state::state_virial_stress_on_point_in_domain_with_inelastic`
virial Cauchy stress kernel.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact insulated thermal energy and
  linear momentum invariants).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`,
  Open MPI 5.0.11) — `n1`: `6.37 s`, `n2`: `4.37 s`, `n4`: `4.07 s`.
- **Result:** **PASS** (after adding periodic minimum-image wrapping via
  `state_thermal_force_on_point_in_domain` and
  `bond_thermal_force_on_point_in_domain` in `peri_thermal`). Exact `0`
  mismatch on `atom_count`, `tag_mismatch`, and `family_entries` (`364,992`);
  energy drift `≤ 2.60e-15` (gate `1e-12`) and momentum drift `≤ 4.20e-16 N·s`
  (gate `1e-12`); worst-case per-atom deltas across `2×1×1` and `2×2×1` are
  `pos 8.67e-18 m` (gate `1e-12`), `vel rel 1.31e-12` (gate `1e-11`),
  `force rel 1.60e-12` (gate `1e-11`), `theta rel 1.80e-13` (gate `1e-11`),
  `temp 5.68e-14 K` (gate `1e-11`), `cond 2.27e-13 W/(m·K)` (gate `1e-11`),
  `heat_rate rel 7.51e-15` (gate `1e-11`), `surf_corr 2.00e-15` (gate `1e-13`),
  `eigenstrain 5.42e-20` (gate `1e-14`), `inelastic_theta rel 1.20e-15` (gate
  `1e-12`), and `virial_stress rel 3.17e-13` (gate `1e-11`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  stays below cross-rank particle migration (`max |u| < 0.5 Δx`) without bond
  breakage or a `z`-axis rank split (covered for `peri_thermal` in
  `pd_thermal_mpi_invariance`).

![Coupled thermo-mechanics MPI decomposition deltas](pd_thermomech_mpi_invariance/plots/mpi_decomposition_deltas.png)
