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

### Missing bonds in narrow periodic directions

[`narrow_periodic_family`](../crates/soil_peri_core/tests/narrow_periodic_family.rs) checks
that every family builder (state-based, bond-based, anisotropic, correspondence, heat
conduction) and pressure diffusion refuse a periodic direction in which a bond would be
missing, on 1, 2 and 4 ranks and also where a rank owns no point. Without the check, 4 cells
at a horizon of `2.01 dx` keep `17` of `20` bonds in 2-D and `62` of `80` in 3-D. A
checkpoint whose families miss bonds is refused on every rank when it is resumed.

**No example is affected.** Every configuration that the shipped examples generate is wide
enough. Four tests were too narrow and were widened; no tolerance changed:

| Test | Cells | Quantity | Narrow | Widened |
|---|---|---|---|---|
| `half_domain_with_roller_collar_matches_full_symmetric_domain` | 6 → 7 | Largest displacement | `8.366e-4 m` | `1.697e-5 m` |
| | | Half against full domain, position | `1.4e-17 m` | `1.4e-17 m` |
| `plugin_3d_annular_radial_mirror_matches_analytic` | 4 → 5 | L2 error (limit `1e-2`) | `6.96e-3` | `7.39e-3` |
| | | Largest error (limit `2.5e-2`) | `2.04e-2` | `2.18e-2` |
| `mpi_empty_rank_collective_safety` | 4 → 5 | Passes on 1, 2 and 4 ranks | yes | yes |
| `radial_mirror_mpi_invariance` | 3 → 5 | Passes on 1, 2 and 4 ranks | yes | yes |

The first test compares two runs with the same missing bonds, so it passed with a
displacement 49 times too large. It now also requires a displacement below
`1.875e-5 m`, the distance the loaded layer would travel without any stiffness.

The second test sets its horizon to exactly `2 dx`, where rounding decides which points of
the outermost shell are neighbours. That accounts for most of its change. At `2.002 dx` the
missing bonds alone move the L2 error from `1.734e-3` to `1.762e-3`.

### Bonds across a periodic boundary under large deformation

[`periodic_bond_images`](../crates/soil_peri_core/tests/periodic_bond_images.rs) compares bodies in
the narrowest accepted box with the same bodies in a wide one, on 1, 2 and 4 ranks, for
state-based, bond-based, anisotropic, correspondence, thermo-mechanical and poroelastic solids:

| Motion | Agreement of the forces |
|---|---|
| Shear up to `1.5` with 5 and 6 cells, crossing the box | `1e-9` |
| Free block turning by up to 540 degrees in 6 cells | `1e-9` |
| Three pieces flying apart, up to 6 widths of the box | `1e-9` |
| Fracture into turning debris, 2-D and 3-D (not every solid) | `1e-6`, same broken bonds |
| Box stretched to `1.7` or squeezed to `0.65` of its width, with and without shear | `1e-9` |
| Free block turning, or pieces flying, while the box changes size | `1e-9` |
| Resumed at half time, also while the box changes size | `1e-9`, same broken bonds |

Choosing the shortest vector instead gave errors of 7 to 45 % at shears from `0.6` with 5 cells.
Checkpoints without recorded displacements resume to the same bits as those with them if no
bond is longer than half the box; the others are refused on every rank. So are a tilted periodic
box and a checkpoint resumed in a box of another width.

### Peridynamic heat conduction (`peri_thermal`) 1/2/4/8-rank halo sync, `FixedLayer` (`Constant` & `Mirror` across rank cut), `FluxLayer`, `heat_source`, periodic `z`-split, and cross-rank migration

[`pd_thermal_mpi_invariance`](pd_thermal_mpi_invariance/README.md) compares
identical 3-D heterogeneous, surface-corrected peridynamic heat conduction runs
(`PeriThermalPlugin` / `ThermalDefaultPlugins`) across the `1/2/4/8`-rank MPI
decomposition ladder for four scenarios: (1) `insulated` (`16 × 16 × 16 = 4096`
points, `m = 3`, all six faces free, `400` explicit forward-Euler steps across
`1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2`), (2) `fixed_layer_periodic_zsplit`
(`16 × 16 × 16 = 4096` points, periodic `y`/`z`, free `x`, two
`FixedLayerMode::Constant` Dirichlet collars at `450 K` and `250 K` with `1536`
clamped points verified across all ranks, `200` explicit steps across `1×1×1`,
`1×1×2`, `2×1×2`, and `2×2×2`), (3) `mirror_flux_source` (`11 × 16 × 16 = 2816`
points on `x ∈ [0.005, 0.016] m`, periodic `y`/`z`, free `x`, `200` explicit
steps across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` with a
`FixedLayerMode::Mirror` collar at `face = 0.008 m` coinciding with the
`x`-axis MPI rank cut so all `768` mirror pairs cross rank boundaries via
`FixedLayerTable::build_with_ghosts`, a `FluxLayer` Neumann collar at
`q_s = 2.5×10⁵ W/m²`, and a spatially varying volumetric `heat_source` up to
`3.96×10⁷ W/m³`), and (4) `migrating_mirror_flux_source` (`11 × 16 × 16 = 2816`
points on `x ∈ [0.006, 0.017] m` in a `0.020 × 0.016 × 0.016 m` box, periodic
`y`/`z`, free `x`, `[neighbor] every = 0, check = true, skin_fraction = 1.25`,
uniform drift velocity `(0.005, 0.0125, −0.010) m/s` driving `9`
displacement-triggered SOIL `exchange()` + `borders()` full rebuilds and
`512`/`1952`/`2384` cross-rank point migrations across `2×1×1`, `2×2×1`, and
`2×2×2`, exercising dynamic `FixedLayerTable` rebuilds via
`thermal_rebuild_fixed_layers`, cross-rank `FixedLayerMode::Mirror` and
`FluxLayer` migration, and `AtomData` exchange packing of non-forwarded
`heat_capacity` and `heat_source` columns). It verifies exact atom/tag and
family-entry identity, discrete thermal energy conservation `E(t) = E(0)`
(insulated), exact `FixedLayer` constant clamping and odd-reflection mirror
identity across rank cuts, transient trajectory
`T_min`/`T_max`/`T_rms`/`‖q̇‖_L2`, and per-atom final-step agreement of all
forwarded `PeriThermalAtom` fields (`temperature`, `conductivity`,
`surface_correction`) plus non-forwarded `heat_capacity`, `heat_source`,
`heat_rate`, and `ref_pos` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact insulated discrete energy
  conservation, exact `FixedLayer` clamping, and exact odd-reflection mirror
  identity).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `insulated` (`16×16×16`, `4096` points, `365,696` family
  entries): `n1` `2.30 s`, `n2` `1.43 s`, `n4` `1.49 s`, `n8` `2.05 s`;
  `fixed_layer_periodic_zsplit` (`16×16×16`, `4096` points, `463,872` family
  entries, `1536` clamped points): `n1` `2.77 s`, `n2z` `1.54 s`,
  `n4xz` `2.01 s`, `n8` `2.48 s`; `mirror_flux_source` (`11×16×16`, `2816`
  points, `307,712` family entries, `768` cross-rank mirror pairs): `n1`
  `1.59 s`, `n2` `1.34 s`, `n4` `1.42 s`, `n8` `1.74 s`;
  `migrating_mirror_flux_source` (`11×16×16`, `2816` points, `307,712` family
  entries, `9` dynamic `FixedLayerTable` rebuilds): `n1` `0.72 s`, `n2` `0.61 s`
  (`512` migrated / `256` mirror collar), `n4` `0.97 s` (`1952` migrated / `576`
  collar / `480` flux), `n8` `2.65 s` (`2384` migrated / `672` collar / `624`
  flux).
- **Result:** **PASS** on all four scenarios across 1/2/4/8 ranks. `insulated`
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
  worst-case deltas `t_rms_rel 1.68e-15`, `heat_rate_l2_rel 2.01e-15`,
  `atom_temp_abs 5.68e-14 K` (`rel 1.26e-16`), `atom_heat_rate_rel 3.73e-15`,
  `atom_surf_corr_abs 1.42e-15`. `mirror_flux_source` (`2×1×1`, `2×2×1`,
  `2×2×2`): exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `mirror_relation_abs` (`0.000e+00`, gate `1e-12`, all
  `768/768` pairs crossing the `x = 0.008 m` rank cut with `max |T - T_face| =
  132.48 K`), `atom_ref_pos_abs`, `atom_cond_abs`, and `atom_heat_source_abs`
  (`0.000e+00`, gate `1e-14`); worst-case deltas `t_min_abs 2.84e-14 K`,
  `t_max_abs 1.14e-13 K`, `t_rms_rel 2.28e-15`, `heat_rate_l2_rel 2.09e-15`,
  `atom_temp_abs 1.14e-13 K` (`rel 1.95e-16`), `atom_heat_rate_rel 3.27e-15`,
  `atom_surf_corr_abs 1.48e-15`. `migrating_mirror_flux_source` (`2×1×1`,
  `2×2×1`, `2×2×2`): exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `mirror_relation_abs` (`0.000e+00`, gate `1e-12`,
  `max |T - T_face| = 119.55 K`), `t_max_abs`, `atom_ref_pos_abs`,
  `atom_cond_abs`, `atom_heat_cap_rel` (`0.000e+00`, gate `1e-14`), and
  `atom_heat_source_abs` (`0.000e+00`, gate `1e-14`); worst-case deltas
  `t_min_abs 2.84e-14 K`, `t_rms_rel 2.36e-15`, `heat_rate_l2_rel 2.61e-15`,
  `atom_temp_abs 1.14e-13 K` (`rel 2.00e-16`), `atom_heat_rate_rel 3.09e-15`,
  `atom_surf_corr_abs 1.49e-15`.
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  the migrating scenario uses prescribed rigid-body drift rather than coupled
  finite-strain deformation with bond breakage.

![peri_thermal MPI decomposition deltas](pd_thermal_mpi_invariance/plots/mpi_decomposition_deltas.png)
### Ordinary state-based peridynamics (`peri_state`) 1/2/4/8-rank multi-material halo sync, reductions, and migration

[`pd_state_mpi_invariance`](pd_state_mpi_invariance/README.md) compares
identical 3-D heterogeneous two-material (`ntypes = 2`) linear peridynamic
solid (LPS) runs (`PeriStatePlugin`, `lps_stiff` `ν = 0.32` + `lps_soft`
`ν = 0.28`, `16 × 16 × 16 = 4096` points, periodic `x` with padded free
`y`/`z` surfaces, `400` Velocity-Verlet steps with rigid-body drift
`[250, 200, 200] m/s` driving `1024`/`1216`/`1396` cross-rank migrations)
across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` (8-rank `z`-split) MPI
decompositions for three modes: `discrete` (`surface_correction = "energy"`),
`analytic` (`surface_correction = "energy"`), and `directional`
(`weighted_volume = "discrete"`, `surface_correction = "directional"`,
`c_dir ∈ [0.8112, 3.3498]`). It exercises `state_ghost_sync` forward exchange
of all five `PeriStateAtom` fields (`theta`, `weighted_volume`,
`surface_dilatation`, `surface_deviatoric`, `surface_directional`), per-type
discrete-bulk surface-correction collective reductions (where each `2×2×2` rank
starts with zero atoms of the other material), cross-rank particle migration
across `x`, `y`, and `z` boundaries, exact atom/tag/type/family/interior-count
identity, and global linear momentum conservation.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact linear momentum invariant).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`,
  Open MPI 5.0.11) — `discrete`: `n1` `7.02 s`, `n2` `5.13 s`, `n4` `5.32 s`,
  `n8` `6.72 s`; `analytic`: `n1` `7.12 s`, `n2` `5.30 s`, `n4` `5.30 s`,
  `n8` `6.58 s`; `directional`: `n1` `8.01 s`, `n2` `5.67 s`, `n4` `5.64 s`,
  `n8` `6.97 s`.
- **Result:** **PASS** across all three modes and `2×1×1`/`2×2×1`/`2×2×2`.
  Exact `0` mismatch on `atom_count`, `tag_mismatch`, `atom_type_mismatch`,
  `family_entries` (`616,512`), and `n_interior` (`1600`); worst-case per-atom
  deltas across `discrete`/`analytic`/`directional` are `pos 1.84e-17 m` (gate
  `1e-12`), `vel rel 3.13e-14` (gate `1e-11`), `force rel 1.08e-13` (gate
  `1e-11`), `theta rel 7.34e-14` (gate `1e-11`), `weighted_volume rel 1.53e-15`
  (gate `1e-12`), `surface_dilatation rel 1.69e-14` (gate `1e-12`),
  `surface_deviatoric rel 1.89e-14` (gate `1e-12`), and
  `surface_directional rel 8.95e-16` (gate `1e-12`); momentum drift
  `≤ 2.49e-14 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses elastic bonds without dynamic fracture and keeps all 8 ranks non-empty.

![peri_state MPI decomposition deltas](pd_state_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Spatially varying anisotropic direction and frame fields (`pd_aniso_mpi_invariance`)

[`pd_aniso_mpi_invariance`](pd_aniso_mpi_invariance/README.md) compares
identical 3-D periodic runs (`16 × 16 × 16 = 4096` points, `m = 3`, `400`
Velocity-Verlet steps) carrying a smooth 3-D spatially varying unit direction
field `d(X)` (unit error `≤ 2.22e-16`, component stds `[0.669, 0.670, 0.321]`)
and, for `corr_ortho`, a full right-handed orthonormal frame field
`(d1(X), d2(X))` (`d2` unit error `≤ 2.22e-16`, `max |d1·d2| ≤ 1.39e-16`,
`d2` component stds `[0.523, 0.522, 0.672]`) plus uniform rigid-body drift
across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` (8-rank `z`-split) MPI
decompositions for three cases: `aniso_bond` (`PeriAnisoPlugin`, smooth
directional micromodulus `c_par = 4e20`, `c_perp = 1e20`,
`1024`/`1781`/`2071` cross-rank migrations on `n2`/`n4`/`n8`), `corr_ti`
(`PeriCorrPlugin` + `[peri_corr.transversely_isotropic]` 5-constant TI
elasticity, `g = 0.1`, `519`/`967`/`1357` cross-rank migrations on
`n2`/`n4`/`n8`), and `corr_ortho` (`PeriCorrPlugin` + built-in
`law = "orthotropic"` 9-constant orthotropic elasticity, `g = 0.1`,
`520`/`968`/`1359` cross-rank migrations and `37,122`/`56,348`/`84,580` ghost
halo entries on `n2`/`n4`/`n8`). It verifies `#[forward]` halo sync and
cross-rank migration of `PeriAnisoAtom::direction`/`ref_pos`/`surface_correction`
and `PeriCorrAtom::direction`/`direction2`/`def_grad`/`pk_inv`/`ref_pos`/`valid`/`k_inv`/`shape_trace`,
exact atom/tag/family identity, and global periodic linear momentum conservation.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact periodic momentum invariant
  and direct halo direction/frame checks).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `aniso_bond`: `n1` `20.75 s`, `n2` `18.25 s`,
  `n4` `22.47 s`, `n8` `27.26 s`; `corr_ti`: `n1` `22.34 s`, `n2` `19.92 s`,
  `n4` `27.84 s`, `n8` `34.00 s`; `corr_ortho`: `n1` `21.17 s`, `n2` `13.77 s`,
  `n4` `12.87 s`, `n8` `16.69 s`.
- **Result:** **PASS** on all three cases across `2×1×1`/`2×2×1`/`2×2×2`. Exact
  `0` mismatch on `atom_count`, `tag_mismatch`, `family_entries` (`729,088`),
  `valid_mismatch`, `atom_ref_pos_abs`, `atom_dir_abs`, `atom_dir2_abs`, and
  `atom_surf_corr_abs`; halo checks `ghost_dir_abs ≤ 2.72e-16` and
  `ghost_dir2_abs ≤ 3.42e-16` (gate `1e-14`); momentum drift `≤ 1.64e-14 N·s`
  and delta `≤ 1.46e-14 N·s` (gate `1e-12`); worst-case per-atom deltas are
  `aniso_bond`: `pos 2.14e-17 m` (gate `1e-12`), `vel rel 7.14e-14` (gate
  `1e-11`), `force rel 3.77e-13` (gate `1e-11`); `corr_ti`: `pos 2.46e-17 m`,
  `vel rel 7.98e-14`, `force rel 1.26e-13`, `def_grad 3.57e-15`,
  `pk_inv rel 4.23e-14`, `k_inv rel 1.28e-15`, `shape_trace rel 1.15e-15`;
  `corr_ortho`: `pos 2.26e-17 m`, `vel rel 8.17e-14`, `force rel 1.61e-13`,
  `def_grad 3.52e-15`, `pk_inv rel 5.67e-14`, `k_inv rel 1.28e-15`,
  `shape_trace rel 1.15e-15`.
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses a single material (`ntypes = 1`) on a periodic elastic lattice without
  free surfaces, `FiberMatrix` bond laws, or dynamic fracture.

![Spatially varying anisotropic direction field MPI decomposition deltas](pd_aniso_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Coupled state-based thermo-mechanics (`peri_thermal` + `peri_state`) 1/2/4-rank halo sync

[`pd_thermomech_mpi_invariance`](pd_thermomech_mpi_invariance/README.md) compares
identical 3-D coupled thermoelastic prism runs (`ThermoMechDefaultPlugins`,
`ν = 0.30 ≠ ¼`, `16 × 16 × 10 = 2560` points, periodic `x` with free `y`/`z`
faces and asymmetric `y` padding, `ConductivityLaw::Linear`, space- and
temperature-dependent `EigenstrainHook`, thermal surface correction, and both
`surface_correction = "energy"` and `surface_correction = "directional"`
(`c_dir ∈ [0.8112, 3.3498]`), `300` coupled explicit steps) across `1×1×1`,
`2×1×1`, and `2×2×1` MPI decompositions. It verifies cross-rank halo forwarding
of all five `#[forward]` `PeriThermalAtom` fields (`temperature`,
`conductivity`, `surface_correction`, `eigenstrain`, `inelastic_theta`)
together with all five `PeriStateAtom` fields (including `surface_directional`),
discrete thermal energy conservation, global linear momentum conservation, and
the promoted `peri_state::state_virial_stress_on_point_in_domain_with_inelastic`
virial Cauchy stress kernel.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact insulated thermal energy and
  linear momentum invariants).
- **Latest run:** `x86_64-linux`.
- **Result:** **PASS** for both `energy` and `directional` across `2×1×1` and
  `2×2×1`. Exact `0` mismatch on `atom_count`, `tag_mismatch`, and
  `family_entries` (`364,992`); energy drift
  `≤ 2.75e-15` and momentum drift
  `≤ 4.19e-16 N·s` (gates `1e-12`); worst-case per-atom deltas are
  `pos 7.77e-18 m` (gate `1e-12`), `vel rel 1.88e-12` (gate `1e-11`),
  `force rel 1.12e-12` (gate `1e-11`), `theta rel 2.89e-13` (gate `1e-11`),
  `temp 5.68e-14 K` (gate `1e-11`), `cond 2.27e-13 W/(m·K)` (gate `1e-11`),
  `heat_rate rel 8.76e-15` (gate `1e-11`), `surf_corr 4.10e-15` (gate `1e-13`),
  `eigenstrain 5.42e-20` (gate `1e-14`), `inelastic_theta rel 1.78e-15` (gate
  `1e-12`), `surface_directional rel 9.94e-16` (gate `1e-12`), and
  `virial_stress rel 4.26e-13` (gate `1e-11`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  stays below cross-rank particle migration (`max |u| < 0.5 Δx`) without bond
  breakage or a `z`-axis rank split (covered for `peri_thermal` in
  `pd_thermal_mpi_invariance`).

![Coupled thermo-mechanics MPI decomposition deltas](pd_thermomech_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Peridynamic poroelasticity (`peri_poro`) 1/2/4/8-rank halo sync, cross-rank migration, and MPI implicit PCG

[`pd_poro_mpi_invariance`](pd_poro_mpi_invariance/README.md) compares identical
3-D coupled poroelastic runs (`PeriStatePlugin` + `PeriPoroPlugin`,
`16 × 16 × 8 = 2048` points, periodic `x` with free `y`/`z` surfaces and
asymmetric `y` padding, exponential strain-dependent permeability
`k(θ) = k₀ exp(25 θ)`, rigid-body drift velocity `v_drift = [120, 110, 80] m/s`,
`β = 2.0 > 1`, `100` steps) across `1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` MPI
decompositions for both `surface_correction = "energy"` and
`surface_correction = "directional"` and both `undrained_explicit` and
`fixed_stress_implicit` (matrix-free MPI Jacobi-PCG). It verifies halo exchange
of `pore_pressure`, `mobility` (`mob_max/mob_min` of `7.44`/`15.06` under
`energy` and `8.94`/`16.27` under `directional`), and `surface_directional`
(`max = 3.3498` under `directional`), cross-rank `AtomData` migration across
`x`, `y`, and `z` rank boundaries (`256` / `480` / `676` migrated atoms on
`n2`/`n4`/`n8`), periodic minimum-image wrapping of both deformed and reference
bond vectors in `poro_effective_stress_force`, global
`build_poro_mobility_norm` reduction, exact atom/tag/family identity, and
global linear momentum conservation.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact linear momentum invariant).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `Darwin/arm64`,
  Open MPI 5.0.11) — `energy` `undrained_explicit`: `1.68` / `1.13` / `1.05` /
  `1.89 s`; `energy` `fixed_stress_implicit`: `2.82` / `2.06` / `1.76` /
  `2.60 s`; `directional` `undrained_explicit`: `1.78` / `1.22` / `1.11` /
  `1.94 s`; `directional` `fixed_stress_implicit`: `3.01` / `2.16` / `1.81` /
  `2.64 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count` (`2048`),
  `tag_mismatch`, and `family_entries` (`281,152`); active cross-rank
  migration (`256` / `480` / `676` atoms on `2×1×1` / `2×2×1` / `2×2×2`);
  worst-case per-atom deltas across both surface-correction modes, both
  schemes, and all decompositions are `pos 7.15e-18 m` (gate `1e-12`),
  `vel rel 1.24e-14` (gate `1e-10`), `force rel 3.04e-13` (gate `1e-10`),
  `theta rel 8.99e-14` (gate `1e-10`), `surface_directional rel 9.91e-16`
  (gate `1e-12`), `pore_pressure rel 1.38e-13` (gate `1e-10`),
  `mobility rel 3.31e-14` (gate `1e-11`), and `pressure_rate rel 1.40e-12`
  (gate `1e-9`); momentum drift `≤ 1.37e-15 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  all boundaries are periodic (`x`) or free (`y`, `z`), so distributed
  Dirichlet/mirror collar BCs are not exercised here.

![peri_poro MPI decomposition deltas](pd_poro_mpi_invariance/plots/mpi_decomposition_deltas.svg)

### Ordinary state-based peridynamics (`peri_state`) 1/2/4/8-rank active bond breakage, `DamageWeightedVolume::Current`, `thermal_stretch` ghost sync, and cross-rank migration

[`pd_state_damage_mpi_invariance`](pd_state_damage_mpi_invariance/README.md)
compares identical 3-D brittle linear peridynamic solid (LPS) fracture runs
(`PeriStatePlugin` + `VelocityVerletPlugin` + `SyncTimestepPlugin`, `E = 72 GPa`,
`ν = 0.28 ≠ ¼`, `G₀ = 135 J/m²`, periodic `x`/`z` with free `y` surfaces, `160`
Velocity-Verlet steps) across three scenarios: stationary `current` and
`reference` (`16 × 16 × 8 = 2048` points across `1×1×1`, `2×1×1`, `2×2×1`), and
`migrating_current` (`16 × 16 × 16 = 4096` points, `damage_weighted_volume =
"current"`, rigid-body drift `[500, 450, 550] m/s` across `1×1×1`, `2×1×1`,
`2×2×1`, and `2×2×2` 8-rank `z`-split). A centered planar pre-notch carved via
`peri_core::notch::introduce_state_notch_in_domain` (`PlanarNotch::y_center` at
`y = 0.008 m`, `x ∈ [0.005, 0.011] m`, `12,608` / `25,216` severed
bond-endpoints) lies directly on the `y = 0.008 m` rank cut, straddles the
`x = 0.008 m` rank cut, and spans the `z = 0.008 m` rank cut in `2×2×2`.
Initial mode-I pre-strain, a 3-D wave perturbation, and a spatially/temporally
varying negative `PeriStateAtom::thermal_stretch` field (updated on local points
every step so SOIL's `Comm` stage forwards it to ghosts before the next
`state_dilatation`) drive active dynamic critical-stretch bond breakage across
all rank boundaries (`10,852` / `13,416` / `21,668` dynamically broken
bond-endpoints; `min(m/m₀) = 0.0809` stationary and `0.0577` migrating). In
`migrating_current`, cross-rank `AtomData` migration moves `1024`/`1216`/`1936`
atoms (`435`/`627`/`843` partially damaged with `damage > 0`, carrying their
`BondStore` `BOND_BROKEN` entries and reduced `weighted_volume` /
`intact_weighted_volume` / `ref_weighted_volume`) across `x`, `y`, and `z` rank
boundaries on `n2`/`n4`/`n8`.

- **Evidence tier:** Software / parallel verification (exact discrete
  bond-breakage identity + floating-point associativity floor against `1×1×1` +
  exact linear momentum conservation under free `y` surfaces).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11) — `current`: `n1` `2.13 s`, `n2` `1.55 s`, `n4` `1.58 s`;
  `reference`: `n1` `1.79 s`, `n2` `1.50 s`, `n4` `1.84 s`;
  `migrating_current`: `n1` `5.51 s`, `n2` `4.78 s`, `n4` `3.59 s`,
  `n8` `4.63 s`.
- **Result:** **PASS** across all three scenarios and `2×1×1`/`2×2×1`/`2×2×2`
  without relaxing any pass band. Exact `0` mismatch on `atom_count`
  (`2048`/`4096`), `tag_mismatch`, `family_entries` (`335,360`/`670,720`),
  `notch_severed_mismatch` (`12,608`/`25,216`), `broken_bonds_mismatch`
  (`23,460`/`26,024`/`46,884`), `atom_broken_bonds_mismatch`,
  `atom_broken_hash_mismatch` (per-atom 64-bit order-independent hash of broken
  partner tags), `asymmetric_bonds` on `n1`, `atom_damage_abs`,
  `atom_thermal_stretch_abs`, and `ghost_th_err` (`0.00e+00`, gate `1e-15`).
  Worst-case continuous per-atom and trajectory deltas across all three
  scenarios and `2×1×1`/`2×2×1`/`2×2×2`: `atom_weighted_volume_rel 1.34e-15`
  (gate `1e-12`), `atom_intact_weighted_volume_rel 1.34e-15` (gate `1e-12`),
  `atom_pos_abs 2.23e-17 m` (gate `1e-12`), `atom_theta_rel 2.66e-11` (gate
  `1e-10`), `atom_vel_rel 2.59e-11` (gate `1e-10`; `1.34e-13` migrating),
  `atom_force_rel 5.59e-11` (gate `1e-10`), `ke_rel 3.45e-13` (gate `1e-11`),
  `theta_l2_rel 7.39e-13` (gate `1e-11`), `force_l2_rel 5.61e-13` (gate
  `1e-11`), `momentum_drift 6.69e-14 N·s` (gate `1e-11`), and
  `momentum_delta 2.80e-13 N·s` (gate `1e-11`).
- **Honest weakness:** Proves parallel consistency only (not physical
  fracture-mechanics accuracy, gated separately in `examples/st_plate_fracture`);
  cross-rank migration uses a superposed uniform rigid-body drift velocity on a
  single-material (`ntypes = 1`) lattice with `every = 1` neighbor rebuilds
  rather than large-strain fragment ejection or displacement-triggered
  (`check = true`) rebuilds.

![peri_state damage MPI decomposition deltas](pd_state_damage_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Coupled transient thermal-shock fracture (`peri_thermal` + `PeriThermoMechPlugin` + `peri_state`) 1/2/4/8-rank active bond breakage, `DamageWeightedVolume::Current` halo sync, multi-material interfaces (`ntypes = 2`), `ConductivityLaw::Linear`/`Tabulated` `k(T)`, displacement-triggered rebuilds, and cross-rank migration

[`pd_thermal_shock_fracture_mpi_invariance`](pd_thermal_shock_fracture_mpi_invariance/README.md)
compares identical 3-D coupled transient thermal-shock fracture runs
(`PeriThermalPlugin` + `PeriThermoMechPlugin` + `PeriStatePlugin` via
`ThermoMechDefaultPlugins` + `SyncTimestepPlugin`, `α = 9.0×10⁻⁶ K⁻¹`,
traction-free `x` with periodic `y`/`z`, `220` coupled explicit steps at
`dt = 4×10⁻⁸ s`, `3.5×10⁻⁸ s` in `migrating_current_kt`) across four scenarios:
stationary `current` and `reference`
(`16 × 16 × 8 = 2048` points, `ntypes = 1`, `E = 72 GPa`, `ν = 0.22 ≠ ¼`,
`s₀ = 5.65×10⁻⁴`, constant `k = 2.196×10⁷ W/(m·K)`, `κ = 9.0 m²/s`,
`every = 1`, across `1×1×1`, `2×1×1`, and `2×2×1`),
`migrating_current_kt` (`16 × 16 × 16 = 4096` points, `ntypes = 1`,
`DamageWeightedVolume::Current`, `ConductivityLaw::Linear` with
`k₀ = 2.55×10⁷ W/(m·K)`, `b = 0.004 K⁻¹`, `T_ref = 300 K`,
`k ∈ [1.918×10⁷, 2.329×10⁷] W/(m·K)`, `every = 1`,
plus uniform rigid-body drift `[180, 220, 200] m/s` driving `256`/`1,216`/`1,936`
cross-rank migrations including `96`/`400`/`572` actively damaged points across
`1×1×1`, `2×1×1`, `2×2×1`, and `2×2×2` 8-rank `z`-split), and
`multimat_tabulated_rebuild` (`16 × 16 × 16 = 4096` points, `ntypes = 2`:
`brittle_stiff` `E = 72 GPa, ν = 0.22, ρ = 2440 kg/m³, s₀ = 5.65×10⁻⁴` on
`z ∈ [0, 0.008] m` and `brittle_compliant` `E = 54 GPa, ν = 0.29, ρ = 2150 kg/m³,
s₀ = 5.75×10⁻⁴` on `z ∈ [0.008, 0.016] m` with `[[dev_soil_peri.interfaces]]`
override `s₀_iface = 5.62×10⁻⁴`, `DamageWeightedVolume::Current`, per-material
`[[peri_thermal.material_conductivity_laws]]` overrides — 5-point
`ConductivityLaw::Tabulated` spanning `[1.50, 2.45]×10⁷ W/(m·K)` over
`[220, 330] K` on `brittle_stiff` and `ConductivityLaw::Linear`
`k₀ = 1.65×10⁷ W/(m·K), b = 0.0045 K⁻¹, T_ref = 300 K` on `brittle_compliant` —
giving `k ∈ [1.190×10⁷, 2.181×10⁷] W/(m·K)` across the interface,
displacement-triggered `[neighbor] every = 0, check = true, skin_fraction = 1.15`
firing `7` dynamic `CommState::FullRebuild` cycles across all ranks, and drift
`[180, 220, 200] m/s` driving `256`/`1,216`/`1,936` cross-rank migrations
including `96`/`492`/`756` actively damaged points across `1×1×1`, `2×1×1`,
`2×2×1`, and `2×2×2`). A straight surface edge pre-flaw (`y = 0.008 m`,
`0 ≤ x ≤ 0.008 m`, `13,920` / `27,840` severed bond-endpoints) lies directly on
the `y = 0.008 m` rank cut, meets the `x = 0.008 m` rank cut, and spans the
`z = 0.008 m` rank cut and material interface in `2×2×2`, while a `FixedLayer`
Dirichlet collar (`128` / `256` points, using interior bulk `f_int` surface
correction, split across ranks and dynamically rebuilt via
`thermal_rebuild_fixed_layers`) quenches `x = 0` from `300 K` to `238 K`
(`α ΔT = 5.58×10⁻⁴ < s₀`, zero step-0 quench spalling). Conductive cooling
drives active critical-stretch bond breakage across all rank cuts (`3,344` /
`2,304` / `3,584` / `15,736` newly broken bond-endpoints, including `4,592`
dynamically broken multi-material interface bond-endpoints; `3,120` / `2,880` /
`3,264` / `3,464` broken bond-endpoints on `x > 0.008 m`; crack tip advancing to
`8.50 mm`; `min(m/m₀) = 0.5989` single-material and `0.4113` two-material), with
broken bonds becoming adiabatic in `thermal_heat_rate`.

- **Evidence tier:** Software / parallel verification (exact discrete
  bond-breakage and material-type identity + floating-point associativity floor
  against `1×1×1` + exact `FixedLayer` clamping + exact per-material ghost `k(T)`
  and `thermal_stretch` forwarding + global linear momentum conservation).
- **Latest run:** `x86_64-linux`.
- **Result:** PASS at every rank count.
  `dt` in `migrating_current_kt` was shortened from `4×10⁻⁸ s` to `3.5×10⁻⁸ s` to meet
  the unchanged `dt / dt_th_max < 0.5` guard (`0.4832`, was `0.5522`), because weighting
  conduction by partial volumes lowered the explicit limit by about 22%.
  Broken-bond counts agree exactly (`17,264`/`16,224`/`31,424`/`43,576`).
  Worst-case continuous deltas: `atom_temp_abs 5.68e-14 K` (gate `1e-10`),
  `atom_heat_rate_rel 1.91e-14` (gate `1e-10`), `atom_theta_rel 1.82e-11` (gate `1e-10`),
  `atom_pos_abs 6.96e-17 m` (gate `1e-12`), `atom_vel_rel 4.61e-11` (gate `1e-10`),
  `atom_force_rel 7.61e-11` (gate `1e-10`), and `ke_rel 6.81e-13` (gate `1e-10`).
  The full list is in the [example README](pd_thermal_shock_fracture_mpi_invariance/README.md).
- **Honest weakness:** Proves parallel consistency only (not physical
  fracture-mechanics accuracy, gated separately in
  `examples/pd_thermal_shock_fracture`); cross-rank migration is driven by a
  superposed uniform rigid-body drift velocity rather than large-strain
  fragment ejection; empty-rank coupled thermo-mechanical fracture with
  per-material `k(T)` is verified separately at 1/2/4/8 ranks in
  `crates/peri_thermal/tests/multimat_kt_empty_rank_mpi_invariance.rs` and
  `crates/peri_core/tests/mpi_empty_rank.rs`.

![Coupled thermal-shock fracture MPI decomposition deltas](pd_thermal_shock_fracture_mpi_invariance/plots/mpi_decomposition_deltas.png)

## Quasi-static relaxation verification

### Global MPI-invariant FIRE relaxation (`peri_core::fire::FirePlugin`) 1/2/4-rank invariance and cantilever convergence

[`pd_fire_relaxation`](pd_fire_relaxation/README.md) verifies the global
MPI-invariant FIRE velocity-steering relaxer (`peri_core::fire::FirePlugin`,
Bitzek, Koskinen, Gähler, Moseler & Gumbsch, *Phys. Rev. Lett.* **97** (2006)
170201) on a 3-D ordinary state-based elastic cantilever bar (`23 × 5 × 5 = 575`
points, `52,502` family entries, clamped root collar, tip transverse load
`F_tip = 40 N`, `E = 1.0 GPa`, `ν = 0.30`). Part A compares `1×1×1`, `2×1×1`,
and `2×2×1` MPI decompositions over `1000` adaptive-`dt` FIRE steps
(`dt_max_factor = 1.5`), checking exact atom/collar/family and global `P ≤ 0`
reset counts plus `dt`, `α`, `|F_mech|/|F₀|`, `tip_uy`, `KE`, and per-atom
final state agreement. Part B benchmarks adaptive-`dt` and fixed-`dt` FIRE
head-to-head against undamped and viscous-damped `QuickminPlugin` over `2000`
steps.

- **Evidence tier:** Software / parallel and algorithm verification (1/2/4-rank
  MPI invariance against `1×1×1` plus head-to-head quasi-static residual
  convergence benchmark).
- **Latest run host:** `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`,
  Open MPI 5.0.11).
- **Result:** **PASS**. Part A (`2×1×1` / `2×2×1` vs `1×1×1`): exact `0`
  mismatch on atom/clamp/tip/free/family counts and global `P ≤ 0` reset count
  (`5`); `dt` and `α` rel diff `0.00e+00` (gate `1e-12`); `|ΔF_mech|/|F₀|`
  `≤ 2.57e-9` (gate `1e-8`); `tip_uy` rel diff `≤ 3.48e-11` (gate `1e-10`);
  `|ΔKE|/KE_peak ≤ 1.47e-12` (gate `1e-10`); final per-atom `pos ≤ 1.17e-14 m`
  (gate `1e-12`), `vel ≤ 1.86e-10 m/s` (gate `1e-9`), `force/|F₀| ≤ 2.37e-11`
  (gate `1e-10`). Part B: adaptive-`dt` FIRE reaches `1e-4` in `500` steps and
  `2.83e-11` at step `2000` (`fixed-dt` FIRE: `925` steps to `1e-4`, `5.30e-11`
  at step `2000`), whereas undamped and viscous-damped `QuickminPlugin` remain
  above `6.7e-1` at step `2000`.
- **Honest weakness:** Single small-strain elastic cantilever lattice without
  bond breakage or finite-strain nonlinearity; `dt_max` must remain below the
  explicit lattice CFL limit to avoid exciting high-frequency grid modes.

![FIRE MPI invariance](pd_fire_relaxation/plots/fire_mpi_invariance.png)
