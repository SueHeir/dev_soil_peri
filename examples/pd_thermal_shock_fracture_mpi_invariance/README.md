# Coupled transient thermal-shock fracture 1/2/4/8-rank MPI decomposition invariance

Software / parallel verification gate for coupled transient thermal-shock
fracture (`PeriThermalPlugin` + `PeriThermoMechPlugin` + `PeriStatePlugin` via
`ThermoMechDefaultPlugins` + `SyncTimestepPlugin`) with active critical-stretch
bond breakage (`BOND_BROKEN` symmetry), `DamageWeightedVolume::Current` halo
sync, `PeriThermoMechPlugin::sync_state_thermal_stretch` forwarding,
temperature-dependent `ConductivityLaw::Linear` and `ConductivityLaw::Tabulated`
`k(T)`, multi-material interfaces (`ntypes = 2` with
`[[dev_soil_peri.interfaces]]` override), multi-rank `FixedLayer` Dirichlet
quenching, adiabatic broken bonds in `PeriThermalPlugin`, displacement-triggered
(`every = 0, check = true`) neighbor rebuilds, and cross-rank particle migration
of actively fracturing coupled thermo-mechanical points across `x`, `y`, and `z`
rank cuts.

## What is tested

A 3-D brittle thermoelastic plane-strain slab (`Δx = 1 mm`, `δ = 3 mm`, `m = 3`,
`α = 9.0×10⁻⁶ K⁻¹`, `c_p = 1000 J/(kg·K)`, light mass-proportional viscous
damping `γ = 3.0×10⁴ s⁻¹` relative to any rigid-body drift velocity,
traction-free faces at `x = 0` and `x = 0.016 m`, periodic `y` and `z`, `220`
coupled explicit steps at `dt = 4×10⁻⁸ s`, or `3.5×10⁻⁸ s` in
`migrating_current_kt`) is evolved across four scenarios:

1. **`current`** (`16 × 16 × 8 = 2048` points, `ntypes = 1`, `E = 72 GPa`,
   `ν = 0.22 ≠ ¼`, `ρ = 2440 kg/m³`, `s₀ = 5.65×10⁻⁴`,
   `damage_weighted_volume = "current"`, `min_weighted_volume_ratio = 0.05`,
   constant `k = 2.196×10⁷ W/(m·K)` giving `κ = 9.0 m²/s` and
   `dt / dt_th_max = 0.4755 < 0.5`, stationary, `every = 1, check = false`):
   `n1` (`1×1×1`), `n2` (`2×1×1`, split at `x = 0.008 m`), and `n4` (`2×2×1`,
   split at `x = 0.008 m` and `y = 0.008 m`).
2. **`reference`** (`16 × 16 × 8 = 2048` points, `ntypes = 1`,
   `damage_weighted_volume = "reference"`, constant `k = 2.196×10⁷ W/(m·K)`,
   stationary, `every = 1, check = false`, matching
   `examples/pd_thermal_shock_fracture`): same `1×1×1`, `2×1×1`, `2×2×1`
   decompositions.
3. **`migrating_current_kt`** (`16 × 16 × 16 = 4096` points, `ntypes = 1`,
   `damage_weighted_volume = "current"`, `ConductivityLaw::Linear` with
   `k₀ = 2.55×10⁷ W/(m·K)`, `b = 0.004 K⁻¹`, `T_ref = 300 K` giving
   `k ∈ [1.918×10⁷, 2.329×10⁷] W/(m·K)` at the final step, `dt = 3.5×10⁻⁸ s`
   giving `dt / dt_th_max = 0.4832 < 0.5`, `every = 1, check = false`, plus uniform rigid-body drift `v_drift = [180, 220, 200] m/s`
   driving `256` / `1,216` / `1,936` cross-rank point migrations including
   `96` / `400` / `572` actively damaged points with `damage > 0`): `n1`
   (`1×1×1`), `n2` (`2×1×1`), `n4` (`2×2×1`), and `n8` (`2×2×2`, 8-rank `z`-split
   at `z = 0.008 m`).
4. **`multimat_tabulated_rebuild`** (`16 × 16 × 16 = 4096` points,
   `ntypes = 2`: `brittle_stiff` with `E = 72 GPa`, `ν = 0.22`, `ρ = 2440 kg/m³`,
   `s₀ = 5.65×10⁻⁴` on `z ∈ [0, 0.008] m` and `brittle_compliant` with
   `E = 54 GPa`, `ν = 0.29`, `ρ = 2150 kg/m³`, `s₀ = 5.75×10⁻⁴` on
   `z ∈ [0.008, 0.016] m`, plus a `[[dev_soil_peri.interfaces]]` override
   `s₀_iface = 5.62×10⁻⁴`, `damage_weighted_volume = "current"`, per-material
   `[[peri_thermal.material_conductivity_laws]]` overrides — 5-point
   `ConductivityLaw::Tabulated` spanning `[220, 250, 275, 300, 330] K` and
   `[1.50, 1.80, 2.15, 2.30, 2.45]×10⁷ W/(m·K)` on `brittle_stiff`, and
   `ConductivityLaw::Linear` with `k₀ = 1.65×10⁷ W/(m·K)`, `b = 0.0045 K⁻¹`,
   `T_ref = 300 K` on `brittle_compliant` — giving
   `k ∈ [1.190×10⁷, 2.181×10⁷] W/(m·K)` across the multi-material interface,
   displacement-triggered `[neighbor] every = 0, check = true, skin_fraction = 1.15`
   triggering `7` dynamic `CommState::FullRebuild` cycles across all ranks, and
   `v_drift = [180, 220, 200] m/s` driving `256` / `1,216` / `1,936` cross-rank
   point migrations including `96` / `492` / `756` actively damaged points):
   `n1`, `n2`, `n4`, and `n8` (`2×2×2`). At `t = 0` on `n8`, the `z = 0.008 m`
   material interface coincides with the `z` rank cut so every rank owns zero
   atoms of the opposite material (stressing per-type discrete-bulk
   `surface_correction = "energy"` reductions) and every cross-material bond
   spans a rank cut before drift mixes both materials across ranks.

A straight surface edge pre-flaw (`y = 0.008 m`, `0 ≤ x ≤ 0.008 m`, `13,920` /
`27,840` severed bond-endpoints via a tag-canonicalized symmetric crossing
predicate that skips periodic-`y` wrapped bonds) lies directly on the
`y = 0.008 m` rank cut, meets the `x = 0.008 m` rank cut, and spans the
`z = 0.008 m` rank cut in `2×2×2`. At `t = 0`, the `x = 0` face is quenched from
`T₀ = 300 K` to `T_s = 238 K` (`ΔT = 62 K`, `α ΔT = 5.58×10⁻⁴ < s₀`, so zero
step-0 quench spalling occurs) via `PeriThermalPlugin`'s `FixedLayer` Dirichlet
collar (`128` / `256` clamped points, split across ranks in `2×2×1` and `2×2×2`
and dynamically rebuilt via `thermal_rebuild_fixed_layers` as collar points
migrate).

Conductive heat extraction builds constrained plane-strain tensile stress across
the pre-flaw, driving active dynamic critical-stretch bond breakage
(`s_mech = s − s_th > s₀`) directly across the `x = 0.008 m`, `y = 0.008 m`, and
`z = 0.008 m` rank boundaries (`3,344` / `2,304` / `3,584` / `15,736` newly
broken bond-endpoints in `current` / `reference` / `migrating_current_kt` /
`multimat_tabulated_rebuild`, including `4,592` dynamically broken multi-material
interface bond-endpoints, `3,896` in `brittle_stiff`, and `11,840` in
`brittle_compliant`; `3,120` / `2,880` / `3,264` / `3,464` total broken
bond-endpoints on `x > 0.008 m`; crack tip advancing past `x = 0.008 m` to
`8.50 mm` in all four scenarios). Broken bonds simultaneously become adiabatic
in `PeriThermalPlugin`'s `thermal_heat_rate` kernel, and in `current` mode
`weighted_volume` shrinks dynamically down to `min(m/m₀) = 0.5989` (single-material)
and `0.4113` (two-material) while remaining synchronized across ghost halos and
cross-rank migrations for both `PeriStatePlugin` (`state_based_force`) and
`PeriThermoMechPlugin` (`thermal_inelastic_dilatation`,
`state_thermal_mechanical_force`).

## Evidence tier and pass bands

- **Evidence tier:** Software / parallel verification (exact discrete
  bond-breakage identity + floating-point associativity floor against `1×1×1` +
  exact `FixedLayer` Dirichlet clamping + exact ghost `k(T)` and
  `thermal_stretch` forwarding + global linear momentum conservation).
- **Pass bands (never relaxed across scenarios or rank counts):**
  - Exact `0` mismatch on `atom_count`, `tag_mismatch`, `atom_type_mismatch`,
    `family_entries`, `notch_severed_mismatch`, `fixed_layer_count_mismatch`,
    `broken_bonds_mismatch`, `broken_iface_mismatch`,
    `atom_broken_bonds_mismatch`, `atom_broken_hash_mismatch` (order-independent
    64-bit hash of broken partner tags per atom), and `asymmetric_bonds` on `n1`.
  - `ghost_th_err ≤ 1e-15` and `ghost_k_rel_err ≤ 1e-14` (direct check on every
    ghost row immediately after `PeriThermoMechPlugin::sync_state_thermal_stretch`
    and before `peri_state_dilatation` against `α (T − T_ref) + eigenstrain` and
    `ConductivityLaw::eval(T)`).
  - `fixed_clamp_err ≤ 1e-12` (direct check of every `FixedLayer` point on every
    step).
  - `atom_damage_abs ≤ 1e-14`, `atom_heat_cap_rel ≤ 1e-14`,
    `atom_thermal_stretch_abs ≤ 1e-13`, `atom_weighted_volume_rel ≤ 1e-12`,
    `atom_intact_weighted_volume_rel ≤ 1e-12`, `atom_surf_dil_rel ≤ 1e-12`,
    `atom_surf_dev_rel ≤ 1e-12`, `atom_pos_abs ≤ 1e-12 m`,
    `atom_cond_rel ≤ 1e-11`, `t_min_abs ≤ 1e-11 K`, `t_max_abs ≤ 1e-11 K`,
    `t_rms_rel ≤ 1e-12`, `heat_rate_l2_rel ≤ 1e-11`,
    `momentum_drift ≤ 1e-11 N·s`, `momentum_delta ≤ 1e-11 N·s`,
    `ke_rel ≤ 1e-10`, `theta_l2_rel ≤ 1e-10`, `force_l2_rel ≤ 1e-10`,
    `atom_temp_abs ≤ 1e-10 K`, and `atom_heat_rate_rel` /
    `atom_inelastic_theta_rel` / `atom_theta_rel` / `atom_vel_rel` /
    `atom_force_rel ≤ 1e-10`.
  - Activity guards: zero step-0 quench spalling (`initial_broken_bonds == notch_severed`),
    `dt / dt_th_max < 0.5`, positive dynamic bond breakage (including in both
    materials and across the multi-material interface when `ntypes = 2`),
    `≥ 500` broken bond-endpoints on `x > 0.008 m`, crack tip `tip_x > 0.008 m`,
    active cooling on ghost rows (`min_ghost_th_stretch < -1e-5`),
    `min(m/m₀) < 0.95` in `current` mode, `≥ 15%` spatial `k(T)` variation under
    `ConductivityLaw::Linear` and `ConductivityLaw::Tabulated`, matching
    displacement-triggered rebuild counts `1 < rebuilds < steps - 1` under
    `every = 0, check = true`, and strictly increasing cross-rank migration
    counts with `n_migrated_damaged > 0` across `n2` / `n4` / `n8`.

## Latest run (`x86_64-linux`)

![Coupled thermal-shock fracture MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

**Result: PASS.** Every decomposition matches `1×1×1` in all four scenarios and
every activity guard holds.

`dt` in `migrating_current_kt` was shortened from `4×10⁻⁸ s` to `3.5×10⁻⁸ s` to meet
the unchanged `dt / dt_th_max < 0.5` guard. Weighting conduction by partial volumes
lowered the explicit limit by about 22%, so the old step sat at `0.5522`: a margin
failure, not a loss of stability or rank invariance. The scenario still takes `220`
steps and so covers 12.5% less time, breaking `3,584` bond-endpoints instead of `5,376` and
migrating `1,936` points on 8 ranks instead of `2,080`.
Recorded in [`mpi_invariance_report.json`](mpi_invariance_report.json):

| scenario | wall `n1` / `n2` / `n4` (`/ n8`) [s] | notch severed | dynamic broken (iface) | final broken (`x > 8 mm`) | `tip_x` [mm] | `min(m/m₀)` | rebuilds | migrated (`damaged`) | `ghost_th` / `ghost_k` | `clamp_err` | `dt / dt_th_max` |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| `current` | `18.79` / `12.78` / `11.11` | `13,920` | `3,344` (`0`) | `17,264` (`3,120`) | `8.50` | `0.5989` | `111` | `0` | `0.00e+00` / `0.00e+00` | `0.00e+00` | `0.4755` |
| `reference` | `18.53` / `12.40` / `10.83` | `13,920` | `2,304` (`0`) | `16,224` (`2,880`) | `8.50` | `1.0000` | `111` | `0` | `0.00e+00` / `0.00e+00` | `0.00e+00` | `0.4755` |
| `migrating_current_kt` | `32.96` / `30.89` / `19.36` / `23.41` | `27,840` | `3,584` (`0`) | `31,424` (`3,264`) | `8.50` | `0.5989` | `111` | `256 (96)` / `1216 (400)` / `1936 (572)` | `0.00e+00` / `0.00e+00` | `0.00e+00` | `0.4832` |
| `multimat_tabulated_rebuild` | `17.67` / `10.51` / `7.39` / `7.36` | `27,840` | `15,736` (`4,592`) | `43,576` (`3,464`) | `8.50` | `0.4113` | `7` | `256 (96)` / `1216 (492)` / `1936 (756)` | `0.00e+00` / `0.00e+00` | `0.00e+00` | `0.4981` |

Worst-case discrepancies across all four scenarios and `2×1×1` / `2×2×1` /
`2×2×2`:

- Exact `0` on every topology, bond-breakage, ghost-forwarding and clamping check,
  and on `atom_damage_abs`, `atom_heat_cap_rel` and `t_min_abs`.
- Continuous fields:
  `atom_surf_dil_rel ≤ 6.66e-16` (gate `1e-12`),
  `atom_surf_dev_rel ≤ 2.69e-15` (gate `1e-12`),
  `atom_weighted_volume_rel ≤ 1.73e-15` (gate `1e-12`),
  `atom_intact_weighted_volume_rel ≤ 1.73e-15` (gate `1e-12`),
  `atom_thermal_stretch_abs ≤ 5.42e-19` (gate `1e-13`),
  `atom_temp_abs ≤ 5.68e-14 K` (gate `1e-10`),
  `t_max_abs ≤ 5.68e-14 K` (gate `1e-11`),
  `atom_cond_rel ≤ 3.42e-16` (gate `1e-11`),
  `atom_heat_rate_rel ≤ 1.91e-14` (gate `1e-10`),
  `atom_inelastic_theta_rel ≤ 2.05e-15` (gate `1e-10`),
  `atom_theta_rel ≤ 1.82e-11` (gate `1e-10`),
  `atom_pos_abs ≤ 6.96e-17 m` (gate `1e-12`),
  `atom_vel_rel ≤ 4.61e-11` (gate `1e-10`),
  `atom_force_rel ≤ 7.61e-11` (gate `1e-10`),
  `t_rms_rel ≤ 6.02e-15` (gate `1e-12`),
  `heat_rate_l2_rel ≤ 6.09e-15` (gate `1e-11`),
  `ke_rel ≤ 6.81e-13` (gate `1e-10`),
  `theta_l2_rel ≤ 7.24e-13` (gate `1e-10`),
  `force_l2_rel ≤ 1.38e-12` (gate `1e-10`),
  `momentum_drift ≤ 2.34e-13 N·s` (gate `1e-11`),
  `momentum_delta ≤ 2.89e-13 N·s` (gate `1e-11`).

## Honest weakness

- Proves parallel consistency only (not physical fracture-mechanics accuracy,
  which is gated separately in `examples/pd_thermal_shock_fracture`).
- Cross-rank migration is driven by a superposed uniform rigid-body drift
  velocity rather than large-strain fragment ejection or free-body detachment;
  empty-rank coupled thermo-mechanical fracture with per-material `k(T)` is
  verified separately at 1/2/4/8 ranks in
  `crates/soil_peri_thermal/tests/multimat_kt_empty_rank_mpi_invariance.rs` and
  `crates/soil_peri_core/tests/mpi_empty_rank.rs`.

## Running it

```bash
python3 examples/pd_thermal_shock_fracture_mpi_invariance/sweep.py
```

Re-render [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png)
from [`mpi_invariance_report.json`](mpi_invariance_report.json) without
re-running simulations:

```bash
python3 examples/pd_thermal_shock_fracture_mpi_invariance/sweep.py --plot-only
```
