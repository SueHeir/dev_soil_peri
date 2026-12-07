# Coupled transient thermal-shock fracture 1/2/4/8-rank MPI decomposition invariance

Software / parallel verification gate for coupled transient thermal-shock
fracture (`PeriThermalPlugin` + `PeriThermoMechPlugin` + `PeriStatePlugin` via
`ThermoMechDefaultPlugins` + `SyncTimestepPlugin`) with active critical-stretch
bond breakage (`BOND_BROKEN` symmetry), `DamageWeightedVolume::Current` halo
sync, `PeriThermoMechPlugin::sync_state_thermal_stretch` forwarding,
temperature-dependent `ConductivityLaw::Linear` `k(T)`, multi-rank `FixedLayer`
Dirichlet quenching, adiabatic broken bonds in `PeriThermalPlugin`, and
cross-rank particle migration of actively fracturing coupled thermo-mechanical
points across `x`, `y`, and `z` rank cuts.

## What is tested

A 3-D brittle thermoelastic plane-strain slab (`Δx = 1 mm`, `δ = 3 mm`, `m = 3`,
`E = 72 GPa`, `ν = 0.22 ≠ ¼`, `ρ = 2440 kg/m³`, `α = 9.0×10⁻⁶ K⁻¹`,
`s₀ = 5.65×10⁻⁴`, `c_p = 1000 J/(kg·K)`, light mass-proportional viscous
damping `γ = 3.0×10⁴ s⁻¹` relative to any rigid-body drift velocity,
traction-free faces at `x = 0` and `x = 0.016 m`, periodic `y` and `z`, `180`
coupled explicit steps at `dt = 4×10⁻⁸ s`) is evolved across three scenarios:

1. **`current`** (`16 × 16 × 8 = 2048` points, `damage_weighted_volume = "current"`,
   `min_weighted_volume_ratio = 0.05`, constant `k = 2.196×10⁷ W/(m·K)` giving
   `κ = 9.0 m²/s` and `dt / dt_th_max = 0.3679 < 0.5`, stationary): `n1`
   (`1×1×1`), `n2` (`2×1×1`, split at `x = 0.008 m`), and `n4` (`2×2×1`, split
   at `x = 0.008 m` and `y = 0.008 m`).
2. **`reference`** (`16 × 16 × 8 = 2048` points, `damage_weighted_volume = "reference"`,
   constant `k = 2.196×10⁷ W/(m·K)`, stationary, matching
   `examples/pd_thermal_shock_fracture`): same `1×1×1`, `2×1×1`, `2×2×1`
   decompositions.
3. **`migrating_current_kt`** (`16 × 16 × 16 = 4096` points,
   `damage_weighted_volume = "current"`, `ConductivityLaw::Linear` with
   `k₀ = 2.55×10⁷ W/(m·K)`, `b = 0.004 K⁻¹`, `T_ref = 300 K` giving
   `dt / dt_th_max = 0.4272 < 0.5` and `k ∈ [1.918×10⁷, 2.339×10⁷] W/(m·K)` at
   the final step, plus uniform rigid-body drift `v_drift = [180, 220, 200] m/s`
   driving `256` / `1,216` / `1,576` cross-rank point migrations including
   `96` / `400` / `486` actively damaged points with `damage > 0`): `n1`
   (`1×1×1`), `n2` (`2×1×1`), `n4` (`2×2×1`), and `n8` (`2×2×2`, 8-rank `z`-split
   at `z = 0.008 m`).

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
`z = 0.008 m` rank boundaries (`1,600` / `1,232` / `3,136` newly broken
bond-endpoints in `current` / `reference` / `migrating_current_kt`; `1,440` /
`1,808` / `2,816` total broken bond-endpoints on `x > 0.008 m`; crack tip
advancing past `x = 0.008 m` to `8.50 mm` in all three scenarios). Broken bonds
simultaneously become adiabatic in `PeriThermalPlugin`'s `thermal_heat_rate`
kernel, and in `current` mode `weighted_volume` shrinks dynamically down to
`min(m/m₀) = 0.5989` and remains synchronized across ghost halos and cross-rank
migrations for both `PeriStatePlugin` (`state_based_force`) and
`PeriThermoMechPlugin` (`thermal_inelastic_dilatation`,
`state_thermal_mechanical_force`).

## Evidence tier and pass bands

- **Evidence tier:** Software / parallel verification (exact discrete
  bond-breakage identity + floating-point associativity floor against `1×1×1` +
  exact `FixedLayer` Dirichlet clamping + exact ghost `k(T)` and
  `thermal_stretch` forwarding + global linear momentum conservation).
- **Pass bands (never relaxed across scenarios or rank counts):**
  - Exact `0` mismatch on `atom_count`, `tag_mismatch`, `family_entries`,
    `notch_severed_mismatch`, `fixed_layer_count_mismatch`,
    `broken_bonds_mismatch`, `atom_broken_bonds_mismatch`,
    `atom_broken_hash_mismatch` (order-independent 64-bit hash of broken partner
    tags per atom), and `asymmetric_bonds` on `n1`.
  - `ghost_th_err ≤ 1e-15` and `ghost_k_rel_err ≤ 1e-14` (direct check on every
    ghost row immediately after `PeriThermoMechPlugin::sync_state_thermal_stretch`
    and before `peri_state_dilatation` against `α (T − T_ref) + eigenstrain` and
    `ConductivityLaw::eval(T)`).
  - `fixed_clamp_err ≤ 1e-12` (direct check of every `FixedLayer` point on every
    step).
  - `atom_damage_abs ≤ 1e-14`, `atom_thermal_stretch_abs ≤ 1e-13`,
    `atom_weighted_volume_rel ≤ 1e-12`, `atom_intact_weighted_volume_rel ≤ 1e-12`,
    `atom_pos_abs ≤ 1e-12 m`, `atom_cond_rel ≤ 1e-11`, `t_min_abs ≤ 1e-11 K`,
    `t_max_abs ≤ 1e-11 K`, `t_rms_rel ≤ 1e-12`, `heat_rate_l2_rel ≤ 1e-11`,
    `momentum_drift ≤ 1e-11 N·s`, `momentum_delta ≤ 1e-11 N·s`,
    `ke_rel ≤ 1e-10`, `theta_l2_rel ≤ 1e-10`, `force_l2_rel ≤ 1e-10`,
    `atom_temp_abs ≤ 1e-10 K`, and `atom_heat_rate_rel` /
    `atom_inelastic_theta_rel` / `atom_theta_rel` / `atom_vel_rel` /
    `atom_force_rel ≤ 1e-10`.
  - Activity guards: zero step-0 quench spalling (`initial_broken_bonds == notch_severed`),
    `dt / dt_th_max < 0.5`, positive dynamic bond breakage, `≥ 500` broken
    bond-endpoints on `x > 0.008 m`, crack tip `tip_x > 0.008 m`, active cooling
    on ghost rows (`min_ghost_th_stretch < -1e-5`), `min(m/m₀) < 0.95` in
    `current` mode, `≥ 15%` spatial `k(T)` variation under
    `ConductivityLaw::Linear`, and strictly increasing cross-rank migration
    counts with `n_migrated_damaged > 0` across `n2` / `n4` / `n8`.

## Latest run (`mini-1`, `Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11)

![Coupled thermal-shock fracture MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

**Result: PASS** across all three scenarios (`current`, `reference`,
`migrating_current_kt`) and all decompositions (`1×1×1`, `2×1×1`, `2×2×1`,
`2×2×2`), recorded in
[`mpi_invariance_report.json`](mpi_invariance_report.json):

| scenario | wall `n1` / `n2` / `n4` (`/ n8`) [s] | notch severed | dynamic broken | final broken (`x > 8 mm`) | `tip_x` [mm] | `min(m/m₀)` | migrated (`damaged`) | `ghost_th` / `ghost_k` | `clamp_err` |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| `current` | `6.15` / `3.57` / `3.10` | `13,920` | `1,600` | `15,520` (`1,440`) | `8.50` | `0.5989` | `0` | `0.00e+00` / `0.00e+00` | `0.00e+00` |
| `reference` | `4.14` / `3.30` / `2.85` | `13,920` | `1,232` | `15,152` (`1,808`) | `8.50` | `1.0000` | `0` | `0.00e+00` / `0.00e+00` | `0.00e+00` |
| `migrating_current_kt` | `7.45` / `6.06` / `7.12` / `6.79` | `27,840` | `3,136` | `30,976` (`2,816`) | `8.50` | `0.5989` | `256 (96)` / `1216 (400)` / `1576 (486)` | `0.00e+00` / `0.00e+00` | `0.00e+00` |

Worst-case discrepancies across all three scenarios and `2×1×1` / `2×2×1` /
`2×2×2`:

- Discrete topology & bond breakage: exact `0` on `atom_count` (`2048` / `4096`),
  `tag_mismatch`, `family_entries` (`335,360` / `670,720`),
  `notch_severed_mismatch` (`13,920` / `27,840`), `fixed_layer_count_mismatch`
  (`128` / `256`), `broken_bonds_mismatch`, `atom_broken_bonds_mismatch`,
  `atom_broken_hash_mismatch`, `asymmetric_bonds` (`n1`), `atom_damage_abs`,
  `ghost_th_err`, `ghost_k_rel_err`, `fixed_clamp_err`, `t_min_abs`, and
  `t_max_abs`.
- Continuous fields: `atom_weighted_volume_rel ≤ 1.53e-15` (gate `1e-12`),
  `atom_intact_weighted_volume_rel ≤ 1.53e-15` (gate `1e-12`),
  `atom_thermal_stretch_abs ≤ 5.42e-19` (gate `1e-13`),
  `atom_temp_abs ≤ 5.68e-14 K` (gate `1e-10`),
  `atom_cond_rel ≤ 3.19e-16` (gate `1e-11`),
  `atom_heat_rate_rel ≤ 1.32e-14` (gate `1e-10`),
  `atom_inelastic_theta_rel ≤ 2.44e-15` (gate `1e-10`),
  `atom_theta_rel ≤ 1.13e-11` (gate `1e-10`),
  `atom_pos_abs ≤ 5.13e-17 m` (gate `1e-12`),
  `atom_vel_rel ≤ 4.67e-11` (gate `1e-10`),
  `atom_force_rel ≤ 7.08e-11` (gate `1e-10`),
  `t_rms_rel ≤ 8.58e-15` (gate `1e-12`),
  `heat_rate_l2_rel ≤ 4.33e-15` (gate `1e-11`),
  `ke_rel ≤ 1.06e-12` (gate `1e-10`),
  `theta_l2_rel ≤ 7.46e-13` (gate `1e-10`),
  `force_l2_rel ≤ 1.24e-12` (gate `1e-10`),
  `momentum_drift ≤ 1.36e-13 N·s` (gate `1e-11`),
  `momentum_delta ≤ 2.84e-13 N·s` (gate `1e-11`).

## Honest weakness

- Proves parallel consistency only (not physical fracture-mechanics accuracy,
  which is gated separately in `examples/pd_thermal_shock_fracture`).
- Uses a single-material (`ntypes = 1`) slab with `every = 1` neighbor rebuilds
  and a superposed uniform rigid-body drift velocity rather than multi-material
  interfaces, `ConductivityLaw::Tabulated`, displacement-triggered
  (`check = true`) rebuilds, or large-strain fragment ejection.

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
