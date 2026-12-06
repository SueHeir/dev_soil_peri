# Coupled transient thermal-shock fracture 1/2/4-rank MPI decomposition invariance

Software / parallel verification gate for coupled transient thermal-shock
fracture (`PeriThermalPlugin` + `PeriThermoMechPlugin` + `PeriStatePlugin` via
`ThermoMechDefaultPlugins` + `SyncTimestepPlugin`) with active critical-stretch
bond breakage (`BOND_BROKEN` symmetry), `DamageWeightedVolume::Current` halo
sync, `PeriThermoMechPlugin::sync_state_thermal_stretch` forwarding,
multi-rank `FixedLayer` Dirichlet quenching, and adiabatic broken bonds in
`PeriThermalPlugin`.

## What is tested

A 3-D brittle thermoelastic plane-strain slab (`16 × 16 × 8 = 2048` points,
`Δx = 1 mm`, `δ = 3 mm`, `m = 3`, `E = 72 GPa`, `ν = 0.22 ≠ ¼`,
`ρ = 2440 kg/m³`, `α = 9.0×10⁻⁶ K⁻¹`, `s₀ = 5.65×10⁻⁴`, `c_p = 1000 J/(kg·K)`,
`k = 2.196×10⁷ W/(m·K)` giving `κ = 9.0 m²/s` and explicit thermal stability
ratio `dt / dt_th_max = 0.3679 < 0.5`, light mass-proportional viscous damping
`γ = 3.0×10⁴ s⁻¹`, traction-free faces at `x = 0` and `x = 0.016 m`, periodic
`y` and `z`, `180` coupled explicit steps at `dt = 4×10⁻⁸ s`) is evolved across
two `DamageWeightedVolume` scenarios:

1. **`current`** (`damage_weighted_volume = "current"`, `min_weighted_volume_ratio = 0.05`):
   `n1` (`1×1×1`), `n2` (`2×1×1`, split at `x = 0.008 m`), and `n4` (`2×2×1`,
   split at `x = 0.008 m` and `y = 0.008 m`).
2. **`reference`** (`damage_weighted_volume = "reference"`, matching
   `examples/pd_thermal_shock_fracture`): same `1×1×1`, `2×1×1`, `2×2×1`
   decompositions.

A straight surface edge pre-flaw (`y = 0.008 m`, `0 ≤ x ≤ 0.008 m`, `13,920`
severed bond-endpoints via a tag-canonicalized symmetric crossing predicate that
skips periodic-`y` wrapped bonds) lies directly on the `y = 0.008 m` rank cut
and meets the `x = 0.008 m` rank cut. At `t = 0`, the `x = 0` face is quenched
from `T₀ = 300 K` to `T_s = 238 K` (`ΔT = 62 K`, `α ΔT = 5.58×10⁻⁴ < s₀`, so
zero step-0 quench spalling occurs) via `PeriThermalPlugin`'s `FixedLayer`
Dirichlet collar (`128` clamped points, split across ranks in `2×2×1`).

Conductive heat extraction builds constrained plane-strain tensile stress across
the pre-flaw, driving active dynamic critical-stretch bond breakage
(`s_mech = s − s_th > s₀`) directly across both the `x = 0.008 m` and
`y = 0.008 m` rank boundaries (`1,600` newly broken bond-endpoints in `current`,
`1,232` in `reference`; `1,440` / `1,808` total broken bond-endpoints on
`x > 0.008 m`; crack tip advancing past `x = 0.008 m` to `8.50 mm`). Broken
bonds simultaneously become adiabatic in `PeriThermalPlugin`'s `thermal_heat_rate`
kernel, and in `current` mode `weighted_volume` shrinks dynamically down to
`min(m/m₀) = 0.5989` and must remain synchronized across ghost halos for both
`PeriStatePlugin` (`state_based_force`) and `PeriThermoMechPlugin`
(`thermal_inelastic_dilatation`, `state_thermal_mechanical_force`).

## Evidence tier and pass bands

- **Evidence tier:** Software / parallel verification (exact discrete
  bond-breakage identity + floating-point associativity floor against `1×1×1` +
  exact `FixedLayer` Dirichlet clamping + global linear momentum conservation).
- **Pass bands (never relaxed across scenarios or rank counts):**
  - Exact `0` mismatch on `atom_count`, `tag_mismatch`, `family_entries`,
    `notch_severed_mismatch`, `fixed_layer_count_mismatch`,
    `broken_bonds_mismatch`, `atom_broken_bonds_mismatch`,
    `atom_broken_hash_mismatch` (order-independent 64-bit hash of broken partner
    tags per atom), and `asymmetric_bonds` on `n1`.
  - `ghost_th_err ≤ 1e-15` (direct check on every ghost row immediately after
    `PeriThermoMechPlugin::sync_state_thermal_stretch` and before
    `peri_state_dilatation` against `α (T − T_ref) + eigenstrain`).
  - `fixed_clamp_err ≤ 1e-12` (direct check of every `FixedLayer` point on every
    step).
  - `atom_damage_abs ≤ 1e-14`, `atom_thermal_stretch_abs ≤ 1e-13`,
    `atom_weighted_volume_rel ≤ 1e-12`, `atom_intact_weighted_volume_rel ≤ 1e-12`,
    `atom_pos_abs ≤ 1e-12 m`, `t_min_abs ≤ 1e-11 K`, `t_max_abs ≤ 1e-11 K`,
    `t_rms_rel ≤ 1e-12`, `heat_rate_l2_rel ≤ 1e-11`,
    `momentum_drift ≤ 1e-11 N·s`, `momentum_delta ≤ 1e-11 N·s`,
    `ke_rel ≤ 1e-10`, `theta_l2_rel ≤ 1e-10`, `force_l2_rel ≤ 1e-10`,
    `atom_temp_abs ≤ 1e-10 K`, and `atom_heat_rate_rel` /
    `atom_inelastic_theta_rel` / `atom_theta_rel` / `atom_vel_rel` /
    `atom_force_rel ≤ 1e-10`.
  - Activity guards: zero step-0 quench spalling (`initial_broken_bonds == notch_severed`),
    `dt / dt_th_max < 0.5`, positive dynamic bond breakage, `≥ 500` broken
    bond-endpoints on `x > 0.008 m`, crack tip `tip_x > 0.008 m`, active cooling
    on ghost rows (`min_ghost_th_stretch < -1e-5`), and `min(m/m₀) < 0.95` in
    `current` mode.

## Latest run (`mini-1`, `Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11)

![Coupled thermal-shock fracture MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

**Result: PASS** across both scenarios (`current`, `reference`) and all
decompositions (`1×1×1`, `2×1×1`, `2×2×1`), recorded in
[`mpi_invariance_report.json`](mpi_invariance_report.json):

| scenario | wall `n1` / `n2` / `n4` [s] | notch severed | dynamic broken | final broken (`x > 8 mm`) | `tip_x` [mm] | `max_damage` | `min(m/m₀)` | `ghost_th_err` | `clamp_err` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `current` | `4.14` / `3.38` / `2.92` | `13,920` | `1,600` | `15,520` (`1,440`) | `8.50` | `0.4028` | `0.5989` | `0.00e+00` | `0.00e+00` |
| `reference` | `4.03` / `3.33` / `2.91` | `13,920` | `1,232` | `15,152` (`1,808`) | `8.50` | `0.4028` | `1.0000` | `0.00e+00` | `0.00e+00` |

Worst-case discrepancies across both scenarios and `2×1×1` / `2×2×1`:

- Discrete topology & bond breakage: exact `0` on `atom_count` (`2048`),
  `tag_mismatch`, `family_entries` (`335,360`), `notch_severed_mismatch`
  (`13,920`), `fixed_layer_count_mismatch` (`128`), `broken_bonds_mismatch`,
  `atom_broken_bonds_mismatch`, `atom_broken_hash_mismatch`,
  `asymmetric_bonds` (`n1`), `atom_damage_abs`, `ghost_th_err`,
  `fixed_clamp_err`, `t_min_abs`, and `t_max_abs`.
- Continuous fields: `atom_weighted_volume_rel ≤ 1.15e-15` (gate `1e-12`),
  `atom_intact_weighted_volume_rel ≤ 1.15e-15` (gate `1e-12`),
  `atom_thermal_stretch_abs ≤ 5.42e-19` (gate `1e-13`),
  `atom_temp_abs ≤ 5.68e-14 K` (gate `1e-10`),
  `atom_heat_rate_rel ≤ 1.22e-14` (gate `1e-10`),
  `atom_inelastic_theta_rel ≤ 2.44e-15` (gate `1e-10`),
  `atom_theta_rel ≤ 6.96e-12` (gate `1e-10`),
  `atom_pos_abs ≤ 3.69e-17 m` (gate `1e-12`),
  `atom_vel_rel ≤ 4.67e-11` (gate `1e-10`),
  `atom_force_rel ≤ 6.00e-11` (gate `1e-10`),
  `t_rms_rel ≤ 3.99e-15` (gate `1e-12`),
  `heat_rate_l2_rel ≤ 3.66e-15` (gate `1e-11`),
  `ke_rel ≤ 1.06e-12` (gate `1e-10`),
  `theta_l2_rel ≤ 4.25e-13` (gate `1e-10`),
  `force_l2_rel ≤ 1.24e-12` (gate `1e-10`),
  `momentum_drift ≤ 3.98e-14 N·s` (gate `1e-11`),
  `momentum_delta ≤ 2.82e-14 N·s` (gate `1e-11`).

## Honest weakness

- Proves parallel consistency only (not physical fracture-mechanics accuracy,
  which is gated separately in `examples/pd_thermal_shock_fracture`).
- Exercises stationary `1×1×1`, `2×1×1`, and `2×2×1` decompositions on a
  single-material (`ntypes = 1`) slab with constant thermal conductivity `k`
  and `every = 1` neighbor rebuilds; `z`-axis rank splits (`2×2×2`),
  temperature-dependent `k(T)` during active fracture, and cross-rank particle
  migration of fractured coupled thermo-mechanical points are not exercised
  simultaneously here.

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
