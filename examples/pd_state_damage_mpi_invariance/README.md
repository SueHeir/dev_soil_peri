# State-based (`soil_peri_state`) 1/2/4/8-rank MPI decomposition invariance with active bond breakage and migration

Software / parallel verification gate for ordinary state-based peridynamics
(`PeriStatePlugin` + `VelocityVerletPlugin` + `SyncTimestepPlugin`) with
active critical-stretch bond breakage, `DamageWeightedVolume::Current` mode,
spatially/temporally varying `PeriStateAtom::thermal_stretch`, and cross-rank
particle migration of partially damaged atoms and `BondStore` entries.

## What is tested

A 3-D brittle linear peridynamic solid (LPS) prism (`Δx = 1 mm`, `δ = 3 mm`,
`m = 3`, `E = 72 GPa`, `ν = 0.28 ≠ ¼`, `ρ = 2440 kg/m³`, `G₀ = 135 J/m²`,
periodic in `x` and `z`, free surfaces in `y` with `4 mm` padding on each side,
`160` Velocity-Verlet steps at `dt = 2×10⁻⁸ s`) is evolved across three
scenarios:

1. **`current`** (stationary, `16 × 16 × 8 = 2048` points, `damage_weighted_volume = "current"`):
   `n1` (`1×1×1`), `n2` (`2×1×1`, split at `x = 0.008 m`), and `n4` (`2×2×1`,
   split at `x = 0.008 m` and `y = 0.008 m`).
2. **`reference`** (stationary, `16 × 16 × 8 = 2048` points, `damage_weighted_volume = "reference"`):
   same `1×1×1`, `2×1×1`, `2×2×1` decompositions.
3. **`migrating_current`** (migrating 8-rank `z`-split, `16 × 16 × 16 = 4096`
   points, `damage_weighted_volume = "current"`, `drift_vel = [500, 450, 550] m/s`):
   `n1` (`1×1×1`), `n2` (`2×1×1`), `n4` (`2×2×1`), and `n8` (`2×2×2`, split at
   `x = 0.008 m`, `y = 0.008 m`, and `z = 0.008 m`). The rigid-body drift
   translates the actively fracturing prism by `(1.60, 1.44, 1.76) mm` (`> Δx`
   on all three axes), driving cross-rank migration of partially damaged atoms
   and their `BondStore` (`BOND_BROKEN`) entries across `x`, `y`, and `z` rank
   boundaries while staying well within the `y ∈ [-0.004, 0.020] m` free-surface
   headroom.

A centered planar pre-notch (`PlanarNotch::y_center(0.008, 0.005, 0.011)` via
`introduce_state_notch_in_domain`) lies directly on the `y = 0.008 m` rank cut,
straddles the `x = 0.008 m` rank cut, and spans the `z = 0.008 m` rank cut in
`2×2×2` runs (`12,608` severed bond-endpoints on `16×16×8`; `25,216` on
`16×16×16`). An initial mode-I pre-strain (`ε_yy = 3.2×10⁻⁴`), smooth 3-D wave
perturbation, and a spatially/temporally varying negative `thermal_stretch`
field (updated on local points at the end of every step so SOIL's `Comm` stage
forwards `PeriStateAtom::thermal_stretch` to ghosts before the next
`state_dilatation`) drive dynamic critical-stretch bond breakage across all
rank cuts.

In `damage_weighted_volume = "current"` mode, `weighted_volume` shrinks
dynamically as bonds break and must be forwarded to ghosts by
`state_ghost_sync` before `state_based_force` and preserved alongside
`ref_weighted_volume`, `intact_weighted_volume`, `damage`, and `BondStore`
entries across cross-rank `AtomData` migration.

## Evidence tier and pass bands

- **Evidence tier:** Software / parallel verification (exact discrete bond-breakage
  identity + floating-point associativity floor against `1×1×1` + global linear
  momentum conservation under free `y` surfaces).
- **Pass bands (unchanged across all scenarios and rank counts):**
  - Exact `0` mismatch on `atom_count`, `tag_mismatch`, `family_entries`,
    `notch_severed_mismatch`, `broken_bonds_mismatch`,
    `atom_broken_bonds_mismatch`, `atom_broken_hash_mismatch` (order-independent
    64-bit hash of broken partner tags per atom), and `asymmetric_bonds` on `n1`.
  - `ghost_th_err ≤ 1e-15` (direct check of every ghost row's `thermal_stretch`
    against the analytic prescribed field before `state_dilatation`).
  - `atom_damage_abs ≤ 1e-14`, `atom_thermal_stretch_abs ≤ 1e-15`,
    `atom_weighted_volume_rel ≤ 1e-12`, `atom_intact_weighted_volume_rel ≤ 1e-12`,
    `atom_pos_abs ≤ 1e-12 m`, `momentum_drift ≤ 1e-11 N·s`,
    `momentum_delta ≤ 1e-11 N·s`, `ke_rel ≤ 1e-11`, `theta_l2_rel ≤ 1e-11`,
    `force_l2_rel ≤ 1e-11`, and `atom_theta_rel` / `atom_vel_rel` /
    `atom_force_rel ≤ 1e-10`.
  - Activity guards for `migrating_current`: positive cross-rank migration of
    both total atoms and partially damaged atoms (`damage > 0`) on `n2`, `n4`,
    and `n8`, with strictly greater migrated and migrated-damaged counts on
    `n8` than `n4` to verify `z`-split migration.

## Latest run (`mini-1`, `Elizabeths-Mac-Mini`, `arm64-darwin`, Open MPI 5.0.11)

![soil_peri_state damage MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

**Result: PASS** across all three scenarios (`current`, `reference`,
`migrating_current`) and all decompositions (`1×1×1`, `2×1×1`, `2×2×1`, and
`2×2×2`), recorded in [`mpi_invariance_report.json`](mpi_invariance_report.json):

| scenario | wall `n1` / `n2` / `n4` (`/ n8`) [s] | notch severed | dynamic broken | final broken | `max_damage` | `min(m/m₀)` | migrated (`dmg > 0`) | `ghost_th_err` |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `current` | `2.13` / `1.55` / `1.58` | `12,608` | `10,852` | `23,460` | `0.9157` | `0.0809` | `0` | `0.00e+00` |
| `reference` | `1.79` / `1.50` / `1.84` | `12,608` | `13,416` | `26,024` | `0.8315` | `1.0000` | `0` | `0.00e+00` |
| `migrating_current` | `5.51` / `4.78` / `3.59` / `4.63` | `25,216` | `21,668` | `46,884` | `0.9382` | `0.0577` | `n2`: `1024 (435)`, `n4`: `1216 (627)`, `n8`: `1936 (843)` | `0.00e+00` |

Worst-case discrepancies across all three scenarios and `2×1×1` / `2×2×1` / `2×2×2`:

- Discrete topology & bond breakage: exact `0` on `atom_count` (`2048` / `4096`),
  `tag_mismatch`, `family_entries` (`335,360` / `670,720`),
  `notch_severed_mismatch`, `broken_bonds_mismatch`,
  `atom_broken_bonds_mismatch`, `atom_broken_hash_mismatch`,
  `asymmetric_bonds` (`n1`), `atom_damage_abs`, `atom_thermal_stretch_abs`,
  and `ghost_th_err`.
- Continuous fields: `atom_weighted_volume_rel ≤ 1.34e-15` (gate `1e-12`),
  `atom_intact_weighted_volume_rel ≤ 1.34e-15` (gate `1e-12`),
  `atom_pos_abs ≤ 2.23e-17 m` (gate `1e-12`),
  `atom_theta_rel ≤ 2.66e-11` (gate `1e-10`),
  `atom_vel_rel ≤ 2.59e-11` (gate `1e-10`; `≤ 1.34e-13` on `migrating_current`),
  `atom_force_rel ≤ 5.59e-11` (gate `1e-10`),
  `ke_rel ≤ 3.45e-13` (gate `1e-11`),
  `theta_l2_rel ≤ 7.39e-13` (gate `1e-11`),
  `force_l2_rel ≤ 5.61e-13` (gate `1e-11`),
  `momentum_drift ≤ 6.69e-14 N·s` (gate `1e-11`),
  `momentum_delta ≤ 2.80e-13 N·s` (gate `1e-11`).

## Honest weakness

- Proves parallel consistency only (not physical fracture-mechanics accuracy,
  which is gated in `examples/st_plate_fracture`).
- Cross-rank migration is driven by a superposed uniform rigid-body drift
  velocity on a single-material (`ntypes = 1`) lattice with `every = 1`
  neighbor rebuilds rather than large-strain fragment ejection or
  displacement-triggered (`check = true`) rebuilds.

## Running it

```bash
python3 examples/pd_state_damage_mpi_invariance/sweep.py
```

Regenerate the plot from `mpi_invariance_report.json`:

```bash
python3 examples/pd_state_damage_mpi_invariance/sweep.py --plot-only
```
