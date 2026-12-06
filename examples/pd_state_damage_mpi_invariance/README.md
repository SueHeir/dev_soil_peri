# State-based (`peri_state`) 1/2/4-rank MPI decomposition invariance with active bond breakage

Software / parallel verification gate for ordinary state-based peridynamics
(`PeriStatePlugin` + `VelocityVerletPlugin` + `SyncTimestepPlugin`) with
active critical-stretch bond breakage, `DamageWeightedVolume::Current` mode,
and spatially/temporally varying `PeriStateAtom::thermal_stretch`.

## What is tested

A 3-D brittle linear peridynamic solid (LPS) prism (`16 × 16 × 8 = 2048`
points, `Δx = 1 mm`, `δ = 3 mm`, `m = 3`, `E = 72 GPa`, `ν = 0.28 ≠ ¼`,
`ρ = 2440 kg/m³`, `G₀ = 135 J/m²`, periodic in `x` and `z`, free surfaces in
`y`, `160` Velocity-Verlet steps at `dt = 2×10⁻⁸ s`) is evolved across three
MPI decompositions of the identical domain:

- `n1`: `1×1×1` (1 rank, serial reference)
- `n2`: `2×1×1` (2 ranks, split at `x = 0.008 m`)
- `n4`: `2×2×1` (4 ranks, split at `x = 0.008 m` and `y = 0.008 m`)

A centered planar pre-notch (`PlanarNotch::y_center(0.008, 0.005, 0.011)` via
`introduce_state_notch_in_domain`) lies directly on the `y = 0.008 m` rank cut
and straddles the `x = 0.008 m` rank cut (`12,608` severed bond-endpoints).
An initial mode-I pre-strain (`ε_yy = 3.2×10⁻⁴`), smooth 3-D wave
perturbation, and a spatially/temporally varying negative `thermal_stretch`
field (updated on local points at the end of every step so SOIL's `Comm` stage
forwards `PeriStateAtom::thermal_stretch` to ghosts before the next
`state_dilatation`) drive dynamic critical-stretch bond breakage across both
rank cuts.

Both `damage_weighted_volume = "current"` (primary: `weighted_volume` shrinks
dynamically as bonds break and must be forwarded to ghosts by
`state_ghost_sync` before `state_based_force`) and `"reference"` are verified.

## Evidence tier and pass bands

- **Evidence tier:** Software / parallel verification (exact discrete bond-breakage
  identity + floating-point associativity floor against `1×1×1` + global linear
  momentum conservation under free `y` surfaces).
- **Pass bands:**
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

## Latest run (`mini-2`, `Elizabeths-Mac-Mini-2`, `arm64-darwin`, Open MPI 5.0.11)

![peri_state damage MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

**Result: PASS** across both modes (`current`, `reference`) and all
decompositions (`1×1×1`, `2×1×1`, `2×2×1`), recorded in
[`mpi_invariance_report.json`](mpi_invariance_report.json):

| mode | `n1` / `n2` / `n4` wall [s] | notch severed | dynamic broken | final broken | `max_damage` | `min(m/m₀)` | `asym` (`n1`) | `ghost_th_err` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `current` | `2.34` / `1.64` / `1.89` | `12,608` | `10,852` | `23,460` | `0.9157` | `0.0809` | `0` | `0.00e+00` |
| `reference` | `2.27` / `1.63` / `1.85` | `12,608` | `13,416` | `26,024` | `0.8315` | `1.0000` | `0` | `0.00e+00` |

Worst-case discrepancies across both modes and `2×1×1` / `2×2×1`:

- Discrete topology & bond breakage: exact `0` on `atom_count` (`2048`),
  `tag_mismatch`, `family_entries` (`335,360`), `notch_severed_mismatch`,
  `broken_bonds_mismatch`, `atom_broken_bonds_mismatch`,
  `atom_broken_hash_mismatch`, `atom_damage_abs`, `atom_thermal_stretch_abs`,
  and `ghost_th_err`.
- Continuous fields: `atom_weighted_volume_rel ≤ 1.34e-15` (gate `1e-12`),
  `atom_intact_weighted_volume_rel ≤ 1.34e-15` (gate `1e-12`),
  `atom_pos_abs ≤ 2.04e-17 m` (gate `1e-12`),
  `atom_theta_rel ≤ 2.09e-11` (gate `1e-10`),
  `atom_vel_rel ≤ 2.59e-11` (gate `1e-10`),
  `atom_force_rel ≤ 5.30e-11` (gate `1e-10`),
  `ke_rel ≤ 3.45e-13` (gate `1e-11`),
  `momentum_drift ≤ 1.37e-14 N·s` (gate `1e-11`),
  `momentum_delta ≤ 1.14e-14 N·s` (gate `1e-11`).

## Honest weakness

- Proves parallel consistency only (not physical fracture-mechanics accuracy,
  which is gated in `examples/st_plate_fracture`).
- Keeps particle displacements small (`< 0.5 Δx`) without cross-rank particle
  migration during active fracture, and does not include a `z`-axis rank split.

## Running it

```bash
python3 examples/pd_state_damage_mpi_invariance/sweep.py
```

Regenerate the plot from `mpi_invariance_report.json`:

```bash
python3 examples/pd_state_damage_mpi_invariance/sweep.py --plot-only
```
