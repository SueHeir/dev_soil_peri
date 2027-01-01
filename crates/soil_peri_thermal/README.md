# soil_peri_thermal — Bond-based peridynamic heat conduction and thermo-mechanical coupling

Nonlocal bond-based peridynamic heat conduction and coupled linear
thermo-mechanics (with a pluggable eigenstrain hook) on the GRASS → SOIL stack.

## Primary references

- F. Bobaru & M. Duangpanya, *The peridynamic formulation for transient heat
  conduction*, **Int. J. Heat Mass Transf.** 53(19–20) (2010) 4047–4059,
  doi:[10.1016/j.ijheatmasstransfer.2010.05.024](https://doi.org/10.1016/j.ijheatmasstransfer.2010.05.024)
- F. Bobaru & M. Duangpanya, *A peridynamic formulation for transient heat
  conduction in bodies with evolving discontinuities*, **J. Comput. Phys.**
  231(7) (2012) 2764–2785,
  doi:[10.1016/j.jcp.2011.12.017](https://doi.org/10.1016/j.jcp.2011.12.017)
- S. Oterkus, E. Madenci & A. Agwai, *Peridynamic thermal diffusion*,
  **J. Comput. Phys.** 265 (2014) 71–96,
  doi:[10.1016/j.jcp.2014.01.027](https://doi.org/10.1016/j.jcp.2014.01.027)
- S. Oterkus, E. Madenci & A. Agwai, *Fully coupled peridynamic
  thermomechanics*, **J. Mech. Phys. Solids** 64 (2014) 1–23,
  doi:[10.1016/j.jmps.2013.10.011](https://doi.org/10.1016/j.jmps.2013.10.011)

## Heat conduction model

Each material point `i` exchanges heat pairwise with every intact partner `j`
inside its horizon `|ξ| ≤ δ`:

```text
ρ_i c_i (dT_i / dt) = Σ_j κ_ij * (T_j − T_i) / |ξ_ij| * V_j + q_i
```

with constant-micro-conductivity calibration reproducing classical `k ∇²T` in
the bulk continuous horizon limit:

| Dimension | `κ(k, δ)` |
|---|---|
| 1-D (`dim = 1`, unit cross-section) | `2 k / δ²` |
| 2-D (`dim = 2`, unit thickness) | `6 k / (π δ³)` |
| 3-D (`dim = 3`) | `6 k / (π δ⁴)` |

### Temperature-dependent conductivity `k(T)`

`ConductivityLaw` (`Constant`, `Linear`, `Tabulated`) evaluates `k_i = k(T_i)`
per point in `PreForce` before ghost synchronization. Bond micro-conductivity
is the harmonic mean `κ_ij = 2 κ_i κ_j / (κ_i + κ_j)`, which is symmetric in
`(i, j)` and guarantees exact pairwise flux antisymmetry (`V_i q_ij = −V_j q_ji`)
and discrete thermal energy conservation in insulated domains.

### 3-D orthotropic heat conduction

For 3-D orthotropic media with principal conductivities `k = [k_1, k_2, k_3]`
(configured via static `conductivity_ortho = [k1, k2, k3]` /
`[peri_thermal.conductivity_ortho]`, or per-axis temperature-dependent
`[[peri_thermal.conductivity_ortho_law]]` / `[peri_thermal.conductivity_ortho_law]`
wrapping `[ConductivityLaw; 3]`, with `dim = 3`), the `ortho` module evaluates
the strictly positive ellipsoidal directional micro-conductivity in each
point's local right-handed orthonormal material frame `R = [e_1, e_2, e_3]`
(`OrthoFrame`, constructed via Gram-Schmidt from `(d1, d2)`):

```text
κ(n; k, R, δ) = (6 / (π δ⁴ √(k_1 k_2 k_3))) * ((n·e_1)²/k_1 + (n·e_2)²/k_2 + (n·e_3)²/k_3)^(-5/2)
```

where `n = ξ / |ξ|`. Its spherical horizon integral reproduces the full global
anisotropic conduction operator `∇·(K ∇T)` with `K = R diag(k_1, k_2, k_3) R^T`
(including off-diagonal cross-derivative terms `K_xy, K_xz, K_yz` when rotated)
for arbitrary positive anisotropy ratios, reduces identically to `6 k / (π δ⁴)`
in the isotropic limit, and combines pairwise endpoint values via the harmonic
mean (`ortho_pair_micro_conductivity_in_frame`) using `#[forward]` per-point
`PeriThermalAtom::conductivity_ortho`, `ortho_frame_d1`, and `ortho_frame_d2`
so heterogeneous, temperature-dependent, and spatially varying rotated
orthotropic domains remain energy-conserving and MPI-invariant. A uniform
rotated frame can be set in TOML via `[peri_thermal.ortho_frame]` (`d1`, `d2`),
per-material orthotropic conductivity laws and rotated material frames can be
assigned per `[[dev_soil_peri.materials]]` name via
`[[peri_thermal.material_conductivity_ortho_laws]]` (mirroring
`[[peri_thermal.material_conductivity_laws]]`), and spatially varying per-point
frames can be prescribed via `set_thermal_point_frame` /
`set_thermal_frame_field`. When `surface_correction = true`,
`ortho_correction_factors_in_frame` solves a coupled 6-component symmetric
fourth-moment tensor system `[f_11, f_22, f_33, f_12, f_13, f_23]` paired
symmetrically via `ortho_bond_correction_in_frame` so rotated frames reproduce
all six components of `K = R diag(k) R^T` without off-diagonal quadrature bias.

## Nonlocal boundary treatments and the surface effect

Because peridynamics integrates over a finite horizon `δ`, points within `δ` of
a boundary have a truncated horizon family. This **thermal surface effect**
reduces effective local conductivity near uncompensated boundaries by up to ~50%
at a flat free face (and even more at edges and corners), while bare one-point
lattice quadrature without horizon-boundary volume adjustment also introduces an
`O(1/m)` bulk diffusivity overestimate (e.g., `(m + 1)/m` in 1-D).

`soil_peri_thermal` provides three complementary treatments:

1. **Fixed-temperature volumetric layer (`FixedLayer`)**: a fictitious region of
   thickness `depth` (typically `δ` or `2δ`) placed *outside* the boundary face
   (`face − depth ≤ x_a ≤ face` on `Side::Low`, `face ≤ x_a ≤ face + depth` on
   `Side::High`). Supports two `mode` settings:
   - `mode = "constant"` (default): clamps every collar point uniformly to
     `T(x_i) = value`, restoring full horizon coverage with an `O(δ)`
     boundary-layer shift relative to a local isothermal boundary.
   - `mode = "mirror"` (Oterkus, Madenci & Agwai 2014): odd-reflects each
     collar point `x_i` across `x_a = face` against its interior mirror partner
     `x_i*`, prescribing `T(x_i) = 2 * value − T(x_i*)` (points directly on the
     face plane clamp to `value`). Exact for linear gradients normal to the
     face and recovers second-order `O(δ²)` convergence to local isothermal
     boundaries. Precomputed into a flat Structure-of-Arrays
     [`FixedLayerTable`](src/boundary.rs) (`collar_idx`, `mirror_idx`,
     `face_value`, `mirror_weight`) for allocation-free, atomic-free per-step
     application; `FixedLayerTable::build_with_ghosts` (and
     `build_radial_with_ghosts` / `build_all_with_ghosts`) resolves cross-rank
     ghost mirror partners (`mirror_idx >= nlocal`) from `#[forward]`
     `PeriAtom::ref_pos` when an MPI domain split coincides with a mirror
     boundary, and `thermal_rebuild_fixed_layers` dynamically rebuilds the table
     after every SOIL `borders()` full rebuild (`CommState::FullRebuild`) so
     mirror and constant collars remain valid under cross-rank particle
     migration and atom sorting without adding overhead on `CommunicateOnly`
     steps.
   - **Radial/cylindrical Dirichlet collar (`RadialFixedLayer`)**: cylindrical
     counterpart on `r = radius` perpendicular to `axis` around `center`
     (`Side::Low` inner collar `radius − depth ≤ r ≤ radius`, `Side::High` outer
     collar `radius ≤ r ≤ radius + depth`), configurable via
     `[[peri_thermal.radial_fixed_layers]]` in both `constant` and `mirror`
     modes. In `mirror` mode, each collar point is reflected radially across
     `r = radius` to `r* = 2 * radius − r` and assigned the distance-weighted
     odd reflection `T(x_i) = (1 + w) * value − w * T(x_j)` (`w = |r_i − R| / |r_j − R|`,
     capped at `2.0`), compiled into the same flat SoA [`FixedLayerTable`] with
     full cross-rank ghost-partner support.
2. **Heat-flux volumetric layer (`FluxLayer`)**: an interior boundary layer of
   thickness `depth` adjacent to the face (`face ≤ x_a ≤ face + depth` on
   `Side::Low`, `face − depth ≤ x_a ≤ face` on `Side::High`) that converts a
   prescribed inward surface flux `q_s` [W/m²] into an equivalent volumetric
   source `q_vol = q_s / depth` [W/m³]. When `depth` spans an integer number of
   uniform grid planes (`n_planes * dx`), total injected power `Σ q_vol V_i`
   equals `q_s A` exactly.
3. **Axis-wise surface correction (`surface_correction = true`)**: evaluates
   the quadratic probe `T(x) = x_a²` along each axis `a ∈ {0, 1, 2}` on each
   point's reference family and scales `κ_ij` by the symmetric pair-averaged
   directional factor `g_ij = 0.5 * (Σ_a n_a² f_i[a] + Σ_a n_a² f_j[a])`, where
   `f_i[a] = 2 k / rate_i[a]`. This corrects both bulk `O(1/m)` quadrature error
   and free-surface truncation while preserving pairwise antisymmetry and exact
   discrete energy conservation.

### Horizon quadrature

Every conduction sum weights a neighbour's volume by the partial-volume fraction
of the scheme that built the family (`PeriMaterialTable::family`): `[peri_state]`
for `ThermoMechDefaultPlugins`, `[peri_bond]` for bond-based groups. Bulk
`k_eff / k` at `δ = 3.015 Δx`:

| scheme | `surface_correction` | 1-D | 2-D | 3-D |
|---|---|---|---|---|
| `linear` | `false` | 1.000 | 1.018 | 1.059 |
| `none` | `false` | 1.320 | 1.025 | 1.099 |
| either | `true` | 1.000 | 1.000 | 1.000 |

Choose `δ` slightly off a multiple of `Δx`. At `δ = mΔx` rounding decides which
points of the outermost shell join a `none` family.

### Resuming a checkpoint

Each checkpoint row records the partial-volume scheme and `surface_correction`
setting behind its factors. If the row has no record or `surface_correction` has
changed, the factors are recomputed from the stored reference positions and bonds.
Bonds broken since the factors were computed still count. The run stops if:

- a point's stored factors match neither all its bonds nor its intact ones;
- correction is switched on for a body that already has broken bonds, or whose
  orthotropic conductivity depends on temperature;
- the checkpoint records a different `partial_volume`.

See [`soil_peri_atom`](../soil_peri_atom/README.md#points-added-during-a-run) for points that are
added to a resumed or running body.

## Thermo-mechanical coupling and eigenstrain hook

For linear isotropic thermal expansion `α` and per-point prescribed isotropic
eigenstrain `ε_eig` (negative for shrinkage, positive for swelling), the
symmetric bond inelastic stretch is:

```text
s_inel(i, j) = α * (ΔT_i + ΔT_j) / 2 + (ε_eig,i + ε_eig,j) / 2
```

- **Ordinary state-based (`PeriThermoMechPlugin`)**: computes per-point
  inelastic dilatation `θ_inel` in `PreForce`, synchronizes it across ghosts,
  and subtracts the exact linear inelastic force state `t_inel` from `Atom::force`
  in `Force` (honouring `soil_peri_state`'s influence function, partial volume,
  weighted volume, and surface correction for any Poisson's ratio `ν ∈ (−1, ½)`).
- **Bond-based (`PeriBondThermoMechPlugin`)**: inserts
  `soil_peri_bond::BondForceCoupledOverride` so `soil_peri_bond::bond_based_force` yields,
  and evaluates both pairwise bond force (`c_eff * s_mech`) and critical-stretch
  breakage (`s_mech > s_0`, where `s_mech = s - s_inel`) in a single allocation-free,
  i-centric SoA pass in `Force`. Constrained thermal/eigenstrain shrinkage
  therefore fractures natively while stress-free expansion remains intact.
  In 2-D plane strain, both tiers multiply the inelastic stretch by `1 + ν`
  (`ν = 1/4` in the bond-based tier); in plane stress the factor is 1.
  In a 2-D run set `[peri_thermal] dim = 2` as well: a different value is not detected.
  The bond family takes its cell shape from the mechanical plugin. Without one, for heat or
  pressure alone, it takes it from this section, and a volume that does not fit is not detected.
- **Eigenstrain hook (`EigenstrainHook`)**: a pluggable resource holding a
  callback `(point_index, ref_pos, temperature) -> eigenstrain` invoked every
  step in `PreForce` before ghost sync, allowing external crates or examples to
  prescribe arbitrary space- or temperature-dependent shrinkage without
  modifying `soil_peri_thermal`.

## Timestep

Temperature advances by `[peri_thermal] dt` if set. Otherwise the default groups use
the `Atom::dt` each step drifted with, so heat and mechanics share one clock across
stages and under an adaptive stepper. FIRE's steps are not physical time, so set
`update_temperature = false` to hold temperatures during a FIRE relaxation. Used
without `SyncTimestepPlugin`, `PeriThermalPlugin` takes the stage's `[run] dt`.

The heat rate is computed in every step, even if the temperatures are held, because a program may
read it. Set `on = false` in the `HeatPass` resource while nothing does; the rates are then NaN.
A program that never reads it adds `HeatPass::off()`.

## Plugins

| Plugin / Group | Role |
|---|---|
| `PeriThermalPlugin` | `PeriThermalAtom`, `[peri_thermal]` config, `EigenstrainHook`, family/surface-correction setup, `k(T)` update, ghost sync, heat rate, explicit forward-Euler update with `FixedLayer` and `FluxLayer` |
| `PeriThermoMechPlugin` | State-based thermo-mechanical + eigenstrain force coupling onto `PeriStatePlugin` |
| `PeriBondThermoMechPlugin` | Bond-based thermo-mechanical + eigenstrain force coupling onto `BondBasedPlugin` |
| `ThermalDefaultPlugins` (`soil_peri_core`) | `PeriAtomPlugin` + `PeriLatticePlugin` + `SyncTimestepPlugin` + `PeriThermalPlugin` |
| `ThermoMechDefaultPlugins` (`soil_peri_core`) | `StateBasedDefaultPlugins` + `PeriThermalPlugin` + `PeriThermoMechPlugin` |
| `BondThermoMechDefaultPlugins` (`soil_peri_core`) | `BondBasedDefaultPlugins` + `PeriThermalPlugin` + `PeriBondThermoMechPlugin` |
