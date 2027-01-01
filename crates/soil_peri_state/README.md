# soil_peri_state — ordinary state-based peridynamics (linear peridynamic solid)

The second peridynamic tier in dev_soil_peri. Where [`soil_peri_bond`](../soil_peri_bond)
carries a *pairwise* bond force and is therefore locked to Poisson's ratio
ν = ¼, this crate implements the **ordinary state-based** constitutive model of

> S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari,
> *Peridynamic States and Constitutive Modeling*,
> **Journal of Elasticity 88** (2007) 151–184,
> doi:[10.1007/s10659-007-9125-1](https://doi.org/10.1007/s10659-007-9125-1)

— the **linear peridynamic solid** (LPS). A point's force state depends on the
deformation of its *whole family*, not on one bond at a time, which buys an
independent bulk and shear modulus and so **any** ν in (−1, ½).

## The model

With reference bond `ξ = x′ − x`, relative displacement `η`, bond extension
`e = |ξ+η| − |ξ|` and influence function `ω(|ξ|)`:

```text
weighted volume   m   = ∫_H ω(|ξ|) |ξ|²  dV_ξ
dilatation        θ   = (3/m) ∫_H ω(|ξ|) |ξ| e  dV_ξ
deviatoric ext.   e^d = e − θ|ξ|/3
force state       t   = ω(|ξ|) [ 3K (θ/m) |ξ|  +  (15μ/m) e^d ]
force on point i  F_i = V_i Σ_j ( t_ij + t_ji ) M_ij  V_j
```

`t_ij` is built from `i`'s own `θ_i`, `m_i` and material constants, `t_ji` from
`j`'s; both endpoints see the same `|ξ|` and the same `e`. Because the force is
parallel to the deformed bond direction `M`, the material is *ordinary*.

### 2-D runs

The formulas above are the 3-D ones. With `dim = 2` in both `[peri_state]` and
`[[dev_soil_peri.lattice]]`, the family is a flat disc and the constants change:

```text
θ = (2/m) ∫_H ω |ξ| e dV_ξ,   e^d = e − θ|ξ|/2
t = ω [ 2K₂ (θ/m) |ξ| + (8μ/m) e^d ]
```

| `[dev_soil_peri] plane` | `K₂` | solid |
|---|---|---|
| `"strain"` (default) | `K + μ/3` | slab of a 3-D solid, no out-of-plane strain |
| `"stress"` | `9Kμ/(3K + 4μ)` | thin sheet, no out-of-plane stress |

`θ` is the in-plane trace of the strain. In plane strain, thermal and eigenstrain
are multiplied by `1 + ν`, because blocked out-of-plane expansion adds in-plane
stress. The virial stress has no out-of-plane component. `surface_correction =
"directional"` has no 2-D form and is refused. `lps_fracture_energy_planar` gives
the 2-D Griffith relation, which holds only at `ν = 1/4` in plane strain and `ν = 1/3`
in plane stress.

A one-cell-thick lattice run with `dim = 3` still uses the 3-D constants and is
about 1.75 to 2 times too stiff.

There is no 1-D mechanics: every tier that computes forces refuses `dim = 1` in
its own section or in a lattice block. `PeriStateDataPlugin` accepts it, for 1-D
pressure diffusion.

A 2-D checkpoint records its plane condition. A run stops if it resumes a
checkpoint with another plane condition, or a 2-D one without a record, such as
those written while 2-D runs still used the 3-D constants. 3-D checkpoints are
unchanged.

## Configuration

```toml
[peri_state]
influence = "inverse_length"         # constant | inverse_length | linear_decay
partial_volume = "linear"            # none | linear
weighted_volume = "discrete"         # discrete | analytic
surface_correction = "energy"        # none | energy | directional
damage_weighted_volume = "reference" # reference | current
min_weighted_volume_ratio = 0.05     # guard for damage_weighted_volume = "current"

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 200.0e9
poisson_ratio = 0.3                  # the whole point of this tier
density = 7850.0
# critical_stretch = 0.001           # omit (and omit fracture_energy) to stay elastic
```

| option | meaning |
|---|---|
| `influence` | `ω = 1` / `ω = 1/\|ξ\|` (`m = πδ⁴`, the bond-based-equivalent choice) / `ω = 1 − \|ξ\|/δ` |
| `partial_volume` | `none`, or the one-point partial-volume weight `(δ + Δx/2 − r)/Δx` on cells straddling the horizon (Parks et al., PDLAMMPS; analysed in Seleson, *CMAME* **282** (2014) 184). The family search radius grows to `δ + Δx/2` accordingly. |
| `weighted_volume` | `discrete` (the same truncated family sum used for `θ`, which makes `θ` exact for homogeneous strain at every point) or `analytic` (the closed form, required for the exact pointwise reduction to the bond-based model) |
| `surface_correction` | `none`, `energy` (scalar strain-energy-density factors from isotropic and shear probe deformations; Madenci & Oterkus 2014 §4.3; Le & Bobaru, *Comput. Mech.* **61** (2018) 499), or `directional` (variational 3×3 axis-wise bond-weight correction restoring `Σ ω g_i(n) ξ_a² w_j V_j = m_bulk / 3` along every axis at free surfaces) |
| `damage_weighted_volume` | `reference` (hold `weighted_volume` at its undamaged reference value `m_0` as bonds break — unconditionally CFL-stable and preserves exact reduction to `soil_peri_bond` at ν = ¼) or `current` (recompute `weighted_volume` from surviving intact bonds when `weighted_volume = "discrete"`, zeroing points below `min_weighted_volume_ratio * m_0`) |
| `min_weighted_volume_ratio` | minimum `intact_weighted_volume / ref_weighted_volume` ratio in `current` mode before active `weighted_volume` is zeroed to prevent a `1/m` singularity (default `0.05`) |

### Two design decisions worth recording

**The surface correction's reference is the *discrete bulk* value**, not the
classical continuum one: the probe energy of a point whose family is complete on
the same lattice. Using the continuum value would fold the one-point quadrature
error of the *bulk* operator into the surface factor, silently repairing the
very error the moduli and convergence gates exist to measure. With this choice
`g ≡ 1` in the interior by construction and `g ≠ 1` only where the family is
truncated. Note that `g_dev < 1` does occur: truncating a family does not
monotonically reduce its deviatoric probe response.

**`weighted_volume` is configurable** because the exact pointwise reduction to
the bond-based model needs `m = πδ⁴`, while the discrete sum is what makes the
dilatation exact at truncated families. Both are legitimate; the gates report
both.

## Reduction to the bond-based model

At ν = ¼, `K = 2E/3` and `μ = 2E/5`, so `3K − 5μ = 0`: the dilatation drops out
and `t = (15μ/m) ω e`. With `ω = 1/|ξ|` and `m = πδ⁴`,

```text
t_ij + t_ji = 30μ e / (πδ⁴|ξ|) = (18 K_bb / (πδ⁴)) · s = c · s,   K_bb = 2E/3
```

— *exactly* `soil_peri_bond`'s constant-micromodulus force. That identity is the
regression gate in
[`examples/st_bond_based_equivalence`](../../examples/st_bond_based_equivalence).

## Plugins

| plugin | what it adds |
|---|---|
| `PeriStateDataPlugin` | the `PeriStateAtom` columns, `[peri_state]` config, and the reference family / weighted volume / surface factors — but **no force system**, for examples that drive the kernels themselves over several load cases |
| `PeriStatePlugin` | the above plus the dilatation pass, the mid-step ghost sync, and the LPS force |

## MPI status

A state-based material needs each point's *neighbours'* `θ`, `m`, and
surface-correction factors, so one extra **forward ghost exchange is required
per step**, between the dilatation pass and the force pass. `PeriStatePlugin`
registers `state_ghost_sync` in `PreForce` (after `state_dilatation`),
`PeriStateDataPlugin` also syncs immediately after `build_state_families` so
ghost rows receive `m` and surface factors on step 0, and every neighbour-read
column of `PeriStateAtom` (`theta`, `weighted_volume`, `intact_weighted_volume`,
`surface_dilatation`, `surface_deviatoric`, `surface_directional`,
`thermal_stretch`) is marked `#[forward]`.

Multi-rank decomposition invariance (`1×1×1`, `2×1×1`, `2×2×1`) for both
`weighted_volume = "discrete"` and `weighted_volume = "analytic"` with
`surface_correction = "energy"` — covering `state_ghost_sync` forward exchange
of `theta`, `weighted_volume`, `surface_dilatation`, and `surface_deviatoric`
plus rank-count invariance of the discrete-bulk surface-correction collective
reductions — is verified by
[`examples/pd_state_mpi_invariance`](../../examples/pd_state_mpi_invariance)
(recorded in [`examples/VERIFICATION.md`](../../examples/VERIFICATION.md)).
The physical validation gates (`st_moduli_recovery`, `st_bar_convergence`,
`st_bond_based_equivalence`, `st_plate_fracture`) remain single-process
(`--no-default-features`).

## Fracture and damage

Critical-stretch bond breakage runs in `state_dilatation` (via the fused,
allocation-free SoA loop `update_state_bonds_and_dilatation_in_domain`):

```text
stretch            = (|y_j − y_i| − r₀) / r₀
thermal_stretch    = ½ (ε_th,i + ε_th,j)
mechanical_stretch = stretch − thermal_stretch
```

A bond with `mechanical_stretch > s₀` (`PeriMaterialTable::critical_stretch_ij`)
is irreversibly marked `BOND_BROKEN`. Materials without `critical_stretch` or
`fracture_energy` have `s₀ = ∞` and remain purely elastic. Each pass updates
`PeriAtom::damage` (`n_broken / n₀`), `PeriStateAtom::intact_weighted_volume`,
and `PeriStateAtom::weighted_volume` according to `DamageWeightedVolume`.
`lps_critical_stretch` and `lps_fracture_energy` provide the 3-D LPS Griffith
relation `G₀ = C_ω K δ s₀²` for all three influence functions. It holds only at
`ν = 1/4`: with this `s₀`, the toughness of a slowly growing mode-I crack is about
1.9 times `G₀` at `ν = 0`, 0.7 times at `ν = 0.35` and 0.5 times at `ν = 0.4`.

## Validation

| gate | what it shows |
|---|---|
| [`st_moduli_recovery`](../../examples/st_moduli_recovery) | homogeneous deformation recovers `K` and `μ` at ν = 0.0, 0.1, 0.25, 0.35, against an independently coded quadrature |
| [`st_bar_convergence`](../../examples/st_bar_convergence) | elastic bar vs the analytic uniaxial solution, with δ- and m-convergence ladders and observed rates |
| [`st_bond_based_equivalence`](../../examples/st_bond_based_equivalence) | at ν = ¼ this tier *is* `soil_peri_bond`, point for point — the regression gate |
| [`st_plate_fracture`](../../examples/st_plate_fracture) | mode-I notched-specimen fracture gate with δ- and m-convergence sweeps, Griffith energy check, emergent threshold, and thermal-stretch-aware fracture checks |
