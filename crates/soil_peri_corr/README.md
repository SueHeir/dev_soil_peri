# soil_peri_corr — non-ordinary state-based (correspondence) peridynamics

The non-ordinary state-based (**correspondence**) peridynamics tier in
`dev_soil_peri`. Where [`soil_peri_state`](../soil_peri_state) implements the isotropic
linear peridynamic solid (LPS), `soil_peri_corr` maps a nonlocal deformation gradient
`F` through **any** classical finite-strain continuum constitutive law `P(F)`
implementing [`ConstitutiveLaw`](src/constitutive.rs) — starting with the
compressible neo-Hookean hyperelastic law ([`NeoHookean`](src/neo_hookean.rs)) —
and adds zero-energy-mode (hourglass) stabilisation.

## Primary sources

- **Correspondence formulation:** S. A. Silling, M. Epton, O. Weckner, J. Xu &
  E. Askari, *Peridynamic States and Constitutive Modeling*, **Journal of
  Elasticity 88** (2007) 151–184.
- **Zero-energy-mode stabilisation:** D. J. Littlewood, *Simulation of Dynamic
  Fracture Using Peridynamics, Finite Element Modeling, and Contact*, **Proc.
  ASME IMECE2010**, IMECE2010-40621 (2010) 209–217; S. A. Silling, *Stability of
  peridynamic correspondence material models and their particle discretizations*,
  **Comput. Methods Appl. Mech. Engrg. 322** (2017) 42–57 (Section 4,
  non-uniform deformation state `z = Y - F ξ`).
- **Compressible neo-Hookean law:** J. Bonet & R. D. Wood, *Nonlinear Continuum
  Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University Press
  (2008).

## The model

For a material point `i` with reference bonds `ξ_ij = X_j − X_i`, deformed bonds
`y_ij = x_j − x_i`, scalar influence function `ω(|ξ_ij|)`, and partial-volume
weights `w_j V_j`:

```text
shape tensor          K_i   = Σ_j ω(|ξ_ij|) (ξ_ij ⊗ ξ_ij) w_j V_j
deformation gradient  F_i   = [Σ_j ω(|ξ_ij|) (y_ij ⊗ ξ_ij) w_j V_j] K_i⁻¹
constitutive stress   P_i   = P(F_i)       (any ConstitutiveLaw; default NeoHookean)
correspondence state  T_c   = ω(|ξ_ij|) P_i K_i⁻¹ ξ_ij
non-affine deviation  z_ij  = y_ij − F_i ξ_ij
stabilisation state   T_s   = g c_bond ω(|ξ_ij|) z_ij,   c_bond = 18 K / (π δ⁴)
net force on point i  F_i   = V_i Σ_j (T_ij − T_ji) w_j V_j,   T = T_c + T_s
```

Because `z_ij = 0` identically for any affine deformation `y = F ξ`, the
stabilisation vanishes on homogeneous strain states and preserves frame
indifference (`z(Q y) = Q z(y)`).

## Pluggable constitutive laws

Any classical finite-strain constitutive model (for example Mooney–Rivlin,
Ogden, Saint Venant–Kirchhoff, or a custom hyperelastic model) can implement
`soil_peri_corr::ConstitutiveLaw` (`energy(&self, f: &Mat3)`, `pk1(&self, f: &Mat3)`,
and optional `cauchy(&self, f: &Mat3)`) and be selected **per material from
TOML** through `ConstitutiveLawRegistry` without writing a custom `PreForce`
system:

1. Register a named factory (or fixed instance) on the `ConstitutiveLawRegistry`
   resource either before adding `PeriCorrPlugin` or after adding
   `CorrespondenceDefaultPlugins` (before `app.start()`):
   ```rust
   app.add_plugins(CorrespondenceDefaultPlugins);
   let mut registry = app
       .get_resource_ref::<ConstitutiveLawRegistry>()
       .cloned()
       .unwrap_or_default();
   registry.register("mooney_rivlin", |mat, params| {
       // Read law-specific TOML keys from `params: &toml::Table`
       // and/or `mat: &PeriMaterial`, returning `Result<Box<dyn ConstitutiveLaw>, String>`.
       ...
   });
   app.add_resource(registry);
   ```
2. Select the law per material in `[[peri_corr.materials]]` (or globally via
   `[peri_corr].default_law`). Any material omitted from `[[peri_corr.materials]]`
   uses `default_law` (built-in `"neo_hookean"`, `NeoHookean::from_youngs(E, nu)`).

Built-in laws:

- `NeoHookean::from_youngs(E, nu)` — default isotropic compressible neo-Hookean law
  (`law = "neo_hookean"`).
- `Orthotropic::from_engineering(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23)` —
  general 9-constant orthotropic Saint-Venant–Kirchhoff law (`law = "orthotropic"`,
  registered in `ConstitutiveLawRegistry::with_builtins()`) evaluated with a
  per-point right-handed orthonormal frame `(PeriCorrAtom::direction,
  PeriCorrAtom::direction2)` (`d3 = d1 x d2`, with optional default `d1`/`d2` in
  `[[peri_corr.materials]]` and `OrientedOrthotropic` adapter implementing
  `ConstitutiveLaw`), lifting the central-force bond-based Cauchy-relation
  restriction (`C_12 != C_66`, `C_13 != C_55`, `C_23 != C_44` independently).
- `TransverselyIsotropic::from_engineering(E_a, E_t, nu_a, nu_t, G_a)` — 5-constant
  transversely isotropic Saint-Venant–Kirchhoff law with per-point symmetry axis
  `PeriCorrAtom::direction` (and `OrientedTransverselyIsotropic` adapter implementing
  `ConstitutiveLaw`), enabled via `[peri_corr.transversely_isotropic]`.

During `ScheduleSetupSet::Setup`, `init_corr_material_laws` resolves every
material once into a flat `Vec<ResolvedLaw>` indexed by `atom_type`
(`CorrMaterialLaws`). The per-particle `PreForce` loop
(`corr_kinematics_and_stress` / `compute_kinematics_and_stress_with_laws`) is
therefore **allocation-free** and reads contiguous SoA columns: when all
materials use the built-in neo-Hookean law it dispatches through the statically
monomorphized `NeoHookean` path; built-in `"orthotropic"` dispatches statically
through `ResolvedLaw::Orthotropic` reading `PeriCorrAtom::direction[i]` and
`PeriCorrAtom::direction2[i]`; and when custom laws are present it indexes
`&ResolvedLaw` in O(1) without heap allocations.

**Future GPU / CubeCL note:** Both `ResolvedLaw::NeoHookean` and
`ResolvedLaw::Orthotropic` store closed plain-old-data (`Copy`) parameters and
read contiguous SoA columns, making them directly portable to device buffers and
closed-enum `#[cube]` kernels. User-registered laws
(`ResolvedLaw::Custom(Arc<dyn ConstitutiveLaw>)`) use CPU dynamic dispatch
(`&dyn ConstitutiveLaw` vtables), which cannot be executed directly inside GPU
kernels (CUDA/HIP/CubeCL). A future GPU backend will either promote
device-resident laws to closed POD enum variants / monomorphized `#[cube]`
kernels, or evaluate custom trait-object laws on the host.

For custom drivers that bypass the plugin schedule,
`compute_kinematics_and_stress_with` (per material) and
`compute_kinematics_and_stress_by_point` (per point, receiving each point's
material direction `PeriCorrAtom::direction[i]`) also remain available directly.

## Quasi-static relaxation, surface-traction & roller-symmetry plugins

`soil_peri_corr` provides three reusable GRASS plugins for boundary-value problems
(also re-exported in `soil_peri_core::prelude`):

- **`CundallRelaxPlugin`** ([`src/cundall_relax.rs`](src/cundall_relax.rs)) —
  Cundall (1976) global kinetic-damping quasi-static relaxer scheduled in
  `ParticleSimScheduleSet::PostFinalIntegration`. Computes the global
  translational kinetic energy via `CommResource::all_reduce_sum_f64` and zeroes
  all local velocities whenever a kinetic-energy peak is detected
  (`E_k^(n) < E_k^(n-1)`). Hot loops (`kinetic_energy_soa`,
  `zero_velocities_soa`) operate on contiguous SoA slices with zero heap
  allocations and no `f64` atomics for future GPU/CubeCL compatibility.
- **`TractionLayerPlugin`** ([`src/traction.rs`](src/traction.rs)) — volumetric
  planar surface-traction boundary condition (`TractionLayer`) scheduled in
  `ParticleSimScheduleSet::Force`. Distributes a prescribed nominal surface
  traction vector `t` [Pa] as a volumetric body-force density `b = t / depth`
  [N/m³] over an interior boundary layer of thickness `depth` adjacent to
  `X[axis] = face`, supporting both normal and shear tractions as well as
  runtime load scaling (`TractionLayerState::scale`). The hot kernel
  (`apply_traction_layers`) runs in a single i-centric, allocation-free SoA pass
  without `f64` atomics.
- **`RollerSymmetryCollarPlugin`** ([`src/roller_symmetry.rs`](src/roller_symmetry.rs)) —
  untruncated `2 * delta` antisymmetric roller-symmetry mirror collar scheduled
  in `ParticleSimScheduleSet::PreForce` (before `peri_corr_kinematics`, with an
  immediate `corr_ghost_sync` pass) and `ParticleSimScheduleSet::PostForce`.
  Enforces odd normal displacement (`x_m[a] = 2 * face - x_p[a]`) and even
  transverse displacement (`x_m[t] = x_p[t]`) across one or more planar
  symmetry faces, preserving full untruncated horizons for inner collar points
  while allowing free lateral Poisson expansion. Precomputed flat SoA index
  arrays and pre-allocated MPI peer buffers keep the per-step hot loops
  allocation-free and free of `f64` atomics across arbitrary 1/2/4-rank MPI
  decompositions.

## Configuration

```toml
[peri_corr]
influence = "inverse_length"   # constant | inverse_length | linear_decay
partial_volume = "linear"      # none | linear
# dim = 3                      # the only choice: a flat or straight family has a singular shape tensor
stabilisation_coeff = 0.1      # dimensionless gain g >= 0 (0 disables)
allow_inverted_points = false  # true: warn and go on without force on inverted points
#   A point is inverted if its neighbourhood is turned inside out; points that lost most of
#   their bonds are not counted.
# default_law = "neo_hookean"  # optional default law for unlisted materials

# Optional per-material constitutive-law selection:
# [[peri_corr.materials]]
# material = "elastomer"
# law = "mooney_rivlin"
# c10 = 1.5e8
# c01 = 5.0e7
# kappa = 7.5e8
```

A one-cell-thick lattice with `dim = 3` has the same singular shape tensor. The run
stops if no point has an invertible one. A sheet beside a thicker block is not
detected: its points carry no force.

### Inverted points

A point whose `det F` is not positive has no stress and carries no force. The run stops on
every rank and names the number of such points and the lowest tag. With
`allow_inverted_points = true` one rank warns instead, each time their number reaches a new
maximum.

`F` sums over the intact bonds but uses the shape tensor of the whole family. A point that lost
bonds therefore shows `det F < 1` even without deformation: about 1/8 if half of its family is
left in each direction, and 0 if the rest lies in a plane. Below 0.12 it counts as detached, not
as inverted, so debris does not stop a run.

A body is often held by auxiliary points, for example a rigid or sacrificial support behind it. Their
outer layer has neighbours on one side only and can invert first, while the body is still sound. The
resource `InvertedPointsIgnored` names such points by tag, and the check leaves them out:

```rust
app.add_resource(InvertedPointsIgnored(support_tags));
```

- Results at listed points must not be read. An inverted one still carries no force, and one rank
  warns the first time that happens.
- Every rank needs the whole list, because points move between ranks. The run stops if the lists
  differ or if a tag belongs to no point.
- Without the resource, or with an empty list, every point counts.

This model breaks no bonds itself. An application that does must rebuild `K^{-1}` of the affected
points from their intact bonds; with the old one a torn body can become unstable.

## Validation gates

- [`pd_corr_finite_strain`](../../examples/pd_corr_finite_strain) — homogeneous
  finite-strain patch test (uniaxial stretch, simple shear / Poynting effect,
  rigid rotation, small-strain comparison with `soil_peri_state`).
- [`pd_corr_zero_energy`](../../examples/pd_corr_zero_energy) — periodic-lattice
  checkerboard hourglass modal solution and smooth-wave dispersion trade-off.
- [`pd_corr_uniaxial_compression`](../../examples/pd_corr_uniaxial_compression)
  — free-standing 3-D bar compressed to 50% axial strain (`λ₁ = 0.50`) with
  `δ`- and `m`-convergence ladders, random-perturbation zero-energy-mode test,
  superposed rigid-rotation objectivity under 50% compression, and small-strain
  bar comparison with `soil_peri_state`.
- [`pd_corr_mpi_invariance`](../../examples/pd_corr_mpi_invariance) — 1/2/4-rank
  MPI decomposition invariance of `PeriCorrAtom` halo sync and dynamics.
- [`pd_anisotropic_response`](../../examples/pd_anisotropic_response) — 5-constant
  transversely isotropic stiffness recovery, Bond-transformed rotated axes,
  spatially varying per-point direction fields `d(X)`, and dynamic Christoffel
  plane-wave speeds along, across, and at 45° to the symmetry axis.
- [`pd_corr_orthotropic`](../../examples/pd_corr_orthotropic) — general 9-constant
  orthotropic correspondence elasticity (`law = "orthotropic"` in
  `ConstitutiveLawRegistry`) with per-point orthonormal frame `(d1, d2)`: 3-D
  aligned/off-axis/oblique stiffness recovery, lifting of all three Cauchy
  relations, spatially varying frame fields, finite-strain objectivity, and
  off-axis uniaxial tension with `δ`- and `m`-convergence sweeps.
