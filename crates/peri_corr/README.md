# peri_corr — non-ordinary state-based (correspondence) peridynamics

The non-ordinary state-based (**correspondence**) peridynamics tier in
`dev_soil_peri`. Where [`peri_state`](../peri_state) implements the isotropic
linear peridynamic solid (LPS), `peri_corr` maps a nonlocal deformation gradient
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

Any classical finite-strain constitutive model can implement
`peri_corr::ConstitutiveLaw` (`energy(&self, f: &Mat3)`, `pk1(&self, f: &Mat3)`,
and optional `cauchy(&self, f: &Mat3)`) and be evaluated through
`compute_kinematics_and_stress_with` (per material) or
`compute_kinematics_and_stress_by_point` (per point, receiving each point's
material direction `PeriCorrAtom::direction[i]`). Built-in laws:

- `NeoHookean::from_youngs(E, nu)` — default isotropic compressible neo-Hookean law.
- `TransverselyIsotropic::from_engineering(E_a, E_t, nu_a, nu_t, G_a)` — 5-constant
  transversely isotropic Saint-Venant–Kirchhoff law with per-point symmetry axis
  `PeriCorrAtom::direction` (and `OrientedTransverselyIsotropic` adapter implementing
  `ConstitutiveLaw`), enabled via `[peri_corr.transversely_isotropic]`.

## Configuration

```toml
[peri_corr]
influence = "inverse_length"   # constant | inverse_length | linear_decay
partial_volume = "linear"      # none | linear
stabilisation_coeff = 0.1      # dimensionless gain g >= 0 (0 disables)
```

## Validation gates

- [`pd_corr_finite_strain`](../../examples/pd_corr_finite_strain) — homogeneous
  finite-strain patch test (uniaxial stretch, simple shear / Poynting effect,
  rigid rotation, small-strain comparison with `peri_state`).
- [`pd_corr_zero_energy`](../../examples/pd_corr_zero_energy) — periodic-lattice
  checkerboard hourglass modal solution and smooth-wave dispersion trade-off.
- [`pd_corr_uniaxial_compression`](../../examples/pd_corr_uniaxial_compression)
  — free-standing 3-D bar compressed to 50% axial strain (`λ₁ = 0.50`) with
  `δ`- and `m`-convergence ladders, random-perturbation zero-energy-mode test,
  superposed rigid-rotation objectivity under 50% compression, and small-strain
  bar comparison with `peri_state`.
- [`pd_corr_mpi_invariance`](../../examples/pd_corr_mpi_invariance) — 1/2/4-rank
  MPI decomposition invariance of `PeriCorrAtom` halo sync and dynamics.
- [`pd_anisotropic_response`](../../examples/pd_anisotropic_response) — 5-constant
  transversely isotropic stiffness recovery, Bond-transformed rotated axes,
  spatially varying per-point direction fields `d(X)`, and dynamic Christoffel
  plane-wave speeds along, across, and at 45° to the symmetry axis.
