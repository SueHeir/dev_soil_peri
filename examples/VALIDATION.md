# Validation Examples

- [bb_plate_fracture](bb_plate_fracture/) checks the bond-based fracture gate
  against the Silling-Askari critical-stretch relation and a digitized
  Ha-Bobaru crack trajectory. Its `verify_decomposition.py` independently
  reruns that serial gate before comparing the same fracture case at one and
  two MPI ranks; scope and limits are documented beside the example.
  Its [`decomposition_invariance.svg`](bb_plate_fracture/plots/decomposition_invariance.svg)
  is generated only after both gates pass and shows the observed MPI deltas
  against the stated f64 reduction bounds.
- [peri_family_consistency](peri_family_consistency/) checks one-rank vs
  two-rank SOIL neighbor/halo-backed family construction, damage, and crack
  span.
- [st_moduli_recovery](st_moduli_recovery/) is the ordinary state-based (linear
  peridynamic solid) homogeneous-deformation patch test. It recovers the input
  bulk and shear moduli at ν = 0.0, 0.1, 0.25 and 0.35 — the restriction to
  ν = ¼ that the bond-based tier carries is gone — and cross-checks the solver
  against [`lps_quadrature.py`](st_moduli_recovery/lps_quadrature.py), an
  independently written plain-Python quadrature of the same lattice integrals.
  The shear band is the computed one-point quadrature error of the
  `⟨(n_a n_b)²⟩ = 1/15` sphere average, not a fitted tolerance.
- [st_bar_convergence](st_bar_convergence/) is the state-based elastic bar
  against the classical uniaxial-tension solution, with δ-convergence and
  m-convergence ladders and the observed rates reported. Poisson's ratio is a
  prediction there, not a boundary condition: only the axial displacement is
  prescribed, in a nonlocal collar.
- [st_bond_based_equivalence](st_bond_based_equivalence/) is the regression
  gate. Configured to its reduction point (ν = ¼, `inverse_length`,
  `analytic` weighted volume) the state-based force reproduces the shipped
  bond-based force point for point, and `crates/peri_bond` is asserted
  byte-identical to the merge base.
- [pd_anisotropic_lamina](pd_anisotropic_lamina/) validates direction-dependent
  bond-based peridynamics (`peri_aniso`) wired via `[peri_aniso]` per-material
  direction config: isotropic force equivalence against `peri_bond`, 3D
  transversely isotropic stiffness recovery and Cauchy-relation checks,
  off-axis lamina modulus rotation against [`reference.py`](pd_anisotropic_lamina/reference.py),
  `fiber_matrix` directional stiffening, deep-interior linear patch tests, and
  an `m`-ladder diagnostic.
- [pd_anisotropic_stiffness](pd_anisotropic_stiffness/) validates recovery of
  the effective 6×6 stiffness tensor and transversely isotropic engineering
  constants from `peri_aniso::effective` (`effective.rs`) under homogeneous
  strains on an interior 3D cubic cloud across `isotropic`, `smooth`
  transversely isotropic, and `fiber_matrix` laws over an `m`-ladder,
  cross-checked against closed-form spherical integrals and an independent
  plain-Python discrete lattice sum.
- [pd_anisotropic_off_axis](pd_anisotropic_off_axis/) complements the affine
  patch tests above with a free-standing 3D lamina strip loaded in off-axis
  uniaxial tension (`0..90°`) using `AnisoBondBasedDefaultPlugins` and quenched
  dynamics with traction-free lateral faces. It validates interior off-axis
  modulus $E_x(\theta)$, unconstrained lateral contraction $\nu_{xy}(\theta)$,
  and extension-shear coupling $\eta_{xy,x}(\theta)$ against
  [`reference.py`](pd_anisotropic_lamina/reference.py) and an independent
  discrete lattice sum, while honestly quantifying the bond-based
  Cauchy-relation limitation and the uncompensated surface-softening deficit
  ([`off_axis_tension.png`](pd_anisotropic_off_axis/plots/off_axis_tension.png)).
- [pd_corr_finite_strain](pd_corr_finite_strain/) is the non-ordinary
  state-based (correspondence) finite-strain patch test (`peri_corr`). It
  verifies interior-point deformation gradient recovery, compressible
  neo-Hookean Cauchy stress under homogeneous finite uniaxial stretch (confined
  and unconfined, compression and tension up to 50% stretch) and finite simple
  shear (including the quadratic Poynting normal stress `σ₁₁ = μ γ²`), 45°
  rigid-body rotation objectivity, deep-interior force equilibrium and
  stabilisation invariance, and small-strain agreement with the ordinary
  state-based LPS model (`peri_state`) including `m`-convergence and `O(ε)`
  asymptotic reduction to linear elasticity.
- [pd_corr_zero_energy](pd_corr_zero_energy/) validates zero-energy (hourglass)
  mode stabilisation in `peri_corr`. On a 3-D periodic cubic lattice it shows
  unbounded checkerboard growth at `g = 0` (`13.0×`), bounded harmonic
  suppression for `g > 0` (`10.8×` at default `g = 0.1`, matching the exact
  analytical modal frequency and peak), and sweeps `g ∈ [0, 2]` on a smooth
  1-D longitudinal standing wave to quantify the artificial dispersive
  stiffening (`+24.8%` frequency shift at `g = 2`) against the exact discrete
  dispersion relation and the classical P-wave solution.
- [th_insulated_block](th_insulated_block/) is the thermal plugin smoke gate.
  It runs `PeriThermalPlugin` on an insulated 3D block over 2000 explicit steps
  in both uniform and heterogeneous surface-corrected modes, checking stability
  (`dt / dt_max`), discrete thermal energy conservation to round-off (`≤ 1e-12`
  relative), the discrete maximum principle, and active thermal relaxation.
- [pd_heat_conduction_1d](pd_heat_conduction_1d/) validates 1D transient
  peridynamic heat conduction (`PeriThermalPlugin`, `dim = 1`, surface-corrected
  with `2δ` volumetric `FixedLayer` boundaries) against the classical Carslaw–Jaeger
  transient slab Fourier series and semi-infinite `erfc` solutions in
  [`reference.py`](pd_heat_conduction_1d/reference.py). At `δ = 0.015`, `m = 3`
  the slab matches to `0.94%` / `0.54%` L2 (`Fo = 0.05` / `0.20`) and the
  semi-infinite body matches to `0.78%` / `0.62%` L2 (`t = 0.02` / `0.05`);
  the 4-rung δ-convergence ladder measures `p_δ = 1.030` (`O(δ)` boundary-layer
  dominated) and the 4-rung m-convergence ladder at fixed `δ = 0.08` measures
  self-convergence `p_m = 1.125` with the expected finite nonlocal offset plateau
  ([`heat_conduction_1d.png`](pd_heat_conduction_1d/plots/heat_conduction_1d.png)).
- [pd_pressure_diffusion_1d](pd_pressure_diffusion_1d/) validates rigid-skeleton
  1-D nonlocal Darcy pore-pressure diffusion (`peri_poro`) on a transversely
  periodic 3-D slab against the closed-form semi-infinite error-function
  solution, with four-rung δ-convergence (m = 3 fixed) and four-rung
  m-convergence (δ = 1/16 m fixed) ladders, discrete maximum-principle and
  transverse-uniformity checks, and committed convergence plots.
- [pd_strain_permeability](pd_strain_permeability/) verifies strain-dependent
  permeability feedback (`KozenyCarman` and `Exponential`, plus a `Constant`
  control and a dynamic compression ramp) in a compressed 3-D porous column
  against an independent 1-D Crank-Nicolson finite-difference reference in
  [`verify.py`](pd_strain_permeability/verify.py). All pressure profiles match
  the 1-D FD reference within 1.5% L2 at `delta = 3.5 mm`, with monotone
  `delta`-refinement down to 0.62% at `delta = 2.625 mm`.
- [pd_heat_kt_slab](pd_heat_kt_slab/) validates nonlinear temperature-dependent
  peridynamic heat conduction `k(T) = k0 * (1 + b * (T - T_a))` wired through
  `PeriThermalPlugin` (`harmonic_conductivity` + `FixedLayer` + surface
  correction) against the exact Kirchhoff-transform steady 1D slab solution in
  [`examples/pd_heat_conduction_1d/reference.py`](pd_heat_conduction_1d/reference.py).
  Across `b > 0` (`3×` conductivity increase), `b = 0` (linear limit), and
  `b < 0` (`0.5×` conductivity decrease), it checks stability, steady-state
  residual, cross-slab discrete flux conservation, nonlinear midpoint bow
  (`0.10%` and `0.03%` rel error), δ-convergence (rates `1.03` in $T$, `1.02`
  in flux, reflecting the `O(δ)` constant-collar boundary shift), and
  $m$-convergence ([`kt_slab_validation.png`](pd_heat_kt_slab/plots/kt_slab_validation.png)).
- [pd_thermal_expansion](pd_thermal_expansion/) validates isotropic linear
  thermo-mechanical coupling (`peri_thermal::coupling` wired via
  `PeriThermalBondCouplingPlugin` and `PeriThermalStateCouplingPlugin`) across
  both bond-based and ordinary state-based (LPS) force paths against
  [`reference.py`](pd_thermal_expansion/reference.py): free 3D block, clamped
  bar (sweeping `nu = 0.10, 0.25, 0.30`), fixed-free bar under a linear
  temperature gradient, and fully constrained 3D block (`nu = 0.00..0.35`,
  including the `nu = 0` reduction to the 1D bar stress).
- [pd_terzaghi_consolidation](pd_terzaghi_consolidation/) validates coupled
  ordinary state-based mechanics (`peri_state`) and nonlocal Darcy
  pore-pressure diffusion with Biot effective stress (`peri_poro`) on a 1-D
  oedometric column against the classical Terzaghi/Biot Fourier-series
  reference in [`reference.py`](pd_terzaghi_consolidation/reference.py) for
  both single-drained (`H_d = H`) and double-drained (`H_d = H/2`) boundary
  conditions, verifying pore-pressure profiles, settlement and degree of
  consolidation (`U_p` and `U_s`), `H_d²` time scaling, two-way Biot
  dilatation-rate coupling, and `m`-convergence. Its
  [`terzaghi_validation.svg`](pd_terzaghi_consolidation/plots/terzaghi_validation.svg)
  plots single- and double-drained isochrones and `U(T_v)` against the series.
- [pd_poroelastic_mandel](pd_poroelastic_mandel/) validates coupled nonlocal
  poroelasticity (`peri_state` + `peri_poro`) on the 2-D plane-strain Mandel
  problem against the analytic series in
  [`reference.py`](pd_poroelastic_mandel/reference.py), including the
  undrained initial response, the non-monotonic Mandel-Cryer centre
  pore-pressure overshoot, spatial pressure profiles, rigid-plate settlement,
  and a three-rung `δ`-convergence ladder (`m = 3`).
