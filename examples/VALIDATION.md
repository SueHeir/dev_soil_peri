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
  peridynamic solid) homogeneous-deformation patch test (**PASS**). It recovers
  the input bulk and shear moduli at ν = 0.0, 0.1, 0.25 and 0.35 — the
  restriction to ν = ¼ that the bond-based tier carries is gone — and
  cross-checks the solver against [`lps_quadrature.py`](st_moduli_recovery/lps_quadrature.py),
  an independently written plain-Python quadrature of the same lattice
  integrals. The shear band is the computed one-point quadrature error of the
  `⟨(n_a n_b)²⟩ = 1/15` sphere average, not a fitted tolerance.
- [`planar_elasticity`](../crates/soil_peri_core/tests/planar_elasticity.rs) is a
  test, not an example. It compares the state-based, bond-based, anisotropic
  (isotropic law), thermo-mechanical and poroelastic tiers at `dim = 2` with plane
  elasticity (**PASS**). In plane strain and plane stress, `C₁₁ + G` is 1.000 of
  theory (bond-based: after dividing out the lattice quadrature error), and so are
  the constrained thermal and pore-pressure stresses. With 3-D constants the ratio in plane strain would be 1.750, 1.875 and
  1.969 (ν = 0, 0.25, 0.35) for the state-based tier and 415 for the bond-based
  tier (δ = 3.01 mm). Correspondence refuses `dim = 2`, and every tier refuses 1-D
  mechanics. The mechanical examples listed here are 3-D, so none of them covers
  2-D or thin-sheet runs.
- [st_bar_convergence](st_bar_convergence/) is the state-based elastic bar
  against the classical uniaxial-tension solution (**PASS**, all checks A–G on
  `mini-1` / `mini-2`, `aarch64-apple-darwin`), with a 4-rung δ-convergence
  ladder (`δ/H = 0.30, 0.20, 0.15, 0.10`) and 3-rung m-convergence ladder
  (`delta_l2 = 1.145`, `delta_E = 0.746`, `m_self = 2.244`). Poisson's ratio is
  a prediction there, not a boundary condition: only the axial displacement is
  prescribed, in a nonlocal collar. Using variational directional bond-weight
  surface correction (`surface_correction = "directional"`), relaxation,
  reaction balance, collar Young's modulus (`C/E = +3.22%` at `δ/H = 0.10`,
  band `5%`, down from `+12.12%` at `δ/H = 0.15` under scalar `energy`),
  Poisson's ratio (`ν_meas = 0.3003` at finest δ; `ν ∈ {0.1, 0.3, 0.35}` sweep),
  δ-convergence, and m-convergence all **PASS**. See
  [`convergence.png`](st_bar_convergence/plots/convergence.png).
- [st_bond_based_equivalence](st_bond_based_equivalence/) is the regression
  gate (**PASS**). Configured to its reduction point (ν = ¼, `inverse_length`,
  `analytic` weighted volume) the state-based force reproduces the shipped
  bond-based force point for point (`max |ΔF| = 8.88e-16 N` at step 5; 2000-step
  divergence `0.62×` global / `1.12×` pointwise of the `1e-12` dt-perturbed
  bond-model control), and `crates/peri_bond` is asserted byte-identical to the
  merge base.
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
  uniaxial tension (`0..90°`) using `AnisoBondBasedDefaultPlugins`
  (`partial_volume = "linear"`, `surface_correction = "energy"`) and quenched
  dynamics with traction-free lateral faces. It validates interior off-axis
  modulus $E_x(\theta)$, surface-corrected collar-reaction modulus recovery
  against $E_x^{\text{int}}(\theta)$ (reducing the $11.8\%$–$14.4\%$ raw
  surface-softening deficit on the $14\times 14$ cross-section to
  $+3.6\%$–$+4.6\%$, band $5\%$), unconstrained lateral contraction
  $\nu_{xy}(\theta)$, and extension-shear coupling $\eta_{xy,x}(\theta)$
  against [`reference.py`](pd_anisotropic_lamina/reference.py) and an
  independent discrete lattice sum, while honestly quantifying the bond-based
  Cauchy-relation limitation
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
  the 4-rung δ-convergence ladder measures `p_δ = 1.030` (`O(δ)` constant-collar
  boundary-layer dominated) vs `p_δ = 2.002` with `mode = "mirror"` odd-reflected
  Dirichlet collars (`224×` lower L2 error at `δ = 0.015`, `2.41e-5` vs `5.40e-3`),
  and the 4-rung m-convergence ladders at fixed `δ = 0.08` measure
  self-convergence `p_m = 1.125` (constant) / `1.284` (mirror) with the expected
  `O(δ)` and `O(δ²)` finite nonlocal offset plateaus (`35×` smaller under mirror)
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
  (`0.10%` and `0.03%` rel error), δ-convergence (rates `0.98` in $T$, `0.99`
  in flux, reflecting the `O(δ)` constant-collar boundary shift), and
  $m$-convergence ([`kt_slab_validation.png`](pd_heat_kt_slab/plots/kt_slab_validation.png)).
- [pd_corr_uniaxial_compression](pd_corr_uniaxial_compression/) validates the
  stabilised correspondence model (`peri_corr`, `CorrespondenceDefaultPlugins`)
  on a free-standing 3-D compressible neo-Hookean bar compressed to **50% axial
  strain** (`λ₁ = 0.50`) with traction-free lateral faces, plus random-perturbation
  zero-energy-mode stability, superposed rigid-rotation objectivity, and a
  small-strain bar comparison against `peri_state` (**PASS**, 7/7 checks). At
  `δ = 1.8 mm` (`m = 3`) it recovers `λ₂ = 1.2154` vs `1.2108`, interior Cauchy
  stress `σ₁₁` to `1.58%` (23.2% clear of linear elasticity), collar PK1 stress
  `P₁₁` to `1.92%`, and displacement `L₂` error `1.57%`, with `δ`-convergence
  rates `1.00` (`L₂`) / `1.20` (`P₁₁`) and `m`-convergence profile self-rate
  `3.01`. Under a seeded random perturbation, `g = 0` grows `27.4×` (`u_rms`) /
  `25.0×` (`z_rms`) while `g = 0.1` stays bounded at `1.36×` max (`1.04×` final);
  superposed 53° rigid rotation at 50% compression + non-affine perturbation is
  objective to `≤ 1.03e-14` (`F, P, σ, W, force`), and small-strain `ν` agrees
  with `peri_state` to `0.0021`. See
  [`uniaxial_50pct_convergence.png`](pd_corr_uniaxial_compression/plots/uniaxial_50pct_convergence.png)
  and [`random_zem_stabilisation.png`](pd_corr_uniaxial_compression/plots/random_zem_stabilisation.png).
- [bench_peri_thermal_thermomech](bench_peri_thermal_thermomech/) validates
  `peri_thermal` heat conduction and thermo-mechanical coupling across 19 gates
  (**FAIL**, 14/19 on `x86_64-linux`; the five failures are fixed-temperature cases
  that passed before commit 29cb4e8 changed the collar correction): 1-D transient
  slab with `FixedLayer` Dirichlet BCs (`L2 = 2.66%` at `δ/L = 0.025`, `δ`-rate
  `0.989`, early-time `erfc` `3.21%`) and `FluxLayer` Neumann BCs (`L2 = 1.21%`,
  `δ`-rate `1.398`, early-time `erfc` `2.28%`, flux-energy balance `1.71e-14`),
  `m`-convergence and axis-wise surface-correction comparison, 1-D steady
  linear `k(T)` vs Kirchhoff transform (`1.43%`), 2-D transient square plate vs
  analytic eigenmode (`nx = 16, 32, 64`, `δ`-rate `0.980`), 3-D thermoelastic
  free expansion (state-based `ν = 0.3` and bond-based `ν = 0.25`, `≤ 5.1e-11`)
  and prescribed shrinkage via `EigenstrainHook` (`4.04e-11`), 3-D constrained
  hydrostatic stress across `ν ∈ {0.0, 0.25, 0.3, 0.35}` (`≤ 4.39e-5`) and
  constrained eigenstrain tension (`1.69e-5`), 1-D axially constrained bar
  (`σ_xx` `3.24%`, `ε_lat` `1.19%`), and 2000-step insulated 3-D energy
  conservation with linear `k(T)` and surface correction (`2.14e-15`). See
  [`slab_1d_fixed_and_flux.png`](bench_peri_thermal_thermomech/plots/slab_1d_fixed_and_flux.png),
  [`convergence_delta_m.png`](bench_peri_thermal_thermomech/plots/convergence_delta_m.png),
  and [`thermomech_validation.png`](bench_peri_thermal_thermomech/plots/thermomech_validation.png).
- [pd_anisotropic_response](pd_anisotropic_response/) validates 5-constant
  transversely isotropic correspondence elasticity (`peri_corr`) and per-point
  spatially varying direction fields (`PeriCorrAtom::direction`,
  `PeriAnisoAtom::direction`) alongside dynamic elastic plane-wave speeds
  (**PASS**, 18/18 checks). It recovers a non-Cauchy 5-constant TI tensor to
  `1.51e-6` relative Frobenius error (while honestly documenting the bond-based
  Cauchy-relation achievable set and `E_a/E_t ≤ 4.5` smooth-law bound), matches
  Bond-rotated stiffness across 5 orientations (`1.51e-6`), verifies local
  stress/energy and `1.11e-15` momentum conservation under a smoothly rotating
  `d(x)` field, and matches classical Christoffel wave speeds along, across,
  and at 45° to the symmetry axis (`0.07%–1.57%` for `peri_corr`; `0.27%–0.44%`
  vs discrete lattice for `peri_aniso`). See
  [`wave_speeds.png`](pd_anisotropic_response/plots/wave_speeds.png) and
  [`spatially_varying_field.png`](pd_anisotropic_response/plots/spatially_varying_field.png).
- [pd_terzaghi_consolidation](pd_terzaghi_consolidation/) validates two-way
  coupled 1-D Terzaghi consolidation (`peri_state` + `peri_poro`, `ν = 0.20`,
  `S_uni = 5 S_ε`, so coupled consolidation is `5×` slower than rigid-skeleton
  diffusion) against the closed-form Terzaghi Fourier series in
  [`reference.py`](pd_terzaghi_consolidation/reference.py), with four-rung
  `δ`-convergence (`m = 3` fixed) and four-rung `m`-convergence (`δ = 0.125 m`
  fixed) ladders (**PASS**, 5/5 checks on `mini-1`/`mini-2`, `arm64-darwin`).
  At `δ/H = 0.0625`, `m = 3`, it matches the initial undrained pore pressure
  `p₀` to `0.17%`, undrained settlement `s₀` to `1.02%`, excess pore-pressure
  profiles across `T_v ∈ [0.05, 1.0]` to `2.48%` `L₂` (`4.32%` `L∞`), and
  degree of consolidation `U_p` / `U_s` to `1.27%` / `2.58%`, with monotone
  `δ`-convergence (`L₂` slope `1.050`, `L∞` slope `0.971`) and monotone
  `m`-self-convergence (`slope = 2.731`, finite-`δ` plateau ratio `0.988`),
  while verifying `PorePressureField` and `FluidFluxField` coupling resources.
  See [`terzaghi_convergence.png`](pd_terzaghi_consolidation/plots/terzaghi_convergence.png).
- [pd_poroelastic_mandel](pd_poroelastic_mandel/) validates coupled 2-D
  plane-strain Mandel consolidation (`peri_state` + `peri_poro`, `ν = 0.0`,
  `ν_u = 0.4348`, `B = 0.9091`) against the closed-form Mandel /
  Cheng–Detournay / Abousleiman series in
  [`reference.py`](pd_poroelastic_mandel/reference.py) across a three-rung
  `δ`-refinement ladder (`m = 3`, `δ/a ∈ {0.1875, 0.125, 0.09375}`) (**PASS**,
  4/4 checks on `mini-1`/`mini-2`, `arm64-darwin`). It reproduces the
  non-monotonic **Mandel–Cryer** center pore-pressure overshoot (`peak p(0)/p₀
  = 1.1223` at `τ = 0.0814` vs analytic `1.1292` at `τ = 0.0780`, `0.61%`
  error), matches spatial pressure profiles to `3.76%` `L₂` and rigid-platen
  settlement `u_z(b, τ)` to `2.48%` `L₂`, and converges monotonically in `δ`
  (`p` slope `1.002`). See
  [`mandel_validation.png`](pd_poroelastic_mandel/plots/mandel_validation.png).
- [pd_terzaghi_undrained](pd_terzaghi_undrained/) validates `peri_poro`'s
  fixed-stress implicit backward-Euler (`FixedStressImplicit` /
  `fixed_stress_implicit_iteration`) and undrained-split (`UndrainedExplicit`)
  coupling schemes on 1-D Terzaghi consolidation in the incompressible-fluid
  limit (`S_ε = 0`, `β = ∞`) and across the explicit drained-split stability
  ceiling (`β = 1`) against [`pd_terzaghi_consolidation/reference.py`](pd_terzaghi_consolidation/reference.py)
  without relaxing pass bands (**PASS**, 22/22 on `Elizabeths-Mac-Mini-2`,
  `Darwin/arm64`). At `S_ε = 0` (`m = 3`, `discrete` mobility normalization),
  single-drained matches to `2.24%` (`0.94%` late) `p/p₀` `L₂`, `1.34%` `U_p`,
  `1.58%` (`1.06%` final) settlement, and `1.0e-6` equilibrium residual;
  double-drained matches to `2.50%` (`1.27%` late) `L₂`, `5.44e-11` midplane
  symmetry, and `0.250000` `H_d²` scaling; the `β ∈ {0.5, 2, 10, 100, ∞}` sweep
  stays within `0.98–1.17%` `L₂` (while `DrainedExplicit` diverges at `β = 2`
  and `UndrainedExplicit` stays stable at `1.02%` `L₂`), and `δ`-convergence at
  `S_ε = 0` decreases monotonically (`1.74% → 1.26% → 0.98%` `L₂`,
  `1.90% → 1.56% → 1.32%` settlement). See
  [`terzaghi_undrained_validation.svg`](pd_terzaghi_undrained/plots/terzaghi_undrained_validation.svg).
- [pd_thermal_expansion](pd_thermal_expansion/) validates isotropic linear
  thermo-mechanical coupling (`peri_thermal::coupling` wired via
  `peri_thermal::thermo_mech`, `BondThermoMechDefaultPlugins`, and
  `ThermoMechDefaultPlugins`) across both bond-based and ordinary state-based
  (LPS) force paths against [`reference.py`](pd_thermal_expansion/reference.py)
  (**PASS**, 52/52 checks on `mini-1`, `arm64-apple-darwin`): free 3D block
  (`≤ 1.77e-12` displacement, `≤ 2.23e-13` stress), clamped bar sweeping
  `ν ∈ {0.10, 0.25, 0.30}` (`1.42%–1.77%` state interior stress, `0.04%` bond
  vs discrete, `≤ 2.87%` lateral strain), fixed-free bar under a linear
  temperature gradient (`≤ 1.03e-3` displacement, `≤ 4.06e-4` mid-span stress),
  and fully constrained 3D block (`ν ∈ {0.00, 0.25, 0.30, 0.35}`, `≤ 1.10e-13`
  state stress including `ν = 0` reduction to 1D bar stress).
- [pd_corr_orthotropic](pd_corr_orthotropic/) validates general 9-constant
  orthotropic correspondence elasticity (`peri_corr::Orthotropic`, built-in
  `law = "orthotropic"` in `PeriCorrPlugin`'s `ConstitutiveLawRegistry`) using
  a per-point orthonormal frame `(PeriCorrAtom::direction, direction2)`
  (**PASS**, 8/8 checks on `mini-1`, `arm64` / `Darwin`). In 3-D homogeneous
  patch tests across 6 orientations (aligned, `15°–60°` off-axis, and general
  3-D oblique), it matches the independent Bond transformation to `1.504e-6`
  relative Frobenius error (`F` exact to `9.021e-16`, deep-interior force
  residual `8.693e-12 N`), recovers all 9 engineering constants to `1.688e-6`
  while violating all three central-force Cauchy relations (`15.3%`, `4.3%`,
  `35.2%`), verifies a spatially varying `(d₁(x), d₂(x))` frame field to
  `3.250e-9` PK1 / `1.051e-16` momentum balance, and satisfies finite-strain
  3-D objectivity and frame equivariance to `≤ 6.84e-13`. On a free-standing
  3-D bar in off-axis uniaxial tension (`θ ∈ {0°, 30°, 45°, 60°, 90°}`), it
  recovers `E_x(θ)` to `≤ 0.25%` interior, both distinct lateral Poisson's
  ratios `ν_xy(θ)` / `ν_xz(θ)` to `≤ 0.0026`, and extension-shear coupling
  `η_{xy,x}(θ)` to `≤ 0.0009` (`|η(30°)| = 1.002`), with monotone
  `δ`-convergence at `θ = 30°` (`m = 3`: `L₂` `3.61% → 2.29% → 1.21%`, rate
  `1.55`; collar `E_x` `3.62% → 2.18% → 1.73%`, rate `1.08`) and monotone
  `m`-self-convergence (`δ = 2.4 mm`, `m = 2, 3, 4`: `u_y(x)` self-diff
  `7.526e-3 → 2.421e-3`, rate `2.80`). See
  [`orthotropic_validation.png`](pd_corr_orthotropic/plots/orthotropic_validation.png).
- [st_plate_fracture](st_plate_fracture/) validates ordinary state-based (LPS)
  critical-stretch bond breakage, weighted-volume/damage bookkeeping, and
  thermal-stretch-aware `mechanical_stretch = stretch - thermal_stretch`
  fracture on a pre-notched 3-D plane-strain plate across 7 gates (**PASS**,
  7/7 on `Elizabeths-Mac-Mini` / `Elizabeths-Mac-Mini-2`, `arm64-darwin`):
  3-D LPS Griffith energy `G₀ = (9/5) K δ s₀²` at `ν = 0.22` (`+1.65% → +0.97%
  → +0.44%` across `m = 2, 3, 4`) and `ν = 0.30` (`+0.97%`), straight mode-I
  crack propagation (`100.0%` on symmetry plane, `v = 2000 m/s < c_R = 3172 m/s`),
  emergent Griffith threshold (`ε = 1.5e-4` dormant vs `4.2e-4` propagating),
  `δ`-convergence (`m = 3`, `δ = 4.5, 3.0, 2.25 mm`: `v = 2143 → 2000 → 2014 m/s`,
  `0.7%` finest-pair diff; damage band width `1.50 → 1.00 → 0.75 mm`),
  `m`-convergence (`δ = 3.0 mm`, `m = 2, 3, 4`: `v = 1806 → 2000 → 2014 m/s`,
  `0.7%` `m = 3→4` diff), and thermal-stretch-aware fracture (free expansion at
  `+2 s₀` gives `max_damage = 0.0000`, constrained cooling at `−0.5 s₀` stays
  dormant, constrained cooling at `−1.5 s₀` reaches `max_damage = 1.0000`). See
  [`fracture_convergence.png`](st_plate_fracture/plots/fracture_convergence.png).
- [pd_thermal_shock_fracture](pd_thermal_shock_fracture/) validates coupled
  transient thermal-shock fracture (`PeriThermalPlugin` + `PeriThermoMechPlugin`
  + `PeriStatePlugin` via `ThermoMechDefaultPlugins`) on a quenched
  edge-cracked 3-D plane-strain slab (`ν = 0.22`, `a₀ = 12 mm`, `W = H = 36 mm`)
  against the Carslaw–Jaeger transient temperature, exact thermoelastic stress,
  and periodic-strip Bueckner weight-function Mode-I `K_I(a₀, t)` / crack-onset
  reference in [`reference.py`](pd_thermal_shock_fracture/reference.py) across
  6 gates (**PASS**, 6/6 on `x86_64-linux`): uncracked thermoelastic field at `t = 10 µs` (`T` L2 `0.73%`,
  virial `σ_yy` L2 `3.60%`), threshold bracket (`ΔT = 20 K < ΔT_c = 28.82 K`
  dormant vs `62 K` propagating `+4.50 mm` with `100.0%` on-plane and
  `max_damage_far = 0.0000`), analytical onset & severity scaling (`62 K`:
  `24.88 µs` vs `25.02 µs`, `−0.55%`; `72 K`: `21.68 µs` vs `18.51 µs`,
  `+17.11%`, strictly earlier), `δ`-convergence (`m = 3`, `δ = 4.5, 3.0, 2.25 mm`:
  `T` L2 `1.20% → 0.71% → 0.53%`; onset `25.80 → 24.88 → 24.45 µs`, `1.73%`
  finest-pair diff; damage band width `1.50 → 1.00 → 0.75 mm`), and
  `m`-convergence (`δ = 3.0 mm`, `m = 2, 3, 4`: `G₀` error `+1.67% → +0.99% →
  +0.46%`; onset `34.86 → 24.88 → 25.08 µs`, `0.80%` `m = 3→4` diff). See
  [`thermal_shock_convergence.png`](pd_thermal_shock_fracture/plots/thermal_shock_convergence.png).
- [pd_ceramic_water_quench](pd_ceramic_water_quench/) tests coupled
  convective cooling (`ConvectiveLayer` Robin BC in `soil_peri_thermal`,
  horizon-scaled `depth = δ/3` with cell-overlap weighting) and spontaneous
  thermal-shock crack-network formation in a dense `Al2O3` half-slab
  (`H = 4.9 mm`, `L_x = 24.5 mm`, `Bi = 7.9032`). It is compared
  **quantitatively** with the water-quench experiments of Shao et al. (2011)
  *JACS*, Table I, and Jiang et al. (2012) *Acta Mater.*, whose numbers are
  taken as tabulated by its co-authors in Li, Song & Jiang, ICF13 2013. Result:
  **7 / 10 gates PASS; gate 7 (`σ_xx` `δ`-condition and `m`-condition), gate 9
  (depth) and gate 10 (spacing) FAIL** (13 cases, all completed at matched physical time, rerun on
  `Elizabeths-Mac-Mini-2`, `arm64-darwin`; every CSV reproduced the previous
  record byte for byte).
  - **Griffith energy:** within `+0.74…+1.28%` of `G_c = 42.47 J/m²`.
  - **Thermal stability:** `dt / dt_th_max ≤ 0.034`.
  - **Uncracked Carslaw–Jaeger §3.10 Robin field:** `T` L2 `1.71%`; interior
    (`dx ≤ y ≤ H − dx`) `σ_xx` L2 `2.38%`.
  - **Threshold bracket, trend, coarsening:** `subcrit_40k` stays intact.
    Cracks arrest at `a_max = 2.82–3.55 mm < H`, and coarsening is `1.29–1.67×`.
  - **Fracture `δ`- and `m`-refinement at matched `t = 20 µs`:** `a_max` within
    `2.1%` and `7.6%` respectively.
  - **Gate 7 FAIL, uncracked field under refinement:**
    - `δ`-refinement of `T` passes: `1.71 → 1.27 → 0.96%`.
    - `δ`-refinement of `σ_xx` fails on the pre-registered `1·dx` interior:
      `2.38 → 2.49 → 2.43%`, flat. The virial stress within one horizon of a
      face comes from a truncated family, and its error grows as `δ` shrinks.
      An ungated diagnostic over `δ ≤ y ≤ H − δ` falls `1.23 → 1.00 → 0.82%`.
      It was chosen after the results were seen, so it does not pass the gate.
    - The `m = 3 → 4` `T` step at fixed `δ` still rises, `1.91 → 2.33%`. The
      excess lies outside the convective layer, so the new layer alone did not
      fix it.
  - **Gate 9 FAIL, depth vs experiment:** `a_max` is within `8–11%` of Jiang's
    longest crack at `380–580 K`, and the long-crack depth is within `2 s.d.`
    of Shao's. At `280 K` the model is `22%` too shallow.
  - **Gate 10 FAIL, spacing vs experiment:** surface spacing is `2.1–4.4×`
    Jiang's measured `0.60–1.60 mm`. This is likely resolution-limited, since
    the spacing is about `δ`.
  - **Bands:** none widened, and no gate metric changed after the runs.
  - **CI:** the sweep exits 1 (recorded FAILs) and takes about 3.3 h of
    single-core time, so it is a documented exclusion in `ci_validation.py`, not
    part of the green suite.
  - **Plots:** see
    [`ceramic_quench_crack_patterns.svg`](pd_ceramic_water_quench/plots/ceramic_quench_crack_patterns.svg)
    and [`ceramic_quench_scaling.svg`](pd_ceramic_water_quench/plots/ceramic_quench_scaling.svg).

## Demos

- [bb_bar_tension](bb_bar_tension/) is a minimal interactive demo of a 3-D
  bond-based peridynamic bar gripped at both ends and pulled in uniaxial
  tension (`BondBasedDefaultPlugins`, `SyncTimestepPlugin`), illustrating
  kinematic grip prescription in `PostForce` and damage/energy diagnostics.
