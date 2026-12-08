# Off-axis uniaxial tension of an anisotropic lamina

Boundary-value validation gate for direction-dependent bond-based peridynamics
(`AnisoBondBasedDefaultPlugins` / `soil_peri_aniso`) under off-axis uniaxial tension.
Where [`pd_anisotropic_lamina`](../pd_anisotropic_lamina/) imposes an affine
homogeneous deformation as a 6×6 stiffness patch test, this example solves a
**free-standing 3D lamina strip** ($32 \times 14 \times 14$ cubic lattice,
$\Delta x = 1\,\text{mm}$, $m = \delta/\Delta x = 4.015$) with **traction-free
lateral faces** across fiber orientations $\theta \in \{0^\circ, 15^\circ,
30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$ plus an isotropic control.

Only the axial displacement $u_x = \varepsilon (x - x_c)$ is prescribed in
nonlocal Dirichlet collars of thickness $\delta$ at each end; $u_y$ and $u_z$
remain completely unconstrained everywhere (including inside the collars).
Because the uniform uniaxial-stress field rotated by $\omega_z = +\gamma_{xy}/2$
satisfies $u_x = \varepsilon_{xx}(x - x_c)$ and $u_y = \varepsilon_{yy}(y - y_c)
+ \gamma_{xy}(x - x_c)$, `u_x`-only collars are kinematically compatible with
uniform off-axis shear without end-clamping artifacts. Equilibrium is reached by
quenched dynamics ("quickmin"), so the effective off-axis modulus $E_x(\theta)$,
lateral contraction $\nu_{xy}(\theta)$, and extension-shear coupling
$\eta_{xy,x}(\theta) = \gamma_{xy}/\varepsilon_{xx}$ are genuine **predictions
of the relaxed BVP**, not imposed boundary conditions.

| | |
|---|---|
| **Evidence tier** | Analytical boundary-value validation against classical anisotropic lamina elasticity, cross-checked against an independently coded plain-Python discrete cubic-lattice bond sum |
| **Independent reference** | [`examples/pd_anisotropic_lamina/reference.py`](../pd_anisotropic_lamina/reference.py) (`off_axis_modulus`, `lamina_transformed_stiffness`, `ti_stiffness_6x6`, `check_cauchy_relations`) and `independent_discrete_stiffness()` in [`verify.py`](verify.py) |
| **Primary citations** | S. A. Silling, *Reformulation of elasticity theory for discontinuities and long-range forces*, **J. Mech. Phys. Solids 48**(1) (2000) 175–209; R. M. Jones, *Mechanics of Composite Materials*, 2nd ed. (1999), Ch. 2 (citation: to verify) |
| **Parallelism** | Single-process only (`--no-default-features`); asserted in the example |

![Off-axis uniaxial tension validation](plots/off_axis_tension.png)

*Left: interior virial off-axis modulus $E_x(\theta)$ (red circles) and
surface-corrected collar-reaction modulus (`surface_correction = "energy"`,
green upward triangles) vs the independent discrete lattice sum with
`partial_volume = "linear"` (blue squares), classical `reference.py` rotation
curve anchored to the discrete $0^\circ$ constants (solid black, shaded $\pm 6\%$
gate), continuum curve (dashed), and uncorrected collar-reaction modulus
(`surface_correction = "none"`, gray downward triangles, showing the 11.8–14.4%
bond-based surface-softening deficit on the $14\times 14$ cross-section).
Center: unconstrained lateral contraction $\nu_{xy}(\theta)$ and extension-shear
coupling $\eta_{xy,x}(\theta)$ predicted by the relaxed strip against classical
anisotropic elasticity. Right: bond-based Cauchy-relation limitation — matching
$E_1, E_2$ locks $G_{12}$ and $\nu_{12}$ under the Cauchy relations, producing a
309.1% discrepancy at $45^\circ$ relative to an independent lower-shear lamina.*

## Checks, pass bands, and measured results

Measured on `mini-1` (`Elizabeths-Mac-Mini`, `arm64-darwin`) via `verify.py`
(`smooth` law with $c_\parallel = 4\times 10^{20}$, $c_\perp = 1\times 10^{20}$
$\text{N/m}^6$, $m = 4.015$, `partial_volume = "linear"`,
`surface_correction = "energy"`, $\varepsilon = 10^{-4}$, 6000 quickmin steps at
$\Delta t = 2.5\times 10^{-7}\,\text{s}$):

| check | band | measured | status |
|---|---|---|---|
| A — `reference.py` selftest | 7/7 checks pass | 7/7 passed | PASS |
| A — quenched-dynamics relaxation (`resid_rel`) | ≤ 1.0e-2 | `4.999e-05` | PASS |
| A — collar reaction balance `\|R_L + R_R\| / \|R_L\|` | ≤ 2.0e-2 | `1.677e-07` | PASS |
| A — interior uniaxial-stress purity `max(\|σ_lat\|)/\|σ_xx\|` | ≤ 3.0e-2 | `4.939e-03` | PASS |
| B — `E_x(θ)` vs independent discrete lattice sum (7 angles) | ≤ 3.0e-2 rel | `1.361e-02` | PASS |
| B — `E_x(θ)` vs `reference.off_axis_modulus` (discrete 0° ref) | ≤ 6.0e-2 rel | `1.361e-02` (peak at 90°) | PASS |
| B — normalized `E_x(θ)/E_x(0)` vs continuum `off_axis_modulus` | ≤ 6.0e-2 rel | `4.191e-03` | PASS |
| B — monotone decrease `E_x(0°) > ... > E_x(90°)` | strict monotone | `21.46 → 10.00 GPa` | PASS |
| B — surface-corrected collar modulus `\|E_x_collar - E_x_int\| / E_x_int` (7 angles) | ≤ 5.0e-2 rel | `4.558e-02` (`+3.6%..+4.6%`, peak at 45°) | PASS |
| B — collar deficit strictly reduced vs `surface_correction = "none"` (7 angles) | all 7 angles | raw `11.8%..14.4%` → corr `3.6%..4.6%` | PASS |
| C — cardinal extension-shear coupling `\|η_{xy,x}\|(0°, 90°)` | ≤ 2.0e-2 | `5.292e-12` | PASS |
| C — `η_{xy,x}(θ)` vs independent discrete lattice (7 angles) | ≤ 3.0e-2 abs | `9.478e-04` | PASS |
| C — `η_{xy,x}(θ)` vs classical `Sbar_16 / Sbar_11` (7 angles) | ≤ 5.0e-2 abs | `8.052e-04` | PASS |
| D — `ν_{xy}(θ)` vs independent discrete lattice (7 angles) | ≤ 3.0e-2 abs | `4.003e-03` | PASS |
| D — `ν_{xy}(θ)` vs classical `-Sbar_12 / Sbar_11` (7 angles) | ≤ 4.0e-2 abs | `4.447e-03` | PASS |
| D — isotropic control (`ν = 0.25`, `η = 0`) | `\|Δν\| ≤ 2e-2`, `\|η\| ≤ 1e-2` | `ν = 0.2482`, `\|η\| = 2.32e-12` (collar err `4.05%`) | PASS |
| E — `soil_peri_aniso` continuum Cauchy relations | ≤ 1e-12 rel | `0.000e+00` (satisfied) | PASS |
| E — non-Cauchy engineering lamina check | violated (`False`) | `4.402e-03` (`satisfied=False`) | PASS |

## Bond-based Cauchy-relation limitation (honest report)

Central-force bond-based peridynamics (`soil_peri_aniso`) inherently enforces full
index symmetry $C_{ijkl} = C_{ikjl}$, which imposes the three **Cauchy
relations** in 3D Voigt notation:

$$C_{12} = C_{66}, \qquad C_{13} = C_{55}, \qquad C_{23} = C_{44}.$$

This has two concrete consequences quantified by `verify.py` against
[`reference.py`](../pd_anisotropic_lamina/reference.py):

1. **Restricted anisotropy & shear-modulus locking.** For the 2-parameter smooth
   law $c(\boldsymbol{\xi}, \mathbf{d}) = c_\parallel \cos^2\phi + c_\perp
   \sin^2\phi$ with $c_\parallel, c_\perp > 0$, even in the extreme limit
   $c_\perp \to 0$ the continuum anisotropy ratio is bounded above by
   $E_a / E_p \le 4.500$. A standard high-anisotropy engineering composite
   lamina ($E_1 = 140\,\text{GPa}$, $E_2 = 10\,\text{GPa}$, $\nu_{12} = 0.3$,
   $G_{12} = 5\,\text{GPa}$, $E_1/E_2 = 14$, from `reference.py`) violates the
   Cauchy relations (`max_rel_residual = 4.402e-03`, $C_{12} - C_{66} =
   -0.416\,\text{GPa}$, $C_{13} - C_{55} = -0.634\,\text{GPa}$) and lies
   outside the bond-based smooth-law space.
2. **Off-axis $45^\circ$ shear discrepancy.** Even at a moderate ratio
   $E_1/E_2 = 2.155$ that the smooth law *can* match ($E_1 = 20.68\,\text{GPa}$,
   $E_2 = 9.60\,\text{GPa}$), the Cauchy relations lock $G_{12} = 6.22\,\text{GPa}$
   and $\nu_{12} = 0.400$. If the target physical lamina has an independent
   lower shear modulus ($G_{12} = 1.00\,\text{GPa}$, $\nu_{12} = 0.30$,
   `cauchy_max_rel_residual = 0.111`), the Cauchy-locked bond-based law
   overpredicts $E_x(45^\circ)$ by **309.1%** ($14.56\,\text{GPa}$ vs
   $3.56\,\text{GPa}$). Representing arbitrary orthotropic/transversely
   isotropic engineering constants independently requires a state-based or
   correspondence peridynamic formulation rather than central-force bond-based
   micromoduli.

## Where this test is weak

- **Residual boundary-layer over-stiffening at $\delta / H = 0.287$.** Enabling
  `partial_volume = "linear"` and axis-wise `surface_correction = "energy"`
  eliminates the 11.8%–14.4% raw surface-softening deficit on the
  $14\Delta x \times 14\Delta x$ cross-section ($\delta = 4.015\Delta x$),
  recovering the collar-reaction modulus to within $+3.6\%$–$+4.6\%$ of the
  interior virial modulus $E_x^{\text{int}}(\theta)$ (gate $\le 5\%$). Because
  the 3-axis energy probe corrects the three coordinate axes independently and
  the horizon spans a large fraction of the cross-section ($\delta / H = 0.287$),
  a modest $+3.6\%$–$+4.6\%$ collar over-stiffening and a $0.8\%$–$1.4\%$
  coupling into the outermost interior virial layer remain.
- **Discrete cubic-lattice quadrature at $m = 4.015$.** With
  `partial_volume = "linear"`, the bulk Gauss-sphere offset relative to the
  continuum integral drops from ~9.8% to ~2.9% and the peak off-axis
  discrepancy against `reference.off_axis_modulus` drops from 3.22% to 1.36%,
  but a fixed-$m$ single-resolution strip does not test $\delta$- or
  $m$-convergence.
- **Linear-elastic small-strain regime only.** Applied strain is $\varepsilon =
  10^{-4}$ with no bond breakage; fracture under off-axis tension is not tested.
- **Single-process only.** This driver asserts single-rank execution
  (`--no-default-features`). Multi-rank MPI invariance for `soil_peri_aniso` is
  covered separately by [`pd_aniso_mpi_invariance`](../pd_aniso_mpi_invariance/).

## Running it

```bash
python3 examples/pd_anisotropic_off_axis/verify.py
python3 examples/pd_anisotropic_off_axis/verify.py --plot-only
```

Exit code 0 = all checks passed. Measured outputs are written to
`out/off_axis_report.json` and the figure to `plots/off_axis_tension.png`.
