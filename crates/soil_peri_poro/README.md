# `soil_peri_poro`

Nonlocal peridynamic porous-media flow (Darcy diffusion) and Biot effective-stress
poroelasticity for `dev_soil_peri`, coupled to the ordinary state-based linear
peridynamic solid (`soil_peri_state`).

## Governing equations

### Nonlocal Darcy pore-pressure diffusion

In the local continuum limit, Biot's single-phase fluid mass balance is

$$
S \frac{\partial p}{\partial t} = \nabla \cdot \left(\frac{k(\varepsilon_v)}{\mu} \nabla p\right) - \alpha \frac{\partial \theta}{\partial t},
$$

where $p$ is pore pressure [Pa], $S = 1/M > 0$ is specific storage at constant
strain [Pa$^{-1}$], $k(\varepsilon_v)$ is intrinsic permeability [m$^2$],
$\mu$ is fluid dynamic viscosity [Pa$\cdot$s], $\alpha$ is the Biot effective-stress
coefficient, and $\theta$ is volumetric dilatation.

In the constant-kernel bond-based nonlocal form over horizon family $\mathcal{H}_i$,
the flux divergence and specific discharge (Darcy fluid flux) are

$$
L(p)_i = \sum_{j \in \mathcal{H}_i} c_{ij} \frac{p_j - p_i}{|\boldsymbol{\xi}_{ij}|} w_j V_j,
\qquad
\mathbf{q}_i = -\frac{1}{2} \sum_{j \in \mathcal{H}_i} c_{ij} \frac{p_j - p_i}{|\boldsymbol{\xi}_{ij}|} \boldsymbol{\xi}_{ij} w_j V_j,
$$

with symmetric harmonic interfacial micro-mobility
$c_{ij} = 2 c_i c_j / (c_i + c_j)$ and per-point micro-mobility
$c_i = 2 d (k_i / \mu) / J$, where $J$ is either the discrete bulk family moment
(`mobility_normalization = "discrete"`, default) or the closed-form $d$-ball
integral $J_d(\delta) = \int_{B_d(\delta)} |\boldsymbol{\xi}|\,dV$ (`"analytic"`).

### Biot effective-stress coupling

Under the tension-positive Biot effective-stress relation
$\boldsymbol{\sigma} = \boldsymbol{\sigma}' - \alpha p \mathbf{I}$, pore
pressure contributes an isotropic scalar force state to the 3-D LPS assembly,
consistently matching `soil_peri_state` under all `SurfaceCorrection` modes:
`surface_correction = "energy"` scales each bond by the pair-averaged
dilatational factor $g_{\mathrm{dil}} = \frac{1}{2}(g_{\mathrm{dil},i} + g_{\mathrm{dil},j})$,
and `surface_correction = "directional"` weights each endpoint's influence
function by its directional bond weight
$\omega_k(\boldsymbol{\xi}) = \omega(|\boldsymbol{\xi}|)\,g_k(\mathbf{n})$
(with $g_k(\mathbf{n}) = \sum_a c_{k,a} n_a^2$):

$$
t_{p,k} = -g_{\mathrm{dil}} \frac{3 \alpha p_k}{m_k} \omega_k(\boldsymbol{\xi}) |\boldsymbol{\xi}|,
\qquad
\mathbf{f}_{ij} V_j = (t_{ij} + t_{ji}) \frac{\mathbf{y}_{ij}}{|\mathbf{y}_{ij}|} w_j V_j.
$$

In 2-D runs (`dim = 2` in every section) the factor 3 becomes 2 and the solid is in
plane strain. `plane = "stress"` is refused. The default fixed-stress stabilization
modulus is the 3-D bulk modulus `K`, not the larger in-plane `K + μ/3`, so 2-D runs are
stabilized more than necessary; set `stabilization_modulus` to change it. `dim = 1` works
with `PeriPoroDarcyOnlyPlugin`, which has no mechanics.

### Strain-dependent permeability

`PermeabilityLaw` evaluates per-point permeability from current dilatation $\theta$:

- `constant`: $k(\varepsilon_v) = k_0$
- `kozeny_carman`: $k(\varepsilon_v) = k_0 (\phi/\phi_0)^3 ((1-\phi_0)/(1-\phi))^2$ with $\phi = 1 - (1-\phi_0)/(1+\varepsilon_v)$
- `exponential`: $k(\varepsilon_v) = k_0 \exp(\beta \varepsilon_v)$

## Coupling-readable GRASS resources

`PeriPoroDataPlugin` registers and `PeriPoroPlugin` updates two GRASS resources
after setup and after every Darcy step in `PostForce` (reusing buffer capacity):

- [`PorePressureField`] — `tags`, `positions`, `volumes`, `pressure`, `pressure_rate`
- [`FluidFluxField`] — `tags`, `positions`, `volumes`, `flux` ($\mathbf{q}_i$), `flux_divergence` ($L(p)_i$)

External coupling plugins can declare `Res<PorePressureField>` and
`Res<FluidFluxField>` without accessing `AtomDataRegistry` or peridynamic internals.

## Resuming a checkpoint

A resumed run repeats an uninterrupted one bit for bit, except with
`fixed_stress_implicit`. Its solver sums over all points, and resuming can change
their order, so results agree to round-off only.

**Do not continue from a 3-D checkpoint of a run that was itself resumed with a
version older than `257e7ec`.** Resuming then reset the pressure (`storage = 0`) or took the mobility
from the broken body (after bonds had broken). The file does not show this, so it is
accepted. Restart such a run from step 0, or from a checkpoint written before its
first resume.

## Primary references

- M. A. Biot (1941), *General Theory of Three-Dimensional Consolidation*, J. Appl. Phys. 12(2), 155–164.
- P. C. Carman (1937), *Fluid flow through granular beds*, Trans. Inst. Chem. Eng. 15, 150–166.
- C. David, T.-F. Wong, W. Zhu & J. Zhang (1994), *Laboratory measurement of compaction-induced permeability change in porous rocks*, Pure Appl. Geophys. 143(1–3), 425–456, doi:10.1007/BF00874337.
- O. Coussy (2004), *Poromechanics*, Wiley.
- S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari (2007), *Peridynamic States and Constitutive Modeling*, J. Elasticity 88, 151–184, doi:10.1007/s10659-007-9125-1.
- R. B. Lehoucq & S. A. Silling (2008), *Force flux and the peridynamic stress tensor*, J. Mech. Phys. Solids 56(4), 1566–1577, doi:10.1016/j.jmps.2007.08.004.
- A. Katiyar, J. T. Foster, H. Ouchi & M. M. Sharma (2014), *A peridynamic formulation of pressure driven convective fluid transport in porous media*, J. Comput. Phys. 261, 209–229, doi:10.1016/j.jcp.2013.12.039.
- S. Oterkus, E. Madenci & A. Agwai (2014), *Peridynamic thermal diffusion*, J. Comput. Phys. 265, 71–96, doi:10.1016/j.jcp.2014.01.027.
- R. Jabakhanji & R. H. Mohtar (2015), *A peridynamic model of flow in porous media*, Adv. Water Resour. 78, 22–35, doi:10.1016/j.advwatres.2015.01.014.
- H. Ouchi, A. Katiyar, J. York, J. T. Foster & M. M. Sharma (2015), *A fully coupled porous flow and geomechanics model for fluid driven cracks: a peridynamics approach*, Comput. Mech. 55(3), 561–576, doi:10.1007/s00466-015-1123-8.
- S. Oterkus, E. Madenci & E. Oterkus (2017), *Fully coupled poroelastic peridynamic formulation for fluid-filled fractures*, Eng. Geol. 225, 19–28, doi:10.1016/j.enggeo.2017.02.001.

## Validation examples

- [`examples/pd_pressure_diffusion_1d`](../../examples/pd_pressure_diffusion_1d/README.md) — 1-D nonlocal Darcy diffusion vs `erf`, with `δ`- and `m`-convergence ladders.
- [`examples/pd_strain_permeability`](../../examples/pd_strain_permeability/README.md) — strain-dependent permeability (`KozenyCarman`, `Exponential`) vs 1-D implicit FD reference.
- [`examples/pd_terzaghi_consolidation`](../../examples/pd_terzaghi_consolidation/README.md) — 1-D coupled Terzaghi consolidation vs analytic Fourier series, with `δ`- and `m`-convergence ladders.
- [`examples/pd_poroelastic_mandel`](../../examples/pd_poroelastic_mandel/README.md) — 2-D plane-strain Mandel consolidation with non-monotonic Mandel–Cryer pore-pressure overshoot.
