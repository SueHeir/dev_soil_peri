# Plane-strain Mandel problem (nonlocal peridynamic poroelasticity)

Coupled hydro-mechanical consolidation of a saturated rectangular poroelastic
specimen (`-a <= x <= a`, `-b <= z <= b`) compressed between rigid,
frictionless, impermeable plates under a constant total compressive load `2F`
per unit out-of-plane (`y`) length, with traction-free, drained lateral faces
`p(+/-a, t) = 0`.

This example validates `peri_state` (ordinary state-based linear peridynamic
solid at drained Poisson's ratio `nu = 0.2 != 1/4`) coupled to `peri_poro`
(nonlocal Darcy pore-pressure diffusion, Biot effective-stress force state, and
Biot dilatation-rate pressure coupling) against the closed-form analytic series
solution, including the hallmark non-monotonic **Mandel-Cryer effect**: as pore
fluid drains near `x = +/-a`, the drained edges soften and transfer vertical
load onto the still-undrained core, driving the centre pore pressure `p(0, t)`
strictly above its initial undrained value `p_0` before it eventually decays to
zero.

| | |
|---|---|
| **Evidence tier** | Convergence study against an independent closed-form analytic series solution |
| **Independent reference** | [`reference.py`](reference.py) — standalone standard-library implementation of Mandel's 2-D plane-strain series solution for `p(x, t)` and `u_z(b, t)` |
| **Primary citations** | J. Mandel, *Consolidation des sols (etude mathematique)*, **Geotechnique 3(7)** (1953) 287–299; A. H.-D. Cheng & E. Detournay, *Int. J. Numer. Anal. Methods Geomech.* **12(5)** (1988) 551–572; Y. Abousleiman, A. H.-D. Cheng, L. Cui, E. Detournay & J.-C. Roegiers, *Mandel's problem revisited*, **Geotechnique 46(2)** (1996) 187–195; M. A. Biot, *J. Appl. Phys.* **12(2)** (1941) 155–164 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`); asserted in `main.rs` |

## Problem setup and Biot parameter mapping

Physical parameters match [`reference.py`](reference.py)'s defaults:
`G = 1.0e9 Pa`, `nu = 0.2`, `nu_u = 0.4`, `B = 0.8`, `c = 1.0 m^2/s`,
`a = 1.0 m`, `F = 1.0e6 N/m` (total load `2F = 2.0e6 N/m`).

From linear Biot poroelasticity, the corresponding `peri_state` + `peri_poro`
inputs are uniquely determined (with fluid viscosity `mu = 1.0e-3 Pa*s`):

```text
E          = 2 G (1 + nu)                                            = 2.4e9 Pa
biot_alpha = 3 (nu_u - nu) / (B (1 - 2*nu) (1 + nu_u))              = 25/28 = 0.892857...
storage    = biot_alpha^2 (1 - 2*nu) (1 - 2*nu_u) / (2 G (nu_u - nu)) = 2.39158e-10 1/Pa
k0         = c * mu * (storage + biot_alpha^2 / (lambda + 2*G))      = 5.38106e-13 m^2
```

Analytic reference benchmarks:
- Initial undrained pore pressure: `p_0 = F B (1 + nu_u) / (3 a) = 3.73333e5 Pa`
- Peak Mandel-Cryer centre pressure: `p_peak / p_0 = 1.0651` at `tau = c t / a^2 ~= 0.061`
- Initial undrained vertical strain: `u_z(b, 0+) / b = -F (1 - nu_u) / (2 G a) = -3.0e-4`
- Final drained vertical strain: `u_z(b, inf) / b = -F (1 - nu) / (2 G a) = -4.0e-4`

### Plane-strain and rigid-plate boundary realization

A 3-D `peri_state` + `peri_poro` lattice is used so the 3-D LPS constitutive
model and 3-D Darcy kernel are exercised unmodified:
- **Plane strain (`u_y = 0`, `d/dy = 0`)**: `m` periodic `y`-collar layers on
  each side of the midplane `y = 0` mirror the midplane's displacements,
  dilatation, weighted volume, pore pressure, and mobility.
- **Rigid, frictionless, impermeable plates (`z = +/-b`)**: `m` mirror-image
  `z`-collar layers above `+b` and below `-b` enforce even reflection of `u_x`,
  `theta`, and `p` and affine reflection `u_z(z_mirror) = +/-2 U(t) - u_z(z)`
  for the plate displacement `U(t)`. The plate evolves under the total vertical
  reaction force across `z = +/-b` balanced against the applied compressive
  load `2F`.
- **Two-phase execution from zero initial state**: the load ramps smoothly to
  `2F` with all boundaries closed (undrained phase), so the coupled Biot solver
  itself establishes `p_0` and `u_z(b, 0+)`. At `step = undrained_steps`, the
  drained boundary condition `p = 0` is activated on the outermost `x`-layers
  at `x = +/-a` and consolidation runs to `tau = 0.50`.

## Checks and pass bands

Every pass band is stated a priori in [`verify.py`](verify.py)'s docstring
before running the ladder.

| check | band | what is gated |
|---|---|---|
| A — reference self-test | 6/6 PASS | `reference.py selftest` passes before any simulation is graded |
| B — undrained response (`nx=41, m=3`) | `p_center <= 5%`, `p_mean <= 3%`, `u_z <= 5%`, force balance `<= 0.1%` | coupled solver establishes the analytic undrained state from zero initial conditions |
| C — Mandel-Cryer overshoot | `p_peak > p(0+)` and `p_peak > p_0` on all rungs; amplitude `<= 3%` of `p_0`, `tau_peak in [0.04, 0.09]` at finest rung | non-monotonic centre pressure rise above initial undrained pressure |
| D — consolidation history (`tau in [0.01, 0.50]`) | `L2(p(0,tau)/p_0) <= 3%`, `L2(u_z/u_z_drained) <= 4%`, `p(0,0.5)/p_0 < 0.60` | full transient consolidation trajectory of centre pressure and rigid-plate settlement |
| E — spatial profiles `p(x, tau)` | symmetry `<= 1e-10`, drained BC `<= 1e-12`, `L2 <= 4%` at `tau = 0.06, 0.10, 0.20, 0.50` | spatial profile accuracy, exact symmetry, and drained boundary condition |
| F — `delta`-convergence (`m = 3`) | monotone decrease in `L2(p)` vs `c_disc` and `L2(u_z)` vs classical `c` across `nx = 21, 31, 41` | convergence of the nonlocal boundary layer as `delta/a -> 0` at fixed `m = 3` |

## Measured results

Measured on `mini-2` (`aarch64-apple-darwin`, total wall time 182 s for all three
rungs in parallel; `c_disc / c = 1.062200` at `m = 3` with linear partial volumes):

| rung (`nx`, `m`) | `delta / a` | undrained `p_c` err | undrained `u_z` err | `p_peak / p_0` | `tau_peak` | `L2(p)` (nom `c`) | `L2(p)` (`c_disc`) | `L2(u_z)` | wall [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(21, 3)` | `0.286` | `5.24%` | `5.67%` | `1.0404` | `0.0673` | `2.20%` | `1.55%` | `3.73%` | `83.8` |
| `(31, 3)` | `0.194` | `4.14%` | `4.31%` | `1.0414` | `0.0650` | `2.47%` | `1.53%` | `2.76%` | `126.9` |
| `(41, 3)` | `0.146` | `3.70%` | `3.60%` | `1.0421` | `0.0638` | `2.42%` | `1.12%` | `2.25%` | `175.1` |
| **Analytic** | `0` | `0` | `0` | `1.0651` | `0.0610` | `0` | `0` | `0` | — |

Finest-rung (`nx = 41, m = 3`) additional diagnostics:
- Undrained mean pressure error: `0.13%` (`<= 3%`), vertical force balance: `5.605e-6` (`<= 1e-3`).
- Late-time consolidation (`tau = 0.50`): `p(0, 0.50) / p_0 = 0.4803` (analytic `0.5036`), `u_z(b, 0.50) / u_z_drained = 0.8960`.
- Spatial profile L2 errors (`p(x, tau) / p_0`): `2.25%` (`tau = 0.06`), `1.97%` (`tau = 0.10`), `1.83%` (`tau = 0.20`), `1.58%` (`tau = 0.50`); symmetry `1.647e-11`; drained boundary `0.000e+00`.
- Observed `delta`-convergence rates: `0.48` for `L2(p)` against `c_disc`, `0.76` for `L2(u_z)` against classical `c`.

![Mandel-Cryer centre pore-pressure history and vertical plate settlement](plots/mandel_cryer_history.png)

![Spatial pore-pressure profiles and delta-convergence ladder](plots/mandel_profiles_and_convergence.png)

## Where this test is weak

- **Single-process only.** No multi-rank MPI result is claimed here; the
  mirror/collar synchronization uses local tag lookups.
- **Explicit mass scaling and viscous damping.** Quasi-static mechanical
  equilibrium is tracked inside SOIL's explicit velocity-Verlet loop using an
  artificial density `rho` and viscous damping `gamma`. Opening `p(+/-a) = 0`
  instantaneously at `tau = 0` launches a short acoustic transient lasting
  `~1` wave transit time (`tau < 0.01`), so consolidation history and the
  Mandel-Cryer peak are evaluated for `tau >= 0.01`.
- **No surface correction on free faces (`surface_correction = "none"`).**
  `peri_poro::poro_force_on_point` does not apply `peri_state`'s energy
  surface-correction multiplier to the Biot pore-pressure scalar state, so
  `surface_correction = "none"` is used for consistency between effective
  stress and pore pressure. The resulting `O(delta/a)` free-surface boundary
  layer at `x = +/-a` is visible in the convergence ladder.
- **3-D Darcy midpoint-quadrature error at fixed `m`.** Because `peri_poro`
  calibrates its constant-kernel micro-mobility from the continuous ball
  integral, a fixed `m = delta/dx = 3` carries a fixed `+6.22%` discrete
  diffusivity offset (`c_disc / c = 1.062200` with linear partial volumes),
  which produces an irreducible `~2.4%` L2 plateau in `p(0, tau)` against
  nominal `c`. Check D1 still gates the nominal-`c` error (`<= 3%`), while
  Check F1 verifies monotone `delta`-convergence against `c_disc`.
- **Single-cell drained boundary (`drained_layers = 1`).** Pinning `p = 0` on
  one cell layer at `x = +/-a` leaves a nonlocal Robin-like slip layer of
  width `O(delta)` where exterior Darcy bonds are absent.
- **Constant permeability only.** Strain-dependent permeability laws
  (`KozenyCarman`, `Exponential`) are outside linear Mandel theory.

## Running it

Single baseline run (`nx = 21, m = 3`):

```bash
cargo run --release --example pd_poroelastic_mandel --no-default-features \
  --features precision-double -- examples/pd_poroelastic_mandel/config.toml
```

Full 3-rung validation gate:

```bash
$BENCH_PYTHON examples/pd_poroelastic_mandel/verify.py
```

Exit code 0 = all checks passed. Measured numbers and raw logs are written to
`out/mandel_report.json` and `out/run_nx*.log`. Plots can be re-rendered from
existing logs with `uv run --with matplotlib python examples/pd_poroelastic_mandel/verify.py --plot-only`.
