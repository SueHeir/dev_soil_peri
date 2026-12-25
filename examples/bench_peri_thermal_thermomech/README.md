# Peridynamic heat conduction and thermo-mechanical validation (`bench_peri_thermal_thermomech`)

End-to-end validation suite for [`soil_peri_thermal`](../../crates/soil_peri_thermal/README.md)
(`PeriThermalPlugin`, `PeriThermoMechPlugin`, `PeriBondThermoMechPlugin`,
`ConductivityLaw`, `FixedLayer`, `FluxLayer`, and `EigenstrainHook`) wired onto
the GRASS → SOIL stack.

| | |
|---|---|
| **Evidence tier** | Analytical (closed-form Fourier series, complementary error function `erfc`, Kirchhoff transform, 2-D eigenmode, and Duhamel–Neumann linear thermoelasticity) + exact discrete conservation |
| **Primary citations** | F. Bobaru & M. Duangpanya, *Int. J. Heat Mass Transf.* **53**(19–20) (2010) 4047–4059 (doi:10.1016/j.ijheatmasstransfer.2010.05.024); F. Bobaru & M. Duangpanya, *J. Comput. Phys.* **231**(7) (2012) 2764–2785 (doi:10.1016/j.jcp.2011.12.017); S. Oterkus, E. Madenci & A. Agwai, *J. Comput. Phys.* **265** (2014) 71–96 (doi:10.1016/j.jcp.2014.01.027); S. Oterkus, E. Madenci & A. Agwai, *JMPS* **64** (2014) 1–23 (doi:10.1016/j.jmps.2013.10.011); H. S. Carslaw & J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed. (1959) |
| **Latest run** | `x86_64-linux`, release build, `--no-default-features --features precision-double` |
| **Overall status** | **FAIL (14 / 19 gates)** |

## Nonlocal boundary treatments and surface effect

- **Fixed surface temperature (`FixedLayer`)**: a fictitious volumetric collar of
  thickness `δ` placed *outside* the domain face holds `T = T_0`. Because the
  collar is constant rather than odd-reflected across the face, the effective
  isothermal plane shifts outward by `O(δ)` — producing the observed first-order
  `δ`-convergence rate (`0.989` in 1-D, `0.980` in 2-D).
- **Prescribed surface flux (`FluxLayer`)**: an interior volumetric layer of
  thickness `depth` adjacent to the face converts inward surface flux `q_s` into
  `q_vol = q_s / depth`. When `depth` spans an integer number of uniform planes,
  total injected power equals `q_s A` to machine precision (`1.71e-14` relative
  error).
- **Surface-effect correction (`surface_correction = true`)**: axis-wise
  quadratic-probe scaling (`correction_factors` + symmetric `bond_correction`)
  eliminates both bulk `O(1/m)` one-point quadrature error and free-surface
  horizon truncation while preserving exact pairwise antisymmetry and discrete
  energy conservation. At `δ/L = 0.1`, `m = 2`, enabling surface correction
  reduces 1-D fixed-temperature `L2` error only from `12.76%` to `12.63%` but
  flux-BC `L2` error from `13.70%` to `3.05%`.

## Gate ledger

Commit 29cb4e8 gave `FixedLayer` collar points the interior surface-correction factor.
That thickens the constant-temperature shift and moved five fixed-temperature gates
out of their bands. The bands are unchanged; earlier values are shown in the failing rows.

| Gate | Measured result | Pass band | Status |
|---|---|---|---|
| `slab_1d_fixed_fourier_fo005` | `nx=160, m=4` (`δ/L=0.025`): `rel_L2 = 2.66e-2` (was `1.61e-2`) | `< 2.0e-2` | **FAIL** |
| `slab_1d_fixed_delta_convergence` | `δ/L ∈ {0.1, 0.05, 0.025}`: `rate = 0.989` (`0.1049 → 0.0530 → 0.0266`) | `rate > 0.8` & monotonic | **PASS** |
| `slab_1d_fixed_fourier_fo02` | `nx=160, m=4`: `rel_L2 = 6.76e-2` (was `4.02e-2`) | `< 5.0e-2` | **FAIL** |
| `slab_1d_fixed_erfc_early` | `nx=160, m=4, Fo=0.005`: `rel_L2 = 3.21e-2` (was `2.01e-2`) | `< 3.0e-2` | **FAIL** |
| `slab_1d_fixed_m_convergence_and_surface_corr` | `uncorr=[0.1276, 0.0817, 0.0625, 0.0536]`, `corr=[0.1263, 0.1119, 0.1049, 0.0981]` | monotonic & `corr(m=2) < uncorr(m=2)` | **PASS** |
| `slab_1d_flux_fourier_fo01` | `nx=80, m=4`: `rel_L2 = 1.21e-2` | `< 2.0e-2` | **PASS** |
| `slab_1d_flux_delta_convergence` | `δ/L ∈ {0.1, 0.05, 0.025}`: `rate = 1.398` (`0.0312 → 0.0121 → 0.0045`) | `rate > 0.8` & monotonic | **PASS** |
| `slab_1d_flux_energy_balance` | `max |ΔE − q_s t| / (q_s t) = 1.71e-14` | `< 1.0e-11` | **PASS** |
| `slab_1d_flux_erfc_early` | `nx=160, m=4, Fo=0.01`: `rel_L2 = 2.28e-2` | `< 3.0e-2` | **PASS** |
| `slab_1d_flux_m_convergence` | `uncorr=[0.1370, 0.0973, 0.0823, 0.0800]`, `corr=[0.0305, 0.0285, 0.0312, 0.0380]` | monotonic uncorr & `corr(m=6) < uncorr(m=6)` | **PASS** |
| `slab_1d_kt_kirchhoff` | `nx=80, m=4, b=0.01`: `rel_L2 = 1.43e-2` (was `8.76e-3`) | `< 1.0e-2` | **FAIL** |
| `plate_2d_transient_analytic` | `nx=(16,32,64), m=3`: `L2=[0.2414, 0.1233, 0.0621]` (finest was `0.0495`), `rate = 0.980` | `< 5.5%` & `rate > 0.85` | **FAIL** |
| `thermomech_free_state` | `ν = 0.3`: `max_rel_err = 4.04e-11` | `< 5.0e-3` | **PASS** |
| `thermomech_free_bond` | `ν = 0.25`: `max_rel_err = 5.11e-11` | `< 5.0e-3` | **PASS** |
| `thermomech_free_eigenstrain_shrinkage` | `ε_eig = −0.005` via `EigenstrainHook`: `max_rel_err = 4.04e-11` | `< 5.0e-3` | **PASS** |
| `thermomech_constrained_3d_nu_sweep` | `ν ∈ {0.0, 0.25, 0.3, 0.35}`: `max_rel_err = 4.39e-5` | `< 1.0e-2` | **PASS** |
| `thermomech_constrained_3d_eigenstrain` | `σ = +1.250e7 Pa` (exact `+1.250e7 Pa`), `rel_err = 1.69e-5` | `< 1.0e-2` & tensile | **PASS** |
| `thermomech_constrained_bar` | `ν = 0.3`: `σ_xx rel_err = 3.24e-2`, `ε_lat rel_err = 1.19e-2` | `< 5.0e-2` | **PASS** |
| `energy_conservation_insulated_3d_kt` | 2000 steps, linear `k(T)` + surface corr: `drift = 2.14e-15`, `overshoot = 0` | `< 1.0e-12` | **PASS** |

## Plots

![1-D fixed-T, flux, and Kirchhoff k(T) profiles](plots/slab_1d_fixed_and_flux.png)

![Delta-convergence, m-convergence, and surface-effect correction](plots/convergence_delta_m.png)

![Thermo-mechanical and eigenstrain validation](plots/thermomech_validation.png)

## Where this test is weak

- **Single-process only (`--no-default-features`)**: `PeriThermalAtom` marks
  `temperature`, `conductivity`, `surface_correction`, `eigenstrain`, and
  `inelastic_theta` as `#[forward]` for MPI halo exchange, but multi-rank
  invariance is not executed in this suite.
- **One-way thermo-mechanical coupling**: mechanical deformation affects thermal
  bonds only through intactness; thermoelastic dissipation (`−α T₀ K dθ/dt`) and
  large-deformation thermal-bond geometry updates are not included.
- **Constant-temperature collar `O(δ)` shift**: `FixedLayer` imposes a flat
  temperature in the fictitious collar, yielding first-order `O(δ)` convergence
  to local Dirichlet BCs rather than second-order `O(δ²)` (which would require
  an odd-reflected mirror-image collar).
- **Constrained bar finite-size surface skin**: the `18 × 8 × 8` bar has
  `δ / H = 3/8`, so discrete-`m` lateral surface-skin stiffening accounts for the
  `3.24%` axial stress residual (same mechanism documented in `st_bar_convergence`).

## Running it

```bash
cargo build --release --example bench_peri_thermal_thermomech --no-default-features --features precision-double
python3 examples/bench_peri_thermal_thermomech/sweep.py
# Regenerate plots from results.json if matplotlib is in a separate venv:
uv run --quiet --with matplotlib python3 examples/bench_peri_thermal_thermomech/sweep.py --plot-only
```
