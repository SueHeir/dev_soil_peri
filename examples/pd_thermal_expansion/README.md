# Peridynamic thermal expansion (bond-based and ordinary state-based)

Validation gate for isotropic linear thermo-mechanical coupling
([`soil_peri_thermal::coupling`](../../crates/soil_peri_thermal/src/coupling.rs) wired via
[`soil_peri_thermal::thermo_mech`](../../crates/soil_peri_thermal/src/thermo_mech.rs)) in
both the **bond-based** (`BondThermoMechDefaultPlugins`: `BondBasedPlugin` +
`PeriThermalPlugin` + `PeriBondThermoMechPlugin`) and **ordinary state-based /
LPS** (`ThermoMechDefaultPlugins`: `PeriStatePlugin` + `PeriThermalPlugin` +
`PeriThermoMechPlugin`) force paths, with `update_temperature = false` to hold
the prescribed temperature field fixed.

Four classical linear thermoelastic boundary-value problems are verified against
the independent analytic reference solutions in [`reference.py`](reference.py):

1. **Free 3D block** (`free_block`): uniform $\Delta T = 50\,\text{K}$, all six
   faces traction-free.
2. **Clamped bar** (`clamped_bar`): uniform $\Delta T = 50\,\text{K}$, axial
   displacement $u_x = 0$ in end collars, lateral faces traction-free (sweeping
   $\nu \in \{0.10, 0.25, 0.30\}$ for state-based and $\nu = 0.25$ for
   bond-based).
3. **Fixed-free bar with linear temperature gradient** (`linear_gradient_bar`):
   $\Delta T(x) = \Delta T_0 + g x$ ($\Delta T_0 = 20\,\text{K}$,
   $g = 1500\,\text{K/m}$), fixed at $x = 0$, free at $x = L$.
4. **Fully constrained 3D block** (`constrained_3d`): uniform
   $\Delta T = 50\,\text{K}$, $u = 0$ everywhere (sweeping
   $\nu \in \{0.00, 0.25, 0.30, 0.35\}$ for state-based and $\nu = 0.25$ for
   bond-based).

| | |
|---|---|
| **Evidence tier** | Analytic boundary-value and patch-test verification against classical linear thermoelasticity (plus exact discrete cubic-lattice bond-based sums) |
| **Independent reference** | [`reference.py`](reference.py) (plain-Python classical linear thermoelasticity, self-tested via `reference.py selftest` to `1e-8`) |
| **Primary citations** | S. Oterkus, E. Madenci & A. Agwai, *Fully coupled peridynamic thermomechanics*, **J. Mech. Phys. Solids 64** (2014) 1–23; S. A. Silling et al., **J. Elasticity 88** (2007) 151–184; S. P. Timoshenko & J. N. Goodier, *Theory of Elasticity*, 3rd ed.; B. A. Boley & J. H. Weiner, *Theory of Thermal Stresses* |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`); asserted in `main.rs` |

## Coupling formulation

Following Oterkus, Madenci & Agwai (2014), the bond thermal stretch is
$s_{\text{th}} = \alpha (\Delta T_i + \Delta T_j) / 2$ with
$\Delta T_k = T_k - T_{\text{ref}}$:

- **Bond-based:** $s_{\text{mech}} = s - s_{\text{th}}$, evaluated in a single
  pass by `PeriBondThermoMechPlugin` (with `BondForceCoupledOverride` yielding
  `soil_peri_bond::bond_based_force`), evaluating both force and critical-stretch
  breakage on $s_{\text{mech}}$.
- **Ordinary state-based (LPS):** $e_{\text{mech}} = e - s_{\text{th}} r_0$,
  $\theta_{\text{mech}, i} = \theta_i - \theta_{\text{th}, i}$ with
  $\theta_{\text{th}, i} = (3 / m_i) \sum_j \omega(r_0) r_0^2 s_{\text{th}} w_j V_j$.
  By linearity of the LPS force state in $(e, \theta)$, the thermal force
  composes additively with `soil_peri_state::state_based_force` (and unit tests in
  `soil_peri_thermal::thermo_mech` verify exact agreement with the single-pass
  combined kernels to `< 1e-12`).

## Checks, pass bands, and measured results

Recorded on `mini-1` (`Elizabeths-Mac-Mini`, `arm64-apple-darwin`, release build,
`--no-default-features --features precision-double`, $E = 200\,\text{GPa}$,
$\rho = 7850\,\text{kg/m}^3$, $\alpha = 10^{-5}\,\text{K}^{-1}$,
$\Delta x = 1\,\text{mm}$, $\delta = 3.015\,\text{mm}$):

| case | model / $\nu$ | metric | band | measured | status |
|---|---|---|---|---|---|
| 0 — `reference.py selftest` | analytic | 6 equilibrium/BC checks | `≤ 1e-8` | 6/6 passed | PASS |
| A — `free_block` ($10^3$) | bond / 0.25 | `u_l2_rel`, strain, int stress | `≤ 1e-4` | `2.45e-13`, `9.02e-14`, `1.66e-13` | PASS |
| A — `free_block` ($10^3$) | state / 0.25 | `u_l2_rel`, strain, int stress | `≤ 1e-4` | `3.49e-13`, `1.02e-13`, `2.23e-13` | PASS |
| A — `free_block` ($10^3$) | state / 0.30 | `u_l2_rel`, strain, int stress | `≤ 1e-4` | `1.77e-12`, `6.53e-14`, `1.15e-13` | PASS |
| B — `clamped_bar` ($30\times 12\times 12$) | bond / 0.25 | `sig_xx_int` vs disc, `eps_lat` | `≤ 5e-2`, `≤ 3e-2` | `3.89e-4` (`2.27e-2` cont), `2.87e-2` | PASS |
| B — `clamped_bar` ($30\times 12\times 12$) | state / 0.10 | `sig_xx_int`, `eps_lat`, `lat_stress` | `≤ 5e-2`, `≤ 3e-2`, `≤ 2e-2` | `1.42e-2`, `1.79e-2`, `9.73e-3` | PASS |
| B — `clamped_bar` ($30\times 12\times 12$) | state / 0.25 | `sig_xx_int`, `eps_lat`, `lat_stress` | `≤ 5e-2`, `≤ 3e-2`, `≤ 2e-2` | `1.77e-2`, `1.25e-3`, `2.93e-3` | PASS |
| B — `clamped_bar` ($30\times 12\times 12$) | state / 0.30 | `sig_xx_int`, `eps_lat`, `lat_stress` | `≤ 5e-2`, `≤ 3e-2`, `≤ 2e-2` | `1.69e-2`, `4.39e-3`, `5.10e-4` | PASS |
| C — `linear_gradient_bar` ($28\times 10\times 10$) | bond / 0.25 | `u_l2_rel`, `tip_u`, `eps_mid`, `sig_mid` | `≤ 2e-2` | `1.03e-3`, `6.75e-4`, `4.25e-4`, `4.06e-4` | PASS |
| C — `linear_gradient_bar` ($28\times 10\times 10$) | state / 0.30 | `u_l2_rel`, `tip_u`, `eps_mid`, `sig_mid` | `≤ 2e-2` | `6.70e-4`, `3.86e-4`, `6.40e-5`, `6.31e-5` | PASS |
| D — `constrained_3d` ($16^3$) | bond / 0.25 | `sig_xx` vs disc, shear, int force | `≤ 1e-10`, `≤ 1e-12`, `≤ 1e-10` | `6.48e-14` (`9.87e-2` cont), `1.16e-18`, `1.51e-14` | PASS |
| D — `constrained_3d` ($16^3$) | state / 0.00 | `sig_xx` vs ref & bar, shear, force | `≤ 1e-10`, `≤ 1e-12`, `≤ 1e-10` | `1.10e-13`, `3.43e-17`, `1.66e-14` | PASS |
| D — `constrained_3d` ($16^3$) | state / 0.25 | `sig_xx`, shear, int force | `≤ 1e-10`, `≤ 1e-12`, `≤ 1e-10` | `6.32e-14`, `6.39e-18`, `1.10e-14` | PASS |
| D — `constrained_3d` ($16^3$) | state / 0.30 | `sig_xx`, shear, int force | `≤ 1e-10`, `≤ 1e-12`, `≤ 1e-10` | `5.76e-14`, `1.56e-17`, `1.10e-14` | PASS |
| D — `constrained_3d` ($16^3$) | state / 0.35 | `sig_xx`, shear, int force | `≤ 1e-10`, `≤ 1e-12`, `≤ 1e-10` | `5.15e-14`, `1.17e-17`, `1.36e-14` | PASS |

All 52 checks passed.

## Where this test is weak

- **Finite cross-section collar reactions in `clamped_bar`.** On the
  $30\times 12\times 12$ bar ($W/\delta \approx 4$), 75% of the cross section
  lies within one horizon of a lateral free face. While interior virial stress
  agrees with $-E\alpha\Delta T$ to `1.4–1.8%` (state) and `0.04%` vs discrete
  (bond), the raw cross-section-averaged collar reaction is `+14.5%` to `+17.9%`
  above $-E\alpha\Delta T$ in state mode (due to `surface_correction = "energy"`
  and truncated $m_i$ on lateral faces) and `-13.2%` below in bond mode
  (uncompensated surface softening). Collar equilibrium balance
  (`|L - R| / |avg| <= 3.7e-13`) and compressive sign are gated; raw collar
  stress is reported honestly.
- **Bond-based one-point quadrature offset.** Because `soil_peri_bond` calibrates
  $c = 18 K_{\text{bb}} / (\pi \delta^4)$ against the continuum sphere integral
  without partial-volume weights, its constrained 3D hydrostatic stress at
  $m = 3.015$ sits `9.87%` above the continuum value (matching the exact
  discrete cubic-lattice sum to `6.48e-14`).
- **One-way prescribed temperature, purely elastic.** This gate prescribes steady
  temperature fields $T(x)$ (`update_temperature = false`) without transient heat
  conduction and sets `critical_stretch` to elastic infinity; mechanical-stretch
  bond breakage (`s_mech > s_0`) in `PeriBondThermoMechPlugin` is covered by the
  `soil_peri_thermal::thermo_mech` unit tests.
- **Single-process only.** `PeriThermalAtom::temperature`, `eigenstrain`, and
  `inelastic_theta` are marked `#[forward]` for halo exchange (covered by
  `pd_thermomech_mpi_invariance`), but multi-rank execution is not tested here.

## Running it

```bash
$BENCH_PYTHON examples/pd_thermal_expansion/verify.py
```

Exit code 0 = all checks passed. Measured numbers are written to
`out/thermal_expansion_report.json`; raw logs land in `out/run_*.log`.
