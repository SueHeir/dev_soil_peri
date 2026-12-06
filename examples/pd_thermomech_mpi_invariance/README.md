# `pd_thermomech_mpi_invariance` — MPI decomposition invariance for coupled thermo-mechanics (`peri_thermal` + `peri_state`)

Verifies multi-rank domain decomposition invariance for coupled ordinary
state-based peridynamic thermo-mechanics (`ThermoMechDefaultPlugins`:
`PeriStatePlugin` + `PeriThermalPlugin` + `PeriThermoMechPlugin` +
`VelocityVerletPlugin`), exercising cross-rank halo forwarding of all five
`#[forward]` columns of `PeriThermalAtom` (`temperature`, `conductivity`,
`surface_correction`, `eigenstrain`, `inelastic_theta`) alongside
`PeriStateAtom` (`theta`, `weighted_volume`, `surface_dilatation`,
`surface_deviatoric`) and the promoted virial Cauchy stress kernel
(`peri_state::state_virial_stress_on_point_in_domain_with_inelastic`).

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact discrete conservation of total thermal energy `E(t) = Σ_i (ρ c)_i V_i T_i(t) = E(0)`, exact global linear momentum conservation `P(t) = 0`, and exact atom/tag/family identity; multi-rank trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), and `2×2×1` (4 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run host** | `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`, Open MPI 5.0.11) |

## What it proves

A 3-D thermoelastic prism (`16 × 16 × 10 = 2560` material points, `Δx = 1 mm`,
`δ = 3 mm`, `m = 3`, periodic in `x` with free `y` and `z` faces and asymmetric
`y` padding) is evolved for `300` coupled explicit steps (`Δt = 2×10⁻⁸ s`,
`Δt / Δt_max = 0.017`, `T_end = 6.0×10⁻⁶ s`) at `ν = 0.30 ≠ ¼` through
`ThermoMechDefaultPlugins`:

- **Temperature (`temperature`)**: strongly non-uniform 3-D `T_0(x, y, z)`
  evolving dynamically (`update_temperature = true`) across rank boundaries.
- **Temperature-dependent conductivity (`conductivity`)**: `ConductivityLaw::Linear`
  (`k_0 = 500 W/(m·K)`, `b = 0.004 K⁻¹`) re-evaluated every step in `PreForce`
  and forwarded before `thermal_heat_rate`.
- **Thermal & mechanical surface correction (`surface_correction`, `surface_dilatation`, `surface_deviatoric`)**:
  free `y`/`z` faces with asymmetric `y` partition (`7` vs `9` layers under `2×2×1`).
- **Dynamic eigenstrain (`eigenstrain`)**: prescribed via `EigenstrainHook` as a
  smooth function of both `ref_pos` and evolving `temperature`, updated every step
  and forwarded across rank boundaries.
- **Inelastic dilatation (`inelastic_theta`)**: computed from forwarded
  `temperature` and `eigenstrain` in `thermal_inelastic_dilatation` and forwarded
  by `thermal_inelastic_ghost_sync` before `state_thermal_mechanical_force`.
- **Virial Cauchy stress**: evaluated on every local point at the final step in
  `PostForce` via `peri_state::state_virial_stress_on_point_in_domain_with_inelastic`.

During development, this periodic gate also motivated adding periodic
minimum-image wrapping (`state_thermal_force_on_point_in_domain` and
`bond_thermal_force_on_point_in_domain`) to `peri_thermal`'s thermo-mechanical
force systems.

| tag | grid | ranks | rank boundaries crossed by halos | wall time (`mini-2`) |
|---|---|---|---:|---:|
| `n1` | `1×1×1` | 1 | none (serial reference) | `6.37 s` |
| `n2` | `2×1×1` | 2 | `x = 0.008 m` (plus periodic wrap) | `4.37 s` |
| `n4` | `2×2×1` | 4 | `x = 0.008 m` and `y = 0.0075 m` (asymmetric) | `4.07 s` |

## Measured results

All three decompositions produce exact `2560` material points, `364,992`
reference family entries, and `all_finite = true` at every sampled step.
Serial (`1×1×1`) invariants: `energy_drift_rel = 2.602e-15` (gate `≤ 1e-12`),
`momentum_drift = 1.314e-16 N·s` (gate `≤ 1e-12`).

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` | `0` | `0` | `0` | PASS |
| `tag_mismatch` | `0` | `0` | `0` | PASS |
| `family_entries` | `0` | `0` | `0` | PASS |
| `energy_drift_rel` | `≤ 1.0e-12` | `1.446e-15` | `8.674e-16` | PASS |
| `energy_delta_rel` | `≤ 1.0e-12` | `1.879e-15` | `2.458e-15` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `4.200e-16` | `4.200e-16` | PASS |
| `ke_rel` | `≤ 1.0e-11` | `9.399e-15` | `8.913e-15` | PASS |
| `theta_l2_rel` | `≤ 1.0e-11` | `5.924e-14` | `5.924e-14` | PASS |
| `inel_theta_l2_rel` | `≤ 1.0e-12` | `1.472e-15` | `1.338e-15` | PASS |
| `force_l2_rel` | `≤ 1.0e-11` | `1.858e-14` | `1.883e-14` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `1.472e-15` | `1.472e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `1.126e-15` | `1.014e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `8.674e-18` | `8.674e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.312e-12` | `1.314e-12` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.604e-12` | `1.561e-12` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `1.799e-13` | `1.775e-13` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-11` | `2.274e-13` | `2.274e-13` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `7.116e-15` | `7.507e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `1.831e-15` | `2.001e-15` | PASS |
| `atom_eigenstrain_abs` | `≤ 1.0e-14` | `5.421e-20` | `5.421e-20` | PASS |
| `atom_inel_theta_rel` | `≤ 1.0e-12` | `1.079e-15` | `1.199e-15` | PASS |
| `atom_virial_stress_rel` | `≤ 1.0e-11` | `3.170e-13` | `3.146e-13` | PASS |

![Coupled thermo-mechanics MPI decomposition deltas](plots/mpi_decomposition_deltas.png)

## Where this test is weak

- **Parallel consistency only, not physical validation.** Matching `1×1×1`
  proves that MPI halo exchange and domain decomposition preserve the serial
  coupled algorithm; physical validation of thermoelastic free expansion,
  constrained stress, and eigenstrain lives in
  [`bench_peri_thermal_thermomech`](../bench_peri_thermal_thermomech/).
- **Small displacements without cross-rank particle migration.** Points remain
  well within their initial subdomains (`max |u| < 0.5 Δx`), so `AtomData`
  migration packing is not exercised here.
- **No `z`-axis rank split or bond breakage.** Covers `1×1×1`, `2×1×1`, and
  `2×2×1` on an intact elastic-thermal lattice; `z`-axis splits and `FixedLayer`
  cross-rank clamping are covered in
  [`pd_thermal_mpi_invariance`](../pd_thermal_mpi_invariance/).

## Running it

```bash
# Full 1/2/4-rank MPI verification gate:
$BENCH_PYTHON examples/pd_thermomech_mpi_invariance/sweep.py

# Regenerate the plot from the committed JSON report:
$BENCH_PYTHON examples/pd_thermomech_mpi_invariance/sweep.py --plot-only
```

Exit code `0` and `ALL CHECKS PASSED` indicate every check passed. Committed
evidence lives in [`mpi_invariance_report.json`](mpi_invariance_report.json)
and [`plots/mpi_decomposition_deltas.png`](plots/mpi_decomposition_deltas.png).
