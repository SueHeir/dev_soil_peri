# `pd_thermomech_mpi_invariance` — MPI decomposition invariance for coupled thermo-mechanics (`soil_peri_thermal` + `soil_peri_state`)

Verifies multi-rank domain decomposition invariance for coupled ordinary
state-based peridynamic thermo-mechanics (`ThermoMechDefaultPlugins`:
`PeriStatePlugin` + `PeriThermalPlugin` + `PeriThermoMechPlugin` +
`VelocityVerletPlugin`), exercising cross-rank halo forwarding of all five
`#[forward]` columns of `PeriThermalAtom` (`temperature`, `conductivity`,
`surface_correction`, `eigenstrain`, `inelastic_theta`) alongside
`PeriStateAtom` (`theta`, `weighted_volume`, `surface_dilatation`,
`surface_deviatoric`, `surface_directional`) and the promoted virial Cauchy
stress kernel (`soil_peri_state::state_virial_stress_on_point_in_domain_with_inelastic`),
for both `surface_correction = "energy"` and `surface_correction = "directional"`.

| | |
|---|---|
| **Evidence tier** | Software / parallel verification — multi-rank decomposition invariance against the `1×1×1` serial trajectory (parallel correctness, not independent physical accuracy) |
| **Independent reference** | Exact discrete conservation of total thermal energy `E(t) = Σ_i (ρ c)_i V_i T_i(t) = E(0)`, exact global linear momentum conservation `P(t) = 0`, and exact atom/tag/family identity; multi-rank trajectories and final per-atom fields are compared against `1×1×1` to the floating-point associativity floor |
| **Parallelism** | `1×1×1` (1 rank), `2×1×1` (2 ranks), and `2×2×1` (4 ranks) via `mpirun` with default features (`mpi_backend`, `precision-double`) |
| **Latest run** | `x86_64-linux` |

## What it proves

A 3-D thermoelastic prism (`16 × 16 × 10 = 2560` material points, `Δx = 1 mm`,
`δ = 3 mm`, `m = 3`, periodic in `x` with free `y` and `z` faces and asymmetric
`y` padding) is evolved for `300` coupled explicit steps (`Δt = 2×10⁻⁸ s`,
`Δt / Δt_max = 0.022`, `T_end = 6.0×10⁻⁶ s`) at `ν = 0.30 ≠ ¼` through
`ThermoMechDefaultPlugins`:

- **Temperature (`temperature`)**: strongly non-uniform 3-D `T_0(x, y, z)`
  evolving dynamically (`update_temperature = true`) across rank boundaries.
- **Temperature-dependent conductivity (`conductivity`)**: `ConductivityLaw::Linear`
  (`k_0 = 500 W/(m·K)`, `b = 0.004 K⁻¹`) re-evaluated every step in `PreForce`
  and forwarded before `thermal_heat_rate`.
- **Thermal & mechanical surface correction (`surface_correction`, `surface_dilatation`, `surface_deviatoric`, `surface_directional`)**:
  free `y`/`z` faces with asymmetric `y` partition (`7` vs `9` layers under `2×2×1`),
  gated for both `surface_correction = "energy"` and `surface_correction = "directional"`
  (`c_dir ∈ [0.8112, 3.3498]` on the free-surface skin).
- **Dynamic eigenstrain (`eigenstrain`)**: prescribed via `EigenstrainHook` as a
  smooth function of both `ref_pos` and evolving `temperature`, updated every step
  and forwarded across rank boundaries.
- **Inelastic dilatation (`inelastic_theta`)**: computed from forwarded
  `temperature` and `eigenstrain` in `thermal_inelastic_dilatation` and forwarded
  by `thermal_inelastic_ghost_sync` before `state_thermal_mechanical_force`.
- **Virial Cauchy stress**: evaluated on every local point at the final step in
  `PostForce` via `soil_peri_state::state_virial_stress_on_point_in_domain_with_inelastic`.

During development, this periodic gate also motivated adding periodic
minimum-image wrapping (`state_thermal_force_on_point_in_domain` and
`bond_thermal_force_on_point_in_domain`) to `soil_peri_thermal`'s thermo-mechanical
force systems.

| mode | `n1` (`1×1×1`) | `n2` (`2×1×1`) | `n4` (`2×2×1`) | `n1` energy drift | `n1` mom. drift [N·s] |
|---|---:|---:|---:|---:|---:|
| `energy` | `27.54 s` | `20.72 s` | `19.59 s` | `2.747e-15` | `1.209e-16` |
| `directional` | `29.26 s` | `23.00 s` | `21.34 s` | `2.747e-15` | `1.047e-16` |

## Measured results

All decompositions in both modes produce exact `2560` material points,
`364,992` reference family entries, and `all_finite = true` at every sampled
step (`x86_64-linux`).

### `surface_correction = "energy"`

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | PASS |
| `energy_drift_rel` | `≤ 1.0e-12` | `1.446e-15` | `1.156e-15` | PASS |
| `energy_delta_rel` | `≤ 1.0e-12` | `2.891e-15` | `3.614e-15` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `4.184e-16` | `4.189e-16` | PASS |
| `ke_rel` | `≤ 1.0e-11` | `9.191e-15` | `8.868e-15` | PASS |
| `theta_l2_rel` | `≤ 1.0e-11` | `5.898e-14` | `5.898e-14` | PASS |
| `inel_theta_l2_rel` | `≤ 1.0e-12` | `1.338e-15` | `1.338e-15` | PASS |
| `force_l2_rel` | `≤ 1.0e-11` | `1.858e-14` | `1.883e-14` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `1.288e-15` | `1.104e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `1.257e-15` | `1.143e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `6.939e-18` | `6.939e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.876e-12` | `1.883e-12` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.115e-12` | `1.114e-12` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `2.025e-13` | `2.031e-13` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-11` | `2.274e-13` | `2.274e-13` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `8.756e-15` | `8.597e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `3.722e-15` | `4.096e-15` | PASS |
| `atom_eigenstrain_abs` | `≤ 1.0e-14` | `5.421e-20` | `5.421e-20` | PASS |
| `atom_inel_theta_rel` | `≤ 1.0e-12` | `1.780e-15` | `1.543e-15` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `0.000e+00` | `0.000e+00` | PASS |
| `atom_virial_stress_rel` | `≤ 1.0e-11` | `3.189e-13` | `3.199e-13` | PASS |

### `surface_correction = "directional"` (`c_dir ∈ [0.8112, 3.3498]`)

| check | pass gate | `2×1×1` vs `1×1×1` | `2×2×1` vs `1×1×1` | status |
|---|---:|---:|---:|---|
| `atom_count` / `tag_mismatch` / `family_entries` | `0` | `0` | `0` | PASS |
| `energy_drift_rel` | `≤ 1.0e-12` | `1.446e-15` | `1.156e-15` | PASS |
| `energy_delta_rel` | `≤ 1.0e-12` | `2.891e-15` | `3.614e-15` | PASS |
| `momentum_drift` [N·s] | `≤ 1.0e-12` | `3.705e-16` | `3.705e-16` | PASS |
| `ke_rel` | `≤ 1.0e-11` | `8.852e-15` | `8.852e-15` | PASS |
| `theta_l2_rel` | `≤ 1.0e-11` | `5.889e-14` | `5.889e-14` | PASS |
| `inel_theta_l2_rel` | `≤ 1.0e-12` | `1.467e-15` | `1.333e-15` | PASS |
| `force_l2_rel` | `≤ 1.0e-11` | `1.602e-14` | `1.602e-14` | PASS |
| `t_rms_rel` | `≤ 1.0e-12` | `1.288e-15` | `1.104e-15` | PASS |
| `heat_rate_l2_rel` | `≤ 1.0e-11` | `1.257e-15` | `1.143e-15` | PASS |
| `atom_pos_abs` [m] | `≤ 1.0e-12` | `7.770e-18` | `7.770e-18` | PASS |
| `atom_vel_rel` | `≤ 1.0e-11` | `1.684e-12` | `1.684e-12` | PASS |
| `atom_force_rel` | `≤ 1.0e-11` | `1.046e-12` | `1.046e-12` | PASS |
| `atom_theta_rel` | `≤ 1.0e-11` | `2.886e-13` | `2.890e-13` | PASS |
| `atom_temp_abs` [K] | `≤ 1.0e-11` | `5.684e-14` | `5.684e-14` | PASS |
| `atom_cond_abs` [W/(m·K)] | `≤ 1.0e-11` | `2.274e-13` | `2.274e-13` | PASS |
| `atom_heat_rate_rel` | `≤ 1.0e-11` | `8.756e-15` | `8.597e-15` | PASS |
| `atom_surf_corr_abs` | `≤ 1.0e-13` | `3.722e-15` | `4.096e-15` | PASS |
| `atom_eigenstrain_abs` | `≤ 1.0e-14` | `5.421e-20` | `5.421e-20` | PASS |
| `atom_inel_theta_rel` | `≤ 1.0e-12` | `1.296e-15` | `1.296e-15` | PASS |
| `atom_surface_directional_rel` | `≤ 1.0e-12` | `9.943e-16` | `7.738e-16` | PASS |
| `atom_virial_stress_rel` | `≤ 1.0e-11` | `4.252e-13` | `4.258e-13` | PASS |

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
