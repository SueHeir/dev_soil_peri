# Insulated 3D block thermal energy conservation (smoke gate)

Smoke validation gate for [`PeriThermalPlugin`](../../crates/soil_peri_thermal/src/plugin.rs)
wired onto the SOIL/GRASS substrate. A 3D insulated block with a strongly
non-uniform initial temperature distribution relaxes over 2000 explicit
forward-Euler steps; total thermal energy must be conserved to floating-point
round-off in both a uniform-property case and a heterogeneous-conductivity
surface-corrected case.

| | |
|---|---|
| **Evidence tier** | Exact discrete conservation law + discrete maximum principle + monotonic thermal relaxation |
| **Independent reference** | Exact algebraic pairwise antisymmetry of the nonlocal bond heat exchange and thermodynamic equilibrium `T_eq = E(0) / Σ_i (ρc)_i V_i` |
| **Primary citation** | F. Bobaru & M. Duangpanya, *The peridynamic formulation for transient heat conduction*, **Int. J. Heat Mass Transf. 53** (2010) 4047–4059 |
| **Parallelism** | Single-process only (`--no-default-features`) |

## Why it must hold

For an insulated domain (no `FixedLayer` boundaries and zero volumetric heat
source `q = 0`), the explicit forward-Euler update advances each point's
temperature by

```text
T_i^{n+1} = T_i^n + dt / (ρc)_i * Σ_{j ∈ H_i} κ_eff(i, j) * (T_j^n - T_i^n) / |ξ_ij| * V_j
```

where the bond micro-conductivity `κ_eff(i, j) = harmonic_conductivity(κ_i, κ_j) * g_ij`
combines the symmetric harmonic mean of endpoint micro-conductivities with the
symmetric surface-correction factor `g_ij = bond_correction(f_i, f_j, ξ_ij)`.
Multiplying by `(ρc)_i V_i` and summing over all points gives

```text
E^{n+1} - E^n = dt * Σ_i Σ_{j ∈ H_i} V_i V_j κ_eff(i, j) (T_j^n - T_i^n) / |ξ_ij| = 0
```

because the horizon family is symmetric (`j ∈ H_i ⇔ i ∈ H_j`), `|ξ_ij| = |ξ_ji|`,
and `κ_eff(i, j) = κ_eff(j, i)`. Every pair cancels identically, leaving only
floating-point round-off, regardless of spatial variation in `k` or `ρc` and
regardless of whether surface correction is enabled.

## Checks and pass bands

| check | band | why that band |
|---|---|---|
| A — stability | `dt / dt_max < 0.5` | `dt_max` from `soil_peri_thermal::kernel::stable_dt` across all local points |
| B — energy conservation | `≤ 1e-12` rel | max `|E(t) - E(0)| / |E(0)|` over 2000 explicit steps (`N_steps · ε_mach · √N_bonds`) |
| C — maximum principle | `≤ 1e-12 K` slack | `T_min(t) ≥ T_min(0)` and `T_max(t) ≤ T_max(0)` at every recorded step |
| D — equilibration | `spread_final / spread_0 < 0.5` | proves active heat diffusion toward `T_eq` rather than a zero-flux no-op |

## Measured results

Recorded on `mini-2` (`aarch64-apple-darwin`, release build, `--no-default-features --features precision-double`, 250 points, 2000 steps, `dt = 1.0e-3 s`):

| case | `surface_correction` | `dt / dt_max` | max relative energy drift | spread decay (`K`) | status |
|---|---|---|---|---|---|
| `uniform` | `false` | `0.0157` (`dt_max = 6.377e-2 s`) | `1.545e-15` | `245.5377 → 48.1065` (`0.1959`) | PASS |
| `heterogeneous` | `true` | `0.0339` (`dt_max = 2.950e-2 s`) | `1.161e-15` | `245.5377 → 15.3001` (`0.0623`) | PASS |

## Where this test is weak

- Conservation and the discrete maximum principle verify pairwise antisymmetry,
  double-buffered explicit stepping, and stability, but do **not** validate the
  transient conduction rate against a classical continuum solution (such as the
  Carslaw–Jaeger 1D slab Fourier series in `examples/pd_heat_conduction_1d/reference.py`).
- Single-process only (`--no-default-features`); multi-rank halo forwarding of
  thermal fields is designed (`#[forward]` + `thermal_ghost_sync`) but not
  exercised in this gate.
- Purely thermal; thermo-mechanical coupling (`soil_peri_thermal::coupling`) is not
  exercised here.

## Running it

```bash
$BENCH_PYTHON examples/th_insulated_block/verify.py
```

Exit code 0 = all checks passed. Measured numbers are written to
`out/smoke_report.json`; raw run logs land in `out/run_*.log`.
