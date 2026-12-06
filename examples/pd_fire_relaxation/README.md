# `pd_fire_relaxation`: Global MPI-Invariant FIRE Relaxation & Cantilever Bending Benchmark

**Evidence tier:** Verification & MPI decomposition invariance gate (Level 1 — algorithm & parallel equivalence against 1-rank serial reference, plus head-to-head convergence benchmark against `QuickminPlugin`).

**Primary reference:** Bitzek, E., Koskinen, P., Gähler, F., Moseler, M., & Gumbsch, P. (2006), *Structural Relaxation Made Simple*, Phys. Rev. Lett. **97**, 170201.

## Problem setup

A generic 3-D elastic cantilever bar modeled with ordinary state-based peridynamics (`StateBasedDefaultPlugins`, `E = 1.0 GPa`, `nu = 0.30`, `rho = 1000 kg/m^3`, `weighted_volume = "discrete"`, `surface_correction = "energy"`):

- Lattice: `23 x 5 x 5` (`575` points, `52,502` family entries), spacing `dx = 0.002 m`, horizon `delta = 0.00603 m` (`m = 3.015`).
- Clamped root collar: `x < 0.0061 m` (`75` points; `pos = ref_pos`, `vel = 0`, `force = 0`).
- Tip transverse load layer: `x > 0.0419 m` (`75` points; total load `F_tip = 40 N` along `-y` distributed by point volume).
- Free interior/surface points: `500` points.
- Base timestep: `dt_init = 5.0e-7 s`.

## Results (Elizabeths-Mac-Mini, `arm64-darwin`)

### Part A — 1/2/4-rank MPI decomposition invariance (`FirePlugin`, 1000 steps, `dt_max_factor = 1.5`)

Decompositions tested: `n1` (`1x1x1`), `n2` (`2x1x1`, split across the bending span `x`), and `n4` (`2x2x1`, split across `x` and the neutral axis `y`). All three runs reach `|F_mech|_2 / |F_0|_2 = 6.83e-8` with `tip_uy = -6.921017e-4 m` and `resets = 5`.

| Metric (vs `n1`) | `n2` (`2x1x1`) | `n4` (`2x2x1`) | Gate | Status |
|---|---:|---:|---:|---|
| Atom / clamp / tip / free / family counts | `0` | `0` | `0` | PASS |
| Global `P <= 0` reset count diff | `0` | `0` | `0` | PASS |
| Max `dt` relative diff | `0.00e+00` | `0.00e+00` | `1.0e-12` | PASS |
| Max `alpha` relative diff | `0.00e+00` | `0.00e+00` | `1.0e-12` | PASS |
| Max `|ΔF_mech| / |F_0|` trajectory diff | `2.57e-09` | `1.76e-09` | `1.0e-08` | PASS |
| Max `tip_uy` relative trajectory diff | `6.79e-12` | `3.48e-11` | `1.0e-10` | PASS |
| Max `|ΔKE| / KE_peak` trajectory diff | `7.33e-14` | `1.47e-12` | `1.0e-10` | PASS |
| Final max per-atom position diff [m] | `1.81e-15` | `1.17e-14` | `1.0e-12` | PASS |
| Final max per-atom velocity diff [m/s] | `5.24e-11` | `1.86e-10` | `1.0e-09` | PASS |
| Final max per-atom force diff / `|F_0|` | `2.37e-11` | `2.23e-11` | `1.0e-10` | PASS |

Note on dimensional scaling of the f64 associativity floor: a `~1e-15 m` IEEE-754 reduction-order perturbation in position maps to `~E * dx * 1e-15 ~ 2e-9 N` in internal peridynamic force (`~5e-10` relative to `|F_0| = 4.62 N`) and `~1e-15 / dt ~ 1e-9 m/s` in velocity.

![FIRE MPI invariance](plots/fire_mpi_invariance.png)

### Part B — Quasi-static convergence: FIRE vs viscous-damped QuickMin (`1x1x1`, 2000 steps)

All five configurations are measured on the identical static equilibrium force residual `|F_mech|_2 / |F_0|_2` (internal peridynamic force plus external tip load on free points, excluding viscous drag and clamped-collar reactions).

| Relaxer | Steps to `1e-4` | Steps to `1e-6` | Final `|F_mech|/|F_0|` (step 2000) | Final `tip_uy` [m] | Wall [s] |
|---|---:|---:|---:|---:|---:|
| `FirePlugin` (adaptive `dt`, `dt_max = 1.5*dt_0`) | **500** | **800** | `2.83e-11` | `-6.921016e-4` | `1.99` |
| `FirePlugin` (fixed `dt = dt_0`) | **925** | **1350** | `5.30e-11` | `-6.921016e-4` | `1.99` |
| `QuickminPlugin` (undamped, `gamma = 0`) | `> 2000` | `> 2000` | `6.81e-01` | `-1.127486e-4` | `1.98` |
| `QuickminPlugin` + viscous (`gamma = 4000 1/s`) | `> 2000` | `> 2000` | `7.15e-01` | `-1.113008e-4` | `1.98` |
| `QuickminPlugin` + viscous (`gamma = 16000 1/s`) | `> 2000` | `> 2000` | `6.71e-01` | `-1.060085e-4` | `1.98` |

Both adaptive-`dt` FIRE (`>= 4.0x` fewer steps to `1e-4`) and fixed-`dt` FIRE (`>= 2.16x` fewer steps to `1e-4`) converge to machine-floor static equilibrium (`~1e-11` residual) while undamped and viscous-damped QuickMin remain above `6.7e-1` residual at step 2000.

![FIRE vs QuickMin convergence](plots/fire_vs_quickmin_convergence.png)

## Honest limitations

- **CFL ceiling on `dt_max`:** In explicit velocity-Verlet peridynamics, setting `dt_max` above the explicit lattice CFL limit excites high-frequency grid modes and causes exponential amplification of `1e-15` MPI round-off differences. `FireConfig::default()` therefore sets `dt_max_factor = 1.0` (so `dt` can shrink on `P <= 0` and recover up to `dt_init` without exceeding a CFL-safe `[run] dt`); callers who want `dt_max > dt_init` should choose `dt_init` and `dt_max_factor` (or `dt_max`) strictly below the explicit CFL limit.
- **Noise-floor reset sensitivity:** Once `|F_mech|_2` reaches the `~1e-10 N` f64 cancellation floor (~11 orders of magnitude below `|F_0|`), the sign of `P = F · v` (`~1e-22 W`) is governed by round-off noise, so subsequent `P <= 0` reset counts can differ across rank counts if the simulation is continued far past equilibrium without stopping on `FireState::converged`.
- **Single mesh and small-strain elasticity:** This gate verifies the relaxation algorithm and MPI invariance on one small-strain elastic cantilever lattice; finite-strain or fracture-coupled relaxation should additionally configure `f_tol` and verify stability for the target constitutive model.

## Running

```bash
python3 examples/pd_fire_relaxation/sweep.py
```
