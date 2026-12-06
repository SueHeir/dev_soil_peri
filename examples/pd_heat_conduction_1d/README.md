# 1D transient heat conduction: slab, semi-infinite body, and δ-/m-convergence

Validation gate for [`PeriThermalPlugin`](../../crates/peri_thermal/src/plugin.rs)
in one spatial dimension (`dim = 1`), comparing transient peridynamic heat
conduction against classical closed-form continuum solutions in
[`reference.py`](reference.py) and measuring both **δ-convergence** and
**m-convergence**.

| | |
|---|---|
| **Evidence tier** | Analytical validation + nonlocal-to-local convergence study |
| **Independent reference** | Classical 1D Fourier sine series for a transient finite slab and complementary error function (`erfc`) for a transient semi-infinite body ([`reference.py`](reference.py)) |
| **Primary citations** | H. S. Carslaw & J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford Univ. Press (1959); F. Bobaru & M. Duangpanya, *The peridynamic formulation for transient heat conduction*, **Int. J. Heat Mass Transf. 53** (2010) 4047–4059; F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu, *Convergence, adaptive refinement, and scaling in 1D peridynamics*, **Int. J. Numer. Meth. Engng 77** (2009) 852–877 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`) |

![1D peridynamic heat conduction validation](plots/heat_conduction_1d.png)

*(a) Transient 1D slab profiles at Fo = 0.05 and Fo = 0.20 against the Carslaw–Jaeger
Fourier sine series. (b) Transient semi-infinite profiles at t = 0.02 s and t = 0.05 s
against `erfc`. (c) δ-convergence at fixed m = 3 (observed L2 rate 1.030).
(d) m-convergence at fixed δ = 0.08 m: successive differences decay at rate 1.125
while the error against the classical local PDE plateaus at the fixed-horizon nonlocal offset.*

## Problem setup and discretisation

All cases use unit thermal properties (`k = 1.0 W/(m·K)`, `ρ = 1.0 kg/m³`,
`c_p = 1.0 J/(kg·K)`, diffusivity `α = 1.0 m²/s`), uniform initial interior
temperature `T₁ = 100 K`, and boundary temperature `T₀ = 20 K` (`ΔT = 80 K`).
Explicit forward-Euler time stepping uses diffusion number `α Δt / Δx² ≤ 0.25`.

Because `PeriLatticePlugin` assigns 3D cell volumes `Δx³`, a `PostSetup` system
in [`main.rs`](main.rs) rescales `PeriAtom::volume` to `Δx` (unit cross-section)
for `dim = 1`, matching `micro_conductivity(k, δ, Dim::One) = 2k / δ²`.

**Surface correction and `2δ` boundary layers.** On a uniform 1D lattice with
full cell volumes `V_j = Δx` and integer horizon ratio `m = δ / Δx`, the
uncorrected Riemann sum over-predicts the classical conductivity by `(m + 1) / m`
(`+33%` at `m = 3`), which prevents δ-convergence at fixed `m`. Enabling
`surface_correction = true` rescales the discrete kernel by `m / (m + 1)` so the
interior second moment matches `k` exactly. Extending each volumetric
[`FixedLayer`](../../crates/peri_thermal/src/boundary.rs) to depth `2δ` outside
the physical face ensures that every fictitious-layer point bonded to an interior
point also possesses a complete symmetric family of `2m` neighbours.

## Checks and pre-stated pass bands

All bands are stated in [`verify.py`](verify.py) before running:

| check | band | what it tests |
|---|---|---|
| A — reference selftest | 5/5 PASS | `reference.py selftest` (Fourier series, FTCS cross-check, `erfc` early-time match, Kirchhoff, energy balance) |
| B — explicit stability | `dt / dt_max < 0.5` | `compute_min_stable_dt` on every simulation in all 4 suites |
| C — transient slab (`δ = 0.015`, `m = 3`) | `Fo = 0.05`: `L2 ≤ 2.5%`, `L∞ ≤ 5.0%`; `Fo = 0.20`: `L2 ≤ 2.0%`, `L∞ ≤ 3.0%`; symmetry `≤ 1e-12`; bounds `±1e-12 K` | agreement with Carslaw–Jaeger Fourier series, left–right symmetry, discrete maximum principle |
| D — semi-infinite (`L = 2.0`, `δ = 0.015`, `m = 3`) | `t = 0.02`: `L2 ≤ 2.5%`, `L∞ ≤ 5.0%`; `t = 0.05`: `L2 ≤ 2.0%`, `L∞ ≤ 3.5%` on `x ≤ 1.0`; far field (`x ≥ 1.8`) `≤ 1e-6` | agreement with `erfc` in the active thermal penetration zone and undisturbed far field |
| E — δ-convergence (`Fo = 0.20`, `m = 3`) | strictly monotone `rel_L2`; least-squares rate `p_δ ∈ [0.8, 2.2]` | convergence of the nonlocal PD problem to the classical local PDE as `δ → 0` |
| F — m-convergence (`Fo = 0.20`, `δ = 0.08`) | strictly monotone successive diffs; self-rate `p_m ≥ 0.8`; `local_L2(m=16) / local_L2(m=4) ∈ [0.25, 2.0]` | quadrature convergence to the fixed-horizon nonlocal solution and honest finite nonlocal offset plateau |

## Measured results

Recorded on `Elizabeths-Mac-Mini-2` (`arm64` / `Darwin`, release build,
`--no-default-features --features precision-double`, full record in
[`heat_1d_report.json`](heat_1d_report.json)):

### Suite 1 — Transient 1D slab (`L = 1.0 m`, `δ = 0.015 m`, `Δx = 0.005 m`, `m = 3`)

| `Fo` | `rel_L2` | gate | `rel_L∞` | gate | symmetry | status |
|---|---|---|---|---|---|---|
| `0.05` | `9.425e-3` (`0.94%`) | `≤ 2.5%` | `1.294e-2` (`1.29%`) | `≤ 5.0%` | `5.33e-16` | PASS |
| `0.20` | `5.397e-3` (`0.54%`) | `≤ 2.0%` | `6.577e-3` (`0.66%`) | `≤ 3.0%` | `1.78e-16` | PASS |

### Suite 2 — Transient semi-infinite body (`L = 2.0 m`, `δ = 0.015 m`, `Δx = 0.005 m`, `m = 3`)

| `t [s]` | `rel_L2` (`x ≤ 1.0`) | gate | `rel_L∞` (`x ≤ 1.0`) | gate | far field (`x ≥ 1.8`) | status |
|---|---|---|---|---|---|---|
| `0.02` | `7.838e-3` (`0.78%`) | `≤ 2.5%` | `2.070e-2` (`2.07%`) | `≤ 5.0%` | `0.000e+00` | PASS |
| `0.05` | `6.238e-3` (`0.62%`) | `≤ 2.0%` | `1.309e-2` (`1.31%`) | `≤ 3.5%` | `1.153e-08` | PASS |

### Suite 3 — δ-convergence ladder (transient slab, `Fo = 0.20`, `m = 3`)

| `δ [m]` | `Δx [m]` | `dt / dt_max` | `mid_sc_x` | `rel_L2` | `rel_L∞` | pairwise `p_δ` (L2) |
|---|---|---|---|---|---|---|
| `0.120` | `0.040` | `0.1880` | `0.750015` | `4.603e-2` | `5.485e-2` | — |
| `0.060` | `0.020` | `0.1880` | `0.750015` | `2.223e-2` | `2.683e-2` | `1.050` |
| `0.030` | `0.010` | `0.1880` | `0.750015` | `1.090e-2` | `1.325e-2` | `1.028` |
| `0.015` | `0.005` | `0.1880` | `0.750015` | `5.397e-3` | `6.577e-3` | `1.014` |

Least-squares rates: **`p_δ (L2) = 1.030`** (band `[0.8, 2.2]`, PASS),
`p_δ (L∞) = 1.020`. The first-order rate reflects the constant-value volumetric
`FixedLayer` Dirichlet condition (`O(δ)` boundary-layer shift) dominating the
`O(δ²)` bulk nonlocal dispersion.

### Suite 4 — m-convergence ladder (transient slab, `Fo = 0.20`, `δ = 0.08 m`)

| `m` | `Δx [m]` | `dt / dt_max` | `mid_sc_x` | `rel_L2` vs local PDE | `‖T(m) − T(2m)‖₂ / ΔT` | pairwise `p_m` |
|---|---|---|---|---|---|---|
| `2` | `0.040` | `0.3021` | `0.666680` | `3.408e-2` | `6.108e-3` | — |
| `4` | `0.020` | `0.1333` | `0.800016` | `2.804e-2` | `2.797e-3` | `1.127` |
| `8` | `0.010` | `0.0517` | `0.888907` | `2.526e-2` | `1.284e-3` | `1.123` |
| `16` | `0.005` | `0.0180` | `0.941195` | `2.398e-2` | — | — |

Least-squares self-convergence rate: **`p_m = 1.125`** (band `≥ 0.8`, PASS).
Local-reference error ratio `local_L2(m=16) / local_L2(m=4) = 0.8552` (band
`[0.25, 2.0]`, PASS), confirming convergence to the fixed-horizon nonlocal limit
rather than to the classical local PDE.

## Where this test is weak

- **Single-process only** (`--no-default-features`); multi-rank halo forwarding
  of thermal columns is not exercised here.
- **Constant conductivity and heat capacity only.** The nonlinear steady-state
  Kirchhoff reference in [`reference.py`](reference.py) (`k(T) = k₀(1 + b(T − T_a))`)
  is not exercised by this gate.
- **Constant-temperature `FixedLayer` boundary.** Holding `T = T₀` uniformly over
  `[-2δ, 0]` produces an `O(δ)` boundary-layer shift rather than a second-order
  antisymmetric mirror extension, limiting δ-convergence to first order.
- **Classical continuum reference only.** This validates the nonlocal-to-local
  limit and quadrature self-convergence, not an independent nonlocal PD solver
  or experimental data.

## Running it

```bash
$BENCH_PYTHON examples/pd_heat_conduction_1d/verify.py
$BENCH_PYTHON examples/pd_heat_conduction_1d/verify.py --plot-only
```

Exit code `0` = all checks passed. Measured numbers land in
[`heat_1d_report.json`](heat_1d_report.json) and the figure in
[`plots/heat_conduction_1d.png`](plots/heat_conduction_1d.png).
