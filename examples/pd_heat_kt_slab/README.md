# Steady 1D slab with temperature-dependent conductivity $k(T)$

Validation gate for nonlinear bond-based peridynamic heat conduction with
temperature-dependent conductivity wired through
[`PeriThermalPlugin`](../../crates/soil_peri_thermal/src/plugin.rs). A 1D slab
$x \in [0, L]$ is flanked by nonlocal [`FixedLayer`](../../crates/soil_peri_thermal/src/boundary.rs)
collars of thickness $\delta$ held at $T_a$ (left) and $T_b$ (right), with
linear conductivity

```text
k(T) = k0 * (1 + b * (T - T_a))
```

updated at every point before each step and combined symmetrically on each bond
by `soil_peri_thermal::kernel::harmonic_conductivity` with axis-wise surface
correction (`surface_correction = true`). Explicit forward-Euler stepping
relaxes the slab from a linear initial ramp to steady state, where the
temperature profile and cross-slab heat flux are checked against the exact
closed-form Kirchhoff-transform solution in
[`examples/pd_heat_conduction_1d/reference.py`](../pd_heat_conduction_1d/reference.py).

| | |
|---|---|
| **Evidence tier** | Convergence study against a closed-form nonlinear analytic solution |
| **Independent reference** | Exact Kirchhoff-transform steady 1D slab solution (`kirchhoff_steady_slab_temperature`, `kirchhoff_steady_slab_flux`) in [`examples/pd_heat_conduction_1d/reference.py`](../pd_heat_conduction_1d/reference.py) |
| **Primary citations** | H. S. Carslaw & J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford University Press (1959) (Kirchhoff transform); F. Bobaru & M. Duangpanya, *The peridynamic formulation for transient heat conduction*, **Int. J. Heat Mass Transf. 53** (2010) 4047–4059 |
| **Parallelism** | Single-process only (`--no-default-features`) |

![Steady profiles, delta-convergence, and m-convergence](plots/kt_slab_validation.png)

## Problem setup

Parameters: $L = 1.0\text{ m}$, $T_a = 300\text{ K}$, $T_b = 500\text{ K}$,
$k_0 = 1.0\text{ W/(m}\cdot\text{K)}$, $\rho c = 1.0\text{ J/(m}^3\cdot\text{K)}$.
Three conductivity regimes are tested at $N = 80$, $m = 3$ ($\delta/L = 0.0375$):

- **`b_pos`** ($b = +0.01\text{ K}^{-1}$, $k(T_b)/k(T_a) = 3.0$): concave-down
  temperature profile with analytic midpoint bow $+23.6068\text{ K}$ above the
  linear profile and exact flux $q = -400.0\text{ W/m}^2$.
- **`b_zero`** ($b = 0.0\text{ K}^{-1}$, $k(T_b)/k(T_a) = 1.0$): constant-$k$
  linear reduction check ($q = -200.0\text{ W/m}^2$).
- **`b_neg`** ($b = -0.0025\text{ K}^{-1}$, $k(T_b)/k(T_a) = 0.5$): concave-up
  temperature profile with analytic midpoint bow $-16.2278\text{ K}$ below the
  linear profile and exact flux $q = -150.0\text{ W/m}^2$.

Two convergence ladders are run for `b_pos`:

- **$\delta$-convergence** ($m = 3$ fixed, $N \in \{20, 40, 80, 160\}$,
  $\delta/L \in \{0.15, 0.075, 0.0375, 0.01875\}$): the nonlocal problem
  approaches the local Kirchhoff solution.
- **$m$-convergence** ($\delta/L = 0.10$ fixed, $m \in \{2, 3, 4, 6\}$,
  $N \in \{20, 30, 40, 60\}$): refines the 1D quadrature of a fixed nonlocal
  problem, so successive differences decrease while classical error plateaus at
  the $O(\delta)$ nonlocal offset.

## Checks and pass bands

Every pass band is stated in [`verify.py`](verify.py) before execution:

| check | band | why that band |
|---|---|---|
| A — stability | `dt / dt_max < 0.5` | checked at both initial and final states via `compute_min_stable_dt` |
| B — steady state | `resid_rel <= 1e-6` | max interior `|q_dot_i|` normalized by `k0 * |T_b - T_a| / L^2` |
| C — flux balance | `<= 1e-6` rel | discrete bond-crossing heat flux `q_PD(x_c)` across `x/L in {0.25, 0.50, 0.75}` must be constant at steady state |
| D — regimes & bow | `T rel L2 <= 2e-2`, `q rel <= 5e-2` at $N=80$; midpoint bow within `5%` and `>= 5x` band from linear; at $N=160$: `T L2 <= 1e-2`, `T Linf <= 2e-2`, `q rel <= 2.5e-2` | brackets the $O(\delta)$ collar boundary-layer shift while proving genuine nonlinear curvature (opposite signs for `b_pos` and `b_neg`) |
| E — $\delta$-convergence | monotone, rate in `[0.8, 2.2]` | constant-value `FixedLayer` collars produce an $O(\delta)$ effective boundary shift (rate $\approx 1$) up to $O(\delta^2)$ bulk accuracy |
| F — $m$-convergence | successive diff monotone decreasing; classical error bounded within `2x` of coarse rung | quadrature self-convergence to the fixed-$\delta$ nonlocal solution |

## Measured results

Recorded on `mini-1` (`Elizabeths-Mac-Mini`, `arm64`, `Darwin`, release build,
`--no-default-features --features precision-double`):

### Conductivity regimes ($N = 80$, $m = 3$, $\delta/L = 0.0375$)

| case | $b\ [\text{K}^{-1}]$ | `max(dt/dt_max)` | `resid_rel` | flux spread | $T$ rel $L_2$ | $T$ rel $L_\infty$ | $q_{\mathrm{PD}}$ vs $q_{\mathrm{exact}}$ (rel err) | midpoint bow (PD vs exact) | status |
|---|---|---|---|---|---|---|---|---|---|
| `b_pos` | `+0.01` | `0.4303` | `4.761e-12` | `5.252e-13` | `4.580e-3` | `1.567e-2` | `-394.718` vs `-400.000` (`1.321e-2`) | `+23.631` vs `+23.607 K` (`0.10%`) | PASS |
| `b_zero` | `0.0` | `0.4307` | `1.587e-12` | `3.095e-13` | `3.787e-3` | `8.131e-3` | `-197.434` vs `-200.000` (`1.283e-2`) | `+0.000` vs `+0.000 K` | PASS |
| `b_neg` | `-0.0025` | `0.4304` | `1.583e-12` | `4.264e-13` | `4.105e-3` | `1.202e-2` | `-148.057` vs `-150.000` (`1.295e-2`) | `-16.233` vs `-16.228 K` (`0.03%`) | PASS |

### $\delta$-convergence ladder (`b_pos`, fixed $m = 3$)

| $N$ | $\delta / L$ | steps | `resid_rel` | $T$ rel $L_2$ | $T$ rel $L_\infty$ | $q$ rel err |
|---|---|---|---|---|---|---|
| `20` | `0.15000` | `5,448` | `2.967e-13` | `1.917e-2` | `5.404e-2` | `5.415e-2` |
| `40` | `0.07500` | `21,791` | `1.189e-12` | `9.357e-3` | `2.970e-2` | `2.672e-2` |
| `80` | `0.03750` | `87,162` | `4.761e-12` | `4.580e-3` | `1.567e-2` | `1.321e-2` |
| `160` | `0.01875` | `348,648` | `1.905e-11` | `2.258e-3` | `8.064e-3` | `6.554e-3` |

Observed log-log $\delta$-convergence rates: **$1.029$** ($T$ rel $L_2$) and
**$1.016$** (heat flux $q$).

### $m$-convergence ladder (`b_pos`, fixed $\delta/L = 0.10$)

| $m$ | $N$ | steps | $T$ rel $L_2$ vs Kirchhoff | $q$ rel err vs Kirchhoff | successive diff $\|T_m - T_{\text{prev}}\|_{L_2}/\Delta T$ |
|---|---|---|---|---|---|
| `2` | `20` | `8,915` | `1.267e-2` | `3.617e-2` | — |
| `3` | `30` | `12,258` | `1.260e-2` | `3.582e-2` | `3.367e-4` |
| `4` | `40` | `14,858` | `1.249e-2` | `3.558e-2` | `2.150e-4` |
| `6` | `60` | `18,720` | `1.235e-2` | `3.534e-2` | `1.868e-4` |

## Where this test is weak

- **First-order boundary-layer shift**: `PeriThermalPlugin`'s `FixedLayer`
  clamps every point in $[-\delta, 0]$ to $T_a$ and $[L, L+\delta]$ to $T_b$.
  Although the interior harmonic-mean operator is $O(\delta^2)$ consistent with
  $\frac{d}{dx}(k(T)\frac{dT}{dx})$, constant-value collars introduce an
  $O(\delta)$ effective boundary shift, giving observed $\delta$-convergence
  rates $\approx 1.02$.
- **1D point-volume override**: `PeriLatticePlugin` initializes 3D cell volumes
  $\Delta x^3$; this example reassigns `pd.volume[i] = dx` in `PostSetup` to
  match `dim = 1` in `soil_peri_thermal::kernel::micro_conductivity`.
- **Single-process and purely thermal**: runs with `--no-default-features` (no
  multi-rank halo test) and exercises steady conduction only, without transient
  storage comparison or thermo-mechanical coupling.

## Running it

```bash
$BENCH_PYTHON examples/pd_heat_kt_slab/verify.py
```

Exit code 0 = all checks passed. Measured numbers are written to
[`kt_slab_report.json`](kt_slab_report.json); `verify.py --plot-only`
re-renders [`plots/kt_slab_validation.png`](plots/kt_slab_validation.png) from
it without re-running simulations.
