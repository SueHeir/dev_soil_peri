# State-based elastic bar: δ- and m-convergence

**Gate 2 of the ordinary state-based tier.** A free-standing 3-D bar is loaded
in uniaxial tension by prescribing only the **axial** displacement in a collar
of thickness δ at each end. The lateral faces are traction free and the collars
constrain no transverse degree of freedom, so the lateral contraction — and
hence the recovered Poisson's ratio — is a **prediction of the model, not an
imposed boundary condition**. That makes `nu_meas` the headline number: it is
the one quantity the shipped bond-based tier can never get right for anything
but ν = ¼.

| | |
|---|---|
| **Evidence tier** | Convergence study against a closed-form analytic solution |
| **Independent reference** | Classical linear elasticity, uniform uniaxial stress: `u_x = ε(x − x_c)`, `u_y = −νε(y − y_c)`, `u_z = −νε(z − z_c)`, collar reaction `R = E ε H W` |
| **Primary citations** | Silling, Epton, Weckner, Xu & Askari, **J. Elasticity 88** (2007) 151–184 (the LPS model); F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu, *Convergence, adaptive refinement, and scaling in 1D peridynamics*, **Int. J. Numer. Meth. Engng 77** (2009) 852–877 (which defines both ladders in exactly these terms) |
| **Parallelism** | Single-process only (`--no-default-features`) |

Equilibrium is found by quenched dynamics ("quickmin": zero a point's velocity
whenever `F·v < 0`), which descends the elastic energy without a linear solver.
The residual force is reported, so the degree of convergence is visible rather
than assumed.

## The two ladders, and why they differ

| ladder | held fixed | refined | expected behaviour |
|---|---|---|---|
| **δ-convergence** | `m = δ/Δx = 3` | δ and Δx together | the *nonlocal problem itself* approaches the classical one, so the error against the analytic field must fall at a measurable rate |
| **m-convergence** | δ = 2.4 mm | Δx only (so m = 2, 3, 4) | this refines the one-point quadrature of a **fixed** nonlocal problem, so the error against the classical field converges to the `O(δ²)` nonlocal offset, **not to zero** |

Reporting the m-ladder as if its error should vanish would be wrong. The sweep
therefore reports both the analytic-field error (expected to plateau) and the
**successive-difference self-convergence rate** of the mid-span axial
displacement profile (expected to fall).

Grid: L = 24 mm, H = W = 12 mm, Δx ∈ {1.2, 0.8, 0.6} mm, ε = 1e-4, E = 200 GPa,
ρ = 7850 kg/m³. Quadrature options are exactly as shipped
(`influence = inverse_length`, `partial_volume = linear`,
`weighted_volume = discrete`, `surface_correction = energy`).

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py)'s docstring and derived before
the run.

| check | band | what it is |
|---|---|---|
| A — relaxation | `resid_rel ≤ 1.0e-2` | quenched-dynamics residual on free points, normalised by the axial force one cell column carries at the applied strain. A case that misses this is **not converged** and is reported as such, never quoted. |
| B — reaction balance | `2.0e-2` | the two collar reactions must balance, or the body is not in equilibrium |
| C — Young's modulus | `5.0e-2` rel | collar reaction / (cross-section × strain) at the finest δ |
| D — **Poisson's ratio** | `\|ν_meas − ν_in\| ≤ 2.0e-2` | at the finest δ, and at mid-resolution for each of ν = 0.1, 0.3, 0.35 |
| E — ν is genuinely not ¼ | ≥ 5× the D band from 0.25 | without this, D could be passed by a model that quietly still produced ¼ for an input near it |
| F — δ-convergence rate | monotone, observed rate in `[0.8, 2.5]` | PD δ-convergence to local elasticity is `O(δ)`–`O(δ²)` depending on the boundary treatment and surface correction; this brackets that range. The observed rate is reported whether or not it lands in the band. |
| G — m-convergence | self-rate ≥ `0.8`; analytic error stays within 2× of the δ-ladder value at the same δ | i.e. it plateaus at the nonlocal offset, as the reference predicts |

## Latest committed run (Mac minis: `mini-1`, `mini-2`, `aarch64-apple-darwin`)

![Convergence summary](plots/convergence.png)

- **A/B (relaxation & reaction balance):** **PASS** across all 7 cases (`resid_rel` = `3.0e-11`–`3.5e-10`, reaction balance `2.4e-13`–`2.0e-11`).
- **C (Young's modulus from collar reaction):** **FAIL** — at the finest δ (`1.8 mm`, `m = 3`), `E_collar = 2.242e11 Pa` vs `E_in = 2.000e11 Pa` (`+12.12%`, band `5%`). Across the δ-ladder (`δ = 3.6, 2.4, 1.8 mm`, `H = 12 mm`) the excess scales cleanly as `E_collar/E_in − 1 ≈ +0.80 (δ/H)` (`+23.88%`, `+15.88%`, `+12.12%`; observed rate **0.981**). This is the known lateral free-surface stiffening of `weighted_volume = "discrete"` LPS when a large fraction of the cross-section (`1 − (1 − 2δ/H)² = 51%` at `δ = 1.8 mm`) lies within one horizon of a lateral free surface. The band is intentionally kept at `5%` and recorded as an honest FAIL rather than widened.
- **D/E (Poisson's ratio):** **PASS** — finest δ gives `ν_meas = 0.3044` vs `0.3000` (`+0.0044`); the mid-resolution ν-sweep recovers `0.0850` (input `0.10`), `0.3075` (input `0.30`), and `0.3646` (input `0.35`, `0.1146` clear of `1/4`).
- **F (δ-convergence, `m = 3`):** **PASS** — monotone L2 error `3.391e-2 → 2.233e-2 → 1.558e-2`, observed rate **1.116** (band `[0.8, 2.5]`); ν-error rate **1.516**; `E_collar`-error rate **0.981**.
- **G (m-convergence, `δ = 2.4 mm`):** **PASS** — profile self-difference `3.028e-3 → 8.952e-4`, observed self-convergence rate **3.005** (band `≥ 0.8`); analytic L2 error plateaus at `2.020e-2, 2.233e-2, 2.351e-2`.

## Where this test is weak

- **Three rungs per ladder** is the minimum for a rate and gives no redundancy
  against a single bad case.
- Equilibrium comes from **quenched dynamics, not a linear solve**, so
  "converged" means "residual below band A". A case that hits its wall-clock
  cap is recorded **WITHHELD** and is never quoted as a PASS.
- The reference is the **classical analytic field**, not an independent
  peridynamic code and not an experiment. This gates the nonlocal-to-local
  limit and the elastic constants, not the nonlocal solution itself.
- **Single-process throughout.** No multi-rank result is claimed.
- At the coarsest rung (δ = 3.6 mm, H = 12 mm) a large fraction of the
  cross-section lies within one horizon of a free surface, so that rung is
  surface-dominated. That is the intended worst case of a δ-ladder, but it
  means the fitted rate is influenced by how well the surface correction
  behaves, not by the bulk operator alone.

## Running it

```bash
$BENCH_PYTHON examples/st_bar_convergence/sweep.py
```

The three groups can be run as concurrent jobs and merged, which is how the
committed numbers were produced:

```bash
for g in delta m nu; do
  $BENCH_PYTHON examples/st_bar_convergence/sweep.py --group $g --max-secs 900 &
done; wait
$BENCH_PYTHON examples/st_bar_convergence/sweep.py          # reuses their logs, analyses, plots
```

Exit code 0 = all checks passed. Every measured number, the observed rates, the
per-case `stop_reason` and the execution host land in
[`convergence_report.json`](convergence_report.json); `sweep.py --plot-only`
re-renders [`plots/convergence.png`](plots/convergence.png) from it without
re-running anything. If `python3` has no matplotlib, the plot step is retried
automatically under `uv run --with matplotlib`.
