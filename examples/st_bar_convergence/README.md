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

Grid: L = 24 mm, H = W = 12 mm, Δx ∈ {1.2, 0.8, 0.6, 0.4} mm (δ/H ∈ {0.30,
0.20, 0.15, 0.10} at m = 3), ε = 1e-4, E = 200 GPa, ρ = 7850 kg/m³. Quadrature
options: `influence = inverse_length`, `partial_volume = linear`,
`weighted_volume = discrete`, `surface_correction = directional`.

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

## Lateral free-surface treatment evaluation

Under `weighted_volume = "discrete"` with scalar `surface_correction = "energy"`,
Check C previously failed at `+12.12%` (`δ/H = 0.15`, scaling as `+0.80 δ/H` and
still `+8.50%` at `δ/H = 0.10`). At a lateral free surface (`y = 0` or `y = H`),
the truncated horizon removes a spherical cap predominantly along the surface
normal (`ξ_y²`), so dividing by the scalar truncated `m_i` over-weights
tangential axial bonds (`Σ ω ξ_x² w_j V_j / m_i = 0.363` on a face, `0.369` one
layer in, `0.397` on an edge, `0.416` one layer inside an edge vs `1/3` in the
bulk). Under uniaxial tension this inflates the skin dilatation `θ_i`, and the
scalar deviatoric energy factor (`g_dev = 1.074` on a face, `1.287` on an edge)
amplifies those same axial bonds further.

Evaluated alternatives at `Δx = 0.8 mm`, `δ = 2.4 mm`, `m = 3` (`δ/H = 0.20`,
`ν = 0.30`, `macos-arm64-a`/`macos-arm64-b`, `aarch64-apple-darwin`):

| treatment | `E_collar/E_in − 1` | `ν_meas` (`ν − 0.30`) | `L₂` error | assessment |
|---|---|---|---|---|
| `discrete` + `energy` (scalar) | `+15.88%` | `0.30752` (`+0.0075`) | `2.23e-2` | lateral skin over-stiffening (`+8.50%` still at `δ/H = 0.10`) |
| `discrete` + `none` | `+13.56%` | `0.30980` (`+0.0098`) | `2.41e-2` | removes `g_dev` amplification only; truncated-`m_i` anisotropy remains |
| `analytic` + `energy` | `+25.97%` | `0.32842` (`+0.0284`) | `4.72e-2` | fails both Check C and Check D |
| `analytic` + `none` | `−1.54%` | `0.30571` (`+0.0057`) | `1.43e-2` | fortuitous cancellation at `m = 3, δ/H = 0.20`; bulk has `m_bulk/m_ana = +6.22%`, so `δ/H → 0` converges outside the `5%` band |
| lateral fictitious layer | — | — | — | kinematic linear extrapolation creates a zero-energy mode for uniform lateral strain; traction-free Neumann extrapolation injects `ν` into the BC, violating the premise that `ν` is an emergent prediction |
| **`discrete` + `directional`** | **`+5.10%`** | **`0.30158` (`+0.0016`)** | `2.87e-2` | solves `Σ ω (c·n²) ξ_a² w_j V_j = m_bulk/3` per point (`c ≡ [1,1,1]` in the interior, strictly variational and pairwise symmetric); drops to **`+4.13%`** at `δ/H = 0.15` and **`+3.22%`** at `δ/H = 0.10` |

## Latest committed run (Mac minis: `macos-arm64-a`, `macos-arm64-b`, `aarch64-apple-darwin`)

![Convergence summary](plots/convergence.png)

- **A/B (relaxation & reaction balance):** **PASS** across all 8 distinct cases (`resid_rel` = `2.2e-11`–`1.1e-8`, reaction balance `3.1e-12`–`1.1e-8`).
- **C (Young's modulus from collar reaction):** **PASS** — at the finest δ (`1.2 mm`, `δ/H = 0.10`, `m = 3`), `E_collar = 2.064e11 Pa` vs `E_in = 2.000e11 Pa` (`+3.22%`, band `5%`). Across the 4-rung δ-ladder (`δ = 3.6, 2.4, 1.8, 1.2 mm`, `H = 12 mm`), `E_collar/E_in − 1` decreases monotonically (`+7.30% → +5.10% → +4.13% → +3.22%`; observed rate **0.746**, approaching the `+1.48%` discrete `m = 3` cubic-lattice bulk quadrature offset).
- **D/E (Poisson's ratio):** **PASS** — finest δ gives `ν_meas = 0.3003` vs `0.3000` (`+0.0003`); the mid-resolution ν-sweep recovers `0.0924` (input `0.10`), `0.3016` (input `0.30`), and `0.3544` (input `0.35`, `0.1044` clear of `1/4`).
- **F (δ-convergence, 4 rungs, `m = 3`):** **PASS** — monotone L2 error `4.695e-2 → 2.872e-2 → 2.071e-2 → 1.334e-2`, observed rate **1.145** (band `[0.8, 2.5]`); `E_collar`-error rate **0.746**.
- **G (m-convergence, `δ = 2.4 mm`):** **PASS** — profile self-difference `4.160e-3 → 1.675e-3`, observed self-convergence rate **2.244** (band `≥ 0.8`); analytic L2 error plateaus at `3.449e-2, 2.872e-2, 2.717e-2`.

## Where this test is weak

- **Three rungs on the m-ladder** is the minimum for a self-convergence rate
  (the δ-ladder now has four rungs, `δ/H = 0.30..0.10`).
- Equilibrium comes from **quenched dynamics, not a linear solve**, so
  "converged" means "residual below band A". A case that hits its wall-clock
  cap is recorded **WITHHELD**, and the sweep fails, because every case is needed
  by a check.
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

`--check --smoke` is what CI runs: without the finest rung of the δ-ladder
(`δ = 1.2 mm`), which takes longer than all other cases together. C, D and F then use
the first three rungs. The full suite (`examples/ci_validation.py --suite full`) and
the sweep itself run all four.

The three groups can be run as concurrent jobs and merged, which is how the
committed numbers were produced:

```bash
for g in delta m nu; do
  $BENCH_PYTHON examples/st_bar_convergence/sweep.py --group $g &
done; wait
$BENCH_PYTHON examples/st_bar_convergence/sweep.py          # reuses their logs, analyses, plots
```

Exit code 0 = all checks passed. Every measured number, the observed rates, the
per-case `stop_reason` and the execution host land in
[`convergence_report.json`](convergence_report.json); `sweep.py --plot-only`
re-renders [`plots/convergence.png`](plots/convergence.png) from it without
re-running anything. If `python3` has no matplotlib, the plot step is retried
automatically under `uv run --with matplotlib`.

`sweep.py --check` is the verification mode CI uses
(`examples/ci_validation.py` passes it): every case is run fresh (no log
reuse unless `--reuse` is given), every gate is applied with the same exit
code, but the report goes to the gitignored `out/check/convergence_report.json`
and no plot is rendered, so the committed report and plot are never rewritten.
Use the plain form only when you intend to regenerate the committed artifacts.
