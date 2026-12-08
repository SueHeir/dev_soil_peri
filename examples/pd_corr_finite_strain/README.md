# Correspondence peridynamics finite-strain patch test

Homogeneous finite-strain validation gate for the non-ordinary state-based
(correspondence) peridynamics crate (`soil_peri_corr`) with compressible
neo-Hookean hyperelasticity, together with a small-strain comparison against
the ordinary state-based linear peridynamic solid (`soil_peri_state`).

A cubic block of material points (20 × 20 × 20, `dx = 1 mm`, `delta = m * dx`)
is deformed **affinely** (`y = F X`) across finite uniaxial stretch (confined
and unconfined, compression and tension up to 50% stretch), finite simple shear
(up to `gamma = 0.50`, capturing the quadratic Poynting normal stress
`sigma_11 = mu * gamma^2`), a 45° rigid-body rotation, and small-strain
deformations (`eps = 1e-5` and an `eps = 1e-2..1e-5` asymptotic ladder).

| | |
|---|---|
| **Evidence tier** | Analytical patch test against closed-form compressible neo-Hookean continuum mechanics, plus cross-model small-strain comparison against the LPS tier (`soil_peri_state`) |
| **Independent reference** | [`reference.py`](reference.py) — plain-Python implementation of the Bonet & Wood (2008) compressible neo-Hookean model and closed-form uniaxial/simple-shear Cauchy stress formulas, never calling the Rust crates |
| **Primary citations** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184; J. Bonet & R. D. Wood, *Nonlinear Continuum Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University Press (2008) |
| **Parallelism** | Single-process only (`--no-default-features`); asserted in the example |

## What is measured

At every family-complete (interior) material point `i`, `soil_peri_corr` computes
the nonlocal deformation gradient `F_i` and first Piola–Kirchhoff stress
`P_i = P(F_i)`, from which the Cauchy stress is formed as
`sigma_i = (1 / det(F_i)) * P_i * F_i^T`.

| Deformation family | Prescribed `F` | Analytic neo-Hookean Cauchy stress |
|---|---|---|
| Confined uniaxial stretch | `diag(lam1, 1, 1)`, `lam1 in {0.75, 1.25, 1.50}` | `s11 = (mu*(lam1^2 - 1) + lam*ln(lam1))/lam1`, `s22 = s33 = lam*ln(lam1)/lam1` |
| Unconfined uniaxial stretch | `diag(lam1, lam2, lam2)`, `lam1 in {0.80, 1.25, 1.50}`, `s22 = s33 = 0` | `s11 = mu*(lam1^2 - lam2^2)/J`, `s22 = s33 = 0` |
| Finite simple shear | `I + gamma * e_1 (x) e_2`, `gamma in {0.10, 0.25, 0.50}` | `s11 = mu*gamma^2` (Poynting), `s12 = s21 = mu*gamma`, others `0` |
| Rigid-body rotation | 45° rotation around `[1, 2, -1]/sqrt(6)` | `sigma = 0`, `W = 0` (frame indifference) |
| Small-strain LPS comparison | Hydrostatic, uniaxial, simple shear at `eps = 1e-5` (and `1e-2..1e-5` ladder) | `W_corr` vs `W_lps` (`soil_peri_state`) and classical linear elasticity |

## Checks and pre-stated pass bands

Every band is derived *before* the run and documented in [`verify.py`](verify.py).

| Check | Pre-stated band | What it tests |
|---|---|---|
| A — `F` recovery | `<= 1e-11` Fro | Algebraic exactness of `F = (sum w (y (x) xi) V) K^{-1}` on interior points |
| B — Finite uniaxial stretch | `<= 1e-10` rel | Confined & unconfined Cauchy stress, spatial uniformity, symmetry, energy, zero lateral traction across `nu in {0.0, 0.25, 0.30, 0.35}` |
| C — Finite simple shear | `<= 1e-10` rel | Full Cauchy tensor, quadratic Poynting normal stress `s11 = mu*gamma^2`, shear `s12 = mu*gamma`, zero components |
| D — Rigid-body rotation | `<= 1e-12` stress/E, `<= 1e-11` force | Frame indifference / objectivity under 45° finite rotation |
| E — Equilibrium & stabilisation | `<= 1e-10` deep force, `<= 1e-12` net force & stab diff | Deep-interior force cancellation, global momentum balance, invariance between `stabilisation_coeff = 0.1` and `0.0` |
| F1 — Small-strain hydrostatic vs LPS | `<= 1e-4` rel | `W_corr` vs `W_lps` and linear elasticity at `eps = 1e-5` |
| F2 — Small-strain shear/uniaxial vs LPS | `<= 1e-4` vs lin, `<= 2.0e-2` vs LPS at `m = 3` | Correspondence matches linear elasticity to `O(eps)`; LPS carries its known `O(1/m^2)` shear sphere-quadrature offset (~1.15% at `m = 3`) |
| F3 — `m`-convergence (corr vs LPS) | Monotone, `<= 2.0e-3` at `m = 4` | Small-strain simple-shear difference `|W_corr - W_lps|/W_lps` shrinks monotonically across `m = 2, 3, 4` |
| F4 — Asymptotic `O(eps)` convergence | Log-log slope in `[0.9, 1.1]` | `||sigma_corr - sigma_lin||_F / ||sigma_lin||_F` scales linearly with `eps` over `1e-2..1e-5` |

## Measured results

Recorded on `mini-2` (`Elizabeths-Mac-Mini-2`, `aarch64-apple-darwin`), release build (`--no-default-features --features precision-double`):

| Check | Measured | Band | Status |
|---|---|---|---|
| A — `F` recovery | `max ||F_i - F_exact||_F = 5.156e-15`, all valid | `<= 1.0e-11` | PASS |
| B — Finite uniaxial stretch | `max_cauchy_rel = 5.703e-14`, `spread = 5.875e-14`, `asym = 3.707e-31`, `energy = 5.811e-14`, `unconf_lat = 1.447e-14` | `<= 1.0e-10` | PASS |
| C — Finite simple shear | `max_cauchy_rel = 5.272e-14`, `poynting_rel = 5.285e-14`, `s12_rel = 5.269e-14`, `zero_comp_rel = 2.643e-15`, `energy_rel = 5.269e-14` | `<= 1.0e-10` | PASS |
| D — Rigid-body rotation | `||sigma||/E = 8.313e-16`, `|W|/E = 4.188e-18`, `f_deep_rel = 3.086e-15` | `<= 1e-12` / `1e-11` | PASS |
| E — Equilibrium & stabilisation | `f_deep_rel = 1.857e-14`, `f_net_rel = 1.524e-15`, `g=0.1 vs 0.0 diff = 0.000e+00` | `<= 1e-10` / `1e-12` | PASS |
| F1 — Small-strain hydrostatic vs LPS | `|W_corr - W_lps|/W_lps = 7.847e-06`, `|W_corr - W_lin|/W_lin = 7.847e-06` | `<= 1.0e-04` | PASS |
| F2 — Small-strain uniaxial/shear vs LPS (`m = 3`) | uniaxial `corr_vs_lin_sig = 1.111e-05`, `corr_vs_lps_W = 6.508e-03`; shear `corr_vs_lin_sig = 7.071e-06`, `corr_vs_lps_W = 1.158e-02` | `<= 1e-4` / `2.0e-2` | PASS |
| F3 — `m`-convergence (corr vs LPS, simple shear) | `m=2: 5.101e-02`, `m=3: 1.158e-02`, `m=4: 1.062e-03` (monotone) | `<= 2.0e-03` at `m = 4` | PASS |
| F4 — Asymptotic `O(eps)` convergence | uniaxial slope `0.9984`, shear slope `1.0000` | `[0.9, 1.1]` | PASS |

## Where this test is weak

- **Patch test only.** The affine deformation `y = F X` is prescribed rather than
  solved from boundary tractions or time integration. It verifies nonlocal
  kinematics (`K^{-1}`, `F`), the compressible neo-Hookean constitutive map,
  the correspondence force assembly, and small-strain reduction to LPS, but
  does **not** test dynamic equilibrium, boundary-collar tractions, or
  zero-energy-mode suppression under non-affine perturbations (which is a
  separate zero-energy-mode gate).
- **Single-process.** Runs with `--no-default-features` on one rank; multi-rank
  halo forwarding of `F` and `P K^{-1}` is not exercised here.
- **Interior points only for stress.** Boundary points have truncated families;
  under a homogeneous affine map `K^{-1}` still recovers `F` when `K` is
  invertible, but force equilibrium holds only in the deep interior because
  free-surface points carry unbalanced boundary tractions.
- **Shared constitutive formula.** The analytic reference is the exact
  continuum Bonet & Wood neo-Hookean model implemented independently in Python;
  it tests agreement with that continuum model rather than experimental data or
  an external finite-element solver.

## Running it

```bash
python3 examples/pd_corr_finite_strain/verify.py
```

Exit code `0` means all checks passed. Measured numbers are written to
`examples/pd_corr_finite_strain/out/finite_strain_report.json` and raw logs to
`examples/pd_corr_finite_strain/out/run_*.log`.
