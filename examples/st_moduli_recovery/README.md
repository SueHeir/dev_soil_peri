# State-based moduli recovery (homogeneous deformation patch test)

**Gate 1 of the ordinary state-based tier.** A cubic block of material points is
deformed **affinely** by three homogeneous small strains, and the bulk and shear
moduli are recovered from the measured peridynamic strain-energy density. The
point of the gate is that they come out *independently*: the shipped bond-based
tier carries a pairwise bond force, which pins Poisson's ratio at exactly ν = ¼
for every material, and the ordinary state-based model of Silling, Epton,
Weckner, Xu & Askari removes that restriction.

| | |
|---|---|
| **Evidence tier** | Analytic patch test against classical linear elasticity, cross-checked against an independently coded quadrature |
| **Independent reference** | [`lps_quadrature.py`](lps_quadrature.py) — a separate plain-Python implementation of the same two lattice integrals, written from the 2007 definitions, which never calls the Rust crate |
| **Primary citation** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184, doi:[10.1007/s10659-007-9125-1](https://doi.org/10.1007/s10659-007-9125-1) |
| **Parallelism** | Single-process only (`--no-default-features`); asserted in the example, not merely assumed |

## What is measured

The LPS energy is built from two geometric quantities per point,

```text
θ    = (3/m) Σ_j ω(|ξ|) |ξ| e  w_j V_j          (dilatation)
dev  = (1/m) Σ_j ω(|ξ|) (e − θ|ξ|/3)²  w_j V_j  (deviatoric response)
W    = K θ²/2  +  (15 μ/2) dev
```

Matching that against the classical `W = K (tr ε)²/2 + μ ε^d : ε^d` recovers the
moduli, one per load case:

| load case | strain | what it isolates |
|---|---|---|
| `hydrostatic` | `ε I` | `ε^d = 0` ⟹ `K_rec = 2 W_pd / (tr ε)²` |
| `shear_xy` | `ε_xy = ε_yx = ε` | `tr ε = 0` ⟹ `μ_rec = W_pd / (ε^d : ε^d)` |
| `uniaxial_x` | `diag(ε,0,0)` | both terms active — consistency check |

## Checks and pass bands

Every band is derived *before* the run and stated in
[`verify.py`](verify.py)'s docstring. None is a number chosen to fit an output.

| check | band | why that band |
|---|---|---|
| A — independent quadrature | 1e-8 (normalised by ε, ε²) | solver vs `lps_quadrature.py` (`response_exact`, finite affine deformation) on the same lattice integrals; set above the ~1.4e-10 f64 coordinate-rounding floor |
| B — dilatation | 1e-6 (`\|θ − tr ε\|/ε`) | with `weighted_volume = "discrete"` the linearised dilatation is algebraically exact, while finite affine deformation introduces an O(ε²) offset (~5e-7 at ε = 1e-6) |
| C — bulk modulus | 1e-8 rel | under `ε I` the extension is `e = ε\|ξ\|` exactly, so `e^d ≡ 0` and there is no quadrature error; band is 2× the floating-point floor of A |
| D — shear modulus | 2.0e-2 rel at m = 3 | the one-point quadrature error of the sphere average `⟨(n_a n_b)²⟩ = 1/15` on a cubic lattice, which `lps_quadrature.py` predicts as **−1.1449e-2** at m = 3; the measured value must reproduce that prediction to 1e-6 |
| E — ν-independence | 1e-10 rel | the LPS geometric response is ν-independent by construction, so this is the check that `K` and `μ` really are decoupled |
| F — linear patch test | 1e-9 N absolute (deep interior) | residual force under an affine deformation on points whose entire family is family-complete; coordinate cancellation `e = \|ξ+η\| − \|ξ\|` produces a fixed absolute floor `~2.6e-10 N` independent of ε |
| G — m-convergence | monotone, ≤ 2.0e-3 at m = 4 | the shear quadrature error must shrink with m (predicted −1.06e-3 at m = 4) |
| H — patch residual scaling | slope ≤ −0.8 over ε ∈ [1e-6, 1e-3] | log-log slope of `\|F\|_deep / F_scale` vs ε separates rounding (slope −1) from a real force-assembly asymmetry (slope 0) |

ν is swept over **0.0, 0.1, 0.25, 0.35** at m = δ/Δx = 3; check G adds an
m = 2, 3, 4 ladder at ν = 0.3.

## Where this test is weak

- It is a **patch test**: the deformation is imposed, not solved for. It
  exercises the constitutive model and the `t_ij + t_ji` force assembly but
  **not** equilibrium, **not** the boundary treatment and **not** time
  integration. Those are [`st_bar_convergence`](../st_bar_convergence)'s job.
- **Single-process.** No multi-rank result is claimed. `soil_peri_state` registers
  the extra mid-step ghost exchange a state-based material needs
  (`state_ghost_sync`) and marks its columns `#[forward]`, but that is a design,
  not a validated claim.
- **Surface points are reported, not gated.** The surface correction is judged
  here only by the range of its factors and by the fact that it leaves the
  interior at exactly 1. A free-surface convergence study is not done.
- The reference is the classical continuum limit and a second implementation of
  the *same* discretisation — not an independent peridynamic code and not an
  experiment. It therefore cannot catch an error shared by both
  implementations of the model's definition.

## Running it

```bash
$BENCH_PYTHON examples/st_moduli_recovery/verify.py
```

Exit code 0 = all checks passed. The verifier writes every measured number to
`out/moduli_report.json` and each run's raw log to `out/run_*.log`.
