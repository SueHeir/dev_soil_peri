# Correspondence peridynamics: 50% uniaxial compression, random zero-energy stabilisation, objectivity & LPS limit

End-to-end validation gate for the non-ordinary state-based (correspondence)
peridynamics tier (`soil_peri_corr`, `CorrespondenceDefaultPlugins`) with
compressible neo-Hookean hyperelasticity and non-affine zero-energy-mode
stabilisation.

| | |
|---|---|
| **Evidence tier** | Analytical boundary-value convergence study against closed-form Bonet & Wood (2008) finite-strain uniaxial compression, plus random-perturbation zero-energy stability, superposed rigid-rotation objectivity, and cross-model small-strain comparison against `soil_peri_state` (LPS) |
| **Independent reference** | Plain-Python compressible neo-Hookean solver in [`sweep.py`](sweep.py) (never calling Rust) |
| **Primary citations** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184; J. Bonet & R. D. Wood, *Nonlinear Continuum Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University Press (2008); F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu, *Convergence, adaptive refinement, and scaling in 1D peridynamics*, **Int. J. Numer. Meth. Engng 77** (2009) 852–877; D. J. Littlewood, *Proc. ASME IMECE2010*, IMECE2010-40621 (2010) 209–217; S. A. Silling, *Stability of peridynamic correspondence material models and their particle discretizations*, **Comput. Methods Appl. Mech. Engrg. 322** (2017) 42–57 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`); asserted in `main.rs` |
| **Latest run hosts** | `macos-arm64-a`, `macos-arm64-b` (`aarch64-apple-darwin`) |

## What is tested

1. **Large unconfined uniaxial compression to 50% strain (`λ₁ = 0.50`) with `δ`- and `m`-convergence:**
   A free-standing 3-D bar (`L = 24 mm`, `H = W = 12 mm`, `E = 1 GPa`, `ν = 0.30`,
   `ρ = 1200 kg/m³`, `g = 0.1`) is compressed incrementally in 5 stages
   (`λ₁ = 0.90, 0.80, 0.70, 0.60, 0.50`) by prescribing **only the axial
   coordinate** in end collars of thickness `δ` and relaxing each stage via
   quenched dynamics (QuickMin). All lateral faces are traction free and lateral
   collar degrees of freedom are unconstrained, so the finite lateral expansion
   (`λ₂,exact = 1.21077`, +21.1%), the interior Cauchy stress (`σ₁₁,exact = −638.05 MPa`,
   23.2% clear of linear elasticity's `−500 MPa`), and the collar first
   Piola–Kirchhoff stress (`P₁₁,exact = −935.35 MPa`) are emergent predictions.
2. **Random-perturbation zero-energy-mode test:**
   A 3-D periodic `12 × 12 × 12` cubic lattice (`Δx = 1 mm`, `δ = 3 mm`) is
   perturbed with a deterministic seeded random displacement (`±10⁻⁷ m`) and
   velocity (`±0.10 m/s`, zero-mean) and integrated explicitly for `30 μs`
   (`1500` steps at `Δt = 2×10⁻⁸ s`) with `g = 0.0` (unstabilised) vs `g = 0.1`
   (stabilised).
3. **Rigid-rotation objectivity under 50% compression + non-affine perturbation:**
   Checks pure 53° 3-D rigid rotation (`σ = 0`, `W = 0`, `f = 0`) and superposed
   53° rigid rotation on a 50%-compressed, non-affinely perturbed block so both
   `T_corr` and `T_stab` are active, verifying `F → Q F`, `P → Q P`,
   `σ → Q σ Qᵀ`, `W → W`, and `f → Q f`.
4. **Small-strain bar comparison with ordinary state-based LPS (`soil_peri_state`):**
   Runs the same free-standing bar (`Δx = 0.8 mm`, `δ = 2.4 mm`, `m = 3`) at
   small compression (`ε = −10⁻⁴`) under `CorrespondenceDefaultPlugins` and
   `StateBasedDefaultPlugins`.

![50% uniaxial compression and convergence ladders](plots/uniaxial_50pct_convergence.png)

![Random-perturbation zero-energy-mode stabilisation](plots/random_zem_stabilisation.png)

## Measured results and pass bands

Every pass band is stated in [`sweep.py`](sweep.py) before running.

| Check | Pre-stated band | Measured (`macos-arm64-a` / `macos-arm64-b`, `aarch64-apple-darwin`) | Status |
|---|---|---|---|
| A — Relaxation & balance (all 5 rungs) | `resid_rel ≤ 1e-2`, `r_bal ≤ 2e-2`, `valid == nlocal` | `max resid_rel = 6.31e-4`, `max r_bal = 4.01e-15`, all points valid | **PASS** |
| B — 50% uniaxial compression (`δ = 1.8 mm`, `m = 3`) | `\|λ₂ − λ₂,ex\| ≤ 1e-2`, `σ₁₁` rel `≤ 3%`, `P₁₁` collar rel `≤ 5%`, `L₂ ≤ 3%`, nonlin sep `≥ 15%` | `λ₂ = 1.21541` vs `1.21077` (`0.00465`), `σ₁₁` rel `1.58%`, `P₁₁` collar rel `1.92%`, `L₂ = 1.57%`, nonlin sep `23.2%` | **PASS** |
| C — `δ`-convergence (`m = 3`, `δ = 3.6, 2.4, 1.8 mm`) | monotone `L₂` decrease, `rate_L2 ∈ [0.5, 3.0]` | `L₂`: `3.21% → 2.61% → 1.57%` (rate **1.00**); `P₁₁` collar: `4.40% → 2.64% → 1.92%` (rate **1.20**); `λ₂` err: `8.33e-3 → 7.75e-3 → 4.65e-3` (rate **0.80**) | **PASS** |
| D — `m`-convergence (`δ = 2.4 mm`, `m = 2, 3, 4`) | monotone self-diff, `self_rate ≥ 0.8`, plateau within `2×` | `L₂` plateau `3.17%, 2.61%, 2.36%`; profile self-diff `2.856e-3 → 8.425e-4` (self-rate **3.01**) | **PASS** |
| E — Random zero-energy-mode test | `g=0` grows `≥ 5×`; `g=0.1` bounded `≤ 3×` init and `≤ 0.25×` of `g=0`, `com_vel ≤ 1e-10` | `g=0`: `u_rms` grows **27.42×**, `z_rms` grows **25.00×**; `g=0.1`: `u_rms` max **1.36×** (final **1.04×**), `z_rms` max **1.30×** (final **0.99×**), final ratio `0.0378` (26.4× suppression), `com_vel = 5.13e-15 m/s` | **PASS** |
| F — Rigid-rotation objectivity (50% + non-affine) | pure `≤ 1e-12/1e-11`; superposed `F,P,σ,W ≤ 1e-11`, `force ≤ 1e-10` | pure `σ 4.19e-15`, `W 1.71e-16`, `f 1.71e-12`; superposed `F 1.40e-15`, `P 5.88e-15`, `σ 1.03e-14`, `W 4.85e-15`, `force 2.58e-15` | **PASS** |
| G — Small-strain bar vs `soil_peri_state` (`ε = −10⁻⁴`) | `resid ≤ 1e-2`, `\|ν − 0.30\| ≤ 0.02`, `\|ν_corr − ν_lps\| ≤ 0.02`, profile diff `≤ 2%` | `ν_corr = 0.3061`, `ν_lps = 0.3082` (`Δν = 0.0021`), profile diff `0.86%`, `resid ≤ 2.4e-10` | **PASS** |

## Where this test is weak

- **Three rungs per convergence ladder** is the minimum needed to fit a rate and
  gives no redundancy against an outlier rung.
- **No fracture or bond breakage** is exercised; all bonds remain intact
  (`valid == nlocal`) throughout 50% compression.
- **Random zero-energy test is on a periodic cubic lattice** around the
  undeformed state; boundary-nucleated zero-energy modes on free surfaces or
  irregular clouds are not tested by Check E (though Check A–D run with free
  lateral surfaces at `g = 0.1` without hourglassing).
- **Single-process only.** Multi-rank halo forwarding of `PeriCorrAtom` is
  gated separately in [`pd_corr_mpi_invariance`](../pd_corr_mpi_invariance).
- **Analytical continuum reference** (Bonet & Wood compressible neo-Hookean),
  not an external finite-element solver or physical experiment.

## Running it

```bash
python3 examples/pd_corr_uniaxial_compression/sweep.py
python3 examples/pd_corr_uniaxial_compression/sweep.py --plot-only
```

Exit code `0` means all 7 gates passed. Committed results live in
[`compression_report.json`](compression_report.json) and `plots/`.
