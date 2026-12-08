# General 9-Constant Orthotropic Correspondence Peridynamics: Patch, Off-Axis Uniaxial Strip & Convergence

End-to-end validation gate for the general 9-constant orthotropic elasticity
constitutive law (`soil_peri_corr::Orthotropic`, built-in `law = "orthotropic"` in
`PeriCorrPlugin`'s `ConstitutiveLawRegistry`) evaluated with a per-point
right-handed orthonormal material frame `(PeriCorrAtom::direction,
PeriCorrAtom::direction2)` (`d₃ = d₁ × d₂`).

| | |
|---|---|
| **Evidence tier** | Analytical validation against 3-D orthotropic continuum elasticity, 6×6 Bond stiffness transformation `M(Q) C M(Q)ᵀ`, and closed-form off-axis uniaxial tension with `δ`- and `m`-convergence ladders |
| **Independent reference** | Plain-Python 3-D orthotropic compliance/stiffness solver and Bond transformation in [`sweep.py`](sweep.py) (standard library only, never calling Rust) |
| **Primary citations** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88**(2) (2007) 151–184; S. A. Silling, *Comput. Methods Appl. Mech. Engrg.* **322** (2017) 42–57; R. M. Jones, *Mechanics of Composite Materials* (2nd ed.), Taylor & Francis (1999); B. M. Lempriere, *Poisson's ratio in orthotropic materials*, **AIAA J. 6**(11) (1968) 2226–2227; T. C. T. Ting, *Anisotropic Elasticity*, Oxford University Press (1996); F. Bobaru, M. Yang, L. F. Alves, S. A. Silling, E. Askari & J. Xu, **Int. J. Numer. Meth. Engng. 77** (2009) 852–877 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`); asserted in `main.rs` |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `arm64` / `Darwin`) |

## What is tested

Material parameters: a strongly orthotropic 9-constant solid with three distinct
Young's moduli, three distinct Poisson's ratios, and three distinct shear moduli
(`E₁ = 120 GPa`, `E₂ = 24 GPa`, `E₃ = 10 GPa`, `ν₁₂ = 0.28`, `ν₁₃ = 0.32`,
`ν₂₃ = 0.40`, `G₁₂ = 7.5 GPa`, `G₁₃ = 5.0 GPa`, `G₂₃ = 3.0 GPa`,
`ρ = 1600 kg/m³`). All three central-force Cauchy relations are violated
(`|C₁₂ − C₆₆|/C₁₂ = 15.3%`, `|C₁₃ − C₅₅|/C₅₅ = 4.3%`,
`|C₂₃ − C₄₄|/C₂₃ = 35.2%`), lifting the bond-based restriction.

1. **3-D homogeneous affine patch test (`16 × 16 × 16` block, `Δx = 1 mm`, `δ = 3 mm`):**
   Recovers the full 6×6 Voigt stiffness matrix across 6 orientations — aligned
   (`0°`), in-plane off-axis (`15°, 30°, 45°, 60°`), and a general 3-D oblique
   frame (`d₁ = [1, 2, 1]`, `d₂ = [−2, 1, 1]`, Gram–Schmidt orthonormalised) —
   comparing against the independent Bond transformation `M(Q) C_local M(Q)ᵀ`
   and recovering all 9 engineering constants from `S = C(0°)⁻¹`.
2. **Spatially varying orthonormal frame field & finite-strain objectivity:**
   Prescribes a smoothly rotating frame `(d₁(x), d₂(x))` (`0° → 90°` along `x`)
   via `set_corr_frame_field`, verifying pointwise PK1 stress and global
   Newton-3rd-law momentum conservation, plus 53° 3-D superposed rigid-rotation
   objectivity (with non-affine perturbation so both `T_corr` and `T_stab` are
   active) and material frame equivariance `P(Q F Qᵀ, Q d₁, Q d₂) = Q P Qᵀ`.
3. **Off-axis free-standing 3-D uniaxial tension strip (`θ ∈ {0°, 30°, 45°, 60°, 90°}`):**
   A free-standing bar (`24 × 9.6 × 9.6 mm`, `ε = 10⁻⁴`, `g = 0.1`) loaded via
   `CorrespondenceDefaultPlugins` + `SyncTimestepPlugin` + `AxialCollarPlugin` +
   `QuickminPlugin` with **only** the axial coordinate `u_x` prescribed in end
   collars of thickness `δ`. Both distinct lateral contractions (`ν_xy(θ) ≠ ν_xz(θ)`)
   and the off-axis extension-shear coupling (`η_{xy,x}(θ)`) emerge purely from
   the 9-constant constitutive response.
4. **`δ`-convergence ladder (`θ = 30°`, fixed `m = 3`, `δ ∈ {3.6, 2.4, 1.8} mm`):**
   Monotone `O(δ)` convergence of gauge displacement `L₂` error and collar
   apparent modulus toward the classical 3-D orthotropic continuum solution.
5. **`m`-convergence ladder (`θ = 30°`, fixed `δ = 2.4 mm`, `m ∈ {2, 3, 4}`):**
   Monotone self-convergence of the centerline shear profile `u_y(x)` and a
   bounded finite-`δ` nonlocal plateau.

![9-constant orthotropic correspondence validation and convergence](plots/orthotropic_validation.png)

## Measured results and pass bands

Every pass band is stated in [`sweep.py`](sweep.py) before running.

| Check | Pre-stated band | Measured (`mini-1`, `arm64` / `Darwin`) | Status |
|---|---|---|---|
| A1 — Patch 6×6 stiffness vs Bond rotation (6 orientations incl. 3-D oblique) | `C_rel ≤ 1e-4`, `F_err ≤ 1e-12`, `force ≤ 1e-8 N` | `max_C_rel = 1.504e-6`, `max_F_err = 9.021e-16`, `max_force = 8.693e-12 N` | **PASS** |
| A2 — All 9 engineering constants recovered & Cauchy relations lifted | `max_rel ≤ 1e-4`, non-Cauchy `> (10%, 3%, 25%)` | `max_9const_rel = 1.688e-6`, non-Cauchy `(15.3%, 4.3%, 35.2%)` | **PASS** |
| B1 — Spatially varying orthonormal frame `(d₁(x), d₂(x))` & momentum | `pk1_rel ≤ 1e-4`, `momentum_rel ≤ 1e-12` | `pk1_rel = 3.250e-9`, `momentum_rel = 1.051e-16` | **PASS** |
| B2 — Finite-strain 3-D objectivity (active `T_stab`) & equivariance | `F, P, force ≤ 1e-10`, `equiv_P ≤ 1e-11` | `F = 4.78e-16`, `P = 3.62e-15`, `force = 6.84e-13`, `equiv_P = 1.43e-15` | **PASS** |
| C1 — Relaxation, force balance & validity (all 9 bar runs) | `valid == nlocal`, `resid_rel ≤ 1e-2`, `r_bal ≤ 2e-2` | `all_valid = True`, `max_resid_rel = 1.091e-3`, `max_r_bal = 1.951e-6` | **PASS** |
| D1 — Off-axis uniaxial strip (`0°..90°`, `δ = 2.4 mm`, `m = 3`) | `E_int ≤ 3%`, `Δν_xy, Δν_xz ≤ 0.025`, `Δη ≤ 0.05`, `L₂ ≤ 5%`, `\|ν_xy−ν_xz\|(0°) ≥ 0.02`, `\|η(30°)\| > 0.3` | `max_E_int = 0.25%`, `max_Δν_xy = 0.0008`, `max_Δν_xz = 0.0026`, `max_Δη = 0.0009`, `max_L₂ = 2.55%`, `\|ν_xy−ν_xz\|(0°) = 0.0382`, `\|η(30°)\| = 1.002` | **PASS** |
| E1 — `δ`-convergence at `θ = 30°` (`m = 3`, `δ = 3.6, 2.4, 1.8 mm`) | monotone `L₂` & `E_col`, `rate_L2 ∈ [0.5, 3.0]`, finest `E_int ≤ 2%`, `L₂ ≤ 3%` | `L₂`: `3.61% → 2.29% → 1.21%` (rate **1.55**); `E_col`: `3.62% → 2.18% → 1.73%` (rate **1.08**); finest `E_int = 0.52%` | **PASS** |
| F1 — `m`-convergence at `θ = 30°` (`δ = 2.4 mm`, `m = 2, 3, 4`) | monotone self-diff, `self_rate ≥ 0.8`, plateau ratio `≤ 2.0` | `L₂` plateau `2.88%, 2.29%, 2.03%` (ratio **1.42**); `u_y(x)` self-diff `7.526e-3 → 2.421e-3` (rate **2.80**) | **PASS** |

## Where this test is weak

- **Three rungs per convergence ladder** is the minimum needed to fit a
  log-log convergence rate and provides no redundancy against an outlier rung.
- **Small-strain linear regime for the uniaxial BVP (`ε = 10⁻⁴`).** While
  `Orthotropic` is formulated in Green–Lagrange strain `E = ½(Fᵀ F − I)` and
  verified for objectivity at finite strain (`~10%`) in Check B2, the Saint
  Venant–Kirchhoff potential is known to lose ellipticity under large
  compressive stretches; large-strain orthotropic hyperelasticity (e.g.
  polyconvex Holzapfel–Gasser–Ogden invariants) is not tested here.
- **No fracture or bond breakage** is exercised; all bonds remain intact
  (`valid == nlocal`) throughout every run.
- **Single-process only.** Multi-rank MPI halo forwarding of the second frame
  column `PeriCorrAtom::direction2` (which carries `#[forward]`) is not
  explicitly exercised by this gate and should be covered by a dedicated
  multi-rank MPI invariance check.
- **Analytical continuum reference** (classical 3-D orthotropic elasticity),
  not an external finite-element solver or physical experiment.

## Running it

```bash
python3 examples/pd_corr_orthotropic/sweep.py
python3 examples/pd_corr_orthotropic/sweep.py --plot-only
```

Exit code `0` means all 8 gates passed. Committed results live in
[`orthotropic_report.json`](orthotropic_report.json) and `plots/`.
