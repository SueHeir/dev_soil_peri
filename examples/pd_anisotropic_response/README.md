# Anisotropic Peridynamics: Correspondence TI, Per-Point Direction Field, and Wave Speeds

Validation gate covering direction-dependent material response in both
**correspondence state-based peridynamics** (`soil_peri_corr` with
`TransverselyIsotropic` Saint-Venant–Kirchhoff hyperelasticity) and
**anisotropic bond-based peridynamics** (`soil_peri_aniso`), with a **per-point
material direction field** (`PeriCorrAtom::direction` and
`PeriAnisoAtom::direction`) that can vary spatially through a body.

| | |
|---|---|
| **Evidence tier** | Analytical validation against 3-D transversely isotropic continuum elasticity, Bond 6×6 stiffness transformation, and the Christoffel elastic plane-wave equation, cross-checked against an independent plain-Python discrete cubic-lattice bond sum |
| **Independent reference** | Closed-form 3-D TI stiffness/compliance, Bond rotation `M(Q) C M(Q)^T`, Christoffel eigenvalue solver, and independent cubic-lattice bond sum in [`verify.py`](verify.py) |
| **Primary citations** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *J. Elasticity* **88**(2) (2007) 151–184; S. A. Silling, *Comput. Methods Appl. Mech. Engrg.* **322** (2017) 42–57; J. Xu, A. Askari, O. Weckner & S. Silling, *J. Aerospace Eng.* **21**(3) (2008) 187–195; E. Oterkus & E. Madenci, *J. Mech. Mater. Struct.* **7**(1) (2012) 45–84; A. J. M. Spencer (1984), *Continuum Theory of the Mechanics of Fibre-Reinforced Composites*, Springer; T. C. T. Ting (1996), *Anisotropic Elasticity*, Oxford University Press |
| **Parallelism** | Single-process (`--no-default-features`); asserted in the driver |

![Elastic wave speeds along, across, and at 45° to the symmetry axis](plots/wave_speeds.png)

*Left: dynamic standing-wave speeds for the 5-constant non-Cauchy transversely
isotropic correspondence model (`soil_peri_corr`, `g = 0.05`) vs classical
Christoffel analytic speeds along the axis, across the axis, and at 45°
(quasi-longitudinal). Center: bond-family smooth law (`soil_peri_aniso`,
`m = 3.015`) vs discrete-lattice and continuum integral speeds. Right:
normalized standing-wave mode traces `a(t)/A` along and across the symmetry
axis (solid: `soil_peri_corr`, dashed: analytic `cos(c k t)`).*

![Spatially varying per-point direction field response](plots/spatially_varying_field.png)

*Response of a 3-D bar with a smoothly rotating per-point direction field
`d(x) = [cos θ(x), 0, sin θ(x)]` (`θ: 0° → 90°`) under uniform axial strain
`ε_xx = 1e-6`. Left: `soil_peri_corr` local PK1 stress components `σ_xx`, `σ_xz`
match the exact local rotated TI tensor at every interior point. Right:
`soil_peri_aniso` local strain-energy density `W(x)` matches the independent
nonlocal bond sum (`max_rel = 1.07e-9`) while conserving global linear momentum
to machine precision (`1.11e-15`).*

## Checks, pass bands, and measured results

Measured on `Elizabeths-Mac-Mini-2` (`arm64` / Darwin) via `verify.py`:

| check | band | measured | status |
|---|---|---|---|
| A1 — `soil_peri_corr` TI 6×6 stiffness recovery (`d = z`, non-Cauchy composite) | ≤ 1e-5 rel (Frob) | `1.508e-06` | PASS |
| A2 — `soil_peri_corr` 5 engineering constants `(E_a, E_t, ν_a, ν_t, G_a)` | ≤ 1e-4 rel | `1.908e-06` | PASS |
| A3 — `soil_peri_corr` deformation gradient `F` exactness | ≤ 1e-12 | `1.729e-15` | PASS |
| A4 — `soil_peri_corr` deep-interior linear patch-test force residual | ≤ 1e-8 N | `3.212e-11 N` | PASS |
| A5 — bond-family achievable set honesty check | target non-Cauchy; smooth Cauchy = 0 | `\|C12-C66\|/C12 = 0.278`, `E_a/E_t = 14.0 > 4.5`; smooth Cauchy `0.00e+00` | PASS |
| B1 — `soil_peri_corr` rotated axes (`0°, 30°, 45°, 60°, [1,2,3]`) vs `M(Q) C M(Q)^T` | ≤ 1e-4 rel | `1.507e-06` | PASS |
| C1 — `soil_peri_corr` spatially varying `d(x)` local stress (`n = 72` interior points) | ≤ 1e-4 rel | `3.215e-06` | PASS |
| C2 — `soil_peri_aniso` spatially varying `d(x)` energy density (`n_x = 18` planes) | ≤ 1e-4 rel, strict monotone | `1.069e-09`, `monotone=True` | PASS |
| C3 — `soil_peri_aniso` spatially varying `d(x)` global momentum balance | ≤ 1e-12 (Newton 3rd law) | `1.112e-15` | PASS |
| D — `soil_peri_corr` L-wave along axis (`√(C_33/ρ)`) | ≤ 5.0% rel, `R² ≥ 0.999` | `9307.4` vs `9456.0 m/s` (`1.57%`, `R²=1.00000`) | PASS |
| D — `soil_peri_corr` L-wave across axis (`√(C_11/ρ)`) | ≤ 5.0% rel, `R² ≥ 0.999` | `2723.1` vs `2748.6 m/s` (`0.93%`, `R²=1.00000`) | PASS |
| D — `soil_peri_corr` T-wave along axis (`√(C_44/ρ)`) | ≤ 5.0% rel, `R² ≥ 0.999` | `1769.0` vs `1767.8 m/s` (`0.07%`, `R²=1.00000`) | PASS |
| D — `soil_peri_corr` SH-wave across axis (`√(C_66/ρ)`) | ≤ 5.0% rel, `R² ≥ 0.999` | `1505.1` vs `1494.0 m/s` (`0.74%`, `R²=1.00000`) | PASS |
| D — `soil_peri_corr` qL-wave at 45° (Christoffel eigenvalue) | ≤ 5.0% rel, `R² ≥ 0.999` | `6716.5` vs `6820.0 m/s` (`1.52%`, `R²=1.00000`) | PASS |
| D — `soil_peri_aniso` L-wave along axis | ≤ 1.0% disc, ≤ quad+1% cont | `2244.4` vs `2254.5` (`0.44%`), cont `2258.1` (`0.61%`) | PASS |
| D — `soil_peri_aniso` L-wave across axis | ≤ 1.0% disc, ≤ quad+1% cont | `1574.7` vs `1580.9` (`0.39%`), cont `1522.4` (`3.43%`) | PASS |
| D — `soil_peri_aniso` T-wave along axis | ≤ 1.0% disc, ≤ quad+1% cont | `1206.3` vs `1210.2` (`0.31%`), cont `1111.8` (`8.50%`, quad `8.85%`) | PASS |
| D — `soil_peri_aniso` SH-wave across axis | ≤ 1.0% disc, ≤ quad+1% cont | `968.8` vs `971.5` (`0.27%`), cont `879.0` (`10.22%`, quad `10.52%`) | PASS |

## Achievable set of the bond-family model (honest statement)

Central-force bond-based peridynamics (`soil_peri_aniso`) enforces full minor and
inner index symmetry `C_ijkl = C_ikjl`, which imposes the **Cauchy relations**
in 3-D Voigt notation:

```text
C_12 = C_66,   C_13 = C_55,   C_23 = C_44,   and C_11 = 3 C_12 (from C_66 = (C_11 - C_12)/2).
```

Consequently:
- A 3-D transversely isotropic bond-family model has at most **three** independent
  continuum constants (reduced to **two** for the smooth law
  `c_par cos²θ + c_perp sin²θ`, whose axial-to-transverse modulus ratio is
  bounded above by `E_a / E_t ≤ 4.5` for `c_par, c_perp > 0`).
- Target non-Cauchy engineering composites — such as the Gate A target
  (`E_a = 140 GPa`, `E_t = 10 GPa`, `ν_a = 0.30`, `ν_t = 0.40`, `G_a = 5 GPa`,
  with `|C_12 - C_66|/C_12 = 27.8%` and `E_a / E_t = 14.0`) — lie strictly
  outside the bond-family achievable set and require the correspondence
  formulation (`soil_peri_corr::TransverselyIsotropic`), which recovers all five
  independent constants without Cauchy locking.

## Where this test is weak

- **Small-strain linear wave regime.** Dynamic wave speeds are measured at
  small amplitude (`A = 1e-7 m`, `k A ≈ 1.6e-5`) on a periodic domain with no
  boundaries or fracture. Finite-strain wave steepening and anisotropic crack
  propagation are not exercised here.
- **Sharp-cutoff cubic-lattice quadrature offset in `soil_peri_aniso`.** At
  `m = δ/Δx = 3.015` with full cell volumes `Δx³` (no partial-volume ramp),
  the discrete 122-bond sphere sum overestimates the shear integral
  `⟨(n_a n_b)²⟩` by `18–22%` (`8.85–10.52%` in shear wave speed) relative to
  the continuum spherical integral. `soil_peri_aniso` dynamic shear speeds match the
  discrete lattice prediction to `0.27–0.31%`, but inherit that known
  sharp-cutoff quadrature offset relative to continuum integrals.
- **Nonlocal dispersion at finite `k δ`.** At `k δ = 0.474`, `soil_peri_corr`
  longitudinal waves sit `0.9–1.6%` below the `k → 0` classical Christoffel
  limit due to nonlocal horizon dispersion and `g = 0.05` stabilisation.
- **Single-process only.** All runs execute with `--no-default-features`
  (`1×1×1`); multi-rank MPI decomposition invariance for the anisotropic
  direction-field path is not yet tested here.

## Running it

```bash
python3 examples/pd_anisotropic_response/verify.py
```

Exit code 0 = all 18 checks passed. Outputs are written to `out/report.json`
and plots to `plots/`.
