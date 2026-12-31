# Anisotropic bond-based lamina stiffness recovery and off-axis rotation

Validation gate for direction-dependent bond-based peridynamics (`soil_peri_aniso`)
wired into the bond-based force path via `[peri_aniso]` per-material direction
and micromodulus-law configuration.

A 3D cubic lattice is deformed **affinely** under the six canonical Voigt
strain modes (`xx, yy, zz, yz, xz, xy`) and their pairwise combinations to
recover the full 6×6 effective stiffness tensor `C_pd` of deep-interior points
by strain-energy polarization, together with the deep-interior linear
patch-test force residual from `aniso_force_on_point`.

| | |
|---|---|
| **Evidence tier** | Analytic patch test against classical anisotropic elasticity and closed-form spherical integrals, cross-checked against an independently coded plain-Python discrete lattice sum |
| **Independent reference** | [`reference.py`](reference.py) (classical orthotropic lamina off-axis modulus, 3D transversely isotropic 6×6 stiffness/compliance, and central-force Cauchy-relation checks) and `independent_discrete_stiffness()` in [`verify.py`](verify.py) |
| **Primary citation** | S. A. Silling, *Reformulation of elasticity theory for discontinuities and long-range forces*, **J. Mech. Phys. Solids 48**(1) (2000) 175–209; S. A. Silling & E. Askari, **Comput. Struct. 83** (2005) 1526–1535 |
| **Parallelism** | Single-process only (`--no-default-features`); asserted in the example |

## Checks, pass bands, and measured results

Measured on `macos-arm64-a` (`aarch64-apple-darwin`) via `verify.py`:

| check | band | measured | status |
|---|---|---|---|
| A — `reference.py` selftest | all 7 checks pass | 7/7 passed | PASS |
| B — isotropic force equivalence (`aniso` vs `soil_peri_bond`) | ≤ 1e-12 N abs | `0.000e+00 N` | PASS |
| B — isotropic continuum Cauchy & ν | ≤ 1e-12 rel, ν = 0.25 | `6.358e-17`, `ν = 0.250000000000` | PASS |
| C — continuum `C_cont` vs closed-form spherical integral (`smooth`, `d = z`) | ≤ 1e-12 rel (Frobenius) | `4.489e-15` | PASS |
| C — discrete `C_pd` vs independent Python lattice sum (`m = 3.015`) | ≤ 1e-5 rel (Frobenius) | `3.499e-07` | PASS |
| C — discrete Cauchy relations (`C12=C66, C13=C55, C23=C44`) | ≤ 1e-5 rel | `5.915e-08` | PASS |
| C — discrete TI symmetry (`C11=C22, C13=C23, C44=C55`) | ≤ 1e-8 rel | `2.603e-11` | PASS |
| D — continuum off-axis `E_x(θ)` vs `reference.off_axis_modulus` (7 angles) | ≤ 1e-10 rel | `8.424e-15` | PASS |
| D — discrete `E_x(θ)` vs independent Python lattice sum (`m = 4.015`, 7 angles) | ≤ 1e-5 rel | `5.662e-07` | PASS |
| D — discrete `E_x(θ)` vs lamina rotation curve (`m = 4.015`, 7 angles) | ≤ 5.0e-2 rel | `3.152e-02` (peak at 45°) | PASS |
| E — `fiber_matrix` law vs independent Python lattice sum (`d = z`) | ≤ 1e-5 rel (Frobenius) | `3.304e-07` | PASS |
| E — `fiber_matrix` discrete Cauchy relations & axial stiffening | ≤ 1e-5 rel, `C33 > C11` | `4.180e-08`, `4.488e9 > 2.688e9` | PASS |
| F — deep-interior linear patch test across all laws & angles | ≤ 1e-9 N abs | `2.255e-10 N` | PASS |
| G — `m`-ladder anisotropy ratio `Ea/Ep` at `m = 4.015` | ≤ 5.0e-2 rel | `2.293e-02` (`14.38% → 8.52% → 2.29%`) | PASS |

## Where this test is weak

- **Homogeneous patch test only.** Deformation is imposed affinely rather than
  solved dynamically with free boundaries or fracture propagation. Critical-stretch
  breakage through `aniso_bond_force` is covered by the integration test suite in
  `crates/soil_peri_aniso/tests/integration.rs`, not by a dynamic fracture benchmark.
- **Single-process only.** `PeriAtom::ref_pos` is not marked `#[forward]` in
  `soil_peri_atom`, so cross-rank ghost bonds do not carry reference positions; MPI
  decomposition invariance is not claimed.
- **Sharp-cutoff full-volume cubic-lattice quadrature error.** Because the
  bond-based path uses full cell volumes `Δx³` with a sharp horizon cutoff
  `|ξ| ≤ δ` (no partial-volume weighting), the discrete cubic-lattice sphere sum
  exhibits an `O(1/m)` Gauss-sphere scale error (`7.8–9.9%` in Frobenius norm
  over `m = 2.015..4.015`) and cubic-lattice directional anisotropy (`14.09%`
  peak off-axis modulation at `m = 3.015`, dropping to `3.15%` at `m = 4.015`).
  Adding partial-volume weighting to the anisotropic bond-based path would reduce
  this discretization error.
- **Cauchy-relation restriction.** Central-force bond-based peridynamics
  inherently enforces `C12 = C66`, `C13 = C55`, and `C23 = C44`, reducing the
  number of independent transversely isotropic elastic constants relative to
  general continuum elasticity.

## Running it

```bash
python3 examples/pd_anisotropic_lamina/verify.py
```

Exit code 0 = all checks passed. Measured outputs are written to
`out/aniso_report.json` and per-case logs to `out/run_*.log`.
