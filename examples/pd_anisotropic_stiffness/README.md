# Anisotropic bond-based effective stiffness recovery

Validation gate verifying that homogeneous affine strains applied to an
interior 3D cubic point cloud recover the 6×6 Voigt effective stiffness tensor
and transversely isotropic engineering constants from
`peri_aniso::effective` (`effective.rs`) for all three direction-dependent
micromodulus laws:

1. **`isotropic`**: constant `c = 18 K / (π δ⁴)` (`K = 100 GPa`).
2. **`smooth`**: transversely isotropic `c(ξ, d) = c_par cos²θ + c_perp sin²θ`
   (`c_par = 4e20`, `c_perp = 1e20 N/m⁶`).
3. **`fiber_matrix`**: piecewise-constant `c(ξ, d) = c_matrix + c_fiber` when
   `|cos θ| ≥ cos_tol`, else `c_matrix` (`c_fiber = 3e20`, `c_matrix = 1e20 N/m⁶`,
   `cos_tol = 0.8`).

The driver deforms the lattice affinely under the six canonical Voigt strain
modes and their fifteen pairwise combinations, recovering `C_pd` via
second-order central energy polarization (which cancels `O(ε³)` odd
finite-strain terms in `W`) from `aniso_strain_energy_density_on_point`, and
checks the interior linear patch-test force residual via `aniso_force_on_point`.

| | |
|---|---|
| **Evidence tier** | Analytic patch test against closed-form spherical integrals over `S²` and `peri_aniso::effective::stiffness_tensor`, cross-checked against an independently coded plain-Python discrete lattice sum |
| **Independent reference** | Closed-form spherical integrals (`closed_form_isotropic`, `closed_form_smooth_z`, `closed_form_fiber_matrix_z`) and `independent_lattice_stiffness()` in [`verify.py`](verify.py), none of which call the Rust crate |
| **Primary citation** | S. A. Silling, *Reformulation of elasticity theory for discontinuities and long-range forces*, **J. Mech. Phys. Solids 48**(1) (2000) 175–209; S. A. Silling & E. Askari, **Comput. Struct. 83** (2005) 1526–1535 |
| **Parallelism** | Single-process only (`--no-default-features`); asserted in the example |

## Checks, pass bands, and measured results

Measured on `mini-1` (`aarch64-apple-darwin`) via `verify.py` (`QUAD_N_THETA = 512`, `QUAD_N_PHI = 128`, `PATCH_EPS = 1e-6`):

| check | band | measured | status |
|---|---|---|---|
| A1 — `effective.rs` vs closed-form (`isotropic`) | ≤ 1e-12 rel | `3.236e-14` (Frob), `6.653e-14` (eng) | PASS |
| A2 — `effective.rs` vs closed-form (`smooth`, `d = z`) | ≤ 1e-12 rel | `5.962e-14` (Frob), `9.252e-14` (eng) | PASS |
| A3 — `effective.rs` vs closed-form (`fiber_matrix`, `d = z`) | ≤ 1e-2 rel | `2.067e-03` (`n_theta = 512`) | PASS |
| B1 — discrete `C_pd` vs independent Python lattice sum (all laws & `m`) | ≤ 1e-5 rel | `2.185e-10` (Frob), bond counts exact | PASS |
| B2 — interior strain-energy density spatial uniformity | ≤ 1e-8 rel | `1.834e-09` (`f64` floor `~10 ε_mach / ε`) | PASS |
| C1 — `isotropic` `C_pd` vs `C_eff` at `m = 6.015` | ≤ 5.0e-2 Frob, `\|ν - 0.25\| ≤ 2.0e-2` | `2.571e-02`, `\|ν - 0.25\| = 9.817e-03` | PASS |
| C2 — `smooth` `C_pd` vs `C_eff` at `m = 6.015` | ≤ 5.0e-2 Frob, ≤ 6.0e-2 eng | `2.812e-02` (Frob), `5.126e-02` (eng), `Ea/Et = 2.077` (eff `2.155`) | PASS |
| C3 — `fiber_matrix` `C_pd` vs `C_eff` at `m = 6.015` | ≤ 1.0e-1 Frob, `Ea > Et` | `3.420e-02` (Frob), `Ea/Et = 2.900` (eff `2.929`) | PASS |
| D1 — positive definiteness (`min λ(C_pd) > 0`, all cases) | `> 0` | `1.477e+08` | PASS |
| D2 — discrete Cauchy relations (`C12=C66, C13=C55, C23=C44`) | ≤ 1e-5 rel | `6.405e-11` | PASS |
| D3 — discrete TI symmetries (`d = z`, all laws & `m`) | ≤ 1e-8 rel | `1.316e-11` | PASS |
| D4 — axis permutation invariance (`smooth`, `d = x, y, z`, `m = 3.015`) | ≤ 1e-12 rel | `3.691e-13` | PASS |
| E1 — interior linear patch-test force residual (all laws & `m`) | ≤ 1e-9 N abs | `1.912e-10 N` | PASS |

### `m`-convergence ladder (`||C_pd - C_eff||_F / ||C_eff||_F`)

| `m = δ / Δx` | interior bonds | `isotropic` | `smooth` | `fiber_matrix` |
|---|---|---|---|---|
| 2.015 | 32 | `7.225e-02` | `8.514e-02` | `1.941e-01` |
| 3.015 | 122 | `1.015e-01` | `9.890e-02` | `6.619e-02` |
| 4.015 | 256 | `7.473e-02` | `7.756e-02` | `5.259e-02` |
| 5.015 | 514 | `4.175e-02` | `4.646e-02` | `4.852e-02` |
| 6.015 | 924 | `2.571e-02` | `2.812e-02` | `3.420e-02` |

## Where this test is weak

- **Homogeneous patch test only.** Deformation is imposed affinely on an
  interior cloud rather than solved dynamically with free boundaries, time
  integration, or fracture propagation.
- **Single-process only.** `PeriAtom::ref_pos` is not marked `#[forward]` in
  `peri_atom`, so cross-rank ghost bonds do not carry reference positions; MPI
  decomposition invariance is not claimed.
- **Sharp-cutoff full-volume cubic-lattice quadrature error.** Because the
  bond-based path uses full cell volumes `Δx³` with a sharp horizon cutoff
  `|ξ| ≤ δ` (no partial-volume weighting), the discrete cloud stiffness carries
  an `O(1/m)` Gauss-sphere discretization error relative to `effective.rs`
  (`2.6–3.4%` Frobenius at `m = 6.015`), which is non-monotone at coarse `m`
  (`m = 2 → 3` for `isotropic` and `smooth`).
- **Unsplit Gauss-Legendre quadrature on discontinuous `fiber_matrix`.**
  `peri_aniso::effective::stiffness_tensor` integrates `u = cos θ ∈ [-1, 1]`
  with a single Gauss-Legendre rule, which converges as `O(1/n_theta)` rather
  than spectrally across the step discontinuity at `|u| = cos_tol`
  (`2.067e-03` relative Frobenius error at `n_theta = 512`).
- **Central-force Cauchy restriction.** Bond-based peridynamics inherently
  enforces `C12 = C66`, `C13 = C55`, and `C23 = C44`, pinning isotropic
  Poisson's ratio at `ν = 1/4` and reducing the number of independent elastic
  constants relative to general anisotropic continuum elasticity.

## Running it

```bash
python3 examples/pd_anisotropic_stiffness/verify.py
```

Or run the standalone default configuration directly:

```bash
cargo run --release --example pd_anisotropic_stiffness --no-default-features \
  --features precision-double -- examples/pd_anisotropic_stiffness/config.toml
```

Exit code 0 = all checks passed. Measured outputs are written to
`examples/pd_anisotropic_stiffness/out/stiffness_report.json` and per-case logs
to `examples/pd_anisotropic_stiffness/out/run_*.log`.
