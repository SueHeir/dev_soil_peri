# Correspondence peridynamics zero-energy (hourglass) mode stabilisation

**Stabilisation and accuracy-trade-off gate for `soil_peri_corr`.** Non-ordinary
state-based (correspondence) peridynamics maps a nonlocal deformation gradient
`F` through a classical continuum constitutive law `P(F)` and back to a
peridynamic force state `T_corr(ξ) = ω(|ξ|) P(F) K⁻¹ ξ`. Because `F` is built
from a centrosymmetric family sum, alternating (checkerboard / hourglass)
displacement modes `u_i = (-1)^(ix+iy+iz) a` produce `F = I` identically and
lie in the exact nullspace of `T_corr`. Without stabilisation they grow
unboundedly under dynamic excitation.

`soil_peri_corr` superposes a Littlewood-style non-affine penalty force state,

```text
z_j       = y_j − F ξ_j
T_s(ξ_j)  = g c_bond ω(|ξ_j|) z_j,     c_bond = 18 K / (π δ⁴)
```

parameterised by the dimensionless gain `g = [peri_corr].stabilisation_coeff`.
This gate perturbs a 3-D periodic cubic lattice with:

1. **Suite 1 (`hourglass`)** — a pure 3-D checkerboard mode (`a₀ = 10⁻⁷ m`,
   `v₀ = 0.05 m/s`) swept over `g ∈ {0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}`,
   demonstrating unbounded secular growth at `g = 0` and bounded harmonic
   suppression at `g > 0`.
2. **Suite 2 (`smooth_wave`)** — a small-amplitude 1-D longitudinal standing
   wave `u_x(x, 0) = A sin(k x)` (`k = 2π / L_x`, `kA ≈ 1.05×10⁻⁴`) swept over
   the same `g` list, quantifying the dispersive stiffening and displacement
   error introduced by `g` on a smooth non-affine field (`u_x'' ≠ 0`).
3. **Suite 3 (`combined`)** — the smooth standing wave superposed with a small
   hourglass seed (`a₀ = 2×10⁻⁸ m`, `v₀ = 0.05 m/s`) at `g = 0` vs `g = 0.1`,
   showing spatial hourglass noise overtaking the smooth wave when `g = 0` and
   remaining bounded when `g = 0.1`.

| | |
|---|---|
| **Evidence tier** | Analytical — exact discrete lattice dispersion relation and closed-form hourglass modal solution, plus classical continuum P-wave reference |
| **Independent reference** | Plain-Python lattice dispersion and hourglass modal solution in [`verify.py`](verify.py) (written from first principles, never calling Rust) |
| **Primary citations** | S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, *Peridynamic States and Constitutive Modeling*, **J. Elasticity 88** (2007) 151–184; S. A. Silling, *Stability of peridynamic correspondence material models and their particle discretizations*, **Comput. Methods Appl. Mech. Engrg. 322** (2017) 42–57 |
| **Parallelism** | Single-process only (`--no-default-features --features precision-double`); asserted in `main.rs` |
| **Latest run host** | `mini-1` (`Elizabeths-Mac-Mini`, `aarch64-apple-darwin`) |

![Zero-energy mode stabilisation and smooth-wave dispersion sweep](plots/zero_energy_stabilisation.png)

## Measured results

Lattice: `24 × 8 × 8` periodic cubic cloud (`1536` points), `Δx = 1 mm`,
`δ = 3 mm` (`m = 3`), `E = 1 GPa`, `ν = 0.30`, `ρ = 1200 kg/m³`
(`c_P = 1059.15 m/s`, `ω_P = 2.7729×10⁵ rad/s`, `T_P = 22.66 μs`),
`Δt = 2×10⁻⁸ s`, `1200` steps (`T = 24.0 μs`).

### Suite 1 — Pure hourglass mode (`a₀ = 10⁻⁷ m`, `v₀ = 0.05 m/s`)

| `g` | `A_max` measured [m] | `A_max` analytic [m] | peak rel err | `ω_hg` measured [rad/s] | `ω_hg` rel err |
|---:|---:|---:|---:|---:|---:|
| `0.00` | `1.3000e-6` | `1.3000e-6` | `2.82e-10` | `0` (secular growth, `13.00×`) | — |
| `0.01` | `2.3658e-7` | `2.3658e-7` | `1.74e-6` | — (< 2 cycles) | — |
| `0.05` | `1.3854e-7` | `1.3854e-7` | `6.45e-6` | `5.2147e+5` | `4.53e-6` |
| `0.10` | `1.2082e-7` | `1.2082e-7` | `7.35e-6` | `7.3747e+5` | `9.06e-6` |
| `0.25` | `1.0881e-7` | `1.0881e-7` | `9.96e-6` | `1.1661e+6` | `2.27e-5` |
| `0.50` | `1.0450e-7` | `1.0450e-7` | `1.01e-5` | `1.6491e+6` | `4.53e-5` |
| `1.00` | `1.0227e-7` | `1.0227e-7` | `1.15e-5` | `2.3323e+6` | `9.07e-5` |
| `2.00` | `1.0114e-7` | `1.0114e-7` | `1.22e-5` | `3.2986e+6` | `1.81e-4` |

The `ω_hg` relative error at `g = 2.0` (`1.81e-4`) matches the exact
second-order Velocity-Verlet discrete frequency shift `(ω_hg Δt)² / 24 = 1.813e-4`.

### Suite 2 — Smooth standing wave (`kδ = π/4 ≈ 0.7854`, `kA = 1.05×10⁻⁴`)

| `g` | `ω` measured [rad/s] | rel err vs `ω_disp(k; g)` | shift vs `ω_P` | `L₂` err vs classical | `L₂` err vs `g = 0` |
|---:|---:|---:|---:|---:|---:|
| `0.00` | `2.6496e+5` | `1.17e-6` | `−4.444%` | `15.402%` | `0.000%` |
| `0.01` | `2.6533e+5` | `1.18e-6` | `−4.311%` | `14.929%` | `0.486%` |
| `0.05` | `2.6680e+5` | `1.19e-6` | `−3.780%` | `13.052%` | `2.411%` |
| `0.10` | `2.6863e+5` | `1.21e-6` | `−3.121%` | `10.736%` | `4.782%` |
| `0.25` | `2.7404e+5` | `1.25e-6` | `−1.169%` | `3.980%` | `11.659%` |
| `0.50` | `2.8283e+5` | `1.34e-6` | `+2.001%` | `6.714%` | `22.418%` |
| `1.00` | `2.9964e+5` | `1.50e-6` | `+8.063%` | `26.584%` | `41.919%` |
| `2.00` | `3.3070e+5` | `1.82e-6` | `+19.265%` | `63.545%` | `76.742%` |

At `g = 0`, nonlocal dispersion softens the wave by `−4.444%` relative to the
classical continuum P-wave. Increasing `g` adds positive `O(g (kδ)²)` stiffness:
moderate values (`g ≈ 0.05–0.25`) strongly suppress hourglass growth (`10.8×`
at `g = 0.1`) while partially offsetting nonlocal softening at this `kδ`; large
values (`g ≥ 0.5`) over-stiffen the smooth wave (`+19.3%` frequency error and
`63.5%` `L₂` displacement error vs classical at `g = 2.0`).

### Suite 3 — Combined smooth wave + hourglass seed

| `g` | `wave_amp_init` [m] | `non_wave_rms` final [m] | `non_wave_rms` max [m] | ratio to wave |
|---:|---:|---:|---:|---:|
| `0.0` | `4.000e-7` | `1.220e-6` | `1.220e-6` | `3.05×` (swamped) |
| `0.1` | `4.000e-7` | `5.373e-8` | `7.069e-8` | `0.177×` (preserved) |

## Checks and pass bands

Every pass band is derived *before* the run and documented in [`verify.py`](verify.py).

| check | pass band | measured | status |
|---|---|---|---|
| A — nullspace invariance (`F = I`) | `max ‖F − I‖_F ≤ 1e-12` | `1.683e-15` | PASS |
| B — unstabilised hourglass growth | `rel ≤ 1e-6`, ratio `≥ 10×` | `rel 2.82e-10`, `13.00×` | PASS |
| C — stabilised hourglass suppression | monotone, `g=0.1` ratio `≤ 0.20`, peak rel `≤ 1e-2` | monotone, `0.0929` (`10.8×`), peak rel `1.22e-5` | PASS |
| D — hourglass frequency (`g ≥ 0.05`) | rel err `≤ 5e-3` | `1.814e-4` | PASS |
| E — smooth-wave dispersion agreement | rel err `≤ 2e-3` | `1.824e-6` | PASS |
| F — monotonic stiffening with `g` | strictly increasing `ω(g)` | `+24.812%` (`g=0 → 2`) | PASS |
| G — combined wave preservation | `g=0` ratio `> 1.0`, `g=0.1` ratio `≤ 0.25` | `3.05×` vs `0.177×` | PASS |
| H — momentum & finiteness | `all_finite`, `com_vel ≤ 1e-10 m/s` | `true`, `2.796e-12 m/s` | PASS |

## Where this test is weak

- **Periodic cubic lattice only.** Every point has a complete, centrosymmetric
  family, so free-surface truncation, non-uniform point clouds, and boundary-driven
  hourglass nucleation are not exercised here.
- **Small-strain regime for the smooth wave (`kA ≈ 10⁻⁴`).** The smooth-wave
  dispersion check linearises the compressible neo-Hookean law around `F = I`;
  finite-strain stability under large compression or shear is not gated here.
- **Single-process only.** Multi-rank MPI halo exchange of `PeriCorrAtom`
  (`def_grad`, `pk_inv`, `ref_pos`, `valid`) is not exercised by this gate.
- **No fracture or bond breakage.** All bonds remain intact (`BOND_INTACT`), so
  zero-energy modes triggered by broken bonds or crack tips are outside scope.
- **Partial cancellation at `g ≈ 0.25` is wavenumber-dependent.** The minimum
  in `L₂` error against the classical P-wave near `g = 0.25` reflects
  `O((kδ)²)` nonlocal softening cancelling `O(g (kδ)²)` stabilisation
  stiffening for this specific `kδ = π/4` and `m = 3`; it is not a universal
  optimal gain across wavenumbers or horizons.

## Running it

```bash
$BENCH_PYTHON examples/pd_corr_zero_energy/verify.py
$BENCH_PYTHON examples/pd_corr_zero_energy/verify.py --plot-only
$BENCH_PYTHON examples/pd_corr_zero_energy/verify.py --check   # CI: gates only, no committed files rewritten
```

`--check` runs every case and applies every gate with the same exit code, but
writes the report to the gitignored `out/check/zero_energy_report.json` and
skips the plot, so verification runs leave the committed artifacts untouched.

Exit code 0 = all checks passed. The committed results live in
[`zero_energy_report.json`](zero_energy_report.json) and
[`plots/zero_energy_stabilisation.png`](plots/zero_energy_stabilisation.png).
