# Kalthoff–Winkler (1987) dynamic notched-plate impact — ordinary state-based LPS

**Dynamic-fracture validation gate for the ordinary state-based tier
(`soil_peri_state`, linear peridynamic solid, Silling et al. 2007) at a
Poisson's ratio the bond-based tier cannot represent (`ν = 0.30 ≠ ¼`).**

A 3-D `200 × 100 × 9 mm` 18Ni1900 maraging-steel plate carries two parallel
edge pre-notches (`a₀ = 50 mm`, `50 mm` apart at `x = W/2 ± 25 mm`, running from
the impacted face `y = 0`). The ligament between the notches is driven in `+y`
at `v = 16.5 m/s` (half the `33 m/s` projectile speed for a steel-on-steel
impact of equal impedance, ramped linearly over `1 µs`) on its first two
lattice rows. The loading at each notch tip is predominantly mode II; in the
experiment a brittle tensile crack leaves each tip at about `70°` to the notch
axis, running outward and away from the impacted ligament.

| | |
|---|---|
| **Evidence tier** | Experimental benchmark (crack-path angle) + `δ`-convergence ladder at fixed `m = 3` + bit-exact 1/2/4-rank MPI invariance during active dynamic fracture |
| **Independent reference** | Kalthoff & Winkler (1987) / Kalthoff (2000): crack angle `≈ 70°` to the notch axis at `v₀ = 32–33 m/s` (`68–70°` band as stated in the goal and quoted throughout the peridynamics literature); LEFM maximum-hoop-stress kink angle under pure mode II `arccos(1/3) = 70.53°` |
| **Primary citations** | J. F. Kalthoff & S. Winkler, *Impact Loading and Dynamic Behaviour of Materials* vol. 1 (1987) 185–195; J. F. Kalthoff, *Int. J. Fract.* **101** (2000) 1–31; S. A. Silling, *Computational Fluid and Solid Mechanics* (2003) 641–644; Silling, Epton, Weckner, Xu & Askari, *J. Elasticity* **88** (2007) 151–184 |
| **Parallelism** | Serial ladder (`--no-default-features --features precision-double`); MPI gate with the default (`mpi_backend`) build at `1×1×1`, `2×1×1`, `2×2×1` |

**Source caveat.** Neither Kalthoff primary PDF is in the fleet literature
collection (`cfd_literature/nas_pdfs`), so the `68–70°` figure is taken from
the goal statement and from secondary peridynamics papers, not re-read from the
primary source. The `70.53°` LEFM value is derived, not quoted.

Material (18Ni1900 maraging steel, as used by Silling 2003 and the Peridigm
example set): `E = 190 GPa`, `ν = 0.30` (`K = 158.3 GPa`, `μ = 73.1 GPa`),
`ρ = 8000 kg/m³`, `G₀ = 22 170 J/m²`. Critical stretch from the 3-D LPS
Griffith relation `s₀ = √(5 G₀ / (9 K δ))` (`ω = 1/|ξ|`). Quadrature:
`influence = "inverse_length"`, `partial_volume = "linear"`,
`weighted_volume = "discrete"`, `surface_correction = "none"`,
`damage_weighted_volume = "reference"`. The notches are zero-width planar bond
cuts (`introduce_state_notch_in_domain`), not the 1.5 mm machined slots of the
experiment.

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py) and was fixed before the first
run (it was committed with the scaffold, `eabb011`):

| # | check (per resolution) | pass band |
|---|---|---|
| 1 | Pre-notch symmetry (left vs right severed bonds) | `== 0` difference |
| 2 | Crack advance from each tip | `≥ 25 mm` |
| 3 | **Crack propagation angle** — damage-weighted direction from the notch tip to the mid-plane points with `φ ≥ 0.35`, `r ≥ 1.5 δ` from the tip, `2δ` away from the free edges | **`[66°, 72°]`** |
| 4 | Left/right angle symmetry | `≤ 1.5°` |
| 5 | Mean crack-tip speed | `(0, c_R)`, `c_R = 2799 m/s` |
| 6 | 1/2/4-rank MPI invariance during propagation (`dx = 2.25 mm`, 450 steps = 50.6 µs) | **bit-exact**: `0.0` difference in every position, velocity, force, `θ`, `m` and damage, plus identical tag sets, and bonds actually broken |

The PCA principal-axis angle of the same point set is reported as a diagnostic
only; it is not gated.

## Latest committed run

RESULTS_PLACEHOLDER

## Where this test is weak

- **The angle gate fails.** See the result above. It is reported as a FAIL,
  not tuned away: the band, the angle estimator and the damage threshold are
  the ones committed before the first run.
- The angle estimator is a damage-weighted centroid direction over the whole
  crack, so it mixes the near-tip kink (which the model resolves badly) with
  the steady path. A curved crack does not have a single angle; the
  experimental figure is itself an eyeballed straight-line angle.
- Plate thickness is resolved by only `4–9` points; `m = 3` throughout, so the
  `δ`-ladder is not an `m`-convergence study.
- Loading is a prescribed velocity on the ligament face, not projectile
  contact; the impact pulse therefore never unloads.
- No crack-speed or initiation-time reference is gated: the speed check is a
  physical-admissibility bound only.
- MPI invariance is shown at the coarsest rung and for `1×1×1`/`2×1×1`/`2×2×1`
  only; bit-exactness rests on canonical partner-tag ordering of every family
  (`build_state_families`), and on the fact that this problem has no periodic
  axes (periodic image shifts would perturb the last bit).

## Reproduce

```bash
python3 examples/bench_kalthoff_winkler/sweep.py               # full serial ladder
python3 examples/bench_kalthoff_winkler/sweep.py --mpi-only    # 1/2/4-rank bit-exact gate
python3 examples/bench_kalthoff_winkler/sweep.py --case fine --report out/rep_fine.json
python3 examples/bench_kalthoff_winkler/sweep.py --merge out/rep_*.json   # gates + plot from partial reports
```

The committed [`kalthoff_report.json`](kalthoff_report.json) and
[`plots/kalthoff_winkler_validation.png`](plots/kalthoff_winkler_validation.png)
are regenerated by the last command.
