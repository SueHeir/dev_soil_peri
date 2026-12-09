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
| **Independent reference** | Kalthoff's own account of the Kalthoff–Winkler experiments: J. F. Kalthoff, "Transition in the failure behaviour of dynamically shear loaded cracks", *Proc. ECF8* (Torino, 1990) 1742–1752. p. 1744, for the maraging steel X2 NiCoMo 18 9 5 under low-rate impact: *"the cracks propagate at an angle of about 70° with respect to the ligament"* (also pp. 1742, 1745, 1746). LEFM maximum-hoop-stress kink angle under pure mode II, `arccos(1/3) = 70.53°` (derived) |
| **Primary citations** | Kalthoff (1990), above, which summarises J. F. Kalthoff & S. Winkler, *Impact Loading and Dynamic Behaviour of Materials* vol. 1 (1987) 185–195; S. A. Silling, "Peridynamic modeling of the Kalthoff–Winkler experiment", Sandia (2002); Silling, Epton, Weckner, Xu & Askari, *J. Elasticity* **88** (2007) 151–184 |
| **Parallelism** | `m = 3` ladder serial (`--no-default-features --features precision-double`); larger rungs under `mpirun` (default `mpi_backend` build) at the decomposition listed per rung; MPI gate at `1×1×1`, `2×1×1`, `2×2×1` |

**Reference provenance.** The `≈ 70°` value and its wording were read from
Kalthoff's ECF8 (1990) paper itself (scanned, OCR'd; the paper cites the 1987
Kalthoff–Winkler chapter as its ref. 2). Neither the 1987 chapter nor Kalthoff,
*Int. J. Fract.* **101** (2000) 1–31 was obtainable. No Kalthoff text read
gives a `68–70°` band: the `68°` figure in the peridynamics literature traces to
Silling's 2002 Sandia report (p. 4: *"they grow at 68 degree angles to the
notches"*). The pass band `[66°, 72°]` (fixed before the first run, see below)
is `≈ 70° ± 4°/2°` around Kalthoff's value. Other peridynamic codes report
`65.3°` (PeriPy, arXiv:2105.04150, `22 m/s` on three rows) and `65.7–66.5°`
(dual-horizon PD, Ren et al., arXiv:1506.05146), i.e. at or just below the
lower edge of this band.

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

**Overall: FAIL** (crack-angle gate fails at every rung; every other check
passes, including bit-exact MPI invariance). Serial ladder on `mini-1` /
`mini-2` (`Elizabeths-Mac-Mini`, `Elizabeths-Mac-Mini-2`, `arm64-darwin`), MPI
gate on `mini-1`; `m = 3` throughout, `90 µs` of simulated time per rung.

| rung | `Δx` [mm] | `δ` [mm] | points | `s₀` | angle (gated) | PCA angle (diag.) | L/R asym. | advance [mm] | tip speed [m/s] | wall [s] | host |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coarse | 2.25 | 6.75 | 16 020 | 3.395e-3 | **49.70°** FAIL | 61.80° | 7e-15° | 82.6 | 1093 | 25 | mini-1 |
| medium | 1.80 | 5.40 | 31 080 | 3.795e-3 | **52.62°** FAIL | 62.21° | 7e-15° | 81.3 | 1110 | 83 | mini-2 |
| fine | 1.50 | 4.50 | 53 466 | 4.158e-3 | **55.30°** FAIL | 63.18° | 7e-15° | 80.5 | 1138 | 201 | mini-1 |
| xfine | 1.125 | 3.375 | 126 736 | 4.801e-3 | **57.57°** FAIL | 62.12° | 1.4e-14° | 83.8 | 1234 | 825 | mini-2 |

Notch symmetry (`0` severed-bond difference) and crack advance (`≥ 25 mm`)
pass at every rung; tip speeds are all below `c_R = 2799 m/s`. The coarse rung
reproduces to the printed digits on `elizabeth-hpc` (x86-64 Linux):
`49.70°` / `61.80°`.

**MPI gate (PASS):** `dx = 2.25 mm`, `16 020` points, 450 steps (`50.6 µs`),
`93 030` bonds broken at the final step. `2×1×1` and `2×2×1` against `1×1×1`:
identical tag sets and **`0.0`** maximum difference in position, velocity,
force, `θ`, weighted volume and damage (all compared from `%.17e` dumps, which
round-trip f64 exactly). Wall: `n1 15.1 s`, `n2 11.7 s`, `n4 8.7 s` on `mini-1`.

**Reading the result.** The tip-anchored angle rises monotonically and
nearly linearly as the grid is refined (`+2.9, +2.7, +2.3°` per rung), while
the PCA slope of the crack stays near `62–63°`. The damage map shows why: each
crack leaves the tip at about `45°` for roughly one horizon and then turns to
a steady `≈ 63°` path that reaches the free side edge at `y ≈ 85–88 mm`. As
`δ` shrinks the `45°` near-tip segment shrinks with it, so the centroid angle
climbs toward the PCA value. Even extrapolated linearly to `Δx → 0` from the
two finest rungs (`≈ 64.5°`) it stays below the `66°` lower bound, and the
steady path itself (`≈ 62–63°`) is `5–7°` below the experiment. Later in the
run a separate spall crack also grows from the back face on the centreline
(`x = W/2`, `y ≳ 80 mm`), from the reflected tensile wave; the gate excludes it
because it lies between the notches.

**Diagnostic dx = 1.0 mm run (not gated).** One run at `Δx = 1.0 mm`
(`W = 200 mm`, `180 000` points, `δ = 3 mm`, `1522 s` on `mini-2`) gave
`59.82°` mean, but with a `358`-bond left/right notch asymmetry and `2.07°`
angle asymmetry, so it fails its own symmetry gates and is not used. At this
spacing, bonds that are mirror images about `y = notch_len` cross the notch
plane exactly at the notch end. A `W = 201 mm` retry put the notch planes on
lattice columns and was worse (`88 574` vs `34 244` severed bonds, only one
crack grew). Fixing the notch-end tie-break is a follow-up.

**Sensitivity (diagnostic, coarse rung, [`sensitivity.json`](sensitivity.json),
[`sensitivity.py`](sensitivity.py), run on `elizabeth-hpc`):**

| variant | angle | PCA |
|---|---|---|
| baseline (`ν = 0.30`) | 49.70° | 61.80° |
| `ν = 0.25` (bond-based-equivalent LPS; `s₀` from `G₀` at that `K`) | 56.30° | 64.72° |
| `ν = 0.30`, `s₀` of the `ν = 0.25` run | 52.33° | 63.09° |
| `damage_weighted_volume = "current"` | 48.17° | 56.97° |
| `surface_correction = "energy"` | 50.87° | 62.85° |

Moving to `ν = 0.25` raises the angle by `6.6°`; about `2.6°` of that is the
larger critical stretch and about `4°` is the constitutive change. No
quadrature option closes the gap.

## Where this test is weak

- **The angle gate fails.** See the result above. It is reported as a FAIL,
  not tuned away: the band, the angle estimator and the damage threshold are
  the ones committed before the first run. The two finer rungs (`fine`,
  `xfine`) were added after the first FAIL to see where the trend goes; the
  band was not touched.
- No rung reaches the classic `δ = 3 mm` used in the PD literature for this
  problem (the `dx = 1.0 mm` attempt hit the notch tie-break defect above).
- The angle estimator is a damage-weighted centroid direction over the whole
  crack, so it mixes the near-tip kink (which the model resolves badly) with
  the steady path. A curved crack does not have a single angle; the
  experimental figure is itself an eyeballed straight-line angle.
- "1:1" is to within one lattice spacing: the simulated plate is
  `nx·Δx × ny·Δx × 9 mm` (`200.25 × 101.25`, `199.8 × 100.8`, `199.5 × 100.5`,
  `200.25 × 100.125 mm`), with the notches at `W/2 ± 25 mm` of that width.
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
