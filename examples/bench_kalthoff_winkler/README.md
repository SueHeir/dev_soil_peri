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

**Overall: FAIL.** The crack-angle gate fails at every rung of every ladder.
Every other check passes at every rung, including bit-exact MPI invariance.
Each rung covers `90 µs` of simulated time. The previous review asked for an
`m`-ladder and a source-checked reference; both are added below. The band
`[66°, 72°]`, the angle estimator and the `φ ≥ 0.35` threshold are unchanged
from the scaffold commit `eabb011`.

### `δ`-ladder at `m = 3`

Serial, run on the Macs in the first attempt.

| rung | `Δx` [mm] | `δ` [mm] | points | `s₀` | angle (gated) | PCA angle (diag.) | L/R asym. | advance [mm] | tip speed [m/s] | wall [s] | host |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coarse | 2.25 | 6.75 | 16 020 | 3.395e-3 | **49.70°** FAIL | 61.80° | 7e-15° | 82.6 | 1093 | 25 | mini-1 |
| medium | 1.80 | 5.40 | 31 080 | 3.795e-3 | **52.62°** FAIL | 62.21° | 7e-15° | 81.3 | 1110 | 83 | mini-2 |
| fine | 1.50 | 4.50 | 53 466 | 4.158e-3 | **55.30°** FAIL | 63.18° | 7e-15° | 80.5 | 1138 | 201 | mini-1 |
| xfine | 1.125 | 3.375 | 126 736 | 4.801e-3 | **57.57°** FAIL | 62.12° | 1.4e-14° | 83.8 | 1234 | 825 | mini-2 |

### `δ`-ladder at `m = 4` and `m`-ladders at fixed `δ`

Added after review. Both Macs were full for more than 15 minutes
(`mac-run` exit 75), so these ran on `elizabeth-hpc` (x86-64 Linux, about 35
load on 32 cores). Wall times are therefore contended and not comparable to
the Mac rows. Rungs with more than one rank ran under `mpirun`; the MPI gate
below shows the decomposition changes no bit of the result.

| rung | `m` | `Δx` [mm] | `δ` [mm] | points | ranks | angle (gated) | PCA angle (diag.) | L/R asym. | advance [mm] | tip speed [m/s] | wall [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m3_d9 | 3 | 3.00 | 9.0 | 6 834 | 1 | **50.12°** FAIL | 64.57° | 7e-15° | 80.8 | 1044 | 54 |
| m4_d9 | 4 | 2.25 | 9.0 | 16 020 | 1 | **50.73°** FAIL | 65.26° | 2e-14° | 80.7 | 1003 | 299 |
| m5_d9 | 5 | 1.80 | 9.0 | 31 080 | 4 | **51.84°** FAIL | 66.14° | 1.4e-14° | 80.6 | 1054 | 927 |
| m6_d9 | 6 | 1.50 | 9.0 | 53 466 | 8 | **53.20°** FAIL | 67.64° | 4e-3° | 79.4 | 1065 | 1326 (mini-2) |
| m4_d7p2 | 4 | 1.80 | 7.2 | 31 080 | 2 | **50.55°** FAIL | 63.51° | 7e-15° | 82.1 | 1100 | 920 |
| m4_d6 | 4 | 1.50 | 6.0 | 53 466 | 4 | **56.90°** FAIL | 66.79° | 7e-15° | 79.4 | 1119 | 1016 |
| m4_d4p5 | 4 | 1.125 | 4.5 | 126 736 | 8 | **57.42°** FAIL | 63.79° | 1.4e-14° | 80.1 | 1181 | 2888 |
| m5_d4p5 | 5 | 0.90 | 4.5 | 246 420 | 8 | WITHHELD: it hit the `3 900 s` wall-clock cap on mini-2 at `t = 42.3 µs` (step 940 of 2 000), with the cracks only `35.5 mm` long. It is not in the report. For the record, the partial angle at that time was `55.29°` (PCA `58.60°`), with notch symmetry `682 208 / 682 208`. |
| m4_d3p6 | 4 | 0.90 | 3.6 | 246 420 | 8 | WITHHELD: compute. Locally it needed more than 5 000 s against its 3 900 s cap, and it was stopped to free cores for the rungs above. |

At every completed rung except `m6_d9`, these pass: notch symmetry (`0`
severed-bond difference), crack advance (`≥ 25 mm`), the sub-Rayleigh speed
bound, and "ran to the end".

**`m6_d9` also fails its notch-symmetry gate.** It severs `356 072` bonds at
the left notch and `356 132` at the right, a difference of 60 (`0.017 %`).
This is the same notch-end tie-break defect as the `Δx = 1.0 mm` diagnostic
below, now reached by the larger `m = 6` family on a lattice where `m = 4`
(`m4_d6`) is symmetric. Its angle asymmetry (`0.004°`) passes. Because of the
symmetry failure, treat its `53.20°` as indicative only.

**MPI gate (PASS):** `dx = 2.25 mm`, `16 020` points, 450 steps (`50.6 µs`),
`93 030` bonds broken at the final step. `2×1×1` and `2×2×1` were compared
with `1×1×1`. They have identical tag sets and a **`0.0`** maximum difference
in position, velocity, force, `θ`, weighted volume and damage. All values were
compared from `%.17e` dumps, which round-trip f64 exactly. Wall times on
`mini-1`: `n1 15.1 s`, `n2 11.7 s`, `n4 8.7 s`.

### Reading the result

- **`m`-convergence.** At fixed `δ` the gated angle depends only weakly on `m`:
  - `δ = 9 mm`, `m = 3 → 4 → 5 → 6`: `50.12° → 50.73° → 51.84° → 53.20°` (`m = 6` is indicative only; it fails notch symmetry)
  - `δ = 4.5 mm`, `m = 3 → 4`: `55.30° → 57.42°`
  - The PCA slope moves by `≤ 1.6°` per step (`64.57° → 67.64°` over `m = 3 → 6`).
  
  The angle is therefore governed by `δ`, not by `Δx`.
- **`δ`-convergence.** At both `m = 3` and `m = 4` the gated angle rises as `δ`
  shrinks, by about `2.4°` per mm. A least-squares line through each ladder
  (`delta_extrapolation_diagnostic` in the report; a **diagnostic added after
  the FAIL, not a gate**) reaches `δ → 0` at:
  - `m = 3`: **`65.70°`**
  - `m = 4`: **`65.44°`**
  
  Both are just under the `66°` lower bound and `4.5°` below Kalthoff's
  `≈ 70°`. The ladder is not in the asymptotic regime: `m = 4` gives the same
  angle at `δ = 9` and `7.2 mm`, then jumps by `6°` at `δ = 6 mm`. The
  extrapolation is therefore indicative only, not a converged value.
- **The crack path.** Every rung shows the same path. Each crack leaves the
  tip at about `45°` for roughly one horizon. It then runs at `≈ 60–65°` and
  curves toward the free side edge, which it reaches at `y ≈ 85–88 mm`. As `δ`
  shrinks, the `45°` near-tip segment shrinks with it, so the tip-anchored
  centroid angle climbs toward the PCA value (`62–67°`), which itself barely
  moves.
- **Spall crack.** Later in the run, a separate spall crack grows on the
  centreline from the back face (`x = W/2`, `y ≳ 70 mm`), driven by the
  reflected tensile wave. Inward branches from both notch cracks join it. The
  gate excludes this crack because it lies between the notches.
- **Comparison with other codes.** Other peridynamic codes report `65.3°`
  (PeriPy) and `65.7–66.5°` (dual-horizon PD) for this problem, against the
  same experimental `≈ 70°`. The extrapolated `≈ 65.5°` here is consistent
  with them, but it is an extrapolation and it is below the band.

**Diagnostic dx = 1.0 mm run (not gated, first attempt).** One run at
`Δx = 1.0 mm` (`W = 200 mm`, `180 000` points, `δ = 3 mm`, `1522 s` on `mini-2`)
gave a mean of `59.82°`. It had a `358`-bond left/right notch asymmetry and a
`2.07°` angle asymmetry, so it fails its own symmetry gates and is not used.
At this spacing, bonds that are mirror images about `y = notch_len` cross the
notch plane exactly at the notch end. A `W = 201 mm` retry put the notch planes
on lattice columns and was worse: `88 574` vs `34 244` severed bonds, and only
one crack grew. Every rung in the tables above avoids that tie: `notch_len/Δx`
is non-integer and the symmetry gate passes.

**Sensitivity (diagnostic, coarse rung, [`sensitivity.json`](sensitivity.json),
[`sensitivity.py`](sensitivity.py), run on `elizabeth-hpc`):**

| variant | angle | PCA |
|---|---|---|
| baseline (`ν = 0.30`) | 49.70° | 61.80° |
| `ν = 0.25` (bond-based-equivalent LPS; `s₀` from `G₀` at that `K`) | 56.30° | 64.72° |
| `ν = 0.30`, `s₀` of the `ν = 0.25` run | 52.33° | 63.09° |
| `damage_weighted_volume = "current"` | 48.17° | 56.97° |
| `surface_correction = "energy"` | 50.87° | 62.85° |
| loading `32 m/s` on two rows (Silling's 2002 rigid-impactor speed) | 57.06° | 74.91° |
| loading `22 m/s` on three rows (the PeriPy setup) | 48.49° | 71.62° |

- **Poisson's ratio.** Moving to `ν = 0.25` raises the angle by `6.6°`. About
  `2.6°` of that comes from the larger critical stretch and about `4°` from the
  constitutive change.
- **Quadrature.** No quadrature option closes the gap.
- **Loading.** Neither loading variant is a better match:
  - At `32 m/s` the ligament between the notches is crushed. Diffuse damage
    there inflates the PCA angle.
  - With `22 m/s` on three rows, damage first runs nearly along the notch axis
    for about `10 mm` before branching.
  
  Neither gives a single clean kinked crack, so the gated configuration keeps
  the equal-impedance `16.5 m/s`.

## Where this test is weak

- **The angle gate fails.** See the result above. It is reported as a FAIL,
  not tuned away. The band, the angle estimator and the damage threshold are
  the ones committed before the first run. The finer `m = 3` rungs, the
  `m = 4` ladder, the `m`-ladders and the `δ → 0` extrapolation were all added
  after the first FAIL to see where the trend goes. The band was not touched.
- **No rung is in the asymptotic regime.** The smallest `δ` that ran is
  `3.375 mm` (`m = 3`) or `4.5 mm` (`m = 4`). The `δ = 3.6 mm`, `m = 4` and
  `δ = 4.5 mm`, `m = 5` rungs (`246 420` points each) are WITHHELD: the second
  ran out of its wall-clock cap at `42 µs` on a Mac. Both need a dedicated
  Mac slot for about 2 h each at 8 ranks. The `≈ 65.5°`
  extrapolation rests on non-monotone data and is a diagnostic, not evidence
  of convergence.
- **Reference.** The 1987 chapter and Kalthoff (2000) were not obtainable. The
  reference is Kalthoff's own 1990 summary, read from an OCR'd scan, and it
  states only "about 70°". No experimental scatter is published there, so the
  band half-widths (`−4°/+2°`) are a judgement, not a measured uncertainty.
- **The angle estimator** is a damage-weighted centroid direction over the
  whole crack. It mixes the near-tip kink, which the model resolves badly,
  with the steady path. A curved crack does not have a single angle, and the
  experimental figure is itself an eyeballed straight-line angle.
- "1:1" is to within one lattice spacing: the simulated plate is
  `nx·Δx × ny·Δx × 9 mm` (`200.25 × 101.25`, `199.8 × 100.8`, `199.5 × 100.5`,
  `200.25 × 100.125 mm`), with the notches at `W/2 ± 25 mm` of that width.
- Plate thickness is resolved by only `3–10` points. The `m`-ladders reach
  `m = 6` at `δ = 9 mm` (but that rung fails notch symmetry), and `m = 4` at
  `δ = 4.5 mm`.
- The added rungs ran on x86-64 Linux, while the `m = 3` ladder ran on arm64
  macOS. The coarse rung reproduces to the printed digits on both, but the
  cross-platform match was not re-checked for every rung.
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
