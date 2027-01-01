# State-based (LPS) mode-I notched-plate fracture: δ- and m-convergence

**Fracture gate for the ordinary state-based tier (`soil_peri_state`).** A
rectangular brittle elastic plate (`45 × 36 × 12 mm`, periodic in `z` for 3-D
plane-strain interior families) carries a horizontal edge pre-notch
(`a₀ = 18 mm` at mid-height `y = 18 mm`). Top and bottom grip layers (`3 mm`)
are held at a prescribed far-field mode-I pre-strain while the interior
fractures freely via `soil_peri_state`'s allocation-free SoA critical-stretch bond
breakage (`mechanical_stretch = stretch - thermal_stretch > s₀`).

| | |
|---|---|
| **Evidence tier** | Convergence study (`δ`- and `m`-ladders) + discrete Griffith energy check + threshold bracket + thermal-stretch-aware fracture checks |
| **Independent reference** | 3-D LPS Griffith fracture-energy integral `G₀ = C_ω K δ s₀²` (`C_ω = 9/5` for `ω = 1/\|ξ\|`, `K = E/(3(1−2ν))`), Rayleigh wave speed bound `c_R`, mode-I symmetry plane `y = H/2`, and thermal-expansion / constrained-cooling mechanical stretch `s_mech = s − s_th` |
| **Primary citations** | Silling, Epton, Weckner, Xu & Askari, **J. Elasticity 88** (2007) 151–184; Silling & Askari, **Comput. Struct. 83** (2005) 1526–1535; Bobaru et al., **Int. J. Numer. Meth. Engng 77** (2009) 852–877; Ha & Bobaru, **Int. J. Fract. 162** (2010) 229–244; Oterkus, Madenci & Agwai, **J. Mech. Phys. Solids 64** (2014) 1–23 |
| **Parallelism** | Single-process (`--no-default-features --features precision-double`) |

Material (soda-lime glass at its physical Poisson's ratio `ν = 0.22 ≠ ¼`):
`E = 72 GPa`, `ν = 0.22` (`K = 42.857 GPa`), `ρ = 2440 kg/m³`, `G₀ = 135 J/m²`,
`c_R ≈ 3172 m/s`. An additional check runs at `ν = 0.30` (`K = 60.0 GPa`,
`c_R ≈ 3120 m/s`). Quadrature options: `influence = "inverse_length"`,
`partial_volume = "linear"`, `weighted_volume = "discrete"`,
`surface_correction = "energy"`, `damage_weighted_volume = "reference"`.

## Checks and pass bands

Every band is stated in [`sweep.py`](sweep.py) prior to running:

| # | check | pass band |
|---|---|---|
| 1 | Griffith `s₀ ↔ G₀` relation & `m`-convergence | analytic round-trip `< 1e-6`; discrete `G₀_measured` within `15%` at `m = 3` and `5%` at `m = 4` |
| 2 | Baseline mode-I crack (`ν = 0.22`, `δ = 3 mm`, `m = 3`) | monotone tip advance `> 15 mm`, `0 < v < c_R`, `≥ 55%` of damaged points within `\|y − y_mid\| < 1.5 Δx`, crack span `≥ 60%` of plate width |
| 3 | Emergent Griffith threshold | sub-critical `ε = 1.5e-4` stays dormant (`tip ≤ a₀ + 2 Δx`); super-critical `ε = 4.2e-4` advances `> 15 mm` |
| 4 | Non-quarter Poisson's ratio (`ν = 0.30`) | discrete `G₀` within `15%`, monotone sub-Rayleigh advance `> 15 mm` |
| 5 | `δ`-convergence ladder (`m = 3`, `δ = 4.5, 3.0, 2.25 mm`) | all 3 rungs monotone & sub-Rayleigh; finest-pair speed rel diff `≤ 25%`; damage band width narrows with `δ` |
| 6 | `m`-convergence ladder (`δ = 3.0 mm`, `m = 2, 3, 4`) | all 3 rungs monotone & sub-Rayleigh; `G₀_measured` error at `m = 4` `≤ 5%`; finest-pair speed rel diff `≤ 20%` |
| 7 | Thermal-stretch-aware fracture | stress-free expansion (`+2 s₀`) → `max_damage == 0.0`; sub-critical constrained cooling (`−0.5 s₀`) → dormant; super-critical constrained cooling (`−1.5 s₀`) → `max_damage ≥ 0.5` |

## Latest committed run (`macos-arm64-a` / `macos-arm64-b`, `arm64-darwin`)

![Fracture convergence summary](plots/fracture_convergence.png)

All **7/7 checks PASS** (recorded in [`fracture_report.json`](fracture_report.json)):

| case | host (`arm64-darwin`) | `δ` [mm] | `Δx` [mm] | `m` | `ν` | `G₀_meas` [J/m²] (err) | `v` [m/s] | `band_width` [mm] | `final_tip_x` [mm] | wall [s] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `delta_4p5` | `macos-arm64-a` | 4.50 | 1.50 | 3 | 0.22 | 136.44 (+1.06%) | 2142.9 | 1.50 | 42.75 | 17.7 |
| `delta_3p0` | `macos-arm64-a` | 3.00 | 1.00 | 3 | 0.22 | 136.31 (+0.97%) | 2000.0 | 1.00 | 44.50 | 104.3 |
| `delta_2p25` | `macos-arm64-a` | 2.25 | 0.75 | 3 | 0.22 | 136.26 (+0.93%) | 2013.9 | 0.75 | 43.88 | 306.7 |
| `m_2` | `macos-arm64-a` | 3.00 | 1.50 | 2 | 0.22 | 137.22 (+1.65%) | 1805.6 | 1.50 | 44.25 | 9.0 |
| `m_4` | `macos-arm64-b` | 3.00 | 0.75 | 4 | 0.22 | 135.60 (+0.44%) | 2013.9 | 0.79 | 43.88 | 704.2 |
| `subcrit` | `macos-arm64-a` | 3.00 | 1.00 | 3 | 0.22 | 136.31 (+0.97%) | — | 0.00 | 17.50 (dormant) | 188.3 |
| `nu_030` | `macos-arm64-b` | 3.00 | 1.00 | 3 | 0.30 | 136.31 (+0.97%) | 281.0 | 7.37 | 36.50 | 408.0 |
| `thermal_free` | `macos-arm64-b` | 3.00 | 1.50 | 2 | 0.22 | 137.24 (+1.66%) | — | 0.00 | `max_damage = 0.0000` | 0.8 |
| `thermal_subcrit` | `macos-arm64-a` | 3.00 | 1.50 | 2 | 0.22 | 137.22 (+1.65%) | — | 0.00 | 15.75 (dormant) | 1.7 |
| `thermal_shock` | `macos-arm64-a` | 3.00 | 1.50 | 2 | 0.22 | 137.22 (+1.65%) | — | 18.00 | `max_damage = 1.0000` | 0.3 |

- **Griffith energy (`m`-ladder):** discrete LPS bond-energy sum converges monotonically from `+1.65%` (`m = 2`) → `+0.97%` (`m = 3`) → `+0.44%` (`m = 4`).
- **`δ`-convergence (`m = 3`):** crack speed stabilizes (`2142.9 → 2000.0 → 2013.9 m/s`, `0.7%` finest-pair difference) and damage band width narrows linearly with `δ` (`1.50 → 1.00 → 0.75 mm`).
- **`m`-convergence (`δ = 3.0 mm`):** crack speed converges (`1805.6 → 2000.0 → 2013.9 m/s`, `0.7%` between `m = 3` and `m = 4`).
- **Baseline mode-I path:** `100.0%` of damaged points lie within `1.5 Δx` of `y = 18 mm`, spanning `44.0 mm` of the `45 mm` width.
- **Thermal-stretch-aware breakage:** stress-free affine expansion at `+2 s₀` produces exact zero damage (`max_damage = 0.0000`); constrained cooling at `−0.5 s₀` remains dormant; constrained cooling at `−1.5 s₀` fractures bonds (`max_damage = 1.0000`).

## Where this test is weak

- **The real toughness is not the stated `135 J/m²`.** `s₀` comes from `G₀ = (9/5) K δ s₀²`, which
  holds only at `ν = ¼`. The toughness of a slowly growing crack is about 9 to 12 % higher at `ν = 0.22`
  and 15 to 19 % lower at `ν = 0.30` (`nu_030`). The Griffith check uses the same relation and cannot
  show this: `G₀_meas` tests the quadrature.
- **Three rungs per ladder** is the minimum to observe convergence and offers no redundancy against a single outlier rung.
- **Dynamic crack speed is checked for self-convergence and sub-Rayleigh boundedness**, not against a closed-form elastodynamic crack-tip speed solution (finite plate reflections interact with the crack tip).
- **Single-process only.** Multi-rank MPI invariance of state-based bond breakage is not exercised by this gate (elastic MPI invariance is gated separately in `examples/pd_state_mpi_invariance`).
- **`nu_030` runs at the same pre-strain (`4.2e-4`) as `nu = 0.22`** (`65%` of its smaller `s₀ = 6.45e-4`), which produces mild off-plane micro-branching (`band_width = 7.37 mm`) and slower `x`-projection speed (`281 m/s`) than the `ν = 0.22` glass cases.
- **Thermal-stretch checks prescribe uniform `PeriStateAtom::thermal_stretch`** directly rather than coupling a transient heat-conduction solve from `PeriThermalPlugin`.

## Running it

```bash
python3 examples/st_plate_fracture/sweep.py
```

Individual groups or cases can be run concurrently and merged:

```bash
python3 examples/st_plate_fracture/sweep.py --group delta
python3 examples/st_plate_fracture/sweep.py --group m
python3 examples/st_plate_fracture/sweep.py --group checks
python3 examples/st_plate_fracture/sweep.py --analyze-only
```

Re-render [`plots/fracture_convergence.png`](plots/fracture_convergence.png) from
[`fracture_report.json`](fracture_report.json) without re-running simulations:

```bash
python3 examples/st_plate_fracture/sweep.py --plot-only
```
