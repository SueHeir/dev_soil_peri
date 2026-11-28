# dev_soil_peri Scientific Validation

This document is restricted to **physical/scientific** validation: comparison of
a dev_soil_peri result with a closed-form analytical reference, an experimental
or empirical reference, a published simulation, or another solver.

Numerical convergence, reproducibility, MPI correctness, API contracts and build
compatibility are tracked separately in [`VERIFICATION.md`](VERIFICATION.md).

The structure, the evidence-tier vocabulary, and the requirement that each entry
state its result and then say plainly where it is weak are copied from
[`dirt/examples/VALIDATION.md`](https://github.com/SueHeir/dirt).

> **Repository disclaimer applies, and it matters more here than in DIRT.** This
> is a `dev_`-prefixed tier: the peridynamics is implemented by an AI agent, the
> repository owner states in `DISCLAIMER.md` that they have not personally read
> or reviewed everything here, and no peridynamics practitioner has reviewed
> these gates. Nothing below is a research result.

## Read this first: where the ledger actually stands

dev_soil_peri has **one** scientifically-referenced example,
[`bb_plate_fracture`](bb_plate_fracture/), carrying five checks. They break down
as:

- **check 1** has two halves, split as entries 1a and 1b below: an **algebraic
  self-consistency** inversion of the library's own formula, and a
  **discrete-quadrature** check of the Silling–Askari fracture-energy integral
  that passes a ±30% band at 82% of the target;
- **check 2** compares against a **curve digitized by hand from another
  peridynamics simulation** (Ha & Bobaru 2010 Fig. 11(d)), after normalizing
  both axes;
- **checks 3, 4 and 5** are **qualitative**: a sub-Rayleigh speed bound, a
  straight crack on a symmetry plane, and the existence of a load threshold.

There is **no analytical elasticity check, no experimental anchor, no cross-code
comparison, and no convergence study anywhere in this repository.** In DIRT's
terms the whole tier sits at the bottom of the ladder: it has an
*empirical/qualitative* comparison against a published *simulation*, and nothing
in the *analytical* or *cross-code* columns that DIRT's strongest benchmarks
occupy. The elastic constitutive constant `c = 18K/(πδ⁴)` on which every number
below depends is **never compared to a measurable elastic quantity** — see
Missing validation item 1.

**Does the suite catch bugs?** Nothing in this repository's git log or example
READMEs records these gates driving a *physics* fix, unlike DIRT's
oblique-impact benchmark (which drove two contact-model corrections). What the
gates here have driven is decomposition invariance and the substrate-API
migration — real work, but not evidence about the constitutive law.

## Evidence tiers

Decreasing strength, following DIRT:

- **Analytical** — a closed-form reference derived independently of the code.
- **Cross-code** — agreement with another solver. *dev_soil_peri has none.*
- **Published simulation** — a digitized curve from someone else's simulation of
  the same problem. This tests whether two implementations of the same model
  family agree in a regime, not whether either is right.
- **Empirical / qualitative** — a functional form, a limiting bound, or a trend.
- **Self-consistent** — the reference is computed from the same inputs the code
  was given; confirms a model returns its own input. Reported, but it is not
  validation.

## Provenance of every number in this file

Every result below was obtained **by running the gate**, not read off a
committed log. Runs were executed from this worktree at commit `30539e2`
(`Cargo.lock` pinning soil `3c274b68`, grass `becbc61e`) as fleet queue job
**5989** on 2026-11-28:

| step | command | exit |
|---|---|---|
| 4 | `$BENCH_PYTHON examples/bb_plate_fracture/verify.py` | **0** (5/5 checks PASS) |
| 5 | `$BENCH_PYTHON examples/peri_family_consistency/sweep.py` | **0** (verification, see other file) |
| 6 | `$BENCH_PYTHON examples/bb_plate_fracture/verify_decomposition.py` | **0** (verification) |
| 7 | `cargo run --release --no-default-features --features precision-double --example bb_bar_tension -- examples/bb_bar_tension/config.toml` | **0** |

Re-running `verify.py` left `bb_plate_fracture/plots/validation.png`
byte-identical to the committed file, so the committed figure is this run's
figure.

## Index

| entry | reference | tier | status |
|---|---|---|---|
| [1a](#1a-critical-stretch-to-fracture-energy-round-trip) `bb_plate_fracture` s₀↔G₀ round-trip | Silling & Askari (2005) relation, re-derived in the example | self-consistent | PASS (exact) |
| [1b](#1b-discrete-bond-energy-sum-across-the-crack-plane) `bb_plate_fracture` discrete bond-energy sum | Silling & Askari (2005) fracture-energy integral | analytical, discretization-limited | PASS at 82% of G₀ in a ±30% band |
| [2](#2-digitized-ha-and-bobaru-2010-fig-11d-crack-trajectory) `bb_plate_fracture` crack trajectory | Ha & Bobaru (2010) Fig. 11(d), digitized by hand | published simulation | PASS, loose and normalized |
| [3](#3-emergent-sub-rayleigh-crack-speed) `bb_plate_fracture` sub-Rayleigh speed | elastodynamic limiting speed | qualitative bound | PASS (very wide band) |
| [4](#4-mode-i-crack-path) `bb_plate_fracture` mode-I path | Ha & Bobaru (2010) straight-crack morphology | qualitative | PASS with thin margin |
| [5](#5-emergent-griffith-threshold) `bb_plate_fracture` Griffith threshold | the model's own s₀ | qualitative / self-consistent | PASS, brackets a factor 3.3 |
| [6](#6-bb_bar_tension-elastic-nonlocal-bar-no-reference-no-gate) `bb_bar_tension` | **none** | **ungated demo** | **no scientific claim** |

Shared setup for entries 1–5 (`bb_plate_fracture/config.toml`,
`main.rs`): soda-lime glass, E = 72.0 GPa, ρ = 2440 kg/m³, ν = ¼ (fixed by
bond-based PD), so K = 2E/3 = 48.0 GPa; G₀ = 135 J/m²; horizon δ = 3 mm,
Δx = 1 mm, m = δ/Δx = **3**; 50 × 40 × 8 mm plate, 16 000 points; edge pre-notch
a₀ = 20 mm at mid-height; affine mode-I pre-stretch ε applied once and the
top/bottom edges then held; 3000 steps × 2e-8 s = 60 µs. The derived constants
are c = 3.39531e21 N/m⁶ and s₀ = 7.21688e-4.

---

# Tier 1 — Constitutive relations

## 1a. Critical-stretch to fracture-energy round trip

**Tier:** **self-consistent.** Not validation; recorded because it is what the
gate actually checks.
**Reference:** `s₀ = √(5 G₀ / (9 K δ))` — Silling & Askari, *Comput. Struct.*
**83** (2005) 1526, the 3-D constant-micromodulus bond-based model. `peri_atom`
computes s₀ from the configured G₀ with this relation
(`crates/peri_atom/src/lib.rs:146`); `bb_plate_fracture/main.rs:210` recomputes
`G₀ = 9 K δ s₀²/5` from that s₀.
**Pass band:** `|G₀_analytic − G₀| / G₀ < 1e-3`.
**Result — run, exit 0:** `G0_analytic = 135.000 J/m²` against the configured
`135.0` — exact.

**Honest read:** this is **an algebraic inversion of the same equation, written
twice.** It can only fail if one of the two transcriptions is wrong, which makes
it a useful cheap transcription guard and nothing more. It establishes no
physical fact: it does not test that the critical stretch is right for glass,
that the energy bookkeeping of the discretised model matches the continuum
integral (that is 1b), or that a real crack consumes G₀ per unit area. Reporting
it as "validates the Griffith relation", as the example README does, overstates
it.

## 1b. Discrete bond-energy sum across the crack plane

**Tier:** **analytical**, discretization-limited — the strongest entry in this
ledger.
**Reference:** the Silling & Askari (2005) fracture-energy integral for the
constant-micromodulus bond-based model, i.e. the work to break every bond
crossing a unit area of plane at stretch s₀. `main.rs:148` sums
`½ c s₀² r₀ V_i V_j` over every reference bond crossing `y = H/2` from a
**lower** endpoint lying in an interior patch kept ≥ δ from every free surface
and from the notch (`x ∈ [a₀+δ, W−δ]`, `z ∈ [δ, T−δ]`), and divides by the patch
area. That is a genuine discrete quadrature of the continuum integral the
closed-form relation comes from, not a restatement of it.
**Pass band:** `0.70 < G₀_measured / G₀ < 1.30`.
**Result — run, exit 0:** `G0_measured = 110.7 J/m²` = **82.0% of G₀**, i.e. 18%
low. PASS.

![bb plate fracture validation](bb_plate_fracture/plots/validation.png)

*Four-panel gate figure; the lower-left panel is this check, with the ±30%
discrete-sum band shaded. Upper panels are entry 2; lower-right is entry 4.
Regenerated by this run, byte-identical to the committed figure.*

**Honest read, and the three ways this is weak.** First, it uses the library's
own `c` and `s₀` as inputs, so it checks the **lattice quadrature** of the energy
integral, not the constitutive constants: a wrong `c` would shift both the
analytic and measured sides and could pass. Second, the 18% deficit is real and
expected — it is the well-known surface/partial-volume quadrature
underestimate of the bare constant-micromodulus model at m = 3, and
dev_soil_peri implements **no partial-volume or surface correction** — but the
gate *accommodates* it with a ±30% band rather than *demonstrating* it by
showing the deficit shrink as m rises. At a single m there is no way to tell the
known quadrature deficit from an unknown bug of the same size. Third, a ±30%
band on the quantity that sets the fracture energy is very wide: a 25% error in
`c` would pass this gate silently. The fix for all three is an m-convergence
ladder (Missing validation item 4).

---

# Tier 2 — Fracture dynamics against a published peridynamic simulation

## 2. Digitized Ha and Bobaru 2010 Fig. 11d crack trajectory

**Tier:** **published simulation** — explicitly *not* experiment.
**Reference:** Ha & Bobaru, *Int. J. Fract.* **162** (2010) 229, Fig. 11(d),
**orange curve, labelled in `verify.py` as "crack speed by peridynamics
(horizon = 0.5 mm)"** for a soda-lime-glass plate. The 21 (t, v) points are
hard-coded in `verify.py:68` (`REFERENCE_SPEED_DIGITIZED`), "digitized manually
from the published plot", and trapezoidally integrated to a crack-extension
curve. Integrated, the reference covers **43.2 mm of extension over a 32 µs
active window, mean speed 1350.6 m/s**.
**Pass band:** on curves normalized to [0,1] in *both* time and extension over
each one's active window — RMSE ≤ 0.25, max pointwise error ≤ 0.40 — plus a
*dimensional* mean-speed ratio in 0.65–1.35.
**Result — run, exit 0:** normalized **RMSE 0.139** (tol 0.25), **max 0.230**
(tol 0.40), measured mean speed **1714 m/s** vs reference 1351 m/s, **ratio
1.27** (tol 0.65–1.35). PASS.

**Honest read — this is the only external reference in the repository, and it is
weak in five specific ways.**

1. **It is another simulation, not an experiment.** The digitized curve is the
   paper's *peridynamic* result. Agreement tests whether two bond-based PD
   implementations land in the same regime; it cannot establish that either
   matches a cracking glass plate. DIRT's ledger is explicit that even
   LAMMPS-level agreement "tests implementation consistency under a shared
   contact model, not correctness against physical reality"; this is a weaker
   version of that.
2. **The reference horizon is six times smaller than the one used here.** The
   digitized curve is for δ = 0.5 mm; this example runs δ = 3 mm. In
   peridynamics δ is a material length scale, not a mesh parameter — the answer
   genuinely changes with it (that is what δ-convergence studies measure). So
   this is **not a like-for-like comparison**, and the agreement obtained
   carries an unquantified δ mismatch.
3. **Both axes are normalized away.** `normalized_active_curve` maps each
   curve's active window to [0,1] × [0,1]. The simulated crack covers 24.0 mm in
   14 µs; the reference covers 43.2 mm in 32 µs. After normalization the RMSE
   measures only the *shape* of a monotone ramp, and any smooth monotone
   trajectory scores well — which is most of why RMSE 0.139 looks good. The only
   quantity that survives normalization is the mean speed.
4. **The one dimensional number sits near its band edge.** Ratio 1.27 against a
   1.35 limit: the measured crack runs 27% faster than the reference, using 59%
   of the available margin. That is a PASS, not an agreement.
5. **The digitization is unauditable.** There is no committed digitizer output,
   no figure crop, no uncertainty estimate, and no copy of the paper in the
   repository; the 21 points exist only as a literal in a Python file. Nobody can
   check them without buying the paper. DIRT's analogous benchmark commits
   `data/potyondy_cundall_2004_fig8a_digitized.csv` as a separate, inspectable
   file with its normalization documented — that is the standard to meet.

   Additionally, the loading protocols differ: this example applies an
   **instantaneous affine pre-stretch** and then holds the edges, a step load;
   that is not the traction protocol of the reference problem. The comparison is
   therefore of two different experiments on the same material.

## 3. Emergent sub-Rayleigh crack speed

**Tier:** **qualitative bound** (elastodynamics).
**Reference:** a crack in an elastic solid cannot exceed the Rayleigh speed.
`verify.py:59` uses `C_RAYLEIGH = 3160.0 m/s`, annotated "soda-lime glass ≈ 0.92
c_s". That number is **uncited in the repository** but it is reconstructible from
the configured material: with ν = ¼, G = E/(2(1+ν)) = 28.8 GPa and
√(G/ρ) = 3435.6 m/s, so 0.92 c_s = 3160.7 m/s. It is therefore self-consistent
with the config rather than an independent literature value.
**Pass band:** monotone tip advance, net advance > 15 mm, and
0 < v < 3160 m/s.
**Result — run, exit 0:** tip **0.0185 → 0.0495 m**, monotone, net advance from
the nominal notch 29.5 mm (gate > 15 mm), **v = 1714 m/s = 0.50 c_s =
0.54 c_R**. PASS. (The gate prints these
at three decimals as `tip 0.018->0.050`; the full-precision values are lattice
coordinates, points sitting at 0.0005 + k·Δx. The reported front starts at
18.5 mm rather than the nominal a₀ = 20 mm because `tip_x` is the
furthest-forward on-plane point whose damage exceeds the example's
`CRACK_DAMAGE` = 0.35 threshold, and the lattice layer at the notch end is only partly
unbonded; `verify.py` nonetheless measures extension from a₀ = 20 mm, so the
simulated active window opens at step 200, t = 4 µs, tip = 23.5 mm.)

**Honest read:** the band spans a factor of ∞ on one side and the entire physical
range on the other — any finite forward crack speed passes. It is a
**not-obviously-broken check**, valuable as a tripwire for a sign error or a
superluminal instability, and nothing more. The measured 0.50 c_s is in the
plausible band for dynamic brittle fracture, but no reference pins what this
configuration *should* give, so "0.50 c_s" is an observation, not a validated
quantity. The monotonicity requirement is also partly structural: bond breakage
is irreversible by construction (`BOND_BROKEN` is never cleared), so a
*non*-monotone damage-based tip would require a bug in the reduction, not in the
physics.

## 4. Mode-I crack path

**Tier:** **qualitative** morphology.
**Reference:** Ha & Bobaru (2010) report a straight crack on the symmetry plane
at low applied load (and branching at higher load, which this repository does not
test).
**Pass band:** of points with damage > 0.35, more than **55%** must lie within
±1.1 mm of y = H/2, and their x-span must exceed **0.6 W** = 30 mm.
**Result — run, exit 0:** **61%** on the plane, span **49 mm** of a 50 mm width.
PASS.

**Honest read:** 61% against a 55% gate is a **thin margin on a gate that looks
set just under the observed value** — 6 points of headroom on a fraction that
mixes the crack with the plate's damaged free-surface skin. "Straightness" is
measured as membership of a ±1.1 mm band rather than as an RMS deviation from
the symmetry plane or a path-tortuosity measure, so a crack that wandered within
the band would score identically to a perfect one. And the evidence is weak in
principle: the geometry, the notch and the loading are all symmetric about
y = H/2, so *any* implementation without a symmetry-breaking defect produces a
straight crack there. This check mostly detects asymmetric bugs, not fracture
physics.

## 5. Emergent Griffith threshold

**Tier:** **qualitative, partly self-consistent.**
**Reference:** the model's own critical stretch s₀ = 7.21688e-4. No independent
Griffith or LEFM load is computed.
**Pass band:** at ε = 1.5e-4 the tip must stay within 2 mm of the notch; at
ε = 5.0e-4 it must advance more than 15 mm.
**Result — run, exit 0:** sub-critical ε = 1.5e-4 leaves the tip at **0.0185 m**
— dormant, i.e. no advance at all from its step-0 value; super-critical
ε = 5.0e-4 runs to **0.0495 m**, the last lattice layer at the far edge. PASS.

**Honest read:** this is the most *physically interesting* of the five — it shows
the crack respects an energy threshold and does not run at any load, which is the
qualitative behaviour fracture mechanics requires, and the sub-critical run is
cleanly dormant rather than marginally slow. But the threshold it demonstrates is
**the model's own s₀**, so this is self-consistent: it confirms the critical
stretch is actually enforced. It brackets the threshold only between 1.5e-4 and
5.0e-4, **a factor of 3.3** — no bisection, so the realized threshold strain is
unknown to within half an order of magnitude. Turning this into real validation
needs an independent LEFM prediction for this geometry (K_I = σ√(πa) with a
finite-width correction, against K_Ic = √(E G₀/(1−ν²))) and a band around it; see
Missing validation item 9.

---

# Tier 3 — Ungated

## 6. bb_bar_tension: elastic nonlocal bar, no reference, no gate

**Tier:** **none.** This example has no README, no reference, no `sweep.py`, no
assertion, and no entry in `validation/manifest.toml`. It is listed here so the
inventory is complete and so nobody mistakes it for evidence.
**Setup:** PMMA-like bar, E = 3.0 GPa, ρ = 1190 kg/m³, s₀ = 0.05 given directly;
δ = 1.5 mm, Δx = 0.5 mm (m = 3); 40 × 4 × 4 mm, 5120 points, 393 608 family
entries; left grip held, right grip pulled at 2 m/s; 8000 × 5e-8 s = 400 µs.
**Result — run, exit 0:** completes 8000 steps; kinetic energy rises
monotonically 1.523e-4 → 5.123e-4 J as the grip does work; `max_damage = 0.000`
and `Σdamage = 0.00` at **every** report, i.e. **no bond ever breaks**.

**Honest read:** nothing is checked, so nothing is validated. The run is not
even self-consistent with its own module doc, which says bonds "that exceed the
critical stretch break, and the damage field records where" — at these settings
they never do (the top-level README's table is the accurate one: "no failure").
This is the repository's single biggest missed opportunity: a fixed-free elastic
bar is the cheapest *analytical* validation available for this physics, and the
sibling repo `dev_soil_mpm` already gates exactly that problem against the
closed-form period with a resolution ladder. See Missing validation item 1.

---

## Summary table

| Entry | Reference | Tier | Status / main gap |
|---|---|---|---|
| 1a s₀↔G₀ round-trip | Silling & Askari (2005) relation, written twice | self-consistent | PASS exact; an algebraic transcription guard, no physical content |
| 1b discrete bond-energy sum | Silling & Askari (2005) fracture-energy integral | analytical (discretization-limited) | PASS at 82% of G₀ in a ±30% band; uses the library's own c and s₀, single m = 3, band too wide to catch a 25% error in c |
| 2 crack trajectory | Ha & Bobaru (2010) Fig. 11(d), hand-digitized, δ = 0.5 mm | published simulation | PASS: RMSE 0.139/0.25, max 0.230/0.40, speed ratio 1.27/1.35; both axes normalized, 6× horizon mismatch, step vs traction loading, digitization unauditable |
| 3 sub-Rayleigh speed | elastodynamic limit, c_R = 3160 m/s reconstructed from the config | qualitative bound | PASS at 0.50 c_s; band admits any finite speed |
| 4 mode-I path | Ha & Bobaru (2010) straight-crack morphology | qualitative | PASS 61% on plane vs a 55% gate, span 49/50 mm; thin margin, symmetric-by-construction |
| 5 Griffith threshold | the model's own s₀ | qualitative / self-consistent | PASS; brackets the threshold only to a factor 3.3, no independent LEFM load |
| 6 `bb_bar_tension` | **none** | **ungated** | **no claim**; never breaks a bond, no analytical comparison |

## What is not validated

- **Elastic response.** Nothing compares the implemented nonlocal elasticity to
  any measurable elastic quantity — not a wave speed, not a natural frequency,
  not a static stiffness. `c = 18K/(πδ⁴)` is used by every number above and is
  checked by nothing.
- **Poisson's ratio.** Bond-based PD's defining restriction, ν = ¼, is asserted
  in code (`K = 2E/3`) and measured nowhere.
- **Convergence.** No m-convergence, δ-convergence or timestep study exists, so
  no result above can be separated into model error and discretization error.
- **Any experiment.** The single external reference is a digitized simulation
  curve. There is no experimental anchor of any kind.
- **Any second code.** There is no cross-code comparison — nothing against
  LAMMPS's `PERI` package, nothing against Peridigm, no second bond-based PD
  implementation of any kind. DIRT's ledger leans heavily on LAMMPS for exactly
  this role; the peridynamics tier has no equivalent. See Missing validation
  item 3, which also records why it is not merely a matter of running `lmp`.
- **Crack branching**, the discriminating observable of dynamic PD fracture,
  named in `config.toml`'s own reference note and tested nowhere.
- **Surface (skin) effect.** No partial-volume or surface correction is
  implemented; the resulting boundary-layer softening and the 18% energy deficit
  are acknowledged in comments, never measured.
- **Crack-face contact.** Silling & Askari's short-range repulsive force is not
  implemented, so nothing stops closed crack faces interpenetrating, and no gate
  would notice.
- **Multi-material bonds.** `micromodulus_ij` averages and
  `critical_stretch_ij` takes the minimum; no example uses two materials and
  neither mixing rule is validated.
- **Energy conservation** of the PD velocity-Verlet loop, in any configuration.
- **Periodic boundaries.** `scan_family_cell` (`crates/peri_bond/src/lib.rs:258`)
  implements minimum-image wrap, but
  all three examples use `boundary_* = "fixed"` and both unit tests use
  `BoundaryType::Fixed`, so that code path is never executed by any gate.
- **State-based PD** (`peri_state`), named in the README as the next tier, does
  not exist.

---

# Missing validation, ranked

Physics dev_soil_peri *implements* but does not validate against an independent
reference, worst gap first. Each is emitted as a `FOLLOWUP` line for the fleet
planner. Sibling benchmarks found with
`~/projects/repo-atlas/bin/atlas similar dev_soil_peri <path> --other-repos` are
named so each new benchmark can copy a working pattern from this stack rather
than start from scratch.

> **The literature pointers below are starting points, not verified citations.**
> No PDF of any of them is present in this repository and none was read while
> writing this index; the author, year, journal and volume are given so the
> benchmark goal can find the paper, and **whoever builds the benchmark must
> read the source and take the reference value and band from it** rather than
> from this file. The same applies to Ha & Bobaru (2010) in entry 2, whose
> figure is quoted here only as `verify.py` labels it.

### 1. Elastic response — no analytical reference at all *(highest)*

The constitutive core of the method — `c = 18K/(πδ⁴)` with the pairwise force
`f = c·s·ŷ` weighted by `V_i V_j` — has **zero** independent validation. Every
entry above inherits whatever error `c` carries. A fixed-free bar has analytical
natural frequencies and a known longitudinal wave speed √(E/ρ) = 1587.8 m/s for
the `bb_bar_tension` material (dilatational 1739.3 m/s at ν = ¼), and
`bb_bar_tension` already builds that bar and throws the result away. The sibling
`dev_soil_mpm/examples/vibrating_bar` gates exactly this problem for MPM against
the closed-form period with a gated resolution ladder and a deliberately-failing
negative control; `field/examples/mpm_elastic_bar` and DIRT's
`bond_fiber_tensile` (fitted E = 1.000050 GPa vs input 1.000001 GPa) are the
same pattern one layer down.

`FOLLOWUP: sg-dev_soil_peri-bench-elastic-bar — turn bb_bar_tension into examples/bench_peri_elastic_bar/ with a README, a sweep.py that regenerates committed plots, and a PASS/FAIL band: measure the longitudinal wave transit time and the fixed-free natural period of an undamped bar and gate them against the analytical values for the configured E, rho and nu=1/4, with the band stated in the README. Copy the ladder and negative-control structure of dev_soil_mpm/examples/vibrating_bar/sweep.py. Do not change any physics or existing band.`

### 2. Poisson's ratio ν = ¼ — the model's defining restriction, unmeasured

Bond-based PD *cannot* represent ν ≠ ¼; the code encodes this as `K = 2E/3`
(`crates/peri_atom/src/lib.rs:14`, README "Theory in one paragraph"). Nothing
measures the transverse contraction of a uniaxially loaded specimen. This is the
cheapest sharp falsifiable test available: it is analytical, it needs no new
physics, and it simultaneously checks that K, c and the force assembly are
wired consistently. A ν that came out at 1/3 or 0 would invalidate every
fracture-energy number above, and today nothing would notice.

`FOLLOWUP: sg-dev_soil_peri-bench-poisson-ratio — add examples/bench_peri_poisson/ measuring the transverse-to-axial strain ratio of a uniaxially stretched bond-based PD block in its interior (sampling >= delta from every free surface to exclude the skin effect) and gate it against nu = 0.25 with a stated band; report the surface-layer value separately as the known uncorrected skin effect.`

### 3. Cross-code comparison against a second bond-based PD implementation

DIRT's ledger leans on LAMMPS for most of its strongest entries; this tier has
no second code at all. The comparison is unusually available here, because
LAMMPS's `PERI` package implements the *same* model — `pair_style peri/pmb`
is prototype-microelastic-brittle bond-based peridynamics with a constant
micromodulus and a critical-stretch failure criterion, i.e. the law in
`crates/peri_bond`. Matching a dev_soil_peri run against it would independently
exercise `c`, `s₀`, the `V_i V_j` weighting and the family construction in one
go, which is what items 1 and 2 do analytically and this would do against
another implementation.

**Prerequisite, measured:** the LAMMPS on this box (`lmp`, 22 Jul 2025 Update 4)
reports installed packages `BPM EXTRA-FIX EXTRA-PAIR GRANULAR MISC RIGID` — it
does **not** include `PERI`, so this needs a LAMMPS rebuild with
`-D PKG_PERI=on` before any comparison can be run. DIRT's benchmarks already
contain the harness pattern for driving `lmp` from a `sweep.py` and comparing
trajectories.

`FOLLOWUP: sg-dev_soil_peri-crosscode-lammps-peri — rebuild the local LAMMPS with PKG_PERI=on, then add examples/bench_peri_lammps_crosscode/ matching a dev_soil_peri bond-based run against LAMMPS pair_style peri/pmb on the same lattice, horizon, micromodulus and critical stretch, gating displacement and bond-breakage trajectories against the LAMMPS result with stated bands. State explicitly in the README that shared-model agreement tests implementation consistency, not physical correctness. Follow the lmp-driving harness in dirt/examples/bench_hertz_rebound/sweep.py.`

### 4. m- and δ-convergence — every number is from a single mesh

All results are at m = δ/Δx = 3 and one δ. The 18% fracture-energy deficit in
entry 1b is attributed to coarse-mesh quadrature, but that attribution is
*asserted*: nothing shows it shrinking. Without a ladder, model error and
discretization error cannot be separated, and the ±30% band in 1b cannot be
tightened. Bobaru et al., *Int. J. Numer. Meth. Engng* **77** (2009) 852
("Convergence, adaptive refinement, and scaling in 1D peridynamics") defines the
m-convergence and δ-convergence protocols to follow. DIRT's
`bench_convergence` is the in-stack precedent.

`FOLLOWUP: sg-dev_soil_peri-bench-convergence — add examples/bench_peri_convergence/ with an m-convergence ladder (m = 2,3,4,6 at fixed delta) and a delta-convergence ladder (delta shrinking with m fixed), gating that the discrete fracture-energy sum of bb_plate_fracture approaches G0 monotonically as m rises and that the elastic response converges under delta refinement; cite Bobaru et al. 2009 IJNME 77:852 for the protocol and follow dirt/examples/bench_convergence.`

### 5. Crack speed against an experiment rather than a simulation

The only crack-dynamics reference is another PD code's curve, at a 6× different
horizon, compared after normalizing both axes. The field's standard experimental
anchor is Kalthoff & Winkler's (1988) edge-impact test, used as the canonical PD
fracture validation (Silling 2001; Ha & Bobaru 2010; Agwai, Guven & Madenci
2011), where the ~70° crack angle in maraging steel is the measured observable;
the Bowden/Field soda-lime-glass branching experiments are the other.

`FOLLOWUP: sg-dev_soil_peri-bench-kalthoff-winkler — add examples/bench_peri_kalthoff_winkler/ reproducing the Kalthoff-Winkler edge-impact pre-notched plate and gating the measured crack-propagation angle against the published experimental crack-propagation angle (approximately 70 degrees for maraging steel; take the exact value and tolerance from the source, not from this file) with a stated band, so the tier has one experiment-anchored fracture result instead of only a digitized simulation curve. Commit the reference values as an inspectable data file with provenance, as dirt/examples/bench_potyondy_cundall_bpm commits data/potyondy_cundall_2004_fig8a_digitized.csv.`

### 6. Dynamic crack branching

`bb_plate_fracture/config.toml` cites Ha & Bobaru for "mode-I notch -> straight
crack, **dynamic branching at higher load**" and tests only the straight case,
which is symmetric by construction. Branching is the observable that actually
discriminates PD fracture implementations: it requires the breakage pattern, not
just the breakage threshold, to be right.

`FOLLOWUP: sg-dev_soil_peri-bench-crack-branching — extend the plate case into examples/bench_peri_branching/ at a super-critical load where Ha & Bobaru 2010 report branching, gating the branching load threshold, the number of branches and the branch angle against the published values with stated bands; record a FAIL truthfully if the bare constant-micromodulus model without surface correction does not branch.`

### 7. Surface (skin) effect and partial-volume correction

Points within δ of a free surface have incomplete families, so the model is
known to be softer there and to under-count fracture energy — the same defect
that produces the 18% deficit in entry 1b. dev_soil_peri implements no
correction and measures the error nowhere, yet the plate's notch tip and both
loaded edges sit inside that boundary layer. Le & Bobaru, *Comput. Mech.* **61**
(2018) 499 ("Surface corrections for peridynamic models in elasticity and
fracture") quantifies the standard remedies.

`FOLLOWUP: sg-dev_soil_peri-bench-surface-effect — measure the peridynamic skin effect directly: compare interior and near-surface effective stiffness and the near-surface discrete fracture-energy sum against their analytical interior values, and report the measured boundary-layer error as a committed band. Report only; do not add a surface correction to the physics under this goal.`

### 8. Crack-face contact (short-range repulsive force)

Silling & Askari (2005) include a short-range repulsive force so that material
that is no longer bonded cannot interpenetrate. `bond_based_force`
(`crates/peri_bond/src/lib.rs:275`) has no such term: once a bond is
`BOND_BROKEN` the two points are invisible to each other forever. Under
compressive or mixed loading the crack faces will pass through each other, and
no gate in the repository would detect it. This is unvalidated *and* a likely
model deficiency.

`FOLLOWUP: sg-dev_soil_peri-crack-face-contact-gap — add a diagnostic example that closes an existing crack under compression and measures the interpenetration of its faces, documenting the absence of Silling & Askari's short-range repulsive force as a measured limitation of the current bond-based tier. Report the measurement; adding the contact term is a separate physics goal.`

### 9. The Griffith load itself, quantitatively

Entry 5 brackets a threshold to a factor 3.3 using the model's own s₀. An
independent LEFM prediction for this geometry — K_I = σ√(πa) with a finite-width
correction against K_Ic = √(E G₀/(1−ν²)) — would convert the repository's one
genuinely interesting qualitative result into a quantitative gate, and would test
whether the PD fracture energy actually equals the configured G₀ in a running
crack rather than in a static bond sum.

`FOLLOWUP: sg-dev_soil_peri-bench-griffith-load — bisect the critical applied strain of the pre-notched plate and gate it against an independently computed LEFM Griffith load (K_I = sigma*sqrt(pi*a) with a finite-width correction, against K_Ic = sqrt(E*G0/(1-nu^2))) with a stated band, replacing the current factor-3.3 bracket.`

### 10. Multi-material bond mixing rules

`PeriMaterialTable::micromodulus_ij` averages the two micromoduli and
`critical_stretch_ij` takes the minimum
(`crates/peri_atom/src/lib.rs:170`, `:177`). Neither rule has a reference or a
test, and no example uses more than one material, so a bimaterial interface is
entirely unexercised. DIRT validates its analogue in
`bench_polydisperse_mixing`.

`FOLLOWUP: sg-dev_soil_peri-bench-material-mixing — add a bimaterial example exercising micromodulus_ij and critical_stretch_ij across an interface, gating the interface stiffness and interface failure stretch against an independently derived series/parallel reference, following dirt/examples/bench_polydisperse_mixing.`

### 11. Energy conservation of the PD integration loop

No gate checks total energy anywhere. `bb_bar_tension` cannot: its grips are
driven by prescribed velocity with the force zeroed, and no strain-energy
accumulator exists, so a work–energy balance cannot even be formed from the
output. An undamped, unloaded, pre-stretched elastic block should conserve
kinetic + bond strain energy to integrator accuracy; nothing tests that.

`FOLLOWUP: sg-dev_soil_peri-bench-energy-conservation — add a bond strain-energy diagnostic and gate total energy drift of an undamped free-floating pre-strained PD block over a long run against a stated per-step bound, plus linear and angular momentum conservation.`
