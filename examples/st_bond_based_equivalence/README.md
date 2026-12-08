# Bond-based / state-based equivalence (regression gate)

**Gate 3 of the ordinary state-based tier.** Adding a second constitutive tier
must not move the first tier's numbers. This gate proves the stronger
statement: configured to its reduction point, the new ordinary state-based (LPS)
force reproduces the shipped bond-based force **bond for bond, point for point**
— on the same point cloud, the same reference family and the same integrator,
selected by the `PERI_MODEL` environment variable inside one example.

| | |
|---|---|
| **Evidence tier** | Exact algebraic identity, verified numerically at a single force evaluation and over a 2000-step trajectory |
| **Independent reference** | The shipped `soil_peri_bond` tier itself, plus a git assertion that its source is byte-identical to the merge base |
| **Primary citation** | Silling, Epton, Weckner, Xu & Askari, **J. Elasticity 88** (2007) 151–184 (the LPS force state); S. A. Silling & E. Askari, *A meshfree method based on the peridynamic model of solid mechanics*, **Comput. Struct. 83** (2005) 1526 (the constant-micromodulus bond-based force it reduces to) |
| **Parallelism** | Single-process only (`--no-default-features`) |

## Why it must hold

At ν = ¼ one has `K = 2E/3` and `μ = 2E/5`, so

```text
3K − 5μ = 2E − 2E = 0
```

and the LPS force state collapses from

```text
t = ω [ 3K (θ/m) |ξ| + (15μ/m) e^d ]  =  ω [ (3K − 5μ)(θ/m)|ξ| + (15μ/m) e ]
```

to `t = (15μ/m) ω e`, with no dilatation dependence at all. With the influence
function `ω = 1/|ξ|` the analytic weighted volume is `m = πδ⁴`, hence

```text
t_ij + t_ji = 30μ e / (πδ⁴ |ξ|) = (18 K_bb / (πδ⁴)) · s = c · s,   K_bb = 2E/3
```

which is exactly `soil_peri_bond`'s constant-micromodulus pairwise force. This is an
identity, not an approximation, and it holds **pointwise including at free
surfaces** — provided `weighted_volume = "analytic"`, so `m` is the closed form
rather than the truncated family sum. That is what [`config.toml`](config.toml)
sets, together with `partial_volume = "none"` and `surface_correction = "none"`
to match what `soil_peri_bond` does.

## Checks and pass bands

| check | band | why that band |
|---|---|---|
| A — source regression | exact | `crates/soil_peri_bond` must be byte-identical to the merge base with `origin/main`; the bond-based tier was not edited, so its results cannot have moved |
| B — coefficient identity | 1e-15 rel | `30μ/(πδ⁴)` vs `18K_bb/(πδ⁴)` at ν = ¼; pure arithmetic, no simulation |
| C — early force field | 1e-9 N absolute (`steps = 5`) | pointwise identity with minimal time accumulation; bounded above the coordinate-rounding floor (measured `8.88e-16 N`, `3.45e-16` relative) |
| D — 2000-step trajectory | reported (gated by E) | global digest norms (`ke`, `u2`, `umax`, `f2`) and final pointwise force field over 2000 velocity-Verlet steps of a pulled elastic bar |
| E — round-off control | ≤ 3× control | bond-vs-state divergence over 2000 steps compared against the bond model's own self-divergence under a `1e-12` relative `dt` perturbation (measured `0.62×` global, `1.12×` pointwise) |

Separating C from D/E matters: C pins the pointwise force identity directly, while E separates genuine constitutive differences from dynamic amplification of round-off over 2000 steps.

## Where this test is weak

- It is a **same-build** comparison. It shows the two force models *in this
  tree* agree, and separately that `soil_peri_bond`'s source is untouched, but it
  does **not** rebuild `origin/main` and diff numbers across commits.
- **Purely elastic.** `soil_peri_state` has no fracture model, so the equivalence is
  not — and cannot be — claimed once bonds start breaking. The config
  deliberately sets no `critical_stretch` and no `fracture_energy`.
- One bar geometry, one horizon, one m = δ/Δx = 3, single-process.
- The equivalence holds **only** at the configured reduction point. Change
  `weighted_volume` to `discrete`, or ν away from ¼, and the two models are
  *supposed* to differ; this gate says nothing about those settings.

## Running it

```bash
$BENCH_PYTHON examples/st_bond_based_equivalence/verify.py
```

Exit code 0 = all checks passed. Every measured number lands in
`out/equivalence_report.json`; each of the four runs' raw output is in
`out/run_*.log`.
