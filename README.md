# dev_soil_peri

<!-- disclaimer-banner -->
> This code was fully written via **Claude 4.6,4.8, Fable 5, and Codex**, and stands as a proof of concept for a **bevy-like** ecosystem for physics simulation research, with the goal of testing if one scheduler/framework (**GRASS**) works for most scientific codes. **SOIL** and **FIELD** are particle- and mesh-based substrates for physics such as **DIRT** (DEM) or **dev_field_efvm**. Note that all other physics based repos I have start with **dev_**, as I do **NOT** know these methods. Please read, evaluate, use with a grain of salt, I have not personally read or reviewed everything here.
<!-- /disclaimer-banner -->


Peridynamics (PD) physics in the **GRASS → SOIL → {DIRT, dev_soil_peri}** stack.

```
GRASS    framework: App, Plugin, Scheduler, IO, coupling
  └─ SOIL   substrate: Atom, domain decomposition, comm, neighbor lists
       ├─ DIRT            DEM physics: contact, bonds, walls, clumps
       └─ dev_soil_peri   peridynamics: nonlocal bond forces, fracture, damage   ← you are here
```

dev_soil_peri is the peridynamics sibling of [DIRT](https://github.com/SueHeir/dirt). Where
DIRT resolves short-range *contact* between discrete grains, dev_soil_peri resolves the
*nonlocal* interaction of continuum material points: every point interacts with
every neighbour inside a finite **horizon** δ through a bond, and material
failure emerges naturally as those bonds break. It rides the
[SOIL](https://github.com/SueHeir/soil) substrate for all the method-agnostic
machinery — atom data, domain decomposition, halo exchange, neighbour lists,
time integration — and adds only the peridynamic constitutive models.

The fit is close to exact: a PD point cloud *is* a SOIL atom set, the PD horizon
*is* a SOIL neighbour cutoff, and the PD family (the fixed set of bonds formed in
the reference configuration) *is* a SOIL [`BondStore`]. dev_soil_peri therefore reuses
SOIL's persistent, tag-addressed, MPI-aware bond storage rather than inventing
its own.

**Release note.** Checkpoints now record how points crossed a periodic box and how wide it was.
Older versions cannot read any checkpoint written by this version, in 2-D or 3-D. This version still
reads older ones; see [`soil_peri_atom`](crates/soil_peri_atom/README.md#checkpoints).

## Composition boundary

Peridynamic resources and bond semantics belong here; SOIL owns their generic
particle transport, and GRASS holds the resource instances and schedules the
plugins. GRASS does not define a material point or bond. If this solver is
coupled later, the coupling belongs in a separate parent plugin which drives
the child to exported scheduler seams and exchanges only the public interface
state. No child-level cross-App `MultiRes` access is required or supported.

This repository currently validates its single-solver, single-process slice. It
does not yet claim a topology-driven multi-rank coupling example.

## Layout

`soil_peri_core` is the batteries-included umbrella crate (depend on this):

```rust
use soil_peri_core::prelude::*;

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
       .add_plugins(BondBasedDefaultPlugins);
    app.start();
}
```

Every `[run]` stage must set `dt`; each default group integrates that stage with
it. A run stops if another system changes `Atom::dt`, unless `FirePlugin` adapts
it or the app adds the `AdaptiveTimestep` resource. Heat conduction advances by the
`dt` each step drifted with, including an adapted one, unless `[peri_thermal] dt` is set.

| crate | role |
|---|---|
| [`soil_peri_core`](crates/soil_peri_core/README.md) | umbrella: `CorePlugins`, `BondBasedDefaultPlugins`, prelude |
| [`soil_peri_atom`](crates/soil_peri_atom/README.md) | per-point PD data (`PeriAtom`: reference position, volume, damage), PD materials, lattice point-cloud generation |
| [`soil_peri_bond`](crates/soil_peri_bond/README.md) | bond-based peridynamics: constant-micromodulus pairwise force, critical-stretch bond breakage, damage field |
| [`soil_peri_state`](crates/soil_peri_state/README.md) | ordinary state-based peridynamics (linear peridynamic solid): independent bulk and shear modulus, so any ν in (−1, ½); partial-volume and surface-correction treatments |
| [`soil_peri_corr`](crates/soil_peri_corr/README.md) | non-ordinary state-based (correspondence) peridynamics: pluggable classical finite-strain constitutive laws (`ConstitutiveLaw`, starting with compressible neo-Hookean) with zero-energy-mode stabilisation |

## Theory in one paragraph

Bond-based peridynamics replaces the local stress divergence of classical
elasticity with an integral of pairwise bond forces over the horizon. For a
point **x** with reference bond **ξ = x′ − x** to a neighbour **x′** and relative
displacement **η**, the bond stretch is `s = (|ξ+η| − |ξ|) / |ξ|`, and the
pairwise force density is `f = c · s · (ξ+η)/|ξ+η|`. The micromodulus for the
3-D constant-`c` model is `c = 18K / (π δ⁴)`, with bulk modulus `K`. Bond-based
PD fixes Poisson's ratio at ν = 1/4 (hence `K = 2E/3`). A bond breaks
irreversibly once its stretch exceeds the critical stretch `s₀ = √(5G₀ / 9Kδ)`
(or a user-specified value); the local **damage** is the fraction of a point's
bonds that have broken, and a crack is simply the locus where damage → 1.

**Ordinary state-based PD** removes that ν = 1/4 restriction and is now
implemented in [`soil_peri_state`](crates/soil_peri_state/README.md). A point's force
state depends on the deformation of its *whole family* rather than on one bond
at a time, so `K` and `μ` are independent:

```text
m = ∫_H ω|ξ|² dV,   θ = (3/m) ∫_H ω|ξ| e dV,   e^d = e − θ|ξ|/3
t = ω [ 3K (θ/m) |ξ| + (15μ/m) e^d ],   F_i = V_i Σ_j (t_ij + t_ji) M_ij V_j
```

In 2-D runs (`dim = 2`) both tiers use plane-strain constants by default, or
plane-stress constants with `[dev_soil_peri] plane = "stress"`; see
[`soil_peri_state`](crates/soil_peri_state/README.md#2-d-runs).

At ν = 1/4 one has `3K − 5μ = 0`, the dilatational term cancels, and with
`ω = 1/|ξ|` (so `m = πδ⁴`) the force collapses *exactly* onto the bond-based
`c·s` above — which is the regression gate that keeps the bond-based tier's
numbers from moving. `crates/soil_peri_bond` is unmodified by the state-based tier.

**Non-ordinary (correspondence) state-based PD** is implemented in
[`soil_peri_corr`](crates/soil_peri_corr/README.md) and maps a nonlocal deformation
gradient `F` through any classical continuum constitutive law implementing
`ConstitutiveLaw` (default: compressible neo-Hookean, Bonet & Wood 2008) back to
a force state `T_corr = ω P(F) K⁻¹ ξ`, superposed with a non-affine penalty
stabilisation `T_s = g c_bond ω (y − F ξ)` (Littlewood 2010; Silling 2017) to
suppress zero-energy modes. Fracture is not yet implemented for `soil_peri_state` or
`soil_peri_corr`: both tiers are elastic/hyperelastic only.

## Building

Clone dev_soil_peri and build — its [soil](https://github.com/SueHeir/soil) and
[grass](https://github.com/SueHeir/grass) dependencies are pulled from GitHub
automatically.

```bash
git clone https://github.com/SueHeir/dev_soil_peri
cd dev_soil_peri
cargo run --release --example bb_bar_tension --no-default-features -- examples/bb_bar_tension/config.toml
```

`Cargo.lock` is committed and `[workspace.dependencies]` pins both the exact
crates.io versions and substrate git revisions (`soil 0.1.5` at `b07b3dd4`,
`grass 0.1.2` at `3e00781a`) so clones and `crates.io` installs resolve the
same verified substrate versions.

The `--no-default-features` flag runs single-process (no MPI), which is the
supported configuration for both the bond-based and the state-based slice — see
each crate README for the MPI status of bond/family construction. A state-based
material additionally needs one forward ghost exchange *per step* (each point's
force reads its neighbours' dilatation), which `soil_peri_state` registers but does
not validate: every state-based gate here is single-process.

### Running the tests

```bash
cargo test --workspace --no-default-features   # what CI runs
cargo test --workspace                          # with the mpi_backend default
```

The workspace sets `[profile.dev] opt-level = 1` (inherited by the `test`
profile). Debug assertions, overflow checks and debuginfo stay on; only the
optimiser changes. At the old opt-level 0 the PD bond loops were too slow for
`cargo test --workspace` to be practical.

Measured with `cargo test --workspace` (default features, debug), on the same
tree before and after this change, on macos-arm64-b (Apple M6,
aarch64-apple-darwin, 2026-12-09):

| | opt-level 0 (before) | opt-level 1 (now) |
|---|---|---|
| `soil_peri_thermal --test ortho_verification` (`mpi_app_cases`) | 2541 s | 240 s |
| `soil_peri_thermal --test radial_mirror_verification` | 259 s | 17 s |
| `soil_peri_aniso --test integration` | 47 s | 4 s |
| whole `cargo test --workspace` run (build excluded) | 2952 s | 281 s |
| `cargo test --workspace --no-run` (sccache-warm) | 13 s (already built) | 31 s (fresh target dir) |

Every test passed in both runs. As an opt-level comparison on
macos-arm64-a, `ortho_verification` took 250 s at opt-level 1
and 224 s at opt-level 2.

The Macs were shared with other jobs during these runs, so treat the times as
indicative. Opt-level 2 saved only ~10% more on the slowest binary, so the
workspace keeps opt-level 1, which stays closer to a debug build for
stepping through code. The compile-time difference between 1 and 2 was not
measured here.

### Validation drivers

`python3 examples/ci_validation.py --suite smoke|full` runs the validation
drivers. It passes `--check` to the drivers that support it
(`st_bar_convergence`, `pd_corr_zero_energy`, `pd_strain_permeability`). With
`--check` a driver applies every gate and returns the same exit code, but writes
its report under its gitignored `out/` and renders no plots, so a validation
run leaves the worktree clean. `--only EXAMPLE` and `--skip EXAMPLE` select drivers.
The smoke suite leaves out the slowest case of `st_bar_convergence`. Run a driver without `--check` only when you mean
to regenerate its committed report and plots.

## Examples

| example | what it shows |
|---|---|
| [`bb_bar_tension`](examples/bb_bar_tension) | elastic bond-based bar in uniaxial tension (nonlocal stress wave, no failure) |
| [`bb_plate_fracture`](examples/bb_plate_fracture) | **mode-I fracture of a pre-notched plate** — a crack nucleates at the notch tip and propagates straight along the symmetry plane by critical-stretch bond breakage (nothing prescribes the path). Validates the Griffith relation `s₀ = √(5G₀/9Kδ)` and an emergent propagation threshold. |
| [`st_moduli_recovery`](examples/st_moduli_recovery) | state-based homogeneous-deformation patch test: the input bulk and shear moduli are recovered at ν = 0.0, 0.1, 0.25 and 0.35, cross-checked against an independently written quadrature of the same lattice integrals |
| [`st_bar_convergence`](examples/st_bar_convergence) | state-based elastic bar vs the classical uniaxial solution, with **δ-convergence and m-convergence ladders** and observed rates. Only the axial displacement is prescribed, so **Poisson's ratio is a prediction**, not a boundary condition. |
| [`st_bond_based_equivalence`](examples/st_bond_based_equivalence) | **regression gate**: configured to ν = ¼ the state-based force reproduces the shipped bond-based force point for point |
| [`pd_corr_finite_strain`](examples/pd_corr_finite_strain) | correspondence finite-strain patch test: compressible neo-Hookean uniaxial stretch, finite simple shear (Poynting effect), rigid rotation, and small-strain agreement with `soil_peri_state` |
| [`pd_corr_zero_energy`](examples/pd_corr_zero_energy) | correspondence zero-energy-mode stabilisation: periodic checkerboard hourglass suppression and smooth-wave dispersion trade-off vs `g` |
| [`pd_corr_uniaxial_compression`](examples/pd_corr_uniaxial_compression) | free-standing 3-D neo-Hookean bar compressed to 50% axial strain with `δ`- and `m`-convergence ladders, random-perturbation zero-energy-mode gate, superposed rigid-rotation objectivity, and small-strain `soil_peri_state` bar comparison |
| [`pd_corr_mpi_invariance`](examples/pd_corr_mpi_invariance) | 1/2/4-rank MPI decomposition invariance for stabilised correspondence dynamics |

```bash
# mode-I pre-notched plate fracture (single-process)
cargo run --release --example bb_plate_fracture --no-default-features -- examples/bb_plate_fracture/config.toml
# end-to-end validation (build + run + checks + validation plot)
python3 examples/bb_plate_fracture/verify.py
```

## License

MIT OR Apache-2.0
