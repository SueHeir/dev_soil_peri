# soil_peri_atom

Per-point peridynamics data, materials, and reference point-cloud generation
for [dev_soil_peri](../../README.md).

- **`PeriAtom`** — SOIL `AtomData` column carrying each point's reference position,
  cell volume (`#[forward]` so ghosts have it), and scalar damage.
- **`PeriMaterialTable`** — named PD materials with precomputed bond constants for
  the configured horizon: bulk modulus `K = 2E/3` (ν = ¼ in bond-based PD),
  micromodulus `c = 18K/(πδ⁴)`, and critical stretch `s₀` (given directly or
  derived from fracture energy `G₀`), or their plane-strain or plane-stress values in
  2-D, plus optional symmetric per-pair
  critical-stretch overrides (`[[dev_soil_peri.interfaces]]` or
  `PeriMaterialTable::set_critical_stretch_ij`, including `f64::INFINITY` for
  unbreakable multi-material interfaces).
- **`PlaneCondition` & `LpsConstants`** — 2-D elastic constants, selected by
  `[dev_soil_peri] plane` (`"strain"`, the default, or `"stress"`). Per unit
  thickness, the bond-based values are:

  | `plane` | ν | micromodulus `c` | critical stretch `s₀` |
  |---|---|---|---|
  | `"strain"` | 1/4 | `48E/(5πδ³)` | `sqrt(5πG₀/(12Eδ))` |
  | `"stress"` | 1/3 | `9E/(πδ³)` | `sqrt(4πG₀/(9Eδ))` |

  A 2-D run needs `dim = 2` in the lattice and in every mechanical section.
  `dim = 1` is for heat conduction and pressure diffusion only.
- **`PartialVolumeScheme`, `cell_spacing`, & `cell_spacing_for_dim`** — shared
  horizon partial-volume quadrature rule (`none` or `linear`, Seleson 2014) with
  dimension-aware cell-spacing recovery (`Δx = V^{1/dim}` for `dim` in `{1, 2, 3}`).
- **`PeriLatticePlugin`** — generates a uniform point cloud from `[[dev_soil_peri.lattice]]`
  blocks, one point per cell with volume `Δx^dim` (optional `dim` = `1`, `2`, or
  `3`, defaulting to `3` for `Δx³`), mass `ρΔx^dim`, and cutoff = horizon. Lattice
  tags are deterministic lattice-cell identities starting above the global
  pre-insertion maximum `u32` tag, so MPI ranks agree on halo partners while
  pre-existing atoms remain disjoint.

## Width of periodic directions

A bond names its partner by tag, so it can hold one periodic image only. In a periodic
direction narrower than twice the search radius (`δ`, or `δ + Δx/2` with
`partial_volume = "linear"`), a neighbour can be within reach on both sides, and one of the
two bonds would be missing. Every family builder stops on every rank in that case and names
the direction and the width it needs. `2m + 2` cells, with `m = δ/Δx`, are enough for the
undeformed body.

- The width only matters for the reference shape. `PeriAtom::displacement` counts how often each
  point crossed the box, so a bond stays exact at any shear, rotation or flight.
- The box may change size, for example with `DeformPlugin`. Reference positions stay in the box of
  the first step, `PeriAtom::reference_box`.
- A tilted periodic box, as made by `[deform] xy`, is refused.
- Code that writes `Atom::pos` itself must keep `Atom::image` right: zero for a position given
  relative to the reference one, or `PeriAtom::recount` for a small move. Adding to the position
  needs nothing.
- An app without `PeriAtomPlugin` must run `track_displacements` after the periodic wrap and
  `place_references` once ghost points are current, both in every step.
  Otherwise bonds take the shortest vector, which is wrong once a bond is longer than half the box.
- A one- or two-cell periodic slab is not a way to run a 1-D or 2-D problem. Use `dim = 1`
  (without mechanics) or `dim = 2` with a fixed boundary in the unused directions.
- A neighbour at exactly half the width is one point seen through two images. It is refused
  if it has weight in the family; otherwise it is listed at most once.

### Points added during a run

The bond families are built once, in the first step of a new run. A point that a program adds
later, or to a resumed run, gets no bonds. With any model the run then stops on every rank and
names the point, if the body is within its reach. A point with nothing in reach is accepted, and
so is one whose bonds and `n0` the program sets itself.

A run counts as resumed only if its points had families before the first step. Values that a
program writes into the results of a family, such as a surface correction or a weighted volume,
are replaced when the families are built.

### Checkpoints

**Release note: older versions cannot read checkpoints written by this version, in 2-D or 3-D, with
or without periodic directions.** They stop with "particle extension record is malformed". Finish a
run with the version that started it if you may need to go back.

This version reads older checkpoints:

- One whose families miss bonds is refused.
- One written after points crossed a periodic boundary is resumed if its positions and bonds fix
  every crossing, and refused otherwise. This assumes that no intact bond was stretched beyond
  twice its length.
- One whose box had changed size is refused if the bonds show it, because the old format does not
  record the first width.

If the box changes size, set `[domain]` to the width at which the checkpoint was written before you
resume; the checkpoint does not set it. A width that differs by more than `1e-6` of itself is refused
if bonds or points cross that direction, because those bonds would take up the whole difference. The
message gives both widths.

Older checkpoints do not hold the width. For them only a difference that changes a bond
across the boundary by more than 1 % of its length is noticed, so check `[domain]` yourself.

See the [workspace README](../../README.md) for the theory summary and TOML
configuration.
