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

- While the body deforms, a bond keeps the image it had in the reference shape. That image is
  certain as long as the bond's ends have moved less than half the width relative to each
  other. Every rank stops at 45 %. At `m = 2.01`, uniform shear reaches that limit at about
  `1.1` with 5 cells and `1.3` with 6; use more cells for more. A free body in a narrow
  periodic box can also reach it by turning. A single step that moves the ends by more than
  half the width is not detected.
- A one- or two-cell periodic slab is not a way to run a 1-D or 2-D problem. Use `dim = 1`
  (without mechanics) or `dim = 2` with a fixed boundary in the unused directions.
- A neighbour at exactly half the width is one point seen through two images. It is refused
  if it has weight in the family; otherwise it is listed at most once.
- A resumed checkpoint keeps its stored bonds and is not checked again.

See the [workspace README](../../README.md) for the theory summary and TOML
configuration.
