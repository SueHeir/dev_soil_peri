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

See the [workspace README](../../README.md) for the theory summary and TOML
configuration.
