# dev_soil_peri Numerical and Software Verification

This document records evidence that `dev_soil_peri` is parallel-correct,
reproducible, and wired through its public SOIL/GRASS plugin interfaces as
intended. These checks are release gates for numerical and software integrity,
not independent physical validation against experiment or continuum theory.

Scientific validation and analytical/reference comparisons live in
[`VALIDATION.md`](VALIDATION.md).

## MPI decomposition invariance

### Correspondence peridynamics (`peri_corr`) 1/2/4-rank halo sync

[`pd_corr_mpi_invariance`](pd_corr_mpi_invariance/README.md) compares identical
3-D periodic stabilised neo-Hookean correspondence runs (`PeriCorrPlugin`,
`g = 0.1`, `16 × 16 × 8 = 2048` points, `400` Velocity-Verlet steps) across
`1×1×1`, `2×1×1`, and `2×2×1` MPI decompositions. It checks exact atom/tag,
family-entry, and `valid` identity, global momentum conservation, trajectory
`KE`/`F`/`P K⁻¹`/`force` norms, and per-atom final-step agreement of all four
forwarded `PeriCorrAtom` fields (`def_grad`, `pk_inv`, `ref_pos`, `valid`) plus
`pos`, `vel`, and `force` matched by global tag.

- **Evidence tier:** Software / parallel verification (floating-point
  associativity floor against `1×1×1`, plus exact periodic momentum invariant).
- **Latest run host:** `mini-2` (`Elizabeths-Mac-Mini-2`, `arm64-darwin`,
  Open MPI 5.0.11) — `n1`: `8.54 s`, `n2`: `5.94 s`, `n4`: `6.17 s`.
- **Result:** **PASS**. Exact `0` mismatch on `atom_count`, `tag_mismatch`,
  `family_entries`, `valid_mismatch`, and `atom_ref_pos_abs`; worst-case
  per-atom deltas across `2×1×1` and `2×2×1` are `pos 8.67e-18 m` (gate
  `1e-12`), `vel rel 1.63e-13` (gate `1e-11`), `force rel 9.12e-14` (gate
  `1e-11`), `def_grad 2.82e-15` (gate `1e-11`), and `pk_inv rel 3.08e-14`
  (gate `1e-11`); momentum drift `≤ 1.14e-16 N·s` (gate `1e-12`).
- **Honest weakness:** Proves parallel consistency only (not physical accuracy);
  uses a periodic lattice without free surfaces, bond breakage (`valid == 0`
  ghost branch), or cross-rank particle migration (`max |u| < 0.5 Δx`); covers
  `x` and `y` rank splits (`1×1×1`, `2×1×1`, `2×2×1`) but not a `z` split.

![peri_corr MPI decomposition deltas](pd_corr_mpi_invariance/plots/mpi_decomposition_deltas.png)

### Bond-based reference family and fracture decomposition checks

- [`peri_family_consistency`](peri_family_consistency/README.md) compares
  `1×1×1` vs `2×1×1` SOIL neighbour/halo-backed reference-family construction,
  deterministic notch breakage, damage sum, and crack span.
- [`bb_plate_fracture`](bb_plate_fracture/README.md) includes
  `verify_decomposition.py`, which reruns the serial fracture gate and then
  compares `1×1×1` vs `2×1×1` trajectories within a stated f64 reduction
  envelope.
