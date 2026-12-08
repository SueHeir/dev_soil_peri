# `soil_peri_test_utils`

Shared test, MPI-invariance, and verification-example harness utilities for
`dev_soil_peri` (mirroring `dirt_test_utils` in `dirt`).

## Provided utilities

- **Lattice & geometry helpers:** `disp_min_image`, `lattice_index`,
  `checkerboard_sign`, `splitmix64`.
- **Serde defaults & config:** `default_sample_every`, `default_wave_disp`,
  `default_wave_vel`, `default_hourglass_disp`, `default_hourglass_vel`,
  `default_wave_mode_x`, and `MpiInvarianceConfig`.
- **Run tracking & Velocity-Verlet initialisation:** `MpiRunTracker`,
  `SampleStep`, `compensate_half_kick_atoms`, `compensate_initial_half_kick`.
- **MPI reductions & per-rank CSV export:** `reduce_max_f64`,
  `KinematicsSummary`, `summarize_and_reduce_kinematics`,
  `write_rank_state_csv`.
- **Fracture & broken-bond diagnostics:** `broken_bond_stats`,
  `carve_state_notch_reduced`.
