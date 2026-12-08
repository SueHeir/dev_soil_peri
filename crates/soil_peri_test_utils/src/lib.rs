//! Shared test, MPI-invariance, and example harness utilities for `dev_soil_peri`.
//!
//! This crate consolidates common boilerplate used across the MPI decomposition
//! invariance gates and verification examples:
//! - Periodic minimum-image displacement and lattice indexing (`disp_min_image`,
//!   `lattice_index`, `checkerboard_sign`, `splitmix64`).
//! - Reusable `[mpi_invariance]` TOML configuration (`MpiInvarianceConfig`) and
//!   serde default functions (`default_sample_every`, `default_wave_disp`,
//!   `default_wave_vel`, `default_hourglass_disp`, `default_hourglass_vel`,
//!   `default_wave_mode_x`).
//! - Runtime tracking and step-0 Velocity-Verlet half-kick compensation
//!   (`MpiRunTracker`, `SampleStep`, `compensate_half_kick_atoms`,
//!   `compensate_initial_half_kick`).
//! - Rank-reduced kinematic summaries (`KinematicsSummary`,
//!   `summarize_and_reduce_kinematics`, `reduce_max_f64`) and per-rank CSV
//!   state export (`write_rank_state_csv`).
//! - Broken-bond order-independent hashing and reduced notch carving
//!   (`broken_bond_stats`, `carve_state_notch_reduced`).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use soil_peri_core::prelude::*;
use serde::Deserialize;

/// Default sampling cadence (in timesteps) for verification diagnostics.
pub fn default_sample_every() -> usize {
    20
}

/// Default smooth 3-D wave displacement amplitude (m).
pub fn default_wave_disp() -> f64 {
    1.5e-4
}

/// Default smooth 3-D wave velocity amplitude (m/s).
pub fn default_wave_vel() -> f64 {
    15.0
}

/// Default 3-D checkerboard displacement amplitude (m).
pub fn default_hourglass_disp() -> f64 {
    1.0e-5
}

/// Default 3-D checkerboard velocity amplitude (m/s).
pub fn default_hourglass_vel() -> f64 {
    5.0
}

/// Default axial wave mode number.
pub fn default_wave_mode_x() -> usize {
    1
}

/// Reusable `[mpi_invariance]` TOML configuration section shared across
/// MPI decomposition invariance drivers.
#[derive(Deserialize, Clone, Debug)]
pub struct MpiInvarianceConfig {
    /// Smooth 3-D non-affine displacement amplitude (m).
    #[serde(default = "default_wave_disp")]
    pub wave_disp: f64,
    /// Smooth 3-D velocity amplitude (m/s).
    #[serde(default = "default_wave_vel")]
    pub wave_vel: f64,
    /// 3-D checkerboard displacement amplitude (m).
    #[serde(default = "default_hourglass_disp")]
    pub hourglass_disp: f64,
    /// 3-D checkerboard velocity amplitude (m/s).
    #[serde(default = "default_hourglass_vel")]
    pub hourglass_vel: f64,
    /// Uniform rigid-body drift velocity (m/s) superposed on the initial wave to
    /// drive cross-rank particle migration across x, y, and z rank boundaries.
    #[serde(default)]
    pub drift_vel: [f64; 3],
    /// When true, sever outgoing bonds on a deterministic set of points adjacent
    /// to rank-split planes so those points exercise the `valid == 0` ghost path.
    #[serde(default)]
    pub invalid_seed_bands: bool,
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    pub sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    /// Empty string disables per-atom CSV output.
    #[serde(default)]
    pub state_dir: String,
}

impl Default for MpiInvarianceConfig {
    fn default() -> Self {
        Self {
            wave_disp: default_wave_disp(),
            wave_vel: default_wave_vel(),
            hourglass_disp: default_hourglass_disp(),
            hourglass_vel: default_hourglass_vel(),
            drift_vel: [0.0; 3],
            invalid_seed_bands: false,
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

/// Step-scheduling decision returned by [`MpiRunTracker::should_sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleStep {
    /// Step count relative to `init_step`.
    pub rel_step: usize,
    /// Total configured steps in stage 0.
    pub total_steps: usize,
    /// True on `rel_step == 0`.
    pub is_first: bool,
    /// True on the final timestep (`total_cycle + 1 >= total_steps`).
    pub is_last: bool,
}

/// Runtime tracking resource for exact `t = 0` perturbation, Velocity-Verlet
/// half-kick compensation, migration tag tracking, and final per-rank CSV dump.
#[derive(Default, Debug)]
pub struct MpiRunTracker {
    /// Whether the initial perturbation has been applied.
    pub perturbed: bool,
    /// Whether the step-0 Velocity-Verlet final half-kick has been compensated.
    pub vel_compensated: bool,
    /// Cycle index at which initial perturbation was applied.
    pub init_step: usize,
    /// Whether the `SETUP` banner line has already been printed.
    pub setup_printed: bool,
    /// Whether the final per-rank state CSV has already been written.
    pub dumped: bool,
    /// Initial local atom tags owned by this rank at `t = 0` (for migration counts).
    pub initial_tags: HashSet<u32>,
}

impl MpiRunTracker {
    /// Record all currently local atom tags as the rank's initial ownership set.
    pub fn record_initial_tags(&mut self, atoms: &Atom) {
        let nlocal = atoms.nlocal() as usize;
        self.initial_tags.clear();
        self.initial_tags.reserve(nlocal);
        for i in 0..nlocal {
            self.initial_tags.insert(atoms.tag[i]);
        }
    }

    /// Count how many currently local atoms were not originally owned by this rank.
    pub fn count_migrated(&self, atoms: &Atom) -> usize {
        let nlocal = atoms.nlocal() as usize;
        (0..nlocal)
            .filter(|&i| !self.initial_tags.contains(&atoms.tag[i]))
            .count()
    }

    /// Determine whether the current timestep should emit a diagnostic sample.
    pub fn should_sample(
        &self,
        run_config: &RunConfig,
        run_state: &RunState,
        sample_every: usize,
    ) -> Option<SampleStep> {
        let total_steps = run_config.current_stage(0).steps as usize;
        let rel_step = run_state.total_cycle.saturating_sub(self.init_step);
        let stride = sample_every.max(1);
        let is_first = rel_step == 0;
        let is_last = run_state.total_cycle + 1 >= total_steps;
        if is_first || is_last || rel_step.is_multiple_of(stride) {
            Some(SampleStep {
                rel_step,
                total_steps,
                is_first,
                is_last,
            })
        } else {
            None
        }
    }
}

/// Subtract `0.5 * dt * a(0)` from every local atom's velocity so that step 0's
/// Velocity-Verlet `FinalIntegration` leaves atoms at exact `(x(0), v(0), f(0))`.
pub fn compensate_half_kick_atoms(atoms: &mut Atom) {
    let dt = atoms.dt;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i];
        atoms.vel[i][0] -= half_dt_over_m * atoms.force[i][0];
        atoms.vel[i][1] -= half_dt_over_m * atoms.force[i][1];
        atoms.vel[i][2] -= half_dt_over_m * atoms.force[i][2];
    }
}

/// GRASS `PostForce` system that compensates step-0 Velocity-Verlet half-kick
/// once after `tracker.perturbed` becomes true.
pub fn compensate_initial_half_kick(mut atoms: ResMut<Atom>, mut tracker: ResMut<MpiRunTracker>) {
    if !tracker.perturbed || tracker.vel_compensated {
        return;
    }
    compensate_half_kick_atoms(&mut atoms);
    tracker.vel_compensated = true;
}

/// Integer lattice cell index `(ix, iy, iz)` for a cell-centered cubic point.
#[inline]
pub fn lattice_index(x0: [f64; 3], low: [f64; 3], dx: f64) -> [i64; 3] {
    [
        ((x0[0] - low[0]) / dx - 0.5).round() as i64,
        ((x0[1] - low[1]) / dx - 0.5).round() as i64,
        ((x0[2] - low[2]) / dx - 0.5).round() as i64,
    ]
}

/// 3-D checkerboard sign `(-1)^(ix + iy + iz)` for zero-energy-mode excitation.
#[inline]
pub fn checkerboard_sign(x0: [f64; 3], low: [f64; 3], dx: f64) -> f64 {
    let [ix, iy, iz] = lattice_index(x0, low, dx);
    if (ix + iy + iz).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Minimum-image displacement `pos - ref_pos` accounting for periodic axes.
#[inline]
pub fn disp_min_image(
    pos: [f64; 3],
    ref_pos: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let mut d = [
        pos[0] - ref_pos[0],
        pos[1] - ref_pos[1],
        pos[2] - ref_pos[2],
    ];
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

/// Deterministic 64-bit SplitMix64 mixer for order-independent broken-bond hashes.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute `(broken_count, broken_partner_hash)` for a point's bond list using
/// wrapping sum over `splitmix64(partner_tag)` (order-independent across MPI ranks).
pub fn broken_bond_stats(bonds: &[BondEntry], broken_type: u32) -> (u64, u64) {
    let mut count = 0u64;
    let mut hash = 0u64;
    for b in bonds {
        if b.bond_type == broken_type {
            count += 1;
            hash = hash.wrapping_add(splitmix64(b.partner_tag as u64));
        }
    }
    (count, hash)
}

/// MPI global maximum of an `f64` scalar via `-all_reduce_min_f64(-x)`.
#[inline]
pub fn reduce_max_f64(comm: &CommResource, local_max: f64) -> f64 {
    -comm.all_reduce_min_f64(-local_max)
}

/// Rank-reduced kinematic summary for MPI invariance diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct KinematicsSummary {
    /// Total global atom count.
    pub n_atoms: f64,
    /// Total global bond-family entries.
    pub family_entries: f64,
    /// Total atoms currently on a different rank than at `t = 0`.
    pub n_migrated: f64,
    /// Total kinetic energy (J).
    pub ke: f64,
    /// Global linear momentum `[px, py, pz]` (N*s).
    pub momentum: [f64; 3],
    /// Global L2 norm of nodal force (N).
    pub force_l2: f64,
    /// Global maximum minimum-image displacement magnitude (m).
    pub max_disp: f64,
    /// True iff all sampled displacement, velocity, and force components are finite.
    pub all_finite: bool,
}

/// Accumulate and MPI-reduce basic kinematics across all local atoms.
pub fn summarize_and_reduce_kinematics<F>(
    atoms: &Atom,
    bond_store: &BondStore,
    domain: &Domain,
    comm: &CommResource,
    initial_tags: &HashSet<u32>,
    ref_pos_of: F,
) -> KinematicsSummary
where
    F: Fn(usize) -> [f64; 3],
{
    let nlocal = atoms.nlocal() as usize;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut local_ke = 0.0f64;
    let mut local_p = [0.0f64; 3];
    let mut local_force_sq = 0.0f64;
    let mut local_max_disp = 0.0f64;
    let mut local_nonfinite = 0.0f64;
    let mut local_family_entries = 0.0f64;
    let mut local_migrated = 0.0f64;

    for i in 0..nlocal {
        if !initial_tags.contains(&atoms.tag[i]) {
            local_migrated += 1.0;
        }
        if i < bond_store.bonds.len() {
            local_family_entries += bond_store.bonds[i].len() as f64;
        }
        let u = disp_min_image(atoms.pos[i], ref_pos_of(i), pflags, box_size);
        let v = atoms.vel[i];
        let f = atoms.force[i];
        let u_norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        local_max_disp = local_max_disp.max(u_norm);

        let m = atoms.mass[i];
        local_ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for c in 0..3 {
            local_p[c] += m * v[c];
            if !(u[c].is_finite() && v[c].is_finite() && f[c].is_finite()) {
                local_nonfinite += 1.0;
            }
        }
        local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
    }

    let nonfinite = comm.all_reduce_sum_f64(local_nonfinite);
    KinematicsSummary {
        n_atoms: comm.all_reduce_sum_f64(nlocal as f64),
        family_entries: comm.all_reduce_sum_f64(local_family_entries),
        n_migrated: comm.all_reduce_sum_f64(local_migrated),
        ke: comm.all_reduce_sum_f64(local_ke),
        momentum: [
            comm.all_reduce_sum_f64(local_p[0]),
            comm.all_reduce_sum_f64(local_p[1]),
            comm.all_reduce_sum_f64(local_p[2]),
        ],
        force_l2: comm.all_reduce_sum_f64(local_force_sq).sqrt(),
        max_disp: reduce_max_f64(comm, local_max_disp),
        all_finite: nonfinite == 0.0,
    }
}

/// Create `state_dir` if needed and write `state_r{rank}.csv` using `header`
/// and a per-atom row formatter callback.
pub fn write_rank_state_csv<F>(
    state_dir: &str,
    rank: i32,
    header: &str,
    nlocal: usize,
    mut write_row: F,
) -> io::Result<()>
where
    F: FnMut(&mut BufWriter<File>, usize) -> io::Result<()>,
{
    let dir = Path::new(state_dir);
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("state_r{rank}.csv"));
    let file = File::create(&path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "{header}")?;
    for i in 0..nlocal {
        write_row(&mut w, i)?;
    }
    w.flush()
}

/// Carve a planar state-based notch and return the MPI-reduced count of severed
/// bond endpoints.
#[allow(clippy::too_many_arguments)]
pub fn carve_state_notch_reduced(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    comm: &CommResource,
    notch: &PlanarNotch,
) -> u64 {
    let map = tag_index_map(atoms);
    let local_severed = introduce_state_notch_in_domain(
        atoms, pd, st, bond_store, table, state_cfg, domain, notch, &map,
    );
    comm.all_reduce_sum_f64(local_severed as f64) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disp_min_image_wraps_periodic_axes_only() {
        let d = disp_min_image(
            [0.95, 0.95, 0.2],
            [0.05, 0.05, 0.1],
            [true, false, true],
            [1.0, 1.0, 1.0],
        );
        assert!((d[0] - (-0.1)).abs() < 1e-14);
        assert!((d[1] - 0.9).abs() < 1e-14);
        assert!((d[2] - 0.1).abs() < 1e-14);
    }

    #[test]
    fn checkerboard_alternates_along_each_axis() {
        let low = [0.0; 3];
        let dx = 0.001;
        let s000 = checkerboard_sign([0.5 * dx, 0.5 * dx, 0.5 * dx], low, dx);
        let s100 = checkerboard_sign([1.5 * dx, 0.5 * dx, 0.5 * dx], low, dx);
        let s110 = checkerboard_sign([1.5 * dx, 1.5 * dx, 0.5 * dx], low, dx);
        let s111 = checkerboard_sign([1.5 * dx, 1.5 * dx, 1.5 * dx], low, dx);
        assert_eq!(s000, 1.0);
        assert_eq!(s100, -1.0);
        assert_eq!(s110, 1.0);
        assert_eq!(s111, -1.0);
    }

    #[test]
    fn splitmix64_and_broken_bond_stats_are_order_independent() {
        let a = vec![
            BondEntry {
                partner_tag: 11,
                bond_type: 1,
                r0: 1.0,
            },
            BondEntry {
                partner_tag: 42,
                bond_type: 0,
                r0: 1.0,
            },
            BondEntry {
                partner_tag: 99,
                bond_type: 1,
                r0: 1.0,
            },
        ];
        let mut b = a.clone();
        b.reverse();
        assert_eq!(broken_bond_stats(&a, 1), broken_bond_stats(&b, 1));
        assert_eq!(broken_bond_stats(&a, 1).0, 2);
    }
}
