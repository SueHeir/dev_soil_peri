//! 1/2/4/8-rank MPI decomposition invariance gate for ordinary state-based
//! peridynamics (`peri_state`) with active critical-stretch bond breakage,
//! `DamageWeightedVolume::Current` mode, spatially/temporally varying
//! `PeriStateAtom::thermal_stretch`, and cross-rank particle migration.
//!
//! A 3-D brittle LPS prism (`16 × 16 × 8 = 2048` points for stationary 1/2/4-rank
//! runs, or `16 × 16 × 16 = 4096` points for migrating 1/2/4/8-rank `z`-split
//! runs; `nu = 0.28 != 1/4`, periodic in `x` and `z`, free surfaces in `y`)
//! carries a centered planar pre-notch (`PlanarNotch::y_center` at `y = 0.008 m`,
//! `x ∈ [0.005, 0.011] m`) that directly straddles the `x = 0.008 m` and
//! `y = 0.008 m` MPI rank boundaries and spans the `z = 0.008 m` rank boundary
//! in `2×2×2` runs.
//!
//! An initial tensile mode-I pre-strain plus a smooth 3-D wave perturbation,
//! optional uniform rigid-body drift `drift_vel` driving cross-rank particle
//! migration of partially damaged atoms and `BondStore` entries across `x`, `y`,
//! and `z` rank cuts, and a spatially/temporally varying negative
//! `thermal_stretch(X, step)` (updated on local points at the end of each step
//! so SOIL's `Comm` stage must forward `thermal_stretch` to ghosts before the
//! next `state_dilatation`) drive active dynamic bond breakage across rank
//! boundaries. In `DamageWeightedVolume::Current` mode,
//! `PeriStateAtom::weighted_volume` decreases dynamically as bonds break and
//! must be forwarded to ghosts by `state_ghost_sync` before `state_based_force`.
//!
//! The companion `sweep.py` runs this binary at `1×1×1`, `2×1×1`, and `2×2×1`
//! for stationary `"current"` and `"reference"` modes, and at `1×1×1`, `2×1×1`,
//! `2×2×1`, and `2×2×2` for the migrating `"current"` scenario, verifying:
//! - exact cross-rank bond-breakage consistency (0 asymmetric bonds on `n1`,
//!   exact 0 mismatch on total broken bonds, per-atom broken-bond count, and
//!   per-atom order-independent broken-partner-tag hash);
//! - exact `thermal_stretch` ghost sync on every step;
//! - floating-point associativity-floor invariance of `damage`,
//!   `weighted_volume`, `intact_weighted_volume`, `theta`, `pos`, `vel`,
//!   `force`, and global linear momentum conservation.

use std::collections::HashSet;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct DamageMpiConfig {
    /// Y-coordinate of the planar pre-notch [m].
    #[serde(default = "default_notch_y")]
    notch_y: f64,
    /// Lower x-bound of the center pre-notch [m].
    #[serde(default = "default_notch_x_min")]
    notch_x_min: f64,
    /// Upper x-bound of the center pre-notch [m].
    #[serde(default = "default_notch_x_max")]
    notch_x_max: f64,
    /// Initial uniform mode-I pre-strain in y.
    #[serde(default = "default_prestrain_y")]
    prestrain_y: f64,
    /// Smooth 3-D non-affine displacement amplitude [m].
    #[serde(default = "default_wave_disp")]
    wave_disp: f64,
    /// Smooth 3-D velocity amplitude [m/s].
    #[serde(default = "default_wave_vel")]
    wave_vel: f64,
    /// Uniform rigid-body drift velocity [m/s] superposed on the initial wave to
    /// drive cross-rank migration of partially damaged atoms and BondStore entries.
    #[serde(default)]
    drift_vel: [f64; 3],
    /// Peak initial thermal stretch (negative = cooling) at t = 0.
    #[serde(default = "default_th_base")]
    thermal_stretch_base: f64,
    /// Additional peak thermal stretch ramped linearly over the run.
    #[serde(default = "default_th_ramp")]
    thermal_stretch_ramp: f64,
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    #[serde(default)]
    state_dir: String,
}

fn default_notch_y() -> f64 {
    0.008
}
fn default_notch_x_min() -> f64 {
    0.005
}
fn default_notch_x_max() -> f64 {
    0.011
}
fn default_prestrain_y() -> f64 {
    3.2e-4
}
fn default_wave_disp() -> f64 {
    3.0e-7
}
fn default_wave_vel() -> f64 {
    0.5
}
fn default_th_base() -> f64 {
    -2.5e-4
}
fn default_th_ramp() -> f64 {
    -4.5e-4
}
fn default_sample_every() -> usize {
    20
}

impl Default for DamageMpiConfig {
    fn default() -> Self {
        Self {
            notch_y: default_notch_y(),
            notch_x_min: default_notch_x_min(),
            notch_x_max: default_notch_x_max(),
            prestrain_y: default_prestrain_y(),
            wave_disp: default_wave_disp(),
            wave_vel: default_wave_vel(),
            drift_vel: [0.0; 3],
            thermal_stretch_base: default_th_base(),
            thermal_stretch_ramp: default_th_ramp(),
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

#[derive(Default)]
struct RunTracker {
    notch_done: bool,
    perturbed: bool,
    vel_compensated: bool,
    init_step: usize,
    setup_printed: bool,
    dumped: bool,
    notch_severed: u64,
    max_ghost_th_err: f64,
    initial_tags: HashSet<u32>,
}

/// Deterministic order-independent 64-bit mixer for broken partner tags.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Analytic spatially/temporally varying thermal stretch field peaking across
/// both the `x = 0.008 m` and `y = 0.008 m` MPI rank cuts.
#[inline]
fn prescribed_thermal_stretch(
    ref_pos: [f64; 3],
    lx: f64,
    cfg: &DamageMpiConfig,
    step_frac: f64,
) -> f64 {
    let amp = cfg.thermal_stretch_base + cfg.thermal_stretch_ramp * step_frac;
    let x_prof = 0.5 + 0.5 * (2.0 * PI * (ref_pos[0] - 0.5 * lx) / lx).cos();
    let dy = (ref_pos[1] - cfg.notch_y) / 0.004;
    let y_prof = (-dy * dy).exp();
    amp * (0.25 + 0.75 * x_prof * y_prof)
}

#[inline]
fn disp_min_image(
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

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    Config::load::<DamageMpiConfig>(&mut app, "damage_mpi");
    app.add_resource(RunTracker::default());

    app.add_update_system(
        carve_initial_notch
            .after("peri_state_ref_ghost_sync")
            .label("damage_mpi_notch"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        apply_initial_loading
            .before("peri_state_dilatation")
            .label("damage_mpi_init"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        state_ghost_sync
            .after("damage_mpi_init")
            .before("peri_state_dilatation")
            .label("damage_mpi_init_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        verify_ghost_thermal_stretch
            .after("damage_mpi_init_ghost_sync")
            .before("peri_state_dilatation")
            .label("damage_mpi_check_ghost_th"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        compensate_initial_half_kick,
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        sample_and_advance_thermal_stretch,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

#[allow(clippy::too_many_arguments)]
fn carve_initial_notch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    cfg: Res<DamageMpiConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.notch_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    {
        let st = registry.expect::<PeriStateAtom>("carve_initial_notch");
        if nlocal == 0 || !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            return;
        }
    }
    tracker.notch_done = true;

    let mut bond_store = registry.expect_mut::<BondStore>("carve_initial_notch");
    let mut pd = registry.expect_mut::<PeriAtom>("carve_initial_notch");
    let mut st = registry.expect_mut::<PeriStateAtom>("carve_initial_notch");
    let map = tag_index_map(&atoms);
    let notch = PlanarNotch::y_center(cfg.notch_y, cfg.notch_x_min, cfg.notch_x_max);

    let local_severed = introduce_state_notch_in_domain(
        &atoms,
        &mut pd,
        &mut st,
        &mut bond_store,
        &table,
        &state_cfg,
        &domain,
        &notch,
        &map,
    );
    tracker.notch_severed = comm.all_reduce_sum_f64(local_severed as f64) as u64;
}

fn apply_initial_loading(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<DamageMpiConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.perturbed || !tracker.notch_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("apply_initial_loading");
    let mut st = registry.expect_mut::<PeriStateAtom>("apply_initial_loading");

    let lx = domain.size[0];
    let kx = 2.0 * PI / lx;
    let ky = 2.0 * PI / 0.016;
    let kz = 2.0 * PI / domain.size[2];

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let ux = cfg.wave_disp * (kx * x0[0]).sin() * (1.0 + 0.25 * (ky * x0[1]).cos());
        let uy = cfg.prestrain_y * (x0[1] - cfg.notch_y)
            + cfg.wave_disp * 0.7 * (ky * x0[1]).sin() * (1.0 + 0.25 * (kx * x0[0]).cos());
        let uz = cfg.wave_disp * 0.4 * (kz * x0[2]).sin() * (kx * x0[0]).cos();

        let vx = cfg.drift_vel[0] + cfg.wave_vel * (kx * x0[0]).cos() * (ky * x0[1]).sin();
        let vy = cfg.drift_vel[1] + cfg.wave_vel * 0.6 * (kx * x0[0]).sin() * (ky * x0[1]).cos();
        let vz = cfg.drift_vel[2] + cfg.wave_vel * 0.3 * (kz * x0[2]).cos();

        atoms.pos[i] = [x0[0] + ux, x0[1] + uy, x0[2] + uz];
        atoms.vel[i] = [vx, vy, vz];
        st.thermal_stretch[i] = prescribed_thermal_stretch(x0, lx, &cfg, 0.0);
    }

    tracker.initial_tags.clear();
    for i in 0..nlocal {
        tracker.initial_tags.insert(atoms.tag[i]);
    }

    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

/// Checks directly before `state_dilatation` that every ghost row carries the
/// exact prescribed `thermal_stretch` of its owning rank.
fn verify_ghost_thermal_stretch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<DamageMpiConfig>,
    run_config: Res<RunConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let ntotal = atoms.len();
    if ntotal <= nlocal {
        return;
    }
    let total_intervals = (run_config.current_stage(0).steps as usize).saturating_sub(1).max(1);
    let rel_step = run_state.total_cycle.saturating_sub(tracker.init_step);
    let step_frac = (rel_step as f64 / total_intervals as f64).min(1.0);
    let pd = registry.expect::<PeriAtom>("verify_ghost_thermal_stretch");
    let st = registry.expect::<PeriStateAtom>("verify_ghost_thermal_stretch");
    let lx = domain.size[0];

    for j in nlocal..ntotal {
        let expected = prescribed_thermal_stretch(pd.ref_pos[j], lx, &cfg, step_frac);
        let err = (st.thermal_stretch[j] - expected).abs();
        if err > tracker.max_ghost_th_err {
            tracker.max_ghost_th_err = err;
        }
    }
}

fn compensate_initial_half_kick(mut atoms: ResMut<Atom>, mut tracker: ResMut<RunTracker>) {
    if !tracker.perturbed || tracker.vel_compensated {
        return;
    }
    let dt = atoms.dt;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i];
        atoms.vel[i][0] -= half_dt_over_m * atoms.force[i][0];
        atoms.vel[i][1] -= half_dt_over_m * atoms.force[i][1];
        atoms.vel[i][2] -= half_dt_over_m * atoms.force[i][2];
    }
    tracker.vel_compensated = true;
}

#[allow(clippy::too_many_arguments)]
fn sample_and_advance_thermal_stretch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    cfg: Res<DamageMpiConfig>,
    domain: Res<Domain>,
    run_config: Res<RunConfig>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed || !tracker.vel_compensated {
        return;
    }

    let total_steps = run_config.current_stage(0).steps as usize;
    let total_intervals = total_steps.saturating_sub(1).max(1);
    let rel_step = run_state.total_cycle.saturating_sub(tracker.init_step);
    let sample_every = cfg.sample_every.max(1);
    let is_first = rel_step == 0;
    let is_last = run_state.total_cycle + 1 >= total_steps;

    let nlocal = atoms.nlocal() as usize;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    if is_first || is_last || rel_step.is_multiple_of(sample_every) {
        let pd = registry.expect::<PeriAtom>("sample_and_advance_thermal_stretch");
        let st = registry.expect::<PeriStateAtom>("sample_and_advance_thermal_stretch");
        let bond_store = registry.expect::<BondStore>("sample_and_advance_thermal_stretch");

        let mut local_ke = 0.0f64;
        let mut local_p = [0.0f64; 3];
        let mut local_theta_sq = 0.0f64;
        let mut local_force_sq = 0.0f64;
        let mut local_max_disp = 0.0f64;
        let mut local_nonfinite = 0.0f64;
        let mut local_family_entries = 0.0f64;
        let mut local_broken_bonds = 0.0f64;
        let mut local_sum_damage = 0.0f64;
        let mut local_max_damage = 0.0f64;
        let mut local_min_wv_ratio = f64::INFINITY;
        let mut local_migrated = 0.0f64;
        let mut local_migrated_damaged = 0.0f64;

        for i in 0..nlocal {
            let bonds_i = &bond_store.bonds[i];
            local_family_entries += bonds_i.len() as f64;
            let nb = bonds_i
                .iter()
                .filter(|b| b.bond_type == BOND_BROKEN)
                .count();
            local_broken_bonds += nb as f64;

            let d = pd.damage[i];
            if !tracker.initial_tags.contains(&atoms.tag[i]) {
                local_migrated += 1.0;
                if d > 0.0 {
                    local_migrated_damaged += 1.0;
                }
            }
            local_sum_damage += d;
            if d > local_max_damage {
                local_max_damage = d;
            }
            if st.ref_weighted_volume[i] > 0.0 {
                let ratio = st.weighted_volume[i] / st.ref_weighted_volume[i];
                if ratio < local_min_wv_ratio {
                    local_min_wv_ratio = ratio;
                }
            }

            let u = disp_min_image(atoms.pos[i], pd.ref_pos[i], pflags, box_size);
            let v = atoms.vel[i];
            let f = atoms.force[i];
            let disp_mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            local_max_disp = local_max_disp.max(disp_mag);

            let mass = atoms.mass[i];
            local_ke += 0.5 * mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for c in 0..3 {
                local_p[c] += mass * v[c];
                if !(u[c].is_finite() && v[c].is_finite() && f[c].is_finite()) {
                    local_nonfinite += 1.0;
                }
            }
            let theta = st.theta[i];
            let m_i = st.weighted_volume[i];
            let m_intact = st.intact_weighted_volume[i];
            let th_i = st.thermal_stretch[i];
            if !(theta.is_finite() && m_i.is_finite() && m_intact.is_finite() && th_i.is_finite())
            {
                local_nonfinite += 1.0;
            }
            local_theta_sq += theta * theta;
            local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        }

        // On 1 rank, directly verify global bond-breakage symmetry: bond(i->j) == bond(j->i).
        // Map only local rows `0..nlocal` so periodic ghost tags do not shadow their owners.
        let mut asymmetric_bonds = 0u64;
        if is_last && comm.size() == 1 {
            let max_tag = atoms.tag.iter().take(nlocal).copied().max().unwrap_or(0) as usize;
            let mut local_map = vec![usize::MAX; max_tag + 1];
            for i in 0..nlocal {
                local_map[atoms.tag[i] as usize] = i;
            }
            for i in 0..nlocal {
                let tag_i = atoms.tag[i];
                for b in &bond_store.bonds[i] {
                    let ptag = b.partner_tag as usize;
                    if ptag < local_map.len() && local_map[ptag] != usize::MAX {
                        let j = local_map[ptag];
                        if let Some(rev) = bond_store.bonds[j]
                            .iter()
                            .find(|rb| rb.partner_tag == tag_i)
                        {
                            if rev.bond_type != b.bond_type {
                                asymmetric_bonds += 1;
                            }
                        }
                    }
                }
            }
        }

        let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
        let family_entries = comm.all_reduce_sum_f64(local_family_entries);
        let broken_bonds = comm.all_reduce_sum_f64(local_broken_bonds);
        let sum_damage = comm.all_reduce_sum_f64(local_sum_damage);
        let max_damage = -comm.all_reduce_min_f64(-local_max_damage);
        let min_wv_ratio = comm.all_reduce_min_f64(local_min_wv_ratio);
        let ke = comm.all_reduce_sum_f64(local_ke);
        let px = comm.all_reduce_sum_f64(local_p[0]);
        let py = comm.all_reduce_sum_f64(local_p[1]);
        let pz = comm.all_reduce_sum_f64(local_p[2]);
        let theta_l2 = comm.all_reduce_sum_f64(local_theta_sq).sqrt();
        let force_l2 = comm.all_reduce_sum_f64(local_force_sq).sqrt();
        let max_disp = -comm.all_reduce_min_f64(-local_max_disp);
        let max_ghost_th_err = -comm.all_reduce_min_f64(-tracker.max_ghost_th_err);
        let n_migrated = comm.all_reduce_sum_f64(local_migrated);
        let n_migrated_damaged = comm.all_reduce_sum_f64(local_migrated_damaged);
        let nonfinite = comm.all_reduce_sum_f64(local_nonfinite);
        let all_finite = nonfinite == 0.0;
        let t = (rel_step as f64) * atoms.dt;

        if is_first && !tracker.setup_printed {
            tracker.setup_printed = true;
            let dwv_mode = match state_cfg.damage_weighted_volume {
                DamageWeightedVolume::Reference => "reference",
                DamageWeightedVolume::Current => "current",
            };
            let s0 = table.materials[0].critical_stretch;
            if comm.rank() == 0 {
                println!(
                    "SETUP ranks={} n_atoms={:.0} family_entries={:.0} notch_severed={} dwv_mode={} s0={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} dt={:.17e} steps={}",
                    comm.size(),
                    n_atoms,
                    family_entries,
                    tracker.notch_severed,
                    dwv_mode,
                    s0,
                    box_size[0],
                    box_size[1],
                    box_size[2],
                    atoms.dt,
                    total_steps,
                );
            }
        }

        if comm.rank() == 0 {
            println!(
                "SAMPLE step={} t={:.17e} n_atoms={:.0} broken_bonds={:.0} sum_damage={:.17e} max_damage={:.17e} min_wv_ratio={:.17e} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} theta_l2={:.17e} force_l2={:.17e} max_disp={:.17e} ghost_th_err={:.17e} n_migrated={:.0} n_migrated_damaged={:.0} asymmetric_bonds={} all_finite={}",
                rel_step,
                t,
                n_atoms,
                broken_bonds,
                sum_damage,
                max_damage,
                min_wv_ratio,
                ke,
                px,
                py,
                pz,
                theta_l2,
                force_l2,
                max_disp,
                max_ghost_th_err,
                n_migrated,
                n_migrated_damaged,
                asymmetric_bonds,
                all_finite,
            );
        }

        if is_last && !tracker.dumped && !cfg.state_dir.is_empty() {
            tracker.dumped = true;
            let dir = Path::new(&cfg.state_dir);
            fs::create_dir_all(dir).expect("create state_dir for per-rank state dump");
            let path = dir.join(format!("state_r{}.csv", comm.rank()));
            let file = File::create(&path).expect("create per-rank state CSV");
            let mut w = BufWriter::new(file);
            writeln!(
                w,
                "tag,broken_bonds,broken_hash,damage,weighted_volume,intact_weighted_volume,thermal_stretch,theta,x,y,z,vx,vy,vz,fx,fy,fz"
            )
            .expect("write header");
            for i in 0..nlocal {
                let mut nb = 0usize;
                let mut bhash = 0u64;
                for b in &bond_store.bonds[i] {
                    if b.bond_type == BOND_BROKEN {
                        nb += 1;
                        bhash = bhash.wrapping_add(splitmix64(b.partner_tag as u64));
                    }
                }
                let p = atoms.pos[i];
                let v = atoms.vel[i];
                let f = atoms.force[i];
                writeln!(
                    w,
                    "{},{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    nb,
                    bhash,
                    pd.damage[i],
                    st.weighted_volume[i],
                    st.intact_weighted_volume[i],
                    st.thermal_stretch[i],
                    st.theta[i],
                    p[0], p[1], p[2],
                    v[0], v[1], v[2],
                    f[0], f[1], f[2],
                )
                .expect("write row");
            }
            w.flush().expect("flush state CSV");
        }
    }

    // Advance local thermal_stretch for the NEXT step; SOIL's Comm stage will
    // forward the updated column to ghosts before the next state_dilatation.
    if !is_last {
        let next_frac = ((rel_step + 1) as f64 / total_intervals as f64).min(1.0);
        let pd = registry.expect::<PeriAtom>("advance_thermal_stretch");
        let mut st = registry.expect_mut::<PeriStateAtom>("advance_thermal_stretch");
        let lx = box_size[0];
        for i in 0..nlocal {
            st.thermal_stretch[i] = prescribed_thermal_stretch(pd.ref_pos[i], lx, &cfg, next_frac);
        }
    }
}
