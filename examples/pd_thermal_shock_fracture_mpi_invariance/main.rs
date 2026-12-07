//! 1/2/4/8-rank (1x1x1, 2x1x1, 2x2x1, 2x2x2) MPI decomposition invariance gate
//! for coupled transient thermal-shock fracture (`PeriThermalPlugin` +
//! `PeriThermoMechPlugin` + `PeriStatePlugin` via `ThermoMechDefaultPlugins`).
//!
//! A 3-D brittle thermoelastic slab (`16 x 16 x 8 = 2048` points for stationary
//! 1/2/4-rank scenarios, or `16 x 16 x 16 = 4096` points for the 8-rank `2x2x2`
//! `z`-split migrating `k(T)` scenario; `nu = 0.22 != 1/4`, traction-free at
//! `x = 0` and `x = W`, periodic in `y` and `z`) carries a surface edge pre-flaw
//! (`y = 0.008 m`, `0 <= x <= 0.008 m`) that lies directly on the `y = 0.008 m`
//! rank boundary (`2x2x1`, `2x2x2`), meets the `x = 0.008 m` rank boundary
//! (`2x1x1`, `2x2x1`, `2x2x2`), and spans the `z = 0.008 m` rank boundary
//! (`2x2x2`). At `t = 0`, the `x = 0` face is quenched from `300 K` to `238 K`
//! via `PeriThermalPlugin`'s `FixedLayer` Dirichlet collar (split across ranks
//! in `2x2x1` and `2x2x2`).
//!
//! Conductive cooling builds constrained plane-strain tensile stress across the
//! pre-flaw, driving active critical-stretch bond breakage (`s_mech = s - s_th > s0`)
//! directly across the `x = 0.008 m`, `y = 0.008 m`, and `z = 0.008 m` MPI rank
//! cuts while broken bonds simultaneously become adiabatic in
//! `PeriThermalPlugin`'s heat-rate kernel. In the migrating `k(T)` scenarios,
//! `ConductivityLaw::Linear` or `ConductivityLaw::Tabulated` updates per-point
//! conductivity `k(T_i)` each step while a uniform rigid-body drift velocity
//! `drift_vel` drives actively fracturing coupled thermo-mechanical points
//! (`DamageWeightedVolume::Current`, `BondStore` `BOND_BROKEN` entries,
//! `PeriThermalAtom`, `PeriStateAtom`, and `FixedLayer` collar points) across
//! `x`, `y`, and `z` rank boundaries.
//!
//! The companion `sweep.py` runs this binary at `1x1x1`, `2x1x1`, and `2x2x1` for
//! stationary `DamageWeightedVolume::Current` (`"current"`) and
//! `DamageWeightedVolume::Reference` (`"reference"`), and at `1x1x1`, `2x1x1`,
//! `2x2x1`, and `2x2x2` for `"migrating_current_kt"` (`ConductivityLaw::Linear`,
//! `every = 1`) and `"multimat_tabulated_rebuild"` (`ntypes = 2` with a
//! `[[dev_soil_peri.interfaces]]` critical-stretch override across the
//! `z = 0.008 m` rank cut, `ConductivityLaw::Tabulated`, and
//! displacement-triggered `every = 0, check = true` neighbor rebuilds), verifying:
//! - exact cross-rank `BOND_BROKEN` symmetry (`0` asymmetric bonds on `n1`, exact
//!   `0` mismatch on total broken bonds, broken interface bonds, `atom_type`,
//!   per-atom broken-bond count, and per-atom order-independent broken-partner-tag
//!   hash);
//! - exact `PeriThermoMechPlugin::sync_state_thermal_stretch` and `k(T)`
//!   conductivity forwarding on every ghost row directly before
//!   `peri_state_dilatation`;
//! - exact `FixedLayer` Dirichlet collar clamping across ranks and migrations;
//! - floating-point associativity-floor invariance of `damage`, `weighted_volume`,
//!   `intact_weighted_volume`, `surface_dilatation`, `surface_deviatoric`,
//!   `thermal_stretch`, `theta`, `temperature`, `conductivity`, `heat_capacity`,
//!   `heat_rate`, `inelastic_theta`, `pos`, `vel`, `force`, and global linear
//!   momentum conservation.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::peri_thermal::{
    compute_min_stable_dt, resolve_material_conductivity_laws, PeriThermalAtom, PeriThermalState,
    ThermalConfig, ThermalTagIndex,
};
use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct ThermalShockMpiConfig {
    /// Slab width along heat-conduction / crack-propagation axis x [m].
    #[allow(dead_code)]
    #[serde(default = "default_slab_x")]
    slab_x: f64,
    /// Slab periodic height along y [m].
    #[serde(default = "default_slab_y")]
    slab_y: f64,
    /// Slab periodic thickness along z [m].
    #[allow(dead_code)]
    #[serde(default = "default_slab_z")]
    slab_z: f64,
    /// Lattice spacing dx [m].
    #[serde(default = "default_dx")]
    dx: f64,
    /// Surface edge flaw depth a_0 along x at y = slab_y / 2 [m].
    #[serde(default = "default_notch_len")]
    notch_len: f64,
    /// Mass-proportional viscous damping coefficient gamma [1/s].
    #[serde(default = "default_damping")]
    damping: f64,
    /// Uniform rigid-body drift velocity [m/s] driving cross-rank particle
    /// migration of actively fracturing coupled thermo-mechanical points.
    #[serde(default)]
    drift_vel: [f64; 3],
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    #[serde(default)]
    state_dir: String,
}

fn default_slab_x() -> f64 {
    0.016
}
fn default_slab_y() -> f64 {
    0.016
}
fn default_slab_z() -> f64 {
    0.008
}
fn default_dx() -> f64 {
    0.001
}
fn default_notch_len() -> f64 {
    0.008
}
fn default_damping() -> f64 {
    3.0e4
}
fn default_sample_every() -> usize {
    20
}

impl Default for ThermalShockMpiConfig {
    fn default() -> Self {
        Self {
            slab_x: default_slab_x(),
            slab_y: default_slab_y(),
            slab_z: default_slab_z(),
            dx: default_dx(),
            notch_len: default_notch_len(),
            damping: default_damping(),
            drift_vel: [0.0; 3],
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

#[derive(Default)]
struct RunTracker {
    notch_done: bool,
    setup_printed: bool,
    dumped: bool,
    notch_severed: u64,
    ntypes: usize,
    dwv_mode: &'static str,
    s0: f64,
    dt_th_ratio: f64,
    max_ghost_th_err: f64,
    max_ghost_k_rel_err: f64,
    min_ghost_th_stretch: f64,
    max_ghost_th_stretch: f64,
    ghost_th_samples: u64,
    max_fixed_clamp_err: f64,
    fixed_layer_count: u64,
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
        .add_plugins(ThermoMechDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    Config::load::<ThermalShockMpiConfig>(&mut app, "thermal_shock_mpi");
    app.add_resource(RunTracker::default());

    app.add_setup_system(
        init_drift_velocity
            .after("peri_atom::peri_lattice_insert")
            .label("ts_mpi_init_drift"),
        ScheduleSetupSet::Setup,
    );
    app.add_update_system(
        introduce_surface_flaw
            .after("peri_state_ref_ghost_sync")
            .after("peri_thermal_build_families")
            .label("ts_mpi_notch"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        verify_ghost_thermal_stretch
            .after("peri_thermal_sync_state_stretch")
            .before("peri_state_dilatation")
            .label("ts_mpi_check_ghost_th"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(apply_viscous_damping, ParticleSimScheduleSet::PostForce);
    app.add_update_system(
        check_fixed_layer_clamping.label("ts_mpi_check_clamp"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.add_update_system(
        sample_and_dump.after("ts_mpi_check_clamp"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Initializes uniform rigid-body drift velocity on all local points when
/// `cfg.drift_vel` is non-zero, driving cross-rank particle migration during
/// coupled thermal-shock fracture.
fn init_drift_velocity(mut atoms: ResMut<Atom>, cfg: Res<ThermalShockMpiConfig>) {
    let v0 = cfg.drift_vel;
    if v0 == [0.0, 0.0, 0.0] {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        atoms.vel[i] = v0;
    }
}

/// Carves the straight surface edge flaw along `y = slab_y / 2` for `x <= notch_len`
/// via `peri_core::notch::introduce_state_notch_in_domain` (tag-canonicalized
/// symmetric crossing predicate skipping periodic-y wrapped bonds, followed by
/// damage and weighted-volume refresh).
#[allow(clippy::too_many_arguments)]
fn introduce_surface_flaw(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    cfg: Res<ThermalShockMpiConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.notch_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let local_ready = {
        let st = registry.expect::<PeriStateAtom>("introduce_surface_flaw");
        if nlocal > 0 && st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            1.0
        } else {
            0.0
        }
    };
    if comm.all_reduce_sum_f64(local_ready) == 0.0 {
        return;
    }
    tracker.notch_done = true;

    // Record thermal stability ratio on the intact reference family before carving the flaw.
    {
        let bond_store = registry.expect::<BondStore>("introduce_surface_flaw_dt");
        let pd = registry.expect::<PeriAtom>("introduce_surface_flaw_dt");
        let th = registry.expect::<PeriThermalAtom>("introduce_surface_flaw_dt");
        let th_map = ThermalTagIndex::build(&atoms);
        let dt = thermal_cfg.active_dt(&atoms, &run_config);
        let dt_th_max = compute_min_stable_dt(
            &atoms,
            &pd,
            &th,
            &bond_store,
            &table,
            &thermal_cfg,
            &domain,
            &th_map,
        );
        let dt_th_max = comm.all_reduce_min_f64(dt_th_max);
        tracker.dt_th_ratio = if dt_th_max.is_finite() && dt_th_max > 0.0 {
            dt / dt_th_max
        } else {
            0.0
        };
    }

    let mut bond_store = registry.expect_mut::<BondStore>("introduce_surface_flaw");
    let mut pd = registry.expect_mut::<PeriAtom>("introduce_surface_flaw");
    let mut st = registry.expect_mut::<PeriStateAtom>("introduce_surface_flaw");
    let map = tag_index_map(&atoms);
    let y_mid = 0.5 * cfg.slab_y;

    let local_severed = if cfg.notch_len > 0.0 {
        let notch = PlanarNotch::y_edge(y_mid, cfg.notch_len);
        introduce_state_notch_in_domain(
            &atoms,
            &mut pd,
            &mut st,
            &mut bond_store,
            &table,
            &state_cfg,
            &domain,
            &notch,
            &map,
        )
    } else {
        refresh_state_damage_and_weighted_volume_in_domain(
            &atoms,
            &mut pd,
            &mut st,
            &bond_store,
            &table,
            &state_cfg,
            &domain,
            &map,
        );
        0
    };
    tracker.notch_severed = comm.all_reduce_sum_f64(local_severed as f64) as u64;
    tracker.ntypes = table.materials.len();
    tracker.dwv_mode = match state_cfg.damage_weighted_volume {
        DamageWeightedVolume::Reference => "reference",
        DamageWeightedVolume::Current => "current",
    };
    tracker.s0 = table.materials[0].critical_stretch;
    tracker.initial_tags.clear();
    for i in 0..nlocal {
        tracker.initial_tags.insert(atoms.tag[i]);
    }
}

/// Checks directly after `PeriThermoMechPlugin::sync_state_thermal_stretch` and
/// before `peri_state_dilatation` that every ghost row carries the exact
/// `alpha * (T - T_ref) + eigenstrain` value and per-material `k(T)` value.
fn verify_ghost_thermal_stretch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.notch_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let ntotal = atoms.len();
    if ntotal <= nlocal {
        return;
    }
    let th = registry.expect::<PeriThermalAtom>("verify_ghost_thermal_stretch");
    let st = registry.expect::<PeriStateAtom>("verify_ghost_thermal_stretch");
    let resolved_laws = resolve_material_conductivity_laws(&thermal_cfg, &table);
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();

    for j in nlocal..ntotal {
        let expected = alpha * (th.temperature[j] - t_ref) + th.eigenstrain[j];
        let val = st.thermal_stretch[j];
        let err = (val - expected).abs();
        if err > tracker.max_ghost_th_err {
            tracker.max_ghost_th_err = err;
        }
        let mat_idx = atoms.atom_type[j] as usize;
        let law_opt = if mat_idx < resolved_laws.len() {
            resolved_laws[mat_idx].as_ref()
        } else {
            thermal_cfg.conductivity_law.as_ref()
        };
        let expected_k = match law_opt {
            Some(law) => law.eval(th.temperature[j]),
            None => thermal_cfg.conductivity,
        };
        let k_rel_err = (th.conductivity[j] - expected_k).abs() / expected_k.abs().max(1.0e-30);
        if k_rel_err > tracker.max_ghost_k_rel_err {
            tracker.max_ghost_k_rel_err = k_rel_err;
        }
        if tracker.ghost_th_samples == 0 {
            tracker.min_ghost_th_stretch = val;
            tracker.max_ghost_th_stretch = val;
        } else {
            if val < tracker.min_ghost_th_stretch {
                tracker.min_ghost_th_stretch = val;
            }
            if val > tracker.max_ghost_th_stretch {
                tracker.max_ghost_th_stretch = val;
            }
        }
        tracker.ghost_th_samples += 1;
    }
}

/// Applies light mass-proportional viscous damping relative to the uniform
/// rigid-body drift velocity: `F_i -= gamma * m_i * (v_i - drift_vel)`.
fn apply_viscous_damping(mut atoms: ResMut<Atom>, cfg: Res<ThermalShockMpiConfig>) {
    let gamma = cfg.damping;
    if gamma <= 0.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let v0 = cfg.drift_vel;
    for i in 0..nlocal {
        let c = gamma * atoms.mass[i];
        atoms.force[i][0] -= c * (atoms.vel[i][0] - v0[0]);
        atoms.force[i][1] -= c * (atoms.vel[i][1] - v0[1]);
        atoms.force[i][2] -= c * (atoms.vel[i][2] - v0[2]);
    }
}

/// Checks FixedLayer constant clamping on every step.
fn check_fixed_layer_clamping(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    thermal_cfg: Res<ThermalConfig>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.notch_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("check_fixed_layer_clamping");
    let th = registry.expect::<PeriThermalAtom>("check_fixed_layer_clamping");
    let mut local_fixed_cnt = 0u64;
    for layer in &thermal_cfg.fixed_layers {
        let axis = layer.axis.min(2);
        let lo = layer.face - layer.depth;
        let hi = layer.face;
        for i in 0..nlocal {
            let c = pd.ref_pos[i][axis];
            if c >= lo && c <= hi {
                local_fixed_cnt += 1;
                let err = (th.temperature[i] - layer.value).abs();
                if err > tracker.max_fixed_clamp_err {
                    tracker.max_fixed_clamp_err = err;
                }
            }
        }
    }
    tracker.fixed_layer_count = local_fixed_cnt;
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<ThermalShockMpiConfig>,
    domain: Res<Domain>,
    run_config: Res<RunConfig>,
    run_state: Res<RunState>,
    thermal_state: Res<PeriThermalState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.notch_done {
        return;
    }

    let total_steps = run_config.current_stage(0).steps as usize;
    let step = run_state.total_cycle;
    let sample_every = cfg.sample_every.max(1);
    let is_first = step == 0;
    let is_last = step + 1 >= total_steps;

    let nlocal = atoms.nlocal() as usize;

    if !(is_first || is_last || step.is_multiple_of(sample_every)) {
        return;
    }

    let pd = registry.expect::<PeriAtom>("sample_and_dump");
    let st = registry.expect::<PeriStateAtom>("sample_and_dump");
    let th = registry.expect::<PeriThermalAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let y_mid = 0.5 * cfg.slab_y;

    let mut local_ke = 0.0f64;
    let mut local_p = [0.0f64; 3];
    let mut local_theta_sq = 0.0f64;
    let mut local_force_sq = 0.0f64;
    let mut local_heat_rate_sq = 0.0f64;
    let mut local_temp_sq = 0.0f64;
    let mut local_t_min = f64::INFINITY;
    let mut local_t_max = f64::NEG_INFINITY;
    let mut local_k_min = f64::INFINITY;
    let mut local_k_max = f64::NEG_INFINITY;
    let mut local_max_disp = 0.0f64;
    let mut local_nonfinite = 0.0f64;
    let mut local_family_entries = 0.0f64;
    let mut local_broken_bonds = 0.0f64;
    let mut local_broken_x_gt_half = 0.0f64;
    let mut local_broken_iface = 0.0f64;
    let mut local_broken_mat0 = 0.0f64;
    let mut local_broken_mat1 = 0.0f64;
    let mut local_sum_damage = 0.0f64;
    let mut local_max_damage = 0.0f64;
    let mut local_tip_x = 0.0f64;
    let mut local_min_wv_ratio = f64::INFINITY;
    let mut local_migrated = 0.0f64;
    let mut local_migrated_damaged = 0.0f64;
    let x_cut = 0.5 * (domain.boundaries_low[0] + domain.boundaries_high[0]);
    let map = tag_index_map(&atoms);

    for i in 0..nlocal {
        let bonds_i = &bond_store.bonds[i];
        local_family_entries += bonds_i.len() as f64;
        let ti = atoms.atom_type[i];
        let mut nb = 0usize;
        let mut nb_iface = 0usize;
        for b in bonds_i {
            if b.bond_type == BOND_BROKEN {
                nb += 1;
                if let Some(j) = map.get(b.partner_tag) {
                    if atoms.atom_type[j] != ti {
                        nb_iface += 1;
                    }
                }
            }
        }
        local_broken_bonds += nb as f64;
        local_broken_iface += nb_iface as f64;
        if ti == 0 {
            local_broken_mat0 += nb as f64;
        } else if ti == 1 {
            local_broken_mat1 += nb as f64;
        }
        if pd.ref_pos[i][0] > x_cut {
            local_broken_x_gt_half += nb as f64;
        }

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
        if (pd.ref_pos[i][1] - y_mid).abs() < 0.75 * cfg.dx && d >= 0.25 {
            local_tip_x = local_tip_x.max(pd.ref_pos[i][0]);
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
        let th_s = st.thermal_stretch[i];
        let s_dil = st.surface_dilatation[i];
        let s_dev = st.surface_deviatoric[i];
        let temp = th.temperature[i];
        let cond = th.conductivity[i];
        let hcap = th.heat_capacity[i];
        let hr = th.heat_rate[i];
        let inel_th = th.inelastic_theta[i];
        if !(theta.is_finite()
            && m_i.is_finite()
            && m_intact.is_finite()
            && s_dil.is_finite()
            && s_dev.is_finite()
            && th_s.is_finite()
            && temp.is_finite()
            && cond.is_finite()
            && hcap.is_finite()
            && hr.is_finite()
            && inel_th.is_finite())
        {
            local_nonfinite += 1.0;
        }
        local_theta_sq += theta * theta;
        local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        local_heat_rate_sq += hr * hr;
        local_temp_sq += temp * temp;
        if temp < local_t_min {
            local_t_min = temp;
        }
        if temp > local_t_max {
            local_t_max = temp;
        }
        if cond < local_k_min {
            local_k_min = cond;
        }
        if cond > local_k_max {
            local_k_max = cond;
        }
    }

    // On 1 rank at final step, directly verify global bond-breakage symmetry: bond(i->j) == bond(j->i).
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
    let broken_x_gt_half = comm.all_reduce_sum_f64(local_broken_x_gt_half);
    let broken_iface = comm.all_reduce_sum_f64(local_broken_iface);
    let broken_mat0 = comm.all_reduce_sum_f64(local_broken_mat0);
    let broken_mat1 = comm.all_reduce_sum_f64(local_broken_mat1);
    let rebuilds_local = thermal_state.fixed_layer_rebuilds as f64;
    let rebuilds_min = comm.all_reduce_min_f64(rebuilds_local);
    let rebuilds_max = -comm.all_reduce_min_f64(-rebuilds_local);
    let sum_damage = comm.all_reduce_sum_f64(local_sum_damage);
    let max_damage = -comm.all_reduce_min_f64(-local_max_damage);
    let tip_x = -comm.all_reduce_min_f64(-local_tip_x);
    let min_wv_ratio = comm.all_reduce_min_f64(local_min_wv_ratio);
    let ke = comm.all_reduce_sum_f64(local_ke);
    let px = comm.all_reduce_sum_f64(local_p[0]);
    let py = comm.all_reduce_sum_f64(local_p[1]);
    let pz = comm.all_reduce_sum_f64(local_p[2]);
    let theta_l2 = comm.all_reduce_sum_f64(local_theta_sq).sqrt();
    let force_l2 = comm.all_reduce_sum_f64(local_force_sq).sqrt();
    let heat_rate_l2 = comm.all_reduce_sum_f64(local_heat_rate_sq).sqrt();
    let t_rms = (comm.all_reduce_sum_f64(local_temp_sq) / n_atoms.max(1.0)).sqrt();
    let t_min = comm.all_reduce_min_f64(local_t_min);
    let t_max = -comm.all_reduce_min_f64(-local_t_max);
    let k_min = comm.all_reduce_min_f64(local_k_min);
    let k_max = -comm.all_reduce_min_f64(-local_k_max);
    let max_disp = -comm.all_reduce_min_f64(-local_max_disp);
    let max_ghost_th_err = -comm.all_reduce_min_f64(-tracker.max_ghost_th_err);
    let max_ghost_k_rel_err = -comm.all_reduce_min_f64(-tracker.max_ghost_k_rel_err);
    let min_ghost_th_stretch = if tracker.ghost_th_samples > 0 {
        tracker.min_ghost_th_stretch
    } else {
        0.0
    };
    let min_ghost_th_stretch = comm.all_reduce_min_f64(min_ghost_th_stretch);
    let max_fixed_clamp_err = -comm.all_reduce_min_f64(-tracker.max_fixed_clamp_err);
    let fixed_layer_count = comm.all_reduce_sum_f64(tracker.fixed_layer_count as f64);
    let n_migrated = comm.all_reduce_sum_f64(local_migrated);
    let n_migrated_damaged = comm.all_reduce_sum_f64(local_migrated_damaged);
    let nonfinite = comm.all_reduce_sum_f64(local_nonfinite);
    let all_finite = nonfinite == 0.0;
    let t = (step as f64) * atoms.dt;

    if is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} n_atoms={:.0} ntypes={} family_entries={:.0} notch_severed={} fixed_layer_count={:.0} dwv_mode={} s0={:.17e} dt_th_ratio={:.6} lx={:.17e} ly={:.17e} lz={:.17e} dt={:.17e} steps={}",
                comm.size(),
                n_atoms,
                tracker.ntypes,
                family_entries,
                tracker.notch_severed,
                fixed_layer_count,
                tracker.dwv_mode,
                tracker.s0,
                tracker.dt_th_ratio,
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
            "SAMPLE step={} t={:.17e} n_atoms={:.0} broken_bonds={:.0} broken_x_gt_half={:.0} broken_iface={:.0} broken_mat0={:.0} broken_mat1={:.0} tip_x={:.6} sum_damage={:.17e} max_damage={:.17e} min_wv_ratio={:.17e} t_min={:.17e} t_max={:.17e} t_rms={:.17e} k_min={:.17e} k_max={:.17e} heat_rate_l2={:.17e} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} theta_l2={:.17e} force_l2={:.17e} max_disp={:.17e} ghost_th_err={:.17e} ghost_k_rel_err={:.17e} min_ghost_th_stretch={:.17e} fixed_clamp_err={:.17e} n_migrated={:.0} n_migrated_damaged={:.0} rebuilds_min={:.0} rebuilds_max={:.0} asymmetric_bonds={} all_finite={}",
            step,
            t,
            n_atoms,
            broken_bonds,
            broken_x_gt_half,
            broken_iface,
            broken_mat0,
            broken_mat1,
            tip_x,
            sum_damage,
            max_damage,
            min_wv_ratio,
            t_min,
            t_max,
            t_rms,
            k_min,
            k_max,
            heat_rate_l2,
            ke,
            px,
            py,
            pz,
            theta_l2,
            force_l2,
            max_disp,
            max_ghost_th_err,
            max_ghost_k_rel_err,
            min_ghost_th_stretch,
            max_fixed_clamp_err,
            n_migrated,
            n_migrated_damaged,
            rebuilds_min,
            rebuilds_max,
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
            "tag,atom_type,broken_bonds,broken_hash,damage,weighted_volume,intact_weighted_volume,surface_dilatation,surface_deviatoric,thermal_stretch,theta,temperature,conductivity,heat_capacity,heat_rate,inelastic_theta,x,y,z,vx,vy,vz,fx,fy,fz"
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
                "{},{},{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                atoms.tag[i],
                atoms.atom_type[i],
                nb,
                bhash,
                pd.damage[i],
                st.weighted_volume[i],
                st.intact_weighted_volume[i],
                st.surface_dilatation[i],
                st.surface_deviatoric[i],
                st.thermal_stretch[i],
                st.theta[i],
                th.temperature[i],
                th.conductivity[i],
                th.heat_capacity[i],
                th.heat_rate[i],
                th.inelastic_theta[i],
                p[0], p[1], p[2],
                v[0], v[1], v[2],
                f[0], f[1], f[2],
            )
            .expect("write row");
        }
        w.flush().expect("flush state CSV");
    }
}
