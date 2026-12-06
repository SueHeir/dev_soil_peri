//! 2-D plane-strain Mandel problem in nonlocal peridynamic poroelasticity.
//!
//! A saturated poroelastic slab of width `2a` (`-a <= x <= a`) and height `2b`
//! (`-b <= z <= b`) is compressed between rigid, frictionless, impermeable
//! plates at `z = +/- b` under a constant compressive force `2F` per unit
//! out-of-plane (`y`) length, with traction-free, drained lateral faces
//! `p(+/- a, t) = 0`.
//!
//! Plane strain (`u_y = 0`, `d/dy = 0`) is enforced on the midplane `y = y_c`
//! of a 3-D `peri_state` + `peri_poro` lattice using `m` periodic `y`-collar
//! layers on each side, and the rigid frictionless impermeable plates at
//! `z = +/- b` are enforced using `m` mirror-image `z`-collar layers above and
//! below the interior specimen.
//!
//! Execution proceeds in two phases from zero initial displacement and zero
//! initial pore pressure:
//! 1. **Undrained loading** (`0 <= step < undrained_steps`): the compressive
//!    load ramps smoothly from `0` to `2F` with all boundaries closed, so the
//!    coupled Biot solver itself establishes the undrained pore pressure `p_0`
//!    and undrained plate settlement `u_z(b, 0+)`.
//! 2. **Drained consolidation** (`step >= undrained_steps`): the drained
//!    boundary condition `p = 0` is activated on the outermost `x`-layers at
//!    `x = +/- a`, and the coupled system evolves through the non-monotonic
//!    Mandel-Cryer pressure overshoot at `x = 0` toward the drained state.
//!
//! ```bash
//! cargo run --release --example pd_poroelastic_mandel --no-default-features \
//!   --features precision-double -- examples/pd_poroelastic_mandel/config.toml
//! ```

use peri_core::prelude::*;
use peri_poro::{compute_stable_dt, PeriPoroAtom, PeriPoroPlugin, PoroConfig};
use serde::Deserialize;

fn default_plate_mass_factor() -> f64 {
    1.0
}

fn default_drained_layers() -> usize {
    1
}

fn default_report_every() -> usize {
    500
}

/// The `[mandel]` configuration section.
#[derive(Deserialize, Clone, Debug)]
struct MandelConfig {
    /// Specimen half-width `a` [m].
    half_width: f64,
    /// Specimen half-height `b` [m].
    half_height: f64,
    /// Half-force `F` [N/m] (total applied compressive load is `2F` per unit `y`-length).
    half_force: f64,
    /// Consolidation coefficient `c` [m^2/s] used to report dimensionless time `tau = c*t/a^2`.
    consolidation_coeff: f64,
    /// Number of steps in the undrained loading/relaxation phase before drainage starts.
    undrained_steps: usize,
    /// Number of steps over which the compressive load ramps from `0` to `2F`.
    ramp_steps: usize,
    /// Viscous damping rate `gamma` [1/s] applied to interior mechanical velocities.
    damping: f64,
    /// Viscous damping rate `gamma_plate` [1/s] applied to the rigid plate motion.
    plate_damping: f64,
    /// Multiplier for the rigid plate mass relative to the specimen mass per unit `y`-length.
    #[serde(default = "default_plate_mass_factor")]
    plate_mass_factor: f64,
    /// Number of outermost `x`-cell layers on each side pinned to `p = 0` during drainage.
    #[serde(default = "default_drained_layers")]
    drained_layers: usize,
    /// Diagnostic print cadence [steps].
    #[serde(default = "default_report_every")]
    report_every: usize,
    /// Dimensionless times `tau` at which to print spatial pressure profiles `p(x, tau)`.
    #[serde(default)]
    profile_taus: Vec<f64>,
}

impl Default for MandelConfig {
    fn default() -> Self {
        Self {
            half_width: 1.0,
            half_height: 0.2,
            half_force: 1.0e6,
            consolidation_coeff: 1.0,
            undrained_steps: 400,
            ramp_steps: 150,
            damping: 1200.0,
            plate_damping: 1500.0,
            plate_mass_factor: 1.0,
            drained_layers: 1,
            report_every: 500,
            profile_taus: vec![0.01, 0.06, 0.2, 0.5],
        }
    }
}

#[derive(Default)]
struct MandelState {
    initialized: bool,
    drained_active: bool,
    dx: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    jy_mid: usize,
    ix_center: usize,
    /// Permanent atom tags (resolved each step via `tag_index_map(&atoms)`).
    interior_tags: Vec<u32>,
    top_mirror_tags: Vec<(u32, u32)>,
    bot_mirror_tags: Vec<(u32, u32)>,
    y_collar_tags: Vec<(u32, u32)>,
    /// Interior atom tags on `jy == jy_mid` grouped by `ix` (sorted bottom-to-top in `z`).
    midplane_by_ix: Vec<Vec<u32>>,
    xs: Vec<f64>,
    /// Rigid plate vertical displacement `U(t) = u_z(+b, t)` [m] (negative in compression).
    plate_u: f64,
    /// Rigid plate vertical velocity `dU/dt` [m/s].
    plate_v: f64,
    /// Effective plate mass per unit `y`-length [kg/m].
    plate_mass: f64,
    /// Latest measured vertical reaction force per unit `y`-length [N/m] (positive in compression).
    plate_reaction: f64,
    /// Measured undrained centre pore pressure at end of undrained phase [Pa].
    p0_measured: f64,
    /// Measured undrained plate displacement at end of undrained phase [m].
    uz0_measured: f64,
    /// Peak centre pore pressure observed during consolidation [Pa].
    peak_p_center: f64,
    /// Dimensionless time `tau` of peak centre pore pressure.
    peak_tau: f64,
    /// Next index in `profile_taus` to emit.
    next_profile: usize,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins)
        .add_plugins(PeriPoroPlugin);

    let cfg = Config::load::<MandelConfig>(&mut app, "mandel");
    assert!(cfg.half_width > 0.0, "[mandel] half_width must be > 0");
    assert!(cfg.half_height > 0.0, "[mandel] half_height must be > 0");
    assert!(cfg.half_force > 0.0, "[mandel] half_force must be > 0");
    assert!(
        cfg.consolidation_coeff > 0.0,
        "[mandel] consolidation_coeff must be > 0"
    );
    let _ = cfg;

    app.add_resource(MandelState::default());

    app.add_setup_system(set_timestep_and_check_serial, ScheduleSetupSet::PostSetup);
    app.add_update_system(
        init_and_apply_kinematics,
        ParticleSimScheduleSet::PostInitialIntegration,
    );
    app.add_update_system(
        sync_mirror_and_collar_state
            .after("peri_poro_mobility")
            .before("peri_state_ghost_sync")
            .label("mandel_state_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        plate_and_damping
            .after("peri_poro_darcy")
            .label("mandel_plate_and_damping"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        report_and_diagnostics,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn set_timestep_and_check_serial(
    mut atoms: ResMut<Atom>,
    run_config: Res<RunConfig>,
    comm: Res<CommResource>,
) {
    assert_eq!(
        comm.size(),
        1,
        "pd_poroelastic_mandel is a single-process example (run with --no-default-features --features precision-double)"
    );
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let st = registry.expect::<PeriStateAtom>("family_ready");
    st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0)
}

#[inline]
#[allow(clippy::useless_conversion)]
fn real_to_f64(x: Real) -> f64 {
    f64::from(x)
}

fn unique_sorted(vals: &[f64], tol: f64) -> Vec<f64> {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut out = Vec::new();
    for v in sorted {
        if out.last().is_none_or(|&prev: &f64| (v - prev).abs() > tol) {
            out.push(v);
        }
    }
    out
}

fn find_coord_index(coords: &[f64], val: f64, tol: f64) -> Option<usize> {
    coords.iter().position(|&c| (c - val).abs() <= tol)
}

/// Initializes the grid topology and mirror/periodic tag maps once the
/// reference peridynamic family has been constructed, and enforces mirror/collar
/// kinematics every step before `peri_state_dilatation`.
fn init_and_apply_kinematics(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<MandelConfig>,
    mut ms: ResMut<MandelState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !family_ready(&registry, nlocal) {
        return;
    }

    let pd = registry.expect::<PeriAtom>("init_and_apply_kinematics");

    if !ms.initialized {
        let dx = cell_spacing(pd.volume[0]);
        let tol = 1.0e-4 * dx;

        let raw_x: Vec<f64> = (0..nlocal).map(|i| pd.ref_pos[i][0]).collect();
        let raw_y: Vec<f64> = (0..nlocal).map(|i| pd.ref_pos[i][1]).collect();
        let raw_z: Vec<f64> = (0..nlocal).map(|i| pd.ref_pos[i][2]).collect();

        let xs = unique_sorted(&raw_x, tol);
        let ys = unique_sorted(&raw_y, tol);
        let zs = unique_sorted(&raw_z, tol);

        let nx = xs.len();
        let ny = ys.len();
        let nz = zs.len();
        assert_eq!(
            nx * ny * nz,
            nlocal,
            "lattice must be a complete rectangular grid"
        );
        assert!(ny % 2 == 1, "ny ({ny}) must be odd to have a unique midplane");
        let jy_mid = ny / 2;

        // Build lookup table (ix, jy, jz) -> permanent atom tag.
        let mut grid_tag = vec![0u32; nx * ny * nz];
        let mut coords_ijk = vec![(0usize, 0usize, 0usize); nlocal];
        for i in 0..nlocal {
            let ix = find_coord_index(&xs, pd.ref_pos[i][0], tol).expect("ix");
            let jy = find_coord_index(&ys, pd.ref_pos[i][1], tol).expect("jy");
            let jz = find_coord_index(&zs, pd.ref_pos[i][2], tol).expect("jz");
            grid_tag[(ix * ny + jy) * nz + jz] = atoms.tag[i];
            coords_ijk[i] = (ix, jy, jz);
        }

        let b = cfg.half_height;
        let mut interior_tags = Vec::new();
        let mut top_mirror_tags = Vec::new();
        let mut bot_mirror_tags = Vec::new();
        let mut y_collar_tags = Vec::new();
        let mut midplane_by_ix = vec![Vec::new(); nx];

        for i in 0..nlocal {
            let tag_i = atoms.tag[i];
            let (ix, jy, jz) = coords_ijk[i];
            if jy != jy_mid {
                let partner_tag = grid_tag[(ix * ny + jy_mid) * nz + jz];
                y_collar_tags.push((tag_i, partner_tag));
            } else {
                let z = zs[jz];
                if z > b {
                    let z_mirror = 2.0 * b - z;
                    let jz_m = find_coord_index(&zs, z_mirror, tol).unwrap_or_else(|| {
                        panic!(
                            "no interior mirror layer for top z={z} (expected z_mirror={z_mirror})"
                        )
                    });
                    assert!(
                        zs[jz_m].abs() < b,
                        "top mirror partner z={} must lie in (-b, b)",
                        zs[jz_m]
                    );
                    let partner_tag = grid_tag[(ix * ny + jy_mid) * nz + jz_m];
                    top_mirror_tags.push((tag_i, partner_tag));
                } else if z < -b {
                    let z_mirror = -2.0 * b - z;
                    let jz_m = find_coord_index(&zs, z_mirror, tol).unwrap_or_else(|| {
                        panic!(
                            "no interior mirror layer for bot z={z} (expected z_mirror={z_mirror})"
                        )
                    });
                    assert!(
                        zs[jz_m].abs() < b,
                        "bottom mirror partner z={} must lie in (-b, b)",
                        zs[jz_m]
                    );
                    let partner_tag = grid_tag[(ix * ny + jy_mid) * nz + jz_m];
                    bot_mirror_tags.push((tag_i, partner_tag));
                } else {
                    interior_tags.push(tag_i);
                    midplane_by_ix[ix].push(tag_i);
                }
            }
        }

        let map_init = tag_index_map(&atoms);
        for col in &mut midplane_by_ix {
            col.sort_by(|&a, &b| {
                let ia = map_init.get(a).expect("tag a");
                let ib = map_init.get(b).expect("tag b");
                pd.ref_pos[ia][2].total_cmp(&pd.ref_pos[ib][2])
            });
        }

        // Copy interior weighted volumes and surface-correction factors onto the
        // mirror and y-collar points so interior points see exact infinite-in-y
        // and mirror-reflected-in-z families.
        {
            let mut st = registry.expect_mut::<PeriStateAtom>("mandel_init_state");
            for &(t_i, t_p) in &top_mirror_tags {
                let i = map_init.get(t_i).expect("top tag");
                let partner = map_init.get(t_p).expect("top partner tag");
                st.weighted_volume[i] = st.weighted_volume[partner];
                st.surface_dilatation[i] = st.surface_dilatation[partner];
                st.surface_deviatoric[i] = st.surface_deviatoric[partner];
            }
            for &(t_i, t_p) in &bot_mirror_tags {
                let i = map_init.get(t_i).expect("bot tag");
                let partner = map_init.get(t_p).expect("bot partner tag");
                st.weighted_volume[i] = st.weighted_volume[partner];
                st.surface_dilatation[i] = st.surface_dilatation[partner];
                st.surface_deviatoric[i] = st.surface_deviatoric[partner];
            }
            for &(t_i, t_p) in &y_collar_tags {
                let i = map_init.get(t_i).expect("y tag");
                let partner = map_init.get(t_p).expect("y partner tag");
                st.weighted_volume[i] = st.weighted_volume[partner];
                st.surface_dilatation[i] = st.surface_dilatation[partner];
                st.surface_deviatoric[i] = st.surface_deviatoric[partner];
            }
        }

        // Find x-column closest to x = 0.
        let ix_center = xs
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(idx, _)| idx)
            .expect("non-empty xs");

        // Plate effective mass per unit y-length.
        let mat = &table.materials[0];
        let specimen_mass_per_y = mat.density * (2.0 * cfg.half_width) * (2.0 * cfg.half_height);
        let plate_mass = cfg.plate_mass_factor * specimen_mass_per_y;

        // Report Darcy stability limit.
        let bond_store = registry.expect::<BondStore>("mandel_init_dt");
        let poro = registry.expect::<PeriPoroAtom>("mandel_init_poro");
        let dt_darcy_crit =
            compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map_init);

        println!(
            "SETUP nx={} ny={} nz={} dx={:.6e} delta={:.6e} m={:.2} a={:.6e} b={:.6e} F={:.6e} dt={:.6e} dt_darcy_crit={:.6e} biot_alpha={:.6e} storage={:.6e}",
            nx,
            ny,
            nz,
            dx,
            table.horizon,
            table.horizon / dx,
            cfg.half_width,
            cfg.half_height,
            cfg.half_force,
            atoms.dt,
            dt_darcy_crit,
            poro_cfg.biot_alpha,
            poro_cfg.storage
        );

        ms.dx = dx;
        ms.nx = nx;
        ms.ny = ny;
        ms.nz = nz;
        ms.jy_mid = jy_mid;
        ms.ix_center = ix_center;
        ms.interior_tags = interior_tags;
        ms.top_mirror_tags = top_mirror_tags;
        ms.bot_mirror_tags = bot_mirror_tags;
        ms.y_collar_tags = y_collar_tags;
        ms.midplane_by_ix = midplane_by_ix;
        ms.xs = xs;
        ms.plate_mass = plate_mass;
        ms.initialized = true;
    }

    let map = tag_index_map(&atoms);

    // 1. Plane strain on interior points: u_y = 0, v_y = 0.
    for &t_i in &ms.interior_tags {
        let i = map.get(t_i).expect("interior tag");
        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
        atoms.vel[i][1] = 0.0;
    }

    // 2. Top rigid frictionless mirror layer: u_x even, u_y = 0, u_z = 2*U - u_z(mirror).
    let u_plate = ms.plate_u;
    for &(t_i, t_p) in &ms.top_mirror_tags {
        let i = map.get(t_i).expect("top tag");
        let partner = map.get(t_p).expect("top partner tag");
        let ux_m = real_to_f64(atoms.pos[partner][0]) - pd.ref_pos[partner][0];
        let uz_m = real_to_f64(atoms.pos[partner][2]) - pd.ref_pos[partner][2];
        atoms.pos[i][0] = (pd.ref_pos[i][0] + ux_m) as Real;
        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
        atoms.pos[i][2] = (pd.ref_pos[i][2] + 2.0 * u_plate - uz_m) as Real;
        atoms.vel[i] = [0.0; 3];
    }

    // 3. Bottom rigid frictionless mirror layer: u_x even, u_y = 0, u_z = -2*U - u_z(mirror).
    for &(t_i, t_p) in &ms.bot_mirror_tags {
        let i = map.get(t_i).expect("bot tag");
        let partner = map.get(t_p).expect("bot partner tag");
        let ux_m = real_to_f64(atoms.pos[partner][0]) - pd.ref_pos[partner][0];
        let uz_m = real_to_f64(atoms.pos[partner][2]) - pd.ref_pos[partner][2];
        atoms.pos[i][0] = (pd.ref_pos[i][0] + ux_m) as Real;
        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
        atoms.pos[i][2] = (pd.ref_pos[i][2] - 2.0 * u_plate - uz_m) as Real;
        atoms.vel[i] = [0.0; 3];
    }

    // 4. Periodic y-collar layers: copy (u_x, 0, u_z) from midplane partner.
    for &(t_i, t_p) in &ms.y_collar_tags {
        let i = map.get(t_i).expect("y tag");
        let partner = map.get(t_p).expect("y partner tag");
        let ux_p = real_to_f64(atoms.pos[partner][0]) - pd.ref_pos[partner][0];
        let uz_p = real_to_f64(atoms.pos[partner][2]) - pd.ref_pos[partner][2];
        atoms.pos[i][0] = (pd.ref_pos[i][0] + ux_p) as Real;
        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz_p) as Real;
        atoms.vel[i] = [0.0; 3];
    }
}

/// Copies `theta`, `pore_pressure`, and `mobility` from interior points to
/// `z`-mirror and `y`-collar points after `peri_state_dilatation` and
/// `peri_poro_mobility`, so both `Force` and `PostForce` Darcy flux see exact
/// plane-strain and impermeable-plate boundary conditions.
fn sync_mirror_and_collar_state(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    ms: Res<MandelState>,
) {
    if !ms.initialized {
        return;
    }
    let map = tag_index_map(&atoms);
    let mut st = registry.expect_mut::<PeriStateAtom>("mandel_sync_st");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("mandel_sync_poro");

    for &(t_i, t_p) in &ms.top_mirror_tags {
        let i = map.get(t_i).expect("top tag");
        let partner = map.get(t_p).expect("top partner tag");
        st.theta[i] = st.theta[partner];
        poro.pore_pressure[i] = poro.pore_pressure[partner];
        poro.mobility[i] = poro.mobility[partner];
    }
    for &(t_i, t_p) in &ms.bot_mirror_tags {
        let i = map.get(t_i).expect("bot tag");
        let partner = map.get(t_p).expect("bot partner tag");
        st.theta[i] = st.theta[partner];
        poro.pore_pressure[i] = poro.pore_pressure[partner];
        poro.mobility[i] = poro.mobility[partner];
    }
    for &(t_i, t_p) in &ms.y_collar_tags {
        let i = map.get(t_i).expect("y tag");
        let partner = map.get(t_p).expect("y partner tag");
        st.theta[i] = st.theta[partner];
        poro.pore_pressure[i] = poro.pore_pressure[partner];
        poro.mobility[i] = poro.mobility[partner];
    }
}

/// Measures vertical plate reaction, advances the rigid plate displacement
/// under constant applied force `2F`, applies viscous damping to interior
/// points, and activates drained lateral boundaries at `step == undrained_steps`.
fn plate_and_damping(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<MandelConfig>,
    run_state: Res<RunState>,
    mut ms: ResMut<MandelState>,
) {
    if !ms.initialized {
        return;
    }

    let step = run_state.total_cycle;
    let dt = atoms.dt;
    let map = tag_index_map(&atoms);

    // Measure reaction force per unit y-length on top and bottom mirror collars.
    let mut f_top = 0.0f64;
    for &(t_i, _) in &ms.top_mirror_tags {
        let i = map.get(t_i).expect("top tag");
        f_top += real_to_f64(atoms.force[i][2]);
    }
    let mut f_bot = 0.0f64;
    for &(t_i, _) in &ms.bot_mirror_tags {
        let i = map.get(t_i).expect("bot tag");
        f_bot += real_to_f64(atoms.force[i][2]);
    }
    let f_react = 0.5 * (f_top - f_bot) / ms.dx;
    ms.plate_reaction = f_react;

    // Applied compressive load 2F (smooth cosine ramp during initial steps).
    let f_target = 2.0 * cfg.half_force;
    let f_ext = if cfg.ramp_steps > 0 && step < cfg.ramp_steps {
        let frac = (step + 1) as f64 / cfg.ramp_steps as f64;
        f_target * 0.5 * (1.0 - (std::f64::consts::PI * frac).cos())
    } else {
        f_target
    };

    // Symplectic damped update of the rigid plate displacement U(t).
    let accel = (f_react - f_ext) / ms.plate_mass;
    ms.plate_v = (ms.plate_v + accel * dt) / (1.0 + cfg.plate_damping * dt);
    ms.plate_u += ms.plate_v * dt;

    // Apply viscous damping to interior points and enforce u_y = 0.
    for &t_i in &ms.interior_tags {
        let i = map.get(t_i).expect("interior tag");
        let m = real_to_f64(atoms.mass[i]);
        let vx = real_to_f64(atoms.vel[i][0]);
        let vz = real_to_f64(atoms.vel[i][2]);
        atoms.force[i][0] -= (cfg.damping * m * vx) as Real;
        atoms.force[i][1] = 0.0;
        atoms.force[i][2] -= (cfg.damping * m * vz) as Real;
        atoms.vel[i][1] = 0.0;
    }

    // Zero forces and velocities on mirror and y-collar points.
    for &(t_i, _) in &ms.top_mirror_tags {
        let i = map.get(t_i).expect("top tag");
        atoms.force[i] = [0.0; 3];
        atoms.vel[i] = [0.0; 3];
    }
    for &(t_i, _) in &ms.bot_mirror_tags {
        let i = map.get(t_i).expect("bot tag");
        atoms.force[i] = [0.0; 3];
        atoms.vel[i] = [0.0; 3];
    }
    for &(t_i, _) in &ms.y_collar_tags {
        let i = map.get(t_i).expect("y tag");
        atoms.force[i] = [0.0; 3];
        atoms.vel[i] = [0.0; 3];
    }

    // Transition from undrained loading to drained consolidation.
    if !ms.drained_active && step + 1 >= cfg.undrained_steps {
        let mut poro = registry.expect_mut::<PeriPoroAtom>("mandel_open_drainage");
        let center_pts = &ms.midplane_by_ix[ms.ix_center];
        let p_center: f64 = center_pts
            .iter()
            .map(|&t| poro.pore_pressure[map.get(t).expect("center tag")])
            .sum::<f64>()
            / center_pts.len() as f64;
        let p_mean: f64 = ms
            .interior_tags
            .iter()
            .map(|&t| poro.pore_pressure[map.get(t).expect("int tag")])
            .sum::<f64>()
            / ms.interior_tags.len() as f64;

        ms.p0_measured = p_center;
        ms.uz0_measured = ms.plate_u;
        ms.peak_p_center = p_center;
        ms.peak_tau = 0.0;

        println!(
            "UNDRAINED step={} p_center={:.8e} p_mean={:.8e} uz_plate={:.8e} f_react={:.8e} f_ext={:.8e}",
            step + 1,
            p_center,
            p_mean,
            ms.plate_u,
            ms.plate_reaction,
            f_target
        );

        // Pin p = 0 on the outermost `drained_layers` x-columns on both sides.
        let n_drain = cfg.drained_layers.min(ms.nx / 2);
        for ix in 0..ms.nx {
            if ix < n_drain || ix >= ms.nx - n_drain {
                for &t in &ms.midplane_by_ix[ix] {
                    let i = map.get(t).expect("drain tag");
                    poro.fixed_pressure[i] = 1.0;
                    poro.pore_pressure[i] = 0.0;
                }
            }
        }
        // Sync drained pressure to mirror and y-collar points immediately.
        for &(t_i, t_p) in &ms.top_mirror_tags {
            let i = map.get(t_i).expect("top tag");
            let partner = map.get(t_p).expect("top partner tag");
            poro.pore_pressure[i] = poro.pore_pressure[partner];
            poro.fixed_pressure[i] = poro.fixed_pressure[partner];
        }
        for &(t_i, t_p) in &ms.bot_mirror_tags {
            let i = map.get(t_i).expect("bot tag");
            let partner = map.get(t_p).expect("bot partner tag");
            poro.pore_pressure[i] = poro.pore_pressure[partner];
            poro.fixed_pressure[i] = poro.fixed_pressure[partner];
        }
        for &(t_i, t_p) in &ms.y_collar_tags {
            let i = map.get(t_i).expect("y tag");
            let partner = map.get(t_p).expect("y partner tag");
            poro.pore_pressure[i] = poro.pore_pressure[partner];
            poro.fixed_pressure[i] = poro.fixed_pressure[partner];
        }

        ms.drained_active = true;
    }
}

fn report_and_diagnostics(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<MandelConfig>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    mut ms: ResMut<MandelState>,
) {
    if !ms.initialized {
        return;
    }

    let step = run_state.total_cycle;
    let map = tag_index_map(&atoms);
    let poro = registry.expect::<PeriPoroAtom>("mandel_report");
    let st = registry.expect::<PeriStateAtom>("mandel_report_st");
    let pd = registry.expect::<PeriAtom>("mandel_report_pd");

    if !ms.drained_active {
        if step.is_multiple_of(200) || step + 1 == cfg.undrained_steps {
            let center_pts = &ms.midplane_by_ix[ms.ix_center];
            let p_c: f64 = center_pts
                .iter()
                .map(|&t| poro.pore_pressure[map.get(t).expect("center tag")])
                .sum::<f64>()
                / center_pts.len() as f64;
            let th_c: f64 = center_pts
                .iter()
                .map(|&t| st.theta[map.get(t).expect("center tag")])
                .sum::<f64>()
                / center_pts.len() as f64;
            let right_pts = &ms.midplane_by_ix[ms.nx - 1];
            let ux_r: f64 = right_pts
                .iter()
                .map(|&t| {
                    let i = map.get(t).expect("right tag");
                    real_to_f64(atoms.pos[i][0]) - pd.ref_pos[i][0]
                })
                .sum::<f64>()
                / right_pts.len() as f64;
            let uz_layers: Vec<String> = center_pts
                .iter()
                .map(|&t| {
                    let i = map.get(t).expect("center tag");
                    format!("{:.3e}", real_to_f64(atoms.pos[i][2]) - pd.ref_pos[i][2])
                })
                .collect();
            println!(
                "LOAD step={} uz_plate={:.6e} ux_right={:.6e} theta_c={:.6e} p_c={:.6e} f_react={:.6e} uz_z=[{}]",
                step, ms.plate_u, ux_r, th_c, p_c, ms.plate_reaction, uz_layers.join(",")
            );
        }
        return;
    }

    let consol_step = (step + 1).saturating_sub(cfg.undrained_steps);
    let t_consol = consol_step as f64 * atoms.dt;
    let tau = cfg.consolidation_coeff * t_consol / (cfg.half_width * cfg.half_width);

    let center_pts = &ms.midplane_by_ix[ms.ix_center];
    let p_center: f64 = center_pts
        .iter()
        .map(|&t| poro.pore_pressure[map.get(t).expect("center tag")])
        .sum::<f64>()
        / center_pts.len() as f64;

    if tau >= 0.01 && p_center > ms.peak_p_center {
        ms.peak_p_center = p_center;
        ms.peak_tau = tau;
    }

    // Emit spatial pressure profiles at requested tau values.
    while ms.next_profile < cfg.profile_taus.len() && tau >= cfg.profile_taus[ms.next_profile] {
        let target_tau = cfg.profile_taus[ms.next_profile];
        let mut pairs = Vec::with_capacity(ms.nx);
        for ix in 0..ms.nx {
            let pts = &ms.midplane_by_ix[ix];
            let p_avg: f64 = pts
                .iter()
                .map(|&t| poro.pore_pressure[map.get(t).expect("prof tag")])
                .sum::<f64>()
                / pts.len() as f64;
            let xi = ms.xs[ix] / cfg.half_width;
            pairs.push(format!("{xi:.12}:{p_avg:.12e}"));
        }
        println!(
            "PROFILE target_tau={:.6} tau={:.6} uz_plate={:.8e} {}",
            target_tau,
            tau,
            ms.plate_u,
            pairs.join(",")
        );
        ms.next_profile += 1;
    }

    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if consol_step == 0 || consol_step.is_multiple_of(cfg.report_every) || last {
        let p_ratio = if ms.p0_measured > 0.0 {
            p_center / ms.p0_measured
        } else {
            0.0
        };
        println!(
            "CONSOL step={} tau={:.6} p_center={:.8e} p_over_p0={:.6} uz_plate={:.8e} f_react={:.8e}",
            consol_step, tau, p_center, p_ratio, ms.plate_u, ms.plate_reaction
        );
    }

    if last {
        let peak_ratio = if ms.p0_measured > 0.0 {
            ms.peak_p_center / ms.p0_measured
        } else {
            0.0
        };
        println!(
            "SUMMARY p0={:.8e} uz0={:.8e} peak_p_center={:.8e} peak_over_p0={:.6} peak_tau={:.6} final_tau={:.6} final_p_center={:.8e} final_uz={:.8e}",
            ms.p0_measured,
            ms.uz0_measured,
            ms.peak_p_center,
            peak_ratio,
            ms.peak_tau,
            tau,
            p_center,
            ms.plate_u
        );
    }
}
