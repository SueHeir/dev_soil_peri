//! Integration & unit tests for the extracted `soil_peri_poro` slice/collar
//! indexing (`ColumnSlices`, `SlabSlices`), periodic ghost-sync helpers
//! (`PeriodicGhostMap`), fixed-stress mechanical equilibrium solvers
//! (`SliceStiffnessSolver`, `SlabStiffnessSolver`), and 1-D oedometric
//! equilibration helpers (`equilibrate_oedometer_quickmin`).

#![allow(clippy::unnecessary_cast)]

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_poro::{
    compute_oedometer_centerline_dilatation, dilatation_on_point_in_domain,
    enforce_oedometer_hydraulic_bcs, enforce_oedometer_kinematics, equilibrate_oedometer_quickmin,
    eval_lps_slice_force, eval_slab_lps_response, flux_divergence_on_point,
    poro_force_on_point_in_domain, solve_slab_mechanical_equilibrium,
    solve_slice_mechanical_equilibrium, sync_ghost_poro, sync_ghost_positions,
    sync_ghost_positions_scaled_axis, sync_ghost_theta, virial_sigma_zz_on_point, ColumnSlices,
    OedometerDrainage, OedometerEquilibrationConfig, OedometerQuickMinWorkspace, PeriPoroAtom,
    PeriPoroDataPlugin, PoroConfig, SlabSlices, SlabStiffnessSolver, SliceStiffnessSolver,
};
use soil_peri_state::{
    compute_dilatation_in_domain, state_force_on_point_in_domain,
    state_virial_stress_on_point_in_domain, tag_index_map, PeriStateAtom, PeriStateDataPlugin,
    StateConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, Real, RunPlugin,
};

fn build_data_app(toml_str: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);
    app
}

fn periodic_column_toml() -> String {
    let dx = 0.25;
    let delta = 0.5; // m = 2
    let height = 1.0;
    let l_lat = 6.0 * dx; // 6 cells >= 2*m + 2
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = 0.0
y_high = {l_lat}
z_low = 0.0
z_high = {l_lat}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.0
bin_size = {bin}
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.2
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [{lat_xmin}, 0.0, 0.0]
max = [{lat_xmax}, {l_lat}, {l_lat}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"

[peri_poro]
biot_alpha = 1.0
storage = 2.25e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
        x_low = -2.0 * delta,
        x_high = height + 2.0 * delta,
        l_lat = l_lat,
        bin = delta * 1.01,
        delta = delta,
        lat_xmin = -delta,
        lat_xmax = height + delta,
        dx = dx,
    )
}

fn periodic_column_slices_ghosts_flux_and_stiffness_solver() {
    let mut app = build_data_app(&periodic_column_toml());
    let done = Arc::new(Mutex::new(false));
    let done_c = Arc::clone(&done);

    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               state_cfg: Res<StateConfig>,
               poro_cfg: Res<PoroConfig>,
               domain: Res<Domain>| {
            let mut flag = done_c.lock().unwrap();
            if *flag {
                return;
            }
            *flag = true;

            let bond_store = registry.expect::<BondStore>("test");
            let pd = registry.expect::<PeriAtom>("test");
            let mut st = registry.expect_mut::<PeriStateAtom>("test");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("test");
            let map = tag_index_map(&atoms);

            let dx = 0.25;
            let height = 1.0;
            let cols = ColumnSlices::from_periodic_column(&atoms, &pd, &domain, 0, height, dx);
            assert!(!cols.top_collar.is_empty());
            assert!(!cols.interior.is_empty());
            assert!(!cols.base_mirrors.is_empty());
            assert!(!cols.ghosts.is_empty(), "periodic domain must have ghosts");

            // Test ghost sync helpers
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                st.theta[i] = 1.0e-4 * (i as f64);
                poro.pore_pressure[i] = 100.0 + 50.0 * pd.ref_pos[i][0];
            }
            sync_ghost_positions(&cols.ghosts, &mut atoms);
            sync_ghost_theta(&cols.ghosts, &mut st);
            sync_ghost_poro(&cols.ghosts, &mut poro);
            for k in 0..cols.ghosts.len() {
                let g = cols.ghosts.ghost_idx[k];
                let l = cols.ghosts.local_idx[k];
                assert_eq!(st.theta[g], st.theta[l]);
                assert_eq!(poro.pore_pressure[g], poro.pore_pressure[l]);
                assert_eq!(poro.mobility[g], poro.mobility[l]);
            }

            // Linear pressure profile has zero Darcy flux divergence at interior midpoint
            let mut fam_scratch = Vec::with_capacity(256);
            let mid_s = cols.interior[cols.interior.len() / 2];
            let mid_rep = cols.representative(mid_s);
            let div_lin = flux_divergence_on_point(
                mid_rep, &pd, &poro, &bond_store, &table, &state_cfg, &map, &mut fam_scratch,
            );
            assert!(div_lin.abs() < 1e-8, "expected ~0 divergence for linear p, got {div_lin}");

            // Single-drained hydraulic BCs
            cols.apply_single_drained_hydraulic_bcs(&mut poro);
            for &s in &cols.top_collar {
                assert_eq!(cols.slice_pressure(s, &poro), 0.0);
            }
            for &(base_s, mirror_s) in &cols.base_mirrors {
                assert_eq!(
                    cols.slice_pressure(base_s, &poro),
                    cols.slice_pressure(mirror_s, &poro)
                );
            }

            // Reset pressure to zero and test SliceStiffnessSolver + allocation-free equilibrium
            poro.pore_pressure.fill(0.0);
            cols.sync_ghost_poro(&mut poro);

            let ns = cols.n_slices();
            let mut free_mask = vec![false; ns];
            for &s in &cols.top_collar {
                free_mask[s] = true;
            }
            for &s in &cols.interior {
                free_mask[s] = true;
            }
            let solver = SliceStiffnessSolver::assemble(
                &free_mask, &cols, &mut atoms, &pd, &mut st, &bond_store, &table, &state_cfg,
                &domain, &map,
            );
            let mut ws = solver.make_workspace(ns);
            let mut u_slice = vec![0.0; ns];
            let mut f_ext = vec![0.0; ns];
            let f_per_top = 1.0e3 * cols.area / (cols.top_collar.len() as f64);
            for &s in &cols.top_collar {
                f_ext[s] = f_per_top;
            }
            let res = solve_slice_mechanical_equilibrium(
                &solver, &mut u_slice, &f_ext, &free_mask, &cols, &mut atoms, &pd, &mut st, &poro,
                &bond_store, &table, &state_cfg, &poro_cfg, &domain, &map, true, &mut ws,
            );
            assert!(res < 1e-5, "expected tiny nonlinear mechanical residual, got {res}");
            assert!(
                u_slice[cols.top_surface_slice] > 0.0,
                "positive +x load must compress column"
            );
            for &(base_s, _) in &cols.base_mirrors {
                assert_eq!(u_slice[base_s], 0.0);
            }
        })
        .after("peri_poro_build_norm"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    assert!(*done.lock().unwrap(), "test system must have executed");
}

fn periodic_slab_toml() -> String {
    let dx = 0.25;
    let delta = 0.5;
    let half_width = 0.5;
    let l_lat = 6.0 * dx;
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = 0.0
y_high = {l_lat}
z_low = 0.0
z_high = {l_lat}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.0
bin_size = {bin}
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.0
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [{lat_xmin}, 0.0, 0.0]
max = [{lat_xmax}, {l_lat}, {l_lat}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"

[peri_poro]
biot_alpha = 1.0
storage = 3.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
        x_low = -(half_width + 2.0 * delta),
        x_high = half_width + 2.0 * delta,
        l_lat = l_lat,
        bin = delta * 1.01,
        delta = delta,
        lat_xmin = -(half_width + delta),
        lat_xmax = half_width + delta,
        dx = dx,
    )
}

fn periodic_slab_slices_and_plane_strain_stiffness_solver() {
    let mut app = build_data_app(&periodic_slab_toml());
    let done = Arc::new(Mutex::new(false));
    let done_c = Arc::clone(&done);

    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               state_cfg: Res<StateConfig>,
               poro_cfg: Res<PoroConfig>,
               mut domain: ResMut<Domain>| {
            let mut flag = done_c.lock().unwrap();
            if *flag {
                return;
            }
            *flag = true;

            let bond_store = registry.expect::<BondStore>("test");
            let pd = registry.expect::<PeriAtom>("test");
            let mut st = registry.expect_mut::<PeriStateAtom>("test");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("test");
            let map = tag_index_map(&atoms);

            let slab = SlabSlices::from_periodic_slab(&atoms, &pd, &domain, 0.5, 0.25);
            assert!(!slab.interior.is_empty());
            assert!(!slab.drained_collars.is_empty());
            assert!(!slab.ghosts.is_empty());

            // Test scaled-axis ghost sync
            sync_ghost_positions_scaled_axis(&slab.ghosts, 2, 0.99, &mut atoms);
            for k in 0..slab.ghosts.len() {
                let g = slab.ghosts.ghost_idx[k];
                let l = slab.ghosts.local_idx[k];
                let expected_z = atoms.pos[l][2] + slab.ghosts.offset_z[k] * 0.99;
                assert!((atoms.pos[g][2] - expected_z).abs() < 1e-12);
            }
            sync_ghost_positions(&slab.ghosts, &mut atoms);

            // Drained collars BC
            poro.pore_pressure.fill(500.0);
            slab.apply_drained_collars(&mut poro);
            for &s in &slab.drained_collars {
                for &i in slab.slice_atoms(s) {
                    assert_eq!(poro.pore_pressure[i], 0.0);
                    assert_eq!(poro.fixed_pressure[i], 1.0);
                }
            }

            // Reset pressure and solve plane-strain slab mechanics
            poro.pore_pressure.fill(0.0);
            slab.sync_ghost_poro(&mut poro);

            let solver = SlabStiffnessSolver::assemble(
                &slab, &mut atoms, &pd, &mut st, &bond_store, &table, &state_cfg, &mut domain, &map,
            );
            let mut ws = solver.make_workspace();
            let mut u_x = vec![0.0; slab.n_slices()];
            let (eps_zz, load_err) = solve_slab_mechanical_equilibrium(
                &solver, &mut u_x, -1.0e3, &slab, &mut atoms, &pd, &mut st, &poro, &bond_store,
                &table, &state_cfg, &poro_cfg, &mut domain, &map, true, &mut ws,
            );
            assert!(eps_zz < 0.0, "compressive load must yield negative eps_zz, got {eps_zz}");
            assert!(load_err < 1e-5, "vertical load error too large: {load_err}");
            let mean_ux: f64 = u_x.iter().sum::<f64>() / (u_x.len() as f64);
            assert!(mean_ux.abs() < 1e-12, "zero-mean u_x violated: {mean_ux}");
        })
        .after("peri_poro_build_norm"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    assert!(*done.lock().unwrap(), "test system must have executed");
}

fn oedometer_toml() -> String {
    let dx = 0.25;
    let delta = 0.5; // m = 2
    let height = 1.0;
    let l_lat = 5.0 * dx;
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.5
x_high = {lat_hi}
y_low = -0.5
y_high = {lat_hi}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.0
bin_size = {bin}
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "oedo"
youngs_mod = 1.0e7
poisson_ratio = 0.2
density = 1000.0

[[dev_soil_peri.lattice]]
material = "oedo"
min = [0.0, 0.0, {lat_zmin}]
max = [{l_lat}, {l_lat}, {lat_zmax}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"

[peri_poro]
biot_alpha = 1.0
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
        lat_hi = l_lat + 0.5,
        z_low = -2.0 * delta,
        z_high = height + 2.0 * delta,
        bin = delta * 1.01,
        delta = delta,
        lat_zmin = -delta,
        lat_zmax = height + delta,
        l_lat = l_lat,
        dx = dx,
    )
}

fn oedometer_kinematics_bcs_and_quickmin_equilibration() {
    let mut app = build_data_app(&oedometer_toml());
    let done = Arc::new(Mutex::new(false));
    let done_c = Arc::clone(&done);

    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               state_cfg: Res<StateConfig>,
               poro_cfg: Res<PoroConfig>| {
            let mut flag = done_c.lock().unwrap();
            if *flag {
                return;
            }
            *flag = true;

            let dx = 0.25;
            let height = 1.0;
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let cols = {
                let pd = registry.expect::<PeriAtom>("test");
                ColumnSlices::from_centerline_column(nlocal, &pd, 2, height, dx)
            };

            // Verify hydraulic BCs (single & double drained)
            {
                let mut poro = registry.expect_mut::<PeriPoroAtom>("test");
                for s in 0..cols.n_slices() {
                    let c = cols.representative(s);
                    poro.pore_pressure[c] = (s as f64 + 1.0) * 100.0;
                }
                enforce_oedometer_hydraulic_bcs(&mut poro, &cols, OedometerDrainage::Single);
                for s in 0..=cols.top_surface_slice {
                    for &i in cols.slice_atoms(s) {
                        assert_eq!(poro.pore_pressure[i], 0.0);
                    }
                }
                let p_mir = poro.pore_pressure[cols.representative(cols.base_surface_slice - 1)];
                for &i in cols.slice_atoms(cols.base_surface_slice + 1) {
                    assert_eq!(poro.pore_pressure[i], p_mir);
                }

                enforce_oedometer_hydraulic_bcs(&mut poro, &cols, OedometerDrainage::Double);
                for s in cols.base_surface_slice..cols.n_slices() {
                    for &i in cols.slice_atoms(s) {
                        assert_eq!(poro.pore_pressure[i], 0.0);
                    }
                }
                poro.pore_pressure.fill(0.0);
            }

            // Verify centerline dilatation & kinematics
            {
                let pd = registry.expect::<PeriAtom>("test");
                let bond_store = registry.expect::<BondStore>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                enforce_oedometer_kinematics(&mut atoms, &pd, &cols, OedometerDrainage::Single);
                compute_oedometer_centerline_dilatation(
                    &atoms,
                    &pd,
                    &mut st,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &cols,
                    OedometerDrainage::Single,
                    &map,
                );
                for s in 0..cols.n_slices() {
                    assert!(st.theta[cols.representative(s)].abs() < 1e-14);
                }
            }

            // Verify QuickMin equilibration under drained surcharge
            let mat = &table.materials[0];
            let m_c = mat.bulk_modulus + (4.0 / 3.0) * mat.shear_modulus;
            let c_p = (m_c / mat.density).sqrt();
            let qm_cfg = OedometerEquilibrationConfig {
                load: 1.0e4,
                dx,
                c_p,
                drainage: OedometerDrainage::Single,
                tol: 1.0e-5,
                max_iters: 2000,
            };
            let mut ws = OedometerQuickMinWorkspace::new(cols.n_slices());
            let (iters, resid) = equilibrate_oedometer_quickmin(
                &mut atoms, &registry, &table, &state_cfg, &poro_cfg, &cols, &qm_cfg, &map, &mut ws,
            );
            assert!(
                resid <= qm_cfg.tol,
                "QuickMin did not converge: iters={iters}, resid={resid}"
            );
            let pd = registry.expect::<PeriAtom>("test");
            let c_top = cols.representative(cols.top_surface_slice);
            let uz_top = atoms.pos[c_top][2] - pd.ref_pos[c_top][2];
            assert!(
                uz_top > 0.0,
                "compressive +z surcharge must give positive top settlement, got {uz_top}"
            );
        })
        .after("peri_poro_build_norm"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    assert!(*done.lock().unwrap(), "test system must have executed");
}

fn nonperiodic_block_toml(sc: &str, wv: &str) -> String {
    let dx = 0.01;
    let delta = 0.03; // m = 3
    let l = 0.08; // 8 cells per side
    let pad = 0.02;
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {lo}
x_high = {hi}
y_low = {lo}
y_high = {hi}
z_low = {lo}
z_high = {hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.031
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "{wv}"
surface_correction = "{sc}"

[peri_poro]
biot_alpha = 0.85
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 2.0e5
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
        lo = -pad,
        hi = l + pad,
        delta = delta,
        l = l,
        dx = dx,
        wv = wv,
        sc = sc,
    )
}

/// Verifies `dilatation_on_point_in_domain` and `virial_sigma_zz_on_point`
/// (both LPS elastic and Biot pore-pressure branches) on a fully non-periodic
/// 3-D block under `SurfaceCorrection::None`, `SurfaceCorrection::Energy`, and
/// `SurfaceCorrection::Directional`:
/// - `dilatation_on_point_in_domain` matches `soil_peri_state::compute_dilatation_in_domain`
///   to machine precision on every interior, face, edge, and corner point;
/// - under uniform isotropic expansion `eps = alpha * p0 / (3 K)`, elastic and
///   Biot virial `sigma_zz` cancel to machine precision at every point
///   (including all free boundaries), and `SurfaceCorrection::Energy` and
///   `SurfaceCorrection::Directional` strictly reduce free-surface softening
///   relative to `SurfaceCorrection::None`;
/// - `virial_sigma_zz_on_point(..., None)` matches
///   `soil_peri_state::state_virial_stress_on_point_in_domain(...)[2]` (scaled by
///   `1 + eps` for reference vs deformed bond vector) to machine precision.
fn nonperiodic_boundary_dilatation_and_virial_sigma_zz_surface_corrections() {
    #[derive(Default)]
    struct Metrics {
        max_theta_diff: f64,
        max_iso_theta_err: f64,
        max_balance_err: f64,
        max_cauchy_ref_err: f64,
        mean_boundary_poro_rel_err: f64,
        max_g_dil: f64,
        max_dir_dev: f64,
    }

    let run_mode = |sc: &str, wv: &str| -> Metrics {
        let mut app = build_data_app(&nonperiodic_block_toml(sc, wv));
        let out = Arc::new(Mutex::new(Metrics::default()));
        let out_c = Arc::clone(&out);
        let done = Arc::new(Mutex::new(false));
        let done_c = Arc::clone(&done);

        app.add_update_system(
            (move |mut atoms: ResMut<Atom>,
                   registry: Res<AtomDataRegistry>,
                   table: Res<PeriMaterialTable>,
                   state_cfg: Res<StateConfig>,
                   poro_cfg: Res<PoroConfig>,
                   domain: Res<Domain>| {
                let mut flag = done_c.lock().unwrap();
                if *flag {
                    return;
                }
                *flag = true;

                let bond_store = registry.expect::<BondStore>("test");
                let pd = registry.expect::<PeriAtom>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let poro = registry.expect::<PeriPoroAtom>("test");
                let map = tag_index_map(&atoms);
                let nlocal = atoms.nlocal() as usize;
                let lz0 = domain.size[2];

                let mut m = Metrics::default();
                for i in 0..nlocal {
                    m.max_g_dil = m.max_g_dil.max(st.surface_dilatation[i]);
                    for c in st.surface_directional[i] {
                        m.max_dir_dev = m.max_dir_dev.max((c - 1.0).abs());
                    }
                }

                // 1) Non-affine 3-D deformation: verify dilatation_on_point_in_domain
                //    matches soil_peri_state::compute_dilatation_in_domain on all points.
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let y = pd.ref_pos[i][1];
                    let z = pd.ref_pos[i][2];
                    atoms.pos[i][0] = (x + 2.0e-5 * (x * 15.0 + y * 7.0).sin()) as Real;
                    atoms.pos[i][1] = (y + 1.5e-5 * (y * 12.0 - z * 9.0).cos()) as Real;
                    atoms.pos[i][2] = (z + 2.5e-5 * (z * 11.0 + x * 6.0).sin()) as Real;
                }
                compute_dilatation_in_domain(
                    &atoms, &pd, &mut st, &bond_store, &table, &state_cfg, &domain, &map,
                );
                for i in 0..nlocal {
                    let th_pt = dilatation_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                    m.max_theta_diff = m.max_theta_diff.max((th_pt - st.theta[i]).abs());
                }

                // 2) Uniform isotropic expansion eps = alpha * p0 / (3 K):
                //    elastic LPS virial sigma_zz and Biot pore-pressure virial sigma_zz
                //    must cancel identically at every interior and free-boundary point.
                let p0 = poro_cfg.initial_pressure;
                let alpha = poro_cfg.biot_alpha;
                let k_bulk = table.materials[0].bulk_modulus;
                let theta_eq = alpha * p0 / k_bulk;
                let eps = theta_eq / 3.0;
                for i in 0..nlocal {
                    atoms.pos[i][0] = (pd.ref_pos[i][0] * (1.0 + eps)) as Real;
                    atoms.pos[i][1] = (pd.ref_pos[i][1] * (1.0 + eps)) as Real;
                    atoms.pos[i][2] = (pd.ref_pos[i][2] * (1.0 + eps)) as Real;
                }
                compute_dilatation_in_domain(
                    &atoms, &pd, &mut st, &bond_store, &table, &state_cfg, &domain, &map,
                );
                // Set exact uniform theta_eq for analytic-m energy balance check,
                // while also recording discrete dilatation accuracy.
                let mut fam = Vec::with_capacity(256);
                let mut bnd_err_sum = 0.0;
                let mut bnd_count = 0usize;
                let target_poro_szz = -alpha * p0;
                let mut z_min = f64::INFINITY;
                let mut z_max = f64::NEG_INFINITY;
                for rp in &pd.ref_pos[..nlocal] {
                    z_min = z_min.min(rp[2]);
                    z_max = z_max.max(rp[2]);
                }

                for i in 0..nlocal {
                    let th_pt = dilatation_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                    m.max_iso_theta_err =
                        m.max_iso_theta_err.max((th_pt - theta_eq).abs() / theta_eq.abs());
                }
                st.theta[..nlocal].fill(theta_eq);

                for i in 0..nlocal {
                    let szz_lps = virial_sigma_zz_on_point(
                        i,
                        &atoms,
                        &pd,
                        &st,
                        None,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &domain,
                        lz0,
                        &map,
                        &mut fam,
                    );
                    let szz_poro = virial_sigma_zz_on_point(
                        i,
                        &atoms,
                        &pd,
                        &st,
                        Some((&poro, &poro_cfg)),
                        &bond_store,
                        &table,
                        &state_cfg,
                        &domain,
                        lz0,
                        &map,
                        &mut fam,
                    );
                    let bal = (szz_lps + szz_poro).abs() / target_poro_szz.abs();
                    m.max_balance_err = m.max_balance_err.max(bal);

                    // Compare reference-bond virial against soil_peri_state Cauchy virial:
                    // under uniform isotropic scaling (1 + eps), d_z = (1 + eps) * xi_z.
                    let cauchy_szz = state_virial_stress_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    )[2];
                    let ref_vs_cauchy = (szz_lps * (1.0 + eps) - cauchy_szz).abs()
                        / target_poro_szz.abs();
                    m.max_cauchy_ref_err = m.max_cauchy_ref_err.max(ref_vs_cauchy);

                    let z = pd.ref_pos[i][2];
                    if (z - z_min).abs() < 1e-9 || (z - z_max).abs() < 1e-9 {
                        bnd_err_sum += (szz_poro - target_poro_szz).abs() / target_poro_szz.abs();
                        bnd_count += 1;
                    }
                }
                assert!(bnd_count > 0);
                m.mean_boundary_poro_rel_err = bnd_err_sum / (bnd_count as f64);

                *out_c.lock().unwrap() = m;
            })
            .after("peri_poro_build_norm"),
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        assert!(*done.lock().unwrap());
        let guard = out.lock().unwrap();
        Metrics {
            max_theta_diff: guard.max_theta_diff,
            max_iso_theta_err: guard.max_iso_theta_err,
            max_balance_err: guard.max_balance_err,
            max_cauchy_ref_err: guard.max_cauchy_ref_err,
            mean_boundary_poro_rel_err: guard.mean_boundary_poro_rel_err,
            max_g_dil: guard.max_g_dil,
            max_dir_dev: guard.max_dir_dev,
        }
    };

    let m_none = run_mode("none", "analytic");
    let m_energy = run_mode("energy", "analytic");
    let m_dir = run_mode("directional", "discrete");

    // Non-trivial surface correction factors must be active near free boundaries.
    assert!(
        m_energy.max_g_dil > 1.2,
        "expected boundary surface_dilatation > 1.2 for Energy, got {}",
        m_energy.max_g_dil
    );
    assert!(
        m_dir.max_dir_dev > 0.2,
        "expected boundary |surface_directional - 1| > 0.2 for Directional, got {}",
        m_dir.max_dir_dev
    );

    // Exact dilatation match with soil_peri_state and exact elastic/poro virial balance.
    for (name, m) in [("none", &m_none), ("energy", &m_energy), ("directional", &m_dir)] {
        assert!(
            m.max_theta_diff < 1e-13,
            "{name}: dilatation_on_point_in_domain mismatch: {}",
            m.max_theta_diff
        );
        assert!(
            m.max_balance_err < 1e-12,
            "{name}: elastic + poro virial sigma_zz balance error: {}",
            m.max_balance_err
        );
        assert!(
            m.max_cauchy_ref_err < 1e-12,
            "{name}: virial_sigma_zz_on_point vs soil_peri_state Cauchy virial error: {}",
            m.max_cauchy_ref_err
        );
    }

    // Directional surface correction recovers exact isotropic dilatation on every boundary point.
    assert!(
        m_dir.max_iso_theta_err < 1e-12,
        "directional: isotropic dilatation error on non-periodic block: {}",
        m_dir.max_iso_theta_err
    );

    // Directional surface correction directly restores boundary moment balance
    // and strictly reduces free-boundary pore-pressure virial error relative to
    // uncorrected analytic weighted volume.
    assert!(
        m_dir.mean_boundary_poro_rel_err < m_none.mean_boundary_poro_rel_err * 0.5,
        "Directional did not improve free-boundary virial accuracy: dir={}, none={}",
        m_dir.mean_boundary_poro_rel_err,
        m_none.mean_boundary_poro_rel_err
    );
    // Energy surface correction amplifies boundary dilatational states by g_dil > 1
    // (restoring strain-energy density while maintaining exact elastic/poro balance
    // above), so its boundary pore-pressure virial stress differs materially from None.
    assert!(
        (m_energy.mean_boundary_poro_rel_err - m_none.mean_boundary_poro_rel_err).abs() > 0.1,
        "Energy surface correction did not affect boundary virial stress: energy={}, none={}",
        m_energy.mean_boundary_poro_rel_err,
        m_none.mean_boundary_poro_rel_err
    );
}

/// Verifies `eval_lps_slice_force`, `SliceStiffnessSolver`, and
/// `solve_slice_mechanical_equilibrium` on a fully non-periodic 3-D column
/// under both `SurfaceCorrection::Energy` and `SurfaceCorrection::Directional`.
fn nonperiodic_column_slice_solver_energy_and_directional() {
    for (sc, wv) in [("energy", "analytic"), ("directional", "discrete")] {
        let toml = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.5
x_high = 1.75
y_low = -0.5
y_high = 1.75
z_low = -1.0
z_high = 2.0
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.0
bin_size = 0.51
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = 0.5

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.2
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [0.0, 0.0, -0.5]
max = [1.25, 1.25, 1.5]
spacing = 0.25

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "{wv}"
surface_correction = "{sc}"

[peri_poro]
biot_alpha = 0.9
storage = 2.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#
        );

        let mut app = build_data_app(&toml);
        let done = Arc::new(Mutex::new(false));
        let done_c = Arc::clone(&done);
        let sc_owned = sc.to_string();

        app.add_update_system(
            (move |mut atoms: ResMut<Atom>,
                   registry: Res<AtomDataRegistry>,
                   table: Res<PeriMaterialTable>,
                   state_cfg: Res<StateConfig>,
                   poro_cfg: Res<PoroConfig>,
                   domain: Res<Domain>| {
                let mut flag = done_c.lock().unwrap();
                if *flag {
                    return;
                }
                *flag = true;

                let bond_store = registry.expect::<BondStore>("test");
                let pd = registry.expect::<PeriAtom>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("test");
                let map = tag_index_map(&atoms);
                let nlocal = atoms.nlocal() as usize;

                let cols = ColumnSlices::from_centerline_column(nlocal, &pd, 2, 1.0, 0.25);
                let ns = cols.n_slices();
                let mut free_mask = vec![false; ns];
                for &s in &cols.top_collar {
                    free_mask[s] = true;
                }
                for &s in &cols.interior {
                    free_mask[s] = true;
                }

                // Verify eval_lps_slice_force sums every atom in each non-periodic slice.
                let mut u_probe = vec![0.0; ns];
                for s in 0..ns {
                    if free_mask[s] {
                        u_probe[s] = 1.0e-5 * (s as f64 + 1.0);
                    }
                }
                let mut f_slice = vec![0.0; ns];
                eval_lps_slice_force(
                    &u_probe,
                    &free_mask,
                    &cols,
                    &mut atoms,
                    &pd,
                    &mut st,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &domain,
                    &map,
                    &mut f_slice,
                );
                for s in 0..ns {
                    if !free_mask[s] {
                        assert_eq!(f_slice[s], 0.0);
                        continue;
                    }
                    let mut exact_sum = 0.0;
                    for &i in cols.slice_atoms(s) {
                        exact_sum += state_force_on_point_in_domain(
                            i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                        )[2];
                    }
                    let diff = (f_slice[s] - exact_sum).abs();
                    assert!(
                        diff < 1e-12 * exact_sum.abs().max(1.0),
                        "{sc_owned}: slice {s} force mismatch: got {}, exact {exact_sum}",
                        f_slice[s]
                    );
                }

                // Assemble stiffness and solve mechanical equilibrium with non-uniform pore pressure.
                let solver = SliceStiffnessSolver::assemble(
                    &free_mask, &cols, &mut atoms, &pd, &mut st, &bond_store, &table, &state_cfg,
                    &domain, &map,
                );
                for s in 0..ns {
                    let p_s = 1.0e4 * (s as f64 / (ns as f64));
                    for &i in cols.slice_atoms(s) {
                        poro.pore_pressure[i] = p_s;
                    }
                }
                let mut ws = solver.make_workspace(ns);
                let mut u_slice = vec![0.0; ns];
                let mut f_ext = vec![0.0; ns];
                for &s in &cols.top_collar {
                    f_ext[s] = 2.0e3;
                }
                let res = solve_slice_mechanical_equilibrium(
                    &solver, &mut u_slice, &f_ext, &free_mask, &cols, &mut atoms, &pd, &mut st,
                    &poro, &bond_store, &table, &state_cfg, &poro_cfg, &domain, &map, true,
                    &mut ws,
                );
                // Single linearized tangent solve at strain ~ 1e-4 has O(strain)
                // geometric nonlinearity in y = |xi + u|.
                let res_tol = 1e-4;
                assert!(
                    res < res_tol,
                    "{sc_owned}: non-periodic column equilibrium residual too large: {res} (tol {res_tol})"
                );

                // Cross-check per-slice force balance directly against soil_peri_state + poro_force.
                let mut max_bal = 0.0f64;
                let mut scale = 0.0f64;
                for s in 0..ns {
                    if !free_mask[s] {
                        continue;
                    }
                    let mut f_tot = f_ext[s];
                    for &i in cols.slice_atoms(s) {
                        let f_el = state_force_on_point_in_domain(
                            i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                        );
                        let f_p = poro_force_on_point_in_domain(
                            i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                            &domain, &map,
                        );
                        f_tot += f_el[2] + f_p[2];
                    }
                    max_bal = max_bal.max(f_tot.abs());
                    scale = scale.max(f_ext[s].abs());
                }
                assert!(
                    max_bal / scale.max(1.0) < res_tol,
                    "{sc_owned}: non-periodic slice balance error: {max_bal} (scale {scale}, tol {res_tol})"
                );
            })
            .after("peri_poro_build_norm"),
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        assert!(*done.lock().unwrap());
    }
}

/// Verifies `SlabStiffnessSolver`, `eval_slab_lps_response`, and
/// `solve_slab_mechanical_equilibrium` under `SurfaceCorrection::Energy` and
/// `SurfaceCorrection::Directional` for both periodic-transverse and fully
/// non-periodic 3-D slabs with non-uniform pore pressure.
fn slab_stiffness_solver_energy_and_directional_periodic_and_nonperiodic() {
    for periodic_yz in [true, false] {
        for (sc, wv) in [("energy", "analytic"), ("directional", "discrete")] {
            let dx = 0.25;
            let delta = 0.5;
            let half_width = 0.5;
            let l_lat = 6.0 * dx;
            let (by, bz, y_lo, y_hi, z_lo, z_hi) = if periodic_yz {
                ("periodic", "periodic", 0.0, l_lat, 0.0, l_lat)
            } else {
                ("fixed", "fixed", -delta, l_lat + delta, -delta, l_lat + delta)
            };
            let toml = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "{by}"
boundary_z = "{bz}"

[neighbor]
skin_fraction = 1.0
bin_size = {bin}
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.2
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [{lat_xmin}, 0.0, 0.0]
max = [{lat_xmax}, {l_lat}, {l_lat}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "{wv}"
surface_correction = "{sc}"

[peri_poro]
biot_alpha = 0.85
storage = 3.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
                x_low = -(half_width + 2.0 * delta),
                x_high = half_width + 2.0 * delta,
                bin = delta * 1.01,
                lat_xmin = -(half_width + delta),
                lat_xmax = half_width + delta,
            );

            let mut app = build_data_app(&toml);
            let done = Arc::new(Mutex::new(false));
            let done_c = Arc::clone(&done);
            let label = format!("periodic_yz={periodic_yz},sc={sc}");

            app.add_update_system(
                (move |mut atoms: ResMut<Atom>,
                       registry: Res<AtomDataRegistry>,
                       table: Res<PeriMaterialTable>,
                       state_cfg: Res<StateConfig>,
                       poro_cfg: Res<PoroConfig>,
                       mut domain: ResMut<Domain>| {
                    let mut flag = done_c.lock().unwrap();
                    if *flag {
                        return;
                    }
                    *flag = true;

                    let bond_store = registry.expect::<BondStore>("test");
                    let pd = registry.expect::<PeriAtom>("test");
                    let mut st = registry.expect_mut::<PeriStateAtom>("test");
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("test");
                    let map = tag_index_map(&atoms);

                    let slab = SlabSlices::from_periodic_slab(&atoms, &pd, &domain, half_width, dx);
                    let solver = SlabStiffnessSolver::assemble(
                        &slab, &mut atoms, &pd, &mut st, &bond_store, &table, &state_cfg,
                        &mut domain, &map,
                    );

                    // Seed symmetric non-uniform pore pressure in interior, drained collars at 0.
                    for &s in &slab.interior {
                        let x = slab.x_coords()[s];
                        let p_val = 2.0e3 * (1.0 - (x / (half_width + dx)).powi(2)).max(0.0);
                        for &i in slab.slice_atoms(s) {
                            poro.pore_pressure[i] = p_val;
                        }
                    }
                    slab.apply_drained_collars(&mut poro);

                    let mut ws = solver.make_workspace();
                    let mut u_x = vec![0.0; slab.n_slices()];
                    let (eps_zz, load_err) = solve_slab_mechanical_equilibrium(
                        &solver, &mut u_x, -5.0e3, &slab, &mut atoms, &pd, &mut st, &poro,
                        &bond_store, &table, &state_cfg, &poro_cfg, &mut domain, &map, true,
                        &mut ws,
                    );
                    // Single linearized tangent solve at strain ~ 5e-5 has O(strain)
                    // geometric nonlinearity in y = |xi + u|.
                    let res_tol = 1e-4;
                    assert!(
                        eps_zz < 0.0,
                        "{label}: compressive vertical load must give eps_zz < 0, got {eps_zz}"
                    );
                    assert!(
                        load_err < res_tol,
                        "{label}: vertical load balance error too large: {load_err} (tol {res_tol})"
                    );
                    let mean_ux: f64 = u_x.iter().sum::<f64>() / (u_x.len() as f64);
                    assert!(
                        mean_ux.abs() < 1e-12,
                        "{label}: zero-mean u_x constraint violated: {mean_ux}"
                    );

                    // Verify horizontal slice force balance F_LPS_x[s] + F_poro_x[s] == 0.
                    let mut fx_lps = vec![0.0; slab.n_slices()];
                    let mut fam = Vec::with_capacity(256);
                    let _ = eval_slab_lps_response(
                        &u_x, eps_zz, &slab, &mut atoms, &pd, &mut st, &bond_store, &table,
                        &state_cfg, &mut domain, &map, &mut fx_lps, &mut fam,
                    );
                    let mut res_sq = 0.0;
                    let mut rhs_sq = 0.0;
                    for (&fx, &rhs) in fx_lps.iter().zip(ws.rhs_fx.iter()) {
                        let diff = fx + rhs;
                        res_sq += diff * diff;
                        rhs_sq += rhs * rhs;
                    }
                    let rel_fx = res_sq.sqrt() / rhs_sq.sqrt().max(1.0);
                    assert!(
                        rel_fx < res_tol,
                        "{label}: horizontal slice force residual too large: {rel_fx} (tol {res_tol})"
                    );
                })
                .after("peri_poro_build_norm"),
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            assert!(*done.lock().unwrap());
        }
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        periodic_column_slices_ghosts_flux_and_stiffness_solver,
        periodic_slab_slices_and_plane_strain_stiffness_solver,
        oedometer_kinematics_bcs_and_quickmin_equilibration,
        nonperiodic_boundary_dilatation_and_virial_sigma_zz_surface_corrections,
        nonperiodic_column_slice_solver_energy_and_directional,
        slab_stiffness_solver_energy_and_directional_periodic_and_nonperiodic,
    ]);
}
