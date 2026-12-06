//! Integration & unit tests for the extracted `peri_poro` slice/collar
//! indexing (`ColumnSlices`, `SlabSlices`), periodic ghost-sync helpers
//! (`PeriodicGhostMap`), fixed-stress mechanical equilibrium solvers
//! (`SliceStiffnessSolver`, `SlabStiffnessSolver`), and 1-D oedometric
//! equilibration helpers (`equilibrate_oedometer_quickmin`).

#![allow(clippy::unnecessary_cast)]

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use peri_poro::{
    compute_oedometer_centerline_dilatation, enforce_oedometer_hydraulic_bcs,
    enforce_oedometer_kinematics, equilibrate_oedometer_quickmin, flux_divergence_on_point,
    solve_slab_mechanical_equilibrium, solve_slice_mechanical_equilibrium, sync_ghost_poro,
    sync_ghost_positions, sync_ghost_positions_scaled_axis, sync_ghost_theta, ColumnSlices,
    OedometerDrainage, OedometerEquilibrationConfig, OedometerQuickMinWorkspace, PeriPoroAtom,
    PeriPoroDataPlugin, PoroConfig, SlabSlices, SlabStiffnessSolver, SliceStiffnessSolver,
};
use peri_state::{tag_index_map, PeriStateAtom, PeriStateDataPlugin, StateConfig};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunPlugin,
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

#[test]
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

#[test]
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
                let expected_z = f64::from(atoms.pos[l][2]) + slab.ghosts.offset_z[k] * 0.99;
                assert!((f64::from(atoms.pos[g][2]) - expected_z).abs() < 1e-12);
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

#[test]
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
            let uz_top = f64::from(atoms.pos[c_top][2]) - pd.ref_pos[c_top][2];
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
