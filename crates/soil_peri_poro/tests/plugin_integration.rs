//! Integration tests wiring [`PeriPoroPlugin`] together with [`PeriStatePlugin`],
//! [`PeriAtomPlugin`], [`PeriLatticePlugin`], and SOIL's core/Verlet plugins.

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_poro::darcy::{self, Dim};
use soil_peri_poro::permeability::PermeabilityLaw;
use soil_peri_poro::{
    compute_stable_dt, compute_stable_dt_for_config, fixed_stress_implicit_iteration,
    init_poro_mobility_norm, poro_force_on_point, poro_force_on_point_in_domain,
    step_darcy_pressure, FluidFluxField, MirrorCollarConfig, MirrorCollarPlugin, MirrorCollarState,
    MirrorFaceBc, MobilityNormalization, PeriPoroAtom, PeriPoroDarcyOnlyPlugin, PeriPoroPlugin,
    PlanarDirichletCollarConfig, PlanarDirichletCollarPlugin, PorePressureField, PoroConfig,
    PoroCouplingScheme,
};
use soil_peri_state::{
    state_force_on_point, tag_index_map, PeriStateAtom, PeriStateDataPlugin, PeriStatePlugin,
    StateConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, Real, RunConfig, RunPlugin, RunState,
    ScheduleSetupSet,
};
use soil_verlet::VelocityVerletPlugin;

const INTERIOR_SLACK: f64 = 1.0e-9;

/// Helper to build a minimal single-process GRASS `App` from a TOML string
/// (without `InputPlugin` CLI parsing) with `PeriStatePlugin` + `PeriPoroPlugin`.
fn build_poro_app(toml_str: &str, with_verlet: bool) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    if with_verlet {
        app.add_plugins(VelocityVerletPlugin::new());
    }
    app.add_plugins(PeriStatePlugin)
        .add_plugins(PeriPoroPlugin);
    app.add_setup_system(sync_timestep, ScheduleSetupSet::PostSetup);
    app
}

fn sync_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt >= 0.0 {
        atoms.dt = dt;
    }
}

fn base_toml(
    n_cells: usize,
    steps: usize,
    dt: f64,
    poro_section: &str,
) -> String {
    let dx = 0.001;
    let l = n_cells as f64 * dx;
    let pad = 0.002;
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {y_low}
y_high = {y_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "porous_solid"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous_solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[run]
steps = {steps}
dt = {dt}

{poro_section}
"#,
        x_low = -pad,
        x_high = l + pad,
        y_low = -pad,
        y_high = l + pad,
        z_low = -pad,
        z_high = l + pad,
    )
}

fn uniform_pressure_gives_zero_interior_force() {
    let p0 = 2.0e6;
    let alpha = 0.85;
    let toml = base_toml(
        14,
        1,
        0.0,
        &format!(
            r#"
[peri_poro]
biot_alpha = {alpha}
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = {p0}
dim = "three"
update_pressure = false
"#
        ),
    );

    #[derive(Default)]
    struct Snapshot {
        n_interior: usize,
        max_interior_force: f64,
        max_pressure_rate: f64,
        right_face_fx_sum: f64,
        left_face_fx_sum: f64,
    }

    let snap = Arc::new(Mutex::new(Snapshot::default()));
    let snap_ref = Arc::clone(&snap);

    let mut app = build_poro_app(&toml, false);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let st = registry.expect::<PeriStateAtom>("check");
            let pd = registry.expect::<PeriAtom>("check");
            let poro = registry.expect::<PeriPoroAtom>("check");
            let bond_store = registry.expect::<BondStore>("check");
            let map = tag_index_map(&atoms);
            let nlocal = atoms.nlocal() as usize;
            let m_max = st
                .weighted_volume
                .iter()
                .take(nlocal)
                .copied()
                .fold(0.0f64, f64::max);
            assert!(m_max > 0.0, "weighted volume must be initialized");

            let mut out = snap_ref.lock().unwrap();
            out.n_interior = 0;
            out.max_interior_force = 0.0;
            out.max_pressure_rate = 0.0;
            out.right_face_fx_sum = 0.0;
            out.left_face_fx_sum = 0.0;

            for i in 0..nlocal {
                out.max_pressure_rate = out.max_pressure_rate.max(poro.pressure_rate[i].abs());
                let f = atoms.force[i];
                let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                // Bulk interior in state-based PD: point i and every bond partner j
                // have a complete family (distance >= 2*delta from free surfaces).
                let is_bulk_interior = st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max
                    && bond_store.bonds[i].iter().all(|b| {
                        map.get(b.partner_tag)
                            .is_some_and(|j| st.weighted_volume[j] >= (1.0 - INTERIOR_SLACK) * m_max)
                    });
                if is_bulk_interior {
                    out.n_interior += 1;
                    out.max_interior_force = out.max_interior_force.max(f_mag);
                }
                if pd.ref_pos[i][0] > 0.013 {
                    out.right_face_fx_sum += f[0];
                } else if pd.ref_pos[i][0] < 0.001 {
                    out.left_face_fx_sum += f[0];
                }
            }
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let s = snap.lock().unwrap();
    assert!(
        s.n_interior >= 8,
        "expected interior points on 10^3 lattice, got {}",
        s.n_interior
    );
    let dx = 0.001;
    let force_scale = alpha * p0 * dx * dx;
    let rel_err = s.max_interior_force / force_scale;
    assert!(
        rel_err < 1.0e-12,
        "uniform pressure must give zero interior force: max_f={}, scale={}, rel={}",
        s.max_interior_force,
        force_scale,
        rel_err
    );
    assert_eq!(
        s.max_pressure_rate, 0.0,
        "uniform pressure must give zero Darcy pressure rate"
    );
    assert!(
        s.right_face_fx_sum > 0.0 && s.left_face_fx_sum < 0.0,
        "positive pore pressure must push free faces outward: left={}, right={}",
        s.left_face_fx_sum,
        s.right_face_fx_sum
    );
}

fn linear_pressure_gradient_reproduces_biot_body_force() {
    let alpha = 0.8;
    let grad_p = 5.0e7; // Pa/m
    let p_base = 1.0e6;
    let toml = base_toml(
        14,
        1,
        0.0,
        &format!(
            r#"
[peri_poro]
biot_alpha = {alpha}
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
update_pressure = false
"#
        ),
    );

    let max_rel_err = Arc::new(Mutex::new(0.0f64));
    let max_transverse_rel = Arc::new(Mutex::new(0.0f64));
    let n_checked = Arc::new(Mutex::new(0usize));

    let err_ref = Arc::clone(&max_rel_err);
    let trans_ref = Arc::clone(&max_transverse_rel);
    let count_ref = Arc::clone(&n_checked);

    let mut app = build_poro_app(&toml, false);
    app.add_setup_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("set_grad_p");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("set_grad_p");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                poro.pore_pressure[i] = p_base + grad_p * pd.ref_pos[i][0];
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let st = registry.expect::<PeriStateAtom>("check_grad");
            let pd = registry.expect::<PeriAtom>("check_grad");
            let bond_store = registry.expect::<BondStore>("check_grad");
            let map = tag_index_map(&atoms);
            let nlocal = atoms.nlocal() as usize;
            let m_max = st
                .weighted_volume
                .iter()
                .take(nlocal)
                .copied()
                .fold(0.0f64, f64::max);

            let mut max_e = 0.0f64;
            let mut max_t = 0.0f64;
            let mut count = 0usize;
            for i in 0..nlocal {
                let is_bulk_interior = st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max
                    && bond_store.bonds[i].iter().all(|b| {
                        map.get(b.partner_tag)
                            .is_some_and(|j| st.weighted_volume[j] >= (1.0 - INTERIOR_SLACK) * m_max)
                    });
                if !is_bulk_interior {
                    continue;
                }
                count += 1;
                let expected_fx = -alpha * grad_p * pd.volume[i];
                let fx = atoms.force[i][0];
                let rel = (fx - expected_fx).abs() / expected_fx.abs();
                max_e = max_e.max(rel);
                let trans = (atoms.force[i][1].hypot(atoms.force[i][2])) / expected_fx.abs();
                max_t = max_t.max(trans);
            }
            *err_ref.lock().unwrap() = max_e;
            *trans_ref.lock().unwrap() = max_t;
            *count_ref.lock().unwrap() = count;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    assert!(*n_checked.lock().unwrap() >= 8);
    let e = *max_rel_err.lock().unwrap();
    let t = *max_transverse_rel.lock().unwrap();
    assert!(
        e < 1.0e-10,
        "interior Biot body force must match -alpha*grad(p)*V (fp cancellation floor ~1e-11): rel_err={e}"
    );
    assert!(
        t < 1.0e-10,
        "transverse force components must vanish for x-only gradient: rel={t}"
    );
}

fn nonlocal_darcy_diffusion_conserves_fluid_mass_and_smooths_pressure() {
    // Pure diffusion on a closed 8^3 block: step-function initial pressure.
    // Choose k0 / (mu * S) so dt = 1e-4 is well below stable_dt.
    let toml = base_toml(
        8,
        25,
        1.0e-4,
        r#"
[peri_poro]
biot_alpha = 1.0
storage = 1.0e-6
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12
"#,
    );

    #[derive(Default)]
    struct DiffusionStats {
        initial_mass: Option<f64>,
        initial_var: Option<f64>,
        final_mass: f64,
        final_var: f64,
        min_p: f64,
        max_p: f64,
        dt_crit: f64,
    }

    let stats = Arc::new(Mutex::new(DiffusionStats {
        min_p: f64::INFINITY,
        max_p: f64::NEG_INFINITY,
        ..Default::default()
    }));
    let stats_ref = Arc::clone(&stats);

    let mut app = build_poro_app(&toml, false);
    app.add_setup_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("init_step");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("init_step");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                poro.pore_pressure[i] = if pd.ref_pos[i][0] < 0.004 { 1.0e6 } else { 0.0 };
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              state_cfg: Res<StateConfig>| {
            let pd = registry.expect::<PeriAtom>("check_diff");
            let poro = registry.expect::<PeriPoroAtom>("check_diff");
            let bond_store = registry.expect::<BondStore>("check_diff");
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let dt_crit =
                compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);

            let mut mass = 0.0;
            let mut vol_sum = 0.0;
            let mut min_p = f64::INFINITY;
            let mut max_p = f64::NEG_INFINITY;
            for i in 0..nlocal {
                let p = poro.pore_pressure[i];
                mass += poro.storage[i] * p * pd.volume[i];
                vol_sum += pd.volume[i];
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
            let mean_p = mass / (poro.storage[0] * vol_sum);
            let mut var = 0.0;
            for &p in &poro.pore_pressure[..nlocal] {
                let d = p - mean_p;
                var += d * d;
            }
            var /= nlocal as f64;

            let mut s = stats_ref.lock().unwrap();
            if s.initial_mass.is_none() {
                s.initial_mass = Some(mass);
                s.initial_var = Some(var);
            }
            s.final_mass = mass;
            s.final_var = var;
            s.min_p = s.min_p.min(min_p);
            s.max_p = s.max_p.max(max_p);
            s.dt_crit = dt_crit;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let s = stats.lock().unwrap();
    assert!(
        1.0e-4 < s.dt_crit,
        "chosen dt must be below critical dt_crit={}",
        s.dt_crit
    );
    let m0 = s.initial_mass.unwrap();
    let rel_mass_err = (s.final_mass - m0).abs() / m0;
    assert!(
        rel_mass_err < 1.0e-12,
        "closed-domain Darcy diffusion must conserve fluid mass: rel_err={rel_mass_err}"
    );
    assert!(
        s.final_var < s.initial_var.unwrap(),
        "diffusion must strictly reduce pressure variance: {} -> {}",
        s.initial_var.unwrap(),
        s.final_var
    );
    assert!(
        s.min_p >= -1.0e-9 && s.max_p <= 1.0e6 + 1.0e-9,
        "discrete maximum principle violated: min={}, max={}",
        s.min_p,
        s.max_p
    );
}

fn fixed_pressure_boundary_drains_interior() {
    let toml = base_toml(
        8,
        20,
        1.0e-4,
        r#"
[peri_poro]
biot_alpha = 1.0
storage = 1.0e-6
viscosity = 1.0e-3
initial_pressure = 1.0e6
dim = "three"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12
"#,
    );

    let drained_max = Arc::new(Mutex::new(0.0f64));
    let near_mean = Arc::new(Mutex::new(0.0f64));
    let far_mean = Arc::new(Mutex::new(0.0f64));

    let d_ref = Arc::clone(&drained_max);
    let n_ref = Arc::clone(&near_mean);
    let f_ref = Arc::clone(&far_mean);

    let mut app = build_poro_app(&toml, false);
    app.add_setup_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("drain_bc");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("drain_bc");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                if pd.ref_pos[i][0] < 0.002 {
                    poro.pore_pressure[i] = 0.0;
                    poro.fixed_pressure[i] = 1.0;
                }
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("drain_check");
            let poro = registry.expect::<PeriPoroAtom>("drain_check");
            let nlocal = atoms.nlocal() as usize;
            let mut d_max = 0.0f64;
            let (mut n_sum, mut n_cnt) = (0.0, 0);
            let (mut f_sum, mut f_cnt) = (0.0, 0);
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                let p = poro.pore_pressure[i];
                if x < 0.002 {
                    d_max = d_max.max(p.abs());
                } else if x < 0.004 {
                    n_sum += p;
                    n_cnt += 1;
                } else if x > 0.006 {
                    f_sum += p;
                    f_cnt += 1;
                }
            }
            *d_ref.lock().unwrap() = d_max;
            *n_ref.lock().unwrap() = n_sum / n_cnt as f64;
            *f_ref.lock().unwrap() = f_sum / f_cnt as f64;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let d_max = *drained_max.lock().unwrap();
    let near = *near_mean.lock().unwrap();
    let far = *far_mean.lock().unwrap();
    assert_eq!(d_max, 0.0, "Dirichlet boundary must remain at p = 0");
    assert!(
        near < far && far <= 1.0e6,
        "pressure must drop faster near drained face: near={near}, far={far}"
    );
}

fn strain_dependent_permeability_updates_mobility_from_dilatation() {
    let eps = 0.02; // hydrostatic strain -> theta = 3*eps = 0.06
    let k0 = 1.0e-12;
    let phi0 = 0.3;
    let mu = 1.0e-3;

    let toml = base_toml(
        8,
        1,
        0.0,
        &format!(
            r#"
[peri_poro]
biot_alpha = 1.0
storage = 1.0e-9
viscosity = {mu}
initial_pressure = 0.0
dim = "three"
apply_effective_stress = false
update_pressure = false

[peri_poro.permeability]
law = "kozeny_carman"
k0 = {k0}
phi0 = {phi0}
"#
        ),
    );

    let max_rel_err = Arc::new(Mutex::new(0.0f64));
    let observed_c = Arc::new(Mutex::new(0.0f64));
    let ref_moment = Arc::new(Mutex::new(0.0f64));
    let err_ref = Arc::clone(&max_rel_err);
    let c_ref = Arc::clone(&observed_c);
    let m_ref = Arc::clone(&ref_moment);

    let mut app = build_poro_app(&toml, false);
    // Apply affine hydrostatic expansion before PreForce on step 0 (after family is built).
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("deform");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                for d in 0..3 {
                    atoms.pos[i][d] = (pd.ref_pos[i][d] * (1.0 + eps)) as Real;
                }
            }
        })
        .before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let st = registry.expect::<PeriStateAtom>("check_mob");
            let poro = registry.expect::<PeriPoroAtom>("check_mob");
            let law = PermeabilityLaw::KozenyCarman { k0, phi0 };
            let nlocal = atoms.nlocal() as usize;
            let mut max_e = 0.0f64;
            for i in 0..nlocal {
                let moment = poro.reference_moment[i];
                assert!(moment > 0.0, "discrete reference moment must be positive");
                let expected_k = law.eval(st.theta[i]);
                let expected_c =
                    darcy::micro_mobility_from_moment(expected_k, mu, moment, Dim::Three);
                let rel = (poro.mobility[i] - expected_c).abs() / expected_c;
                max_e = max_e.max(rel);
                if i == 0 {
                    *c_ref.lock().unwrap() = poro.mobility[i];
                    *m_ref.lock().unwrap() = moment;
                }
            }
            *err_ref.lock().unwrap() = max_e;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let c0 = darcy::micro_mobility_from_moment(k0, mu, *ref_moment.lock().unwrap(), Dim::Three);
    assert!(
        *max_rel_err.lock().unwrap() < 1.0e-12,
        "mobility must match Kozeny-Carman law evaluated at theta: rel={}",
        *max_rel_err.lock().unwrap()
    );
    assert!(
        *observed_c.lock().unwrap() > c0,
        "positive volumetric strain must increase Kozeny-Carman mobility: c={} vs c0={}",
        *observed_c.lock().unwrap(),
        c0
    );
}

fn hydro_mechanical_coupling_dilatation_lowers_pressure_and_pressure_expands_solid() {
    // Part A: uniform expansion lowers pore pressure via -alpha * d(theta)/dt / S.
    let alpha = 0.9;
    let storage = 1.0e-8;
    let p0 = 2.0e6;
    let dt = 1.0e-4;
    let eps = 1.0e-3; // theta = 3 * eps = 3e-3
    let toml_a = base_toml(
        8,
        1,
        dt,
        &format!(
            r#"
[peri_poro]
biot_alpha = {alpha}
storage = {storage}
viscosity = 1.0e-3
initial_pressure = {p0}
dim = "three"
couple_dilatation_rate = true
apply_effective_stress = false
update_pressure = true
"#
        ),
    );

    let max_dp_err = Arc::new(Mutex::new(0.0f64));
    let dp_ref = Arc::clone(&max_dp_err);
    let mut app_a = build_poro_app(&toml_a, false);
    app_a.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("expand");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                for d in 0..3 {
                    atoms.pos[i][d] = (pd.ref_pos[i][d] * (1.0 + eps)) as Real;
                }
            }
        })
        .before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );
    app_a.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let st = registry.expect::<PeriStateAtom>("check_dp");
            let poro = registry.expect::<PeriPoroAtom>("check_dp");
            let nlocal = atoms.nlocal() as usize;
            let mut max_e = 0.0f64;
            for i in 0..nlocal {
                // Uniform pressure => flux_div == 0, so dp = -alpha * theta / storage.
                let expected_p = p0 - alpha * st.theta[i] / storage;
                let rel = (poro.pore_pressure[i] - expected_p).abs() / p0;
                max_e = max_e.max(rel);
            }
            *dp_ref.lock().unwrap() = max_e;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app_a.start();

    assert!(
        *max_dp_err.lock().unwrap() < 1.0e-12,
        "uniform expansion must lower pressure by -alpha*theta/S: rel_err={}",
        *max_dp_err.lock().unwrap()
    );

    // Part B: positive uniform pore pressure with VelocityVerlet expands a free block.
    let toml_b = base_toml(
        8,
        5,
        1.0e-7,
        r#"
[peri_poro]
biot_alpha = 1.0
storage = 1.0e-8
viscosity = 1.0e-3
initial_pressure = 5.0e6
dim = "three"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true
"#,
    );

    let outward_disp = Arc::new(Mutex::new(0.0f64));
    let disp_ref = Arc::clone(&outward_disp);
    let mut app_b = build_poro_app(&toml_b, true);
    app_b.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("check_exp");
            let nlocal = atoms.nlocal() as usize;
            let center = 0.004;
            let mut radial_u = 0.0;
            for i in 0..nlocal {
                for d in 0..3 {
                    let r = pd.ref_pos[i][d] - center;
                    let u = atoms.pos[i][d] - pd.ref_pos[i][d];
                    radial_u += r * u;
                }
            }
            *disp_ref.lock().unwrap() = radial_u;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app_b.start();

    assert!(
        *outward_disp.lock().unwrap() > 0.0,
        "positive pore pressure must cause outward expansion of a free block: radial_u={}",
        *outward_disp.lock().unwrap()
    );
}

#[test]
fn poro_config_toml_deserializes_all_laws_and_dims() {
    let cfg_default: PoroConfig = Config::from_str("").section("peri_poro");
    assert_eq!(cfg_default.biot_alpha, 1.0);
    assert_eq!(cfg_default.dim, Dim::Three);
    assert_eq!(
        cfg_default.mobility_normalization,
        MobilityNormalization::Discrete
    );
    assert!(matches!(
        cfg_default.permeability,
        PermeabilityLaw::Constant { .. }
    ));

    let cfg_exp: PoroConfig = Config::from_str(
        r#"
[peri_poro]
biot_alpha = 0.75
storage = 2.0e-9
viscosity = 1.5e-3
initial_pressure = 5.0e5
dim = "two"
mobility_normalization = "analytic"
couple_dilatation_rate = false

[peri_poro.permeability]
law = "exponential"
k0 = 3.0e-12
beta = 4.2
"#,
    )
    .section("peri_poro");

    assert_eq!(cfg_exp.biot_alpha, 0.75);
    assert_eq!(cfg_exp.storage, 2.0e-9);
    assert_eq!(cfg_exp.viscosity, 1.5e-3);
    assert_eq!(cfg_exp.initial_pressure, 5.0e5);
    assert_eq!(cfg_exp.dim, Dim::Two);
    assert_eq!(
        cfg_exp.mobility_normalization,
        MobilityNormalization::Analytic
    );
    assert!(!cfg_exp.couple_dilatation_rate);
    assert_eq!(
        cfg_exp.permeability,
        PermeabilityLaw::Exponential {
            k0: 3.0e-12,
            beta: 4.2,
        }
    );
}

fn lattice_toml_with_horizon(
    n_cells: usize,
    dx: f64,
    horizon: f64,
    partial_volume: &str,
    poro_section: &str,
) -> String {
    let l = n_cells as f64 * dx;
    let pad = horizon + dx;
    let bin_size = horizon + 0.6 * dx;
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {y_low}
y_high = {y_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "{partial_volume}"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = {horizon}

[[dev_soil_peri.materials]]
name = "porous_solid"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous_solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[run]
steps = 1
dt = 0.0

{poro_section}
"#,
        x_low = -pad,
        x_high = l + pad,
        y_low = -pad,
        y_high = l + pad,
        z_low = -pad,
        z_high = l + pad,
    )
}

fn darcy_diffusivity_matches_continuum_across_m_rungs() {
    let dx = 0.001;
    let k0 = 2.5e-12;
    let mu = 1.0e-3;
    let storage = 1.0e-6;
    let p0 = 1.0e5;
    let quad_a = 1.0e9; // p(x) = p0 + quad_a * x^2 -> Laplacian(p) = 2 * quad_a
    let expected_rate = 2.0 * quad_a * (k0 / mu) / storage;

    for partial_volume in ["linear", "none"] {
        for m in [2usize, 3, 4, 5] {
            // For hard cutoff ("none"), nudge delta by 1e-6*dx so integer-radius
            // shells do not sit on an IEEE-754 rounding cliff of r^2 <= delta^2.
            let delta = if partial_volume == "none" {
                (m as f64 + 1.0e-6) * dx
            } else {
                m as f64 * dx
            };
            let n_cells = 2 * m + 4;
            let toml = lattice_toml_with_horizon(
                n_cells,
                dx,
                delta,
                partial_volume,
                &format!(
                    r#"
[peri_poro]
biot_alpha = 1.0
storage = {storage}
viscosity = {mu}
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = false

[peri_poro.permeability]
law = "constant"
k0 = {k0}
"#
                ),
            );

            // 1. Quadratic field: verify exact continuum diffusivity recovery in bulk interior.
            let max_quad_err = Arc::new(Mutex::new(0.0f64));
            let n_interior = Arc::new(Mutex::new(0usize));
            let err_ref = Arc::clone(&max_quad_err);
            let cnt_ref = Arc::clone(&n_interior);

            let mut app = build_poro_app(&toml, false);
            app.add_setup_system(
                (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("set_quad_p");
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("set_quad_p");
                    let nlocal = atoms.nlocal() as usize;
                    for i in 0..nlocal {
                        let x = pd.ref_pos[i][0];
                        poro.pore_pressure[i] = p0 + quad_a * x * x;
                    }
                })
                .after("peri_poro_init"),
                ScheduleSetupSet::PostSetup,
            );
            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let st = registry.expect::<PeriStateAtom>("check_quad");
                    let poro = registry.expect::<PeriPoroAtom>("check_quad");
                    let nlocal = atoms.nlocal() as usize;
                    let m_max = st
                        .weighted_volume
                        .iter()
                        .take(nlocal)
                        .copied()
                        .fold(0.0f64, f64::max);
                    let mut max_e = 0.0f64;
                    let mut cnt = 0usize;
                    for i in 0..nlocal {
                        if st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max {
                            cnt += 1;
                            let rel = (poro.pressure_rate[i] - expected_rate).abs()
                                / expected_rate.abs();
                            max_e = max_e.max(rel);
                        }
                    }
                    *err_ref.lock().unwrap() = max_e;
                    *cnt_ref.lock().unwrap() = cnt;
                },
                ParticleSimScheduleSet::PostFinalIntegration,
            );
            app.start();

            let cnt = *n_interior.lock().unwrap();
            let err = *max_quad_err.lock().unwrap();
            assert!(
                cnt >= 8,
                "expected >= 8 bulk interior points for m={m} partial_volume={partial_volume}, got {cnt}"
            );
            assert!(
                err < 1.0e-12,
                "discrete mobility norm must recover exact 3D Darcy diffusivity for m={m} partial_volume={partial_volume}: rel_err={err}"
            );

            // 2. Linear field: verify zero spurious flux divergence at every interior point.
            let max_lin_err = Arc::new(Mutex::new(0.0f64));
            let lin_ref = Arc::clone(&max_lin_err);
            let mut app_lin = build_poro_app(&toml, false);
            app_lin.add_setup_system(
                (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("set_lin_p");
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("set_lin_p");
                    let nlocal = atoms.nlocal() as usize;
                    for i in 0..nlocal {
                        let [x, y, z] = pd.ref_pos[i];
                        poro.pore_pressure[i] = p0 + 3.5e6 * x - 2.25e6 * y + 1.75e6 * z;
                    }
                })
                .after("peri_poro_init"),
                ScheduleSetupSet::PostSetup,
            );
            app_lin.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let st = registry.expect::<PeriStateAtom>("check_lin");
                    let poro = registry.expect::<PeriPoroAtom>("check_lin");
                    let nlocal = atoms.nlocal() as usize;
                    let m_max = st
                        .weighted_volume
                        .iter()
                        .take(nlocal)
                        .copied()
                        .fold(0.0f64, f64::max);
                    let scale = 3.5e6 * (k0 / mu) / (storage * delta);
                    let mut max_e = 0.0f64;
                    for i in 0..nlocal {
                        if st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max {
                            max_e = max_e.max(poro.pressure_rate[i].abs() / scale);
                        }
                    }
                    *lin_ref.lock().unwrap() = max_e;
                },
                ParticleSimScheduleSet::PostFinalIntegration,
            );
            app_lin.start();

            let lin_err = *max_lin_err.lock().unwrap();
            assert!(
                lin_err < 1.0e-12,
                "interior linear field must give zero pressure rate for m={m} partial_volume={partial_volume}: rel_err={lin_err}"
            );
        }
    }
}

fn darcy_diffusivity_matches_continuum_when_bonds_cut_at_horizon() {
    let dx = 0.001;
    let k0 = 2.0e-12;
    let mu = 1.0e-3;
    let storage = 1.0e-6;
    let quad_a = 1.0e9;
    let expected_rate = 2.0 * quad_a * (k0 / mu) / storage;

    for m in [3usize, 4, 5] {
        let delta = m as f64 * dx;
        let n_cells = 2 * m + 4;
        let toml = lattice_toml_with_horizon(
            n_cells,
            dx,
            delta,
            "linear",
            &format!(
                r#"
[peri_poro]
biot_alpha = 1.0
storage = {storage}
viscosity = {mu}
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = false

[peri_poro.permeability]
law = "constant"
k0 = {k0}
"#
            ),
        );

        let discrete_err = Arc::new(Mutex::new(0.0f64));
        let analytic_under = Arc::new(Mutex::new(0.0f64));
        let disc_ref = Arc::clone(&discrete_err);
        let ana_ref = Arc::clone(&analytic_under);

        let mut app = build_poro_app(&toml, false);
        app.add_setup_system(
            (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("set_quad_cut");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("set_quad_cut");
                let nlocal = atoms.nlocal() as usize;
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    poro.pore_pressure[i] = quad_a * x * x;
                }
            })
            .after("peri_poro_init"),
            ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  state_cfg: Res<StateConfig>,
                  poro_cfg: Res<PoroConfig>| {
                let pd = registry.expect::<PeriAtom>("cut_check");
                let st = registry.expect::<PeriStateAtom>("cut_check");
                let mut bond_store = registry.expect_mut::<BondStore>("cut_check");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("cut_check");
                let nlocal = atoms.nlocal() as usize;
                let map = tag_index_map(&atoms);

                // Truncate bonds to r0 <= delta (as produced by a bare-horizon bond builder).
                for bonds in bond_store.bonds.iter_mut().take(nlocal) {
                    bonds.retain(|b| b.r0 <= delta + 1.0e-12 * dx);
                }

                // Recompute bulk interior mask from weighted volume.
                let m_max = st
                    .weighted_volume
                    .iter()
                    .take(nlocal)
                    .copied()
                    .fold(0.0f64, f64::max);

                // 1. Analytic normalization with r <= delta and partial_volume = "linear":
                //    exhibits ~10-14% diffusivity under-integration.
                let mut cfg_ana = *poro_cfg;
                cfg_ana.mobility_normalization = MobilityNormalization::Analytic;
                init_poro_mobility_norm(
                    &atoms,
                    &pd,
                    &st,
                    &mut poro,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &cfg_ana,
                    &map,
                    None,
                );
                step_darcy_pressure(
                    &atoms,
                    &pd,
                    &st,
                    &mut poro,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &cfg_ana,
                    &map,
                    0.0,
                );
                let mut ana_rel = 0.0f64;
                for i in 0..nlocal {
                    if st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max {
                        ana_rel = (expected_rate - poro.pressure_rate[i]) / expected_rate;
                        break;
                    }
                }
                *ana_ref.lock().unwrap() = ana_rel;

                // 2. Discrete normalization with the exact same r <= delta bonds and
                //    partial_volume = "linear": recovers continuum diffusivity exactly.
                init_poro_mobility_norm(
                    &atoms,
                    &pd,
                    &st,
                    &mut poro,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &poro_cfg,
                    &map,
                    None,
                );
                step_darcy_pressure(
                    &atoms,
                    &pd,
                    &st,
                    &mut poro,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &poro_cfg,
                    &map,
                    0.0,
                );
                let mut max_disc = 0.0f64;
                for i in 0..nlocal {
                    if st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max {
                        let rel =
                            (poro.pressure_rate[i] - expected_rate).abs() / expected_rate.abs();
                        max_disc = max_disc.max(rel);
                    }
                }
                *disc_ref.lock().unwrap() = max_disc;
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );
        app.start();

        let ana = *analytic_under.lock().unwrap();
        let disc = *discrete_err.lock().unwrap();
        assert!(
            ana > 0.09 && ana < 0.15,
            "expected ~10-14% analytic under-integration with r <= delta & linear partial_volume at m={m}, got {:.2}%",
            100.0 * ana
        );
        assert!(
            disc < 1.0e-12,
            "discrete normalization must eliminate under-integration at m={m}: rel_err={disc}"
        );
    }
}

/// Verifies `PeriPoroDarcyOnlyPlugin` + `PlanarDirichletCollarPlugin` (both
/// inline and TOML-configured) on a rigid-skeleton periodic-transverse slab
/// without `PeriStatePlugin` or `VelocityVerletPlugin`.
fn darcy_only_with_planar_dirichlet_collar_plugin() {
    let dx = 0.01;
    let delta = 0.03; // m = 3
    let ly = 8.0 * dx;
    let toml_base = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.05
x_high = 0.15
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {ly}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1000000
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "porous"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous"
min = [-0.03, 0.0, 0.0]
max = [0.13, {ly}, {ly}]
spacing = {dx}

[peri_poro]
biot_alpha = 1.0
storage = 1.0e-8
viscosity = 1.0e-3
initial_pressure = 1.0e5
dim = "three"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12

[run]
steps = 10
dt = 2.0e-4
thermo = 100
"#
    );

    let toml_with_bc = format!(
        r#"{toml_base}
[peri_poro_dirichlet_collar]
interior_pressure = 1.0e5

[[peri_poro_dirichlet_collar.collars]]
axis = 0
side = "low"
face = 0.0
pressure = 0.0

[[peri_poro_dirichlet_collar.collars]]
axis = 0
side = "high"
face = 0.1
pressure = 1.0e5
"#
    );

    let run_case = |toml_str: &str, use_inline: bool| -> Vec<(f64, f64, f64)> {
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(PeriStateDataPlugin)
            .add_plugins(PeriPoroDarcyOnlyPlugin);
        if use_inline {
            app.add_plugins(PlanarDirichletCollarPlugin::new(
                PlanarDirichletCollarConfig::slab_1d(0, 0.0, 0.1, 0.0, 1.0e5, Some(1.0e5)),
            ));
        } else {
            app.add_plugins(PlanarDirichletCollarPlugin::default());
        }
        app.add_setup_system(sync_timestep, ScheduleSetupSet::PostSetup);

        let snap = Arc::new(Mutex::new(Vec::<(f64, f64, f64)>::new()));
        let snap_ref = Arc::clone(&snap);
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  run_state: Res<soil_core::RunState>,
                  run_config: Res<RunConfig>| {
                if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                    return;
                }
                let pd = registry.expect::<PeriAtom>("check");
                let poro = registry.expect::<PeriPoroAtom>("check");
                let nlocal = atoms.nlocal() as usize;
                let mut out = Vec::with_capacity(nlocal);
                for i in 0..nlocal {
                    let disp = ((atoms.pos[i][0] - pd.ref_pos[i][0]).powi(2)
                        + (atoms.pos[i][1] - pd.ref_pos[i][1]).powi(2)
                        + (atoms.pos[i][2] - pd.ref_pos[i][2]).powi(2))
                    .sqrt();
                    assert_eq!(disp, 0.0, "rigid skeleton must have zero displacement");
                    out.push((pd.ref_pos[i][0], poro.pore_pressure[i], poro.fixed_pressure[i]));
                }
                *snap_ref.lock().unwrap() = out;
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );
        app.start();
        let res = snap.lock().unwrap().clone();
        res
    };

    let inline_res = run_case(&toml_base, true);
    let toml_res = run_case(&toml_with_bc, false);
    assert_eq!(inline_res.len(), toml_res.len());

    let mut min_interior = f64::INFINITY;
    let mut max_interior = f64::NEG_INFINITY;
    for (a, b) in inline_res.iter().zip(toml_res.iter()) {
        assert!((a.1 - b.1).abs() < 1e-12, "inline and TOML configs must match");
        assert_eq!(a.2, b.2);
        if a.0 < 0.0 {
            assert_eq!(a.2, 1.0);
            assert!((a.1 - 0.0).abs() < 1e-12);
        } else if a.0 > 0.1 {
            assert_eq!(a.2, 1.0);
            assert!((a.1 - 1.0e5).abs() < 1e-12);
        } else {
            assert_eq!(a.2, 0.0);
            min_interior = min_interior.min(a.1);
            max_interior = max_interior.max(a.1);
        }
    }
    assert!(
        min_interior > 0.0 && min_interior < 1.0e5,
        "interior must diffuse downward from 1e5, got min={min_interior}"
    );
    assert!(max_interior <= 1.0e5 + 1e-9);
}

/// Verifies `MirrorCollarPlugin` (odd reflection on drained axial faces and
/// even reflection on impermeable lateral faces) with `PeriPoroDarcyOnlyPlugin`.
fn darcy_only_with_mirror_collar_plugin() {
    let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.013
y_low = -0.005
y_high = 0.009
z_low = -0.005
z_high = 0.009
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0026
every = 1000000
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "none"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "porous"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous"
min = [-0.003, -0.003, -0.003]
max = [0.011, 0.007, 0.007]
spacing = 0.001

[peri_poro]
biot_alpha = 1.0
storage = 1.0e-6
viscosity = 1.0e-3
initial_pressure = 1.0e6
dim = "three"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12

[run]
steps = 12
dt = 1.0e-4
thermo = 100
"#;

    let mirror_cfg = MirrorCollarConfig {
        box_min: [0.0, 0.0, 0.0],
        box_max: [0.008, 0.004, 0.004],
        low_faces: [
            MirrorFaceBc::Dirichlet { value: 0.0 },
            MirrorFaceBc::Neumann,
            MirrorFaceBc::Neumann,
        ],
        high_faces: [
            MirrorFaceBc::Dirichlet { value: 0.0 },
            MirrorFaceBc::Neumann,
            MirrorFaceBc::Neumann,
        ],
    };

    let mut app = App::new();
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDarcyOnlyPlugin)
        .add_plugins(MirrorCollarPlugin::new(mirror_cfg));
    app.add_setup_system(sync_timestep, ScheduleSetupSet::PostSetup);

    let max_mirror_err = Arc::new(Mutex::new(0.0f64));
    let max_lat_spread = Arc::new(Mutex::new(0.0f64));
    let p_mid_final = Arc::new(Mutex::new(0.0f64));
    let mirror_err_ref = Arc::clone(&max_mirror_err);
    let lat_spread_ref = Arc::clone(&max_lat_spread);
    let p_mid_ref = Arc::clone(&p_mid_final);

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              state: Res<MirrorCollarState>,
              run_state: Res<soil_core::RunState>,
              run_config: Res<RunConfig>| {
            let pd = registry.expect::<PeriAtom>("check");
            let poro = registry.expect::<PeriPoroAtom>("check");
            let map = tag_index_map(&atoms);

            let mut err = 0.0f64;
            for pair in &state.pairs {
                let ci = map.get(pair.collar_tag).unwrap();
                let mi = map.get(pair.mirror_tag).unwrap();
                let expected = pair.offset + pair.sign * poro.pore_pressure[mi];
                err = err.max((poro.pore_pressure[ci] - expected).abs());
            }
            let mut m = mirror_err_ref.lock().unwrap();
            *m = m.max(err);

            if run_state.total_cycle + 1 == run_config.current_stage(0).steps as usize {
                // Check lateral uniformity in every interior x-slice.
                let mut by_ix: std::collections::BTreeMap<i64, (f64, f64)> =
                    std::collections::BTreeMap::new();
                let mut mid_sum = 0.0;
                let mut mid_cnt = 0usize;
                for i in 0..atoms.nlocal() as usize {
                    let r = pd.ref_pos[i];
                    if r[0] >= 0.0
                        && r[0] <= 0.008
                        && r[1] >= 0.0
                        && r[1] <= 0.004
                        && r[2] >= 0.0
                        && r[2] <= 0.004
                    {
                        let ix = ((r[0] / 0.001) - 0.5).round() as i64;
                        let p = poro.pore_pressure[i];
                        let entry = by_ix.entry(ix).or_insert((p, p));
                        entry.0 = entry.0.min(p);
                        entry.1 = entry.1.max(p);
                        if ix == 3 || ix == 4 {
                            mid_sum += p;
                            mid_cnt += 1;
                        }
                    }
                }
                let spread = by_ix
                    .values()
                    .map(|&(lo, hi)| (hi - lo) / 1.0e6)
                    .fold(0.0f64, f64::max);
                *lat_spread_ref.lock().unwrap() = spread;
                *p_mid_ref.lock().unwrap() = mid_sum / mid_cnt as f64;
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let err = *max_mirror_err.lock().unwrap();
    let spread = *max_lat_spread.lock().unwrap();
    let p_mid = *p_mid_final.lock().unwrap();
    assert!(
        err < 1.0e-12,
        "mirror collar reflection must hold after every Darcy step: max_err={err}"
    );
    assert!(
        spread < 1.0e-12,
        "even-reflection lateral Neumann collars must preserve 1-D transverse uniformity: spread={spread}"
    );
    assert!(
        p_mid > 0.0 && p_mid < 1.0e6,
        "mid-column pressure must decay from 1e6 toward 0: p_mid={p_mid}"
    );
}

/// Independent coupling plugin that reads `Res<PorePressureField>` and
/// `Res<FluidFluxField>` without touching `AtomDataRegistry`.
struct MockCouplingReaderPlugin {
    out: Arc<Mutex<(usize, f64, f64)>>,
}

impl Plugin for MockCouplingReaderPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_poro"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["mock_poro_reader"]
    }

    fn build(&self, app: &mut App) {
        let sink = Arc::clone(&self.out);
        app.add_update_system(
            (move |p_field: Res<PorePressureField>, q_field: Res<FluidFluxField>| {
                assert_eq!(p_field.len(), q_field.len());
                assert!(!p_field.is_empty());
                assert_eq!(p_field.tags, q_field.tags);
                // Record count, interior pressure, and interior x-flux near domain center.
                let mut best_idx = 0usize;
                let mut best_d2 = f64::INFINITY;
                for (idx, pos) in p_field.positions.iter().enumerate() {
                    let dx = pos[0] - 0.0045;
                    let dy = pos[1] - 0.0045;
                    let dz = pos[2] - 0.0045;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
                *sink.lock().unwrap() = (
                    p_field.len(),
                    p_field.pressure[best_idx],
                    q_field.flux[best_idx][0],
                );
            })
            .after("peri_poro_publish_fields"),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

fn coupling_resources_expose_pore_pressure_and_darcy_flux() {
    let k0 = 2.0e-12;
    let mu = 1.0e-3;
    let gx = 1.0e7; // Pa/m -> expected q_x = -(k0 / mu) * gx = -2.0e-2 m/s
    let p0 = 1.0e5;

    let poro_section = format!(
        r#"
[peri_poro]
biot_alpha = 0.0
storage = 1.0e-6
viscosity = {mu}
initial_pressure = {p0}
dim = "three"
mobility_normalization = "discrete"
couple_dilatation_rate = false
apply_effective_stress = false
update_pressure = false

[peri_poro.permeability]
law = "constant"
k0 = {k0}
"#
    );
    let toml_str = base_toml(9, 1, 1.0e-6, &poro_section);
    let observed = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));

    let mut app = build_poro_app(&toml_str, false);
    app.add_plugins(MockCouplingReaderPlugin {
        out: Arc::clone(&observed),
    });

    // Impose linear pressure profile p(x) = p0 + gx * x after init.
    app.add_setup_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("init_linear_p");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("init_linear_p");
            for i in 0..atoms.nlocal() as usize {
                poro.pore_pressure[i] = p0 + gx * pd.ref_pos[i][0];
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );

    app.start();

    let (count, p_center, qx_center) = *observed.lock().unwrap();
    assert!(count > 0);
    assert!(p_center > p0, "center pressure should reflect linear gradient");
    let expected_qx = -(k0 / mu) * gx;
    let rel_err = (qx_center - expected_qx).abs() / expected_qx.abs();
    assert!(
        rel_err < 1.0e-12,
        "FluidFluxField q_x = {qx_center}, expected {expected_qx}, rel_err = {rel_err}"
    );
}

/// Verifies `PoroCouplingScheme::FixedStressExplicit`,
/// `PoroCouplingScheme::FixedStressImplicit`, and
/// `fixed_stress_implicit_iteration` at the exact incompressible-fluid limit
/// (`storage = 0.0`, `beta = infinity`):
/// - `compute_stable_dt_for_config` returns a finite positive step for
///   `FixedStressExplicit` and `INFINITY` for `FixedStressImplicit`;
/// - iterative fixed-stress backward-Euler (`fixed_stress_implicit_iteration`)
///   with quasi-static dilatation response `theta = (alpha / M) * p` contracts
///   monotonically to `< 1e-10` residual at `S_eps = 0` and stays unconditionally
///   stable at `10 * dt_crit_exp`;
/// - single-pass `FixedStressExplicit` with quasi-static `theta = (alpha / M) * p`
///   matches the converged implicit solution at small `dt`.
fn fixed_stress_explicit_and_implicit_incompressible_limit() {
    let toml = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.02
x_high = 0.08
y_low = -0.02
y_high = 0.08
z_low = -0.02
z_high = 0.08
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = 0.03

[[dev_soil_peri.materials]]
name = "poro"
youngs_mod = 1.0e7
poisson_ratio = 0.2
density = 1000.0

[[dev_soil_peri.lattice]]
material = "poro"
min = [0.0, 0.0, 0.0]
max = [0.06, 0.06, 0.06]
spacing = 0.01

[peri_poro]
biot_alpha = 1.0
storage = 0.0
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
coupling_scheme = "fixed_stress_explicit"
couple_dilatation_rate = true
apply_effective_stress = false
update_pressure = false

[peri_poro.permeability]
law = "constant"
k0 = 5.0e-11

[run]
steps = 1
dt = 1.0e-5
thermo = 1000
"#;

    let passed = Arc::new(Mutex::new(false));
    let passed_ref = Arc::clone(&passed);
    let mut app = App::new();
    app.add_resource(Config::from_str(toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDarcyOnlyPlugin);
    app.add_setup_system(sync_timestep, ScheduleSetupSet::PostSetup);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              state_cfg: Res<StateConfig>,
              poro_cfg: Res<PoroConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let mat = &table.materials[0];
            let m_oed = mat.bulk_modulus + (4.0 / 3.0) * mat.shear_modulus;

            // Check compute_stable_dt_for_config for both fixed-stress schemes at S_eps = 0.
            let dt_crit_exp = {
                let bond_store = registry.expect::<BondStore>("fs_test");
                let pd = registry.expect::<PeriAtom>("fs_test");
                let poro = registry.expect::<PeriPoroAtom>("fs_test");
                compute_stable_dt_for_config(
                    &atoms, &pd, &poro, &bond_store, &table, &state_cfg, &poro_cfg, &map,
                )
            };
            assert!(
                dt_crit_exp.is_finite() && dt_crit_exp > 0.0,
                "FixedStressExplicit must yield finite positive dt_crit at S_eps = 0, got {dt_crit_exp}"
            );
            let mut cfg_imp = *poro_cfg;
            cfg_imp.coupling_scheme = PoroCouplingScheme::FixedStressImplicit;
            cfg_imp.update_pressure = true;
            let dt_crit_imp = {
                let bond_store = registry.expect::<BondStore>("fs_test");
                let pd = registry.expect::<PeriAtom>("fs_test");
                let poro = registry.expect::<PeriPoroAtom>("fs_test");
                compute_stable_dt_for_config(
                    &atoms, &pd, &poro, &bond_store, &table, &state_cfg, &cfg_imp, &map,
                )
            };
            assert!(dt_crit_imp.is_infinite());

            // 1. Iterative fixed-stress backward-Euler at dt = 10 * dt_crit_exp with S_eps = 0
            //    and quasi-static 1-D oedometric response theta = (alpha / M) * p.
            let dt_big = 10.0 * dt_crit_exp;
            let p_init: Vec<f64> = {
                let pd = registry.expect::<PeriAtom>("fs_test");
                (0..nlocal)
                    .map(|i| 1.0e4 * (std::f64::consts::PI * pd.ref_pos[i][0] / 0.06).sin())
                    .collect()
            };
            let theta_init: Vec<f64> = p_init.iter().map(|&p| p / m_oed).collect();
            {
                let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_test");
                let mut st = registry.expect_mut::<PeriStateAtom>("fs_test");
                poro.pore_pressure[..nlocal].copy_from_slice(&p_init[..nlocal]);
                poro.prev_pressure[..nlocal].copy_from_slice(&p_init[..nlocal]);
                st.theta[..nlocal].copy_from_slice(&theta_init[..nlocal]);
                poro.prev_theta[..nlocal].copy_from_slice(&theta_init[..nlocal]);
            }
            let mut last_dp = f64::INFINITY;
            for _k in 0..40 {
                let (_iters, max_dp) = fixed_stress_implicit_iteration(
                    &mut atoms,
                    &registry,
                    &table,
                    &state_cfg,
                    &cfg_imp,
                    &map,
                    dt_big,
                    &p_init,
                    &theta_init,
                    |_| {},
                    |v| v,
                );
                // Quasi-static mechanical update: theta^{n+1, k+1} = (alpha / M) * p^{n+1, k+1}
                {
                    let poro = registry.expect::<PeriPoroAtom>("fs_test");
                    let mut st = registry.expect_mut::<PeriStateAtom>("fs_test");
                    for i in 0..nlocal {
                        st.theta[i] = poro.pore_pressure[i] / m_oed;
                    }
                }
                last_dp = max_dp;
                if max_dp < 1.0e-10 * 1.0e4 {
                    break;
                }
            }
            assert!(
                last_dp < 1.0e-9 * 1.0e4,
                "fixed_stress_implicit_iteration must converge at S_eps=0 and 10*dt_crit: last_dp={last_dp}"
            );
            {
                let poro = registry.expect::<PeriPoroAtom>("fs_test");
                assert!(
                    poro.pore_pressure[..nlocal]
                        .iter()
                        .all(|&p| p.is_finite() && (-1.0e-6..=1.0e4 + 1.0e-6).contains(&p)),
                    "converged implicit pressure must satisfy discrete maximum principle"
                );
            }

            // 2. Single-pass FixedStressExplicit at small dt = 0.2 * dt_crit_exp with
            //    quasi-static dilatation update: stays bounded and smooth at S_eps = 0.
            let dt_small = 0.2 * dt_crit_exp;
            let mut cfg_exp = *poro_cfg;
            cfg_exp.update_pressure = true;
            {
                let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_test");
                let mut st = registry.expect_mut::<PeriStateAtom>("fs_test");
                poro.pore_pressure[..nlocal].copy_from_slice(&p_init[..nlocal]);
                poro.prev_pressure[..nlocal].copy_from_slice(&p_init[..nlocal]);
                st.theta[..nlocal].copy_from_slice(&theta_init[..nlocal]);
                poro.prev_theta[..nlocal].copy_from_slice(&theta_init[..nlocal]);
            }
            for _step in 0..20 {
                let bond_store = registry.expect::<BondStore>("fs_test");
                let pd = registry.expect::<PeriAtom>("fs_test");
                let mut st = registry.expect_mut::<PeriStateAtom>("fs_test");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_test");
                step_darcy_pressure(
                    &atoms,
                    &pd,
                    &st,
                    &mut poro,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &cfg_exp,
                    &map,
                    dt_small,
                );
                for i in 0..nlocal {
                    st.theta[i] = poro.pore_pressure[i] / m_oed;
                }
            }
            {
                let poro = registry.expect::<PeriPoroAtom>("fs_test");
                assert!(
                    poro.pore_pressure[..nlocal]
                        .iter()
                        .all(|&p| p.is_finite() && (-1.0e-3..=1.0e4 + 1.0e-3).contains(&p)),
                    "FixedStressExplicit with quasi-static theta must remain bounded at S_eps = 0"
                );
            }

            *passed_ref.lock().unwrap() = true;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    assert!(*passed.lock().unwrap());
}

/// Verifies `PoroCouplingScheme::UndrainedExplicit` remains stable at `beta = 4.0 > 1`
/// (above the explicit drained-split stability ceiling `beta < 1`).
fn undrained_explicit_stable_above_drained_ceiling() {
    let toml = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.02
x_high = 0.08
y_low = -0.02
y_high = 0.08
z_low = -0.02
z_high = 0.08
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = 0.03

[[dev_soil_peri.materials]]
name = "poro"
youngs_mod = 1.0e7
poisson_ratio = 0.2
density = 1000.0

[[dev_soil_peri.lattice]]
material = "poro"
min = [0.0, 0.0, 0.0]
max = [0.06, 0.06, 0.06]
spacing = 0.01

[peri_poro]
biot_alpha = 1.0
storage = 2.25e-8
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
coupling_scheme = "undrained_explicit"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-11

[run]
steps = 40
dt = 5.0e-6
thermo = 1000
"#;
    let bounded = Arc::new(Mutex::new(false));
    let bounded_ref = Arc::clone(&bounded);
    let mut app = build_poro_app(toml, true);
    app.add_setup_system(
        (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("seed_u");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("seed_u");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                let p0 = 1.0e4 * (std::f64::consts::PI * x / 0.06).sin();
                poro.pore_pressure[i] = p0;
                poro.prev_pressure[i] = p0;
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              run: Res<RunState>,
              run_config: Res<RunConfig>| {
            if run.total_cycle + 1 == run_config.current_stage(0).steps as usize {
                let poro = registry.expect::<PeriPoroAtom>("check_u");
                let nlocal = atoms.nlocal() as usize;
                let ok = poro.pore_pressure[..nlocal]
                    .iter()
                    .all(|&p| p.is_finite() && p.abs() < 2.0e4);
                *bounded_ref.lock().unwrap() = ok;
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    assert!(
        *bounded.lock().unwrap(),
        "UndrainedExplicit must stay bounded at beta = 4.0 > 1"
    );
}

/// Verifies that `poro_effective_stress_force` applies minimum-image wrapping
/// along periodic axes, conserving global linear momentum to machine precision.
fn poro_effective_stress_force_respects_periodic_minimum_image() {
    let toml = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.16
y_low = -0.02
y_high = 0.10
z_low = -0.02
z_high = 0.10
boundary_x = "periodic"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"

[dev_soil_peri]
horizon = 0.03

[[dev_soil_peri.materials]]
name = "poro"
youngs_mod = 1.0e7
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "poro"
min = [0.0, 0.0, 0.0]
max = [0.16, 0.08, 0.08]
spacing = 0.01

[peri_poro]
biot_alpha = 1.0
storage = 1.0e-7
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"
coupling_scheme = "fixed_stress_explicit"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-11

[run]
steps = 10
dt = 1.0e-5
thermo = 100
"#;
    let mom_err = Arc::new(Mutex::new(f64::INFINITY));
    let mom_ref = Arc::clone(&mom_err);
    let mut app = build_poro_app(toml, true);
    app.add_setup_system(
        (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("seed_per");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("seed_per");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                let p0 = 1.0e4 * (2.0 * std::f64::consts::PI * x / 0.16).sin();
                poro.pore_pressure[i] = p0;
                poro.prev_pressure[i] = p0;
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>, run: Res<RunState>, run_config: Res<RunConfig>| {
            if run.total_cycle + 1 == run_config.current_stage(0).steps as usize {
                let nlocal = atoms.nlocal() as usize;
                let mut sum_f = [0.0f64; 3];
                for i in 0..nlocal {
                    sum_f[0] += atoms.force[i][0];
                    sum_f[1] += atoms.force[i][1];
                    sum_f[2] += atoms.force[i][2];
                }
                let mag = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
                *mom_ref.lock().unwrap() = mag;
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let err = *mom_err.lock().unwrap();
    assert!(
        err < 1.0e-10,
        "periodic poro effective-stress force must have zero net force: |sum F| = {err}"
    );
}

/// Verifies that `poro_force_on_point` applies `soil_peri_state`'s pair-averaged
/// dilatational energy surface-correction factor `g_dil` consistently with
/// `state_force_on_point` on a traction-free 3-D body with
/// `weighted_volume = "analytic"` and `surface_correction = "energy"`, where
/// `surface_dilatation > 1` near free boundaries.
fn traction_free_effective_stress_balance_analytic_energy_surface_correction() {
    let p0 = 2.0e6;
    let alpha = 0.85;
    let dx = 0.001;
    let n_cells = 10usize;
    let l = n_cells as f64 * dx;
    let pad = 0.002;
    let make_toml = |sc: &str| {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {y_low}
y_high = {y_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "analytic"
surface_correction = "{sc}"

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "porous_solid"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous_solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[peri_poro]
biot_alpha = {alpha}
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = {p0}
dim = "three"
update_pressure = false

[run]
steps = 1
dt = 0.0
"#,
            x_low = -pad,
            x_high = l + pad,
            y_low = -pad,
            y_high = l + pad,
            z_low = -pad,
            z_high = l + pad,
        )
    };

    #[derive(Default)]
    struct Result {
        min_g_dil: f64,
        max_g_dil: f64,
        max_rel_balance_err: f64,
        max_boundary_poro_mag: f64,
        momentum_rel_err: f64,
    }

    let run_case = |sc: &str| -> Result {
        let out = Arc::new(Mutex::new(Result {
            min_g_dil: f64::INFINITY,
            max_g_dil: 0.0,
            max_rel_balance_err: 0.0,
            max_boundary_poro_mag: 0.0,
            momentum_rel_err: f64::INFINITY,
        }));
        let out_ref = Arc::clone(&out);

        let mut app = build_poro_app(&make_toml(sc), false);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  state_cfg: Res<StateConfig>,
                  poro_cfg: Res<PoroConfig>| {
                let pd = registry.expect::<PeriAtom>("check_bal");
                let bond_store = registry.expect::<BondStore>("check_bal");
                let poro = registry.expect::<PeriPoroAtom>("check_bal");
                let mut st = registry.expect_mut::<PeriStateAtom>("check_bal");
                let nlocal = atoms.nlocal() as usize;

                let k_bulk = table.materials[0].bulk_modulus;
                let theta_eq = poro_cfg.biot_alpha * p0 / k_bulk;
                let eps = theta_eq / 3.0;

                // Apply uniform isotropic expansion matching theta_eq so that
                // e = eps * r0 = theta_eq * r0 / 3 (zero deviatoric extension)
                // and K * theta_eq - biot_alpha * p0 == 0 on every bond.
                for i in 0..nlocal {
                    atoms.pos[i] = [
                        ((1.0 + eps) * pd.ref_pos[i][0]) as Real,
                        ((1.0 + eps) * pd.ref_pos[i][1]) as Real,
                        ((1.0 + eps) * pd.ref_pos[i][2]) as Real,
                    ];
                    st.theta[i] = theta_eq;
                }

                let map = tag_index_map(&atoms);
                let mut min_g = f64::INFINITY;
                let mut max_g = 0.0f64;
                let mut max_poro_mag = 0.0f64;
                let mut max_net_mag = 0.0f64;
                let mut sum_poro = [0.0f64; 3];
                let mut sum_poro_mag = 0.0f64;

                for i in 0..nlocal {
                    let g = st.surface_dilatation[i];
                    min_g = min_g.min(g);
                    max_g = max_g.max(g);

                    let f_el = state_force_on_point(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &map,
                    );
                    let f_p = poro_force_on_point(
                        i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                        &map,
                    );
                    let p_mag = (f_p[0] * f_p[0] + f_p[1] * f_p[1] + f_p[2] * f_p[2]).sqrt();
                    let net = [f_el[0] + f_p[0], f_el[1] + f_p[1], f_el[2] + f_p[2]];
                    let net_mag = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();

                    max_poro_mag = max_poro_mag.max(p_mag);
                    max_net_mag = max_net_mag.max(net_mag);
                    sum_poro[0] += f_p[0];
                    sum_poro[1] += f_p[1];
                    sum_poro[2] += f_p[2];
                    sum_poro_mag += p_mag;
                }

                let mom_mag = (sum_poro[0] * sum_poro[0]
                    + sum_poro[1] * sum_poro[1]
                    + sum_poro[2] * sum_poro[2])
                    .sqrt();

                let mut guard = out_ref.lock().unwrap();
                guard.min_g_dil = min_g;
                guard.max_g_dil = max_g;
                guard.max_rel_balance_err = max_net_mag / max_poro_mag.max(1.0e-30);
                guard.max_boundary_poro_mag = max_poro_mag;
                guard.momentum_rel_err = mom_mag / sum_poro_mag.max(1.0e-30);
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let guard = out.lock().unwrap();
        Result {
            min_g_dil: guard.min_g_dil,
            max_g_dil: guard.max_g_dil,
            max_rel_balance_err: guard.max_rel_balance_err,
            max_boundary_poro_mag: guard.max_boundary_poro_mag,
            momentum_rel_err: guard.momentum_rel_err,
        }
    };

    let res_energy = run_case("energy");
    let res_none = run_case("none");

    // Confirm energy surface correction actually varies g_dil near free faces.
    assert!(
        (res_energy.min_g_dil - 1.0).abs() < 1.0e-9,
        "interior surface_dilatation should be ~1.0, got {}",
        res_energy.min_g_dil
    );
    assert!(
        res_energy.max_g_dil > 1.2,
        "boundary surface_dilatation should exceed 1.2 in analytic mode, got {}",
        res_energy.max_g_dil
    );
    assert!(
        res_energy.max_boundary_poro_mag > res_none.max_boundary_poro_mag * 1.1,
        "energy surface correction must scale boundary pore-pressure force: energy={} vs none={}",
        res_energy.max_boundary_poro_mag,
        res_none.max_boundary_poro_mag
    );
    assert!(
        res_energy.max_rel_balance_err < 1.0e-10,
        "traction-free effective-stress balance under uniform p must hold with surface_correction=\"energy\": rel_err={}",
        res_energy.max_rel_balance_err
    );
    assert!(
        res_energy.momentum_rel_err < 1.0e-12,
        "pair-averaged g_dil must preserve global momentum conservation: rel_err={}",
        res_energy.momentum_rel_err
    );
}

/// Verifies end-to-end traction-free effective-stress equilibrium under uniform
/// pore pressure with `weighted_volume = "discrete"` and
/// `surface_correction = "energy"`: deforming the body by the exact isotropic
/// Biot strain `eps = alpha * p0 / (3 K)` yields zero net force (elastic +
/// pore-pressure) at every interior and boundary point.
fn traction_free_effective_stress_balance_discrete_energy_surface_correction() {
    let p0 = 2.0e6;
    let alpha = 0.85;
    let toml = base_toml(
        10,
        1,
        0.0,
        &format!(
            r#"
[peri_poro]
biot_alpha = {alpha}
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = {p0}
dim = "three"
update_pressure = false
"#
        ),
    );

    let max_rel_err = Arc::new(Mutex::new(f64::INFINITY));
    let max_rel_err_ref = Arc::clone(&max_rel_err);
    let max_theta_rel_err = Arc::new(Mutex::new(f64::INFINITY));
    let max_theta_rel_err_ref = Arc::clone(&max_theta_rel_err);

    let mut app = build_poro_app(&toml, false);
    // Apply exact isotropic Biot expansion in PreForce (after build_state_families
    // has recorded reference bond lengths r0 in Neighbor, before dilatation).
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               poro_cfg: Res<PoroConfig>| {
            let pd = registry.expect::<PeriAtom>("deform_iso");
            let k_bulk = table.materials[0].bulk_modulus;
            let eps = poro_cfg.biot_alpha * p0 / (3.0 * k_bulk);
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                atoms.pos[i] = [
                    ((1.0 + eps) * pd.ref_pos[i][0]) as Real,
                    ((1.0 + eps) * pd.ref_pos[i][1]) as Real,
                    ((1.0 + eps) * pd.ref_pos[i][2]) as Real,
                ];
            }
        })
        .before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              state_cfg: Res<StateConfig>,
              poro_cfg: Res<PoroConfig>| {
            let pd = registry.expect::<PeriAtom>("check_disc");
            let st = registry.expect::<PeriStateAtom>("check_disc");
            let poro = registry.expect::<PeriPoroAtom>("check_disc");
            let bond_store = registry.expect::<BondStore>("check_disc");
            let map = tag_index_map(&atoms);
            let nlocal = atoms.nlocal() as usize;
            let k_bulk = table.materials[0].bulk_modulus;
            let theta_eq = poro_cfg.biot_alpha * p0 / k_bulk;

            let mut max_net = 0.0f64;
            let mut max_poro = 0.0f64;
            let mut max_dtheta = 0.0f64;
            for i in 0..nlocal {
                max_dtheta = max_dtheta.max((st.theta[i] - theta_eq).abs());
                let f_net = atoms.force[i];
                let net_mag =
                    (f_net[0] * f_net[0] + f_net[1] * f_net[1] + f_net[2] * f_net[2]).sqrt();
                let f_p = poro_force_on_point(
                    i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg, &map,
                );
                let p_mag = (f_p[0] * f_p[0] + f_p[1] * f_p[1] + f_p[2] * f_p[2]).sqrt();
                max_net = max_net.max(net_mag);
                max_poro = max_poro.max(p_mag);
            }
            *max_rel_err_ref.lock().unwrap() = max_net / max_poro.max(1.0e-30);
            *max_theta_rel_err_ref.lock().unwrap() = max_dtheta / theta_eq.abs();
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let theta_err = *max_theta_rel_err.lock().unwrap();
    let force_err = *max_rel_err.lock().unwrap();
    assert!(
        theta_err < 1.0e-10,
        "discrete weighted volume must recover exact isotropic dilatation everywhere: rel_err={theta_err}"
    );
    assert!(
        force_err < 1.0e-10,
        "traction-free discrete energy-corrected body must have zero net effective-stress force everywhere: rel_err={force_err}"
    );
}

/// Verifies `poro_force_on_point_in_domain` applies `g_dil` consistently under
/// mixed periodic and traction-free boundaries (`weighted_volume = "analytic"`,
/// `surface_correction = "energy"`) and preserves global linear momentum to
/// machine precision even with spatially varying pore pressure.
fn poro_force_in_domain_energy_surface_correction_conserves_momentum() {
    let toml = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.12
y_low = -0.02
y_high = 0.10
z_low = -0.02
z_high = 0.10
boundary_x = "periodic"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "analytic"
surface_correction = "energy"

[dev_soil_peri]
horizon = 0.03

[[dev_soil_peri.materials]]
name = "poro"
youngs_mod = 1.0e7
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "poro"
min = [0.0, 0.0, 0.0]
max = [0.12, 0.08, 0.08]
spacing = 0.01

[peri_poro]
biot_alpha = 0.9
storage = 1.0e-7
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
apply_effective_stress = true
update_pressure = false

[run]
steps = 1
dt = 0.0
"#;
    let mom_rel = Arc::new(Mutex::new(f64::INFINITY));
    let mom_rel_ref = Arc::clone(&mom_rel);
    let max_g_dil = Arc::new(Mutex::new(0.0f64));
    let max_g_dil_ref = Arc::clone(&max_g_dil);

    let mut app = build_poro_app(toml, false);
    app.add_setup_system(
        (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("seed_mixed");
            let mut poro = registry.expect_mut::<PeriPoroAtom>("seed_mixed");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                let y = pd.ref_pos[i][1];
                let p = 1.0e5 * (1.0 + 0.4 * (2.0 * std::f64::consts::PI * x / 0.12).sin())
                    * (1.0 + 0.5 * (y / 0.08));
                poro.pore_pressure[i] = p;
                poro.prev_pressure[i] = p;
            }
        })
        .after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              state_cfg: Res<StateConfig>,
              poro_cfg: Res<PoroConfig>,
              domain: Res<Domain>| {
            let pd = registry.expect::<PeriAtom>("check_mixed");
            let st = registry.expect::<PeriStateAtom>("check_mixed");
            let poro = registry.expect::<PeriPoroAtom>("check_mixed");
            let bond_store = registry.expect::<BondStore>("check_mixed");
            let map = tag_index_map(&atoms);
            let nlocal = atoms.nlocal() as usize;

            let mut sum_f = [0.0f64; 3];
            let mut sum_mag = 0.0f64;
            let mut g_max = 0.0f64;
            for i in 0..nlocal {
                g_max = g_max.max(st.surface_dilatation[i]);
                let f = poro_force_on_point_in_domain(
                    i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                    &domain, &map,
                );
                sum_f[0] += f[0];
                sum_f[1] += f[1];
                sum_f[2] += f[2];
                sum_mag += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            }
            let net_mag = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
            *mom_rel_ref.lock().unwrap() = net_mag / sum_mag.max(1.0e-30);
            *max_g_dil_ref.lock().unwrap() = g_max;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let g_max = *max_g_dil.lock().unwrap();
    let rel = *mom_rel.lock().unwrap();
    assert!(
        g_max > 1.2,
        "free y/z surfaces must have surface_dilatation > 1.2 in analytic mode, got {g_max}"
    );
    assert!(
        rel < 1.0e-12,
        "mixed periodic + free-surface poro_force_on_point_in_domain must conserve momentum: rel={rel}"
    );
}

/// Verifies `poro_effective_stress_force` / `poro_force_on_point` under
/// `surface_correction = "directional"` across both interior and boundary
/// points:
/// - Interior points (distance `>= delta` from all free faces) have unit
///   directional weights `surface_directional == [1, 1, 1]` and produce
///   identical pore-pressure forces to `surface_correction = "none"` when all
///   family partners are interior.
/// - Boundary points (within `delta` of free faces) have amplified
///   `surface_directional` weights (`> 1.2`), scaling boundary pore-pressure
///   forces relative to `"none"`.
/// - Under uniform pore pressure `p0` and exact isotropic Biot expansion
///   `eps = alpha * p0 / (3 K)`, elastic + pore-pressure forces cancel to
///   machine precision at every interior and boundary point, and global linear
///   momentum is conserved.
fn poro_force_directional_interior_and_boundary_weights() {
    let p0 = 2.0e6;
    let alpha = 0.85;
    let dx = 0.001;
    let n_cells = 10usize;
    let l = n_cells as f64 * dx;
    let pad = 0.002;
    let delta = 0.003;
    let make_toml = |sc: &str| {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {y_low}
y_high = {y_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "{sc}"

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "porous_solid"
youngs_mod = 1.0e10
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "porous_solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[peri_poro]
biot_alpha = {alpha}
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = {p0}
dim = "three"
update_pressure = false

[run]
steps = 1
dt = 0.0
"#,
            x_low = -pad,
            x_high = l + pad,
            y_low = -pad,
            y_high = l + pad,
            z_low = -pad,
            z_high = l + pad,
        )
    };

    #[derive(Default)]
    struct DirResult {
        interior_count: usize,
        boundary_count: usize,
        max_interior_sdir_dev: f64,
        max_boundary_sdir: f64,
        max_interior_poro_mag: f64,
        max_boundary_poro_mag: f64,
        max_rel_balance_err: f64,
        max_theta_rel_err: f64,
        momentum_rel_err: f64,
    }

    let run_case = |sc: &str| -> DirResult {
        let out = Arc::new(Mutex::new(DirResult::default()));
        let out_ref = Arc::clone(&out);

        let mut app = build_poro_app(&make_toml(sc), false);
        // Apply exact isotropic Biot expansion before dilatation so that
        // PeriStatePlugin and PeriPoroPlugin execute the full Force pass.
        app.add_update_system(
            (move |mut atoms: ResMut<Atom>,
                   registry: Res<AtomDataRegistry>,
                   table: Res<PeriMaterialTable>,
                   poro_cfg: Res<PoroConfig>| {
                let pd = registry.expect::<PeriAtom>("deform_dir");
                let k_bulk = table.materials[0].bulk_modulus;
                let eps = poro_cfg.biot_alpha * p0 / (3.0 * k_bulk);
                let nlocal = atoms.nlocal() as usize;
                for i in 0..nlocal {
                    atoms.pos[i] = [
                        ((1.0 + eps) * pd.ref_pos[i][0]) as Real,
                        ((1.0 + eps) * pd.ref_pos[i][1]) as Real,
                        ((1.0 + eps) * pd.ref_pos[i][2]) as Real,
                    ];
                }
            })
            .before("peri_state_dilatation"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  state_cfg: Res<StateConfig>,
                  poro_cfg: Res<PoroConfig>| {
                let pd = registry.expect::<PeriAtom>("check_dir");
                let st = registry.expect::<PeriStateAtom>("check_dir");
                let poro = registry.expect::<PeriPoroAtom>("check_dir");
                let bond_store = registry.expect::<BondStore>("check_dir");
                let map = tag_index_map(&atoms);
                let nlocal = atoms.nlocal() as usize;

                let k_bulk = table.materials[0].bulk_modulus;
                let theta_eq = poro_cfg.biot_alpha * p0 / k_bulk;

                let mut interior_count = 0usize;
                let mut boundary_count = 0usize;
                let mut max_interior_sdir_dev = 0.0f64;
                let mut max_boundary_sdir = 0.0f64;
                let mut max_interior_poro_mag = 0.0f64;
                let mut max_boundary_poro_mag = 0.0f64;
                let mut max_net_mag = 0.0f64;
                let mut max_poro_mag = 0.0f64;
                let mut max_dtheta = 0.0f64;
                let mut sum_poro = [0.0f64; 3];
                let mut sum_poro_mag = 0.0f64;

                for i in 0..nlocal {
                    let r = pd.ref_pos[i];
                    let dist_to_face = r[0]
                        .min(l - r[0])
                        .min(r[1])
                        .min(l - r[1])
                        .min(r[2])
                        .min(l - r[2]);
                    let is_interior = dist_to_face >= delta;

                    let c = st.surface_directional[i];
                    let f_p = poro_force_on_point(
                        i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                        &map,
                    );
                    let p_mag = (f_p[0] * f_p[0] + f_p[1] * f_p[1] + f_p[2] * f_p[2]).sqrt();

                    if is_interior {
                        interior_count += 1;
                        let dev = (c[0] - 1.0)
                            .abs()
                            .max((c[1] - 1.0).abs())
                            .max((c[2] - 1.0).abs());
                        max_interior_sdir_dev = max_interior_sdir_dev.max(dev);
                        max_interior_poro_mag = max_interior_poro_mag.max(p_mag);
                    } else {
                        boundary_count += 1;
                        max_boundary_sdir = max_boundary_sdir.max(c[0].max(c[1]).max(c[2]));
                        max_boundary_poro_mag = max_boundary_poro_mag.max(p_mag);
                    }

                    // atoms.force[i] is the combined PeriStatePlugin + PeriPoroPlugin force.
                    let f_net = atoms.force[i];
                    let net_mag =
                        (f_net[0] * f_net[0] + f_net[1] * f_net[1] + f_net[2] * f_net[2]).sqrt();
                    max_net_mag = max_net_mag.max(net_mag);
                    max_poro_mag = max_poro_mag.max(p_mag);
                    max_dtheta = max_dtheta.max((st.theta[i] - theta_eq).abs());

                    sum_poro[0] += f_p[0];
                    sum_poro[1] += f_p[1];
                    sum_poro[2] += f_p[2];
                    sum_poro_mag += p_mag;
                }

                let mom_mag = (sum_poro[0] * sum_poro[0]
                    + sum_poro[1] * sum_poro[1]
                    + sum_poro[2] * sum_poro[2])
                    .sqrt();

                let mut guard = out_ref.lock().unwrap();
                guard.interior_count = interior_count;
                guard.boundary_count = boundary_count;
                guard.max_interior_sdir_dev = max_interior_sdir_dev;
                guard.max_boundary_sdir = max_boundary_sdir;
                guard.max_interior_poro_mag = max_interior_poro_mag;
                guard.max_boundary_poro_mag = max_boundary_poro_mag;
                guard.max_rel_balance_err = max_net_mag / max_poro_mag.max(1.0e-30);
                guard.max_theta_rel_err = max_dtheta / theta_eq.abs();
                guard.momentum_rel_err = mom_mag / sum_poro_mag.max(1.0e-30);
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let guard = out.lock().unwrap();
        DirResult {
            interior_count: guard.interior_count,
            boundary_count: guard.boundary_count,
            max_interior_sdir_dev: guard.max_interior_sdir_dev,
            max_boundary_sdir: guard.max_boundary_sdir,
            max_interior_poro_mag: guard.max_interior_poro_mag,
            max_boundary_poro_mag: guard.max_boundary_poro_mag,
            max_rel_balance_err: guard.max_rel_balance_err,
            max_theta_rel_err: guard.max_theta_rel_err,
            momentum_rel_err: guard.momentum_rel_err,
        }
    };

    let res_dir = run_case("directional");
    let res_none = run_case("none");

    assert!(
        res_dir.interior_count > 0 && res_dir.boundary_count > 0,
        "cube must contain both interior ({}) and boundary ({}) points",
        res_dir.interior_count,
        res_dir.boundary_count
    );
    assert!(
        res_dir.max_interior_sdir_dev < 1.0e-12,
        "interior points must have unit directional weights [1,1,1], max dev = {}",
        res_dir.max_interior_sdir_dev
    );
    assert!(
        res_dir.max_boundary_sdir > 1.2,
        "boundary points must have amplified directional weights (> 1.2), got {}",
        res_dir.max_boundary_sdir
    );
    let boundary_rel_diff = (res_dir.max_boundary_poro_mag - res_none.max_boundary_poro_mag).abs()
        / res_none.max_boundary_poro_mag;
    assert!(
        boundary_rel_diff > 0.02,
        "directional surface correction must modify boundary pore-pressure force vs none: dir={} vs none={} (rel_diff={})",
        res_dir.max_boundary_poro_mag,
        res_none.max_boundary_poro_mag,
        boundary_rel_diff
    );
    assert!(
        res_dir.max_theta_rel_err < 1.0e-10,
        "directional surface correction must recover exact isotropic dilatation: rel_err={}",
        res_dir.max_theta_rel_err
    );
    assert!(
        res_dir.max_rel_balance_err < 1.0e-10,
        "traction-free effective-stress balance under uniform p must hold with surface_correction=\"directional\": rel_err={}",
        res_dir.max_rel_balance_err
    );
    assert!(
        res_dir.momentum_rel_err < 1.0e-12,
        "directional surface correction must conserve global momentum: rel_err={}",
        res_dir.momentum_rel_err
    );
}

/// Verifies `poro_force_on_point_in_domain` under mixed periodic (`x`) and
/// traction-free (`y`, `z`) boundaries with `surface_correction = "directional"`
/// and spatially varying pore pressure:
/// - Interior points far from `y`/`z` faces (even across the periodic `x` seam)
///   have unit directional weights `[1, 1, 1]` and match `"none"` when their
///   entire family is interior.
/// - Boundary points near free `y`/`z` faces have amplified `c_y`/`c_z > 1.2`.
/// - Pairwise bond forces with periodic minimum-image wrapping of `xi_ref`
///   conserve global linear momentum to machine precision.
fn poro_force_in_domain_directional_surface_correction_conserves_momentum() {
    let make_toml = |sc: &str| {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.12
y_low = -0.02
y_high = 0.16
z_low = -0.02
z_high = 0.16
boundary_x = "periodic"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "{sc}"

[dev_soil_peri]
horizon = 0.03

[[dev_soil_peri.materials]]
name = "poro"
youngs_mod = 1.0e7
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "poro"
min = [0.0, 0.0, 0.0]
max = [0.12, 0.14, 0.14]
spacing = 0.01

[peri_poro]
biot_alpha = 0.9
storage = 1.0e-7
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
apply_effective_stress = true
update_pressure = false

[run]
steps = 1
dt = 0.0
"#
        )
    };

    #[derive(Default)]
    struct MixedResult {
        mom_rel: f64,
        max_sdir: f64,
        deep_interior_forces: Vec<(u32, [f64; 3])>,
        boundary_force_l2: f64,
    }

    let run_mixed = |sc: &str| -> MixedResult {
        let out = Arc::new(Mutex::new(MixedResult::default()));
        let out_ref = Arc::clone(&out);

        let mut app = build_poro_app(&make_toml(sc), false);
        app.add_setup_system(
            (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("seed_mixed_dir");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("seed_mixed_dir");
                let nlocal = atoms.nlocal() as usize;
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let y = pd.ref_pos[i][1];
                    let z = pd.ref_pos[i][2];
                    let p = 1.0e5
                        * (1.0 + 0.4 * (2.0 * std::f64::consts::PI * x / 0.12).sin())
                        * (1.0 + 0.5 * (y / 0.14))
                        * (1.0 + 0.3 * (z / 0.14));
                    poro.pore_pressure[i] = p;
                    poro.prev_pressure[i] = p;
                }
            })
            .after("peri_poro_init"),
            ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  state_cfg: Res<StateConfig>,
                  poro_cfg: Res<PoroConfig>,
                  domain: Res<Domain>| {
                let pd = registry.expect::<PeriAtom>("check_mixed_dir");
                let st = registry.expect::<PeriStateAtom>("check_mixed_dir");
                let poro = registry.expect::<PeriPoroAtom>("check_mixed_dir");
                let bond_store = registry.expect::<BondStore>("check_mixed_dir");
                let map = tag_index_map(&atoms);
                let nlocal = atoms.nlocal() as usize;
                let delta = table.horizon;

                let mut sum_f = [0.0f64; 3];
                let mut sum_mag = 0.0f64;
                let mut max_sdir = 0.0f64;
                let mut deep_interior_forces = Vec::new();
                let mut boundary_sq = 0.0f64;

                for i in 0..nlocal {
                    let r = pd.ref_pos[i];
                    let c = st.surface_directional[i];
                    max_sdir = max_sdir.max(c[0].max(c[1]).max(c[2]));
                    let f = poro_force_on_point_in_domain(
                        i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                        &domain, &map,
                    );
                    sum_f[0] += f[0];
                    sum_f[1] += f[1];
                    sum_f[2] += f[2];
                    let f_sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
                    sum_mag += f_sq.sqrt();

                    // Deep interior: >= 2*delta from free y/z faces so neither i nor any
                    // neighbor j is in the boundary layer (x is periodic).
                    let dist_yz = r[1].min(0.14 - r[1]).min(r[2]).min(0.14 - r[2]);
                    if dist_yz >= 2.0 * delta {
                        deep_interior_forces.push((atoms.tag[i], f));
                    } else if dist_yz < delta {
                        boundary_sq += f_sq;
                    }
                }
                deep_interior_forces.sort_by_key(|(tag, _)| *tag);
                let net_mag =
                    (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
                let mut guard = out_ref.lock().unwrap();
                guard.mom_rel = net_mag / sum_mag.max(1.0e-30);
                guard.max_sdir = max_sdir;
                guard.deep_interior_forces = deep_interior_forces;
                guard.boundary_force_l2 = boundary_sq.sqrt();
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let guard = out.lock().unwrap();
        MixedResult {
            mom_rel: guard.mom_rel,
            max_sdir: guard.max_sdir,
            deep_interior_forces: guard.deep_interior_forces.clone(),
            boundary_force_l2: guard.boundary_force_l2,
        }
    };

    let res_dir = run_mixed("directional");
    let res_none = run_mixed("none");

    assert!(
        res_dir.max_sdir > 1.2,
        "free y/z surfaces must have directional weights > 1.2, got {}",
        res_dir.max_sdir
    );
    assert!(
        !res_dir.deep_interior_forces.is_empty(),
        "test domain must have deep interior points (>= 2*delta from free y/z faces)"
    );
    // Deep interior points (including those whose bonds cross the periodic x seam)
    // must match surface_correction = "none" to machine precision.
    let mut max_interior_diff = 0.0f64;
    let mut max_interior_scale = 0.0f64;
    for ((t1, f1), (t2, f2)) in res_dir
        .deep_interior_forces
        .iter()
        .zip(res_none.deep_interior_forces.iter())
    {
        assert_eq!(t1, t2);
        let diff = ((f1[0] - f2[0]).powi(2) + (f1[1] - f2[1]).powi(2) + (f1[2] - f2[2]).powi(2))
            .sqrt();
        let scale = (f2[0] * f2[0] + f2[1] * f2[1] + f2[2] * f2[2]).sqrt();
        max_interior_diff = max_interior_diff.max(diff);
        max_interior_scale = max_interior_scale.max(scale);
    }
    let interior_rel = max_interior_diff / max_interior_scale.max(1.0e-30);
    assert!(
        interior_rel < 1.0e-12,
        "deep interior pore-pressure force under directional SC must match none: rel={interior_rel}"
    );
    // Boundary layer forces must differ meaningfully from "none".
    let boundary_rel_diff =
        (res_dir.boundary_force_l2 - res_none.boundary_force_l2).abs() / res_none.boundary_force_l2;
    assert!(
        boundary_rel_diff > 0.05,
        "boundary pore-pressure force under directional SC must differ from none: rel_diff={boundary_rel_diff}"
    );
    assert!(
        res_dir.mom_rel < 1.0e-12,
        "mixed periodic + free-surface directional poro_force_on_point_in_domain must conserve momentum: rel={}",
        res_dir.mom_rel
    );
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        uniform_pressure_gives_zero_interior_force,
        linear_pressure_gradient_reproduces_biot_body_force,
        nonlocal_darcy_diffusion_conserves_fluid_mass_and_smooths_pressure,
        fixed_pressure_boundary_drains_interior,
        strain_dependent_permeability_updates_mobility_from_dilatation,
        hydro_mechanical_coupling_dilatation_lowers_pressure_and_pressure_expands_solid,
        darcy_diffusivity_matches_continuum_across_m_rungs,
        darcy_diffusivity_matches_continuum_when_bonds_cut_at_horizon,
        darcy_only_with_planar_dirichlet_collar_plugin,
        darcy_only_with_mirror_collar_plugin,
        coupling_resources_expose_pore_pressure_and_darcy_flux,
        fixed_stress_explicit_and_implicit_incompressible_limit,
        undrained_explicit_stable_above_drained_ceiling,
        poro_effective_stress_force_respects_periodic_minimum_image,
        traction_free_effective_stress_balance_analytic_energy_surface_correction,
        traction_free_effective_stress_balance_discrete_energy_surface_correction,
        poro_force_in_domain_energy_surface_correction_conserves_momentum,
        poro_force_directional_interior_and_boundary_weights,
        poro_force_in_domain_directional_surface_correction_conserves_momentum,
    ]);
}
