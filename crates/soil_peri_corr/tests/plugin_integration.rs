//! Integration tests for `PeriCorrPlugin` and `[peri_corr]` configuration.
//!
//! These tests drive `PeriCorrPlugin` inside a real GRASS `App` with SOIL's
//! domain, neighbour, bond, and Verlet machinery, verifying:
//! 1. `[peri_corr]` TOML configuration parsing (defaults, explicit values, US alias).
//! 2. Finite-strain non-symmetric affine patch test: exact `F` and neo-Hookean
//!    `P(F)` recovery everywhere, zero residual force on all deep-interior points
//!    (both with and without stabilisation), and global linear momentum balance.
//! 3. Rigid-body finite rotation objectivity: zero stress and zero force everywhere.
//! 4. Zero-energy (checkerboard) mode stabilisation: zero correspondence force at
//!    `stabilisation_coeff = 0.0` vs restoring force at `stabilisation_coeff > 0.0`.
//! 5. Multi-step `VelocityVerletPlugin` + `PeriCorrPlugin` integration with linear
//!    momentum conservation.

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_corr::neo_hookean::NeoHookean;
use soil_peri_corr::tensor::{frob, identity, mul_vec, norm, rotation, sub, Mat3, Vec3};
use soil_peri_corr::{
    corr_interior_mask, flat_to_mat3, tag_index_map, CorrConfig, CorrInfluenceFn,
    CundallRelaxConfig, CundallRelaxPlugin, CundallRelaxState, PartialVolumeScheme, PeriCorrAtom,
    PeriCorrPlugin, TractionLayerConfig, TractionLayerPlugin, TractionLayerState,
    DEFAULT_CUNDALL_TOML_SECTION, DEFAULT_INTERIOR_SLACK, DEFAULT_STABILISATION_COEFF,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, DomainPlugin, GroupPlugin,
    InputPlugin, NeighborPlugin, ParticleSimScheduleSet, RunPlugin,
};
use soil_verlet::VelocityVerletPlugin;

fn base_toml(peri_corr_section: &str, steps: usize, dt: f64) -> String {
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.016
y_low = -0.005
y_high = 0.016
z_low = -0.005
z_high = 0.016
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0026
every = 1
sort_every = 0

{peri_corr_section}

[dev_soil_peri]
horizon = 0.002

[[dev_soil_peri.materials]]
name = "elastomer"
youngs_mod = 1.0e9
poisson_ratio = 0.35
density = 1200.0

[[dev_soil_peri.lattice]]
material = "elastomer"
min = [0.0, 0.0, 0.0]
max = [0.011, 0.011, 0.011]
spacing = 0.001

[run]
steps = {steps}
dt = {dt}
thermo = 100
"#
    )
}

fn add_core_plugins(app: &mut App, toml_str: &str) {
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriCorrPlugin);
}

#[derive(Clone, Debug, Default)]
struct PatchSnapshot {
    nlocal: usize,
    n_interior: usize,
    n_deep_interior: usize,
    all_valid: bool,
    max_f_err: f64,
    max_pk1_rel_err: f64,
    max_deep_interior_force: f64,
    max_all_force: f64,
    net_force: Vec3,
    force_scale: f64,
    forces: Vec<Vec3>,
}

#[derive(Clone)]
struct AffineSpec {
    f_exact: Mat3,
    translation: Vec3,
}

#[derive(Clone)]
struct SnapshotSink(Arc<Mutex<Option<PatchSnapshot>>>);

fn apply_affine_deformation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    spec: Res<AffineSpec>,
) {
    let pd = registry.expect::<PeriAtom>("apply_affine_deformation");
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let y = mul_vec(&spec.f_exact, &x0);
        atoms.pos[i][0] = (y[0] + spec.translation[0]) as _;
        atoms.pos[i][1] = (y[1] + spec.translation[1]) as _;
        atoms.pos[i][2] = (y[2] + spec.translation[2]) as _;
    }
}

fn capture_patch_snapshot(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    spec: Res<AffineSpec>,
    sink: Res<SnapshotSink>,
) {
    let pd = registry.expect::<PeriAtom>("capture_patch_snapshot");
    let corr = registry.expect::<PeriCorrAtom>("capture_patch_snapshot");
    let bond_store = registry.expect::<BondStore>("capture_patch_snapshot");
    let nlocal = atoms.nlocal() as usize;
    let map = tag_index_map(&atoms);

    let mask = corr_interior_mask(nlocal, &corr, &bond_store, &map, DEFAULT_INTERIOR_SLACK);
    let interior = mask.interior;
    let deep_interior = mask.deep_interior;

    let mat = &table.materials[0];
    let nh = NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio);
    let p_exact = nh.pk1(&spec.f_exact).expect("det(F) > 0");
    let p_norm = frob(&p_exact);
    // For stress-free states (e.g. rigid rotation), p_norm is floating-point noise
    // around 0; normalize against the material modulus E in that case.
    let stress_scale = if p_norm > 1.0e-9 * mat.youngs_mod {
        p_norm
    } else {
        mat.youngs_mod
    };
    let dx = pd.volume[0].cbrt();
    let force_scale = (stress_scale * dx * dx).max(1.0);

    let mut all_valid = true;
    let mut max_f_err = 0.0f64;
    let mut max_pk1_rel_err = 0.0f64;
    let mut max_deep_interior_force = 0.0f64;
    let mut max_all_force = 0.0f64;
    let mut net_force = [0.0f64; 3];
    let mut forces = Vec::with_capacity(nlocal);

    for (i, &is_deep) in deep_interior.iter().enumerate().take(nlocal) {
        if corr.valid[i] != 1.0 {
            all_valid = false;
        }
        let f_i = flat_to_mat3(&corr.def_grad[i]);
        let p_i = flat_to_mat3(&corr.pk1[i]);
        max_f_err = max_f_err.max(frob(&sub(&f_i, &spec.f_exact)));
        let p_err = frob(&sub(&p_i, &p_exact));
        let p_rel = p_err / stress_scale;
        max_pk1_rel_err = max_pk1_rel_err.max(p_rel);

        let fi = [
            atoms.force[i][0],
            atoms.force[i][1],
            atoms.force[i][2],
        ];
        forces.push(fi);
        let fmag = norm(&fi);
        max_all_force = max_all_force.max(fmag);
        if is_deep {
            max_deep_interior_force = max_deep_interior_force.max(fmag);
        }
        net_force[0] += fi[0];
        net_force[1] += fi[1];
        net_force[2] += fi[2];
    }

    let snap = PatchSnapshot {
        nlocal,
        n_interior: interior.iter().filter(|&&b| b).count(),
        n_deep_interior: deep_interior.iter().filter(|&&b| b).count(),
        all_valid,
        max_f_err,
        max_pk1_rel_err,
        max_deep_interior_force,
        max_all_force,
        net_force,
        force_scale,
        forces,
    };
    *sink.0.lock().unwrap() = Some(snap);
}

fn run_affine_case(peri_corr_section: &str, f_exact: Mat3, translation: Vec3) -> PatchSnapshot {
    let toml_str = base_toml(peri_corr_section, 1, 0.0);
    let sink = SnapshotSink(Arc::new(Mutex::new(None)));

    let mut app = App::new();
    add_core_plugins(&mut app, &toml_str);
    app.add_resource(AffineSpec {
        f_exact,
        translation,
    });
    app.add_resource(sink.clone());
    app.add_update_system(
        apply_affine_deformation.before("peri_corr_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(capture_patch_snapshot, ParticleSimScheduleSet::PostForce);
    app.start();

    let guard = sink.0.lock().unwrap();
    guard.clone().expect("snapshot must be captured")
}

#[test]
fn config_loads_peri_corr_section_and_defaults() {
    // Explicit UK spelling.
    let cfg_uk: CorrConfig = Config::from_str(
        r#"
[peri_corr]
influence = "linear_decay"
partial_volume = "none"
stabilisation_coeff = 0.35
"#,
    )
    .section("peri_corr");
    assert_eq!(cfg_uk.influence, CorrInfluenceFn::LinearDecay);
    assert_eq!(cfg_uk.partial_volume, PartialVolumeScheme::None);
    assert!((cfg_uk.stabilisation_coeff - 0.35).abs() < 1e-15);

    // US spelling alias.
    let cfg_us: CorrConfig = Config::from_str(
        r#"
[peri_corr]
stabilization_coeff = 0.42
"#,
    )
    .section("peri_corr");
    assert_eq!(cfg_us.influence, CorrInfluenceFn::InverseLength);
    assert_eq!(cfg_us.partial_volume, PartialVolumeScheme::Linear);
    assert!((cfg_us.stabilisation_coeff - 0.42).abs() < 1e-15);

    // Omitted section falls back to defaults.
    let cfg_def: CorrConfig = Config::from_str("").section("peri_corr");
    assert_eq!(cfg_def.influence, CorrInfluenceFn::InverseLength);
    assert_eq!(cfg_def.partial_volume, PartialVolumeScheme::Linear);
    assert!((cfg_def.stabilisation_coeff - DEFAULT_STABILISATION_COEFF).abs() < 1e-15);
}

fn affine_patch_test_zero_interior_residual_with_and_without_stabilisation() {
    let f_exact: Mat3 = [
        [1.15, 0.08, -0.04],
        [-0.05, 0.92, 0.06],
        [0.03, -0.07, 1.08],
    ];
    let translation: Vec3 = [0.001, -0.0005, 0.0003];

    let snap_unstab = run_affine_case(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.0
"#,
        f_exact,
        translation,
    );
    let snap_stab = run_affine_case(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.25
"#,
        f_exact,
        translation,
    );

    for (label, snap) in [("g=0.0", &snap_unstab), ("g=0.25", &snap_stab)] {
        assert_eq!(snap.nlocal, 1331, "{label}: expected 11^3 points");
        assert!(
            snap.n_interior >= snap.n_deep_interior && snap.n_deep_interior >= 27,
            "{label}: expected interior >= deep_interior >= 27, got {} / {}",
            snap.n_interior,
            snap.n_deep_interior
        );
        assert!(snap.all_valid, "{label}: every point must be valid");
        assert!(
            snap.max_f_err < 1e-12,
            "{label}: max ||F - F_exact||_F = {:e}",
            snap.max_f_err
        );
        assert!(
            snap.max_pk1_rel_err < 1e-11,
            "{label}: max rel ||P - P_exact||_F = {:e}",
            snap.max_pk1_rel_err
        );

        let rel_interior_residual = snap.max_deep_interior_force / snap.force_scale;
        assert!(
            rel_interior_residual < 1e-12,
            "{label}: deep interior residual force / scale = {:e} (raw={:e}, scale={:e})",
            rel_interior_residual,
            snap.max_deep_interior_force,
            snap.force_scale
        );

        let net_rel = norm(&snap.net_force) / (snap.nlocal as f64 * snap.force_scale);
        assert!(
            net_rel < 1e-12,
            "{label}: global net force / (N * scale) = {:e}",
            net_rel
        );
    }

    // Stabilisation must vanish on an affine deformation, so forces at g=0 and g=0.25 match.
    let mut max_diff = 0.0f64;
    for (fa, fb) in snap_unstab.forces.iter().zip(snap_stab.forces.iter()) {
        let d = [fa[0] - fb[0], fa[1] - fb[1], fa[2] - fb[2]];
        max_diff = max_diff.max(norm(&d));
    }
    assert!(
        max_diff / snap_unstab.force_scale < 1e-12,
        "stabilisation altered affine force by {:e} relative",
        max_diff / snap_unstab.force_scale
    );
}

fn rigid_body_rotation_produces_zero_force_everywhere() {
    let r = rotation(&[1.0, 2.0, -1.5], 0.9);
    let snap = run_affine_case(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.25
"#,
        r,
        [0.002, -0.001, 0.0005],
    );

    assert!(snap.all_valid);
    assert!(
        snap.max_f_err < 1e-12,
        "rotation F error = {:e}",
        snap.max_f_err
    );
    assert!(
        snap.max_pk1_rel_err < 1e-10,
        "rotation PK1 error = {:e}",
        snap.max_pk1_rel_err
    );
    assert!(
        snap.max_all_force < 1e-9,
        "expected zero force everywhere under rigid rotation, got max {:e}",
        snap.max_all_force
    );
}

#[derive(Clone, Debug, Default)]
struct CheckerboardSnapshot {
    n_deep_interior: usize,
    max_f_dev_from_id: f64,
    max_deep_force: f64,
    min_restoring_dot: f64,
}

#[derive(Clone)]
struct CheckerboardSink(Arc<Mutex<Option<CheckerboardSnapshot>>>);

fn apply_checkerboard_perturbation(mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>) {
    let pd = registry.expect::<PeriAtom>("apply_checkerboard_perturbation");
    let nlocal = atoms.nlocal() as usize;
    let dx = pd.volume[0].cbrt();
    let amp: Vec3 = [1.0e-5, -0.6e-5, 0.8e-5];
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let ix = (x0[0] / dx).round() as i64;
        let iy = (x0[1] / dx).round() as i64;
        let iz = (x0[2] / dx).round() as i64;
        let sign = if (ix + iy + iz).rem_euclid(2) == 0 {
            1.0
        } else {
            -1.0
        };
        atoms.pos[i][0] = (x0[0] + sign * amp[0]) as _;
        atoms.pos[i][1] = (x0[1] + sign * amp[1]) as _;
        atoms.pos[i][2] = (x0[2] + sign * amp[2]) as _;
    }
}

fn capture_checkerboard_snapshot(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    sink: Res<CheckerboardSink>,
) {
    let pd = registry.expect::<PeriAtom>("capture_checkerboard_snapshot");
    let corr = registry.expect::<PeriCorrAtom>("capture_checkerboard_snapshot");
    let bond_store = registry.expect::<BondStore>("capture_checkerboard_snapshot");
    let nlocal = atoms.nlocal() as usize;
    let map = tag_index_map(&atoms);

    let deep_interior =
        corr_interior_mask(nlocal, &corr, &bond_store, &map, DEFAULT_INTERIOR_SLACK).deep_interior;

    let id = identity();
    let mut n_deep = 0usize;
    let mut max_f_dev = 0.0f64;
    let mut max_deep_force = 0.0f64;
    let mut min_restoring_dot = f64::INFINITY;

    for (i, &is_deep) in deep_interior.iter().enumerate().take(nlocal) {
        if !is_deep {
            continue;
        }
        n_deep += 1;
        let f_i = flat_to_mat3(&corr.def_grad[i]);
        max_f_dev = max_f_dev.max(frob(&sub(&f_i, &id)));

        let u = [
            atoms.pos[i][0] - pd.ref_pos[i][0],
            atoms.pos[i][1] - pd.ref_pos[i][1],
            atoms.pos[i][2] - pd.ref_pos[i][2],
        ];
        let fi = [
            atoms.force[i][0],
            atoms.force[i][1],
            atoms.force[i][2],
        ];
        max_deep_force = max_deep_force.max(norm(&fi));
        // Restoring means F . u < 0, so -F . u > 0.
        let restoring = -(fi[0] * u[0] + fi[1] * u[1] + fi[2] * u[2]);
        min_restoring_dot = min_restoring_dot.min(restoring);
    }

    *sink.0.lock().unwrap() = Some(CheckerboardSnapshot {
        n_deep_interior: n_deep,
        max_f_dev_from_id: max_f_dev,
        max_deep_force,
        min_restoring_dot,
    });
}

fn run_checkerboard_case(g: f64) -> CheckerboardSnapshot {
    let section = format!(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = {g}
"#
    );
    let toml_str = base_toml(&section, 1, 0.0);
    let sink = CheckerboardSink(Arc::new(Mutex::new(None)));

    let mut app = App::new();
    add_core_plugins(&mut app, &toml_str);
    app.add_resource(sink.clone());
    app.add_update_system(
        apply_checkerboard_perturbation.before("peri_corr_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(capture_checkerboard_snapshot, ParticleSimScheduleSet::PostForce);
    app.start();

    let guard = sink.0.lock().unwrap();
    guard.clone().expect("checkerboard snapshot must be captured")
}

fn stabilisation_suppresses_checkerboard_zero_energy_mode() {
    let snap_zero = run_checkerboard_case(0.0);
    let snap_stab = run_checkerboard_case(0.25);

    assert!(snap_zero.n_deep_interior >= 27);
    assert!(
        snap_zero.max_f_dev_from_id < 1e-12,
        "checkerboard mode must leave F = I on deep interior, got dev {:e}",
        snap_zero.max_f_dev_from_id
    );
    assert!(
        snap_zero.max_deep_force < 1e-12,
        "without stabilisation, checkerboard zero-energy mode should yield zero force, got {:e}",
        snap_zero.max_deep_force
    );

    assert!(
        snap_stab.max_deep_force > 1.0e-3,
        "with stabilisation g=0.25, checkerboard mode must produce significant restoring force, got {:e}",
        snap_stab.max_deep_force
    );
    assert!(
        snap_stab.min_restoring_dot > 0.0,
        "stabilisation force must oppose checkerboard displacement on every deep interior point, min(-F.u) = {:e}",
        snap_stab.min_restoring_dot
    );
}

#[derive(Clone, Debug, Default)]
struct DynamicSnapshot {
    steps_seen: usize,
    all_finite: bool,
    max_disp: f64,
    momentum: Vec3,
    total_mass: f64,
}

#[derive(Clone)]
struct DynamicSink(Arc<Mutex<DynamicSnapshot>>);

#[derive(Default)]
struct Perturbed(bool);

fn set_dt_and_perturb(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    mut perturbed: ResMut<Perturbed>,
) {
    atoms.dt = 1.0e-8;
    if perturbed.0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("set_dt_and_perturb");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    perturbed.0 = true;
    // Small symmetric uniaxial stretch (2%) in x around the centre x = 0.0055.
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        atoms.pos[i][0] = (0.0055 + 1.02 * (x0 - 0.0055)) as _;
    }
}

fn record_dynamic_state(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    sink: Res<DynamicSink>,
) {
    let pd = registry.expect::<PeriAtom>("record_dynamic_state");
    let nlocal = atoms.nlocal() as usize;
    let mut all_finite = true;
    let mut max_disp = 0.0f64;
    let mut momentum = [0.0f64; 3];
    let mut total_mass = 0.0f64;
    for i in 0..nlocal {
        let m = atoms.mass[i];
        total_mass += m;
        for (k, mom_k) in momentum.iter_mut().enumerate() {
            let p = atoms.pos[i][k];
            let v = atoms.vel[i][k];
            let f = atoms.force[i][k];
            if !(p.is_finite() && v.is_finite() && f.is_finite()) {
                all_finite = false;
            }
            *mom_k += m * v;
        }
        let d = [
            atoms.pos[i][0] - pd.ref_pos[i][0],
            atoms.pos[i][1] - pd.ref_pos[i][1],
            atoms.pos[i][2] - pd.ref_pos[i][2],
        ];
        max_disp = max_disp.max(norm(&d));
    }

    let mut guard = sink.0.lock().unwrap();
    guard.steps_seen += 1;
    guard.all_finite = guard.all_finite && all_finite;
    guard.max_disp = max_disp;
    guard.momentum = momentum;
    guard.total_mass = total_mass;
}

fn velocity_verlet_multistep_integration_conserves_momentum() {
    let toml_str = base_toml(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1
"#,
        10,
        1.0e-8,
    );
    let sink = DynamicSink(Arc::new(Mutex::new(DynamicSnapshot {
        all_finite: true,
        ..Default::default()
    })));

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin);
    app.add_resource(Perturbed::default());
    app.add_resource(sink.clone());
    app.add_update_system(
        set_dt_and_perturb.before("peri_corr_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(record_dynamic_state, ParticleSimScheduleSet::PostForce);
    app.start();

    let snap = sink.0.lock().unwrap().clone();
    assert!(snap.steps_seen >= 10, "expected >= 10 steps, got {}", snap.steps_seen);
    assert!(snap.all_finite, "all positions/velocities/forces must remain finite");
    assert!(snap.max_disp > 0.0 && snap.max_disp < 1.0e-3, "unexpected max_disp = {:e}", snap.max_disp);
    let com_vel = norm(&snap.momentum) / snap.total_mass;
    assert!(
        com_vel < 1e-12,
        "center-of-mass velocity must remain zero (momentum conservation), got {:e} m/s",
        com_vel
    );
}

fn custom_constitutive_law_plugs_into_correspondence_kinematics() {
    use soil_peri_corr::{
        compute_kinematics_and_stress_with, flat_to_mat3, tag_index_map, ConstitutiveLaw,
    };
    use soil_peri_corr::tensor::{identity, mul, trace, transpose};

    struct LinearStressLaw {
        scale: f64,
    }

    impl ConstitutiveLaw for LinearStressLaw {
        fn energy(&self, f: &Mat3) -> Option<f64> {
            let mut s = 0.0;
            let id = identity();
            for i in 0..3 {
                for j in 0..3 {
                    let d = f[i][j] - id[i][j];
                    s += d * d;
                }
            }
            Some(0.5 * self.scale * s)
        }

        fn pk1(&self, f: &Mat3) -> Option<Mat3> {
            let id = identity();
            let mut p = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    p[i][j] = self.scale * (f[i][j] - id[i][j]);
                }
            }
            Some(p)
        }
    }

    let section = r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1
"#;
    let toml_str = base_toml(section, 1, 0.0);
    let max_err = Arc::new(Mutex::new(None::<f64>));
    let sink = Arc::clone(&max_err);

    let mut app = App::new();
    add_core_plugins(&mut app, &toml_str);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<CorrConfig>,
              domain: Res<soil_core::Domain>| {
            let pd = registry.expect::<PeriAtom>("custom_law");
            let bonds = registry.expect::<BondStore>("custom_law");
            let mut corr = registry.expect_mut::<PeriCorrAtom>("custom_law");
            let nlocal = atoms.nlocal() as usize;
            let f_target: Mat3 = [[1.10, 0.05, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 0.98]];
            for i in 0..nlocal {
                let x = pd.ref_pos[i];
                atoms.pos[i] = [
                    (f_target[0][0] * x[0] + f_target[0][1] * x[1] + f_target[0][2] * x[2]) as _,
                    (f_target[1][0] * x[0] + f_target[1][1] * x[1] + f_target[1][2] * x[2]) as _,
                    (f_target[2][0] * x[0] + f_target[2][1] * x[1] + f_target[2][2] * x[2]) as _,
                ];
            }
            let map = tag_index_map(&atoms);
            let scale = 2.5e8;
            compute_kinematics_and_stress_with(
                &atoms,
                &pd,
                &mut corr,
                &bonds,
                &table,
                &cfg,
                &domain,
                &map,
                |_| LinearStressLaw { scale },
            );
            let expected = LinearStressLaw { scale }.pk1(&f_target).unwrap();
            let mut err = 0.0f64;
            for i in 0..nlocal {
                if corr.valid[i] > 0.5 {
                    let p_i = flat_to_mat3(&corr.pk1[i]);
                    let mut diff = 0.0;
                    for r in 0..3 {
                        for c in 0..3 {
                            diff += (p_i[r][c] - expected[r][c]).powi(2);
                        }
                    }
                    err = err.max(diff.sqrt() / scale);
                }
            }
            let _ = (mul(&f_target, &transpose(&f_target)), trace(&f_target));
            *sink.lock().unwrap() = Some(err);
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let err = max_err.lock().unwrap().expect("custom law error recorded");
    assert!(
        err < 1e-11,
        "custom ConstitutiveLaw PK1 mismatch = {:e}",
        err
    );
}

fn transversely_isotropic_spatially_varying_direction_field_recovers_local_stress() {
    use soil_peri_corr::{
        compute_kinematics_and_stress, set_corr_direction_field, CorrConfig, PeriCorrDataPlugin,
        TransverselyIsotropic,
    };
    use soil_core::Domain;

    let toml_str = base_toml(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_corr.transversely_isotropic]
e_axial = 140.0e9
e_transverse = 10.0e9
nu_axial = 0.30
nu_transverse = 0.40
g_axial = 5.0e9
direction = [1.0, 0.0, 0.0]
"#,
        1,
        0.0,
    );

    let ti = TransverselyIsotropic::from_engineering(140.0e9, 10.0e9, 0.30, 0.40, 5.0e9).unwrap();
    let observed = Arc::new(Mutex::new((0usize, 0.0f64)));
    let sink = Arc::clone(&observed);

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriCorrDataPlugin);

    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<CorrConfig>,
              domain: Res<Domain>| {
            let pd = registry.expect::<PeriAtom>("ti_field_test");
            let bond_store = registry.expect::<BondStore>("ti_field_test");
            let mut corr = registry.expect_mut::<PeriCorrAtom>("ti_field_test");
            let nlocal = atoms.nlocal() as usize;
            if nlocal == 0 || !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
                return;
            }
            // Prescribe piecewise spatially varying direction: x < 0.0055 -> d = x, else d = z
            set_corr_direction_field(&atoms, &pd, &mut corr, |p| {
                if p[0] < 0.0055 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 1.0]
                }
            });
            let eps = 1.0e-6;
            for i in 0..atoms.len() {
                atoms.pos[i][0] = (pd.ref_pos[i][0] * (1.0 + eps)) as _;
            }
            let map = tag_index_map(&atoms);
            compute_kinematics_and_stress(
                &atoms, &pd, &mut corr, &bond_store, &table, &cfg, &domain, &map,
            );

            let max_trace = corr
                .shape_trace
                .iter()
                .take(nlocal)
                .copied()
                .fold(0.0_f64, f64::max);
            let f_uni = [[1.0 + eps, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut count = 0usize;
            let mut max_rel = 0.0_f64;
            for i in 0..nlocal {
                if corr.shape_trace[i] < 0.999 * max_trace || corr.valid[i] <= 0.5 {
                    continue;
                }
                let p_meas = flat_to_mat3(&corr.pk1[i]);
                let p_exp = ti.pk1(&f_uni, corr.direction[i]).unwrap();
                let rel = frob(&sub(&p_meas, &p_exp)) / frob(&p_exp);
                max_rel = max_rel.max(rel);
                count += 1;
            }
            *sink.lock().unwrap() = (count, max_rel);
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let (count, max_rel) = *observed.lock().unwrap();
    assert!(count > 0, "expected interior points");
    assert!(
        max_rel < 1e-8,
        "local TI stress mismatch under spatially varying direction field: {max_rel:e}"
    );
}

fn peri_corr_plugin_dispatches_multi_material_laws_from_toml() {
    use soil_peri_corr::tensor::{det, inverse, mul, trace, transpose, zero};
    use soil_peri_corr::{ConstitutiveLaw, ConstitutiveLawRegistry, CorrMaterialLaws};

    struct MooneyRivlin {
        c10: f64,
        c01: f64,
        kappa: f64,
    }

    impl ConstitutiveLaw for MooneyRivlin {
        fn energy(&self, f: &Mat3) -> Option<f64> {
            let j = det(f);
            if !j.is_finite() || j <= 0.0 {
                return None;
            }
            let c = mul(&transpose(f), f);
            let i1 = trace(&c);
            let c2 = mul(&c, &c);
            let i2 = 0.5 * (i1 * i1 - trace(&c2));
            let d = 2.0 * (self.c10 + 2.0 * self.c01);
            Some(
                self.c10 * (i1 - 3.0) + self.c01 * (i2 - 3.0) - d * j.ln()
                    + 0.5 * self.kappa * (j - 1.0).powi(2),
            )
        }

        fn pk1(&self, f: &Mat3) -> Option<Mat3> {
            let j = det(f);
            if !j.is_finite() || j <= 0.0 {
                return None;
            }
            let f_inv = inverse(f)?;
            let f_inv_t = transpose(&f_inv);
            let c = mul(&transpose(f), f);
            let i1 = trace(&c);
            let fc = mul(f, &c);
            let a = 2.0 * (self.c10 + self.c01 * i1);
            let b = -2.0 * self.c01;
            let vol = self.kappa * (j - 1.0) * j - 2.0 * (self.c10 + 2.0 * self.c01);
            let mut p = zero();
            for r in 0..3 {
                for col in 0..3 {
                    p[r][col] = a * f[r][col] + b * fc[r][col] + vol * f_inv_t[r][col];
                }
            }
            Some(p)
        }
    }

    let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.016
y_low = -0.005
y_high = 0.012
z_low = -0.005
z_high = 0.012
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0026
every = 1
sort_every = 0

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[[peri_corr.materials]]
material = "mooney_block"
law = "mooney_rivlin"
c10 = 1.5e8
c01 = 5.0e7
kappa = 7.5e8

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "elastomer"
youngs_mod = 1.0e9
poisson_ratio = 0.30
density = 1200.0

[[dev_soil_peri.materials]]
name = "mooney_block"
youngs_mod = 1.0e9
poisson_ratio = 0.30
density = 1200.0

[[dev_soil_peri.lattice]]
material = "elastomer"
min = [0.0, 0.0, 0.0]
max = [0.005, 0.006, 0.006]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mooney_block"
min = [0.005, 0.0, 0.0]
max = [0.010, 0.006, 0.006]
spacing = 0.001

[run]
steps = 1
dt = 0.0
thermo = 1
"#;

    let f_target: Mat3 = [[1.20, 0.08, 0.0], [0.0, 0.92, 0.0], [0.0, 0.0, 0.95]];

    // Test both registration orders:
    //   register_after = false -> user inserts ConstitutiveLawRegistry before PeriCorrPlugin
    //   register_after = true  -> user replaces ConstitutiveLawRegistry after PeriCorrPlugin
    for register_after in [false, true] {
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));

        let register_mr = |reg: &mut ConstitutiveLawRegistry| {
            reg.register("mooney_rivlin", |_mat, params| {
                let c10 = params
                    .get("c10")
                    .and_then(|v| v.as_float())
                    .ok_or_else(|| "missing c10".to_string())?;
                let c01 = params
                    .get("c01")
                    .and_then(|v| v.as_float())
                    .ok_or_else(|| "missing c01".to_string())?;
                let kappa = params
                    .get("kappa")
                    .and_then(|v| v.as_float())
                    .ok_or_else(|| "missing kappa".to_string())?;
                Ok(Box::new(MooneyRivlin { c10, c01, kappa }))
            });
        };

        if !register_after {
            let mut reg = ConstitutiveLawRegistry::with_builtins();
            register_mr(&mut reg);
            app.add_resource(reg);
        }

        app.add_plugins(InputPlugin)
            .add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(PeriCorrPlugin);

        if register_after {
            let mut reg = app
                .get_resource_ref::<ConstitutiveLawRegistry>()
                .expect("PeriCorrPlugin installs ConstitutiveLawRegistry")
                .clone();
            register_mr(&mut reg);
            app.add_resource(reg);
        }

        // Apply affine deformation before PeriCorrPlugin's own corr_kinematics_and_stress.
        app.add_update_system(
            (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("deform_multi_mat");
                for i in 0..atoms.nlocal() as usize {
                    let y = mul_vec(&f_target, &pd.ref_pos[i]);
                    atoms.pos[i] = [y[0] as _, y[1] as _, y[2] as _];
                }
            })
            .before("peri_corr_kinematics"),
            ParticleSimScheduleSet::PreForce,
        );

        let result = Arc::new(Mutex::new(None::<(usize, usize, f64, f64)>));
        let sink = Arc::clone(&result);
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  laws: Res<CorrMaterialLaws>| {
                assert_eq!(laws.law_name(0), "neo_hookean");
                assert_eq!(laws.law_name(1), "mooney_rivlin");
                assert!(!laws.all_neo_hookean());

                let corr = registry.expect::<PeriCorrAtom>("check_multi_mat");
                let p_nh = NeoHookean::from_youngs(
                    table.materials[0].youngs_mod,
                    table.materials[0].poisson_ratio,
                )
                .pk1(&f_target)
                .unwrap();
                let p_mr = MooneyRivlin {
                    c10: 1.5e8,
                    c01: 5.0e7,
                    kappa: 7.5e8,
                }
                .pk1(&f_target)
                .unwrap();
                let scale_nh = frob(&p_nh);
                let scale_mr = frob(&p_mr);

                let mut n0 = 0usize;
                let mut n1 = 0usize;
                let mut err0 = 0.0f64;
                let mut err1 = 0.0f64;
                for i in 0..atoms.nlocal() as usize {
                    if corr.valid[i] <= 0.5 {
                        continue;
                    }
                    let p_i = flat_to_mat3(&corr.pk1[i]);
                    match atoms.atom_type[i] {
                        0 => {
                            n0 += 1;
                            err0 = err0.max(frob(&sub(&p_i, &p_nh)) / scale_nh);
                        }
                        1 => {
                            n1 += 1;
                            err1 = err1.max(frob(&sub(&p_i, &p_mr)) / scale_mr);
                        }
                        other => panic!("unexpected atom_type {other}"),
                    }
                }
                *sink.lock().unwrap() = Some((n0, n1, err0, err1));
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();

        let (n0, n1, err0, err1) = result
            .lock()
            .unwrap()
            .expect("multi-material check ran");
        assert!(n0 > 0 && n1 > 0, "expected points of both materials, got ({n0}, {n1})");
        assert!(
            err0 < 1e-11,
            "register_after={register_after}: material 0 (neo_hookean) PK1 rel err = {err0:e}"
        );
        assert!(
            err1 < 1e-11,
            "register_after={register_after}: material 1 (mooney_rivlin) PK1 rel err = {err1:e}"
        );
    }
}

/// Verifies built-in `"orthotropic"` registration in [`ConstitutiveLawRegistry`]
/// through [`PeriCorrPlugin`] with a spatially varying per-point orthonormal
/// frame `(PeriCorrAtom::direction, PeriCorrAtom::direction2)` set via
/// [`soil_peri_corr::set_corr_frame_field`].
fn peri_corr_plugin_orthotropic_registry_and_per_point_frame() {
    use soil_peri_corr::{set_corr_frame_field, CorrMaterialLaws, Orthotropic};

    let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.015
y_low = -0.005
y_high = 0.012
z_low = -0.005
z_high = 0.012
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0026
every = 1
sort_every = 0

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[[peri_corr.materials]]
material = "ortho_solid"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
e3 = 10.0e9
nu12 = 0.28
nu13 = 0.32
nu23 = 0.40
g12 = 7.5e9
g13 = 5.0e9
g23 = 3.0e9

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "ortho_solid"
youngs_mod = 1.0e9
poisson_ratio = 0.30
density = 1600.0

[[dev_soil_peri.lattice]]
material = "ortho_solid"
min = [0.0, 0.0, 0.0]
max = [0.008, 0.006, 0.006]
spacing = 0.001

[run]
steps = 1
dt = 0.0
thermo = 1
"#;

    let f_target: Mat3 = [
        [1.04, 0.015, -0.008],
        [0.005, 0.985, 0.012],
        [-0.006, 0.004, 1.02],
    ];
    let model = Orthotropic::from_engineering(
        120.0e9, 24.0e9, 10.0e9, 0.28, 0.32, 0.40, 7.5e9, 5.0e9, 3.0e9,
    )
    .unwrap();

    let mut app = App::new();
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriCorrPlugin);

    // Prescribe spatially varying orthonormal frame (d1(x), d2(x)) and affine deformation
    // before PeriCorrPlugin's kinematics system.
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("deform_ortho");
            let mut corr = registry.expect_mut::<PeriCorrAtom>("deform_ortho");
            set_corr_frame_field(&atoms, &pd, &mut corr, |ref_pos| {
                let theta = std::f64::consts::FRAC_PI_2 * (ref_pos[0] / 0.008).clamp(0.0, 1.0);
                let (s, c) = theta.sin_cos();
                ([c, s, 0.0], [-s, c, 0.0])
            });
            for i in 0..atoms.nlocal() as usize {
                let y = mul_vec(&f_target, &pd.ref_pos[i]);
                atoms.pos[i] = [y[0] as _, y[1] as _, y[2] as _];
            }
        })
        .before("peri_corr_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );

    let result = Arc::new(Mutex::new(None::<(usize, f64)>));
    let sink = Arc::clone(&result);
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              laws: Res<CorrMaterialLaws>| {
            assert_eq!(laws.law_name(0), "orthotropic");
            let pd = registry.expect::<PeriAtom>("check_ortho");
            let corr = registry.expect::<PeriCorrAtom>("check_ortho");
            let mut checked = 0usize;
            let mut max_rel = 0.0f64;
            for i in 0..atoms.nlocal() as usize {
                if corr.valid[i] <= 0.5 {
                    continue;
                }
                let theta = std::f64::consts::FRAC_PI_2 * (pd.ref_pos[i][0] / 0.008).clamp(0.0, 1.0);
                let (s, c) = theta.sin_cos();
                let p_exp = model.pk1(&f_target, [c, s, 0.0], [-s, c, 0.0]).unwrap();
                let p_got = flat_to_mat3(&corr.pk1[i]);
                let rel = frob(&sub(&p_got, &p_exp)) / frob(&p_exp);
                max_rel = max_rel.max(rel);
                checked += 1;
            }
            *sink.lock().unwrap() = Some((checked, max_rel));
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();

    let (checked, max_rel) = result.lock().unwrap().expect("ortho check ran");
    assert!(checked > 0, "expected valid orthotropic points");
    assert!(
        max_rel < 1e-11,
        "per-point orthotropic PK1 max rel err = {max_rel:e}"
    );
}

/// Solves the exact Bonet & Wood compressible neo-Hookean uniaxial-stress
/// problem (`P_xx(lambda_1, lambda_2) = p_target`, `P_yy = P_zz = 0`) by
/// Newton-Raphson, returning `(lambda_1, lambda_2)`.
fn solve_neo_hookean_uniaxial_stress(nh: &NeoHookean, p_target: f64) -> (f64, f64) {
    let mut l1 = 1.0 + p_target / (nh.mu * 2.5);
    let mut l2 = 1.0 - 0.3 * (l1 - 1.0);
    let eps = 1.0e-7;
    for _ in 0..30 {
        let eval = |a: f64, b: f64| -> (f64, f64) {
            let f: Mat3 = [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]];
            let p = nh.pk1(&f).expect("valid stretch");
            (p[0][0] - p_target, p[1][1])
        };
        let (r1, r2) = eval(l1, l2);
        if r1.abs().max(r2.abs()) < 1.0e-12 * p_target.abs().max(1.0) {
            break;
        }
        let (r1_a, r2_a) = eval(l1 + eps, l2);
        let (r1_b, r2_b) = eval(l1, l2 + eps);
        let j11 = (r1_a - r1) / eps;
        let j21 = (r2_a - r2) / eps;
        let j12 = (r1_b - r1) / eps;
        let j22 = (r2_b - r2) / eps;
        let det = j11 * j22 - j12 * j21;
        l1 -= (j22 * r1 - j12 * r2) / det;
        l2 -= (-j21 * r1 + j11 * r2) / det;
    }
    (l1, l2)
}

fn quasi_static_traction_bar_relaxes_via_cundall_to_neo_hookean_solution() {
    // 3-D compressible neo-Hookean bar loaded by self-equilibrated opposing
    // volumetric traction layers and relaxed to quasi-static equilibrium with
    // Cundall (1976) global kinetic damping.
    let e_mod = 1.0e9;
    let nu = 0.30;
    let sigma_0 = 2.0e7; // 2% nominal axial tension
    let dx = 0.001;
    let lx = 0.012;
    let ly = 0.006;
    let lz = 0.006;
    let depth = 2.0 * dx;
    let steps = 900;
    let dt = 2.5e-7;

    let toml_str = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.004
x_high = 0.016
y_low = -0.004
y_high = 0.010
z_low = -0.004
z_high = 0.010
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0026
every = 1
sort_every = 0

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[dev_soil_peri]
horizon = 0.00201

[[dev_soil_peri.materials]]
name = "elastomer"
youngs_mod = {e_mod}
poisson_ratio = {nu}
density = 1200.0

[[dev_soil_peri.lattice]]
material = "elastomer"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[run]
steps = {steps}
dt = {dt}
thermo = 10000
"#
    );

    let traction_cfg =
        TractionLayerConfig::uniaxial_pair(0, 0.0, lx, depth, [sigma_0, 0.0, 0.0]);
    let cundall_cfg = CundallRelaxConfig::default();

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin)
        .add_plugins(TractionLayerPlugin::new(traction_cfg))
        .add_plugins(CundallRelaxPlugin::new(cundall_cfg));

    // Set Atom::dt from [run] before integration.
    app.add_setup_system(
        move |mut atoms: ResMut<Atom>| {
            atoms.dt = dt as _;
        },
        soil_core::ScheduleSetupSet::PostSetup,
    );

    #[derive(Clone, Debug, Default)]
    struct QuasiStaticDiag {
        n_core: usize,
        mean_fxx: f64,
        mean_fyy: f64,
        mean_fzz: f64,
        mean_pxx: f64,
        mean_pyy: f64,
        mean_pzz: f64,
        reset_count: usize,
        max_peak_ke: f64,
        final_ke: f64,
        traction_applied: usize,
        traction_net_force: [f64; 3],
    }

    let diag_sink = Arc::new(Mutex::new(QuasiStaticDiag::default()));
    let sink_clone = Arc::clone(&diag_sink);
    app.add_update_system(
        (move |atoms: Res<Atom>,
               registry: Res<AtomDataRegistry>,
               cundall: Res<CundallRelaxState>,
               traction: Res<TractionLayerState>| {
            if cundall.step != steps {
                return;
            }
            let pd = registry.expect::<PeriAtom>("qs_diag");
            let corr = registry.expect::<PeriCorrAtom>("qs_diag");
            let nlocal = atoms.nlocal() as usize;

            let mut n_core = 0usize;
            let mut sum_fxx = 0.0;
            let mut sum_fyy = 0.0;
            let mut sum_fzz = 0.0;
            let mut sum_pxx = 0.0;
            let mut sum_pyy = 0.0;
            let mut sum_pzz = 0.0;

            for i in 0..nlocal {
                let r = pd.ref_pos[i];
                // Deep interior away from both end traction layers (2*dx) and free lateral faces.
                if r[0] > 0.004 && r[0] < 0.008 && r[1] > 0.0015 && r[1] < 0.0045 && r[2] > 0.0015 && r[2] < 0.0045 {
                    let f = flat_to_mat3(&corr.def_grad[i]);
                    let p = flat_to_mat3(&corr.pk1[i]);
                    sum_fxx += f[0][0];
                    sum_fyy += f[1][1];
                    sum_fzz += f[2][2];
                    sum_pxx += p[0][0];
                    sum_pyy += p[1][1];
                    sum_pzz += p[2][2];
                    n_core += 1;
                }
            }

            let inv = 1.0 / (n_core.max(1) as f64);
            *sink_clone.lock().unwrap() = QuasiStaticDiag {
                n_core,
                mean_fxx: sum_fxx * inv,
                mean_fyy: sum_fyy * inv,
                mean_fzz: sum_fzz * inv,
                mean_pxx: sum_pxx * inv,
                mean_pyy: sum_pyy * inv,
                mean_pzz: sum_pzz * inv,
                reset_count: cundall.reset_count,
                max_peak_ke: cundall.max_peak_ke,
                final_ke: cundall.last_ke,
                traction_applied: traction.last_applied_points,
                traction_net_force: traction.last_net_force,
            };
        })
        .after(soil_peri_corr::CUNDALL_RELAX_LABEL),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let d = diag_sink.lock().unwrap().clone();
    assert!(d.n_core >= 8, "expected deep-interior core points, got {}", d.n_core);

    // 1. Cundall kinetic damping fired multiple times and strongly damped KE.
    assert!(
        d.reset_count >= 5,
        "expected >= 5 Cundall kinetic-energy resets, got {}",
        d.reset_count
    );
    assert!(d.max_peak_ke > 0.0, "expected positive peak KE");
    let ke_ratio = d.final_ke / d.max_peak_ke;
    assert!(
        ke_ratio < 1.0e-4,
        "expected final_ke / max_peak_ke < 1e-4, got {ke_ratio:e} (final={}, peak={})",
        d.final_ke,
        d.max_peak_ke
    );

    // 2. Self-equilibrated traction pair applied to 2 planes at each end with zero net force.
    assert_eq!(d.traction_applied, 2 * 2 * 6 * 6);
    let f_scale = sigma_0 * ly * lz;
    for (c, &val) in d.traction_net_force.iter().enumerate() {
        assert!(
            val.abs() < 1.0e-11 * f_scale,
            "net traction force[{c}] = {val:e} exceeds balance floor",
        );
    }

    // 3. Deep-interior kinematics and PK1 stress match exact Bonet & Wood neo-Hookean solution.
    let nh = NeoHookean::from_youngs(e_mod, nu);
    let (l1_exact, l2_exact) = solve_neo_hookean_uniaxial_stress(&nh, sigma_0);
    let eps1_exact = l1_exact - 1.0;
    let eps2_exact = l2_exact - 1.0;
    let eps1_num = d.mean_fxx - 1.0;
    let eps2_num = 0.5 * (d.mean_fyy + d.mean_fzz) - 1.0;

    let pxx_rel_err = (d.mean_pxx - sigma_0).abs() / sigma_0;
    let plat_rel = d.mean_pyy.abs().max(d.mean_pzz.abs()) / sigma_0;
    let eps1_rel_err = (eps1_num - eps1_exact).abs() / eps1_exact.abs();
    let eps2_rel_err = (eps2_num - eps2_exact).abs() / eps2_exact.abs();

    assert!(
        pxx_rel_err < 0.03,
        "interior P_xx = {:.4e} vs exact {:.4e} (rel err = {:.4e})",
        d.mean_pxx,
        sigma_0,
        pxx_rel_err
    );
    assert!(
        plat_rel < 0.03,
        "interior lateral PK1 ({:.4e}, {:.4e}) should be near zero (rel = {:.4e})",
        d.mean_pyy,
        d.mean_pzz,
        plat_rel
    );
    assert!(
        eps1_rel_err < 0.05,
        "interior axial strain = {:.6e} vs exact {:.6e} (rel err = {:.4e})",
        eps1_num,
        eps1_exact,
        eps1_rel_err
    );
    assert!(
        eps2_rel_err < 0.05,
        "interior lateral strain = {:.6e} vs exact {:.6e} (rel err = {:.4e})",
        eps2_num,
        eps2_exact,
        eps2_rel_err
    );
}

fn cundall_and_traction_plugins_load_from_toml_sections() {
    let toml_str = format!(
        r#"{base}
[peri_corr_traction]
scale = 1.0
enabled = true

[[peri_corr_traction.layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.002
traction = [-1.0e6, 0.0, 0.0]

[[peri_corr_traction.layers]]
axis = 0
side = "high"
face = 0.011
depth = 0.002
traction = [1.0e6, 0.0, 0.0]

[peri_corr_cundall_relax]
enabled = true
ke_threshold = 0.0
min_steps_between_resets = 1
"#,
        base = base_toml("", 10, 2.0e-7)
    );

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_str));
    app.add_plugins(InputPlugin)
        .add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin)
        .add_plugins(TractionLayerPlugin::default())
        .add_plugins(CundallRelaxPlugin::from_toml(DEFAULT_CUNDALL_TOML_SECTION));

    app.add_setup_system(
        |mut atoms: ResMut<Atom>| {
            atoms.dt = 2.0e-7 as _;
        },
        soil_core::ScheduleSetupSet::PostSetup,
    );

    let captured = Arc::new(Mutex::new((0usize, 0usize)));
    let sink = Arc::clone(&captured);
    app.add_update_system(
        move |cundall: Res<CundallRelaxState>, traction: Res<TractionLayerState>| {
            *sink.lock().unwrap() = (cundall.step, traction.last_applied_points);
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let (steps_run, applied) = *captured.lock().unwrap();
    assert_eq!(steps_run, 10);
    assert!(applied > 0, "expected TOML traction layers to match boundary points");
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        affine_patch_test_zero_interior_residual_with_and_without_stabilisation,
        rigid_body_rotation_produces_zero_force_everywhere,
        stabilisation_suppresses_checkerboard_zero_energy_mode,
        velocity_verlet_multistep_integration_conserves_momentum,
        custom_constitutive_law_plugs_into_correspondence_kinematics,
        transversely_isotropic_spatially_varying_direction_field_recovers_local_stress,
        peri_corr_plugin_dispatches_multi_material_laws_from_toml,
        peri_corr_plugin_orthotropic_registry_and_per_point_frame,
        quasi_static_traction_bar_relaxes_via_cundall_to_neo_hookean_solution,
        cundall_and_traction_plugins_load_from_toml_sections,
    ]);
}
