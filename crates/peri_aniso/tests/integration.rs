//! Integration tests for `peri_aniso` wired into the GRASS/SOIL bond-based
//! peridynamics force path via `[peri_aniso]` TOML configuration.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_aniso::{
    aniso_bond_force, aniso_force_on_point, aniso_strain_energy_density_on_point,
    AnisoMaterialTable, PeriAnisoDataPlugin, PeriAnisoPlugin,
};
use peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use peri_bond::bond_based_force;
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    GroupPlugin, NeighborPlugin, ParticleSimScheduleSet, Real, RunPlugin,
};

fn base_toml(aniso_section: &str, critical_stretch_line: &str) -> String {
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.019
y_low = -0.005
y_high = 0.019
z_low = -0.005
z_high = 0.019
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003015

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 2.0e11
density = 7850.0
{critical_stretch_line}

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0, 0.0, 0.0]
max = [0.014, 0.014, 0.014]
spacing = 0.001

[run]
steps = 1
dt = 0.0
thermo = 1

{aniso_section}
"#
    )
}

fn build_app_with_toml(toml_str: &str, with_force_system: bool) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_str));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    if with_force_system {
        app.add_plugins(PeriAnisoPlugin);
    } else {
        app.add_plugins(PeriAnisoDataPlugin);
    }
    app
}

fn tag_map(atoms: &Atom) -> HashMap<u32, usize> {
    let mut map = HashMap::with_capacity(atoms.len());
    for i in 0..atoms.len() {
        map.insert(atoms.tag[i], i);
    }
    map
}

fn apply_affine_strain(atoms: &mut Atom, ref_pos: &[[f64; 3]], eps: [[f64; 3]; 3]) {
    for i in 0..atoms.len() {
        let x = ref_pos[i];
        for d in 0..3 {
            let u: f64 = (0..3).map(|k| eps[d][k] * x[k]).sum();
            atoms.pos[i][d] = (x[d] + u) as Real;
        }
    }
}

fn deep_interior_indices(
    atoms: &Atom,
    bond_store: &BondStore,
    map: &HashMap<u32, usize>,
) -> Vec<usize> {
    let nlocal = atoms.nlocal() as usize;
    let max_bonds = (0..nlocal)
        .map(|i| bond_store.bonds[i].len())
        .max()
        .unwrap_or(0);
    let interior: Vec<bool> = (0..nlocal)
        .map(|i| bond_store.bonds[i].len() == max_bonds && max_bonds > 0)
        .collect();
    (0..nlocal)
        .filter(|&i| {
            interior[i]
                && bond_store.bonds[i].iter().all(|b| {
                    map.get(&b.partner_tag)
                        .map(|&j| j >= nlocal || interior[j])
                        .unwrap_or(true)
                })
        })
        .collect()
}

/// 1. Isotropic reduction: `PeriAnisoPlugin` with `law = "isotropic"` (and with
///    `[peri_aniso]` omitted) matches `peri_bond::bond_based_force` pointwise.
#[test]
fn isotropic_law_matches_peri_bond_force_pointwise() {
    let toml_omitted = base_toml("", "");
    let toml_explicit = base_toml(
        r#"
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 2.0, -3.0]
law = "isotropic"
"#,
        "",
    );

    for toml_str in [toml_omitted, toml_explicit] {
        let max_diff = Arc::new(Mutex::new(None::<f64>));
        let max_diff_clone = Arc::clone(&max_diff);
        let forces_bond = Arc::new(Mutex::new(Vec::<[f64; 3]>::new()));
        let fb_w = Arc::clone(&forces_bond);

        let mut app = build_app_with_toml(&toml_str, false);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                let ref_pos: Vec<[f64; 3]> = {
                    let pd = registry.expect::<PeriAtom>("deform");
                    (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
                };
                let eps = [[1e-5, 2e-6, 0.0], [2e-6, -5e-6, 0.0], [0.0, 0.0, 3e-6]];
                apply_affine_strain(&mut atoms, &ref_pos, eps);
                for i in 0..atoms.nlocal() as usize {
                    atoms.force[i] = [0.0; 3];
                }
            },
            ParticleSimScheduleSet::Force,
        );
        app.add_update_system(
            bond_based_force.label("bond_ref"),
            ParticleSimScheduleSet::PostForce,
        );
        app.add_update_system(
            (move |mut atoms: ResMut<Atom>,
                   registry: Res<AtomDataRegistry>,
                   aniso_table: Res<AnisoMaterialTable>,
                   domain: Res<Domain>| {
                let nlocal = atoms.nlocal() as usize;
                let mut fb = Vec::with_capacity(nlocal);
                for i in 0..nlocal {
                    fb.push([
                        atoms.force[i][0] as f64,
                        atoms.force[i][1] as f64,
                        atoms.force[i][2] as f64,
                    ]);
                    atoms.force[i] = [0.0; 3];
                }
                *fb_w.lock().unwrap() = fb;

                let bond_store = registry.expect::<BondStore>("aniso_eval");
                let pd = registry.expect::<PeriAtom>("aniso_eval");
                let map = tag_map(&atoms);
                let fa: Vec<[f64; 3]> = (0..nlocal)
                    .map(|i| {
                        aniso_force_on_point(
                            i,
                            &atoms,
                            &pd,
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                        )
                    })
                    .collect();
                let mut worst = 0.0f64;
                for (a, b) in fa.iter().zip(fb_w.lock().unwrap().iter()) {
                    for k in 0..3 {
                        worst = worst.max((a[k] - b[k]).abs());
                    }
                }
                *max_diff_clone.lock().unwrap() = Some(worst);
            })
            .after("bond_ref"),
            ParticleSimScheduleSet::PostForce,
        );
        app.start();

        let worst = max_diff.lock().unwrap().expect("comparison system must run");
        assert!(
            !forces_bond.lock().unwrap().is_empty(),
            "lattice must have points"
        );
        assert!(
            worst < 1e-12,
            "isotropic aniso_bond_force must match peri_bond::bond_based_force, got max |dF| = {worst:.3e} N"
        );
    }
}

/// 2. Smooth directional law: principal direction controls directional stiffness,
///    and rotating direction from x to y swaps W(eps_xx) and W(eps_yy) exactly.
#[test]
fn smooth_law_directional_stiffness_and_axis_rotation() {
    let measure_energies = |dir: [f64; 3]| -> [f64; 3] {
        let aniso_toml = format!(
            r#"
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [{}, {}, {}]
law = "smooth"
c_par = 8.0e19
c_perp = 2.0e19
"#,
            dir[0], dir[1], dir[2]
        );
        let toml_str = base_toml(&aniso_toml, "");
        let out = Arc::new(Mutex::new([0.0f64; 3]));
        let out_w = Arc::clone(&out);

        let mut app = build_app_with_toml(&toml_str, false);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>,
                  registry: Res<AtomDataRegistry>,
                  aniso_table: Res<AnisoMaterialTable>,
                  domain: Res<Domain>| {
                let ref_pos: Vec<[f64; 3]> = {
                    let pd = registry.expect::<PeriAtom>("smooth_test");
                    (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
                };
                let map = tag_map(&atoms);
                let deep = {
                    let bond_store = registry.expect::<BondStore>("smooth_test");
                    deep_interior_indices(&atoms, &bond_store, &map)
                };
                assert!(!deep.is_empty(), "must have deep interior points");

                let eps = 1e-6;
                let strains = [
                    [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, eps]],
                ];
                let mut w_mean = [0.0f64; 3];
                for (axis, s) in strains.iter().enumerate() {
                    apply_affine_strain(&mut atoms, &ref_pos, *s);
                    let bond_store = registry.expect::<BondStore>("smooth_test");
                    let pd = registry.expect::<PeriAtom>("smooth_test");
                    let sum: f64 = deep
                        .iter()
                        .map(|&i| {
                            aniso_strain_energy_density_on_point(
                                i,
                                &atoms,
                                &pd,
                                &bond_store,
                                &aniso_table,
                                &domain,
                                &map,
                            )
                        })
                        .sum();
                    w_mean[axis] = sum / deep.len() as f64;
                }
                *out_w.lock().unwrap() = w_mean;
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let val = *out.lock().unwrap();
        val
    };

    let wx = measure_energies([1.0, 0.0, 0.0]);
    let wy = measure_energies([0.0, 1.0, 0.0]);

    // Along x: W_xx > W_yy == W_zz (within f64 coordinate-rounding floor at eps=1e-6)
    assert!(wx[0] > wx[1] * 1.5, "expected W_xx > 1.5 * W_yy: {wx:?}");
    assert!(
        (wx[1] - wx[2]).abs() / wx[1] < 1e-9,
        "transverse isotropy violated: W_yy={} vs W_zz={}",
        wx[1],
        wx[2]
    );

    // Rotating direction from x to y swaps W_xx and W_yy
    assert!(
        (wy[1] - wx[0]).abs() / wx[0] < 1e-9,
        "rotated axial energy mismatch: wy[1]={} vs wx[0]={}",
        wy[1],
        wx[0]
    );
    assert!(
        (wy[0] - wx[1]).abs() / wx[1] < 1e-9,
        "rotated transverse energy mismatch: wy[0]={} vs wx[1]={}",
        wy[0],
        wx[1]
    );
}

/// 3. FiberMatrix law stiffens bonds aligned with `direction` and leaves
///    perpendicular bonds at `c_matrix`.
#[test]
fn fiber_matrix_law_stiffens_aligned_axis() {
    let aniso_toml = r#"
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [0.0, 0.0, 1.0]
law = "fiber_matrix"
c_fiber = 1.0e20
c_matrix = 2.0e19
cos_tol = 0.9
"#;
    let toml_str = base_toml(aniso_toml, "");
    let energies = Arc::new(Mutex::new([0.0f64; 3]));
    let energies_w = Arc::clone(&energies);

    let mut app = build_app_with_toml(&toml_str, false);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              aniso_table: Res<AnisoMaterialTable>,
              domain: Res<Domain>| {
            let ref_pos: Vec<[f64; 3]> = {
                let pd = registry.expect::<PeriAtom>("fm_test");
                (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
            };
            let map = tag_map(&atoms);
            let deep = {
                let bond_store = registry.expect::<BondStore>("fm_test");
                deep_interior_indices(&atoms, &bond_store, &map)
            };
            let eps = 1e-6;
            let strains = [
                [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, eps]],
            ];
            let mut w = [0.0f64; 3];
            for (axis, s) in strains.iter().enumerate() {
                apply_affine_strain(&mut atoms, &ref_pos, *s);
                let bond_store = registry.expect::<BondStore>("fm_test");
                let pd = registry.expect::<PeriAtom>("fm_test");
                w[axis] = deep
                    .iter()
                    .map(|&i| {
                        aniso_strain_energy_density_on_point(
                            i,
                            &atoms,
                            &pd,
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                        )
                    })
                    .sum::<f64>()
                    / deep.len() as f64;
            }
            *energies_w.lock().unwrap() = w;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let w = *energies.lock().unwrap();
    assert!(w[2] > w[0] * 1.2, "z-axis fiber stiffening expected: {w:?}");
    assert!(
        (w[0] - w[1]).abs() / w[0] < 1e-9,
        "xy symmetry expected for z-aligned fibers: {w:?}"
    );
}

/// 4. Deep-interior linear patch test under an oblique non-cardinal direction:
///    net force vanishes to floating-point rounding floor under affine strain.
#[test]
fn oblique_direction_passes_deep_interior_patch_test() {
    let aniso_toml = r#"
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 2.0, 3.0]
law = "smooth"
c_par = 6.0e19
c_perp = 1.5e19
"#;
    let toml_str = base_toml(aniso_toml, "");
    let max_f = Arc::new(Mutex::new(None::<f64>));
    let max_f_w = Arc::clone(&max_f);

    let mut app = build_app_with_toml(&toml_str, false);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              aniso_table: Res<AnisoMaterialTable>,
              domain: Res<Domain>| {
            let ref_pos: Vec<[f64; 3]> = {
                let pd = registry.expect::<PeriAtom>("patch_test");
                (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
            };
            let eps = [[1e-5, 3e-6, -2e-6], [3e-6, -4e-6, 1e-6], [-2e-6, 1e-6, 5e-6]];
            apply_affine_strain(&mut atoms, &ref_pos, eps);

            let bond_store = registry.expect::<BondStore>("patch_test");
            let pd = registry.expect::<PeriAtom>("patch_test");
            let map = tag_map(&atoms);
            let deep = deep_interior_indices(&atoms, &bond_store, &map);
            assert!(!deep.is_empty(), "must have deep interior points");

            let mut worst = 0.0f64;
            for &i in &deep {
                let f = aniso_force_on_point(i, &atoms, &pd, &bond_store, &aniso_table, &domain, &map);
                let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                worst = worst.max(fmag);
            }
            *max_f_w.lock().unwrap() = Some(worst);
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let worst = max_f.lock().unwrap().expect("patch test must run");
    assert!(
        worst < 1e-9,
        "deep-interior patch test residual too large: {worst:.3e} N"
    );
}

/// 5. Critical-stretch breakage through `aniso_bond_force` sets damage > 0.
#[test]
fn critical_stretch_breakage_updates_damage() {
    let aniso_toml = r#"
[peri_aniso]
[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 0.0, 0.0]
law = "smooth"
c_par = 6.0e19
c_perp = 1.5e19
"#;
    let toml_str = base_toml(aniso_toml, "critical_stretch = 0.01");
    let max_damage = Arc::new(Mutex::new(0.0f64));
    let max_damage_w = Arc::clone(&max_damage);

    let mut app = build_app_with_toml(&toml_str, true);
    // Deform beyond critical_stretch before Force runs
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let ref_pos: Vec<[f64; 3]> = {
                let pd = registry.expect::<PeriAtom>("break_deform");
                (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
            };
            let eps = [[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
            apply_affine_strain(&mut atoms, &ref_pos, eps);
        },
        ParticleSimScheduleSet::Force,
    );
    // Run aniso_bond_force explicitly after deform in PostForce to verify breakage
    app.add_update_system(
        aniso_bond_force.label("break_aniso"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("break_check");
            let mut dmax = 0.0f64;
            for i in 0..atoms.nlocal() as usize {
                dmax = dmax.max(pd.damage[i]);
            }
            *max_damage_w.lock().unwrap() = dmax;
        })
        .after("break_aniso"),
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let dmax = *max_damage.lock().unwrap();
    assert!(
        dmax > 0.0,
        "expected broken bonds and damage > 0 under 5% uniaxial strain (s0 = 1%), got {dmax}"
    );
}

/// 6. Multi-material config: one anisotropic (`smooth`) material and one
///    unlisted material defaulting to isotropic scalar micromodulus run
///    together in one App, and each uses its own directional law.
#[test]
fn multi_material_mixed_aniso_and_isotropic_config() {
    let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.025
y_low = -0.005
y_high = 0.015
z_low = -0.005
z_high = 0.015
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003015

[[dev_soil_peri.materials]]
name = "aniso_mat"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.materials]]
name = "iso_mat"
youngs_mod = 1.0e11
density = 2500.0

[[dev_soil_peri.lattice]]
material = "aniso_mat"
min = [0.0, 0.0, 0.0]
max = [0.008, 0.008, 0.008]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "iso_mat"
min = [0.012, 0.0, 0.0]
max = [0.020, 0.008, 0.008]
spacing = 0.001

[peri_aniso]
[[peri_aniso.materials]]
material = "aniso_mat"
direction = [1.0, 0.0, 0.0]
law = "smooth"
c_par = 8.0e19
c_perp = 2.0e19

[run]
steps = 1
dt = 0.0
thermo = 1
"#;

    let result = Arc::new(Mutex::new((0.0f64, 0.0f64, 0.0f64, 0.0f64)));
    let result_w = Arc::clone(&result);

    let mut app = build_app_with_toml(toml_str, false);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              aniso_table: Res<AnisoMaterialTable>,
              domain: Res<Domain>| {
            let ref_pos: Vec<[f64; 3]> = {
                let pd = registry.expect::<PeriAtom>("multi_mat");
                (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
            };
            let map = tag_map(&atoms);
            let nlocal = atoms.nlocal() as usize;

            let eps = 1e-6;
            let ex = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
            let ey = [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]];

            let mut mean_w = |strain: [[f64; 3]; 3], mat_type: u32| -> f64 {
                apply_affine_strain(&mut atoms, &ref_pos, strain);
                let bond_store = registry.expect::<BondStore>("multi_mat");
                let pd = registry.expect::<PeriAtom>("multi_mat");
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for i in 0..nlocal {
                    if atoms.atom_type[i] == mat_type {
                        sum += aniso_strain_energy_density_on_point(
                            i,
                            &atoms,
                            &pd,
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                        );
                        cnt += 1;
                    }
                }
                sum / cnt as f64
            };

            let aniso_x = mean_w(ex, 0);
            let aniso_y = mean_w(ey, 0);
            let iso_x = mean_w(ex, 1);
            let iso_y = mean_w(ey, 1);
            *result_w.lock().unwrap() = (aniso_x, aniso_y, iso_x, iso_y);
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let (aniso_x, aniso_y, iso_x, iso_y) = *result.lock().unwrap();
    assert!(
        aniso_x > aniso_y * 1.4,
        "anisotropic material must be stiffer along x: aniso_x={aniso_x}, aniso_y={aniso_y}"
    );
    assert!(
        (iso_x - iso_y).abs() / iso_x < 1e-9,
        "omitted material must remain isotropic: iso_x={iso_x}, iso_y={iso_y}"
    );
}
