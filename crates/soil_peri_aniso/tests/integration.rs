//! Integration tests for `soil_peri_aniso` wired into the GRASS/SOIL bond-based
//! peridynamics force path via `[peri_aniso]` TOML configuration.

#[path = "common/mpi_session.rs"]
mod mpi_session;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_aniso::{
    aniso_bond_force, aniso_force_on_point, aniso_force_on_point_with_options,
    aniso_strain_energy_density_on_point, aniso_strain_energy_density_on_point_with_options,
    apply_affine, effective::stiffness_tensor_for_law, AnisoConfig, AnisoMaterialTable,
    PeriAnisoAtom, PeriAnisoDataPlugin, PeriAnisoPlugin,
};
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_bond::bond_based_force;
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    GroupPlugin, NeighborPlugin, ParticleSimScheduleSet, RunPlugin,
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
///    `[peri_aniso]` omitted) matches `soil_peri_bond::bond_based_force` pointwise.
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
                apply_affine(&mut atoms, &ref_pos, eps);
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
                        atoms.force[i][0],
                        atoms.force[i][1],
                        atoms.force[i][2],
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
            "isotropic aniso_bond_force must match soil_peri_bond::bond_based_force, got max |dF| = {worst:.3e} N"
        );
    }
}

/// 2. Smooth directional law: principal direction controls directional stiffness,
///    and rotating direction from x to y swaps W(eps_xx) and W(eps_yy) exactly.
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
                    apply_affine(&mut atoms, &ref_pos, *s);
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
                apply_affine(&mut atoms, &ref_pos, *s);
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
            apply_affine(&mut atoms, &ref_pos, eps);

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
            apply_affine(&mut atoms, &ref_pos, eps);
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
            for &d in &pd.damage[..atoms.nlocal() as usize] {
                dmax = dmax.max(d);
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
                apply_affine(&mut atoms, &ref_pos, strain);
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

/// 7. Optional linear partial-volume horizon weighting includes straddling
///    bonds (`delta < r0 < delta + dx/2`), improves discrete-vs-continuum
///    stiffness recovery over bare sharp-cutoff weighting at `m = 4.015`, and
///    preserves the deep-interior linear patch test.
fn partial_volume_linear_improves_continuum_recovery_and_passes_patch_test() {
    let run_case = |pv_str: &str| -> (usize, f64, f64, f64) {
        let toml_str = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.006
x_high = 0.025
y_low = -0.006
y_high = 0.025
z_low = -0.006
z_high = 0.025
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0046
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.004015

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0, 0.0, 0.0]
max = [0.019, 0.019, 0.019]
spacing = 0.001

[peri_aniso]
partial_volume = "{pv_str}"
[[peri_aniso.materials]]
material = "lamina"
direction = [0.0, 0.0, 1.0]
law = "smooth"
c_par = 4.0e20
c_perp = 1.0e20

[run]
steps = 1
dt = 0.0
thermo = 1
"#
        );
        let res = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64, 0.0f64)));
        let res_w = Arc::clone(&res);

        let mut app = build_app_with_toml(&toml_str, false);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  aniso_table: Res<AnisoMaterialTable>,
                  cfg: Res<AnisoConfig>,
                  domain: Res<Domain>| {
                let ref_pos: Vec<[f64; 3]> = {
                    let pd = registry.expect::<PeriAtom>("pv_test");
                    (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
                };
                let map = tag_map(&atoms);
                let deep = {
                    let bond_store = registry.expect::<BondStore>("pv_test");
                    deep_interior_indices(&atoms, &bond_store, &map)
                };
                assert!(!deep.is_empty(), "must have deep interior points");

                let eps = 1e-6;
                let strains = [
                    [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, eps]],
                ];
                let mut c_diag = [0.0f64; 3];
                let mut f_max = 0.0f64;
                let mut nbonds = 0usize;
                for (axis, strain) in strains.iter().enumerate() {
                    apply_affine(&mut atoms, &ref_pos, *strain);
                    let bond_store = registry.expect::<BondStore>("pv_test");
                    let pd = registry.expect::<PeriAtom>("pv_test");
                    let aniso_atom = registry.expect::<PeriAnisoAtom>("pv_test");
                    nbonds = bond_store.bonds[deep[0]].len();
                    let mut w_sum = 0.0;
                    for &i in &deep {
                        w_sum += aniso_strain_energy_density_on_point_with_options(
                            i,
                            &atoms,
                            &pd,
                            Some(&aniso_atom),
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                            table.horizon,
                            cfg.partial_volume,
                            cfg.surface_correction,
                        );
                        let f = aniso_force_on_point_with_options(
                            i,
                            &atoms,
                            &pd,
                            Some(&aniso_atom),
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                            table.horizon,
                            cfg.partial_volume,
                            cfg.surface_correction,
                        );
                        f_max = f_max.max((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt());
                    }
                    c_diag[axis] = 2.0 * (w_sum / deep.len() as f64) / (eps * eps);
                }
                let mat = &aniso_table.materials[0];
                let c_eff =
                    stiffness_tensor_for_law(mat.law, mat.direction, table.horizon, 16, 32);
                let num = ((c_diag[0] - c_eff[0][0]).powi(2)
                    + (c_diag[1] - c_eff[1][1]).powi(2)
                    + (c_diag[2] - c_eff[2][2]).powi(2))
                .sqrt();
                let den = (c_eff[0][0].powi(2) + c_eff[1][1].powi(2) + c_eff[2][2].powi(2)).sqrt();
                let rel_err = num / den;
                *res_w.lock().unwrap() = (nbonds, c_diag[2], rel_err, f_max);
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let out = *res.lock().unwrap();
        out
    };

    let (nb_none, _c33_none, err_none, f_none) = run_case("none");
    let (nb_lin, _c33_lin, err_lin, f_lin) = run_case("linear");

    assert!(
        nb_lin > nb_none,
        "linear partial-volume must capture straddling bonds: linear={nb_lin}, none={nb_none}"
    );
    assert!(
        err_lin < err_none,
        "linear partial-volume must reduce continuum diagonal error at m=4.015: linear={err_lin:.4e}, none={err_none:.4e}"
    );
    assert!(
        err_lin < 0.035,
        "linear partial-volume diagonal error at m=4.015 should be < 3.5%, got {err_lin:.4e}"
    );
    assert!(f_none < 1e-9, "none patch residual too large: {f_none:.3e}");
    assert!(f_lin < 1e-9, "linear patch residual too large: {f_lin:.3e}");
}

/// 8. Energy surface correction leaves family-complete interior points at
///    unity (`g = [1, 1, 1]`), preserves global force balance (Newton's third
///    law) and deep-interior patch test, and removes the finite-cross-section
///    surface-softening deficit on an anisotropic bar.
fn energy_surface_correction_removes_finite_cross_section_softening_deficit() {
    let run_bar = |surf_str: &str| -> (f64, f64, f64, f64, f64, f64) {
        // Finite-cross-section anisotropic bar (17 x 17 x 17, dx = 1 mm, delta = 3.015 mm)
        let toml_str = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.022
y_low = -0.005
y_high = 0.022
z_low = -0.005
z_high = 0.022
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0033
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003015

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0, 0.0, 0.0]
max = [0.016, 0.016, 0.016]
spacing = 0.001

[peri_aniso]
partial_volume = "linear"
surface_correction = "{surf_str}"
[[peri_aniso.materials]]
material = "lamina"
direction = [0.8660254037844386, 0.5, 0.0]
law = "smooth"
c_par = 4.0e20
c_perp = 1.0e20

[run]
steps = 1
dt = 0.0
thermo = 1
"#
        );

        let res = Arc::new(Mutex::new((0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64)));
        let res_w = Arc::clone(&res);

        let mut app = build_app_with_toml(&toml_str, false);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  aniso_table: Res<AnisoMaterialTable>,
                  cfg: Res<AnisoConfig>,
                  domain: Res<Domain>| {
                let nlocal = atoms.nlocal() as usize;
                let ref_pos: Vec<[f64; 3]> = {
                    let pd = registry.expect::<PeriAtom>("surf_test");
                    (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
                };
                let map = tag_map(&atoms);
                let deep = {
                    let bond_store = registry.expect::<BondStore>("surf_test");
                    deep_interior_indices(&atoms, &bond_store, &map)
                };
                assert!(!deep.is_empty(), "bar must have deep-interior points");

                let eps = 1e-6;
                let strain = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
                apply_affine(&mut atoms, &ref_pos, strain);

                let bond_store = registry.expect::<BondStore>("surf_test");
                let pd = registry.expect::<PeriAtom>("surf_test");
                let aniso_atom = registry.expect::<PeriAnisoAtom>("surf_test");

                let mut w_deep_sum = 0.0;
                let mut f_deep_max = 0.0f64;
                let mut g_int_err = 0.0f64;
                for &i in &deep {
                    w_deep_sum += aniso_strain_energy_density_on_point_with_options(
                        i,
                        &atoms,
                        &pd,
                        Some(&aniso_atom),
                        &bond_store,
                        &aniso_table,
                        &domain,
                        &map,
                        table.horizon,
                        cfg.partial_volume,
                        cfg.surface_correction,
                    );
                    let f = aniso_force_on_point_with_options(
                        i,
                        &atoms,
                        &pd,
                        Some(&aniso_atom),
                        &bond_store,
                        &aniso_table,
                        &domain,
                        &map,
                        table.horizon,
                        cfg.partial_volume,
                        cfg.surface_correction,
                    );
                    f_deep_max = f_deep_max.max((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt());
                    for &sc in &aniso_atom.surface_correction[i] {
                        g_int_err = g_int_err.max((sc - 1.0).abs());
                    }
                }
                let w_deep = w_deep_sum / deep.len() as f64;

                // Evaluate cross-section average at the mid-span slice (x in [0.005, 0.009])
                // and global force sum across the whole bar.
                let mut w_mid_sum = 0.0;
                let mut n_mid = 0usize;
                let mut f_tot = [0.0f64; 3];
                let mut g_max = 1.0f64;
                for (i, &rp) in ref_pos.iter().enumerate().take(nlocal) {
                    let g = aniso_atom.surface_correction[i];
                    g_max = g_max.max(g[0]).max(g[1]).max(g[2]);
                    let f = aniso_force_on_point_with_options(
                        i,
                        &atoms,
                        &pd,
                        Some(&aniso_atom),
                        &bond_store,
                        &aniso_table,
                        &domain,
                        &map,
                        table.horizon,
                        cfg.partial_volume,
                        cfg.surface_correction,
                    );
                    f_tot[0] += f[0];
                    f_tot[1] += f[1];
                    f_tot[2] += f[2];
                    if rp[0] >= 0.0049 && rp[0] <= 0.0091 {
                        w_mid_sum += aniso_strain_energy_density_on_point_with_options(
                            i,
                            &atoms,
                            &pd,
                            Some(&aniso_atom),
                            &bond_store,
                            &aniso_table,
                            &domain,
                            &map,
                            table.horizon,
                            cfg.partial_volume,
                            cfg.surface_correction,
                        );
                        n_mid += 1;
                    }
                }
                let w_mid = w_mid_sum / n_mid as f64;
                let f_tot_mag = (f_tot[0] * f_tot[0] + f_tot[1] * f_tot[1] + f_tot[2] * f_tot[2]).sqrt();
                let deficit_rel = (w_deep - w_mid) / w_deep;
                *res_w.lock().unwrap() = (w_deep, deficit_rel, g_int_err, g_max, f_deep_max, f_tot_mag);
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let out = *res.lock().unwrap();
        out
    };

    let (w_deep_none, deficit_none, _, _, _, _) = run_bar("none");
    let (w_deep_corr, deficit_corr, g_int_err, g_max, f_deep_max, f_tot_mag) = run_bar("energy");

    // Discrete-bulk reference keeps interior stiffness identical
    assert!(
        (w_deep_corr - w_deep_none).abs() / w_deep_none < 1e-12,
        "interior energy density must be unchanged by discrete-bulk surface correction"
    );
    assert!(
        g_int_err < 1e-12,
        "interior surface-correction factors must be 1.0, max err = {g_int_err:.3e}"
    );
    assert!(
        g_max > 1.5,
        "free-surface corners/faces must receive g > 1.5, got {g_max:.3}"
    );
    // Without correction, the finite cross-section suffers significant surface softening
    assert!(
        deficit_none > 0.07,
        "expected >7% surface-softening deficit without correction, got {:.2}%",
        100.0 * deficit_none
    );
    // With energy surface correction, the deficit is removed to < 2%
    assert!(
        deficit_corr.abs() < 0.02,
        "energy surface correction must remove surface-softening deficit (<2%), got {:.2}% (uncorrected {:.2}%)",
        100.0 * deficit_corr,
        100.0 * deficit_none
    );
    assert!(
        f_deep_max < 1e-9,
        "deep-interior patch test residual too large with surface correction: {f_deep_max:.3e} N"
    );
    assert!(
        f_tot_mag < 1e-8,
        "global force balance (Newton's 3rd law) violated: |sum F| = {f_tot_mag:.3e} N"
    );
}

/// 9. Periodic boundary ghost sync: `aniso_ghost_sync` populates
///    `PeriAnisoAtom::surface_correction` on ghost rows on step 0 so bonds
///    crossing a periodic boundary use valid partner factors rather than `[0, 0, 0]`.
fn periodic_bar_energy_surface_correction_syncs_ghost_factors() {
    let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.012
y_low = -0.005
y_high = 0.019
z_low = -0.005
z_high = 0.019
boundary_x = "periodic"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0033
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003015

[[dev_soil_peri.materials]]
name = "lamina"
youngs_mod = 2.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "lamina"
min = [0.0005, 0.0, 0.0]
max = [0.0115, 0.014, 0.014]
spacing = 0.001

[peri_aniso]
partial_volume = "linear"
surface_correction = "energy"
[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 0.0, 0.0]
law = "smooth"
c_par = 4.0e20
c_perp = 1.0e20

[run]
steps = 1
dt = 0.0
thermo = 1
"#;

    let result = Arc::new(Mutex::new((0usize, 0usize, 0usize)));
    let result_w = Arc::clone(&result);

    let mut app = build_app_with_toml(toml_str, false);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let ntotal = atoms.len();
            let aniso_atom = registry.expect::<PeriAnisoAtom>("ghost_sync_test");
            let mut n_ghosts = 0usize;
            let mut n_valid = 0usize;
            let mut n_amplified = 0usize;
            for &g in &aniso_atom.surface_correction[nlocal..ntotal] {
                n_ghosts += 1;
                if g[0] > 0.0 && g[1] > 0.0 && g[2] > 0.0 {
                    n_valid += 1;
                }
                if g[0] > 1.2 || g[1] > 1.2 || g[2] > 1.2 {
                    n_amplified += 1;
                }
            }
            *result_w.lock().unwrap() = (n_ghosts, n_valid, n_amplified);
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let (n_ghosts, n_valid, n_amplified) = *result.lock().unwrap();
    assert!(n_ghosts > 0, "periodic-x bar must have ghost atoms");
    assert_eq!(
        n_valid, n_ghosts,
        "all {n_ghosts} ghost atoms must have positive surface_correction after aniso_ghost_sync, got {n_valid}"
    );
    assert!(
        n_amplified > 0,
        "free-yz surface ghost atoms must receive g > 1.2"
    );
}

fn spatially_varying_per_point_direction_field_conserves_momentum() {
    use soil_peri_aniso::{
        aniso_force_on_point_with_directions, aniso_strain_energy_density_on_point_with_directions,
        set_direction_field, PeriAnisoAtom,
    };

    let toml_str = base_toml(
        r#"
[peri_aniso]

[[peri_aniso.materials]]
material = "lamina"
direction = [1.0, 0.0, 0.0]
law = "smooth"
c_par = 4.0e20
c_perp = 1.0e20
"#,
        "",
    );

    let result = Arc::new(Mutex::new((0.0_f64, 0.0_f64, 1.0_f64)));
    let sink = Arc::clone(&result);

    let mut app = build_app_with_toml(&toml_str, false);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              aniso_table: Res<AnisoMaterialTable>,
              domain: Res<Domain>| {
            let nlocal = atoms.nlocal() as usize;
            let ref_pos: Vec<[f64; 3]> = {
                let pd = registry.expect::<PeriAtom>("varying_field");
                pd.ref_pos.clone()
            };
            {
                let pd = registry.expect::<PeriAtom>("varying_field");
                let mut aniso_atom = registry.expect_mut::<PeriAnisoAtom>("varying_field");
                set_direction_field(&atoms, &pd, &mut aniso_atom, |p| {
                    let frac = (p[0] / 0.014).clamp(0.0, 1.0);
                    let th = std::f64::consts::FRAC_PI_2 * frac;
                    [th.cos(), 0.0, th.sin()]
                });
            }
            let eps = 1.0e-5;
            apply_affine(
                &mut atoms,
                &ref_pos,
                [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            );
            let map = tag_map(&atoms);
            let bond_store = registry.expect::<BondStore>("varying_field");
            let pd = registry.expect::<PeriAtom>("varying_field");
            let aniso_atom = registry.expect::<PeriAnisoAtom>("varying_field");

            let mut sum_f = [0.0_f64; 3];
            let mut sum_abs = 0.0_f64;
            let mut w_left = 0.0_f64;
            let mut n_left = 0usize;
            let mut w_right = 0.0_f64;
            let mut n_right = 0usize;

            let max_bonds = (0..nlocal)
                .map(|i| bond_store.bonds[i].len())
                .max()
                .unwrap_or(0);

            for i in 0..nlocal {
                let f = aniso_force_on_point_with_directions(
                    i,
                    &atoms,
                    &pd,
                    &bond_store,
                    &aniso_table,
                    Some(&aniso_atom.direction),
                    &domain,
                    &map,
                );
                sum_f[0] += f[0];
                sum_f[1] += f[1];
                sum_f[2] += f[2];
                sum_abs += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();

                if bond_store.bonds[i].len() == max_bonds {
                    let w = aniso_strain_energy_density_on_point_with_directions(
                        i,
                        &atoms,
                        &pd,
                        &bond_store,
                        &aniso_table,
                        Some(&aniso_atom.direction),
                        &domain,
                        &map,
                    );
                    if pd.ref_pos[i][0] < 0.005 {
                        w_left += w;
                        n_left += 1;
                    } else if pd.ref_pos[i][0] > 0.009 {
                        w_right += w;
                        n_right += 1;
                    }
                }
            }

            let net = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
            *sink.lock().unwrap() = (
                w_left / n_left.max(1) as f64,
                w_right / n_right.max(1) as f64,
                net / sum_abs.max(1e-30),
            );
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let (w_left, w_right, rel_mom) = *result.lock().unwrap();
    assert!(
        w_left > w_right * 1.4,
        "left region (d || x) must be stiffer under eps_xx than right region (d || z): w_left={w_left}, w_right={w_right}"
    );
    assert!(
        rel_mom < 1e-12,
        "global Newton 3rd law momentum balance violated: rel_mom={rel_mom:e}"
    );
}

/// Single entry point for this test binary. Every case builds an `App` with
/// `CommunicationPlugin`, so they share one MPI initialize/finalize and run in
/// sequence on one thread; see `common/mpi_session.rs`.
#[test]
fn aniso_integration_cases() {
    mpi_session::run_cases(&[
        ("isotropic_law_matches_peri_bond_force_pointwise", isotropic_law_matches_peri_bond_force_pointwise),
        ("smooth_law_directional_stiffness_and_axis_rotation", smooth_law_directional_stiffness_and_axis_rotation),
        ("fiber_matrix_law_stiffens_aligned_axis", fiber_matrix_law_stiffens_aligned_axis),
        ("oblique_direction_passes_deep_interior_patch_test", oblique_direction_passes_deep_interior_patch_test),
        ("critical_stretch_breakage_updates_damage", critical_stretch_breakage_updates_damage),
        ("multi_material_mixed_aniso_and_isotropic_config", multi_material_mixed_aniso_and_isotropic_config),
        ("partial_volume_linear_improves_continuum_recovery_and_passes_patch_test", partial_volume_linear_improves_continuum_recovery_and_passes_patch_test),
        ("energy_surface_correction_removes_finite_cross_section_softening_deficit", energy_surface_correction_removes_finite_cross_section_softening_deficit),
        ("periodic_bar_energy_surface_correction_syncs_ghost_factors", periodic_bar_energy_surface_correction_syncs_ghost_factors),
        ("spatially_varying_per_point_direction_field_conserves_momentum", spatially_varying_per_point_direction_field_conserves_momentum),
    ]);
}
