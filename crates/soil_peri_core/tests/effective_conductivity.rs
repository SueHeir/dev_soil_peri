//! Effective conductivity of every default plugin group that conducts heat.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_peri_atom::PartialVolumeScheme;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const DELTA: f64 = 3.015 * DX;
const N: usize = 13;
const K: f64 = 50.0;
const RHO_C: f64 = 2.0e6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    Thermal,
    ThermoMech,
    BondThermoMech,
}

/// One plugin group at one partial-volume setting.
#[derive(Clone, Copy, Debug)]
struct Case {
    group: Group,
    section: &'static str,
    scheme: PartialVolumeScheme,
}

const CASES: [Case; 5] = [
    Case {
        group: Group::Thermal,
        section: "",
        scheme: PartialVolumeScheme::None,
    },
    Case {
        group: Group::ThermoMech,
        section: "[peri_state]",
        scheme: PartialVolumeScheme::Linear,
    },
    Case {
        group: Group::ThermoMech,
        section: "[peri_state]\npartial_volume = \"none\"",
        scheme: PartialVolumeScheme::None,
    },
    Case {
        group: Group::BondThermoMech,
        section: "[peri_bond]",
        scheme: PartialVolumeScheme::None,
    },
    Case {
        group: Group::BondThermoMech,
        section: "[peri_bond]\npartial_volume = \"linear\"",
        scheme: PartialVolumeScheme::Linear,
    },
];

fn config(case: Case, dim: usize, thermal: &str, run: &str) -> String {
    let extent = |active: bool| if active { N as f64 * DX } else { DX };
    let hi = [extent(true), extent(dim >= 2), extent(dim >= 3)];
    let pad = 6.0 * DX;
    let section = if case.section.is_empty() {
        String::new()
    } else {
        format!("{}\ndim = {dim}", case.section)
    };
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {lo}
x_high = {}
y_low = {lo}
y_high = {}
z_low = {lo}
z_high = {}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {DELTA}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{}, {}, {}]
spacing = {DX}
dim = {dim}

{section}

[peri_thermal]
dim = {dim}
conductivity = {K}
heat_capacity = {RHO_C}
{thermal}

{run}
"#,
        hi[0] + pad,
        hi[1] + pad,
        hi[2] + pad,
        1.2 * DELTA,
        hi[0],
        hi[1],
        hi[2],
        lo = -pad,
    )
}

const ONE_STEP: &str = "[run]\nsteps = 1\ndt = 1.0e-9";

/// The case's app; in 1-D it holds the group's family settings and conduction without its mechanics.
fn app(case: Case, dim: usize, toml: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin);
    if dim == 1 && case.group != Group::Thermal {
        app.add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(SyncTimestepPlugin);
        if case.group == Group::ThermoMech {
            app.add_plugins(PeriStateDataPlugin);
        } else {
            Config::load::<BondConfig>(&mut app, "peri_bond");
        }
        app.add_plugins(PeriThermalPlugin);
        return app;
    }
    match case.group {
        Group::Thermal => app.add_plugins(ThermalDefaultPlugins),
        Group::ThermoMech => app.add_plugins(ThermoMechDefaultPlugins),
        Group::BondThermoMech => app.add_plugins(BondThermoMechDefaultPlugins),
    };
    app
}

/// Linear or bare quadrature weight, written out independently of the library.
fn weight(scheme: PartialVolumeScheme, r: f64) -> f64 {
    match scheme {
        PartialVolumeScheme::None => f64::from(u8::from(r <= DELTA)),
        PartialVolumeScheme::Linear => ((DELTA + 0.5 * DX - r) / DX).clamp(0.0, 1.0),
    }
}

fn center(ref_pos: &[[f64; 3]]) -> usize {
    let n = ref_pos.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| ref_pos.iter().map(|x| x[k]).sum::<f64>() / n);
    let dist2 = |x: &[f64; 3]| (0..3).map(|k| (x[k] - mean[k]).powi(2)).sum::<f64>();
    (0..ref_pos.len())
        .min_by(|&a, &b| dist2(&ref_pos[a]).total_cmp(&dist2(&ref_pos[b])))
        .unwrap()
}

/// Library and brute-force values of the three thermal sums on one lattice.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    k_eff: f64,
    k_eff_ref: f64,
    flux: f64,
    flux_ref: f64,
    stable_dt: f64,
    stable_dt_ref: f64,
}

/// Evaluates `T = x²` at the centre point, whose classical rate is `2k`.
fn thermal_sums(case: Case, dim: usize, thermal: &str, k_axis: f64) -> Sums {
    let mut app = app(case, dim, &config(case, dim, thermal, ONE_STEP));
    let out = Arc::new(Mutex::new(Sums::default()));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<ThermalConfig>,
              domain: Res<Domain>| {
            let n = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("thermal_sums");
            let bonds = registry.expect::<BondStore>("thermal_sums");
            let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_sums");
            for i in 0..n {
                th.temperature[i] = pd.ref_pos[i][0].powi(2);
            }
            let map = ThermalTagIndex::build(&atoms);
            compute_heat_rates(&atoms, &pd, &mut th, &bonds, &table, &cfg, &domain, &map);
            let c = center(&pd.ref_pos[..n]);
            let cut = pd.ref_pos[c][0] + 0.5 * DX;

            let pi = std::f64::consts::PI;
            let (kappa, volume) = match dim {
                1 => (2.0 * K / DELTA.powi(2), DX),
                2 => (6.0 * K / (pi * DELTA.powi(3)), DX.powi(2)),
                _ => (6.0 * K / (pi * DELTA.powi(4)), DX.powi(3)),
            };
            let (mut rate, mut flux, mut max_sum) = (0.0, 0.0, 0.0f64);
            for i in 0..n {
                let mut sum = 0.0;
                for j in (0..n).filter(|&j| j != i) {
                    let r = (0..3)
                        .map(|a| (pd.ref_pos[j][a] - pd.ref_pos[i][a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let g = kappa * weight(case.scheme, r) * volume / r;
                    let dt = th.temperature[j] - th.temperature[i];
                    sum += g;
                    if i == c {
                        rate += g * dt;
                    }
                    if pd.ref_pos[i][0] < cut && pd.ref_pos[j][0] > cut {
                        flux -= volume * g * dt;
                    }
                }
                max_sum = max_sum.max(sum);
            }
            *sink.lock().unwrap() = Sums {
                k_eff: th.heat_rate[c] / (2.0 * k_axis),
                k_eff_ref: rate / (2.0 * K),
                flux: plane_crossing_heat_flux(
                    0, cut, &atoms, &pd, &th, &bonds, &table, &cfg, &map,
                ),
                flux_ref: flux,
                stable_dt: compute_min_stable_dt(
                    &atoms, &pd, &th, &bonds, &table, &cfg, &domain, &map,
                ),
                stable_dt_ref: RHO_C / max_sum,
            };
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let sums = *out.lock().unwrap();
    sums
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol * expected.abs(),
        "{what}: {actual} vs {expected}"
    );
}

/// Every thermal sum matches an independent weighted lattice sum, and weighted groups recover `k`.
fn thermal_sums_use_the_family_weights() {
    let mut failures = Vec::new();
    for case in CASES {
        for dim in [1, 2, 3] {
            let s = thermal_sums(case, dim, "surface_correction = false", K);
            eprintln!(
                "{:?} {:?} dim={dim}: k_eff/k = {:.4}, flux ratio = {:.4}, stable dt ratio = {:.4}",
                case.group,
                case.scheme,
                s.k_eff,
                s.flux / s.flux_ref,
                s.stable_dt / s.stable_dt_ref
            );
            let weighted = case.scheme == PartialVolumeScheme::Linear;
            if (s.k_eff - s.k_eff_ref).abs() > 1.0e-9
                || (s.flux / s.flux_ref - 1.0).abs() > 1.0e-9
                || (s.stable_dt / s.stable_dt_ref - 1.0).abs() > 1.0e-9
                || (weighted && (s.k_eff - 1.0).abs() > 0.06)
            {
                failures.push(format!("{case:?} dim={dim}: {s:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Surface-corrected conduction recovers `k` exactly in the interior, so nothing is corrected twice.
fn surface_corrected_interior_recovers_k() {
    for case in CASES {
        for dim in [1, 2, 3] {
            let s = thermal_sums(case, dim, "surface_correction = true", K);
            assert_close(s.k_eff, 1.0, 1.0e-9, &format!("{case:?} dim={dim}"));
        }
    }
}

/// The orthotropic path carries the same weights as the isotropic one.
fn orthotropic_conduction_uses_the_family_weights() {
    for case in CASES {
        let iso = thermal_sums(case, 3, "surface_correction = false", K);
        let equal = thermal_sums(
            case,
            3,
            "surface_correction = false\nconductivity_ortho = [50.0, 50.0, 50.0]",
            K,
        );
        assert_close(equal.k_eff, iso.k_eff_ref, 1.0e-9, "orthotropic k_eff");
        assert_close(equal.flux, iso.flux_ref, 1.0e-9, "orthotropic plane flux");
        assert_close(
            equal.stable_dt,
            iso.stable_dt_ref,
            1.0e-9,
            "orthotropic stable dt",
        );
        let corrected = thermal_sums(
            case,
            3,
            "surface_correction = true\nconductivity_ortho = [80.0, 50.0, 20.0]",
            80.0,
        );
        assert_close(corrected.k_eff, 1.0, 1.0e-9, "corrected orthotropic k_x");
    }
}

/// Every bond-based inelastic force path applies the family's weights.
fn bond_thermal_force_paths_agree_on_a_weighted_family() {
    let case = CASES[4];
    let thermal = "surface_correction = false\nthermal_expansion = 1.0e-5\ninitial_temperature = 400.0\nreference_temperature = 300.0";
    let mut app = app(case, 3, &config(case, 3, thermal, ONE_STEP));
    let checked = Arc::new(Mutex::new(0usize));
    let sink = Arc::clone(&checked);
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<ThermalConfig>,
              domain: Res<Domain>| {
            let n = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("bond_paths");
            let mut bonds = registry.expect_mut::<BondStore>("bond_paths");
            let th = registry.expect::<PeriThermalAtom>("bond_paths");
            let map = ThermalTagIndex::build(&atoms);
            let mut scale = 0.0f64;
            let mut worst = 0.0f64;
            for i in 0..n {
                let (reference, _) =
                    thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume(
                        i,
                        &atoms,
                        &pd,
                        &th,
                        &mut bonds.bonds[i],
                        &table,
                        &cfg,
                        case.scheme,
                        &domain,
                        &map,
                    );
                let (default_scheme, _) =
                    soil_peri_core::soil_peri_thermal::thermo_bond_force_and_breakage_on_point_in_domain(
                        i, &atoms, &pd, &th, &mut bonds.bonds[i], &table, &cfg, &domain, &map,
                    );
                let single =
                    thermo_bond_force_on_point(i, &atoms, &pd, &th, &bonds, &table, &cfg, &map);
                let additive =
                    bond_thermal_force_on_point(i, &atoms, &pd, &th, &bonds, &table, &cfg, &map);
                for a in 0..3 {
                    scale = scale.max(reference[a].abs());
                    for f in [default_scheme[a], single[a], additive[a]] {
                        worst = worst.max((f - reference[a]).abs());
                    }
                }
            }
            assert!(scale > 0.0 && worst <= 1.0e-6 * scale, "{worst} vs {scale}");
            *sink.lock().unwrap() = n;
        },
        ParticleSimScheduleSet::PreForce,
    );
    app.start();
    assert_eq!(*checked.lock().unwrap(), N * N * N);
}

/// Net heat exchanged, over the total, by two touching lattices of spacing `DX` and `1.5 * DX`.
fn mixed_spacing_imbalance(case: Case, thermal: &str) -> f64 {
    let two_lattices = format!(
        "min = [0.0, 0.0, 0.0]\nmax = [{a}, {b}, {b}]\nspacing = {DX}\n\n\
         [[dev_soil_peri.lattice]]\nmaterial = \"solid\"\n\
         min = [{a}, 0.0, 0.0]\nmax = [{b}, {b}, {b}]\nspacing = {}",
        1.5 * DX,
        a = 6.0 * DX,
        b = 12.0 * DX,
    );
    let one_lattice = config(case, 3, thermal, ONE_STEP);
    let start = one_lattice.find("min = [").unwrap();
    let end = one_lattice.find("dim = 3").unwrap();
    let toml = format!(
        "{}{two_lattices}\n{}",
        &one_lattice[..start],
        &one_lattice[end..]
    );
    let mut app = app(case, 3, &toml);
    app.add_update_system(
        (|registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("mixed_spacing");
            let mut th = registry.expect_mut::<PeriThermalAtom>("mixed_spacing");
            for (t, x) in th.temperature.iter_mut().zip(&pd.ref_pos) {
                *t = 300.0 + 1.0e6 * x[0] * x[0] + 3.0e3 * x[1];
            }
        })
        .before("peri_thermal_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    let out = Arc::new(Mutex::new(f64::NAN));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("mixed_spacing");
            let th = registry.expect::<PeriThermalAtom>("mixed_spacing");
            let (mut net, mut gross) = (0.0, 0.0);
            for i in 0..atoms.nlocal() as usize {
                let heat = pd.volume[i] * th.heat_rate[i];
                net += heat;
                gross += heat.abs();
            }
            *sink.lock().unwrap() = net / gross;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let imbalance = *out.lock().unwrap();
    imbalance
}

/// Lattices of different spacing exchange heat without creating any.
fn mixed_spacing_conserves_heat() {
    let mut failures = Vec::new();
    for case in CASES.into_iter().filter(|c| c.group != Group::Thermal) {
        for thermal in [
            "surface_correction = false",
            "surface_correction = true",
            "surface_correction = false\nconductivity_ortho = [80.0, 50.0, 20.0]",
        ] {
            let imbalance = mixed_spacing_imbalance(case, thermal);
            eprintln!("{case:?} {thermal:?}: {imbalance:.3e}");
            if imbalance.is_nan() || imbalance.abs() > 1.0e-13 {
                failures.push(format!("{case:?} {thermal:?}: {imbalance:.3e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

type ThermalRow = (u32, f64, [f64; 3]);

/// Runs a body that is cut and stretched in its second step, returning rows sorted by tag.
fn cut_and_stretched_run(steps: usize, restart: &str, dir: &Path) -> Vec<ThermalRow> {
    let case = CASES[1];
    let run = format!("[restart]\n{restart}\n\n[run]\nsteps = {steps}\ndt = 1.0e-10");
    let thermal = "surface_correction = true\ndt = 1.0e-3";
    let mut app = app(case, 2, &config(case, 2, thermal, &run));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(PrintPlugin);
    let rows = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&rows);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, run: Res<RunState>, registry: Res<AtomDataRegistry>| {
            let n = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("cut_run");
            let mut th = registry.expect_mut::<PeriThermalAtom>("cut_run");
            let mid = 0.5 * N as f64 * DX + 0.1 * DX;
            if run.total_cycle == 0 {
                for i in 0..n {
                    th.temperature[i] = 300.0 + 1.0e4 * pd.ref_pos[i][0];
                }
            }
            if run.total_cycle == 1 {
                let map = tag_index_map(&atoms);
                let mut bonds = registry.expect_mut::<BondStore>("cut_run");
                introduce_notch(
                    &atoms,
                    &mut pd,
                    &mut bonds,
                    &PlanarNotch::y_edge(mid, 1.0),
                    &map,
                );
            }
            for i in 0..n {
                atoms.vel[i] = [0.0; 3];
                if run.total_cycle >= 1 {
                    atoms.pos[i][0] = 1.02 * pd.ref_pos[i][0];
                }
            }
            let mut out: Vec<ThermalRow> = (0..n)
                .map(|i| (atoms.tag[i], th.temperature[i], th.surface_correction[i]))
                .collect();
            out.sort_by_key(|row| row.0);
            *sink.lock().unwrap() = out;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let out = std::mem::take(&mut *rows.lock().unwrap());
    out
}

/// A restarted run keeps the surface correction of the uncracked, undeformed body.
fn restart_keeps_the_reference_surface_correction() {
    let dir = std::env::temp_dir().join(format!("peri_thermal_restart_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let whole = cut_and_stretched_run(6, "interval = 0", &dir);
    cut_and_stretched_run(4, "interval = 3", &dir);
    let resumed = cut_and_stretched_run(2, "read = true", &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(whole.len(), N * N);
    assert_eq!(whole, resumed);
}

/// How a checkpoint's stored surface correction differs from the one the current code writes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stored {
    Current,
    /// Unweighted factors of the whole family, with no rule recorded.
    Unweighted,
    /// Unweighted factors of a family that was cut before the factors were computed.
    UnweightedCutFamily,
    /// Factors that no rule explains, with no rule recorded.
    Unexplained,
}

/// One checkpoint to write and resume.
#[derive(Clone, Copy, Debug)]
struct Checkpoint {
    dim: usize,
    thermal: &'static str,
    cut: bool,
    stored: Stored,
    write_corrected: bool,
    resume_corrected: bool,
}

const PLAIN: Checkpoint = Checkpoint {
    dim: 2,
    thermal: "",
    cut: false,
    stored: Stored::Current,
    write_corrected: true,
    resume_corrected: true,
};

/// Unweighted correction factors of point `i`, as written before conduction used the weights.
fn unweighted_factors(
    i: usize,
    dim: usize,
    pd: &PeriAtom,
    bonds: &BondStore,
    map: &TagIndex,
    intact_only: bool,
) -> [f64; 3] {
    use soil_peri_core::soil_peri_thermal::{boundary::correction_factors, kernel};
    let kernel_dim = [ThermalDim::One, ThermalDim::Two, ThermalDim::Three][dim - 1];
    let geom: Vec<([f64; 3], f64)> = bonds.bonds[i]
        .iter()
        .filter(|bond| !intact_only || bond.bond_type != BOND_BROKEN)
        .map(|bond| {
            let j = map.get(bond.partner_tag).unwrap();
            let xi = std::array::from_fn(|a| pd.ref_pos[j][a] - pd.ref_pos[i][a]);
            (xi, pd.volume[j])
        })
        .collect();
    correction_factors(
        1.0,
        kernel::micro_conductivity(1.0, DELTA, kernel_dim),
        &geom,
    )
}

fn checkpoint_app(
    run: Checkpoint,
    corrected: bool,
    restart: &str,
    steps: usize,
    dir: &Path,
) -> App {
    let case = CASES[1];
    let thermal = format!("surface_correction = {corrected}\n{}", run.thermal);
    let stages = format!("[restart]\n{restart}\n\n[run]\nsteps = {steps}\ndt = 1.0e-10");
    let mut app = app(case, run.dim, &config(case, run.dim, &thermal, &stages));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(PrintPlugin);
    app
}

type Factors = Vec<(u32, [f64; 3], [f64; 3])>;

fn factors(atoms: &Atom, th: &PeriThermalAtom) -> Factors {
    let mut rows: Factors = (0..atoms.nlocal() as usize)
        .map(|i| {
            let (f, s) = (th.surface_correction[i], th.surface_correction_shear[i]);
            (atoms.tag[i], f, s)
        })
        .collect();
    rows.sort_by_key(|row| row.0);
    rows
}

/// Writes a checkpoint and resumes it, returning the resumed factors or the panic message.
fn resumed_factors(run: Checkpoint, dir: &Path) -> Result<Factors, String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut app = checkpoint_app(run, run.write_corrected, "interval = 1", 2, dir);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, step: Res<RunState>, registry: Res<AtomDataRegistry>| {
            if step.total_cycle != 1 {
                return;
            }
            let n = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("checkpoint");
            let mut th = registry.expect_mut::<PeriThermalAtom>("checkpoint");
            let mut bonds = registry.expect_mut::<BondStore>("checkpoint");
            let map = tag_index_map(&atoms);
            if run.cut {
                let mid = 0.5 * N as f64 * DX + 0.1 * DX;
                let notch = PlanarNotch::y_edge(mid, 1.0);
                introduce_notch(&atoms, &mut pd, &mut bonds, &notch, &map);
            }
            for i in 0..n {
                atoms.vel[i] = [0.0; 3];
                atoms.pos[i][0] = 1.02 * pd.ref_pos[i][0];
                if run.stored == Stored::Current {
                    continue;
                }
                th.correction_rule[i] = 0.0;
                if run.write_corrected {
                    let intact_only = run.stored == Stored::UnweightedCutFamily;
                    let mut f = unweighted_factors(i, run.dim, &pd, &bonds, &map, intact_only);
                    if run.stored == Stored::Unexplained && atoms.tag[i] == 7 {
                        f[0] *= 1.001;
                    }
                    th.surface_correction[i] = f;
                }
            }
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();

    let mut app = checkpoint_app(run, run.resume_corrected, "read = true", 1, dir);
    let out = Arc::new(Mutex::new(Factors::new()));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            *sink.lock().unwrap() = factors(&atoms, &registry.expect("resumed"));
        },
        ParticleSimScheduleSet::PostForce,
    );
    let outcome = catch_unwind(AssertUnwindSafe(|| app.start()));
    std::fs::remove_dir_all(dir).unwrap();
    outcome.map_err(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default()
    })?;
    let rows = std::mem::take(&mut *out.lock().unwrap());
    Ok(rows)
}

/// Factors the current code computes at step 0, for a family cut beforehand or a whole one.
fn fresh_factors(run: Checkpoint, dir: &Path) -> Factors {
    let mut app = checkpoint_app(run, run.resume_corrected, "interval = 0", 1, dir);
    if run.stored == Stored::UnweightedCutFamily {
        app.add_update_system(
            (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let mut pd = registry.expect_mut::<PeriAtom>("fresh");
                let mut bonds = registry.expect_mut::<BondStore>("fresh");
                let mid = 0.5 * N as f64 * DX + 0.1 * DX;
                let notch = PlanarNotch::y_edge(mid, 1.0);
                introduce_notch(&atoms, &mut pd, &mut bonds, &notch, &tag_index_map(&atoms));
            })
            .after("peri_state_build_families")
            .before("peri_thermal_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
    let out = Arc::new(Mutex::new(Factors::new()));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            *sink.lock().unwrap() = factors(&atoms, &registry.expect("fresh"));
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let rows = std::mem::take(&mut *out.lock().unwrap());
    rows
}

/// A checkpoint whose factors follow another rule resumes with exactly the factors of a new run.
fn older_checkpoints_resume_with_the_current_correction() {
    const COLLAR: &str = "[[peri_thermal.fixed_layers]]\naxis = 0\nside = \"low\"\n\
                          face = 0.003\ndepth = 0.003\nvalue = 300.0\nmode = \"constant\"";
    let dir = std::env::temp_dir().join(format!("peri_older_checkpoint_{}", std::process::id()));
    let old = Checkpoint {
        stored: Stored::Unweighted,
        ..PLAIN
    };
    let cases = [
        PLAIN,
        old,
        Checkpoint { cut: true, ..old },
        Checkpoint {
            dim: 3,
            cut: true,
            ..old
        },
        Checkpoint {
            cut: true,
            thermal: COLLAR,
            ..old
        },
        Checkpoint {
            cut: true,
            stored: Stored::UnweightedCutFamily,
            ..PLAIN
        },
        Checkpoint {
            write_corrected: false,
            ..old
        },
        Checkpoint {
            write_corrected: false,
            ..PLAIN
        },
        Checkpoint {
            cut: true,
            resume_corrected: false,
            ..old
        },
        Checkpoint {
            cut: true,
            resume_corrected: false,
            ..PLAIN
        },
    ];
    let mut failures = Vec::new();
    for run in cases {
        let expected = fresh_factors(run, &dir);
        match resumed_factors(run, &dir) {
            Ok(rows) if rows == expected && !rows.is_empty() => {}
            Ok(rows) => {
                let worst = rows
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a.1[0] / b.1[0] - 1.0).abs())
                    .fold(0.0, f64::max);
                failures.push(format!("{run:?}: factors off by up to {worst:.3}"));
            }
            Err(message) => failures.push(format!("{run:?}: {message}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A checkpoint whose reference family is unknown stops the run instead of resuming.
fn unresolvable_checkpoints_stop() {
    let dir = std::env::temp_dir().join(format!("peri_stop_checkpoint_{}", std::process::id()));
    let unexplained = Checkpoint {
        stored: Stored::Unexplained,
        ..PLAIN
    };
    let uncorrected_then_cut = Checkpoint {
        cut: true,
        write_corrected: false,
        ..PLAIN
    };
    for run in [unexplained, uncorrected_then_cut] {
        let message = resumed_factors(run, &dir).expect_err("must not resume");
        assert!(
            message.contains("cannot resume this checkpoint")
                && message.contains("restart from step 0"),
            "{run:?}: {message:?}"
        );
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        thermal_sums_use_the_family_weights,
        surface_corrected_interior_recovers_k,
        orthotropic_conduction_uses_the_family_weights,
        bond_thermal_force_paths_agree_on_a_weighted_family,
        mixed_spacing_conserves_heat,
        restart_keeps_the_reference_surface_correction,
        older_checkpoints_resume_with_the_current_correction,
        unresolvable_checkpoints_stop,
    ]);
}
