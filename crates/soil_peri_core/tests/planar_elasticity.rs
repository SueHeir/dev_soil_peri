//! Elastic response of every mechanical plugin group on 2-D lattices against plane elasticity.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;

const DX: f64 = 1.0e-3;
const E: f64 = 1.0e9;
const NX: usize = 32;
const NY: usize = 16;
const EPS: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    State,
    Bond,
    Aniso,
    Corr,
    Thermo,
    BondThermo,
    Poro,
}

/// One lattice, plugin group and set of extra config lines.
#[derive(Clone, Debug)]
struct Case {
    group: Group,
    dim: usize,
    m: f64,
    nu: f64,
    periodic_y: bool,
    /// Lines of the mechanical section.
    mech: String,
    /// Lines of the coupled section.
    coupled: String,
    /// Lines added to `[dev_soil_peri]`.
    global: String,
    /// Lines added to the material.
    material: String,
    lattice_dim: usize,
    mech_dim: usize,
}

impl Case {
    fn new(group: Group, dim: usize, m: f64, nu: f64) -> Self {
        Case {
            group,
            dim,
            m,
            nu,
            periodic_y: true,
            mech: "partial_volume = \"linear\"\n".to_string(),
            coupled: String::new(),
            global: String::new(),
            material: String::new(),
            lattice_dim: dim,
            mech_dim: dim,
        }
    }

    fn toml(&self) -> String {
        let nz = if self.dim == 3 { NY } else { 1 };
        let (lx, ly, lz) = (NX as f64 * DX, NY as f64 * DX, nz as f64 * DX);
        let pad = 9.0 * DX;
        let (y_low, y_high, by) = if self.periodic_y {
            (0.0, ly, "periodic")
        } else {
            (-pad, ly + pad, "fixed")
        };
        let (z_low, z_high, bz) = if self.dim == 3 {
            (0.0, lz, "periodic")
        } else {
            (-pad, lz + pad, "fixed")
        };
        let (section, coupled) = match self.group {
            Group::State => ("peri_state", String::new()),
            Group::Thermo => ("peri_state", format!("[peri_thermal]\ndim = {}\n{}", self.dim, self.coupled)),
            Group::Poro => {
                let dim = ["one", "two", "three"][self.dim - 1];
                ("peri_state", format!("[peri_poro]\ndim = \"{dim}\"\n{}", self.coupled))
            }
            Group::Bond => ("peri_bond", String::new()),
            Group::BondThermo => ("peri_bond", format!("[peri_thermal]\ndim = {}\n{}", self.dim, self.coupled)),
            Group::Aniso => ("peri_aniso", String::new()),
            Group::Corr => ("peri_corr", String::new()),
        };
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1
[domain]
x_low = {}
x_high = {}
y_low = {y_low}
y_high = {y_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "{by}"
boundary_z = "{bz}"
[neighbor]
skin_fraction = 1.1
bin_size = {}
every = 1
sort_every = 0
[dev_soil_peri]
horizon = {}
{}
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = {E}
poisson_ratio = {}
density = 1000.0
{}
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {DX}
dim = {}
[{section}]
dim = {}
{}
{coupled}
[run]
steps = 1
dt = 1.0e-12
"#,
            -pad,
            lx + pad,
            1.2 * self.m * DX,
            self.m * DX,
            self.global,
            self.nu,
            self.material,
            self.lattice_dim,
            self.mech_dim,
            self.mech,
        )
    }

    /// Response to the in-plane displacement gradient `grad[a][b] = du_a/dx_b`.
    fn respond(&self, grad: [[f64; 2]; 2]) -> Response {
        let mut app = App::new();
        app.add_resource(Config::from_str(&self.toml()));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin);
        match self.group {
            Group::State => app.add_plugins(StateBasedDefaultPlugins),
            Group::Bond => app.add_plugins(BondBasedDefaultPlugins),
            Group::Aniso => app.add_plugins(AnisoBondBasedDefaultPlugins),
            Group::Corr => app.add_plugins(CorrespondenceDefaultPlugins),
            Group::Thermo => app.add_plugins(ThermoMechDefaultPlugins),
            Group::BondThermo => app.add_plugins(BondThermoMechDefaultPlugins),
            Group::Poro => app.add_plugins(PoroelasticDefaultPlugins),
        };
        let mid = [0.5 * NX as f64 * DX, 0.5 * NY as f64 * DX];
        let stretch = move |mut atoms: ResMut<Atom>| {
            for i in 0..atoms.len() {
                let x = [atoms.pos[i][0] - mid[0], atoms.pos[i][1] - mid[1]];
                atoms.pos[i][0] += grad[0][0] * x[0] + grad[0][1] * x[1];
                atoms.pos[i][1] += grad[1][0] * x[0] + grad[1][1] * x[1];
            }
        };
        let set = ParticleSimScheduleSet::PreForce;
        match self.group {
            Group::State | Group::Thermo | Group::Poro => {
                app.add_update_system(stretch.before("peri_state_dilatation"), set)
            }
            Group::Corr => app.add_update_system(stretch.before("peri_corr_kinematics"), set),
            Group::Bond | Group::Aniso | Group::BondThermo => app.add_update_system(stretch, set),
        };
        let out = Arc::new(Mutex::new(Response::default()));
        let sink = Arc::clone(&out);
        let area = NY as f64 * DX * if self.dim == 3 { NY as f64 * DX } else { 1.0 };
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("respond");
                let mut r = Response::default();
                for i in 0..atoms.nlocal() as usize {
                    if pd.ref_pos[i][0] > mid[0] {
                        r.traction[0] -= atoms.force[i][0] / area;
                        r.traction[1] -= atoms.force[i][1] / area;
                    }
                    r.damage = r.damage.max(pd.damage[i]);
                }
                *sink.lock().unwrap() = r;
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let response = *out.lock().unwrap();
        response
    }

    /// Longitudinal and shear stiffness `[C11, G]`.
    fn stiffness(&self) -> [f64; 2] {
        [
            self.respond([[EPS, 0.0], [0.0, 0.0]]).traction[0] / EPS,
            self.respond([[0.0, 0.0], [EPS, 0.0]]).traction[1] / EPS,
        ]
    }

    fn plane_stress(mut self) -> Self {
        self.global += "plane = \"stress\"\n";
        self
    }
}

/// Mean traction across `x = L/2` and the largest damage.
#[derive(Clone, Copy, Debug, Default)]
struct Response {
    traction: [f64; 2],
    damage: f64,
}

/// Bulk and shear modulus of the material.
fn moduli(nu: f64) -> (f64, f64) {
    (E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu)))
}

/// Ratio of the lattice sum of `|xi|` to its integral `2 pi delta^3 / 3` over the horizon disc.
fn disc_quadrature(m: f64) -> f64 {
    let n = m.ceil() as i32 + 1;
    let mut sum = 0.0;
    for ix in -n..=n {
        for iy in -n..=n {
            let r = f64::from(ix * ix + iy * iy).sqrt();
            sum += r * (m + 0.5 - r).clamp(0.0, 1.0);
        }
    }
    sum / (2.0 * std::f64::consts::PI * m.powi(3) / 3.0)
}

fn check(failures: &mut Vec<String>, what: &str, actual: f64, expected: f64, tol: f64) {
    let ratio = actual / expected;
    eprintln!("{what}: {actual:.6e} / {expected:.6e} = {ratio:.4}");
    if (ratio - 1.0).abs() > tol || !ratio.is_finite() {
        failures.push(format!("{what}: ratio {ratio:.4}, tolerance {tol:.1e}"));
    }
}

/// `C11 + G` is free of lattice anisotropy, so the state-based model must match plane elasticity exactly.
fn state_based_stiffness_is_plane_elastic() {
    let mut failures = Vec::new();
    for m in [2.01, 3.01, 4.01, 6.01] {
        for nu in [0.0, 0.25, 0.35] {
            let (k, mu) = moduli(nu);
            let case = Case::new(Group::State, 2, m, nu);
            let [c11, g] = case.stiffness();
            let what = format!("state plane strain m={m} nu={nu}");
            check(&mut failures, &format!("{what} C11+G"), c11 + g, k + 7.0 / 3.0 * mu, 1.0e-4);
            check(&mut failures, &format!("{what} G"), g, mu, 0.06);
            let [c11, g] = case.plane_stress().stiffness();
            let what = format!("state plane stress m={m} nu={nu}");
            let planar_bulk = E / (2.0 * (1.0 - nu));
            check(&mut failures, &format!("{what} C11+G"), c11 + g, planar_bulk + 2.0 * mu, 1.0e-4);
            check(&mut failures, &format!("{what} G"), g, mu, 0.06);
        }
    }
    for influence in ["constant", "linear_decay"] {
        let mut case = Case::new(Group::State, 2, 3.01, 0.35);
        case.mech += &format!("influence = \"{influence}\"\n");
        let [c11, g] = case.stiffness();
        let (k, mu) = moduli(0.35);
        check(&mut failures, influence, c11 + g, k + 7.0 / 3.0 * mu, 1.0e-4);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The analytic weighted volume is the disc integral for every influence function.
fn analytic_weighted_volume_is_planar() {
    let mut failures = Vec::new();
    for influence in ["constant", "inverse_length", "linear_decay"] {
        let mut case = Case::new(Group::State, 2, 6.01, 0.25);
        case.mech += &format!("influence = \"{influence}\"\nweighted_volume = \"analytic\"\n");
        let [c11, g] = case.stiffness();
        check(&mut failures, influence, c11 + g, 1.6 * E, 0.05);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Bond-based tiers recover `nu = 1/4` in plane strain and `nu = 1/3` in plane stress.
fn bond_based_stiffness_is_plane_elastic() {
    let mut failures = Vec::new();
    for group in [Group::Bond, Group::Aniso] {
        for m in [2.01, 3.01, 6.01] {
            let case = Case::new(group, 2, m, 0.25);
            let [c11, g] = case.stiffness();
            let what = format!("{group:?} plane strain m={m}");
            check(&mut failures, &what, c11 + g, 1.6 * E * disc_quadrature(m), 1.0e-4);
            let [c11, g] = case.plane_stress().stiffness();
            let what = format!("{group:?} plane stress m={m}");
            check(&mut failures, &what, c11 + g, 1.5 * E * disc_quadrature(m), 1.0e-4);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

const HEAT: &str = "thermal_expansion = 1.0e-5\ninitial_temperature = 400.0\nreference_temperature = 300.0\nupdate_temperature = false\n";
const THERMAL_STRAIN: f64 = 1.0e-3;

/// A fully constrained heated plate carries the plane thermoelastic stress.
fn constrained_heating_gives_plane_thermal_stress() {
    let mut failures = Vec::new();
    for group in [Group::Thermo, Group::BondThermo] {
        for nu in [0.0, 0.25, 0.35] {
            let mut case = Case::new(group, 2, 3.01, nu);
            case.coupled = HEAT.to_string();
            let (strain, stress) = if group == Group::Thermo {
                (3.0 * moduli(nu).0, E / (1.0 - nu))
            } else {
                (2.0 * E * disc_quadrature(3.01), 1.5 * E * disc_quadrature(3.01))
            };
            let t = case.respond([[0.0; 2]; 2]).traction[0];
            let what = format!("{group:?} heated plane strain nu={nu}");
            check(&mut failures, &what, t, -strain * THERMAL_STRAIN, 1.0e-4);
            let t = case.plane_stress().respond([[0.0; 2]; 2]).traction[0];
            let what = format!("{group:?} heated plane stress nu={nu}");
            check(&mut failures, &what, t, -stress * THERMAL_STRAIN, 1.0e-4);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Free in-plane expansion is stress free and breaks nothing, at `(1 + nu)` times the strain in plane strain.
fn free_heating_is_stress_free() {
    let mut failures = Vec::new();
    for group in [Group::Thermo, Group::BondThermo] {
        for stress in [false, true] {
            let mut case = Case::new(group, 2, 3.01, 0.25);
            case.periodic_y = false;
            case.coupled = HEAT.to_string();
            case.material = format!("critical_stretch = {}\n", 0.1 * THERMAL_STRAIN);
            if stress {
                case = case.plane_stress();
            }
            let growth = THERMAL_STRAIN * if stress { 1.0 } else { 1.25 };
            let r = case.respond([[growth, 0.0], [0.0, growth]]);
            eprintln!("{group:?} free heating, plane stress {stress}: {r:?}");
            if r.traction[0].abs() > 1.0e-6 * E * THERMAL_STRAIN || r.damage > 0.0 {
                failures.push(format!("{group:?} plane stress {stress}: {r:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Uniform pore pressure on a constrained plate carries `-alpha p`.
fn pore_pressure_gives_the_biot_stress() {
    let mut case = Case::new(Group::Poro, 2, 3.01, 0.3);
    case.coupled = "biot_alpha = 0.8\ninitial_pressure = 1.0e5\n".to_string();
    let mut failures = Vec::new();
    let t = case.respond([[0.0; 2]; 2]).traction[0];
    check(&mut failures, "poro", t, -8.0e4, 1.0e-4);
    assert!(failures.is_empty(), "{failures:#?}");
}

fn panic_message(run: impl FnOnce()) -> Option<String> {
    let payload = catch_unwind(AssertUnwindSafe(run)).err()?;
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
}

/// Combinations without a formulation stop with a message that names the cause.
fn unsupported_combinations_are_refused() {
    let mut directional = Case::new(Group::State, 2, 3.01, 0.25);
    directional.mech += "surface_correction = \"directional\"\n";
    let mut lattice = Case::new(Group::Bond, 2, 3.01, 0.25);
    lattice.lattice_dim = 3;
    let mut default_dim = Case::new(Group::State, 2, 3.01, 0.25);
    default_dim.mech_dim = 3;
    let mut line_lattice = Case::new(Group::Bond, 3, 3.01, 0.25);
    line_lattice.lattice_dim = 1;
    let line = |group| (Case::new(group, 1, 3.01, 0.25), "no 1-D mechanics");
    let cases = [
        (directional, "directional"),
        (Case::new(Group::Corr, 2, 3.01, 0.25), "[peri_corr] dim = 2"),
        (Case::new(Group::Corr, 1, 3.01, 0.25), "[peri_corr] dim = 1"),
        line(Group::State),
        line(Group::Bond),
        line(Group::Aniso),
        line(Group::Thermo),
        line(Group::BondThermo),
        line(Group::Poro),
        (line_lattice, "no 1-D mechanics"),
        (Case::new(Group::Poro, 2, 3.01, 0.25).plane_stress(), "plane strain"),
        (Case::new(Group::State, 3, 2.01, 0.25).plane_stress(), "plane = \"stress\""),
        (lattice, "dim = 3"),
        (default_dim, "dim = 2"),
    ];
    let mut failures = Vec::new();
    for (case, expected) in cases {
        let message = panic_message(|| {
            case.respond([[0.0; 2]; 2]);
        });
        if !message.as_deref().is_some_and(|m| m.contains(expected)) {
            failures.push(format!("{:?} expected '{expected}', got {message:?}", case.group));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Correspondence stops on a lattice whose every shape tensor is singular, and accepts two layers.
fn flat_correspondence_lattices_are_refused() {
    let lattice = |cells: [usize; 3]| {
        let old = format!("max = [{}, {}, {}]", NX as f64 * DX, NY as f64 * DX, NY as f64 * DX);
        let new = format!("max = [{}, {}, {}]", cells[0] as f64 * DX, cells[1] as f64 * DX, cells[2] as f64 * DX);
        let toml = Case::new(Group::Corr, 3, 2.01, 0.25).toml();
        assert!(toml.contains(&old));
        toml.replace(&old, &new).replace("\"periodic\"", "\"fixed\"")
    };
    let mut failures = Vec::new();
    for (cells, flat) in [
        ([8, 8, 1], true),
        ([8, 1, 8], true),
        ([8, 1, 1], true),
        ([8, 8, 2], false),
        ([3, 3, 3], false),
    ] {
        let message = panic_message(|| {
            let mut app = App::new();
            app.add_resource(Config::from_str(&lattice(cells)));
            app.add_plugins(CommunicationPlugin)
                .add_plugins(DomainPlugin)
                .add_plugins(NeighborPlugin)
                .add_plugins(GroupPlugin)
                .add_plugins(RunPlugin)
                .add_plugins(CorrespondenceDefaultPlugins);
            app.start();
        });
        let refused = message.as_deref().is_some_and(|m| m.contains("singular"));
        if refused != flat || message.is_some() != flat {
            failures.push(format!("{cells:?}: {message:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A 1-D line without mechanics still diffuses pressure at the rate `2 k / (mu S)` for `p = x²`.
fn pressure_diffuses_on_a_line() {
    let mut line = Case::new(Group::Poro, 1, 3.01, 0.25);
    line.periodic_y = false;
    line.coupled = "storage = 1.0e-9\nviscosity = 1.0e-3\ncouple_dilatation_rate = false\n\
                    [peri_poro.permeability]\nlaw = \"constant\"\nk0 = 1.0e-12\n"
        .to_string();
    let toml = line.toml().replacen(&format!("{}, {DX}]", NY as f64 * DX), &format!("{DX}, {DX}]"), 1);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(SyncTimestepPlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDarcyOnlyPlugin);
    app.add_update_system(
        (|atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let mut poro = registry.expect_mut::<PeriPoroAtom>("line");
            for i in 0..atoms.nlocal() as usize {
                poro.pore_pressure[i] = atoms.pos[i][0].powi(2);
            }
        })
        .before("peri_state_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    let out = Arc::new(Mutex::new((0usize, 0.0f64)));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let n = atoms.nlocal() as usize;
            let poro = registry.expect::<PeriPoroAtom>("line");
            *sink.lock().unwrap() = (n, poro.pressure_rate[n / 2]);
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let (n, rate) = *out.lock().unwrap();
    assert_eq!(n, NX);
    let mut failures = Vec::new();
    check(&mut failures, "1-D pressure rate", rate, 2.0 * 1.0e-12 / (1.0e-3 * 1.0e-9), 1.0e-6);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        state_based_stiffness_is_plane_elastic,
        analytic_weighted_volume_is_planar,
        bond_based_stiffness_is_plane_elastic,
        constrained_heating_gives_plane_thermal_stress,
        free_heating_is_stress_free,
        pore_pressure_gives_the_biot_stress,
        unsupported_combinations_are_refused,
        pressure_diffuses_on_a_line,
        flat_correspondence_lattices_are_refused,
    ]);
}
