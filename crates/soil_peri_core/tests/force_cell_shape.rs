//! The cell shape behind the bond forces is that of the points, not that of the heat flow.
//!
//! A slab one cell thick has cells of volume `dx^3`, while `[peri_thermal] dim = "2d"` conducts heat
//! in its plane. Forces must recover `dx` from the volume in 3-D: read as 2-D cells, `sqrt(dx^3)` is far
//! smaller than `dx`, and the family members beyond the horizon lose their force or are never found.

use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::BondStore;

const DX: f64 = 5.0e-4;
const HORIZON: f64 = 3.0 * DX;
const N: usize = 15;
const E: f64 = 1.0e9;
const EPS: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mechanics {
    Bond,
    State,
    Aniso,
    /// Three cells thick, because a flat family gives this model no force.
    Corr,
}

#[derive(Clone, Copy, Debug)]
struct Slab {
    mechanics: Mechanics,
    heat_dim: usize,
    heat_plugin_first: bool,
    /// Drop every bond within the horizon before the force is computed.
    only_outer: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Outcome {
    /// Reference position and force of each point, by tag.
    points: Vec<([f64; 3], [f64; 3])>,
    bonds: usize,
}

fn run(slab: Slab) -> Outcome {
    let section = match slab.mechanics {
        Mechanics::Bond => "peri_bond",
        Mechanics::State => "peri_state",
        Mechanics::Aniso => "peri_aniso",
        Mechanics::Corr => "peri_corr",
    };
    let layers = if slab.mechanics == Mechanics::Corr { 3 } else { 1 };
    let materials = if slab.mechanics == Mechanics::Aniso {
        "[[peri_aniso.materials]]\nmaterial = \"solid\"\ndirection = [1.0, 0.0, 0.0]\nlaw = \"smooth\"\n\
         c_par = 4.0e20\nc_perp = 1.0e20"
    } else {
        ""
    };
    let (l, pad) = (N as f64 * DX, 8.0 * DX);
    let toml = format!(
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
[neighbor]
skin_fraction = 1.1
bin_size = {bin}
every = 1
sort_every = 0
[dev_soil_peri]
horizon = {HORIZON}
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = {E}
density = 1000.0
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {thickness}]
spacing = {DX}
[{section}]
partial_volume = "linear"
{materials}
[peri_thermal]
dim = {heat_dim}
[run]
steps = 1
dt = 1.0e-14
"#,
        lo = -pad,
        hi = l + pad,
        bin = 1.2 * (HORIZON + 0.5 * DX),
        heat_dim = slab.heat_dim,
        thickness = layers as f64 * DX,
    );
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(SkipPairListPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(SyncTimestepPlugin)
        .add_plugins(VelocityVerletPlugin::new());
    if slab.heat_plugin_first {
        app.add_plugins(PeriThermalPlugin);
    }
    match slab.mechanics {
        Mechanics::Bond => app.add_plugins(BondBasedPlugin),
        Mechanics::State => app.add_plugins(PeriStatePlugin),
        Mechanics::Aniso => app.add_plugins(PeriAnisoPlugin),
        Mechanics::Corr => app.add_plugins(PeriCorrPlugin),
    };
    if !slab.heat_plugin_first {
        app.add_plugins(PeriThermalPlugin);
    }
    match slab.mechanics {
        Mechanics::Bond => _ = app.add_plugins(PeriBondThermoMechPlugin),
        Mechanics::State => _ = app.add_plugins(PeriThermoMechPlugin),
        Mechanics::Aniso | Mechanics::Corr => {}
    }
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            for x in atoms.pos.iter_mut() {
                x[0] *= 1.0 + EPS;
                x[1] *= 1.0 + EPS;
            }
            if slab.only_outer {
                let mut store = registry.expect_mut::<BondStore>("keep_outer");
                for bonds in &mut store.bonds {
                    bonds.retain(|bond| bond.r0 > HORIZON * (1.0 + 1.0e-9));
                }
            }
        })
        .before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );
    let out = Arc::new(Mutex::new(Outcome::default()));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("collect");
            let store = registry.expect::<BondStore>("collect");
            let n = atoms.nlocal() as usize;
            let mut rows: Vec<usize> = (0..n).collect();
            rows.sort_by_key(|&i| atoms.tag[i]);
            for &i in &rows {
                assert!((pd.volume[i] - DX.powi(3)).abs() < 1.0e-12 * DX.powi(3));
            }
            *sink.lock().unwrap() = Outcome {
                points: rows
                    .iter()
                    .map(|&i| (pd.ref_pos[i], atoms.force[i]))
                    .collect(),
                bonds: store.bonds[..n].iter().map(Vec::len).sum(),
            };
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let outcome = out.lock().unwrap().clone();
    assert_eq!(outcome.points.len(), N * N * layers);
    outcome
}

/// Bond-based force of the members beyond the horizon under a uniform stretch, from the cell size `DX` alone.
fn outer_force(points: &[([f64; 3], [f64; 3])], i: usize) -> ([f64; 3], usize) {
    let bulk = 2.0 * E / 3.0;
    let c = 18.0 * bulk / (std::f64::consts::PI * HORIZON.powi(4));
    let volume = DX.powi(3);
    let (mut force, mut members) = ([0.0; 3], 0);
    for (j, (xj, _)) in points.iter().enumerate() {
        let d = [xj[0] - points[i].0[0], xj[1] - points[i].0[1]];
        let r = d[0].hypot(d[1]);
        let inside = (HORIZON + 0.5 * DX - r) / DX;
        if j == i || r <= HORIZON * (1.0 + 1.0e-9) || inside <= 0.0 {
            continue;
        }
        members += 1;
        for k in 0..2 {
            force[k] += c * EPS * volume * inside * volume * d[k] / r;
        }
    }
    (force, members)
}

fn check_outer_bonds(heat_plugin_first: bool) {
    let slab = Slab {
        mechanics: Mechanics::Bond,
        heat_dim: 2,
        heat_plugin_first,
        only_outer: true,
    };
    let got = run(slab);
    let mut members = 0;
    let mut largest = 0.0f64;
    for i in 0..got.points.len() {
        let (want, n) = outer_force(&got.points, i);
        members += n;
        let scale =
            18.0 * (2.0 * E / 3.0) / (std::f64::consts::PI * HORIZON.powi(4)) * EPS * DX.powi(6);
        for k in 0..3 {
            let error = (got.points[i].1[k] - want[k]).abs() / scale;
            assert!(
                error < 1.0e-6,
                "point {i} axis {k}: force {:e}, expected {:e} from cells of width {DX:e}",
                got.points[i].1[k],
                want[k]
            );
        }
        largest = largest.max(want[0].abs() / scale);
    }
    assert!(
        largest > 0.5,
        "the outer bonds of a corner must pull: {largest}"
    );
    assert_eq!(got.bonds, members, "family members beyond the horizon");
}

fn outer_bonds_keep_their_force_with_2d_heat() {
    check_outer_bonds(false);
}

fn outer_bonds_keep_their_force_with_the_heat_plugin_first() {
    check_outer_bonds(true);
}

/// Neither the heat dimension nor the plugin order may change a force of the unheated slab.
fn heat_settings_do_not_change_forces() {
    for mechanics in [Mechanics::Bond, Mechanics::State, Mechanics::Aniso, Mechanics::Corr] {
        let slab = Slab {
            mechanics,
            heat_dim: 3,
            heat_plugin_first: false,
            only_outer: false,
        };
        let reference = run(slab);
        for (heat_dim, heat_plugin_first) in
            [(2, false), (2, true), (3, true), (1, false), (1, true)]
        {
            let other = run(Slab {
                heat_dim,
                heat_plugin_first,
                ..slab
            });
            assert!(
                other == reference,
                "{mechanics:?}, heat dim = {heat_dim}, heat plugin first = {heat_plugin_first}: \
                 {} bonds instead of {}, or other forces",
                other.bonds,
                reference.bonds
            );
        }
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        outer_bonds_keep_their_force_with_2d_heat,
        outer_bonds_keep_their_force_with_the_heat_plugin_first,
        heat_settings_do_not_change_forces,
    ]);
}
