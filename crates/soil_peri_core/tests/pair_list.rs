//! The default groups leave out SOIL's pair list without changing any result.

use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Neighbor;

/// Reads the pair list and says so.
struct PairReader;

impl Plugin for PairReader {
    fn requires(&self) -> Vec<&str> {
        vec!["neighbor_list"]
    }

    fn build(&self, app: &mut App) {
        app.add_update_system(
            |atoms: Res<Atom>, neighbor: Res<Neighbor>| {
                assert!(neighbor.pairs(atoms.nlocal() as usize).next().is_some());
            },
            ParticleSimScheduleSet::Force,
        );
    }
}

const GROUPS: [&str; 8] = [
    "bond",
    "state",
    "aniso",
    "thermal",
    "thermo_mech",
    "bond_thermo_mech",
    "corr",
    "poro",
];

fn add_group(app: &mut App, group: &str) {
    match group {
        "bond" => app.add_plugins(BondBasedDefaultPlugins),
        "state" => app.add_plugins(StateBasedDefaultPlugins),
        "aniso" => app.add_plugins(AnisoBondBasedDefaultPlugins),
        "thermal" => app.add_plugins(ThermalDefaultPlugins),
        "thermo_mech" => app.add_plugins(ThermoMechDefaultPlugins),
        "bond_thermo_mech" => app.add_plugins(BondThermoMechDefaultPlugins),
        "corr" => app.add_plugins(CorrespondenceDefaultPlugins),
        "poro" => app.add_plugins(PoroelasticDefaultPlugins),
        other => panic!("unknown group {other}"),
    };
}

const CONFIG: &str = r#"
[domain]
x_low = 0.0
x_high = 0.008
y_low = 0.0
y_high = 0.008
z_low = -0.004
z_high = 0.012
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.003
every = 3
sort_every = 5

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.008, 0.008, 0.008]
spacing = 0.001
velocity = [60.0, 45.0, 5.0]

[peri_thermal]
heat_capacity = 1.0e6
conductivity = 50.0
thermal_expansion = 1.0e-5
surface_correction = true

[run]
steps = 40
dt = 2.0e-7
"#;

/// Tag, position, velocity, force and temperature of every point, as bits.
type Row = (u32, [[u64; 3]; 3], u64);

#[allow(clippy::unnecessary_cast)]
fn run(group: &str, read_pairs: bool) -> (Vec<Row>, bool) {
    let mut app = App::new();
    app.add_resource(Config::from_str(CONFIG));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin);
    if read_pairs {
        app.add_plugins(PairReader);
    }
    add_group(&mut app, group);
    app.add_setup_system(
        |mut atoms: ResMut<Atom>| {
            for i in 0..atoms.nlocal() as usize {
                let [x, _, z] = atoms.pos[i];
                atoms.vel[i][1] += 2.0 * (x * 800.0).sin();
                atoms.vel[i][2] += 1.0 * (z * 500.0).cos();
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        |atoms: Res<Atom>, step: Res<RunState>, registry: Res<AtomDataRegistry>| {
            if let Some(mut th) = registry.get_mut::<PeriThermalAtom>() {
                if step.total_cycle == 0 {
                    for i in 0..atoms.nlocal() as usize {
                        th.temperature[i] = 300.0 + f64::from(atoms.tag[i] % 13);
                    }
                }
            }
        },
        ParticleSimScheduleSet::PostForce,
    );
    let out = Arc::new(Mutex::new((Vec::new(), false)));
    let sink = Arc::clone(&out);
    app.add_update_system(
        move |atoms: Res<Atom>, neighbor: Res<Neighbor>, registry: Res<AtomDataRegistry>| {
            let th = registry.get::<PeriThermalAtom>();
            let mut rows: Vec<Row> = (0..atoms.nlocal() as usize)
                .map(|i| {
                    let fields = [
                        atoms.pos[i].map(|x| (x as f64).to_bits()),
                        atoms.vel[i].map(|x| (x as f64).to_bits()),
                        atoms.force[i].map(|x| (x as f64).to_bits()),
                    ];
                    let heat = th.as_ref().map_or(0, |th| th.temperature[i].to_bits());
                    (atoms.tag[i], fields, heat)
                })
                .collect();
            rows.sort_unstable();
            *sink.lock().unwrap() = (rows, neighbor.has_pair_list());
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let out = std::mem::take(&mut *out.lock().unwrap());
    out
}

fn every_group_gives_the_same_result_with_and_without_pairs() {
    for group in GROUPS {
        let (bins_only, has_list) = run(group, false);
        assert!(!has_list, "{group} builds the pair list");
        let (with_pairs, has_list) = run(group, true);
        assert!(has_list, "{group} withholds a required pair list");
        assert_eq!(bins_only.len(), 512, "{group}");
        assert!(bins_only == with_pairs, "{group}: results differ");
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        every_group_gives_the_same_result_with_and_without_pairs,
    ]);
}
