//! Bonds across a periodic boundary keep their image under large shear, rotation and migration.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;

const DX: f64 = 1.0e-3;
const NX: usize = 12;
const STEPS: usize = 100;
const DT: f64 = 1.0e-6;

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

const GROUPS: [Group; 7] = [
    Group::State,
    Group::Bond,
    Group::Aniso,
    Group::Corr,
    Group::Thermo,
    Group::BondThermo,
    Group::Poro,
];

/// A block that moves ballistically with a velocity linear in the reference position.
#[derive(Clone, Copy, Debug)]
struct Flow {
    group: Group,
    /// Cells of the block and of the periodic box in y.
    cells: usize,
    width: usize,
    /// Final displacement gradient `du_a/dx_b` in the x-y plane and drift in cells.
    gradient: [[f64; 2]; 2],
    drift: [f64; 2],
}

/// Force on each reference layer in x, divided by the number of points across.
type Layers = Vec<[f64; 3]>;

fn ranks() -> usize {
    std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |v| v.parse().unwrap())
}

impl Flow {
    fn toml(&self) -> String {
        let dim = if self.group == Group::Corr { 3 } else { 2 };
        let section = match self.group {
            Group::State | Group::Thermo | Group::Poro => "peri_state",
            Group::Bond | Group::BondThermo => "peri_bond",
            Group::Aniso => "peri_aniso",
            Group::Corr => "peri_corr",
        };
        let coupled = match self.group {
            Group::Thermo | Group::BondThermo => format!(
                "[peri_thermal]\ndim = {dim}\nthermal_expansion = 1.0e-3\n\
                 initial_temperature = 400.0\nreference_temperature = 300.0\nupdate_temperature = false\n"
            ),
            Group::Poro => {
                "[peri_poro]\ndim = \"two\"\ninitial_pressure = 1.0e8\nupdate_pressure = false\n"
                    .to_string()
            }
            _ => String::new(),
        };
        let block = self.cells as f64 * DX;
        let depth = if dim == 3 { 3.0 * DX } else { DX };
        format!(
            r#"
[comm]
processors_x = {}
processors_y = 1
processors_z = 1
[domain]
x_low = -0.020
x_high = 0.032
y_low = 0.0
y_high = {}
z_low = -0.009
z_high = 0.012
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"
[neighbor]
skin_fraction = 2.0
bin_size = 0.0025
every = 1
[dev_soil_peri]
horizon = 0.00201
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1.0e18
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{}, {block}, {depth}]
spacing = {DX}
dim = {dim}
[{section}]
partial_volume = "linear"
dim = {dim}
{coupled}
[run]
steps = {STEPS}
dt = {DT}
"#,
            ranks(),
            self.width as f64 * DX,
            NX as f64 * DX,
        )
    }

    fn run(&self) -> Layers {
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
        let flow = *self;
        app.add_update_system(
            move |mut atoms: ResMut<Atom>, run: Res<RunState>, registry: Res<AtomDataRegistry>| {
                // The first step builds the families, so the body moves from the second on.
                if run.total_cycle == 0 {
                    return;
                }
                let pd = registry.expect::<PeriAtom>("flow");
                let time = (STEPS - 1) as f64 * DT;
                for i in 0..atoms.nlocal() as usize {
                    let x = [
                        pd.ref_pos[i][0] - 0.5 * NX as f64 * DX,
                        pd.ref_pos[i][1] - 0.5 * flow.cells as f64 * DX,
                    ];
                    for a in 0..2 {
                        let u = flow.gradient[a][0] * x[0]
                            + flow.gradient[a][1] * x[1]
                            + flow.drift[a] * DX;
                        atoms.vel[i][a] = u / time;
                    }
                }
            },
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        let out = Arc::new(Mutex::new(Layers::new()));
        let sink = Arc::clone(&out);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
                let pd = registry.expect::<PeriAtom>("layers");
                let mut layers = vec![[0.0f64; 3]; NX];
                for i in 0..atoms.nlocal() as usize {
                    let layer = &mut layers[(pd.ref_pos[i][0] / DX) as usize];
                    for (sum, force) in layer.iter_mut().zip(atoms.force[i]) {
                        *sum += force / flow.cells as f64;
                    }
                }
                for value in layers.iter_mut().flatten() {
                    *value = comm.all_reduce_sum_f64(*value);
                }
                *sink.lock().unwrap() = layers;
            },
            ParticleSimScheduleSet::PostForce,
        );
        app.start();
        let layers = std::mem::take(&mut *out.lock().unwrap());
        layers
    }

    fn panic_message(&self) -> Option<String> {
        let payload = catch_unwind(AssertUnwindSafe(|| self.run())).err()?;
        Some(payload.downcast_ref::<String>().cloned().unwrap_or_default())
    }
}

fn largest(layers: &Layers) -> f64 {
    layers.iter().flatten().fold(0.0, |m, f| m.max(f.abs()))
}

/// Largest force difference relative to the largest force.
fn difference(a: &Layers, b: &Layers) -> f64 {
    let pairs = a.iter().flatten().zip(b.iter().flatten());
    pairs.fold(0.0, |m: f64, (x, y)| m.max((x - y).abs())) / largest(b)
}

/// A sheared, drifting slab at the narrowest accepted width has the forces of a wide one.
fn shear_and_migration_keep_every_image() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for shear in [0.05, 0.4, 0.6, 0.8, 1.0, -1.0] {
            let slab = |width| Flow {
                group,
                cells: width,
                width,
                gradient: [[0.02, 0.0], [shear, 0.0]],
                drift: [9.0, 23.0],
            };
            let off = difference(&slab(5).run(), &slab(12).run());
            eprintln!("{group:?} shear {shear}: {off:.1e}");
            if off.is_nan() || off > 1.0e-9 {
                failures.push(format!("{group:?} shear {shear}: forces off by {off:.1e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A free block in a periodic box carries the same forces after a rotation.
fn rotation_keeps_every_image() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for degrees in [30.0f64, 90.0, 180.0] {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let stretch = 1.05;
            let block = |sin: f64, cos: f64| Flow {
                group,
                cells: 5,
                width: 24,
                gradient: [[stretch * cos - 1.0, -sin], [stretch * sin, cos - 1.0]],
                drift: [3.0, 31.0],
            };
            let rotated = block(sin, cos).run();
            let back: Layers = rotated
                .iter()
                .map(|f| [cos * f[0] + sin * f[1], cos * f[1] - sin * f[0], f[2]])
                .collect();
            let off = difference(&back, &block(0.0, 1.0).run());
            if off.is_nan() || off > 1.0e-9 {
                failures.push(format!("{group:?} at {degrees} degrees: forces off by {off:.1e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Beyond the deformation at which an image is certain, every rank stops.
fn uncertain_images_stop_every_rank() {
    let mut failures = Vec::new();
    for group in GROUPS {
        let slab = Flow {
            group,
            cells: 5,
            width: 5,
            gradient: [[0.0, 0.0], [2.0, 0.0]],
            drift: [0.0, 7.0],
        };
        let block = Flow {
            cells: 5,
            width: 8,
            gradient: [[-2.0, 0.0], [0.0, -2.0]],
            ..slab
        };
        for flow in [slab, block] {
            let message = flow.panic_message();
            let clear = message
                .as_deref()
                .is_some_and(|m| m.contains("periodic y direction") && m.contains("wider"));
            if !clear {
                failures.push(format!("{flow:?}: {message:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        shear_and_migration_keep_every_image,
        rotation_keeps_every_image,
        uncertain_images_stop_every_rank,
    ]);
}
