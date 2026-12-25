//! Keeps `Atom::dt` equal to the current run stage's `[run] dt`.
//!
//! Integrators read `Atom::dt`, which SOIL initialises to `1.0`. Every default
//! plugin group registers [`SyncTimestepPlugin`], which copies the stage's `dt`
//! at the start of each stage and stops the run if the two later disagree. It also publishes the
//! `dt` each step drifted with as [`StepTimestep`], which heat conduction integrates with.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet, RunConfig, ScheduleSetupSet};
use soil_peri_atom::StepTimestep;

use crate::fire::{FireConfig, FireState};

/// Schedule label for [`sync_timestep`].
pub const SYNC_TIMESTEP_LABEL: &str = "peri_sync_timestep";

/// Marker resource declaring that a system other than FIRE changes `Atom::dt` within a stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveTimestep;

/// Marks an app whose timestep systems are already registered.
struct TimestepSystemsRegistered;

/// Copies `dt` into `atoms.dt` if it is finite and positive, and reports whether it did.
#[inline]
pub fn apply_stage_timestep(atoms: &mut Atom, dt: f64) -> bool {
    if dt > 0.0 && dt.is_finite() {
        atoms.dt = dt;
        true
    } else {
        false
    }
}

/// Setup system that starts each stage with its own `[run] dt`.
///
/// # Panics
///
/// Panics before the first step if any stage has no finite, positive `dt`.
pub fn sync_timestep(
    mut atoms: ResMut<Atom>,
    run_config: Res<RunConfig>,
    scheduler: Res<SchedulerManager>,
    fire: Option<ResMut<FireState>>,
) {
    if scheduler.index == 0 {
        for (i, stage) in run_config.stages.iter().enumerate() {
            assert!(
                stage.dt > 0.0 && stage.dt.is_finite(),
                "[run] stage {i} ({}) needs a finite, positive `dt`; got {}",
                stage.name.as_deref().unwrap_or("unnamed"),
                stage.dt
            );
        }
    }
    let dt = run_config.current_stage(scheduler.index).dt;
    apply_stage_timestep(&mut atoms, dt);
    if let Some(mut fire) = fire {
        // FIRE derives its dt bounds from the first dt it sees in a stage.
        if fire.dt_init.is_some_and(|initial| initial != dt) {
            fire.dt_init = None;
        }
    }
}

/// Update system that stops the run when `Atom::dt` has drifted from the stage's `[run] dt`.
///
/// # Panics
///
/// Panics on a mismatch unless FIRE adapts `dt` or [`AdaptiveTimestep`] is present.
pub fn check_timestep(
    atoms: Res<Atom>,
    run_config: Res<RunConfig>,
    scheduler: Res<SchedulerManager>,
    fire: Option<Res<FireConfig>>,
    adaptive: Option<Res<AdaptiveTimestep>>,
) {
    if adaptive.is_some() || fire.is_some_and(|cfg| cfg.adaptive_dt) {
        return;
    }
    let dt = run_config.current_stage(scheduler.index).dt;
    assert!(
        atoms.dt == dt,
        "Atom::dt = {:e} but [run] stage {} sets dt = {dt:e}; change [run] dt, or add the \
         AdaptiveTimestep resource if another system controls the timestep",
        atoms.dt,
        scheduler.index
    );
}

/// Update system that records the `dt` the current step drifted with.
pub fn record_step_timestep(atoms: Res<Atom>, mut step: ResMut<StepTimestep>) {
    step.0 = atoms.dt;
}

/// Registers the timestep systems of this module; adding it more than once has no effect.
///
/// Add it after `soil_print::PrintPlugin`, as [`CorePlugins`](crate::CorePlugins) followed by a
/// default group does: setup systems run in registration order, and a restart restores `Atom::dt`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncTimestepPlugin;

impl Plugin for SyncTimestepPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["peri_sync_timestep"]
    }

    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if app
            .get_resource_ref::<TimestepSystemsRegistered>()
            .is_some()
        {
            return;
        }
        app.add_resource(TimestepSystemsRegistered);
        app.add_resource(StepTimestep::default());
        app.add_setup_system(
            sync_timestep.label(SYNC_TIMESTEP_LABEL),
            ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            check_timestep,
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        app.add_update_system(
            record_step_timestep,
            ParticleSimScheduleSet::PostInitialIntegration,
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::prelude::*;

    #[test]
    fn apply_stage_timestep_updates_only_positive_finite_dt() {
        let mut atoms = Atom::new();
        atoms.dt = 1.0;

        assert!(apply_stage_timestep(&mut atoms, 2.5e-6));
        assert_eq!(atoms.dt, 2.5e-6);

        assert!(!apply_stage_timestep(&mut atoms, 0.0));
        assert_eq!(atoms.dt, 2.5e-6);

        assert!(!apply_stage_timestep(&mut atoms, -1.0e-5));
        assert_eq!(atoms.dt, 2.5e-6);

        assert!(!apply_stage_timestep(&mut atoms, f64::NAN));
        assert_eq!(atoms.dt, 2.5e-6);

        assert!(!apply_stage_timestep(&mut atoms, f64::INFINITY));
        assert_eq!(atoms.dt, 2.5e-6);
    }

    pub(crate) fn sync_timestep_plugin_copies_run_dt_without_velocity_verlet() {
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.02
z_low = -0.01
z_high = 0.02
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.005
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.003, 0.003, 0.003]
spacing = 0.001

[run]
steps = 1
dt = 3.25e-6
"#;

        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(SyncTimestepPlugin);
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new((0.0f64, 0.0f64)));
        let sink_setup = Arc::clone(&observed);
        app.add_setup_system(
            (move |atoms: Res<Atom>| {
                sink_setup.lock().unwrap().0 = atoms.dt;
            })
            .after(SYNC_TIMESTEP_LABEL),
            ScheduleSetupSet::PostSetup,
        );
        let sink_update = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>| {
                sink_update.lock().unwrap().1 = atoms.dt;
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let (dt_setup, dt_update) = *observed.lock().unwrap();
        assert_eq!(dt_setup, 3.25e-6);
        assert_eq!(dt_update, 3.25e-6);
    }

    pub(crate) fn sync_timestep_plugin_wires_with_velocity_verlet_present() {
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.02
z_low = -0.01
z_high = 0.02
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.005
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.003, 0.003, 0.003]
spacing = 0.001

[run]
steps = 1
dt = 1.5e-7
"#;

        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(BondBasedDefaultPlugins)
            .add_plugins(SyncTimestepPlugin);
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new(0.0f64));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>| {
                *sink.lock().unwrap() = atoms.dt;
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        assert_eq!(*observed.lock().unwrap(), 1.5e-7);
    }
}
