//! Quenched-dynamics ("quickmin") static-equilibrium relaxation plugin and
//! allocation-free SoA helpers.
//!
//! Quenched dynamics finds a static equilibrium state inside an ordinary
//! explicit velocity-Verlet loop without assembling a stiffness matrix: at the
//! end of each step (`ParticleSimScheduleSet::PostFinalIntegration`), any point
//! whose velocity opposes its net force (`F · v < 0`) has its velocity vector
//! zeroed. Because kinetic energy is removed whenever a degree of freedom
//! overshoots its local energy minimum, the trajectory descends the potential
//! energy monotonically.
//!
//! # Layout and future GPU path
//!
//! Hot loops operate directly on contiguous SoA slices (`&mut [[Real; 3]]`,
//! `&[[Real; 3]]`, `&[Real]`) with zero heap allocations and no `f64` atomics,
//! so each point update is independent and directly portable to a device
//! kernel.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet, Real};

/// Schedule label for [`quickmin_quench`].
///
/// Diagnostic or reporting systems that want to observe post-quench kinetic
/// energy in `ParticleSimScheduleSet::PostFinalIntegration` can order
/// themselves `.after(QUICKMIN_QUENCH_LABEL)`.
pub const QUICKMIN_QUENCH_LABEL: &str = "peri_quickmin_quench";

/// Runtime state for [`QuickminPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct QuickminState {
    /// Whether velocity quenching is currently active (defaults to `true`).
    pub enabled: bool,
    /// Number of local points whose velocity was zeroed on the most recent
    /// quench pass.
    pub last_quenched: usize,
}

impl Default for QuickminState {
    fn default() -> Self {
        Self {
            enabled: true,
            last_quenched: 0,
        }
    }
}

/// Zeroes the velocity of every local point `i < nlocal` whose power
/// `F_i · v_i` is strictly negative.
///
/// Returns the number of points whose velocity was zeroed.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `force.len() < nlocal`.
#[inline]
pub fn quickmin_zero_opposing_velocities(
    vel: &mut [[Real; 3]],
    force: &[[Real; 3]],
    nlocal: usize,
) -> usize {
    assert!(
        vel.len() >= nlocal && force.len() >= nlocal,
        "quickmin_zero_opposing_velocities: slice length shorter than nlocal ({nlocal})"
    );
    let mut quenched = 0usize;
    for i in 0..nlocal {
        let f = force[i];
        let v = vel[i];
        let p = (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) as f64;
        if p < 0.0 {
            vel[i] = [0.0; 3];
            quenched += 1;
        }
    }
    quenched
}

/// Computes the total translational kinetic energy `½ Σ m_i |v_i|²` over the
/// first `nlocal` points.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `mass.len() < nlocal`.
#[inline]
pub fn kinetic_energy(vel: &[[Real; 3]], mass: &[Real], nlocal: usize) -> f64 {
    assert!(
        vel.len() >= nlocal && mass.len() >= nlocal,
        "kinetic_energy: slice length shorter than nlocal ({nlocal})"
    );
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let v = vel[i];
        ke += 0.5 * mass[i] as f64 * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
    }
    ke
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostFinalIntegration`]
/// that zeroes opposing velocities on all local points when
/// [`QuickminState::enabled`] is `true`.
pub fn quickmin_quench(mut atoms: ResMut<Atom>, mut state: ResMut<QuickminState>) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !state.enabled {
        state.last_quenched = 0;
        return;
    }
    let atoms_ref = &mut *atoms;
    state.last_quenched = quickmin_zero_opposing_velocities(
        atoms_ref.vel.iter_mut().into_slice(),
        &atoms_ref.force,
        nlocal,
    );
}

/// Plugin that registers quenched-dynamics velocity zeroing
/// ([`quickmin_quench`]) in [`ParticleSimScheduleSet::PostFinalIntegration`].
///
/// Inserts a default [`QuickminState`] (enabled) if one is not already present.
#[derive(Clone, Copy, Debug, Default)]
pub struct QuickminPlugin;

impl Plugin for QuickminPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["peri_quickmin"]
    }

    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<QuickminState>().is_none() {
            app.add_resource(QuickminState::default());
        }
        app.add_update_system(
            quickmin_quench.label(QUICKMIN_QUENCH_LABEL),
            ParticleSimScheduleSet::PostFinalIntegration,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quickmin_zeroes_only_strictly_negative_power() {
        let mut vel: Vec<[Real; 3]> = vec![
            [1.0, 2.0, 3.0],   // F·v > 0 -> keep
            [-1.0, 0.0, 0.0],  // F·v < 0 -> zero
            [0.0, 1.0, 0.0],   // F·v == 0 -> keep
            [1.0, -2.0, 0.5],  // F·v = 1 - 6 + 0.5 = -4.5 < 0 -> zero
            [-5.0, -5.0, 0.0], // ghost (index >= nlocal) -> untouched
        ];
        let force: Vec<[Real; 3]> = vec![
            [1.0, 1.0, 1.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 3.0, 1.0],
            [5.0, 5.0, 0.0],
        ];

        let quenched = quickmin_zero_opposing_velocities(&mut vel, &force, 4);
        assert_eq!(quenched, 2);
        assert_eq!(vel[0], [1.0, 2.0, 3.0]);
        assert_eq!(vel[1], [0.0, 0.0, 0.0]);
        assert_eq!(vel[2], [0.0, 1.0, 0.0]);
        assert_eq!(vel[3], [0.0, 0.0, 0.0]);
        assert_eq!(vel[4], [-5.0, -5.0, 0.0], "ghost rows must not be touched");
    }

    #[test]
    fn quickmin_handles_zero_local_points() {
        let mut vel: Vec<[Real; 3]> = Vec::new();
        let force: Vec<[Real; 3]> = Vec::new();
        assert_eq!(quickmin_zero_opposing_velocities(&mut vel, &force, 0), 0);
        assert_eq!(kinetic_energy(&vel, &[], 0), 0.0);
    }

    #[test]
    fn kinetic_energy_matches_analytic_sum_and_ignores_ghosts() {
        let vel: Vec<[Real; 3]> = vec![
            [3.0, 4.0, 0.0],   // |v|^2 = 25, m = 2 -> KE = 25
            [0.0, 0.0, -2.0],  // |v|^2 = 4,  m = 3 -> KE = 6
            [10.0, 10.0, 0.0], // ghost -> ignored
        ];
        let mass: Vec<Real> = vec![2.0, 3.0, 100.0];
        let ke = kinetic_energy(&vel, &mass, 2);
        assert!((ke - 31.0).abs() < 1e-14, "expected 31.0, got {ke}");
    }
}
