//! Regression gate: the state-based model configured to ν = ¼ **is** the
//! shipped bond-based model.
//!
//! At ν = ¼ one has `K = 2E/3` and `μ = 2E/5`, so `3K − 5μ = 0`: the LPS
//! dilatational term cancels identically and the force state collapses to
//! `t = (15μ/m) ω e`. With the influence function `ω = 1/|ξ|` the analytic
//! weighted volume is `m = πδ⁴`, so
//!
//! ```text
//! t_ij + t_ji = 30 μ e / (π δ⁴ |ξ|) = (18 K_bb / (π δ⁴)) · s = c · s
//! ```
//!
//! with `K_bb = 2E/3` — exactly `peri_bond`'s constant-micromodulus force, bond
//! for bond, at every point including free surfaces.
//!
//! The example runs in two modes selected by the `PERI_MODEL` environment
//! variable, so the two force fields come from the **same point cloud, the same
//! reference family and the same integrator**:
//!
//! * `PERI_MODEL=bond` — [`BondBasedDefaultPlugins`], i.e. the shipped
//!   `peri_bond` force system, untouched.
//! * `PERI_MODEL=state` — [`StateBasedDefaultPlugins`] with
//!   `influence = "inverse_length"`, `weighted_volume = "analytic"`,
//!   `partial_volume = "none"`, `surface_correction = "none"`.
//!
//! Both modes print a per-step digest of the full state (kinetic energy,
//! displacement norms, force norms) and, at the end, every point's force
//! component. `verify.py` diffs the two.
//!
//! ```bash
//! PERI_MODEL=bond  cargo run --release --example st_bond_based_equivalence \
//!   --no-default-features --features precision-double -- \
//!   examples/st_bond_based_equivalence/config.toml
//! ```

use peri_core::prelude::*;

/// Reference x-bounds of the bar [m] (must match `[[dev_soil_peri.lattice]]`).
const BAR_X_MIN: f64 = 0.0;
const BAR_X_MAX: f64 = 0.02;
/// Grip width at each end [m].
const GRIP: f64 = 0.002;
/// Constant pull velocity applied to the right grip [m/s].
const PULL_VEL: f64 = 1.0;
/// Steps between digest lines.
const DIGEST_EVERY: usize = 200;

fn main() {
    let model = std::env::var("PERI_MODEL").unwrap_or_else(|_| "state".to_string());
    let mut app = App::new();
    app.add_plugins(CorePlugins);
    match model.as_str() {
        "bond" => {
            app.add_plugins(BondBasedDefaultPlugins);
        }
        "state" => {
            app.add_plugins(StateBasedDefaultPlugins);
        }
        other => panic!("PERI_MODEL must be 'bond' or 'state', got '{other}'"),
    }
    println!("MODEL {model}");

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
    app.add_update_system(apply_grips, ParticleSimScheduleSet::PostForce);
    app.add_update_system(digest, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

/// Hold the left grip fixed, pull the right grip at constant velocity. Both
/// grips have their force zeroed so the imposed velocity is exact. Identical in
/// both modes, so any trajectory difference is the constitutive model alone.
fn apply_grips(mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>) {
    let pd = registry.expect::<PeriAtom>("apply_grips");
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < BAR_X_MIN + GRIP {
            atoms.force[i] = [0.0; 3];
            atoms.vel[i] = [0.0; 3];
        } else if x0 > BAR_X_MAX - GRIP {
            atoms.force[i] = [0.0; 3];
            atoms.vel[i] = [PULL_VEL, 0.0, 0.0];
        }
    }
}

/// Full-precision per-step digest, plus a final per-point force dump.
fn digest(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let step = run_state.total_cycle;
    // `total_cycle` is 0-indexed, so the final cycle is `steps - 1`.
    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if step % DIGEST_EVERY != 0 && !last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("digest");
    let nlocal = atoms.nlocal() as usize;
    let mut ke = 0.0f64;
    let mut u2 = 0.0f64;
    let mut umax = 0.0f64;
    let mut f2 = 0.0f64;
    for i in 0..nlocal {
        let v = atoms.vel[i];
        ke += 0.5 * atoms.mass[i] as f64
            * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
        let mut d2 = 0.0;
        for k in 0..3 {
            let d = atoms.pos[i][k] as f64 - pd.ref_pos[i][k];
            d2 += d * d;
        }
        u2 += d2;
        umax = umax.max(d2.sqrt());
        let f = atoms.force[i];
        f2 += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
    }
    println!(
        "DIGEST step={step} ke={ke:.17e} u2={:.17e} umax={umax:.17e} f2={:.17e}",
        u2.sqrt(),
        f2.sqrt()
    );

    if last {
        // Tag-ordered dump so the two runs are comparable row by row even if
        // the substrate were to permute rows.
        let mut order: Vec<usize> = (0..nlocal).collect();
        order.sort_by_key(|&i| atoms.tag[i]);
        for i in order {
            let f = atoms.force[i];
            println!(
                "FORCE {} {:.17e} {:.17e} {:.17e}",
                atoms.tag[i], f[0], f[1], f[2]
            );
        }
        println!("EQUIVALENCE_DONE");
    }
}
