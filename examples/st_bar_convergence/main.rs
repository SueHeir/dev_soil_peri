//! Static elastic bar in uniaxial tension — δ-convergence and m-convergence.
//!
//! A free-standing 3-D bar has its **axial** displacement prescribed in a
//! collar of thickness δ at each end (`u_x = ε (x − x_c)`, the classical
//! uniaxial-tension field) and is otherwise completely traction free: the
//! lateral faces are free, and the collars constrain only the `x` degree of
//! freedom. The lateral contraction is therefore a *prediction* of the model,
//! not an imposed boundary condition, and the recovered Poisson's ratio is the
//! headline result — the one quantity the bond-based tier can never get right
//! for anything but ν = ¼.
//!
//! The equilibrium state is found by quenched dynamics ("quickmin"): ordinary
//! velocity-Verlet with the velocity zeroed whenever it opposes the force,
//! which descends the elastic energy without needing a linear solver. The
//! residual force is reported so the degree of convergence is visible rather
//! than assumed.
//!
//! ## Analytic reference
//!
//! Classical linear elasticity, uniform uniaxial stress `σ = Eε`:
//!
//! ```text
//! u_x = ε (x − x_c)   u_y = −ν ε (y − y_c)   u_z = −ν ε (z − z_c)
//! axial reaction on a collar:  R = σ A = E ε H W
//! ```
//!
//! ## Convergence ladders
//!
//! * **δ-convergence** — `m = δ/Δx` fixed while `δ` and `Δx` are refined
//!   together. The peridynamic solution approaches the classical one, so the
//!   error against the analytic field above should fall at a measurable rate.
//! * **m-convergence** — `δ` fixed while `Δx` is refined, i.e. `m` increased.
//!   This refines the one-point quadrature of a *fixed* nonlocal problem, so
//!   the error against the **classical** field converges to the `O(δ²)`
//!   nonlocal offset rather than to zero (Bobaru et al., *Int. J. Numer. Meth.
//!   Engng* **77** (2009) 852). `verify.py` therefore reports both the error
//!   against the analytic field and the successive-difference self-convergence
//!   rate for that ladder.
//!
//! ```bash
//! cargo run --release --example st_bar_convergence --no-default-features \
//!   --features precision-double -- examples/st_bar_convergence/config.toml
//! ```

use peri_core::prelude::*;
use serde::Deserialize;

/// The `[bar]` configuration section: geometry, loading and relaxation knobs.
#[derive(Deserialize, Clone, Copy, Debug)]
struct BarConfig {
    /// Reference-box lower corner of the bar [m] (must match the lattice).
    min: [f64; 3],
    /// Reference-box upper corner of the bar [m] (must match the lattice).
    max: [f64; 3],
    /// Applied axial strain ε (dimensionless).
    strain: f64,
    /// Collar thickness at each x end [m]. Must be ≥ δ for a nonlocal
    /// Dirichlet condition.
    collar: f64,
    /// Steps between relaxation diagnostics.
    report_every: usize,
}

impl Default for BarConfig {
    fn default() -> Self {
        BarConfig {
            min: [0.0; 3],
            max: [1.0; 3],
            strain: 1.0e-4,
            collar: 0.0,
            report_every: 1000,
        }
    }
}

#[derive(Default)]
struct Relax {
    started: bool,
    reaction_left: f64,
    reaction_right: f64,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins);

    let bar = Config::load::<BarConfig>(&mut app, "bar");
    assert!(bar.collar > 0.0, "[bar] collar must be > 0");
    app.add_resource(Relax::default());
    let _ = bar;

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
    // Collar kinematics must be in place before the dilatation pass reads
    // positions, and must not perturb the reference configuration the family is
    // built from — hence the "family exists yet?" guard inside.
    app.add_update_system(apply_collars, ParticleSimScheduleSet::PostInitialIntegration);
    app.add_update_system(collar_reactions, ParticleSimScheduleSet::PostForce);
    app.add_update_system(quickmin_and_report, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

/// True once the reference family and weighted volumes exist.
fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let st = registry.expect::<PeriStateAtom>("family_ready");
    st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0)
}

/// Prescribe `u_x = ε (x − x_c)` on both end collars. Only the axial component
/// is constrained: `u_y`, `u_z` stay free everywhere, including in the collars.
fn apply_collars(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    bar: Res<BarConfig>,
    mut relax: ResMut<Relax>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !family_ready(&registry, nlocal) {
        return;
    }
    relax.started = true;
    let pd = registry.expect::<PeriAtom>("apply_collars");
    let xc = 0.5 * (bar.min[0] + bar.max[0]);
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < bar.min[0] + bar.collar || x0 > bar.max[0] - bar.collar {
            atoms.pos[i][0] = (x0 + bar.strain * (x0 - xc)) as Real;
            atoms.vel[i][0] = 0.0;
        }
    }
}

/// Record the axial reaction carried by each collar, then remove the axial
/// force and velocity there so the prescribed displacement is exact.
fn collar_reactions(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    bar: Res<BarConfig>,
    mut relax: ResMut<Relax>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !relax.started {
        return;
    }
    let pd = registry.expect::<PeriAtom>("collar_reactions");
    let mut left = 0.0f64;
    let mut right = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < bar.min[0] + bar.collar {
            left += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        } else if x0 > bar.max[0] - bar.collar {
            right += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        }
    }
    relax.reaction_left = left;
    relax.reaction_right = right;
}

/// Quenched-dynamics step and the convergence/measurement report.
///
/// "Quickmin": zero a point's velocity whenever `F · v < 0`, i.e. whenever it
/// has passed the energy minimum along its current direction. Monotone in the
/// elastic energy and needs no linear algebra, which keeps the whole ladder
/// inside one explicit time integrator.
fn quickmin_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    bar: Res<BarConfig>,
    relax: Res<Relax>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !relax.started {
        return;
    }

    for i in 0..nlocal {
        let f = atoms.force[i];
        let v = atoms.vel[i];
        let p = (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) as f64;
        if p < 0.0 {
            atoms.vel[i] = [0.0; 3];
        }
    }

    let step = run_state.total_cycle;
    // `total_cycle` is 0-indexed, so the final cycle is `steps - 1`.
    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if step % bar.report_every != 0 && !last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("quickmin_and_report");
    let mat = &table.materials[0];
    let delta = table.horizon;
    let dx = cell_spacing(pd.volume[0]);
    let eps = bar.strain;
    let h = bar.max[1] - bar.min[1];
    let w = bar.max[2] - bar.min[2];
    let area = h * w;
    let xc = 0.5 * (bar.min[0] + bar.max[0]);
    let yc = 0.5 * (bar.min[1] + bar.max[1]);
    let zc = 0.5 * (bar.min[2] + bar.max[2]);

    // Residual force on the free (non-collar) points, normalised by the axial
    // force one cell column carries at the applied strain.
    let f_ref = mat.youngs_mod * eps * dx * dx;
    let mut resid = 0.0f64;
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        let v = atoms.vel[i];
        ke += 0.5 * atoms.mass[i] as f64
            * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
        if x0 < bar.min[0] + bar.collar || x0 > bar.max[0] - bar.collar {
            continue;
        }
        let f = atoms.force[i];
        let fm = ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt();
        resid = resid.max(fm);
    }
    let resid_rel = if f_ref > 0.0 { resid / f_ref } else { f64::NAN };

    // Mid-span band, at least 2δ clear of either collar, for the lateral
    // contraction fit and the displacement error norm.
    let band = (0.25 * (bar.max[0] - bar.min[0])).max(2.0 * delta);
    let mut syy = 0.0f64;
    let mut suy = 0.0f64;
    let mut szz = 0.0f64;
    let mut suz = 0.0f64;
    let mut l2_num = 0.0f64;
    let mut l2_den = 0.0f64;
    let mut linf_num = 0.0f64;
    let mut linf_den = 0.0f64;
    let mut n_band = 0usize;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        if (x0[0] - xc).abs() > band {
            continue;
        }
        n_band += 1;
        let u = [
            atoms.pos[i][0] as f64 - x0[0],
            atoms.pos[i][1] as f64 - x0[1],
            atoms.pos[i][2] as f64 - x0[2],
        ];
        let dy = x0[1] - yc;
        let dz = x0[2] - zc;
        syy += dy * dy;
        suy += u[1] * dy;
        szz += dz * dz;
        suz += u[2] * dz;

        let ua = [
            eps * (x0[0] - xc),
            -mat.poisson_ratio * eps * dy,
            -mat.poisson_ratio * eps * dz,
        ];
        let mut e2 = 0.0;
        let mut a2 = 0.0;
        for k in 0..3 {
            e2 += (u[k] - ua[k]) * (u[k] - ua[k]);
            a2 += ua[k] * ua[k];
        }
        l2_num += e2;
        l2_den += a2;
        linf_num = linf_num.max(e2.sqrt());
        linf_den = linf_den.max(a2.sqrt());
    }
    let nu_y = if syy > 0.0 { -(suy / syy) / eps } else { f64::NAN };
    let nu_z = if szz > 0.0 { -(suz / szz) / eps } else { f64::NAN };
    let nu_meas = 0.5 * (nu_y + nu_z);
    let l2_rel = if l2_den > 0.0 {
        (l2_num / l2_den).sqrt()
    } else {
        f64::NAN
    };
    let linf_rel = if linf_den > 0.0 {
        linf_num / linf_den
    } else {
        f64::NAN
    };
    // Reaction magnitudes: the two collars must balance. Either one divided by
    // the cross-section and the applied strain recovers Young's modulus.
    let e_left = relax.reaction_left.abs() / (area * eps);
    let e_right = relax.reaction_right.abs() / (area * eps);

    println!(
        "RELAX step={step} ke={ke:.6e} resid_rel={resid_rel:.6e} nu_meas={nu_meas:.9} E_left={e_left:.6e} l2_rel={l2_rel:.6e}"
    );

    if last {
        println!(
            "RESULT npoints={nlocal} n_band={n_band} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} eps={eps:.17e} steps={step}",
            delta / dx
        );
        println!(
            "RESULT E_in={:.17e} nu_in={:.17e} K_in={:.17e} mu_in={:.17e}",
            mat.youngs_mod, mat.poisson_ratio, mat.bulk_modulus, mat.shear_modulus
        );
        println!(
            "RESULT nu_meas={nu_meas:.17e} nu_y={nu_y:.17e} nu_z={nu_z:.17e} E_left={e_left:.17e} E_right={e_right:.17e}"
        );
        println!(
            "RESULT resid_rel={resid_rel:.17e} ke={ke:.17e} l2_rel={l2_rel:.17e} linf_rel={linf_rel:.17e}"
        );
        // Mid-span axial displacement profile, for the self-convergence norm.
        let mut profile: Vec<(f64, f64, usize)> = Vec::new();
        for i in 0..nlocal {
            let x0 = pd.ref_pos[i];
            if (x0[1] - yc).abs() > 0.5 * dx || (x0[2] - zc).abs() > 0.5 * dx {
                continue;
            }
            profile.push((x0[0], atoms.pos[i][0] as f64 - x0[0], i));
        }
        profile.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (x, ux, _) in profile {
            println!("PROFILE {x:.17e} {ux:.17e}");
        }
        println!("BAR_CONVERGENCE_DONE");
    }
}
