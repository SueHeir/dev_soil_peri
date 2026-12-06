//! Off-axis uniaxial tension of a free-standing 3D anisotropic lamina strip.
//!
//! Exercises [`AnisoBondBasedDefaultPlugins`] (`peri_aniso` directional bond
//! forces integrated with velocity-Verlet) in a real boundary-value problem
//! with traction-free lateral faces.
//!
//! Only the **axial** displacement `u_x = eps * (x - x_c)` is prescribed in
//! nonlocal Dirichlet collars of thickness `collar >= delta` at each end of
//! the strip. The transverse displacements `u_y` and `u_z` are completely
//! unconstrained everywhere — including inside the collars — so both lateral
//! Poisson contraction `nu_xy(theta) = -eps_yy / eps_xx` and off-axis
//! extension-shear coupling `eta_xy_x(theta) = gamma_xy / eps_xx` evolve
//! freely as predictions of the anisotropic bond-based model.
//!
//! Note that the uniform off-axis uniaxial-stress displacement field, rotated
//! by rigid-body angle `omega_z = +gamma_xy / 2`, is:
//!
//! ```text
//! u_x = eps_xx * (x - x_c)
//! u_y = eps_yy * (y - y_c) + gamma_xy * (x - x_c)
//! u_z = eps_zz * (z - z_c)
//! ```
//!
//! which has `du_x/dy = 0` and is therefore kinematically compatible with
//! `u_x`-only end collars (avoiding Pagano-Halpin grip-clamping artifacts).
//!
//! Equilibrium is found by quenched dynamics ("quickmin": zero a point's
//! velocity whenever `F . v < 0`). At the final step the driver measures:
//! - collar axial reactions `R_left`, `R_right` and raw collar modulus;
//! - mid-span interior least-squares strain `(eps_xx, eps_yy, eps_zz, gamma_xy)`;
//! - mid-span interior virial stress `(sigma_xx, sigma_yy, sigma_zz, sigma_xy)`
//!   and surface-effect-free bulk modulus `E_x_int = sigma_xx / eps_xx`;
//! - effective Poisson's ratios `nu_xy`, `nu_xz` and extension-shear coupling
//!   `eta_xy_x = gamma_xy / eps_xx`;
//! - continuum effective 6x6 stiffness tensor `C_cont` from
//!   `peri_aniso::effective::stiffness_tensor`.
//!
//! ```bash
//! cargo run --release --example pd_anisotropic_off_axis --no-default-features \
//!   --features precision-double -- examples/pd_anisotropic_off_axis/config.toml
//! ```

use std::collections::HashMap;

use peri_core::prelude::*;
use serde::Deserialize;

/// The `[lamina]` configuration section: strip geometry, loading, and relaxation.
#[derive(Deserialize, Clone, Copy, Debug)]
struct LaminaConfig {
    /// Reference-box lower corner of the strip [m] (must match the lattice).
    min: [f64; 3],
    /// Reference-box upper corner of the strip [m] (must match the lattice).
    max: [f64; 3],
    /// Applied axial strain eps (dimensionless).
    strain: f64,
    /// Collar thickness at each x end [m]. Must be >= delta.
    collar: f64,
    /// Steps between relaxation diagnostics.
    report_every: usize,
}

impl Default for LaminaConfig {
    fn default() -> Self {
        LaminaConfig {
            min: [0.0; 3],
            max: [0.032, 0.014, 0.014],
            strain: 1.0e-4,
            collar: 0.004015,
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
        .add_plugins(AnisoBondBasedDefaultPlugins);

    let cfg = Config::load::<LaminaConfig>(&mut app, "lamina");
    assert!(cfg.collar > 0.0, "[lamina] collar must be > 0");
    app.add_resource(Relax::default());
    let _ = cfg;

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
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

/// True once bond families have been built.
fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let pd = registry.expect::<PeriAtom>("family_ready");
    pd.n0.iter().take(nlocal).any(|&n| n > 0.0)
}

/// On the first step after families are built, initialize the axial displacement
/// linearly (`u_x = eps * (x - x_c)`, `u_y = u_z = 0`) so axial waves start near
/// equilibrium while lateral contraction and off-axis shear evolve purely from
/// zero. On every step, enforce `u_x = eps * (x - x_c)` on both end collars
/// while leaving `u_y` and `u_z` free everywhere.
fn apply_collars(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<LaminaConfig>,
    comm: Res<CommResource>,
    mut relax: ResMut<Relax>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !family_ready(&registry, nlocal) {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_collars");
    let xc = 0.5 * (cfg.min[0] + cfg.max[0]);

    if !relax.started {
        assert_eq!(
            atoms.len(),
            nlocal,
            "pd_anisotropic_off_axis is a single-process gate: run with --no-default-features"
        );
        assert_eq!(comm.size(), 1, "pd_anisotropic_off_axis expects one rank");
        for i in 0..nlocal {
            let x0 = pd.ref_pos[i][0];
            atoms.pos[i][0] = (x0 + cfg.strain * (x0 - xc)) as Real;
            atoms.vel[i] = [0.0; 3];
        }
        relax.started = true;
    }

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < cfg.min[0] + cfg.collar || x0 > cfg.max[0] - cfg.collar {
            atoms.pos[i][0] = (x0 + cfg.strain * (x0 - xc)) as Real;
            atoms.vel[i][0] = 0.0;
        }
    }
}

/// Record the axial reaction force on each end collar, then zero axial force
/// and velocity in the collars so the prescribed axial displacement is exact.
fn collar_reactions(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<LaminaConfig>,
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
        if x0 < cfg.min[0] + cfg.collar {
            left += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        } else if x0 > cfg.max[0] - cfg.collar {
            right += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        }
    }
    relax.reaction_left = left;
    relax.reaction_right = right;
}

/// Solve a 3x3 linear system A x = b by Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..3 {
            if a[r][col].abs() > max_v {
                max_v = a[r][col].abs();
                piv = r;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let inv = 1.0 / a[col][col];
        for j in col..3 {
            a[col][j] *= inv;
        }
        b[col] *= inv;
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for j in col..3 {
                a[r][j] -= f * a[col][j];
            }
            b[r] -= f * b[col];
        }
    }
    b
}

/// Fit `u(x, y) = a0 + a_x * (x - xc) + a_y * (y - yc)` by ordinary least squares.
fn fit_linear_xy(samples: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for &(dx, dy, u) in samples {
        let row = [1.0, dx, dy];
        for r in 0..3 {
            atb[r] += row[r] * u;
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_3x3(ata, atb);
    (sol[0], sol[1], sol[2])
}

/// Compute the bond-based virial stress tensor at a single interior point `i`:
///   sigma_{ab} = (1/2) * sum_j f_{ij,a} * xi_{ij,b} * V_j
/// where `f_{ij} = c_ij(xi) * s * (y_j - y_i) / |y_j - y_i|`.
#[allow(clippy::too_many_arguments)]
fn aniso_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
) -> [[f64; 3]; 3] {
    let mut sig = [[0.0f64; 3]; 3];
    let ti = atoms.atom_type[i] as usize;
    let xi_cur = atoms.pos[i];
    let xi_ref_i = pd.ref_pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        let dx = atoms.pos[j][0] as f64 - xi_cur[0] as f64;
        let dy = atoms.pos[j][1] as f64 - xi_cur[1] as f64;
        let dz = atoms.pos[j][2] as f64 - xi_cur[2] as f64;
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 || r0 == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
        let vj = pd.volume[j];
        let coeff = 0.5 * c * s * vj / ylen;
        let fvec = [coeff * dx, coeff * dy, coeff * dz];
        for a in 0..3 {
            for b in 0..3 {
                sig[a][b] += fvec[a] * xi_ref[b];
            }
        }
    }
    sig
}

/// Quenched-dynamics ("quickmin") damping and final off-axis tension readout.
#[allow(clippy::too_many_arguments)]
fn quickmin_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    aniso_table: Res<AnisoMaterialTable>,
    domain: Res<Domain>,
    cfg: Res<LaminaConfig>,
    relax: Res<Relax>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !relax.started {
        return;
    }

    // Quickmin velocity quenching.
    for i in 0..nlocal {
        let f = atoms.force[i];
        let v = atoms.vel[i];
        let p = (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) as f64;
        if p < 0.0 {
            atoms.vel[i] = [0.0; 3];
        }
    }

    let step = run_state.total_cycle;
    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if step % cfg.report_every != 0 && !last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("quickmin_and_report");
    let bond_store = registry.expect::<BondStore>("quickmin_and_report");
    let delta = table.horizon;
    let dx = pd.volume[0].cbrt();
    let eps = cfg.strain;
    let width = cfg.max[1] - cfg.min[1];
    let thick = cfg.max[2] - cfg.min[2];
    let area = width * thick;
    let xc = 0.5 * (cfg.min[0] + cfg.max[0]);
    let yc = 0.5 * (cfg.min[1] + cfg.max[1]);
    let zc = 0.5 * (cfg.min[2] + cfg.max[2]);

    // Reference axial force scale per cell column using the continuum C_11
    // along x (so resid_rel is independent of the scalar fallback Young's mod).
    let aniso_mat = &aniso_table.materials[0];
    let c_cont = stiffness_tensor(|n| aniso_mat.micromodulus(n), delta, 24, 48);
    let e_scale = c_cont[0][0].max(1.0);
    let f_ref = e_scale * eps * dx * dx;

    let mut resid = 0.0f64;
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        let v = atoms.vel[i];
        ke += 0.5
            * atoms.mass[i] as f64
            * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
        let in_collar = x0 < cfg.min[0] + cfg.collar || x0 > cfg.max[0] - cfg.collar;
        let f = atoms.force[i];
        let fm = if in_collar {
            // In the collars only u_x is prescribed; u_y and u_z are free.
            ((f[1] * f[1] + f[2] * f[2]) as f64).sqrt()
        } else {
            ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt()
        };
        resid = resid.max(fm);
    }
    let resid_rel = if f_ref > 0.0 { resid / f_ref } else { f64::NAN };

    // Mid-span interior points: clear of collars by >= delta and clear of
    // traction-free lateral faces by > delta so every point has a complete
    // spherical horizon.
    let x_lo_int = cfg.min[0] + cfg.collar + delta;
    let x_hi_int = cfg.max[0] - cfg.collar - delta;
    let y_lo_int = cfg.min[1] + delta;
    let y_hi_int = cfg.max[1] - delta;
    let z_lo_int = cfg.min[2] + delta;
    let z_hi_int = cfg.max[2] - delta;

    let mut ux_samples: Vec<(f64, f64, f64)> = Vec::new();
    let mut uy_samples: Vec<(f64, f64, f64)> = Vec::new();
    let mut szz = 0.0f64;
    let mut suz = 0.0f64;
    let mut interior_idx: Vec<usize> = Vec::new();

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        if x0[0] > x_lo_int
            && x0[0] < x_hi_int
            && x0[1] > y_lo_int
            && x0[1] < y_hi_int
            && x0[2] > z_lo_int
            && x0[2] < z_hi_int
        {
            interior_idx.push(i);
            let ux = atoms.pos[i][0] as f64 - x0[0];
            let uy = atoms.pos[i][1] as f64 - x0[1];
            let uz = atoms.pos[i][2] as f64 - x0[2];
            let rx = x0[0] - xc;
            let ry = x0[1] - yc;
            let rz = x0[2] - zc;
            ux_samples.push((rx, ry, ux));
            uy_samples.push((rx, ry, uy));
            szz += rz * rz;
            suz += uz * rz;
        }
    }

    assert!(
        !interior_idx.is_empty(),
        "strip geometry has no deep-interior points; increase width/thickness/length"
    );

    let (_, dux_dx, dux_dy) = fit_linear_xy(&ux_samples);
    let (_, duy_dx, duy_dy) = fit_linear_xy(&uy_samples);
    let eps_xx = dux_dx;
    let eps_yy = duy_dy;
    let eps_zz = if szz > 0.0 { suz / szz } else { f64::NAN };
    let gamma_xy = dux_dy + duy_dx;
    let nu_xy = -eps_yy / eps_xx;
    let nu_xz = -eps_zz / eps_xx;
    let eta_xy_x = gamma_xy / eps_xx;

    let e_left = relax.reaction_left.abs() / (area * eps);
    let e_right = relax.reaction_right.abs() / (area * eps);

    println!(
        "RELAX step={step} ke={ke:.6e} resid_rel={resid_rel:.6e} eps_xx={eps_xx:.6e} nu_xy={nu_xy:.6} eta_xy_x={eta_xy_x:.6} E_left={e_left:.6e}"
    );

    if last {
        let mut map = HashMap::with_capacity(atoms.len());
        for i in 0..atoms.len() {
            map.insert(atoms.tag[i], i);
        }

        let mut sig_avg = [[0.0f64; 3]; 3];
        let mut nbonds_int = 0usize;
        for &i in &interior_idx {
            nbonds_int = bond_store.bonds[i].len();
            let s = aniso_virial_stress_on_point(
                i,
                &atoms,
                &pd,
                &bond_store,
                &aniso_table,
                &domain,
                &map,
            );
            for a in 0..3 {
                for b in 0..3 {
                    sig_avg[a][b] += s[a][b];
                }
            }
        }
        let n_int = interior_idx.len() as f64;
        for a in 0..3 {
            for b in 0..3 {
                sig_avg[a][b] /= n_int;
            }
        }
        let sigma_xx = sig_avg[0][0];
        let sigma_yy = sig_avg[1][1];
        let sigma_zz = sig_avg[2][2];
        let sigma_xy = 0.5 * (sig_avg[0][1] + sig_avg[1][0]);
        let e_x_int = sigma_xx / eps_xx;

        println!(
            "MESH npoints={nlocal} n_interior={} nbonds_int={nbonds_int} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} eps={eps:.17e} steps={step}",
            interior_idx.len(),
            delta / dx
        );
        println!(
            "ANISO dir_x={:.17e} dir_y={:.17e} dir_z={:.17e} law={:?}",
            aniso_mat.direction[0], aniso_mat.direction[1], aniso_mat.direction[2], aniso_mat.law
        );
        println!(
            "STRAIN eps_xx={eps_xx:.17e} eps_yy={eps_yy:.17e} eps_zz={eps_zz:.17e} gamma_xy={gamma_xy:.17e} nu_xy={nu_xy:.17e} nu_xz={nu_xz:.17e} eta_xy_x={eta_xy_x:.17e}"
        );
        println!(
            "STRESS sigma_xx={sigma_xx:.17e} sigma_yy={sigma_yy:.17e} sigma_zz={sigma_zz:.17e} sigma_xy={sigma_xy:.17e} E_x_int={e_x_int:.17e}"
        );
        println!(
            "REACTION R_left={:.17e} R_right={:.17e} E_left={e_left:.17e} E_right={e_right:.17e} resid_rel={resid_rel:.17e} ke={ke:.17e}",
            relax.reaction_left, relax.reaction_right
        );
        let c_cont_fine = stiffness_tensor(|n| aniso_mat.micromodulus(n), delta, 32, 64);
        for (row_idx, row) in c_cont_fine.iter().enumerate() {
            println!(
                "CCONT_ROW row={row_idx} c0={:.17e} c1={:.17e} c2={:.17e} c3={:.17e} c4={:.17e} c5={:.17e}",
                row[0], row[1], row[2], row[3], row[4], row[5]
            );
        }
        println!("OFF_AXIS_TENSION_DONE");
    }
}
