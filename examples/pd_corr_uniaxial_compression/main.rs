//! Stabilised correspondence peridynamics validation driver:
//!
//! 1. `uniaxial_compression`: Free-standing 3-D neo-Hookean bar compressed to
//!    50% axial strain (`lambda_1 = 0.50`) via axial-only end collars and
//!    incremental quenched dynamics (QuickMin). Lateral expansion `lambda_2`,
//!    Cauchy/PK1 stresses, and collar reactions are emergent predictions
//!    compared against the exact Bonet & Wood compressible neo-Hookean solution
//!    across both `delta`-convergence and `m`-convergence ladders.
//! 2. `random_zero_energy`: 3-D periodic cubic lattice perturbed with a
//!    deterministic seeded random displacement + velocity field under explicit
//!    Velocity-Verlet dynamics, comparing `g = 0` (unstabilised) against
//!    `g > 0` (stabilised).
//! 3. `objectivity_50pct`: Frame-indifference (rigid-rotation objectivity)
//!    under both pure rigid rotation and 50% uniaxial compression plus a
//!    non-affine perturbation, verifying `F`, `P`, `sigma`, `W`, and total
//!    force (correspondence + stabilisation) transform objectively.
//! 4. `small_strain_lps`: Small-strain (`eps = -1e-4`) free-standing bar
//!    comparison between `peri_corr` (stabilised neo-Hookean) and `peri_state`
//!    (ordinary state-based LPS).

use peri_core::prelude::*;
use peri_corr::tensor::{frob, mul, sub, transpose, Mat3};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct BenchConfig {
    /// Execution mode:
    /// - `"uniaxial_compression"`
    /// - `"random_zero_energy"`
    /// - `"objectivity_50pct"`
    /// - `"small_strain_lps"`
    #[serde(default = "default_mode")]
    mode: String,
    /// Bar / block reference-box lower corner [m].
    #[serde(default)]
    min: [f64; 3],
    /// Bar / block reference-box upper corner [m].
    #[serde(default = "default_max")]
    max: [f64; 3],
    /// Target axial stretch `lambda_1` (e.g. `0.50` for 50% compression).
    #[serde(default = "default_lambda_target")]
    lambda_target: f64,
    /// Collar thickness at each x end [m] (`>= delta`).
    #[serde(default = "default_collar")]
    collar: f64,
    /// Number of incremental loading stages from `1.0` to `lambda_target`.
    #[serde(default = "default_ramp_stages")]
    ramp_stages: usize,
    /// Steps per loading stage (ramp + QuickMin relaxation).
    #[serde(default = "default_stage_steps")]
    stage_steps: usize,
    /// Steps at the start of each stage over which collar x ramps linearly.
    #[serde(default = "default_ramp_steps")]
    ramp_steps: usize,
    /// Diagnostic reporting interval [steps].
    #[serde(default = "default_report_every")]
    report_every: usize,
    /// Random perturbation seed for `random_zero_energy`.
    #[serde(default = "default_seed")]
    seed: u64,
    /// Random initial displacement half-amplitude [m] for `random_zero_energy`.
    #[serde(default = "default_disp_amp")]
    disp_amp: f64,
    /// Random initial velocity half-amplitude [m/s] for `random_zero_energy`.
    #[serde(default = "default_vel_amp")]
    vel_amp: f64,
    /// Which solver to run in `small_strain_lps`: `"corr"` or `"lps"`.
    #[serde(default = "default_solver")]
    solver: String,
}

fn default_mode() -> String {
    "uniaxial_compression".to_string()
}
fn default_max() -> [f64; 3] {
    [0.024, 0.012, 0.012]
}
fn default_lambda_target() -> f64 {
    0.50
}
fn default_collar() -> f64 {
    0.0024
}
fn default_ramp_stages() -> usize {
    5
}
fn default_stage_steps() -> usize {
    1200
}
fn default_ramp_steps() -> usize {
    200
}
fn default_report_every() -> usize {
    200
}
fn default_seed() -> u64 {
    20261206
}
fn default_disp_amp() -> f64 {
    1.0e-6
}
fn default_vel_amp() -> f64 {
    0.10
}
fn default_solver() -> String {
    "corr".to_string()
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            min: [0.0; 3],
            max: default_max(),
            lambda_target: default_lambda_target(),
            collar: default_collar(),
            ramp_stages: default_ramp_stages(),
            stage_steps: default_stage_steps(),
            ramp_steps: default_ramp_steps(),
            report_every: default_report_every(),
            seed: default_seed(),
            disp_amp: default_disp_amp(),
            vel_amp: default_vel_amp(),
            solver: default_solver(),
        }
    }
}

/// Exact Bonet & Wood compressible neo-Hookean lateral stretch `lambda_2`
/// satisfying `sigma_22 = sigma_33 = 0` at axial stretch `lambda_1`:
/// `mu * (lambda_2^2 - 1) + lambda * ln(lambda_1 * lambda_2^2) = 0`.
fn exact_unconfined_lambda2(lambda_1: f64, nh: &NeoHookean) -> f64 {
    let mut x = lambda_1.powf(-0.3).powi(2).max(1.0e-6); // x = lambda_2^2
    for _ in 0..80 {
        let j = lambda_1 * x;
        let f = nh.mu * (x - 1.0) + nh.lambda * j.ln();
        let df = nh.mu + nh.lambda / x;
        let step = f / df;
        x = (x - step).max(1.0e-12);
        if step.abs() < 1.0e-15 * x {
            break;
        }
    }
    x.sqrt()
}

/// SplitMix64 deterministic PRNG returning uniform values in `[-1.0, 1.0]`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

fn rodrigues_rotation(axis: [f64; 3], angle: f64) -> Mat3 {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [ux, uy, uz] = [axis[0] / len, axis[1] / len, axis[2] / len];
    let c = angle.cos();
    let s = angle.sin();
    let t = 1.0 - c;
    [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
        [t * uy * ux + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
        [t * uz * ux - s * uy, t * uz * uy + s * ux, t * uz * uz + c],
    ]
}

fn mat_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

fn assert_serial(comm: Res<CommResource>) {
    assert_eq!(
        comm.size(),
        1,
        "pd_corr_uniaxial_compression is single-process only (run with --no-default-features)"
    );
}

// ── Mode 1 & 4: Uniaxial compression (corr) and small-strain LPS ──────────────

#[derive(Default)]
struct BarState {
    started: bool,
    reaction_left: f64,
    reaction_right: f64,
}

fn current_stage_lambda(step: usize, bench: &BenchConfig) -> (usize, usize, f64) {
    let stages = bench.ramp_stages.max(1);
    let stage_steps = bench.stage_steps.max(1);
    let stage = (step / stage_steps).min(stages - 1);
    let local_step = step - stage * stage_steps;

    let lam_prev = 1.0 + (bench.lambda_target - 1.0) * (stage as f64 / stages as f64);
    let lam_next = 1.0 + (bench.lambda_target - 1.0) * ((stage + 1) as f64 / stages as f64);

    let ramp = bench.ramp_steps;
    let frac = if ramp == 0 || local_step >= ramp {
        1.0
    } else {
        (local_step + 1) as f64 / ramp as f64
    };
    let lam = lam_prev + frac * (lam_next - lam_prev);
    (stage, local_step, lam)
}

fn bar_family_ready(registry: &AtomDataRegistry, nlocal: usize, is_lps: bool) -> bool {
    if is_lps {
        let st = registry.expect::<PeriStateAtom>("bar_family_ready");
        st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0)
    } else {
        let corr = registry.expect::<PeriCorrAtom>("bar_family_ready");
        corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0)
    }
}

fn bar_apply_collars(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    bench: Res<BenchConfig>,
    run_state: Res<RunState>,
    mut state: ResMut<BarState>,
) {
    let nlocal = atoms.nlocal() as usize;
    let is_lps = bench.mode == "small_strain_lps" && bench.solver == "lps";
    if nlocal == 0 || !bar_family_ready(&registry, nlocal, is_lps) {
        return;
    }
    state.started = true;
    let pd = registry.expect::<PeriAtom>("bar_apply_collars");
    let (_, _, lam) = current_stage_lambda(run_state.total_cycle, &bench);
    let xc = 0.5 * (bench.min[0] + bench.max[0]);
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < bench.min[0] + bench.collar || x0 > bench.max[0] - bench.collar {
            atoms.pos[i][0] = (xc + lam * (x0 - xc)) as Real;
            atoms.vel[i][0] = 0.0;
        }
    }
}

fn bar_collar_reactions(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    bench: Res<BenchConfig>,
    mut state: ResMut<BarState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !state.started {
        return;
    }
    let pd = registry.expect::<PeriAtom>("bar_collar_reactions");
    let mut left = 0.0f64;
    let mut right = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < bench.min[0] + bench.collar {
            left += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        } else if x0 > bench.max[0] - bench.collar {
            right += atoms.force[i][0] as f64;
            atoms.force[i][0] = 0.0;
            atoms.vel[i][0] = 0.0;
        }
    }
    state.reaction_left = left;
    state.reaction_right = right;
}

fn bar_quickmin_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    bench: Res<BenchConfig>,
    state: Res<BarState>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !state.started {
        return;
    }

    // QuickMin: zero velocity whenever it opposes the force.
    for i in 0..nlocal {
        let f = atoms.force[i];
        let v = atoms.vel[i];
        let p = (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) as f64;
        if p < 0.0 {
            atoms.vel[i] = [0.0; 3];
        }
    }

    let step = run_state.total_cycle;
    let total_steps = run_config.current_stage(0).steps as usize;
    let stage_steps = bench.stage_steps.max(1);
    let stage_end = (step + 1) % stage_steps == 0;
    let last = step + 1 >= total_steps;
    if !last && !stage_end && (bench.report_every == 0 || step % bench.report_every != 0) {
        return;
    }

    let is_lps = bench.mode == "small_strain_lps" && bench.solver == "lps";
    let pd = registry.expect::<PeriAtom>("bar_quickmin_and_report");
    let mat = &table.materials[0];
    let nh = NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio);
    let delta = table.horizon;
    let dx = cell_spacing(pd.volume[0]);
    let (_, _, lam1_cmd) = current_stage_lambda(step, &bench);
    let lam2_exact = exact_unconfined_lambda2(lam1_cmd, &nh);
    let j_exact = lam1_cmd * lam2_exact * lam2_exact;
    let f_exact: Mat3 = [
        [lam1_cmd, 0.0, 0.0],
        [0.0, lam2_exact, 0.0],
        [0.0, 0.0, lam2_exact],
    ];
    let p_exact = nh.pk1(&f_exact).unwrap();
    let sig_exact = nh.cauchy(&f_exact).unwrap();
    let p11_exact = p_exact[0][0];
    let sig11_exact = sig_exact[0][0];

    let h = bench.max[1] - bench.min[1];
    let w = bench.max[2] - bench.min[2];
    let area = h * w;
    let xc = 0.5 * (bench.min[0] + bench.max[0]);
    let yc = 0.5 * (bench.min[1] + bench.max[1]);
    let zc = 0.5 * (bench.min[2] + bench.max[2]);

    // Residual force on free points normalized by characteristic axial column force.
    let f_ref = p11_exact.abs().max(mat.youngs_mod * 1.0e-6) * dx * dx;
    let mut resid = 0.0f64;
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        let v = atoms.vel[i];
        ke += 0.5
            * atoms.mass[i] as f64
            * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
        if x0 < bench.min[0] + bench.collar || x0 > bench.max[0] - bench.collar {
            continue;
        }
        let f = atoms.force[i];
        let fm = ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt();
        resid = resid.max(fm);
    }
    let resid_rel = resid / f_ref;

    // Mid-span band: |x0 - xc| <= 0.20 * L, clear of end collars.
    let lx = bench.max[0] - bench.min[0];
    let half_band = (0.20 * lx).min(0.5 * lx - bench.collar - 0.5 * delta).max(dx);
    let mut sxx = 0.0f64;
    let mut sx_pos = 0.0f64;
    let mut syy = 0.0f64;
    let mut sy_pos = 0.0f64;
    let mut szz = 0.0f64;
    let mut sz_pos = 0.0f64;
    let mut l2_num = 0.0f64;
    let mut l2_den = 0.0f64;
    let mut n_band = 0usize;

    let mut p11_int_sum = 0.0f64;
    let mut sig11_int_sum = 0.0f64;
    let mut sig_lat_int_sum = 0.0f64;
    let mut n_int = 0usize;
    let mut valid_count = 0usize;

    let corr_opt = if is_lps {
        None
    } else {
        Some(registry.expect::<PeriCorrAtom>("bar_quickmin_and_report"))
    };

    for i in 0..nlocal {
        if let Some(corr) = corr_opt.as_deref() {
            if corr.valid[i] > 0.5 {
                valid_count += 1;
            }
        } else {
            valid_count += 1;
        }
        let x0 = pd.ref_pos[i][0];
        let y0 = pd.ref_pos[i][1];
        let z0 = pd.ref_pos[i][2];
        if (x0 - xc).abs() > half_band {
            continue;
        }
        let rx = x0 - xc;
        let ry = y0 - yc;
        let rz = z0 - zc;
        let px = atoms.pos[i][0] as f64 - xc;
        let py = atoms.pos[i][1] as f64 - yc;
        let pz = atoms.pos[i][2] as f64 - zc;

        sxx += rx * rx;
        sx_pos += rx * px;
        syy += ry * ry;
        sy_pos += ry * py;
        szz += rz * rz;
        sz_pos += rz * pz;

        let ux = px - rx;
        let uy = py - ry;
        let uz = pz - rz;
        let ux_ex = (lam1_cmd - 1.0) * rx;
        let uy_ex = (lam2_exact - 1.0) * ry;
        let uz_ex = (lam2_exact - 1.0) * rz;
        let ex = ux - ux_ex;
        let ey = uy - uy_ex;
        let ez = uz - uz_ex;
        l2_num += ex * ex + ey * ey + ez * ez;
        l2_den += ux_ex * ux_ex + uy_ex * uy_ex + uz_ex * uz_ex;
        n_band += 1;

        // Deep-interior points (at least delta from lateral faces) for local stress readout.
        let clear_y = y0 >= bench.min[1] + delta && y0 <= bench.max[1] - delta;
        let clear_z = z0 >= bench.min[2] + delta && z0 <= bench.max[2] - delta;
        if clear_y && clear_z {
            if let Some(corr) = corr_opt.as_deref() {
                if corr.valid[i] > 0.5 {
                    let f_i = flat_to_mat3(&corr.def_grad[i]);
                    let p_i = flat_to_mat3(&corr.pk1[i]);
                    if let Some(sig_i) = nh.cauchy(&f_i) {
                        p11_int_sum += p_i[0][0];
                        sig11_int_sum += sig_i[0][0];
                        sig_lat_int_sum += 0.5 * (sig_i[1][1].abs() + sig_i[2][2].abs());
                        n_int += 1;
                    }
                }
            }
        }
    }

    let lam1_meas = if sxx > 0.0 { sx_pos / sxx } else { f64::NAN };
    let lam2_meas = if syy > 0.0 && szz > 0.0 {
        0.5 * (sy_pos / syy + sz_pos / szz)
    } else {
        f64::NAN
    };
    let l2_rel = if l2_den > 0.0 {
        (l2_num / l2_den).sqrt()
    } else {
        f64::NAN
    };
    let r_avg = 0.5 * (state.reaction_right - state.reaction_left);
    let r_bal = if r_avg.abs() > 0.0 {
        (state.reaction_right + state.reaction_left).abs() / r_avg.abs()
    } else {
        f64::NAN
    };
    // Reaction on right collar balances internal force: under compression, internal
    // force pushes right collar in +x, so applied external force is -reaction_right;
    // P_11 = -r_avg / area has the same sign as p11_exact (< 0 in compression).
    let p11_collar = -r_avg / area;
    let p11_int = if n_int > 0 {
        p11_int_sum / n_int as f64
    } else {
        f64::NAN
    };
    let sig11_int = if n_int > 0 {
        sig11_int_sum / n_int as f64
    } else {
        f64::NAN
    };
    let sig_lat_int = if n_int > 0 {
        sig_lat_int_sum / n_int as f64
    } else {
        f64::NAN
    };

    if stage_end || last {
        println!(
            "STAGE step={} lam1_cmd={:.6} lam1_meas={:.8} lam2_meas={:.8} lam2_exact={:.8} \
             p11_collar={:.8e} p11_int={:.8e} p11_exact={:.8e} sig11_int={:.8e} sig11_exact={:.8e} \
             sig_lat_int={:.6e} l2_rel={:.6e} resid_rel={:.6e} r_bal={:.6e} ke={:.6e} \
             n_band={} n_int={} valid={}/{} j_exact={:.8}",
            step + 1,
            lam1_cmd,
            lam1_meas,
            lam2_meas,
            lam2_exact,
            p11_collar,
            p11_int,
            p11_exact,
            sig11_int,
            sig11_exact,
            sig_lat_int,
            l2_rel,
            resid_rel,
            r_bal,
            ke,
            n_band,
            n_int,
            valid_count,
            nlocal,
            j_exact,
        );
    } else {
        println!(
            "STEP step={} lam1_cmd={:.4} lam2_meas={:.6} p11_collar={:.6e} l2_rel={:.4e} resid_rel={:.4e}",
            step + 1,
            lam1_cmd,
            lam2_meas,
            p11_collar,
            l2_rel,
            resid_rel,
        );
    }

    if last {
        // Print x-plane-averaged axial displacement profile across the free span
        // for m-convergence self-difference computation.
        let mut planes: std::collections::BTreeMap<i64, (f64, f64, usize)> =
            std::collections::BTreeMap::new();
        for i in 0..nlocal {
            let x0 = pd.ref_pos[i][0];
            if x0 < bench.min[0] + bench.collar || x0 > bench.max[0] - bench.collar {
                continue;
            }
            let key = (x0 / (0.1 * dx)).round() as i64;
            let ux = atoms.pos[i][0] as f64 - x0;
            let entry = planes.entry(key).or_insert((0.0, 0.0, 0));
            entry.0 += x0;
            entry.1 += ux;
            entry.2 += 1;
        }
        for (_, (sx, su, cnt)) in planes {
            println!(
                "PROFILE x0={:.8e} ux={:.12e} count={}",
                sx / cnt as f64,
                su / cnt as f64,
                cnt
            );
        }
        println!(
            "SUMMARY mode={} solver={} dx={:.8e} delta={:.8e} m={:.4} lam1_cmd={:.6} \
             lam1_meas={:.8} lam2_meas={:.8} lam2_exact={:.8} p11_collar={:.10e} \
             p11_int={:.10e} p11_exact={:.10e} sig11_int={:.10e} sig11_exact={:.10e} \
             sig_lat_int={:.6e} l2_rel={:.8e} resid_rel={:.8e} r_bal={:.8e} valid={}/{}",
            bench.mode,
            bench.solver,
            dx,
            delta,
            delta / dx,
            lam1_cmd,
            lam1_meas,
            lam2_meas,
            lam2_exact,
            p11_collar,
            p11_int,
            p11_exact,
            sig11_int,
            sig11_exact,
            sig_lat_int,
            l2_rel,
            resid_rel,
            r_bal,
            valid_count,
            nlocal,
        );
    }
}

// ── Mode 2: Random-perturbation zero-energy-mode test ─────────────────────────

#[derive(Default)]
struct RandomPerturbState {
    seeded: bool,
    u_rms_init: f64,
    z_rms_init: f64,
    u_rms_max: f64,
    z_rms_max: f64,
    com_vel_max: f64,
}

fn min_image_box(mut d: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

fn compute_non_affine_rms(
    atoms: &Atom,
    corr: &PeriCorrAtom,
    bonds: &BondStore,
    domain: &Domain,
    map: &peri_corr::TagIndex,
) -> f64 {
    let nlocal = atoms.nlocal() as usize;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;
    for i in 0..nlocal {
        if corr.valid[i] <= 0.5 {
            continue;
        }
        let f_i = flat_to_mat3(&corr.def_grad[i]);
        let ref_i = corr.ref_pos[i];
        let pos_i = atoms.pos[i];
        for bond in &bonds.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let xi = min_image_box(
                [
                    corr.ref_pos[j][0] - ref_i[0],
                    corr.ref_pos[j][1] - ref_i[1],
                    corr.ref_pos[j][2] - ref_i[2],
                ],
                pflags,
                box_size,
            );
            let y = min_image_box(
                [
                    atoms.pos[j][0] as f64 - pos_i[0] as f64,
                    atoms.pos[j][1] as f64 - pos_i[1] as f64,
                    atoms.pos[j][2] as f64 - pos_i[2] as f64,
                ],
                pflags,
                box_size,
            );
            let f_xi = mat_vec(&f_i, xi);
            let dz = [y[0] - f_xi[0], y[1] - f_xi[1], y[2] - f_xi[2]];
            sum_sq += dz[0] * dz[0] + dz[1] * dz[1] + dz[2] * dz[2];
            count += 1;
        }
    }
    if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        0.0
    }
}

fn random_perturb_seed(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    bench: Res<BenchConfig>,
    mut st: ResMut<RandomPerturbState>,
) {
    if st.seeded {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !bar_family_ready(&registry, nlocal, false) {
        return;
    }
    st.seeded = true;
    let pd = registry.expect::<PeriAtom>("random_perturb_seed");
    let mut rng = SplitMix64(bench.seed);
    let mut du = vec![[0.0f64; 3]; nlocal];
    let mut dv = vec![[0.0f64; 3]; nlocal];
    let mut mean_u = [0.0f64; 3];
    let mut mean_v = [0.0f64; 3];
    for i in 0..nlocal {
        for k in 0..3 {
            du[i][k] = bench.disp_amp * rng.next_signed();
            dv[i][k] = bench.vel_amp * rng.next_signed();
            mean_u[k] += du[i][k];
            mean_v[k] += dv[i][k];
        }
    }
    for k in 0..3 {
        mean_u[k] /= nlocal as f64;
        mean_v[k] /= nlocal as f64;
    }
    let mut u_sq = 0.0f64;
    for i in 0..nlocal {
        for k in 0..3 {
            du[i][k] -= mean_u[k];
            dv[i][k] -= mean_v[k];
            atoms.pos[i][k] = (pd.ref_pos[i][k] + du[i][k]) as Real;
            atoms.vel[i][k] = dv[i][k] as Real;
            u_sq += du[i][k] * du[i][k];
        }
    }
    st.u_rms_init = (u_sq / nlocal as f64).sqrt();
    st.u_rms_max = st.u_rms_init;
}

fn random_perturb_report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    bench: Res<BenchConfig>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    mut st: ResMut<RandomPerturbState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !st.seeded {
        return;
    }
    let step = run_state.total_cycle;
    let total_steps = run_config.current_stage(0).steps as usize;
    let last = step + 1 >= total_steps;
    let sample = step == 0 || last || (bench.report_every > 0 && (step + 1) % bench.report_every == 0);
    if !sample {
        return;
    }

    let pd = registry.expect::<PeriAtom>("random_perturb_report");
    let corr = registry.expect::<PeriCorrAtom>("random_perturb_report");
    let bonds = registry.expect::<BondStore>("random_perturb_report");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut u_sq = 0.0f64;
    let mut ke = 0.0f64;
    let mut mom = [0.0f64; 3];
    let mut mass_tot = 0.0f64;
    let mut all_finite = true;
    for i in 0..nlocal {
        let u = min_image_box(
            [
                atoms.pos[i][0] as f64 - pd.ref_pos[i][0],
                atoms.pos[i][1] as f64 - pd.ref_pos[i][1],
                atoms.pos[i][2] as f64 - pd.ref_pos[i][2],
            ],
            pflags,
            box_size,
        );
        let v = [atoms.vel[i][0] as f64, atoms.vel[i][1] as f64, atoms.vel[i][2] as f64];
        let m = atoms.mass[i] as f64;
        if !(u[0].is_finite() && u[1].is_finite() && u[2].is_finite()
            && v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
        {
            all_finite = false;
        }
        u_sq += u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for k in 0..3 {
            mom[k] += m * v[k];
        }
        mass_tot += m;
    }
    let u_rms = (u_sq / nlocal as f64).sqrt();
    let com_vel = vec_norm([mom[0] / mass_tot, mom[1] / mass_tot, mom[2] / mass_tot]);
    let map = peri_corr::tag_index_map(&atoms);
    let z_rms = compute_non_affine_rms(&atoms, &corr, &bonds, &domain, &map);

    if st.z_rms_init == 0.0 && z_rms > 0.0 {
        st.z_rms_init = z_rms;
        st.z_rms_max = z_rms;
    }
    st.u_rms_max = st.u_rms_max.max(u_rms);
    st.z_rms_max = st.z_rms_max.max(z_rms);
    st.com_vel_max = st.com_vel_max.max(com_vel);

    let t = (step + 1) as f64 * atoms.dt as f64;
    println!(
        "ZEM_TRACE step={} t={:.8e} g={:.4} u_rms={:.8e} z_rms={:.8e} ke={:.8e} com_vel={:.6e}",
        step + 1,
        t,
        cfg.stabilisation_coeff,
        u_rms,
        z_rms,
        ke,
        com_vel,
    );

    if last {
        println!(
            "ZEM_SUMMARY g={:.4} seed={} u_rms_init={:.8e} u_rms_final={:.8e} u_rms_max={:.8e} \
             u_growth={:.6} z_rms_init={:.8e} z_rms_final={:.8e} z_rms_max={:.8e} \
             z_growth={:.6} com_vel_max={:.6e} all_finite={}",
            cfg.stabilisation_coeff,
            bench.seed,
            st.u_rms_init,
            u_rms,
            st.u_rms_max,
            u_rms / st.u_rms_init.max(1.0e-30),
            st.z_rms_init,
            z_rms,
            st.z_rms_max,
            z_rms / st.z_rms_init.max(1.0e-30),
            st.com_vel_max,
            all_finite,
        );
    }
}

// ── Mode 3: Rigid-rotation objectivity under 50% compression + non-affine ─────

#[derive(Default)]
struct ObjectivityDone(bool);

fn run_objectivity_check(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    bench: Res<BenchConfig>,
    mut done: ResMut<ObjectivityDone>,
) {
    if done.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !bar_family_ready(&registry, nlocal, false) {
        return;
    }
    done.0 = true;

    let pd = registry.expect::<PeriAtom>("objectivity");
    let bonds = registry.expect::<BondStore>("objectivity");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("objectivity");
    let map = peri_corr::tag_index_map(&atoms);
    let mat = &table.materials[0];
    let nh = NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio);

    let center = [
        0.5 * (bench.min[0] + bench.max[0]),
        0.5 * (bench.min[1] + bench.max[1]),
        0.5 * (bench.min[2] + bench.max[2]),
    ];
    let q = rodrigues_rotation([1.0, -2.0, 3.0], 53.0_f64.to_radians());
    let qt = transpose(&q);

    // Part A: Pure rigid rotation y = c + Q (X - c) -> sigma = 0, W = 0, f = 0.
    for i in 0..nlocal {
        let r = [
            pd.ref_pos[i][0] - center[0],
            pd.ref_pos[i][1] - center[1],
            pd.ref_pos[i][2] - center[2],
        ];
        let qr = mat_vec(&q, r);
        atoms.pos[i] = [
            (center[0] + qr[0]) as Real,
            (center[1] + qr[1]) as Real,
            (center[2] + qr[2]) as Real,
        ];
    }
    compute_kinematics_and_stress(&atoms, &pd, &mut corr, &bonds, &table, &cfg, &domain, &map);
    let mut pure_sig_max = 0.0f64;
    let mut pure_w_max = 0.0f64;
    let mut pure_f_max = 0.0f64;
    for i in 0..nlocal {
        let f_i = flat_to_mat3(&corr.def_grad[i]);
        let sig_i = nh.cauchy(&f_i).unwrap();
        let w_i = nh.energy(&f_i).unwrap();
        let force_i = corr_force_on_point(i, &atoms, &pd, &corr, &bonds, &table, &cfg, &domain, &map);
        pure_sig_max = pure_sig_max.max(frob(&sig_i) / mat.youngs_mod);
        pure_w_max = pure_w_max.max(w_i.abs() / mat.youngs_mod);
        pure_f_max = pure_f_max.max(vec_norm(force_i));
    }

    // Part B: 50% unconfined uniaxial compression + non-affine perturbation,
    // then superpose rigid rotation Q and verify F, P, sigma, W, and total
    // force (correspondence + stabilisation) transform objectively.
    let lam1 = bench.lambda_target;
    let lam2 = exact_unconfined_lambda2(lam1, &nh);
    let mut rng = SplitMix64(bench.seed);
    let mut y_base = vec![[0.0f64; 3]; nlocal];
    for i in 0..nlocal {
        let rx = pd.ref_pos[i][0] - center[0];
        let ry = pd.ref_pos[i][1] - center[1];
        let rz = pd.ref_pos[i][2] - center[2];
        // Small non-affine perturbation (1e-5 m) activates stabilisation T_s != 0.
        let pert = [
            1.0e-5 * rng.next_signed(),
            1.0e-5 * rng.next_signed(),
            1.0e-5 * rng.next_signed(),
        ];
        y_base[i] = [lam1 * rx + pert[0], lam2 * ry + pert[1], lam2 * rz + pert[2]];
        atoms.pos[i] = [
            (center[0] + y_base[i][0]) as Real,
            (center[1] + y_base[i][1]) as Real,
            (center[2] + y_base[i][2]) as Real,
        ];
    }
    compute_kinematics_and_stress(&atoms, &pd, &mut corr, &bonds, &table, &cfg, &domain, &map);
    let f_base: Vec<Mat3> = (0..nlocal).map(|i| flat_to_mat3(&corr.def_grad[i])).collect();
    let p_base: Vec<Mat3> = (0..nlocal).map(|i| flat_to_mat3(&corr.pk1[i])).collect();
    let sig_base: Vec<Mat3> = (0..nlocal).map(|i| nh.cauchy(&f_base[i]).unwrap()).collect();
    let w_base: Vec<f64> = (0..nlocal).map(|i| nh.energy(&f_base[i]).unwrap()).collect();
    let force_base: Vec<[f64; 3]> = (0..nlocal)
        .map(|i| corr_force_on_point(i, &atoms, &pd, &corr, &bonds, &table, &cfg, &domain, &map))
        .collect();
    let force_scale = force_base
        .iter()
        .map(|f| vec_norm(*f))
        .fold(0.0f64, f64::max)
        .max(1.0e-30);

    // Apply superposed rigid rotation y' = c + Q y_base.
    for i in 0..nlocal {
        let qy = mat_vec(&q, y_base[i]);
        atoms.pos[i] = [
            (center[0] + qy[0]) as Real,
            (center[1] + qy[1]) as Real,
            (center[2] + qy[2]) as Real,
        ];
    }
    compute_kinematics_and_stress(&atoms, &pd, &mut corr, &bonds, &table, &cfg, &domain, &map);

    let mut err_f = 0.0f64;
    let mut err_p = 0.0f64;
    let mut err_sig = 0.0f64;
    let mut err_w = 0.0f64;
    let mut err_force = 0.0f64;
    for i in 0..nlocal {
        let f_rot = flat_to_mat3(&corr.def_grad[i]);
        let p_rot = flat_to_mat3(&corr.pk1[i]);
        let sig_rot = nh.cauchy(&f_rot).unwrap();
        let w_rot = nh.energy(&f_rot).unwrap();
        let force_rot = corr_force_on_point(i, &atoms, &pd, &corr, &bonds, &table, &cfg, &domain, &map);

        let qf = mul(&q, &f_base[i]);
        let qp = mul(&q, &p_base[i]);
        let qsigqt = mul(&mul(&q, &sig_base[i]), &qt);
        let qforce = mat_vec(&q, force_base[i]);

        err_f = err_f.max(frob(&sub(&f_rot, &qf)) / frob(&f_base[i]).max(1.0e-30));
        err_p = err_p.max(frob(&sub(&p_rot, &qp)) / frob(&p_base[i]).max(1.0e-30));
        err_sig = err_sig.max(frob(&sub(&sig_rot, &qsigqt)) / frob(&sig_base[i]).max(1.0e-30));
        err_w = err_w.max((w_rot - w_base[i]).abs() / w_base[i].abs().max(1.0e-30));
        let df = [
            force_rot[0] - qforce[0],
            force_rot[1] - qforce[1],
            force_rot[2] - qforce[2],
        ];
        err_force = err_force.max(vec_norm(df) / force_scale);
    }

    println!(
        "OBJ_SUMMARY g={:.4} lam1={:.4} pure_sig_rel={:.6e} pure_w_rel={:.6e} pure_f_max={:.6e} \
         rot_err_F={:.6e} rot_err_P={:.6e} rot_err_sig={:.6e} rot_err_W={:.6e} rot_err_force={:.6e}",
        cfg.stabilisation_coeff,
        lam1,
        pure_sig_max,
        pure_w_max,
        pure_f_max,
        err_f,
        err_p,
        err_sig,
        err_w,
        err_force,
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins);

    let bench = Config::load::<BenchConfig>(&mut app, "bench");
    let mode = bench.mode.clone();
    let solver = bench.solver.clone();

    match mode.as_str() {
        "uniaxial_compression" => {
            app.add_plugins(CorrespondenceDefaultPlugins);
            app.add_resource(BarState::default());
            app.add_setup_system(assert_serial, ScheduleSetupSet::PostSetup);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(bar_apply_collars, ParticleSimScheduleSet::PostInitialIntegration);
            app.add_update_system(bar_collar_reactions, ParticleSimScheduleSet::PostForce);
            app.add_update_system(bar_quickmin_and_report, ParticleSimScheduleSet::PostFinalIntegration);
        }
        "small_strain_lps" => {
            if solver == "lps" {
                app.add_plugins(StateBasedDefaultPlugins);
            } else {
                app.add_plugins(CorrespondenceDefaultPlugins);
            }
            app.add_resource(BarState::default());
            app.add_setup_system(assert_serial, ScheduleSetupSet::PostSetup);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(bar_apply_collars, ParticleSimScheduleSet::PostInitialIntegration);
            app.add_update_system(bar_collar_reactions, ParticleSimScheduleSet::PostForce);
            app.add_update_system(bar_quickmin_and_report, ParticleSimScheduleSet::PostFinalIntegration);
        }
        "random_zero_energy" => {
            app.add_plugins(CorrespondenceDefaultPlugins);
            app.add_resource(RandomPerturbState::default());
            app.add_setup_system(assert_serial, ScheduleSetupSet::PostSetup);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(random_perturb_seed, ParticleSimScheduleSet::PostInitialIntegration);
            app.add_update_system(random_perturb_report, ParticleSimScheduleSet::PostFinalIntegration);
        }
        "objectivity_50pct" => {
            app.add_plugins(CorrespondenceDefaultPlugins);
            app.add_resource(ObjectivityDone::default());
            app.add_setup_system(assert_serial, ScheduleSetupSet::PostSetup);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(run_objectivity_check, ParticleSimScheduleSet::PostForce);
        }
        other => panic!("unknown [bench] mode: {other:?}"),
    }

    app.start();
}
