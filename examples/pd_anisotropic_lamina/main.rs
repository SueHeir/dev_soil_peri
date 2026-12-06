//! Validation driver for anisotropic bond-based peridynamics (`peri_aniso`).
//!
//! Deforms a 3D cubic lattice affinely under the six canonical Voigt strain
//! modes and their pairwise combinations to recover the full 6x6 effective
//! stiffness tensor `C_pd` of deep-interior points from the bond-based
//! strain-energy density `W_i = (1/4) sum_j c_ij(xi) s^2 r0 V_j`.
//!
//! Also evaluates:
//! - the deep-interior linear patch-test force residual `|F|_deep` from
//!   `aniso_force_on_point`;
//! - the continuum effective stiffness tensor `C_cont` from
//!   `peri_aniso::effective::stiffness_tensor`;
//! - when `CHECK_ISO_EQUIV=1` is set in the environment, a pointwise force
//!   comparison between `aniso_force_on_point` and `peri_bond::bond_based_force`.
//!
//! ```bash
//! cargo run --release --example pd_anisotropic_lamina --no-default-features \
//!   --features precision-double -- examples/pd_anisotropic_lamina/config.toml
//! ```

use std::collections::HashMap;

use peri_core::prelude::*;

fn applied_eps() -> f64 {
    match std::env::var("PATCH_EPS") {
        Ok(v) => v
            .trim()
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("PATCH_EPS = '{v}' is not a float: {e}")),
        Err(_) => 1.0e-6,
    }
}

fn check_iso_equiv() -> bool {
    std::env::var("CHECK_ISO_EQUIV")
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

#[derive(Default)]
struct Done(bool);

/// Returns the symmetric 3x3 strain tensor corresponding to Voigt vector
/// `e = [e_xx, e_yy, e_zz, gamma_yz, gamma_xz, gamma_xy]`.
fn voigt_to_tensor(v: [f64; 6]) -> [[f64; 3]; 3] {
    [
        [v[0], 0.5 * v[5], 0.5 * v[4]],
        [0.5 * v[5], v[1], 0.5 * v[3]],
        [0.5 * v[4], 0.5 * v[3], v[2]],
    ]
}

fn apply_affine(atoms: &mut Atom, ref_pos: &[[f64; 3]], eps: [[f64; 3]; 3]) {
    for i in 0..atoms.len() {
        let x = ref_pos[i];
        for d in 0..3 {
            let u: f64 = (0..3).map(|k| eps[d][k] * x[k]).sum();
            atoms.pos[i][d] = (x[d] + u) as Real;
        }
    }
}

fn build_tag_map(atoms: &Atom) -> HashMap<u32, usize> {
    let mut map = HashMap::with_capacity(atoms.len());
    for i in 0..atoms.len() {
        map.insert(atoms.tag[i], i);
    }
    map
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriAnisoDataPlugin);
    app.add_resource(Done::default());
    app.add_update_system(measure, ParticleSimScheduleSet::PostForce);
    app.start();
}

#[allow(clippy::too_many_arguments)]
fn measure(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    aniso_table: Res<AnisoMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut done: ResMut<Done>,
) {
    if done.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        let pd = registry.expect::<PeriAtom>("measure");
        if !pd.n0.iter().take(nlocal).any(|&n| n > 0.0) {
            return;
        }
    }
    done.0 = true;

    assert_eq!(
        atoms.len(),
        nlocal,
        "pd_anisotropic_lamina is a single-process gate: run with --no-default-features"
    );
    assert_eq!(comm.size(), 1, "pd_anisotropic_lamina expects one rank");

    let delta = table.horizon;
    let dx = {
        let pd = registry.expect::<PeriAtom>("measure");
        pd.volume[0].cbrt()
    };
    let eps = applied_eps();
    let map = build_tag_map(&atoms);

    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    // Determine bounding box of lattice to identify family-complete interior
    // points (distance > delta from every face).
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &ref_pos {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let interior: Vec<bool> = ref_pos
        .iter()
        .map(|p| (0..3).all(|d| p[d] - lo[d] > delta && hi[d] - p[d] > delta))
        .collect();
    let deep: Vec<usize> = {
        let bond_store = registry.expect::<BondStore>("measure");
        (0..nlocal)
            .filter(|&i| {
                interior[i]
                    && bond_store.bonds[i].iter().all(|b| {
                        map.get(&b.partner_tag)
                            .map(|&j| j >= nlocal || interior[j])
                            .unwrap_or(true)
                    })
            })
            .collect()
    };
    let n_interior = interior.iter().filter(|&&b| b).count();
    let n_deep = deep.len();
    assert!(
        n_deep > 0,
        "lattice must be large enough to have deep-interior points"
    );

    let nbonds_deep = {
        let bond_store = registry.expect::<BondStore>("measure");
        bond_store.bonds[deep[0]].len()
    };

    let mat = &aniso_table.materials[0];
    println!(
        "MESH npoints={nlocal} n_interior={n_interior} n_deep={n_deep} nbonds_deep={nbonds_deep} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6}",
        delta / dx
    );
    println!(
        "ANISO dir_x={:.17e} dir_y={:.17e} dir_z={:.17e} law={:?}",
        mat.direction[0], mat.direction[1], mat.direction[2], mat.law
    );
    println!("STRAIN eps={eps:.17e}");

    // Helper: mean deep-interior strain-energy density for a Voigt strain vector.
    let mut eval_energy_and_patch = |v: [f64; 6]| -> (f64, f64) {
        let tensor = voigt_to_tensor(v);
        apply_affine(&mut atoms, &ref_pos, tensor);
        let bond_store = registry.expect::<BondStore>("measure");
        let pd = registry.expect::<PeriAtom>("measure");
        let mut w_sum = 0.0f64;
        let mut f_max = 0.0f64;
        for &i in &deep {
            w_sum += aniso_strain_energy_density_on_point(
                i,
                &atoms,
                &pd,
                &bond_store,
                &aniso_table,
                &domain,
                &map,
            );
            let f = aniso_force_on_point(i, &atoms, &pd, &bond_store, &aniso_table, &domain, &map);
            let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            f_max = f_max.max(fmag);
        }
        (w_sum / n_deep as f64, f_max)
    };

    // Recover 6x6 Voigt stiffness matrix C_pd by polarization:
    //   C_II = 2 * W(e_I) / eps^2
    //   C_IJ = (W(e_I + e_J) - W(e_I) - W(e_J)) / eps^2
    let mut w_diag = [0.0f64; 6];
    let mut c_pd = [[0.0f64; 6]; 6];
    let mut patch_max = 0.0f64;

    for i in 0..6 {
        let mut v = [0.0f64; 6];
        v[i] = eps;
        let (w, fmax) = eval_energy_and_patch(v);
        w_diag[i] = w;
        c_pd[i][i] = 2.0 * w / (eps * eps);
        patch_max = patch_max.max(fmax);
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let mut v = [0.0f64; 6];
            v[i] = eps;
            v[j] = eps;
            let (w_ij, fmax) = eval_energy_and_patch(v);
            let cij = (w_ij - w_diag[i] - w_diag[j]) / (eps * eps);
            c_pd[i][j] = cij;
            c_pd[j][i] = cij;
            patch_max = patch_max.max(fmax);
        }
    }

    println!("PATCHTEST f_deep_max={patch_max:.17e}");
    for (row_idx, row) in c_pd.iter().enumerate() {
        println!(
            "CPD_ROW row={row_idx} c0={:.17e} c1={:.17e} c2={:.17e} c3={:.17e} c4={:.17e} c5={:.17e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }

    // Continuum effective stiffness tensor from peri_aniso::effective.
    let c_cont = stiffness_tensor(|n| mat.micromodulus(n), delta, 32, 64);
    for (row_idx, row) in c_cont.iter().enumerate() {
        println!(
            "CCONT_ROW row={row_idx} c0={:.17e} c1={:.17e} c2={:.17e} c3={:.17e} c4={:.17e} c5={:.17e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }

    // Optional isotropic equivalence check against peri_bond::bond_based_force.
    if check_iso_equiv() {
        let test_strain = [[eps, 0.5 * eps, 0.0], [0.5 * eps, -0.5 * eps, 0.0], [0.0, 0.0, 0.25 * eps]];
        apply_affine(&mut atoms, &ref_pos, test_strain);
        let f_aniso: Vec<[f64; 3]> = {
            let bond_store = registry.expect::<BondStore>("iso_equiv");
            let pd = registry.expect::<PeriAtom>("iso_equiv");
            (0..nlocal)
                .map(|i| {
                    aniso_force_on_point(i, &atoms, &pd, &bond_store, &aniso_table, &domain, &map)
                })
                .collect()
        };
        for i in 0..nlocal {
            atoms.force[i] = [0.0; 3];
        }
        // Compute reference scalar bond-based force directly using table.micromodulus_ij
        let f_bond: Vec<[f64; 3]> = {
            let bond_store = registry.expect::<BondStore>("iso_equiv");
            let pd = registry.expect::<PeriAtom>("iso_equiv");
            let mut out = vec![[0.0f64; 3]; nlocal];
            for i in 0..nlocal {
                let vi = pd.volume[i];
                let ti = atoms.atom_type[i] as usize;
                let xi = atoms.pos[i];
                for bond in &bond_store.bonds[i] {
                    if bond.bond_type != BOND_INTACT {
                        continue;
                    }
                    let Some(&j) = map.get(&bond.partner_tag) else {
                        continue;
                    };
                    let dx = atoms.pos[j][0] as f64 - xi[0] as f64;
                    let dy = atoms.pos[j][1] as f64 - xi[1] as f64;
                    let dz = atoms.pos[j][2] as f64 - xi[2] as f64;
                    let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
                    if ylen == 0.0 {
                        continue;
                    }
                    let s = (ylen - bond.r0) / bond.r0;
                    let tj = atoms.atom_type[j] as usize;
                    let c = table.micromodulus_ij(ti, tj);
                    let coeff = c * s * vi * pd.volume[j] / ylen;
                    out[i][0] += coeff * dx;
                    out[i][1] += coeff * dy;
                    out[i][2] += coeff * dz;
                }
            }
            out
        };
        let mut worst = 0.0f64;
        for (a, b) in f_aniso.iter().zip(f_bond.iter()) {
            for k in 0..3 {
                worst = worst.max((a[k] - b[k]).abs());
            }
        }
        println!("ISO_EQUIV max_abs_diff_N={worst:.17e}");
    }

    // Restore reference positions.
    for i in 0..atoms.len() {
        atoms.pos[i] = [
            ref_pos[i][0] as Real,
            ref_pos[i][1] as Real,
            ref_pos[i][2] as Real,
        ];
    }
    println!("ANISO_LAMINA_DONE");
}
