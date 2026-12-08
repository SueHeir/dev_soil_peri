//! Validation driver for anisotropic bond-based effective stiffness recovery
//! (`soil_peri_aniso`).
//!
//! Deforms a 3D cubic lattice affinely under the six canonical Voigt strain
//! modes (`xx, yy, zz, yz, xz, xy`) and their fifteen pairwise combinations to
//! recover the full 6x6 effective stiffness tensor `C_pd` on the interior
//! point cloud from the bond-based strain-energy density
//! `W_i = (1/4) sum_j c_ij(xi) s^2 r0 V_j`.
//!
//! Compares `C_pd` and its transversely isotropic engineering constants
//! `(E_axial, E_transverse, nu_t, nu_a, G_axial)` against the continuum
//! effective stiffness `C_eff` evaluated by
//! `soil_peri_aniso::effective::stiffness_tensor` and
//! `soil_peri_aniso::effective::engineering_constants_transverse`, and verifies the
//! interior linear patch-test force residual via `aniso_force_on_point`.
//!
//! Run:
//! ```bash
//! cargo run --release --example pd_anisotropic_stiffness --no-default-features \
//!   --features precision-double -- examples/pd_anisotropic_stiffness/config.toml
//! ```

use std::collections::HashMap;

use soil_peri_core::prelude::*;

fn env_f64(name: &str, default: f64) -> f64 {
    match std::env::var(name) {
        Ok(v) => v
            .trim()
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("{name} = '{v}' is not a float: {e}")),
        Err(_) => default,
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or_else(|e| panic!("{name} = '{v}' is not a usize: {e}")),
        Err(_) => default,
    }
}

#[derive(Default)]
struct Done(bool);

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
    aniso_cfg: Res<AnisoConfig>,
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
        "pd_anisotropic_stiffness is a single-process gate: run with --no-default-features"
    );
    assert_eq!(comm.size(), 1, "pd_anisotropic_stiffness expects one rank");

    let delta = table.horizon;
    let dx = {
        let pd = registry.expect::<PeriAtom>("measure");
        pd.volume[0].cbrt()
    };
    let eps = env_f64("PATCH_EPS", 1.0e-6);
    let n_theta = env_usize("QUAD_N_THETA", 512);
    let n_phi = env_usize("QUAD_N_PHI", 128);
    let map = build_tag_map(&atoms);

    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    // Identify interior points whose full search horizon lies strictly
    // inside the lattice bounding box (distance > search_radius from every face).
    let search_radius = aniso_cfg.partial_volume.search_radius(delta, dx);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &ref_pos {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let interior: Vec<usize> = (0..nlocal)
        .filter(|&i| {
            let p = ref_pos[i];
            (0..3).all(|d| p[d] - lo[d] > search_radius && hi[d] - p[d] > search_radius)
        })
        .collect();
    let n_interior = interior.len();
    assert!(
        n_interior > 0,
        "lattice must be large enough to contain family-complete interior points"
    );

    let nbonds_interior = {
        let bond_store = registry.expect::<BondStore>("measure");
        let n0 = bond_store.bonds[interior[0]].len();
        for &i in &interior {
            assert_eq!(
                bond_store.bonds[i].len(),
                n0,
                "interior point {i} has {} bonds, expected {n0}",
                bond_store.bonds[i].len()
            );
        }
        n0
    };

    let mat = &aniso_table.materials[0];
    println!(
        "MESH npoints={nlocal} n_interior={n_interior} nbonds_interior={nbonds_interior} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6}",
        delta / dx
    );
    println!(
        "ANISO dir_x={:.17e} dir_y={:.17e} dir_z={:.17e} law={:?}",
        mat.direction[0], mat.direction[1], mat.direction[2], mat.law
    );
    println!("STRAIN eps={eps:.17e} quad_n_theta={n_theta} quad_n_phi={n_phi}");

    // Recover the 6x6 Voigt stiffness matrix C_pd by second-order central
    // energy polarization (cancels O(eps^3) odd finite-strain terms in W).
    let probe = {
        let bond_store = registry.expect::<BondStore>("measure");
        let pd = registry.expect::<PeriAtom>("measure");
        let aniso_atom = registry.expect::<PeriAnisoAtom>("measure");
        probe_voigt_stiffness_with_options(
            &mut atoms,
            &ref_pos,
            &interior,
            &pd,
            Some(&aniso_atom),
            &bond_store,
            &aniso_table,
            &domain,
            &map,
            eps,
            delta,
            aniso_cfg.partial_volume,
            aniso_cfg.surface_correction,
        )
    };
    let c_pd = probe.stiffness;
    let max_spread = probe.max_energy_spread_rel;
    let patch_max = probe.max_patch_force;

    println!("UNIFORMITY w_spread_rel={max_spread:.17e}");
    println!("PATCHTEST f_interior_max={patch_max:.17e}");
    for (row_idx, row) in c_pd.iter().enumerate() {
        println!(
            "CPD_ROW row={row_idx} c0={:.17e} c1={:.17e} c2={:.17e} c3={:.17e} c4={:.17e} c5={:.17e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }

    // Continuum effective stiffness tensor from soil_peri_aniso::effective
    // (uses split Gauss-Legendre quadrature for discontinuous FiberMatrix laws).
    let c_eff = stiffness_tensor_for_law(mat.law, mat.direction, delta, n_theta, n_phi);
    for (row_idx, row) in c_eff.iter().enumerate() {
        println!(
            "CEFF_ROW row={row_idx} c0={:.17e} c1={:.17e} c2={:.17e} c3={:.17e} c4={:.17e} c5={:.17e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }

    // Transversely isotropic engineering constants (meaningful when d = [0, 0, 1]).
    let (ea_pd, et_pd, nut_pd, nua_pd, ga_pd) = engineering_constants_transverse(&c_pd);
    println!(
        "ENG_PD e_axial={ea_pd:.17e} e_trans={et_pd:.17e} nu_t={nut_pd:.17e} nu_a={nua_pd:.17e} g_axial={ga_pd:.17e}"
    );
    let (ea_eff, et_eff, nut_eff, nua_eff, ga_eff) = engineering_constants_transverse(&c_eff);
    println!(
        "ENG_EFF e_axial={ea_eff:.17e} e_trans={et_eff:.17e} nu_t={nut_eff:.17e} nu_a={nua_eff:.17e} g_axial={ga_eff:.17e}"
    );

    println!("STIFFNESS_DONE");
}
