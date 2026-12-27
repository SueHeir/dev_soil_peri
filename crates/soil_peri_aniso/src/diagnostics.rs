//! Diagnostic helpers for anisotropic bond-based peridynamics (`soil_peri_aniso`):
//!
//! - [`voigt_to_tensor`]: engineering Voigt strain vector to symmetric 3x3 tensor.
//! - [`apply_affine`]: homogeneous affine displacement application on an [`Atom`] cloud.
//! - [`voigt_stiffness_central_diff`], [`probe_voigt_stiffness`],
//!   [`probe_voigt_stiffness_with_options`]: second-order central-difference Voigt
//!   stiffness polarization probe over interior points.
//! - [`aniso_virial_stress_on_point`], [`aniso_virial_stress_on_point_with_options`]:
//!   per-point bond-based virial stress tensor.

use std::collections::HashMap;

use soil_peri_atom::{deformed_bond, PeriAtom};
use soil_peri_bond::BOND_INTACT;
use soil_peri_state::{PartialVolumeScheme, SurfaceCorrection};
use soil_core::{Atom, BondStore, Domain, Real};

use crate::plugin::{
    aniso_force_on_point_with_options_for_dim,
    aniso_strain_energy_density_on_point_with_options_for_dim, bond_surface_factor,
    reference_bond_vector, AnisoMaterialTable, PeriAnisoAtom,
};

/// Converts an engineering Voigt strain vector
/// `e = [e_xx, e_yy, e_zz, gamma_yz, gamma_xz, gamma_xy]`
/// into its symmetric 3x3 small-strain tensor.
#[inline]
pub fn voigt_to_tensor(v: [f64; 6]) -> [[f64; 3]; 3] {
    [
        [v[0], 0.5 * v[5], 0.5 * v[4]],
        [0.5 * v[5], v[1], 0.5 * v[3]],
        [0.5 * v[4], 0.5 * v[3], v[2]],
    ]
}

/// Applies a homogeneous affine displacement field `x_i = X_i + eps * X_i` to
/// every point in `atoms`, overwriting `atoms.pos` from `ref_pos`.
pub fn apply_affine(atoms: &mut Atom, ref_pos: &[[f64; 3]], eps: [[f64; 3]; 3]) {
    assert!(
        ref_pos.len() >= atoms.len(),
        "apply_affine: ref_pos length ({}) < atoms length ({})",
        ref_pos.len(),
        atoms.len()
    );
    for (pos, &x) in atoms.pos.iter_mut().zip(ref_pos.iter()) {
        for (p_d, (eps_d, &x_d)) in pos.iter_mut().zip(eps.iter().zip(x.iter())) {
            let u = eps_d[0] * x[0] + eps_d[1] * x[1] + eps_d[2] * x[2];
            *p_d = (x_d + u) as Real;
        }
    }
}

/// Recovers a symmetric 6x6 Voigt stiffness matrix `C` from a strain-energy
/// density evaluator `W(e)` using second-order central-difference energy
/// polarization:
///
/// ```text
/// C_II = (W(+eps e_I) + W(-eps e_I)) / eps^2
/// C_IJ = (W(eps(e_I + e_J)) - W(eps(e_I - e_J))
///         - W(eps(-e_I + e_J)) + W(eps(-e_I - e_J))) / (4 eps^2)
/// ```
///
/// Because `W(0) = 0` for a stress-free reference state, central differences
/// cancel odd `O(eps^3)` geometric-nonlinearity terms in `W(e)`.
pub fn voigt_stiffness_central_diff<F>(eps: f64, mut eval_energy: F) -> [[f64; 6]; 6]
where
    F: FnMut([f64; 6]) -> f64,
{
    assert!(
        eps.is_finite() && eps > 0.0,
        "voigt_stiffness_central_diff: eps must be finite and > 0, got {eps}"
    );
    let inv_eps2 = 1.0 / (eps * eps);
    let mut c = [[0.0f64; 6]; 6];

    for i in 0..6 {
        let mut vp = [0.0f64; 6];
        vp[i] = eps;
        let wp = eval_energy(vp);

        let mut vm = [0.0f64; 6];
        vm[i] = -eps;
        let wm = eval_energy(vm);

        c[i][i] = (wp + wm) * inv_eps2;
    }

    for i in 0..6 {
        for j in (i + 1)..6 {
            let mut vpp = [0.0f64; 6];
            vpp[i] = eps;
            vpp[j] = eps;
            let wpp = eval_energy(vpp);

            let mut vpm = [0.0f64; 6];
            vpm[i] = eps;
            vpm[j] = -eps;
            let wpm = eval_energy(vpm);

            let mut vmp = [0.0f64; 6];
            vmp[i] = -eps;
            vmp[j] = eps;
            let wmp = eval_energy(vmp);

            let mut vmm = [0.0f64; 6];
            vmm[i] = -eps;
            vmm[j] = -eps;
            let wmm = eval_energy(vmm);

            let cij = 0.25 * (wpp - wpm - wmp + wmm) * inv_eps2;
            c[i][j] = cij;
            c[j][i] = cij;
        }
    }

    c
}

/// Output of a central-difference Voigt stiffness polarization probe over a
/// set of interior material points.
#[derive(Clone, Copy, Debug)]
pub struct VoigtStiffnessProbe {
    /// Recovered symmetric 6x6 Voigt stiffness matrix `C_pd` \[Pa\] in
    /// engineering notation `[xx, yy, zz, yz, xz, xy]`.
    pub stiffness: [[f64; 6]; 6],
    /// Maximum relative spatial spread `(W_max - W_min) / W_mean` of the
    /// point strain-energy density across all probed strain modes.
    pub max_energy_spread_rel: f64,
    /// Maximum per-point net force magnitude \[N\] observed across
    /// `sample_points` and all probed strain modes (linear patch-test residual).
    pub max_patch_force: f64,
}

/// Probes the effective 6x6 Voigt stiffness matrix `C_pd` on `sample_points`
/// using bare full-volume bonds and no surface correction, restoring
/// `atoms.pos` to `ref_pos` before returning.
#[allow(clippy::too_many_arguments)]
pub fn probe_voigt_stiffness(
    atoms: &mut Atom,
    ref_pos: &[[f64; 3]],
    sample_points: &[usize],
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    eps: f64,
) -> VoigtStiffnessProbe {
    probe_voigt_stiffness_with_options(
        atoms,
        ref_pos,
        sample_points,
        pd,
        None,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        eps,
        0.0,
        PartialVolumeScheme::None,
        SurfaceCorrection::None,
    )
}

/// Probes the effective 6x6 Voigt stiffness matrix `C_pd` on `sample_points`
/// using second-order central-difference energy polarization with explicit
/// [`PartialVolumeScheme`] and [`SurfaceCorrection`] options (assuming 3-D cell
/// volumes `V = Δx³`), restoring `atoms.pos` to `ref_pos` before returning.
///
/// See [`probe_voigt_stiffness_with_options_for_dim`] for 1-D and 2-D lattices
/// where `V = Δx^dim`.
#[allow(clippy::too_many_arguments)]
pub fn probe_voigt_stiffness_with_options(
    atoms: &mut Atom,
    ref_pos: &[[f64; 3]],
    sample_points: &[usize],
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    eps: f64,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    surface_correction: SurfaceCorrection,
) -> VoigtStiffnessProbe {
    probe_voigt_stiffness_with_options_for_dim(
        atoms,
        ref_pos,
        sample_points,
        pd,
        aniso_atom,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        eps,
        delta,
        partial_volume,
        3,
        surface_correction,
    )
}

/// Probes the effective 6x6 Voigt stiffness matrix `C_pd` on `sample_points`
/// using second-order central-difference energy polarization with explicit
/// [`PartialVolumeScheme`], lattice dimension `dim` (`1`, `2`, or `3` for
/// `Δx = V^{1/dim}`), and [`SurfaceCorrection`] options, restoring `atoms.pos`
/// to `ref_pos` before returning.
#[allow(clippy::too_many_arguments)]
pub fn probe_voigt_stiffness_with_options_for_dim(
    atoms: &mut Atom,
    ref_pos: &[[f64; 3]],
    sample_points: &[usize],
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    eps: f64,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    surface_correction: SurfaceCorrection,
) -> VoigtStiffnessProbe {
    assert!(
        !sample_points.is_empty(),
        "probe_voigt_stiffness_with_options_for_dim: sample_points must not be empty"
    );

    let mut max_spread = 0.0f64;
    let mut patch_max = 0.0f64;
    let n_sample = sample_points.len() as f64;

    let stiffness = voigt_stiffness_central_diff(eps, |v| {
        let tensor = voigt_to_tensor(v);
        apply_affine(atoms, ref_pos, tensor);
        let mut w_sum = 0.0f64;
        let mut w_min = f64::INFINITY;
        let mut w_max = f64::NEG_INFINITY;
        let mut f_max = 0.0f64;
        for &i in sample_points {
            let w_i = aniso_strain_energy_density_on_point_with_options_for_dim(
                i,
                atoms,
                pd,
                aniso_atom,
                bond_store,
                aniso_table,
                domain,
                tag_to_index,
                delta,
                partial_volume,
                dim,
                surface_correction,
            );
            w_sum += w_i;
            w_min = w_min.min(w_i);
            w_max = w_max.max(w_i);
            let f = aniso_force_on_point_with_options_for_dim(
                i,
                atoms,
                pd,
                aniso_atom,
                bond_store,
                aniso_table,
                domain,
                tag_to_index,
                delta,
                partial_volume,
                dim,
                surface_correction,
            );
            let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            f_max = f_max.max(fmag);
        }
        let w_mean = w_sum / n_sample;
        let spread = if w_mean > 0.0 {
            (w_max - w_min) / w_mean
        } else {
            0.0
        };
        max_spread = max_spread.max(spread);
        patch_max = patch_max.max(f_max);
        w_mean
    });

    // Restore reference positions so callers see an unmodified point cloud.
    for (pos, &rp) in atoms.pos.iter_mut().zip(ref_pos.iter()) {
        *pos = [rp[0] as Real, rp[1] as Real, rp[2] as Real];
    }

    VoigtStiffnessProbe {
        stiffness,
        max_energy_spread_rel: max_spread,
        max_patch_force: patch_max,
    }
}

/// Computes the bond-based virial stress tensor at a single interior point `i`
/// using bare full-volume bonds and no surface correction:
///
/// ```text
/// sigma_{ab} = (1/2) * sum_j f_{ij,a} * xi_{ij,b} * V_j
/// ```
///
/// where `f_{ij} = c_ij(xi) * s * (y_j - y_i) / |y_j - y_i|` and `xi_{ij}` is
/// the minimum-image reference bond vector from [`reference_bond_vector`].
#[allow(clippy::too_many_arguments)]
pub fn aniso_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
) -> [[f64; 3]; 3] {
    aniso_virial_stress_on_point_with_options(
        i,
        atoms,
        pd,
        None,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        0.0,
        PartialVolumeScheme::None,
        SurfaceCorrection::None,
    )
}

/// Computes the bond-based virial stress tensor at a single interior point `i`
/// with explicit [`PartialVolumeScheme`] horizon weighting and
/// [`SurfaceCorrection`] options (assuming 3-D cell volumes `V = Δx³`):
///
/// ```text
/// sigma_{ab} = (1/2) * sum_j g_ij(n) * f_{ij,a} * xi_{ij,b} * (w_j * V_j)
/// ```
///
/// where `f_{ij} = c_ij(xi) * s * (y_j - y_i) / |y_j - y_i|`.
///
/// See [`aniso_virial_stress_on_point_with_options_for_dim`] for 1-D and 2-D
/// lattices where `V = Δx^dim`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_virial_stress_on_point_with_options(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    surface_correction: SurfaceCorrection,
) -> [[f64; 3]; 3] {
    aniso_virial_stress_on_point_with_options_for_dim(
        i,
        atoms,
        pd,
        aniso_atom,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        delta,
        partial_volume,
        3,
        surface_correction,
    )
}

/// Computes the bond-based virial stress tensor at a single interior point `i`
/// with explicit [`PartialVolumeScheme`] horizon weighting, lattice dimension
/// `dim` (`1`, `2`, or `3` for `Δx = V^{1/dim}`), and [`SurfaceCorrection`]
/// options:
///
/// ```text
/// sigma_{ab} = (1/2) * sum_j g_ij(n) * f_{ij,a} * xi_{ij,b} * (w_j * V_j)
/// ```
///
/// where `f_{ij} = c_ij(xi) * s * (y_j - y_i) / |y_j - y_i|`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_virial_stress_on_point_with_options_for_dim(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    surface_correction: SurfaceCorrection,
) -> [[f64; 3]; 3] {
    let mut sig = [[0.0f64; 3]; 3];
    let ti = atoms.atom_type[i] as usize;
    let xi_cur = atoms.pos[i];
    let xi_ref_i = pd.ref_pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let use_surf = surface_correction == SurfaceCorrection::Energy && aniso_atom.is_some();

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 == 0.0 {
            continue;
        }
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(r0, delta, vj, dim)
        };
        if frac <= 0.0 {
            continue;
        }
        let [dx, dy, dz] = deformed_bond(
            [
                atoms.pos[j][0] - xi_cur[0],
                atoms.pos[j][1] - xi_cur[1],
                atoms.pos[j][2] - xi_cur[2],
            ],
            pd,
            i,
            j,
            pflags,
            box_size,
        );
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
        let g = if use_surf {
            let aa = aniso_atom.expect("checked is_some");
            let inv_r0 = 1.0 / r0;
            let n_ref = [xi_ref[0] * inv_r0, xi_ref[1] * inv_r0, xi_ref[2] * inv_r0];
            bond_surface_factor(aa.surface_correction[i], aa.surface_correction[j], n_ref)
        } else {
            1.0
        };
        let coeff = 0.5 * g * c * s * (frac * vj) / ylen;
        let fvec = [coeff * dx, coeff * dy, coeff * dz];
        for a in 0..3 {
            for b in 0..3 {
                sig[a][b] += fvec[a] * xi_ref[b];
            }
        }
    }
    sig
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micromodulus::DirectionalLaw;
    use crate::plugin::AnisoMaterial;
    use soil_core::{AtomDataRegistry, BondEntry, ParticleStore};

    fn push_atom(atoms: &mut Atom, tag: u32, pos: [f64; 3]) {
        let reg = AtomDataRegistry::new();
        let next = atoms.natoms() + 1;
        ParticleStore::new(atoms, &reg)
            .push_default_local(next)
            .expect("push local atom");
        let i = atoms.len() - 1;
        atoms.tag[i] = tag;
        atoms.pos[i] = [pos[0] as Real, pos[1] as Real, pos[2] as Real];
        atoms.mass[i] = 1.0 as Real;
        atoms.inv_mass[i] = 1.0 as Real;
        atoms.atom_type[i] = 0;
    }

    #[test]
    fn voigt_to_tensor_maps_engineering_shear_halves() {
        let v = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0];
        let t = voigt_to_tensor(v);
        assert_eq!(t[0], [1.0, 4.0, 3.0]);
        assert_eq!(t[1], [4.0, 2.0, 2.0]);
        assert_eq!(t[2], [3.0, 2.0, 3.0]);
        for (a, row) in t.iter().enumerate() {
            for (b, &val) in row.iter().enumerate() {
                assert_eq!(val, t[b][a]);
            }
        }
    }

    #[test]
    fn apply_affine_matches_linear_displacement() {
        let mut atoms = Atom::new();
        let ref_pos = [[1.0, 2.0, -3.0], [-0.5, 0.25, 4.0]];
        for (idx, &p) in ref_pos.iter().enumerate() {
            push_atom(&mut atoms, idx as u32, p);
        }
        let eps = [
            [1.0e-4, 2.0e-4, -3.0e-4],
            [2.0e-4, -1.5e-4, 0.5e-4],
            [-3.0e-4, 0.5e-4, 4.0e-4],
        ];
        apply_affine(&mut atoms, &ref_pos, eps);
        for (i, &x) in ref_pos.iter().enumerate() {
            for d in 0..3 {
                let expected = x[d] + eps[d][0] * x[0] + eps[d][1] * x[1] + eps[d][2] * x[2];
                #[allow(clippy::unnecessary_cast)]
                let got = atoms.pos[i][d] as f64;
                assert!(
                    (got - expected).abs() < 1e-14,
                    "point {i} axis {d}: got {got}, expected {expected}",
                );
            }
        }
    }

    #[test]
    fn reference_bond_vector_handles_periodic_and_nonperiodic() {
        let a = [0.1, 0.2, 0.3];
        let b = [0.9, 0.4, 0.85];
        let box_size = [1.0, 1.0, 1.0];

        // Non-periodic: plain difference b - a.
        let xi_np = reference_bond_vector(a, b, [false, false, false], box_size);
        assert!((xi_np[0] - 0.8).abs() < 1e-15);
        assert!((xi_np[1] - 0.2).abs() < 1e-15);
        assert!((xi_np[2] - 0.55).abs() < 1e-15);

        // Periodic along x and z: x wraps +0.8 -> -0.2, z wraps +0.55 -> -0.45.
        let xi_p = reference_bond_vector(a, b, [true, false, true], box_size);
        assert!((xi_p[0] - (-0.2)).abs() < 1e-15);
        assert!((xi_p[1] - 0.2).abs() < 1e-15);
        assert!((xi_p[2] - (-0.45)).abs() < 1e-15);

        // Negative wrap: a_x = 0.9, b_x = 0.1 -> raw -0.8 -> +0.2.
        let xi_neg = reference_bond_vector([0.9, 0.0, 0.0], [0.1, 0.0, 0.0], [true; 3], box_size);
        assert!((xi_neg[0] - 0.2).abs() < 1e-15);

        // Zero box size disables wrapping even if pflags is true.
        let xi_zero = reference_bond_vector(a, b, [true; 3], [0.0, 0.0, 0.0]);
        assert!((xi_zero[0] - 0.8).abs() < 1e-15);
    }

    #[test]
    fn voigt_stiffness_central_diff_recovers_exact_matrix_and_cancels_cubic_terms() {
        let mut c_exact = [[0.0f64; 6]; 6];
        for i in 0..6 {
            let (head, tail) = c_exact.split_at_mut(i + 1);
            head[i][i] = 10.0e9 + (i as f64) * 2.5e9;
            for (k, row_j) in tail.iter_mut().enumerate() {
                let j = i + 1 + k;
                let val = 1.2e9 * ((i + 1) as f64) - 0.3e9 * ((j + 1) as f64);
                head[i][j] = val;
                row_j[i] = val;
            }
        }

        // W(e) = 0.5 e^T C e + odd cubic terms (which central differences must cancel).
        let eps = 1.0e-4;
        let recovered = voigt_stiffness_central_diff(eps, |e| {
            let mut w = 0.0;
            for i in 0..6 {
                for j in 0..6 {
                    w += 0.5 * e[i] * c_exact[i][j] * e[j];
                }
                w += 7.0e12 * e[i].powi(3);
            }
            w += 3.0e12 * e[0] * e[1] * e[2];
            w
        });

        let norm_ref = c_exact
            .iter()
            .flatten()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let mut max_err = 0.0f64;
        for i in 0..6 {
            for j in 0..6 {
                max_err = max_err.max((recovered[i][j] - c_exact[i][j]).abs());
            }
        }
        assert!(
            max_err / norm_ref < 1e-11,
            "rel err = {:e}",
            max_err / norm_ref
        );
    }

    struct SyntheticStar {
        atoms: Atom,
        ref_pos: Vec<[f64; 3]>,
        pd: PeriAtom,
        bond_store: BondStore,
        aniso_table: AnisoMaterialTable,
        domain: Domain,
        map: HashMap<u32, usize>,
        dx: f64,
    }

    /// Builds a centrosymmetric 18-bond star (6 axial + 12 face-diagonal bonds)
    /// around point 0 so point 0 is in exact linear patch-test equilibrium.
    fn synthetic_star() -> SyntheticStar {
        let dx = 1.0e-3;
        let vol = dx * dx * dx;
        let mut ref_pos = vec![[0.0, 0.0, 0.0]];
        let offsets: &[[i32; 3]] = &[
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 1, 0],
            [-1, -1, 0],
            [1, -1, 0],
            [-1, 1, 0],
            [1, 0, 1],
            [-1, 0, -1],
            [1, 0, -1],
            [-1, 0, 1],
            [0, 1, 1],
            [0, -1, -1],
            [0, 1, -1],
            [0, -1, 1],
        ];
        for o in offsets {
            ref_pos.push([o[0] as f64 * dx, o[1] as f64 * dx, o[2] as f64 * dx]);
        }

        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        let mut bond_store = BondStore::new();
        let mut map = HashMap::new();

        for (idx, &p) in ref_pos.iter().enumerate() {
            push_atom(&mut atoms, idx as u32, p);
            pd.ref_pos.push(p);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(vol);
            pd.n0.push(1.0);
            pd.damage.push(0.0);
            bond_store.bonds.push(Vec::new());
            map.insert(idx as u32, idx);
        }

        for (j, &xi) in ref_pos.iter().enumerate().skip(1) {
            let r0 = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
            bond_store.bonds[0].push(BondEntry {
                partner_tag: j as u32,
                bond_type: BOND_INTACT,
                r0,
            });
        }

        let aniso_table = AnisoMaterialTable {
            materials: vec![AnisoMaterial {
                direction: [0.6, 0.8, 0.0],
                law: DirectionalLaw::Smooth {
                    c_par: 8.0e19,
                    c_perp: 2.0e19,
                },
            }],
        };

        let mut domain = Domain::new();
        domain.size = [1.0, 1.0, 1.0];

        SyntheticStar {
            atoms,
            ref_pos,
            pd,
            bond_store,
            aniso_table,
            domain,
            map,
            dx,
        }
    }

    #[test]
    fn probe_voigt_stiffness_and_virial_stress_match_discrete_lattice_sum() {
        let SyntheticStar {
            mut atoms,
            ref_pos,
            pd,
            bond_store,
            aniso_table,
            domain,
            map,
            dx,
        } = synthetic_star();
        let eps = 1.0e-6;
        let probe = probe_voigt_stiffness(
            &mut atoms,
            &ref_pos,
            &[0],
            &pd,
            &bond_store,
            &aniso_table,
            &domain,
            &map,
            eps,
        );

        // Positions restored to reference after probe.
        for (i, &x) in ref_pos.iter().enumerate() {
            for (d, &x_d) in x.iter().enumerate() {
                #[allow(clippy::unnecessary_cast)]
                let got = atoms.pos[i][d] as f64;
                assert_eq!(got, x_d);
            }
        }

        // Exact centrosymmetric equilibrium -> zero patch-test residual.
        assert!(
            probe.max_patch_force < 1e-12,
            "max_patch_force = {:e}",
            probe.max_patch_force
        );

        // Analytic discrete bond-sum stiffness:
        // C_IJ = (1/2) sum_j c(xi_j) * |xi_j| * m_I * m_J * V_j
        // where m = [n_x^2, n_y^2, n_z^2, n_y n_z, n_x n_z, n_x n_y].
        let mut c_analytic = [[0.0f64; 6]; 6];
        for bond in &bond_store.bonds[0] {
            let j = map[&bond.partner_tag];
            let xi = ref_pos[j];
            let r0 = bond.r0;
            let n = [xi[0] / r0, xi[1] / r0, xi[2] / r0];
            let m = [
                n[0] * n[0],
                n[1] * n[1],
                n[2] * n[2],
                n[1] * n[2],
                n[0] * n[2],
                n[0] * n[1],
            ];
            let c = aniso_table.micromodulus_ij(0, 0, xi);
            let w = 0.5 * c * r0 * pd.volume[j];
            for a in 0..6 {
                for b in 0..6 {
                    c_analytic[a][b] += w * m[a] * m[b];
                }
            }
        }

        let norm_ref = c_analytic
            .iter()
            .flatten()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let mut diff_sq = 0.0;
        for (p_row, c_row) in probe.stiffness.iter().zip(c_analytic.iter()) {
            for (&p_val, &c_val) in p_row.iter().zip(c_row.iter()) {
                let d = p_val - c_val;
                diff_sq += d * d;
            }
        }
        assert!(
            diff_sq.sqrt() / norm_ref < 1e-8,
            "C_pd vs discrete analytic rel err = {:e}",
            diff_sq.sqrt() / norm_ref
        );

        // Check virial stress against C_analytic * e for an arbitrary small Voigt strain.
        let e = [1.2e-6, -0.7e-6, 0.4e-6, 0.5e-6, -0.3e-6, 0.9e-6];
        apply_affine(&mut atoms, &ref_pos, voigt_to_tensor(e));
        let sig = aniso_virial_stress_on_point(0, &atoms, &pd, &bond_store, &aniso_table, &domain, &map);

        let mut sig_expected = [0.0f64; 6];
        for a in 0..6 {
            for b in 0..6 {
                sig_expected[a] += c_analytic[a][b] * e[b];
            }
        }
        let sig_voigt = [
            sig[0][0],
            sig[1][1],
            sig[2][2],
            0.5 * (sig[1][2] + sig[2][1]),
            0.5 * (sig[0][2] + sig[2][0]),
            0.5 * (sig[0][1] + sig[1][0]),
        ];
        let sig_norm = sig_expected.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sig_err = sig_voigt
            .iter()
            .zip(sig_expected.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(
            sig_err / sig_norm < 1e-5,
            "virial stress vs C*e rel err = {:e}",
            sig_err / sig_norm
        );

        // Also check partial-volume consistency between probe and virial stress.
        let delta = 1.5 * dx;
        let probe_pv = probe_voigt_stiffness_with_options(
            &mut atoms,
            &ref_pos,
            &[0],
            &pd,
            None,
            &bond_store,
            &aniso_table,
            &domain,
            &map,
            eps,
            delta,
            PartialVolumeScheme::Linear,
            SurfaceCorrection::None,
        );
        apply_affine(&mut atoms, &ref_pos, voigt_to_tensor(e));
        let sig_pv = aniso_virial_stress_on_point_with_options(
            0,
            &atoms,
            &pd,
            None,
            &bond_store,
            &aniso_table,
            &domain,
            &map,
            delta,
            PartialVolumeScheme::Linear,
            SurfaceCorrection::None,
        );
        let mut sig_pv_expected = [0.0f64; 6];
        for (sig_a, row) in sig_pv_expected.iter_mut().zip(probe_pv.stiffness.iter()) {
            for (&c_ab, &e_b) in row.iter().zip(e.iter()) {
                *sig_a += c_ab * e_b;
            }
        }
        let sig_pv_voigt = [
            sig_pv[0][0],
            sig_pv[1][1],
            sig_pv[2][2],
            0.5 * (sig_pv[1][2] + sig_pv[2][1]),
            0.5 * (sig_pv[0][2] + sig_pv[2][0]),
            0.5 * (sig_pv[0][1] + sig_pv[1][0]),
        ];
        let pv_norm = sig_pv_expected.iter().map(|v| v * v).sum::<f64>().sqrt();
        let pv_err = sig_pv_voigt
            .iter()
            .zip(sig_pv_expected.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(
            pv_err / pv_norm < 1e-5,
            "partial-volume virial stress vs C_pv*e rel err = {:e}",
            pv_err / pv_norm
        );
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::*;
    use crate::micromodulus::DirectionalLaw;
    use crate::plugin::AnisoMaterial;
    use soil_core::{AtomDataRegistry, BondEntry, BoundaryType, ParticleStore};

    fn axial_stress(boundary: BoundaryType, r0: f64) -> f64 {
        let mut domain = Domain::new();
        domain.size = [8.0; 3];
        domain.boundary_type = [boundary, BoundaryType::Fixed, BoundaryType::Fixed];

        let mut atoms = Atom::new();
        let registry = AtomDataRegistry::new();
        let mut pd = PeriAtom::new();
        let mut bonds = BondStore::new();
        let mut tags = HashMap::new();
        for (i, x) in [1.0, 7.0].into_iter().enumerate() {
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(i as u64 + 1)
                .expect("insert local atom");
            atoms.tag[i] = i as u32 + 1;
            atoms.atom_type[i] = 0;
            atoms.pos[i] = [x as Real, 4.0, 4.0];
            tags.insert(atoms.tag[i], i);
            pd.ref_pos.push([x, 4.0, 4.0]);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(1.0);
            bonds.bonds.push(vec![BondEntry {
                partner_tag: 2 - i as u32,
                bond_type: BOND_INTACT,
                r0,
            }]);
        }
        atoms.pos[1][0] = 6.0;
        let table = AnisoMaterialTable {
            materials: vec![AnisoMaterial {
                direction: [1.0, 0.0, 0.0],
                law: DirectionalLaw::Isotropic { c: 12.0 },
            }],
        };
        aniso_virial_stress_on_point(0, &atoms, &pd, &bonds, &table, &domain, &tags)[0][0]
    }

    #[test]
    fn periodic_bond_across_seam_is_in_tension() {
        // Signed separation -2 -> -3. Axial stress = c V (length - r0) / 2.
        assert_eq!(axial_stress(BoundaryType::Periodic, 2.0), 6.0);
    }

    #[test]
    fn fixed_boundary_keeps_long_bond_in_compression() {
        // Same coordinates without wrapping: +6 -> +5.
        assert_eq!(axial_stress(BoundaryType::Fixed, 6.0), -6.0);
    }

    #[test]
    fn rigid_translation_across_periodic_seam_has_zero_stress() {
        let mut domain = Domain::new();
        domain.size = [8.0; 3];
        domain.boundary_type = [BoundaryType::Periodic, BoundaryType::Fixed, BoundaryType::Fixed];
        let mut atoms = Atom::new();
        let registry = AtomDataRegistry::new();
        let mut pd = PeriAtom::new();
        let mut bonds = BondStore::new();
        let mut tags = HashMap::new();
        // Translate both points by -2: x = 1 wraps to 7 and x = 3 becomes 1.
        for (i, (reference, current)) in [(1.0, 7.0), (3.0, 1.0)].into_iter().enumerate() {
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(i as u64 + 1)
                .expect("insert local atom");
            atoms.tag[i] = i as u32 + 1;
            atoms.atom_type[i] = 0;
            atoms.pos[i] = [current, 4.0, 4.0];
            tags.insert(atoms.tag[i], i);
            pd.ref_pos.push([reference, 4.0, 4.0]);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(1.0);
            bonds.bonds.push(vec![BondEntry {
                partner_tag: 2 - i as u32,
                bond_type: BOND_INTACT,
                r0: 2.0,
            }]);
        }
        let table = AnisoMaterialTable {
            materials: vec![AnisoMaterial {
                direction: [1.0, 0.0, 0.0],
                law: DirectionalLaw::Isotropic { c: 12.0 },
            }],
        };
        let stress = aniso_virial_stress_on_point(0, &atoms, &pd, &bonds, &table, &domain, &tags);
        assert_eq!(stress[0][0], 0.0);
    }
}
