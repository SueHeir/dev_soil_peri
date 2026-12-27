//! Allocation-free fixed-stress mechanical equilibrium solvers and point-wise
//! nonlocal operators for periodic 1-D columns ([`ColumnSlices`]) and 2-D
//! plane-strain slabs ([`SlabSlices`]).
//!
//! All solvers use flat row-major dense LU factorizations ([`DenseLu`]) and
//! reusable caller-owned scratch workspaces ([`SliceEquilibriumWorkspace`],
//! [`SlabEquilibriumWorkspace`]) so inner fixed-stress iterations perform zero
//! heap allocations.

#![allow(clippy::unnecessary_cast)]

use soil_peri_atom::{deformed_bond_from, dilatation_factor, PeriAtom, PeriMaterialTable};
use soil_peri_state::{
    directional_bond_weight, state_force_on_point_in_domain, PeriStateAtom, StateConfig,
    SurfaceCorrection, TagIndex, BOND_INTACT,
};
use soil_core::{Atom, BondStore, Domain, Real};

use crate::darcy;
use crate::effective_stress;
use crate::plugin::{poro_force_on_point_in_domain, PeriPoroAtom, PoroConfig};
use crate::slices::{ColumnSlices, SlabSlices};

#[inline]
fn min_image(mut d: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

// ── Point-wise nonlocal operators (allocation-free) ───────────────────────────

/// Evaluates dilatation `theta` on a single point `i` using the exact
/// `soil_peri_state` LPS formula with periodic minimum-image wrapping and
/// [`SurfaceCorrection::Directional`] bond weights when enabled.
#[allow(clippy::too_many_arguments)]
pub fn dilatation_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) -> f64 {
    dilatation_on_point_inner(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        domain.periodic_flags(),
        domain.size,
        domain.size,
        map,
    )
}

#[allow(clippy::too_many_arguments)]
fn dilatation_on_point_inner(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    ref_box_size: [f64; 3],
    map: &TagIndex,
) -> f64 {
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return 0.0;
    }
    let delta = table.horizon;
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let xi = atoms.pos[i];
    let x0_i = pd.ref_pos[i];
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };
    let mut sum = 0.0;
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let raw_d = [
            atoms.pos[j][0] - xi[0],
            atoms.pos[j][1] - xi[1],
            atoms.pos[j][2] - xi[2],
        ];
        let d = if any_periodic {
            deformed_bond_from(
                raw_d,
                pd,
                i,
                j,
                pflags,
                box_size,
                ref_box_size,
            )
        } else {
            raw_d
        };
        let y_len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y_len == 0.0 {
            continue;
        }
        let e = y_len - r0;
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let mut omega = state_cfg.influence.omega(r0, delta);
        if use_dir {
            let raw_xi = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            let xi_ref = if any_periodic {
                min_image(raw_xi, pflags, ref_box_size)
            } else {
                raw_xi
            };
            omega *= directional_bond_weight(c_i, xi_ref, r0);
        }
        sum += omega * r0 * e * frac * v_j;
    }
    dilatation_factor(state_cfg.dim) * sum / m_i
}

/// Allocation-free LPS elastic force on point `i` with explicit reference-box
/// wrapping `ref_box_size` for `pd.ref_pos` (matching
/// [`soil_peri_state::state_force_on_point_in_domain`] when `ref_box_size == box_size`
/// while avoiding spurious `eps_zz` wrapping drift in deformed periodic slabs).
#[allow(clippy::too_many_arguments)]
fn lps_force_on_point_with_ref_box(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    ref_box_size: [f64; 3],
    map: &TagIndex,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return f;
    }
    let delta = table.horizon;
    let lps_i = table.lps_constants(atoms.atom_type[i] as usize, state_cfg.dim);
    let v_i = pd.volume[i];
    let theta_i = st.theta[i];
    let g_dil_i = st.surface_dilatation[i];
    let g_dev_i = st.surface_deviatoric[i];
    let xi = atoms.pos[i];
    let x0_i = pd.ref_pos[i];
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let raw_d = [
            atoms.pos[j][0] - xi[0],
            atoms.pos[j][1] - xi[1],
            atoms.pos[j][2] - xi[2],
        ];
        let d = if any_periodic {
            deformed_bond_from(
                raw_d,
                pd,
                i,
                j,
                pflags,
                box_size,
                ref_box_size,
            )
        } else {
            raw_d
        };
        let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y == 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(r0, delta);
        let e = y - r0;
        let (w_i, w_j) = if use_dir {
            let raw_xi = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            let xi_ref = if any_periodic {
                min_image(raw_xi, pflags, ref_box_size)
            } else {
                raw_xi
            };
            (
                w * directional_bond_weight(c_i, xi_ref, r0),
                w * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (w, w)
        };
        let g_dil = 0.5 * (g_dil_i + st.surface_dilatation[j]);
        let g_dev = 0.5 * (g_dev_i + st.surface_deviatoric[j]);
        let lps_j = table.lps_constants(atoms.atom_type[j] as usize, state_cfg.dim);
        let theta_j = st.theta[j];

        let t_i = w_i * lps_i.force_state(theta_i, m_i, e, r0, g_dil, g_dev);
        let t_j = w_j * lps_j.force_state(theta_j, m_j, e, r0, g_dil, g_dev);

        let coeff = (t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }
    f
}

/// Allocation-free Biot pore-pressure force on point `i` with explicit
/// reference-box wrapping `ref_box_size` for `pd.ref_pos`, matching
/// [`crate::plugin::poro_force_on_point_in_domain`] consistently under all
/// [`SurfaceCorrection`] modes.
#[allow(clippy::too_many_arguments)]
fn poro_force_on_point_with_ref_box(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    ref_box_size: [f64; 3],
    map: &TagIndex,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 || poro_cfg.biot_alpha == 0.0 {
        return f;
    }
    let delta = table.horizon;
    let v_i = pd.volume[i];
    let p_i = poro.pore_pressure[i];
    let g_dil_i = st.surface_dilatation[i];
    let xi = atoms.pos[i];
    let x0_i = pd.ref_pos[i];
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let raw_d = [
            atoms.pos[j][0] - xi[0],
            atoms.pos[j][1] - xi[1],
            atoms.pos[j][2] - xi[2],
        ];
        let y_ij = if any_periodic {
            deformed_bond_from(
                raw_d,
                pd,
                i,
                j,
                pflags,
                box_size,
                ref_box_size,
            )
        } else {
            raw_d
        };
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let omega = state_cfg.influence.omega(r0, delta);
        let (omega_i, omega_j) = if use_dir {
            let raw_xi = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            let xi_ref = if any_periodic {
                min_image(raw_xi, pflags, ref_box_size)
            } else {
                raw_xi
            };
            (
                omega * directional_bond_weight(c_i, xi_ref, r0),
                omega * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (omega, omega)
        };
        let g_dil = 0.5 * (g_dil_i + st.surface_dilatation[j]);
        let t_i = g_dil
            * effective_stress::pressure_scalar_state_for_dim(
                poro_cfg.biot_alpha,
                p_i,
                m_i,
                omega_i,
                r0,
                state_cfg.dim,
            );
        let t_j = g_dil
            * effective_stress::pressure_scalar_state_for_dim(
                poro_cfg.biot_alpha,
                poro.pore_pressure[j],
                m_j,
                omega_j,
                r0,
                state_cfg.dim,
            );
        let df = effective_stress::pair_force_density(t_i, t_j, y_ij, v_i * frac * v_j);
        f[0] += df[0];
        f[1] += df[1];
        f[2] += df[2];
    }
    f
}

/// Evaluates the nonlocal Darcy flux divergence `L(p)_i` on a single point `i`
/// using the caller-provided `fam_scratch` buffer (allocation-free once warmed).
#[allow(clippy::too_many_arguments)]
pub fn flux_divergence_on_point(
    i: usize,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    map: &TagIndex,
    fam_scratch: &mut Vec<(f64, f64, f64, f64)>,
) -> f64 {
    let delta = table.horizon;
    let c_i = poro.mobility[i];
    let p_i = poro.pore_pressure[i];
    fam_scratch.clear();
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
        fam_scratch.push((c_ij, poro.pore_pressure[j], r0, frac * v_j));
    }
    darcy::flux_divergence(p_i, fam_scratch)
}

/// Evaluates the peridynamic virial stress component `sigma_zz` on point `i`
/// from the LPS elastic force state alone (`poro_opt = None`) or from the Biot
/// pore-pressure force state alone (`poro_opt = Some`), reusing `fam_scratch`.
///
/// Applies [`SurfaceCorrection::Energy`] (`g_dil`, `g_dev`) and
/// [`SurfaceCorrection::Directional`] (`directional_bond_weight` using
/// reference bond vectors wrapped in `[domain.size[0], domain.size[1], lz0]`)
/// consistently with `soil_peri_state` and [`crate::poro_effective_stress_force`].
#[allow(clippy::too_many_arguments)]
pub fn virial_sigma_zz_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro_opt: Option<(&PeriPoroAtom, &PoroConfig)>,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    lz0: f64,
    map: &TagIndex,
    fam_scratch: &mut Vec<([f64; 3], [f64; 3], f64)>,
) -> f64 {
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return 0.0;
    }
    if let Some((_, poro_cfg)) = poro_opt {
        if poro_cfg.biot_alpha == 0.0 {
            return 0.0;
        }
    }
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let box_size = domain.size;
    let ref_box_size = [domain.size[0], domain.size[1], lz0];
    let xi_pos = atoms.pos[i];
    let x_ref_i = pd.ref_pos[i];

    let lps_i = table.lps_constants(atoms.atom_type[i] as usize, state_cfg.dim);
    let theta_i = st.theta[i];
    let g_dil_i = st.surface_dilatation[i];
    let g_dev_i = st.surface_deviatoric[i];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

    fam_scratch.clear();
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let raw_xi = [
            pd.ref_pos[j][0] - x_ref_i[0],
            pd.ref_pos[j][1] - x_ref_i[1],
            pd.ref_pos[j][2] - x_ref_i[2],
        ];
        let xi_vec = if any_periodic {
            min_image(raw_xi, pflags, ref_box_size)
        } else {
            raw_xi
        };
        let raw_y = [
            atoms.pos[j][0] - xi_pos[0],
            atoms.pos[j][1] - xi_pos[1],
            atoms.pos[j][2] - xi_pos[2],
        ];
        let y_ij = if any_periodic {
            deformed_bond_from(
                raw_y,
                pd,
                i,
                j,
                pflags,
                box_size,
                ref_box_size,
            )
        } else {
            raw_y
        };
        let y_len = (y_ij[0] * y_ij[0] + y_ij[1] * y_ij[1] + y_ij[2] * y_ij[2]).sqrt();
        if y_len == 0.0 {
            continue;
        }
        let omega = state_cfg.influence.omega(r0, delta);
        let (omega_i, omega_j) = if use_dir {
            (
                omega * directional_bond_weight(c_i, xi_vec, r0),
                omega * directional_bond_weight(st.surface_directional[j], xi_vec, r0),
            )
        } else {
            (omega, omega)
        };
        let g_dil = 0.5 * (g_dil_i + st.surface_dilatation[j]);

        let (t_i, t_j) = if let Some((poro, poro_cfg)) = poro_opt {
            (
                g_dil
                    * effective_stress::pressure_scalar_state_for_dim(
                        poro_cfg.biot_alpha,
                        poro.pore_pressure[i],
                        m_i,
                        omega_i,
                        r0,
                        state_cfg.dim,
                    ),
                g_dil
                    * effective_stress::pressure_scalar_state_for_dim(
                        poro_cfg.biot_alpha,
                        poro.pore_pressure[j],
                        m_j,
                        omega_j,
                        r0,
                        state_cfg.dim,
                    ),
            )
        } else {
            let g_dev = 0.5 * (g_dev_i + st.surface_deviatoric[j]);
            let lps_j = table.lps_constants(atoms.atom_type[j] as usize, state_cfg.dim);
            let e = y_len - r0;
            let ti = omega_i * lps_i.force_state(theta_i, m_i, e, r0, g_dil, g_dev);
            let tj = omega_j * lps_j.force_state(st.theta[j], m_j, e, r0, g_dil, g_dev);
            (ti, tj)
        };
        let f_ij = effective_stress::pair_force_density(t_i, t_j, y_ij, 1.0);
        fam_scratch.push((xi_vec, f_ij, frac * v_j));
    }

    effective_stress::virial_stress(fam_scratch)[2][2]
}

// ── Flat row-major dense LU factorization ─────────────────────────────────────

/// Partial-pivoting LU factorization stored in a flat row-major `Vec<f64>`.
#[derive(Clone, Debug)]
pub struct DenseLu {
    dim: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

impl DenseLu {
    /// Factors a square `dim x dim` row-major matrix in place with partial
    /// pivoting.
    pub fn factor(dim: usize, mut a: Vec<f64>) -> Self {
        assert_eq!(a.len(), dim * dim, "matrix length must equal dim * dim");
        let mut piv: Vec<usize> = (0..dim).collect();
        for k in 0..dim {
            let mut max_row = k;
            let mut max_val = a[k * dim + k].abs();
            for i in (k + 1)..dim {
                let v = a[i * dim + k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            assert!(max_val > 1.0e-30, "singular dense matrix at row {k}");
            if max_row != k {
                let r1 = k * dim;
                let r2 = max_row * dim;
                for j in 0..dim {
                    a.swap(r1 + j, r2 + j);
                }
                piv.swap(k, max_row);
            }
            let pivot = a[k * dim + k];
            for i in (k + 1)..dim {
                let factor = a[i * dim + k] / pivot;
                a[i * dim + k] = factor;
                for j in (k + 1)..dim {
                    a[i * dim + j] -= factor * a[k * dim + j];
                }
            }
        }
        Self { dim, lu: a, piv }
    }

    /// Matrix dimension `dim`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Solves `A x = b` into `out_x`, using `y_scratch` (both length `dim`)
    /// with zero heap allocations.
    pub fn solve_with_scratch(&self, b: &[f64], y_scratch: &mut [f64], out_x: &mut [f64]) {
        let n = self.dim;
        debug_assert_eq!(b.len(), n);
        debug_assert_eq!(y_scratch.len(), n);
        debug_assert_eq!(out_x.len(), n);
        for i in 0..n {
            let mut sum = b[self.piv[i]];
            let row = i * n;
            for (&lu_ij, &y_j) in self.lu[row..row + i].iter().zip(&y_scratch[..i]) {
                sum -= lu_ij * y_j;
            }
            y_scratch[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = y_scratch[i];
            let row = i * n;
            for (&lu_ij, &x_j) in self.lu[row + i + 1..row + n]
                .iter()
                .zip(&out_x[i + 1..n])
            {
                sum -= lu_ij * x_j;
            }
            out_x[i] = sum / self.lu[row + i];
        }
    }
}

// ── 1-D Periodic Column Stiffness Solver & Mechanical Equilibrium ─────────────

/// Pre-allocated scratch buffers for allocation-free 1-D column mechanical
/// equilibrium solves ([`solve_slice_mechanical_equilibrium`]).
#[derive(Clone, Debug, Default)]
pub struct SliceEquilibriumWorkspace {
    pub rhs: Vec<f64>,
    pub rhs_free: Vec<f64>,
    pub f_lps: Vec<f64>,
    pub lu_y: Vec<f64>,
    pub lu_x: Vec<f64>,
}

impl SliceEquilibriumWorkspace {
    /// Allocates scratch buffers sized for `n_slices` total slices and
    /// `n_free` free mechanical slices.
    pub fn new(n_slices: usize, n_free: usize) -> Self {
        Self {
            rhs: vec![0.0; n_slices],
            rhs_free: vec![0.0; n_free],
            f_lps: vec![0.0; n_slices],
            lu_y: vec![0.0; n_free],
            lu_x: vec![0.0; n_free],
        }
    }
}

/// Applies per-slice axial displacements `u_slice` along `cols.axis` (keeping
/// transverse displacements zero), syncs periodic ghosts, and updates
/// `PeriStateAtom::theta`.
#[allow(clippy::too_many_arguments)]
pub fn set_slice_displacement_and_dilatation(
    u_slice: &[f64],
    cols: &ColumnSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
    full_lattice: bool,
) {
    let axis = cols.axis;
    let ns = cols.n_slices();
    for (s_idx, &u_ax) in u_slice.iter().enumerate().take(ns) {
        for &i in cols.slice_atoms(s_idx) {
            atoms.image[i] = [0; 3];
            atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
            atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
            atoms.pos[i][2] = pd.ref_pos[i][2] as Real;
            atoms.pos[i][axis] = (pd.ref_pos[i][axis] + u_ax) as Real;
        }
    }
    cols.sync_ghost_positions(atoms);
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[(axis + 1) % 3] && pflags[(axis + 2) % 3];
    if full_lattice || !transverse_periodic {
        for s_idx in 0..ns {
            for &i in cols.slice_atoms(s_idx) {
                st.theta[i] = dilatation_on_point_in_domain(
                    i, atoms, pd, st, bond_store, table, state_cfg, domain, map,
                );
            }
        }
    } else {
        for s_idx in 0..ns {
            let rep = cols.representative(s_idx);
            let th = dilatation_on_point_in_domain(
                rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            );
            for &i in cols.slice_atoms(s_idx) {
                st.theta[i] = th;
            }
        }
    }
    cols.sync_ghost_theta(st);
}

/// Evaluates the slice-summed LPS elastic axial force `F_LPS(u)` for each free
/// slice using `soil_peri_state::state_force_on_point_in_domain`.
///
/// When both transverse axes are periodic, evaluates the slice representative
/// and scales by slice multiplicity; when any transverse axis is non-periodic,
/// sums every atom in the slice so boundary surface-correction factors are
/// accounted for exactly without heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn eval_lps_slice_force(
    u_slice: &[f64],
    free_mask: &[bool],
    cols: &ColumnSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
    out_force: &mut [f64],
) {
    set_slice_displacement_and_dilatation(
        u_slice, cols, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
    );
    let axis = cols.axis;
    let ns = cols.n_slices();
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[(axis + 1) % 3] && pflags[(axis + 2) % 3];
    for s_idx in 0..ns {
        if !free_mask[s_idx] {
            out_force[s_idx] = 0.0;
            continue;
        }
        if transverse_periodic {
            let rep = cols.representative(s_idx);
            let mult = cols.slice_atoms(s_idx).len() as f64;
            let f = state_force_on_point_in_domain(
                rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            );
            out_force[s_idx] = f[axis] * mult;
        } else {
            let mut f_sum = 0.0;
            for &i in cols.slice_atoms(s_idx) {
                let f = state_force_on_point_in_domain(
                    i, atoms, pd, st, bond_store, table, state_cfg, domain, map,
                );
                f_sum += f[axis];
            }
            out_force[s_idx] = f_sum;
        }
    }
}

/// Precomputed dense LU factorization of the exact discrete `soil_peri_state` LPS
/// axial stiffness matrix `K` for a periodic 1-D column ([`ColumnSlices`]).
#[derive(Clone, Debug)]
pub struct SliceStiffnessSolver {
    free_indices: Vec<usize>,
    lu: DenseLu,
}

impl SliceStiffnessSolver {
    /// Assembles the exact discrete LPS axial stiffness matrix via central
    /// finite differences on unit slice displacements and factors it with LU.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        free_mask: &[bool],
        cols: &ColumnSlices,
        atoms: &mut Atom,
        pd: &PeriAtom,
        st: &mut PeriStateAtom,
        bond_store: &BondStore,
        table: &PeriMaterialTable,
        state_cfg: &StateConfig,
        domain: &Domain,
        map: &TagIndex,
    ) -> Self {
        let ns = cols.n_slices();
        let free_indices: Vec<usize> = (0..ns).filter(|&s| free_mask[s]).collect();
        let nf = free_indices.len();
        let eps = 1.0e-7 * cols.coords().last().copied().unwrap_or(1.0).abs().max(1.0);

        let mut u_probe = vec![0.0; ns];
        let mut f_plus = vec![0.0; ns];
        let mut f_minus = vec![0.0; ns];
        let mut a = vec![0.0; nf * nf];

        for (col_j, &s_j) in free_indices.iter().enumerate() {
            u_probe[s_j] = eps;
            eval_lps_slice_force(
                &u_probe, free_mask, cols, atoms, pd, st, bond_store, table, state_cfg, domain,
                map, &mut f_plus,
            );
            u_probe[s_j] = -eps;
            eval_lps_slice_force(
                &u_probe, free_mask, cols, atoms, pd, st, bond_store, table, state_cfg, domain,
                map, &mut f_minus,
            );
            for (row_i, &s_i) in free_indices.iter().enumerate() {
                a[row_i * nf + col_j] = -(f_plus[s_i] - f_minus[s_i]) / (2.0 * eps);
            }
            u_probe[s_j] = 0.0;
        }
        // Reset atoms to reference configuration.
        set_slice_displacement_and_dilatation(
            &u_probe, cols, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
        );

        let lu = DenseLu::factor(nf, a);
        Self { free_indices, lu }
    }

    /// Number of free mechanical slices.
    #[inline]
    pub fn n_free(&self) -> usize {
        self.free_indices.len()
    }

    /// Allocates a matching [`SliceEquilibriumWorkspace`] for `n_slices`.
    pub fn make_workspace(&self, n_slices: usize) -> SliceEquilibriumWorkspace {
        SliceEquilibriumWorkspace::new(n_slices, self.free_indices.len())
    }

    /// Solves `K u_free = rhs_free` into `u_slice` (clamped slices set to 0)
    /// using pre-allocated workspace buffers (zero heap allocations).
    pub fn solve_with_workspace(
        &self,
        rhs_slice: &[f64],
        u_slice: &mut [f64],
        ws: &mut SliceEquilibriumWorkspace,
    ) {
        for (k, &s_idx) in self.free_indices.iter().enumerate() {
            ws.rhs_free[k] = rhs_slice[s_idx];
        }
        self.lu
            .solve_with_scratch(&ws.rhs_free, &mut ws.lu_y, &mut ws.lu_x);
        u_slice.fill(0.0);
        for (k, &s_idx) in self.free_indices.iter().enumerate() {
            u_slice[s_idx] = ws.lu_x[k];
        }
    }
}

/// Solves 1-D column mechanical equilibrium `F_LPS(u) + F_poro(p) + F_ext = 0`
/// using [`SliceStiffnessSolver`] and pre-allocated [`SliceEquilibriumWorkspace`]
/// (zero heap allocations), updates `atoms.pos` and `PeriStateAtom::theta`, and
/// optionally returns the relative nonlinear `soil_peri_state` force residual.
#[allow(clippy::too_many_arguments)]
pub fn solve_slice_mechanical_equilibrium(
    solver: &SliceStiffnessSolver,
    u_slice: &mut [f64],
    f_ext_slice: &[f64],
    free_mask: &[bool],
    cols: &ColumnSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    domain: &Domain,
    map: &TagIndex,
    verify_residual: bool,
    ws: &mut SliceEquilibriumWorkspace,
) -> f64 {
    let ns = cols.n_slices();
    let axis = cols.axis;
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[(axis + 1) % 3] && pflags[(axis + 2) % 3];
    ws.rhs.fill(0.0);
    let mut rhs_norm_sq = 0.0;
    for s_idx in 0..ns {
        if !free_mask[s_idx] {
            continue;
        }
        let f_p_ax = if transverse_periodic {
            let rep = cols.representative(s_idx);
            let mult = cols.slice_atoms(s_idx).len() as f64;
            let f_p = poro_force_on_point_in_domain(
                rep, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, domain, map,
            );
            f_p[axis] * mult
        } else {
            let mut sum = 0.0;
            for &i in cols.slice_atoms(s_idx) {
                let f_p = poro_force_on_point_in_domain(
                    i, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, domain, map,
                );
                sum += f_p[axis];
            }
            sum
        };
        ws.rhs[s_idx] = f_ext_slice[s_idx] + f_p_ax;
        rhs_norm_sq += ws.rhs[s_idx] * ws.rhs[s_idx];
    }

    for (k, &s_idx) in solver.free_indices.iter().enumerate() {
        ws.rhs_free[k] = ws.rhs[s_idx];
    }
    solver
        .lu
        .solve_with_scratch(&ws.rhs_free, &mut ws.lu_y, &mut ws.lu_x);
    u_slice.fill(0.0);
    for (k, &s_idx) in solver.free_indices.iter().enumerate() {
        u_slice[s_idx] = ws.lu_x[k];
    }
    set_slice_displacement_and_dilatation(
        u_slice,
        cols,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        domain,
        map,
        verify_residual,
    );

    if !verify_residual {
        return 0.0;
    }

    ws.f_lps.fill(0.0);
    for (s_idx, &is_free) in free_mask.iter().enumerate().take(ns) {
        if !is_free {
            continue;
        }
        ws.f_lps[s_idx] = if transverse_periodic {
            let rep = cols.representative(s_idx);
            let mult = cols.slice_atoms(s_idx).len() as f64;
            let f = state_force_on_point_in_domain(
                rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            );
            f[axis] * mult
        } else {
            let mut sum = 0.0;
            for &i in cols.slice_atoms(s_idx) {
                let f = state_force_on_point_in_domain(
                    i, atoms, pd, st, bond_store, table, state_cfg, domain, map,
                );
                sum += f[axis];
            }
            sum
        };
    }
    let mut res_sq = 0.0;
    for (s_idx, &is_free) in free_mask.iter().enumerate().take(ns) {
        if is_free {
            let diff = ws.rhs[s_idx] + ws.f_lps[s_idx];
            res_sq += diff * diff;
        }
    }
    res_sq.sqrt() / rhs_norm_sq.sqrt().max(1.0e-30)
}

// ── 2-D Plane-Strain Slab Stiffness Solver & Mechanical Equilibrium ───────────

/// Pre-allocated scratch buffers for allocation-free 2-D plane-strain slab
/// mechanical equilibrium solves ([`solve_slab_mechanical_equilibrium`]).
#[derive(Clone, Debug, Default)]
pub struct SlabEquilibriumWorkspace {
    pub rhs_fx: Vec<f64>,
    pub f_lps: Vec<f64>,
    pub lu_b: Vec<f64>,
    pub lu_y: Vec<f64>,
    pub lu_x: Vec<f64>,
    pub virial_fam: Vec<([f64; 3], [f64; 3], f64)>,
}

impl SlabEquilibriumWorkspace {
    /// Allocates scratch buffers sized for `n_slices` slab slices.
    pub fn new(n_slices: usize) -> Self {
        let ndof = n_slices + 2;
        Self {
            rhs_fx: vec![0.0; n_slices],
            f_lps: vec![0.0; n_slices],
            lu_b: vec![0.0; ndof],
            lu_y: vec![0.0; ndof],
            lu_x: vec![0.0; ndof],
            virial_fam: Vec::with_capacity(256),
        }
    }
}

/// Applies `(u_x, eps_zz)` to a 3-D periodic plane-strain slab, syncs periodic
/// ghosts, and updates `PeriStateAtom::theta`.
#[allow(clippy::too_many_arguments)]
pub fn set_slab_kinematics(
    u_x: &[f64],
    eps_zz: f64,
    slab: &SlabSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &mut Domain,
    map: &TagIndex,
    full_lattice: bool,
) {
    let sz = 1.0 + eps_zz;
    domain.size[2] = slab.lz0 * sz;
    let ns = slab.n_slices();
    for (s_idx, &ux) in u_x.iter().enumerate().take(ns) {
        for &i in slab.slice_atoms(s_idx) {
            atoms.image[i] = [0; 3];
            atoms.pos[i][0] = (pd.ref_pos[i][0] + ux) as Real;
            atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
            atoms.pos[i][2] = (pd.ref_pos[i][2] * sz) as Real;
        }
    }
    slab.sync_ghost_positions(eps_zz, atoms);
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[1] && pflags[2];
    let ref_box_size = [domain.size[0], domain.size[1], slab.lz0];
    if full_lattice || !transverse_periodic {
        for s_idx in 0..ns {
            for &i in slab.slice_atoms(s_idx) {
                st.theta[i] = dilatation_on_point_inner(
                    i,
                    atoms,
                    pd,
                    st,
                    bond_store,
                    table,
                    state_cfg,
                    pflags,
                    domain.size,
                    ref_box_size,
                    map,
                );
            }
        }
    } else {
        for s_idx in 0..ns {
            let rep = slab.representative(s_idx);
            let th = dilatation_on_point_inner(
                rep,
                atoms,
                pd,
                st,
                bond_store,
                table,
                state_cfg,
                pflags,
                domain.size,
                ref_box_size,
                map,
            );
            for &i in slab.slice_atoms(s_idx) {
                st.theta[i] = th;
            }
        }
    }
    slab.sync_ghost_theta(st);
}

/// Evaluates `(F_LPS_x[s], mean_interior_sigma_zz_LPS)` for a given `(u_x, eps_zz)`,
/// reusing `virial_fam` for zero allocations.
///
/// Supports [`SurfaceCorrection::Energy`] and [`SurfaceCorrection::Directional`]
/// with reference-box wrapping `[domain.size[0], domain.size[1], slab.lz0]`,
/// and sums all atoms per slice when either transverse axis (`y` or `z`) is
/// non-periodic.
#[allow(clippy::too_many_arguments)]
pub fn eval_slab_lps_response(
    u_x: &[f64],
    eps_zz: f64,
    slab: &SlabSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &mut Domain,
    map: &TagIndex,
    out_fx: &mut [f64],
    virial_fam: &mut Vec<([f64; 3], [f64; 3], f64)>,
) -> f64 {
    set_slab_kinematics(
        u_x, eps_zz, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
    );
    let ns = slab.n_slices();
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[1] && pflags[2];
    let ref_box_size = [domain.size[0], domain.size[1], slab.lz0];
    for (s_idx, out) in out_fx.iter_mut().enumerate().take(ns) {
        if transverse_periodic {
            let rep = slab.representative(s_idx);
            let mult = slab.slice_atoms(s_idx).len() as f64;
            let f = lps_force_on_point_with_ref_box(
                rep,
                atoms,
                pd,
                st,
                bond_store,
                table,
                state_cfg,
                pflags,
                domain.size,
                ref_box_size,
                map,
            );
            *out = f[0] * mult;
        } else {
            let mut fx_sum = 0.0;
            for &i in slab.slice_atoms(s_idx) {
                let f = lps_force_on_point_with_ref_box(
                    i,
                    atoms,
                    pd,
                    st,
                    bond_store,
                    table,
                    state_cfg,
                    pflags,
                    domain.size,
                    ref_box_size,
                    map,
                );
                fx_sum += f[0];
            }
            *out = fx_sum;
        }
    }
    let mut s_zz_sum = 0.0;
    let mut count = 0usize;
    for &s_idx in &slab.interior {
        if transverse_periodic {
            let rep = slab.representative(s_idx);
            s_zz_sum += virial_sigma_zz_on_point(
                rep,
                atoms,
                pd,
                st,
                None,
                bond_store,
                table,
                state_cfg,
                domain,
                slab.lz0,
                map,
                virial_fam,
            );
            count += 1;
        } else {
            for &i in slab.slice_atoms(s_idx) {
                s_zz_sum += virial_sigma_zz_on_point(
                    i,
                    atoms,
                    pd,
                    st,
                    None,
                    bond_store,
                    table,
                    state_cfg,
                    domain,
                    slab.lz0,
                    map,
                    virial_fam,
                );
                count += 1;
            }
        }
    }
    s_zz_sum / (count as f64)
}

/// Dense LU solver for the coupled `(u_x[0..ns], eps_zz)` discrete `soil_peri_state`
/// plane-strain slab stiffness system (with rigid-body x-translation removed
/// via a zero-mean Lagrange multiplier).
#[derive(Clone, Debug)]
pub struct SlabStiffnessSolver {
    ns: usize,
    lu: DenseLu,
    stress_scale: f64,
}

impl SlabStiffnessSolver {
    /// Assembles and factors the `(ns + 2) x (ns + 2)` discrete `soil_peri_state`
    /// plane-strain slab stiffness matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        slab: &SlabSlices,
        atoms: &mut Atom,
        pd: &PeriAtom,
        st: &mut PeriStateAtom,
        bond_store: &BondStore,
        table: &PeriMaterialTable,
        state_cfg: &StateConfig,
        domain: &mut Domain,
        map: &TagIndex,
    ) -> Self {
        let ns = slab.n_slices();
        let ndof = ns + 2;
        let eps = 1.0e-7;
        let stress_scale = domain.size[1] * slab.lz0;

        let mut u_probe = vec![0.0; ns];
        let mut fx_probe = vec![0.0; ns];
        let mut virial_fam = Vec::with_capacity(256);
        let mut a = vec![0.0; ndof * ndof];

        for col in 0..ns {
            u_probe[col] = eps;
            let mean_szz = eval_slab_lps_response(
                &u_probe,
                0.0,
                slab,
                atoms,
                pd,
                st,
                bond_store,
                table,
                state_cfg,
                domain,
                map,
                &mut fx_probe,
                &mut virial_fam,
            );
            for row in 0..ns {
                a[row * ndof + col] = -fx_probe[row] / eps;
            }
            a[ns * ndof + col] = stress_scale * (mean_szz / eps);
            a[(ns + 1) * ndof + col] = stress_scale;
            a[col * ndof + (ns + 1)] = stress_scale;
            u_probe[col] = 0.0;
        }

        let mean_szz = eval_slab_lps_response(
            &u_probe,
            eps,
            slab,
            atoms,
            pd,
            st,
            bond_store,
            table,
            state_cfg,
            domain,
            map,
            &mut fx_probe,
            &mut virial_fam,
        );
        for row in 0..ns {
            a[row * ndof + ns] = -fx_probe[row] / eps;
        }
        a[ns * ndof + ns] = stress_scale * (mean_szz / eps);

        // Reset to reference state.
        set_slab_kinematics(
            &u_probe, 0.0, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
        );

        let lu = DenseLu::factor(ndof, a);
        Self {
            ns,
            lu,
            stress_scale,
        }
    }

    /// Allocates a matching [`SlabEquilibriumWorkspace`].
    pub fn make_workspace(&self) -> SlabEquilibriumWorkspace {
        SlabEquilibriumWorkspace::new(self.ns)
    }

    /// Solves for `(u_x, eps_zz)` using pre-allocated workspace buffers (zero
    /// heap allocations) and returns `eps_zz`.
    pub fn solve_with_workspace(
        &self,
        rhs_fx: &[f64],
        target_lps_szz: f64,
        u_x: &mut [f64],
        ws: &mut SlabEquilibriumWorkspace,
    ) -> f64 {
        ws.lu_b[..self.ns].copy_from_slice(&rhs_fx[..self.ns]);
        ws.lu_b[self.ns] = self.stress_scale * target_lps_szz;
        ws.lu_b[self.ns + 1] = 0.0;
        self.lu
            .solve_with_scratch(&ws.lu_b, &mut ws.lu_y, &mut ws.lu_x);
        u_x.copy_from_slice(&ws.lu_x[..self.ns]);
        ws.lu_x[self.ns]
    }
}

/// Solves 2-D plane-strain slab mechanical equilibrium under pore pressure and
/// constant mean vertical stress `target_mean_szz`, reusing `ws` for zero heap
/// allocations. Returns `(eps_zz, load_err)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_slab_mechanical_equilibrium(
    solver: &SlabStiffnessSolver,
    u_x: &mut [f64],
    target_mean_szz: f64,
    slab: &SlabSlices,
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    domain: &mut Domain,
    map: &TagIndex,
    verify_residual: bool,
    ws: &mut SlabEquilibriumWorkspace,
) -> (f64, f64) {
    let ns = slab.n_slices();
    let pflags = domain.periodic_flags();
    let transverse_periodic = pflags[1] && pflags[2];
    let ref_box_size = [domain.size[0], domain.size[1], slab.lz0];
    for (s_idx, out) in ws.rhs_fx.iter_mut().enumerate().take(ns) {
        if transverse_periodic {
            let rep = slab.representative(s_idx);
            let mult = slab.slice_atoms(s_idx).len() as f64;
            let fp = poro_force_on_point_with_ref_box(
                rep,
                atoms,
                pd,
                st,
                poro,
                bond_store,
                table,
                state_cfg,
                poro_cfg,
                pflags,
                domain.size,
                ref_box_size,
                map,
            );
            *out = fp[0] * mult;
        } else {
            let mut fx_sum = 0.0;
            for &i in slab.slice_atoms(s_idx) {
                let fp = poro_force_on_point_with_ref_box(
                    i,
                    atoms,
                    pd,
                    st,
                    poro,
                    bond_store,
                    table,
                    state_cfg,
                    poro_cfg,
                    pflags,
                    domain.size,
                    ref_box_size,
                    map,
                );
                fx_sum += fp[0];
            }
            *out = fx_sum;
        }
    }

    let mut poro_szz_sum = 0.0;
    let mut poro_count = 0usize;
    for &s_idx in &slab.interior {
        if transverse_periodic {
            let rep = slab.representative(s_idx);
            poro_szz_sum += virial_sigma_zz_on_point(
                rep,
                atoms,
                pd,
                st,
                Some((poro, poro_cfg)),
                bond_store,
                table,
                state_cfg,
                domain,
                slab.lz0,
                map,
                &mut ws.virial_fam,
            );
            poro_count += 1;
        } else {
            for &i in slab.slice_atoms(s_idx) {
                poro_szz_sum += virial_sigma_zz_on_point(
                    i,
                    atoms,
                    pd,
                    st,
                    Some((poro, poro_cfg)),
                    bond_store,
                    table,
                    state_cfg,
                    domain,
                    slab.lz0,
                    map,
                    &mut ws.virial_fam,
                );
                poro_count += 1;
            }
        }
    }
    let mean_poro_szz = poro_szz_sum / (poro_count as f64);
    let target_lps_szz = target_mean_szz - mean_poro_szz;

    // Copy rhs_fx into lu_b inside solve without cloning.
    ws.lu_b[..ns].copy_from_slice(&ws.rhs_fx[..ns]);
    ws.lu_b[ns] = solver.stress_scale * target_lps_szz;
    ws.lu_b[ns + 1] = 0.0;
    solver
        .lu
        .solve_with_scratch(&ws.lu_b, &mut ws.lu_y, &mut ws.lu_x);
    u_x.copy_from_slice(&ws.lu_x[..ns]);
    let eps_zz = ws.lu_x[ns];

    set_slab_kinematics(
        u_x,
        eps_zz,
        slab,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        domain,
        map,
        verify_residual,
    );

    if !verify_residual {
        return (eps_zz, 0.0);
    }

    let mean_lps_szz = eval_slab_lps_response(
        u_x,
        eps_zz,
        slab,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        domain,
        map,
        &mut ws.f_lps,
        &mut ws.virial_fam,
    );
    let total_szz = mean_lps_szz + mean_poro_szz;
    let load_err = (total_szz - target_mean_szz).abs() / target_mean_szz.abs().max(1.0);
    (eps_zz, load_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_lu_solves_pivoted_system_allocation_free() {
        // Requires row pivoting at k = 0 (a[0][0] == 0).
        let a = vec![
            0.0, 2.0, 1.0, -1.0, //
            3.0, -1.0, 2.0, 1.0, //
            1.0, 1.0, -3.0, 2.0, //
            2.0, 4.0, 1.0, 3.0,
        ];
        let x_true = [1.5, -2.0, 0.5, 3.0];
        let mut b = [0.0; 4];
        for i in 0..4 {
            for j in 0..4 {
                b[i] += a[i * 4 + j] * x_true[j];
            }
        }
        let lu = DenseLu::factor(4, a);
        assert_eq!(lu.dim(), 4);
        let mut y = [0.0; 4];
        let mut x = [0.0; 4];
        lu.solve_with_scratch(&b, &mut y, &mut x);
        for i in 0..4 {
            assert!(
                (x[i] - x_true[i]).abs() < 1e-13,
                "i={i}: got {}, expected {}",
                x[i],
                x_true[i]
            );
        }
        // Re-solve with a second RHS reusing scratch buffers.
        let b2 = [2.0 * b[0], 2.0 * b[1], 2.0 * b[2], 2.0 * b[3]];
        lu.solve_with_scratch(&b2, &mut y, &mut x);
        for i in 0..4 {
            assert!((x[i] - 2.0 * x_true[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn fixed_stress_partial_volume_linear_is_dim_aware_in_1d_2d_and_unchanged_in_3d() {
        use soil_peri_atom::{PartialVolumeScheme, PeriMaterial};
        use soil_peri_state::tag_index_map;
        use soil_core::{AtomDataRegistry, BondEntry, ParticleStore};

        let dx = 1.0e-3;
        let eps = 1.0e-3;

        for (dim, vol) in [(1usize, dx), (2, dx * dx), (3, dx * dx * dx)] {
            let mut atoms = Atom::new();
            let registry = AtomDataRegistry::new();
            let mut pd = PeriAtom::new();
            let mut st = PeriStateAtom::new();
            let mut poro = PeriPoroAtom::new();
            let mut bond_store = BondStore::new();

            for (idx, ix) in (-3i32..=3).enumerate() {
                let x0 = (ix as f64) * dx;
                let x = x0 * (1.0 + eps);
                let tag = (idx + 1) as u32;
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(tag as u64)
                    .unwrap();
                atoms.tag[idx] = tag;
                atoms.atom_type[idx] = 0;
                atoms.pos[idx] = [x as Real, 0.0, 0.0];
                pd.ref_pos.push([x0, 0.0, 0.0]);
                pd.displacement.push([f64::NAN; 3]);
                pd.volume.push(vol);
                pd.n0.push(0.0);
                pd.damage.push(0.0);
                st.theta.push(0.0);
                st.weighted_volume.push(1.0);
                st.surface_dilatation.push(1.0);
                st.surface_deviatoric.push(1.0);
                st.surface_directional.push([1.0; 3]);
                poro.pore_pressure.push(x0 * x0);
                poro.storage.push(1.0e-8);
                poro.mobility.push(1.0);
                poro.pressure_rate.push(0.0);
                poro.prev_theta.push(0.0);
                poro.prev_pressure.push(x0 * x0);
                poro.fixed_pressure.push(0.0);
                poro.reference_moment.push(0.0);
                poro.fluid_flux.push([0.0; 3]);
                poro.flux_divergence.push(0.0);
                bond_store.bonds.push(Vec::new());
            }
            for j in 0..7 {
                if j == 3 {
                    continue;
                }
                let r0 = (pd.ref_pos[j][0] - pd.ref_pos[3][0]).abs();
                bond_store.bonds[3].push(BondEntry {
                    partner_tag: atoms.tag[j],
                    bond_type: BOND_INTACT,
                    r0,
                });
            }

            let table = PeriMaterialTable {
                horizon: 2.0 * dx,
                materials: vec![PeriMaterial {
                    name: "mat".to_string(),
                    density: 1000.0,
                    youngs_mod: 1.25e9,
                    poisson_ratio: 0.25,
                    bulk_modulus: 1.0e9,
                    shear_modulus: 0.5e9,
                    micromodulus: 1.0,
                    critical_stretch: f64::INFINITY,
                }],
                critical_stretch_overrides: Vec::new(),
                family: None,
                planar: None,
            };
            let state_cfg = StateConfig {
                partial_volume: PartialVolumeScheme::Linear,
                dim,
                ..StateConfig::default()
            };
            let domain = Domain::new();
            let map = tag_index_map(&atoms);

            // flux_divergence_on_point: p(x) = x^2 => (p_j - p_i)/r0 = r0.
            // Exact sum over r0 = dx (frac=1), 2*dx (frac=0.5), 3*dx (frac=0):
            // 2 * (dx * 1.0 + 2*dx * 0.5) * vol = 4 * dx * vol.
            let mut scratch = Vec::new();
            let div = flux_divergence_on_point(
                3,
                &pd,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &map,
                &mut scratch,
            );
            let expected_div = 4.0 * dx * vol;
            assert!(
                (div - expected_div).abs() <= 1e-12 * expected_div,
                "dim={dim}: flux_divergence got {div}, expected {expected_div}"
            );

            // dilatation_on_point_in_domain with m_i = 1.0, omega = 1/r0 (default), e = eps * r0:
            // theta = d * sum (1/r0) * r0 * (eps * r0) * frac * vol = d * eps * 4 * dx * vol,
            // with d = 2 in 2-D and 3 otherwise.
            let theta = dilatation_on_point_in_domain(
                3, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
            );
            let expected_theta = if dim == 2 { 2.0 } else { 3.0 } * eps * 4.0 * dx * vol;
            assert!(
                (theta - expected_theta).abs() <= 1e-12 * expected_theta,
                "dim={dim}: dilatation got {theta}, expected {expected_theta}"
            );
        }
    }
}
