//! Thermo-mechanical coupling kernels and GRASS plugins wiring
//! [`crate::coupling`] into both bond-based and ordinary state-based (LPS)
//! peridynamic force paths.
//!
//! ## Formulation
//!
//! Following Oterkus, S., Madenci, E. & Agwai, A. (2014), "Fully coupled
//! peridynamic thermomechanics", *J. Mech. Phys. Solids* 64, 1-23,
//! doi:10.1016/j.jmps.2013.10.011, isotropic linear
//! thermal expansion subtracts the bond thermal stretch
//! `s_th = alpha * (dT_i + dT_j) / 2` from the geometric bond stretch (bond-based
//! tier) and the thermal bond elongation `e_th = s_th * r0` from the scalar bond
//! extension `e = |y| - r0` (ordinary state-based LPS tier):
//!
//! - **Bond-based:**
//!   `F_i = V_i * sum_j c_ij * mechanical_stretch(s, alpha, dT_i, dT_j) * y_hat * V_j`
//!   `= F_i^{bond_based} - V_i * sum_j c_ij * s_th * y_hat * V_j`
//! - **Ordinary state-based (LPS):**
//!   `e_mech = mechanical_extension(e, r0, alpha, dT_i, dT_j) = e - e_th`,
//!   `theta_mech = theta - theta_th` with
//!   `theta_th,i = (3 / m_i) * sum_j omega(r0) * r0 * e_th * w_j * V_j`,
//!   and by linearity of the LPS force state in `(e, theta)`:
//!   `F_i^{LPS}(e_mech, theta_mech) = F_i^{LPS}(e, theta) - V_i * sum_j (t_i^{th} + t_j^{th}) * y_hat * w_j * V_j`.
//!
//! Because both elastic force operators are linear in the bond deformation, the
//! thermal contributions compose **additively** with [`peri_bond::BondBasedPlugin`]
//! and [`peri_state::PeriStatePlugin`] via [`PeriThermalBondCouplingPlugin`] and
//! [`PeriThermalStateCouplingPlugin`], leaving the purely mechanical crates
//! unmodified. Single-pass combined kernels ([`thermo_bond_force_on_point`],
//! [`compute_thermo_state_dilatation`], [`thermo_state_force_on_point`]) are
//! also provided and unit-tested to match the additive split to machine
//! precision.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_state::{cell_spacing, PeriStateAtom, StateConfig};
use soil_core::{Atom, AtomDataRegistry, BondStore, ParticleSimScheduleSet};

use crate::coupling::{bond_thermal_stretch, mechanical_extension, mechanical_stretch};
use crate::plugin::{PeriThermalAtom, ThermalConfig, ThermalTagIndex, BOND_INTACT};

#[inline]
#[allow(clippy::unnecessary_cast)]
fn pos_f64(pos: [soil_core::Real; 3]) -> [f64; 3] {
    [pos[0] as f64, pos[1] as f64, pos[2] as f64]
}

// ── Bond-based thermo-mechanical kernels ──────────────────────────────────────

/// Additive thermal bond-based force on local point `i`:
///
/// `F_i^{th} = -V_i * sum_j c_ij * bond_thermal_stretch(alpha, dT_i, dT_j) * y_hat * V_j`.
///
/// Composes additively with `peri_bond::bond_based_force` to produce the exact
/// coupled elastic bond-based force
/// `V_i * sum_j c_ij * mechanical_stretch(s, alpha, dT_i, dT_j) * y_hat * V_j`.
#[allow(clippy::too_many_arguments)]
pub fn bond_thermal_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    let alpha = cfg.thermal_expansion;
    if alpha == 0.0 || i >= bond_store.bonds.len() {
        return [0.0; 3];
    }
    let t_ref = cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let vi = pd.volume[i];
    let ti = atoms.atom_type[i] as usize;
    let xi = pos_f64(atoms.pos[i]);

    let mut f = [0.0f64; 3];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let dt_j = th.temperature[j] - t_ref;
        let s_th = bond_thermal_stretch(alpha, dt_i, dt_j);
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let vj = pd.volume[j];
        let coeff = -c * s_th * vi * vj / ylen;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Accumulates the additive thermal bond-based force onto `atoms.force[0..nlocal]`.
pub fn compute_bond_thermal_forces(
    atoms: &mut Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) {
    if cfg.thermal_expansion == 0.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    for i in 0..nlocal {
        let f = bond_thermal_force_on_point(i, atoms, pd, th, bond_store, table, cfg, map);
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Single-pass combined elastic + thermal bond-based force on local point `i`,
/// using [`mechanical_stretch`] directly.
#[allow(clippy::too_many_arguments)]
pub fn thermo_bond_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    if i >= bond_store.bonds.len() {
        return [0.0; 3];
    }
    let alpha = cfg.thermal_expansion;
    let t_ref = cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let vi = pd.volume[i];
    let ti = atoms.atom_type[i] as usize;
    let xi = pos_f64(atoms.pos[i]);

    let mut f = [0.0f64; 3];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - bond.r0) / bond.r0;
        let dt_j = th.temperature[j] - t_ref;
        let s_mech = mechanical_stretch(s, alpha, dt_i, dt_j);
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let vj = pd.volume[j];
        let coeff = c * s_mech * vi * vj / ylen;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` [Pa]
/// for the thermo-mechanically coupled bond-based model.
///
/// Evaluates `sigma_ab = 0.5 * sum_j f_{ij,a} * xi_{ij,b} * V_j` where
/// `f_{ij} = c_ij * mechanical_stretch(s, alpha, dT_i, dT_j) * y_hat` and
/// `xi_{ij} = ref_pos[j] - ref_pos[i]`.
#[allow(clippy::too_many_arguments)]
pub fn bond_thermo_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 6] {
    if i >= bond_store.bonds.len() {
        return [0.0; 6];
    }
    let alpha = cfg.thermal_expansion;
    let t_ref = cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let ti = atoms.atom_type[i] as usize;
    let xi = pos_f64(atoms.pos[i]);
    let ri = pd.ref_pos[i];

    let mut s_voigt = [0.0f64; 6];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - bond.r0) / bond.r0;
        let dt_j = th.temperature[j] - t_ref;
        let s_mech = mechanical_stretch(s, alpha, dt_i, dt_j);
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let vj = pd.volume[j];
        let f_scale = 0.5 * c * s_mech * vj / ylen;
        let fx = f_scale * dx;
        let fy = f_scale * dy;
        let fz = f_scale * dz;
        let rx = pd.ref_pos[j][0] - ri[0];
        let ry = pd.ref_pos[j][1] - ri[1];
        let rz = pd.ref_pos[j][2] - ri[2];

        s_voigt[0] += fx * rx;
        s_voigt[1] += fy * ry;
        s_voigt[2] += fz * rz;
        s_voigt[3] += 0.5 * (fy * rz + fz * ry);
        s_voigt[4] += 0.5 * (fx * rz + fz * rx);
        s_voigt[5] += 0.5 * (fx * ry + fy * rx);
    }
    s_voigt
}

// ── State-based (LPS) thermo-mechanical kernels ───────────────────────────────

/// Computes the thermal dilatation `theta_th` for every local point `i`:
///
/// `theta_th,i = (3 / m_i) * sum_j omega(r0) * r0 * e_th * w_j * V_j`,
/// where `e_th = bond_thermal_stretch(alpha, dT_i, dT_j) * r0`.
#[allow(clippy::too_many_arguments)]
pub fn compute_thermal_dilatation(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &mut PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) {
    let nlocal = atoms.nlocal() as usize;
    let alpha = thermal_cfg.thermal_expansion;
    if alpha == 0.0 || bond_store.bonds.len() < nlocal {
        for val in th.thermal_dilatation.iter_mut().take(nlocal) {
            *val = 0.0;
        }
        return;
    }
    let delta = table.horizon;
    let t_ref = thermal_cfg.reference_temperature();

    for i in 0..nlocal {
        let m = st.weighted_volume[i];
        if m <= 0.0 {
            th.thermal_dilatation[i] = 0.0;
            continue;
        }
        let dt_i = th.temperature[i] - t_ref;
        let mut acc = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let vj = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(bond.r0, delta, cell_spacing(vj));
            if frac <= 0.0 {
                continue;
            }
            let w = state_cfg.influence.omega(bond.r0, delta);
            let dt_j = th.temperature[j] - t_ref;
            let e_th = -mechanical_extension(0.0, bond.r0, alpha, dt_i, dt_j);
            acc += w * bond.r0 * e_th * frac * vj;
        }
        th.thermal_dilatation[i] = 3.0 * acc / m;
    }
}

/// Additive thermal LPS force on local point `i`:
///
/// `F_i^{th} = -V_i * sum_j (t_i^{th} + t_j^{th}) * y_hat * w_j * V_j`,
/// where
/// `t_k^{th} = omega * [ 3 K_k g_dil (theta_th,k / m_k) r0 + (15 mu_k g_dev / m_k) (e_th - theta_th,k r0 / 3) ]`.
///
/// Composes additively with `peri_state::state_based_force` to produce the exact
/// coupled LPS force for `e_mech = mechanical_extension(e, r0, alpha, dT_i, dT_j)`.
#[allow(clippy::too_many_arguments)]
pub fn state_thermal_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    let alpha = thermal_cfg.thermal_expansion;
    if alpha == 0.0 || i >= bond_store.bonds.len() {
        return [0.0; 3];
    }
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return [0.0; 3];
    }
    let delta = table.horizon;
    let t_ref = thermal_cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let theta_th_i = th.thermal_dilatation[i];
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let v_i = pd.volume[i];
    let xi = pos_f64(atoms.pos[i]);

    let mut f = [0.0f64; 3];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y == 0.0 {
            continue;
        }
        let r0 = bond.r0;
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(r0, delta);
        let dt_j = th.temperature[j] - t_ref;
        let e_th = -mechanical_extension(0.0, r0, alpha, dt_i, dt_j);

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_th_j = th.thermal_dilatation[j];

        let t_i = w
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_th_i / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_th - theta_th_i * r0 / 3.0));
        let t_j = w
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_th_j / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_th - theta_th_j * r0 / 3.0));

        let coeff = -(t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Accumulates the additive thermal LPS force onto `atoms.force[0..nlocal]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_state_thermal_forces(
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) {
    if thermal_cfg.thermal_expansion == 0.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    for i in 0..nlocal {
        let f = state_thermal_force_on_point(
            i,
            atoms,
            pd,
            st,
            th,
            bond_store,
            table,
            state_cfg,
            thermal_cfg,
            map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Single-pass mechanical dilatation `theta_mech = (3/m) * sum_j omega * r0 * e_mech * w_j * V_j`
/// using [`mechanical_extension`] directly, returning a vector of length `nlocal`.
#[allow(clippy::too_many_arguments)]
pub fn compute_thermo_state_dilatation(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> Vec<f64> {
    let nlocal = atoms.nlocal() as usize;
    let mut theta_mech = vec![0.0f64; nlocal];
    if bond_store.bonds.len() < nlocal {
        return theta_mech;
    }
    let delta = table.horizon;
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.reference_temperature();

    for i in 0..nlocal {
        let m = st.weighted_volume[i];
        if m <= 0.0 {
            continue;
        }
        let xi = pos_f64(atoms.pos[i]);
        let dt_i = th.temperature[i] - t_ref;
        let mut acc = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let xj = pos_f64(atoms.pos[j]);
            let dx = xj[0] - xi[0];
            let dy = xj[1] - xi[1];
            let dz = xj[2] - xi[2];
            let y = (dx * dx + dy * dy + dz * dz).sqrt();
            if y == 0.0 {
                continue;
            }
            let vj = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(bond.r0, delta, cell_spacing(vj));
            if frac <= 0.0 {
                continue;
            }
            let w = state_cfg.influence.omega(bond.r0, delta);
            let dt_j = th.temperature[j] - t_ref;
            let e_mech = mechanical_extension(y - bond.r0, bond.r0, alpha, dt_i, dt_j);
            acc += w * bond.r0 * e_mech * frac * vj;
        }
        theta_mech[i] = 3.0 * acc / m;
    }
    theta_mech
}

/// Single-pass combined elastic + thermal LPS force on local point `i`,
/// using [`mechanical_extension`] and precomputed mechanical dilatations
/// `theta_mech` directly.
#[allow(clippy::too_many_arguments)]
pub fn thermo_state_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    theta_mech: &[f64],
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    if i >= bond_store.bonds.len() {
        return [0.0; 3];
    }
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return [0.0; 3];
    }
    let delta = table.horizon;
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let v_i = pd.volume[i];
    let xi = pos_f64(atoms.pos[i]);

    let mut f = [0.0f64; 3];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y == 0.0 {
            continue;
        }
        let r0 = bond.r0;
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(r0, delta);
        let dt_j = th.temperature[j] - t_ref;
        let e_mech = mechanical_extension(y - r0, r0, alpha, dt_i, dt_j);

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let t_i = w
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_mech[i] / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_mech - theta_mech[i] * r0 / 3.0));
        let t_j = w
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_mech[j] / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_mech - theta_mech[j] * r0 / 3.0));

        let coeff = (t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` [Pa]
/// for the thermo-mechanically coupled ordinary state-based (LPS) model.
///
/// Uses `theta_mech = st.theta - th.thermal_dilatation` and
/// `e_mech = mechanical_extension(y - r0, r0, alpha, dT_i, dT_j)`.
#[allow(clippy::too_many_arguments)]
pub fn state_thermo_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 6] {
    if i >= bond_store.bonds.len() {
        return [0.0; 6];
    }
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return [0.0; 6];
    }
    let delta = table.horizon;
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.reference_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let theta_mech_i = st.theta[i] - th.thermal_dilatation[i];
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let xi = pos_f64(atoms.pos[i]);
    let ri = pd.ref_pos[i];

    let mut s_voigt = [0.0f64; 6];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y == 0.0 {
            continue;
        }
        let r0 = bond.r0;
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(r0, delta);
        let dt_j = th.temperature[j] - t_ref;
        let e_mech = mechanical_extension(y - r0, r0, alpha, dt_i, dt_j);

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_mech_j = st.theta[j] - th.thermal_dilatation[j];

        let t_i = w
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_mech_i / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_mech - theta_mech_i * r0 / 3.0));
        let t_j = w
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_mech_j / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_mech - theta_mech_j * r0 / 3.0));

        let f_scale = 0.5 * (t_i + t_j) * frac * v_j / y;
        let fx = f_scale * dx;
        let fy = f_scale * dy;
        let fz = f_scale * dz;
        let rx = pd.ref_pos[j][0] - ri[0];
        let ry = pd.ref_pos[j][1] - ri[1];
        let rz = pd.ref_pos[j][2] - ri[2];

        s_voigt[0] += fx * rx;
        s_voigt[1] += fy * ry;
        s_voigt[2] += fz * rz;
        s_voigt[3] += 0.5 * (fy * rz + fz * ry);
        s_voigt[4] += 0.5 * (fx * rz + fz * rx);
        s_voigt[5] += 0.5 * (fx * ry + fy * rx);
    }
    s_voigt
}

// ── GRASS Update Systems & Plugins ────────────────────────────────────────────

/// Update system (`Force`): adds the bond-based thermal expansion force to
/// `Atom::force`.
pub fn thermal_bond_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
) {
    let bond_store = registry.expect::<BondStore>("thermal_bond_force");
    let pd = registry.expect::<PeriAtom>("thermal_bond_force");
    let th = registry.expect::<PeriThermalAtom>("thermal_bond_force");
    let map = ThermalTagIndex::build(&atoms);
    compute_bond_thermal_forces(&mut atoms, &pd, &th, &bond_store, &table, &cfg, &map);
}

/// Update system (`PreForce`): computes per-point `thermal_dilatation` before
/// the state-based ghost exchange forwards it to partner ranks.
pub fn thermal_state_dilatation(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
) {
    let bond_store = registry.expect::<BondStore>("thermal_state_dilatation");
    let pd = registry.expect::<PeriAtom>("thermal_state_dilatation");
    let st = registry.expect::<PeriStateAtom>("thermal_state_dilatation");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_state_dilatation");
    let map = ThermalTagIndex::build(&atoms);
    compute_thermal_dilatation(
        &atoms,
        &pd,
        &st,
        &mut th,
        &bond_store,
        &table,
        &state_cfg,
        &thermal_cfg,
        &map,
    );
}

/// Update system (`Force`): adds the ordinary state-based (LPS) thermal
/// expansion force to `Atom::force`.
pub fn thermal_state_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
) {
    let bond_store = registry.expect::<BondStore>("thermal_state_force");
    let pd = registry.expect::<PeriAtom>("thermal_state_force");
    let st = registry.expect::<PeriStateAtom>("thermal_state_force");
    let th = registry.expect::<PeriThermalAtom>("thermal_state_force");
    let map = ThermalTagIndex::build(&atoms);
    compute_state_thermal_forces(
        &mut atoms,
        &pd,
        &st,
        &th,
        &bond_store,
        &table,
        &state_cfg,
        &thermal_cfg,
        &map,
    );
}

/// Wires isotropic thermal expansion into the **bond-based** force path
/// (`BondBasedPlugin` + `PeriThermalDataPlugin` or `PeriThermalPlugin`).
pub struct PeriThermalBondCouplingPlugin;

impl Plugin for PeriThermalBondCouplingPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_bond_forces", "pd_thermal_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermal_bond_coupling"]
    }

    fn build(&self, app: &mut App) {
        app.add_update_system(
            thermal_bond_force.label("peri_thermal_bond_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

/// Wires isotropic thermal expansion into the **ordinary state-based (LPS)**
/// force path (`PeriStatePlugin` + `PeriThermalDataPlugin` or
/// `PeriThermalPlugin`).
pub struct PeriThermalStateCouplingPlugin;

impl Plugin for PeriThermalStateCouplingPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_state_forces", "pd_thermal_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermal_state_coupling"]
    }

    fn build(&self, app: &mut App) {
        app.add_update_system(
            thermal_state_dilatation
                .after("peri_state_dilatation")
                .before("peri_state_ghost_sync")
                .label("peri_thermal_state_dilatation"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            thermal_state_force.label("peri_thermal_state_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peri_atom::{PeriMaterial, BOND_BASED_POISSON};
    use peri_state::{
        compute_dilatation, state_force_on_point, tag_index_map, InfluenceFn, PartialVolumeScheme,
        WeightedVolumeMode,
    };
    use soil_core::{register_atom_data, BondEntry, Config, ScheduleSetupSet};

    fn make_material(youngs: f64, nu: f64, delta: f64) -> PeriMaterialTable {
        let k_bb = youngs / (3.0 * (1.0 - 2.0 * BOND_BASED_POISSON));
        let c = 18.0 * k_bb / (std::f64::consts::PI * delta.powi(4));
        PeriMaterialTable {
            horizon: delta,
            materials: vec![PeriMaterial {
                name: "test".to_string(),
                density: 1000.0,
                youngs_mod: youngs,
                poisson_ratio: nu,
                bulk_modulus: youngs / (3.0 * (1.0 - 2.0 * nu)),
                shear_modulus: youngs / (2.0 * (1.0 + nu)),
                micromodulus: c,
                critical_stretch: f64::INFINITY,
            }],
        }
    }

    fn run_block_fixture<F>(nx: usize, dx: f64, delta: f64, check: F)
    where
        F: Fn(&mut Atom, &AtomDataRegistry) + Send + Sync + 'static,
    {
        let mut app = App::new();
        app.add_resource(Config::from_str(
            "[comm]\nprocessors_x = 1\nprocessors_y = 1\nprocessors_z = 1\n\
             [domain]\nx_low = -0.1\nx_high = 0.1\ny_low = -0.1\ny_high = 0.1\nz_low = -0.1\nz_high = 0.1\n\
             boundary_x = \"fixed\"\nboundary_y = \"fixed\"\nboundary_z = \"fixed\"\n\
             [neighbor]\nskin_fraction = 1.1\nbin_size = 0.004\nevery = 1\nsort_every = 0\n\
             [run]\nsteps = 0\ndt = 1.0\n",
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_core::AtomPlugin);
        register_atom_data!(&mut app, PeriAtom::new());
        register_atom_data!(&mut app, PeriStateAtom::new());
        register_atom_data!(&mut app, PeriThermalAtom::new());
        register_atom_data!(&mut app, BondStore::new());

        let vol = dx * dx * dx;
        let setup = move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let mut tag = 1u32;
            for ix in 0..nx {
                for iy in 0..nx {
                    for iz in 0..nx {
                        let p = [
                            (ix as f64 + 0.5) * dx,
                            (iy as f64 + 0.5) * dx,
                            (iz as f64 + 0.5) * dx,
                        ];
                        let next_natoms = atoms.natoms() + 1;
                        soil_core::ParticleStore::new(&mut atoms, &registry)
                            .push_default_local(next_natoms)
                            .expect("insert point");
                        let i = atoms.len() - 1;
                        atoms.tag[i] = tag;
                        atoms.pos[i] = p;
                        atoms.vel[i] = [0.0; 3];
                        atoms.force[i] = [0.0; 3];
                        atoms.mass[i] = 1.0;
                        atoms.inv_mass[i] = 1.0;
                        atoms.atom_type[i] = 0;
                        atoms.cutoff_radius[i] = delta;
                        atoms.origin_index[i] = 0;
                        atoms.image[i] = [0; 3];
                        atoms.is_ghost[i] = false;
                        tag += 1;

                        let mut pd = registry.expect_mut::<PeriAtom>("fixture");
                        pd.ref_pos[i] = p;
                        pd.volume[i] = vol;
                        pd.n0[i] = 0.0;
                        pd.damage[i] = 0.0;
                        drop(pd);

                        let mut st = registry.expect_mut::<PeriStateAtom>("fixture");
                        st.theta[i] = 0.0;
                        st.weighted_volume[i] = 0.0;
                        st.surface_dilatation[i] = 1.0;
                        st.surface_deviatoric[i] = 1.0;
                        drop(st);

                        let mut th = registry.expect_mut::<PeriThermalAtom>("fixture");
                        th.temperature[i] = 300.0;
                        th.conductivity[i] = 1.0;
                        th.heat_capacity[i] = 1.0e6;
                        th.heat_source[i] = 0.0;
                        th.heat_rate[i] = 0.0;
                        th.surface_correction[i] = [1.0; 3];
                        th.thermal_dilatation[i] = 0.0;
                    }
                }
            }
            check(&mut atoms, &registry);
        };

        app.add_setup_system(setup, ScheduleSetupSet::Setup);
        app.start();
    }

    fn populate_bonds_and_weighted_volume(
        atoms: &Atom,
        pd: &mut PeriAtom,
        st: &mut PeriStateAtom,
        bond_store: &mut BondStore,
        delta: f64,
        state_cfg: &StateConfig,
    ) {
        let n = atoms.nlocal() as usize;
        let search = state_cfg
            .partial_volume
            .search_radius(delta, cell_spacing(pd.volume[0]));
        for i in 0..n {
            bond_store.bonds[i].clear();
            let mut m = 0.0;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = [
                    pd.ref_pos[j][0] - pd.ref_pos[i][0],
                    pd.ref_pos[j][1] - pd.ref_pos[i][1],
                    pd.ref_pos[j][2] - pd.ref_pos[i][2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if r > 0.0 && r <= search {
                    bond_store.bonds[i].push(BondEntry {
                        partner_tag: atoms.tag[j],
                        bond_type: BOND_INTACT,
                        r0: r,
                    });
                    let frac = state_cfg
                        .partial_volume
                        .fraction(r, delta, cell_spacing(pd.volume[j]));
                    if frac > 0.0 {
                        m += state_cfg.influence.omega(r, delta) * r * r * frac * pd.volume[j];
                    }
                }
            }
            pd.n0[i] = bond_store.bonds[i].len() as f64;
            st.weighted_volume[i] = match state_cfg.weighted_volume {
                WeightedVolumeMode::Discrete => m,
                WeightedVolumeMode::Analytic => state_cfg.influence.analytic_weighted_volume(delta),
            };
        }
    }

    #[test]
    fn free_expansion_produces_zero_net_force_for_bond_and_state_models() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 2.0e-5;
        let dt = 80.0;
        let eps_th = alpha * dt;

        run_block_fixture(4, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::Linear,
                weighted_volume: WeightedVolumeMode::Discrete,
                surface_correction: peri_state::SurfaceCorrection::None,
            };
            {
                let mut pd = registry.expect_mut::<PeriAtom>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let mut bond_store = registry.expect_mut::<BondStore>("test");
                populate_bonds_and_weighted_volume(
                    atoms,
                    &mut pd,
                    &mut st,
                    &mut bond_store,
                    delta,
                    &state_cfg,
                );
            }

            let thermal_cfg = ThermalConfig {
                initial_temperature: 300.0,
                reference_temperature: Some(300.0),
                thermal_expansion: alpha,
                ..Default::default()
            };
            {
                let pd = registry.expect::<PeriAtom>("test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                for i in 0..n {
                    th.temperature[i] = 300.0 + dt;
                    for a in 0..3 {
                        atoms.pos[i][a] = pd.ref_pos[i][a] * (1.0 + eps_th);
                    }
                }
            }

            let pd = registry.expect::<PeriAtom>("test");
            let bond_store = registry.expect::<BondStore>("test");
            let th_map = ThermalTagIndex::build(atoms);
            let st_map = tag_index_map(atoms);

            // Bond-based check (at nu = 0.25)
            let table_bb = make_material(10.0e9, 0.25, delta);
            {
                let th = registry.expect::<PeriThermalAtom>("test");
                for i in 0..n {
                    let f = thermo_bond_force_on_point(
                        i,
                        atoms,
                        &pd,
                        &th,
                        &bond_store,
                        &table_bb,
                        &thermal_cfg,
                        &th_map,
                    );
                    let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    assert!(
                        mag < 1.0e-10,
                        "bond-based free expansion force nonzero at point {i}: {mag:.3e}"
                    );
                }
            }

            // State-based check at multiple Poisson's ratios (including nu != 0.25)
            for &nu in &[0.0, 0.25, 0.35] {
                let table = make_material(10.0e9, nu, delta);
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                compute_dilatation(atoms, &pd, &mut st, &bond_store, &table, &state_cfg, &st_map);
                compute_thermal_dilatation(
                    atoms,
                    &pd,
                    &st,
                    &mut th,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &th_map,
                );
                for i in 0..n {
                    let f_el = state_force_on_point(
                        i,
                        atoms,
                        &pd,
                        &st,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &st_map,
                    );
                    let f_th = state_thermal_force_on_point(
                        i,
                        atoms,
                        &pd,
                        &st,
                        &th,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &thermal_cfg,
                        &th_map,
                    );
                    let net = [f_el[0] + f_th[0], f_el[1] + f_th[1], f_el[2] + f_th[2]];
                    let mag = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
                    assert!(
                        mag < 1.0e-10,
                        "state-based (nu={nu}) free expansion force nonzero at point {i}: {mag:.3e}"
                    );
                }
            }
        });
    }

    #[test]
    fn additive_split_matches_single_pass_for_nonuniform_temperature_and_strain() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 1.5e-5;

        run_block_fixture(4, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::Linear,
                weighted_volume: WeightedVolumeMode::Discrete,
                surface_correction: peri_state::SurfaceCorrection::None,
            };
            {
                let mut pd = registry.expect_mut::<PeriAtom>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let mut bond_store = registry.expect_mut::<BondStore>("test");
                populate_bonds_and_weighted_volume(
                    atoms,
                    &mut pd,
                    &mut st,
                    &mut bond_store,
                    delta,
                    &state_cfg,
                );
            }

            let thermal_cfg = ThermalConfig {
                initial_temperature: 300.0,
                reference_temperature: Some(300.0),
                thermal_expansion: alpha,
                ..Default::default()
            };
            {
                let pd = registry.expect::<PeriAtom>("test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                for i in 0..n {
                    let p = pd.ref_pos[i];
                    // Non-uniform temperature and non-isotropic strain
                    th.temperature[i] = 310.0 + 1.0e4 * p[0] - 4.0e3 * p[1];
                    atoms.pos[i] = [
                        p[0] * (1.0 + 3.0e-4) + 1.0e-4 * p[1],
                        p[1] * (1.0 - 1.0e-4),
                        p[2] * (1.0 + 2.0e-4),
                    ];
                }
            }

            let table = make_material(50.0e9, 0.30, delta);
            let pd = registry.expect::<PeriAtom>("test");
            let bond_store = registry.expect::<BondStore>("test");
            let mut st = registry.expect_mut::<PeriStateAtom>("test");
            let mut th = registry.expect_mut::<PeriThermalAtom>("test");
            let th_map = ThermalTagIndex::build(atoms);
            let st_map = tag_index_map(atoms);

            compute_dilatation(atoms, &pd, &mut st, &bond_store, &table, &state_cfg, &st_map);
            compute_thermal_dilatation(
                atoms,
                &pd,
                &st,
                &mut th,
                &bond_store,
                &table,
                &state_cfg,
                &thermal_cfg,
                &th_map,
            );
            let theta_mech = compute_thermo_state_dilatation(
                atoms,
                &pd,
                &st,
                &th,
                &bond_store,
                &table,
                &state_cfg,
                &thermal_cfg,
                &th_map,
            );

            for i in 0..n {
                // Dilatation split
                let d_theta = (st.theta[i] - th.thermal_dilatation[i] - theta_mech[i]).abs();
                assert!(
                    d_theta < 1.0e-14,
                    "theta split mismatch at {i}: {d_theta:.3e}"
                );

                // State-based force split vs single-pass
                let f_el = state_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &st,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &st_map,
                );
                let f_th = state_thermal_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &st,
                    &th,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &th_map,
                );
                let f_single = thermo_state_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &st,
                    &th,
                    &theta_mech,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &th_map,
                );
                let f_scale = (f_single[0] * f_single[0]
                    + f_single[1] * f_single[1]
                    + f_single[2] * f_single[2])
                    .sqrt()
                    .max(1.0);
                for a in 0..3 {
                    let err = (f_el[a] + f_th[a] - f_single[a]).abs() / f_scale;
                    assert!(
                        err < 1.0e-12,
                        "state force split mismatch at {i}[{a}]: rel={err:.3e}"
                    );
                }
            }
        });
    }

    #[test]
    fn state_and_bond_thermal_forces_coincide_at_poisson_quarter() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 1.2e-5;

        run_block_fixture(4, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::None,
                weighted_volume: WeightedVolumeMode::Analytic,
                surface_correction: peri_state::SurfaceCorrection::None,
            };
            {
                let mut pd = registry.expect_mut::<PeriAtom>("test");
                let mut st = registry.expect_mut::<PeriStateAtom>("test");
                let mut bond_store = registry.expect_mut::<BondStore>("test");
                populate_bonds_and_weighted_volume(
                    atoms,
                    &mut pd,
                    &mut st,
                    &mut bond_store,
                    delta,
                    &state_cfg,
                );
            }

            let thermal_cfg = ThermalConfig {
                initial_temperature: 300.0,
                reference_temperature: Some(300.0),
                thermal_expansion: alpha,
                ..Default::default()
            };
            {
                let pd = registry.expect::<PeriAtom>("test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                for i in 0..n {
                    th.temperature[i] = 350.0 + 5.0e3 * pd.ref_pos[i][0];
                }
            }

            let table = make_material(20.0e9, 0.25, delta);
            let pd = registry.expect::<PeriAtom>("test");
            let bond_store = registry.expect::<BondStore>("test");
            let st = registry.expect::<PeriStateAtom>("test");
            let mut th = registry.expect_mut::<PeriThermalAtom>("test");
            let map = ThermalTagIndex::build(atoms);

            compute_thermal_dilatation(
                atoms,
                &pd,
                &st,
                &mut th,
                &bond_store,
                &table,
                &state_cfg,
                &thermal_cfg,
                &map,
            );

            for i in 0..n {
                let f_bb = bond_thermal_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &th,
                    &bond_store,
                    &table,
                    &thermal_cfg,
                    &map,
                );
                let f_st = state_thermal_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &st,
                    &th,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &map,
                );
                let scale = (f_bb[0] * f_bb[0] + f_bb[1] * f_bb[1] + f_bb[2] * f_bb[2])
                    .sqrt()
                    .max(1.0);
                for a in 0..3 {
                    let err = (f_bb[a] - f_st[a]).abs() / scale;
                    assert!(
                        err < 1.0e-13,
                        "bond vs state thermal force mismatch at {i}[{a}]: rel={err:.3e}"
                    );
                }
            }
        });
    }
}
