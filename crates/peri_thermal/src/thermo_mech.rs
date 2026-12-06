//! Thermo-mechanical and eigenstrain force-path wiring for bond-based and
//! ordinary state-based (LPS) peridynamics.
//!
//! ## Formulation
//!
//! Following Oterkus, Madenci & Agwai (2014), *JMPS* 64, 1–23
//! (doi:10.1016/j.jmps.2013.10.011), isotropic linear thermal expansion and
//! prescribed isotropic eigenstrain subtract the pairwise inelastic bond stretch
//! `s_inel = alpha * (dT_i + dT_j) / 2 + (eig_i + eig_j) / 2` from the geometric
//! bond stretch (bond-based tier) and the inelastic elongation `e_inel = s_inel * r0`
//! from the scalar bond extension `e = |y| - r0` (ordinary state-based LPS tier):
//!
//! - **Bond-based:**
//!   `F_i = V_i * sum_j c_ij * mechanical_stretch_with_eigenstrain(s, ...) * y_hat * V_j`
//!   `= F_i^{bond_based} - V_i * sum_j c_ij * s_inel * y_hat * V_j`
//! - **Ordinary state-based (LPS):**
//!   `e_mech = e - e_inel`, `theta_mech = theta - theta_inel` with
//!   `theta_inel,i = (3 / m_i) * sum_j omega(r0) * r0 * e_inel * w_j * V_j`,
//!   and by linearity of the LPS force state in `(e, theta)`:
//!   `F_i^{LPS}(e_mech, theta_mech) = F_i^{LPS}(e, theta) - V_i * sum_j (t_i^{inel} + t_j^{inel}) * y_hat * w_j * V_j`.
//!
//! Because both elastic force operators are linear in the bond deformation, the
//! inelastic contributions compose **additively** with `peri_bond::BondBasedPlugin`
//! and `peri_state::PeriStatePlugin` via [`PeriBondThermoMechPlugin`] and
//! [`PeriThermoMechPlugin`], leaving the purely mechanical crates unmodified.
//! Single-pass combined kernels ([`thermo_bond_force_on_point`],
//! [`compute_thermo_state_dilatation`], [`thermo_state_force_on_point`]) and
//! thermoelastic virial stress helpers ([`bond_thermo_virial_stress_on_point`],
//! [`state_thermo_virial_stress_on_point`],
//! [`state_thermo_virial_stress_on_point_in_domain`]) are also provided and
//! unit-tested to match the additive split to machine precision.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_state::{
    cell_spacing, directional_bond_weight, state_virial_stress_on_point_in_domain_with_inelastic,
    state_virial_stress_on_point_with_inelastic, PeriStateAtom, StateConfig, SurfaceCorrection,
    TagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommBuffers, CommResource, CommTopology, Domain,
    ParticleSimScheduleSet,
};

use crate::coupling::{
    bond_inelastic_stretch, mechanical_extension_with_eigenstrain,
    mechanical_stretch_with_eigenstrain,
};
use crate::plugin::{
    bond_displacement, pos_f64, PeriThermalAtom, ThermalConfig, ThermalTagIndex, BOND_INTACT,
};

// ── State-based (LPS) inelastic dilatation and additive force ─────────────────

/// Computes per-point inelastic dilatation `theta_inel` for ordinary
/// state-based thermo-mechanical coupling (thermal expansion + eigenstrain),
/// without periodic minimum-image wrapping (use
/// [`compute_inelastic_dilatation_in_domain`] when any axis is periodic).
///
/// For each local point `i`:
/// `theta_inel_i = (3 / m_i) * sum_j omega_i(xi) * |xi| * (s_inel_ij * |xi|) * frac_j * V_j`
/// where `s_inel_ij = alpha * ((dT_i + dT_j)/2) + (eig_i + eig_j)/2` and
/// `omega_i(xi) = omega(|xi|) * g_i(n)` under [`SurfaceCorrection::Directional`]
/// (or `omega(|xi|)` otherwise). Allocation-free SoA bond loop.
#[allow(clippy::too_many_arguments)]
pub fn compute_inelastic_dilatation(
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
    compute_inelastic_dilatation_impl(
        atoms,
        pd,
        st,
        th,
        bond_store,
        table,
        state_cfg,
        thermal_cfg,
        [false; 3],
        [0.0; 3],
        map,
    );
}

/// Computes per-point inelastic dilatation `theta_inel` for ordinary
/// state-based thermo-mechanical coupling, applying minimum-image wrapping
/// along periodic axes of `domain` (needed for reference bond vectors under
/// [`SurfaceCorrection::Directional`]).
#[allow(clippy::too_many_arguments)]
pub fn compute_inelastic_dilatation_in_domain(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &mut PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) {
    compute_inelastic_dilatation_impl(
        atoms,
        pd,
        st,
        th,
        bond_store,
        table,
        state_cfg,
        thermal_cfg,
        domain.periodic_flags(),
        domain.size,
        map,
    );
}

#[allow(clippy::too_many_arguments)]
fn compute_inelastic_dilatation_impl(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &mut PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &ThermalTagIndex,
) {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;

    for i in 0..nlocal {
        let m_i = st.weighted_volume[i];
        if m_i <= 0.0 {
            th.inelastic_theta[i] = 0.0;
            continue;
        }
        let dt_i = th.temperature[i] - t_ref;
        let eig_i = th.eigenstrain[i];
        let x0_i = pd.ref_pos[i];
        let c_i = if use_dir {
            st.surface_directional[i]
        } else {
            [1.0; 3]
        };
        let mut acc = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(r0, delta, cell_spacing(v_j));
            if frac <= 0.0 {
                continue;
            }
            let mut w = state_cfg.influence.omega(r0, delta);
            if use_dir {
                let xi_ref = bond_displacement(x0_i, pd.ref_pos[j], pflags, box_size);
                w *= directional_bond_weight(c_i, xi_ref, r0);
            }
            let s_inel = bond_inelastic_stretch(
                alpha,
                dt_i,
                th.temperature[j] - t_ref,
                eig_i,
                th.eigenstrain[j],
            );
            acc += w * r0 * (s_inel * r0) * frac * v_j;
        }
        th.inelastic_theta[i] = 3.0 * acc / m_i;
    }
}

/// Computes the additive inelastic (thermal + eigenstrain) force contribution
/// on local point `i` for ordinary state-based peridynamics (LPS) without
/// periodic minimum-image wrapping (use [`state_thermal_force_on_point_in_domain`]
/// when any axis is periodic).
///
/// By linearity of the LPS force state, replacing total extension `e` with
/// `e_mech = e - s_inel * r0` and total dilatation `theta` with
/// `theta_mech = theta - theta_inel` is algebraically identical to adding
/// `-F_inel` to the elastic LPS force computed by `peri_state`.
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
    state_thermal_force_on_point_impl(
        i,
        atoms,
        pd,
        st,
        th,
        bond_store,
        table,
        state_cfg,
        thermal_cfg,
        [false; 3],
        [0.0; 3],
        map,
    )
}

/// Computes the additive inelastic (thermal + eigenstrain) force contribution
/// on local point `i` for ordinary state-based peridynamics (LPS), applying
/// minimum-image wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn state_thermal_force_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    state_thermal_force_on_point_impl(
        i,
        atoms,
        pd,
        st,
        th,
        bond_store,
        table,
        state_cfg,
        thermal_cfg,
        domain.periodic_flags(),
        domain.size,
        map,
    )
}

#[allow(clippy::too_many_arguments)]
fn state_thermal_force_on_point_impl(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &ThermalTagIndex,
) -> [f64; 3] {
    let delta = table.horizon;
    let mut f = [0.0f64; 3];
    if i >= bond_store.bonds.len() {
        return f;
    }
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return f;
    }
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let v_i = pd.volume[i];
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
    let theta_inel_i = th.inelastic_theta[i];
    let xi = pos_f64(atoms.pos[i]);
    let x0_i = pd.ref_pos[i];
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
        let d = bond_displacement(xi, pos_f64(atoms.pos[j]), pflags, box_size);
        let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y == 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(r0, delta);
        let (w_i, w_j) = if use_dir {
            let xi_ref = bond_displacement(x0_i, pd.ref_pos[j], pflags, box_size);
            (
                w * directional_bond_weight(c_i, xi_ref, r0),
                w * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (w, w)
        };
        let s_inel = bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
        let e_inel = s_inel * r0;
        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);
        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_inel_j = th.inelastic_theta[j];

        let t_inel_i = w_i
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_inel_i / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_inel - theta_inel_i * r0 / 3.0));
        let t_inel_j = w_j
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_inel_j / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_inel - theta_inel_j * r0 / 3.0));

        let coeff = -(t_inel_i + t_inel_j) * v_i * frac * v_j / y;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }
    f
}

// ── Bond-based additive force ─────────────────────────────────────────────────

/// Computes the additive inelastic (thermal + eigenstrain) force contribution
/// on local point `i` for bond-based peridynamics (`c = 18 K / (pi delta^4)`)
/// without periodic minimum-image wrapping (use
/// [`bond_thermal_force_on_point_in_domain`] when any axis is periodic).
///
/// Adding this force to `peri_bond::bond_based_force` replaces total bond
/// stretch `s` with mechanical stretch `s_mech = s - s_inel`, preserving exact
/// pairwise antisymmetry.
#[allow(clippy::too_many_arguments)]
pub fn bond_thermal_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    bond_thermal_force_on_point_impl(
        i,
        atoms,
        pd,
        th,
        bond_store,
        table,
        thermal_cfg,
        [false; 3],
        [0.0; 3],
        map,
    )
}

/// Computes the additive inelastic (thermal + eigenstrain) force contribution
/// on local point `i` for bond-based peridynamics, applying minimum-image
/// wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn bond_thermal_force_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    thermal_cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    bond_thermal_force_on_point_impl(
        i,
        atoms,
        pd,
        th,
        bond_store,
        table,
        thermal_cfg,
        domain.periodic_flags(),
        domain.size,
        map,
    )
}

#[allow(clippy::too_many_arguments)]
fn bond_thermal_force_on_point_impl(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    thermal_cfg: &ThermalConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &ThermalTagIndex,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    if i >= bond_store.bonds.len() {
        return f;
    }
    let ti = atoms.atom_type[i] as usize;
    let v_i = pd.volume[i];
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
    let xi = pos_f64(atoms.pos[i]);

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let d = bond_displacement(xi, pos_f64(atoms.pos[j]), pflags, box_size);
        let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y == 0.0 {
            continue;
        }
        let tj = atoms.atom_type[j] as usize;
        let c_eff = table.micromodulus_ij(ti, tj);
        let s_inel = bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
        let coeff = -(c_eff * s_inel) * v_i * pd.volume[j] / y;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }
    f
}

// ── Single-pass combined kernels ──────────────────────────────────────────────

/// Single-pass combined elastic + inelastic bond-based force on local point `i`,
/// using [`mechanical_stretch_with_eigenstrain`] directly.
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
    let t_ref = cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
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
        let s_mech = mechanical_stretch_with_eigenstrain(
            s,
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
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

/// Computes the combined mechanical dilatation `theta_mech = theta - theta_inel`
/// directly in a single pass over intact bonds for every local point `i`.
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
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    let mut theta_mech = vec![0.0f64; atoms.len()];
    if bond_store.bonds.len() < nlocal {
        return theta_mech;
    }
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;

    for i in 0..nlocal {
        let m_i = st.weighted_volume[i];
        if m_i <= 0.0 {
            continue;
        }
        let xi = pos_f64(atoms.pos[i]);
        let x0_i = pd.ref_pos[i];
        let c_i = if use_dir {
            st.surface_directional[i]
        } else {
            [1.0; 3]
        };
        let dt_i = th.temperature[i] - t_ref;
        let eig_i = th.eigenstrain[i];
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
            let r0 = bond.r0;
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(r0, delta, cell_spacing(v_j));
            if frac <= 0.0 {
                continue;
            }
            let mut w = state_cfg.influence.omega(r0, delta);
            if use_dir {
                let xi_ref = [
                    pd.ref_pos[j][0] - x0_i[0],
                    pd.ref_pos[j][1] - x0_i[1],
                    pd.ref_pos[j][2] - x0_i[2],
                ];
                w *= directional_bond_weight(c_i, xi_ref, r0);
            }
            let e_mech = mechanical_extension_with_eigenstrain(
                y - r0,
                r0,
                alpha,
                dt_i,
                th.temperature[j] - t_ref,
                eig_i,
                th.eigenstrain[j],
            );
            acc += w * r0 * e_mech * frac * v_j;
        }
        theta_mech[i] = 3.0 * acc / m_i;
    }
    theta_mech
}

/// Single-pass combined elastic + inelastic LPS force on local point `i`,
/// using [`mechanical_extension_with_eigenstrain`] and precomputed mechanical
/// dilatations `theta_mech` directly.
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
    let t_ref = thermal_cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let v_i = pd.volume[i];
    let xi = pos_f64(atoms.pos[i]);
    let x0_i = pd.ref_pos[i];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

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
        let (w_i, w_j) = if use_dir {
            let xi_ref = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            (
                w * directional_bond_weight(c_i, xi_ref, r0),
                w * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (w, w)
        };
        let e_mech = mechanical_extension_with_eigenstrain(
            y - r0,
            r0,
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let t_i = w_i
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_mech[i] / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_mech - theta_mech[i] * r0 / 3.0));
        let t_j = w_j
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_mech[j] / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_mech - theta_mech[j] * r0 / 3.0));

        let coeff = (t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

// ── Virial Cauchy stress helpers ──────────────────────────────────────────────

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` [Pa]
/// for the thermo-mechanically coupled bond-based model (including any
/// prescribed isotropic eigenstrain).
///
/// Evaluates `sigma_ab = 0.5 * sum_j f_{ij,a} * xi_{ij,b} * V_j` where
/// `f_{ij} = c_ij * mechanical_stretch_with_eigenstrain(s, ...) * y_hat` and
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
    let t_ref = cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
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
        let s_mech = mechanical_stretch_with_eigenstrain(
            s,
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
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

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` [Pa]
/// for the thermo-mechanically coupled ordinary state-based (LPS) model
/// (including any prescribed isotropic eigenstrain), without periodic
/// minimum-image wrapping.
///
/// Delegates to [`peri_state::state_virial_stress_on_point_with_inelastic`]
/// using `th.inelastic_theta` and [`bond_inelastic_stretch`].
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
    map: &TagIndex,
) -> [f64; 6] {
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    state_virial_stress_on_point_with_inelastic(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        map,
        Some(&th.inelastic_theta),
        |a, b| {
            bond_inelastic_stretch(
                alpha,
                th.temperature[a] - t_ref,
                th.temperature[b] - t_ref,
                th.eigenstrain[a],
                th.eigenstrain[b],
            )
        },
    )
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` [Pa]
/// for the thermo-mechanically coupled ordinary state-based (LPS) model,
/// applying minimum-image wrapping along periodic axes of `domain`.
///
/// Delegates to
/// [`peri_state::state_virial_stress_on_point_in_domain_with_inelastic`].
#[allow(clippy::too_many_arguments)]
pub fn state_thermo_virial_stress_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    domain: &Domain,
    map: &TagIndex,
) -> [f64; 6] {
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    state_virial_stress_on_point_in_domain_with_inelastic(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        domain,
        map,
        Some(&th.inelastic_theta),
        |a, b| {
            bond_inelastic_stretch(
                alpha,
                th.temperature[a] - t_ref,
                th.temperature[b] - t_ref,
                th.eigenstrain[a],
                th.eigenstrain[b],
            )
        },
    )
}

// ── GRASS Update Systems & Plugins ────────────────────────────────────────────

/// Update system (`PreForce`, after [`crate::plugin::thermal_ghost_sync`]):
/// computes per-point inelastic dilatation `inelastic_theta` for state-based
/// thermo-mechanical coupling.
pub fn thermal_inelastic_dilatation(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("thermal_inelastic_dilatation");
    let pd = registry.expect::<PeriAtom>("thermal_inelastic_dilatation");
    let st = registry.expect::<PeriStateAtom>("thermal_inelastic_dilatation");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_inelastic_dilatation");
    let map = ThermalTagIndex::build(&atoms);
    compute_inelastic_dilatation_in_domain(
        &atoms,
        &pd,
        &st,
        &mut th,
        &bond_store,
        &table,
        &state_cfg,
        &thermal_cfg,
        &domain,
        &map,
    );
}

/// Update system (`PreForce`, after [`thermal_inelastic_dilatation`]):
/// forwards updated `inelastic_theta` to ghost rows.
pub fn thermal_inelastic_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Update system (`Force`): adds the state-based thermo-mechanical +
/// eigenstrain force contribution to `atoms.force`.
pub fn state_thermal_mechanical_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("state_thermal_mechanical_force");
    let pd = registry.expect::<PeriAtom>("state_thermal_mechanical_force");
    let st = registry.expect::<PeriStateAtom>("state_thermal_mechanical_force");
    let th = registry.expect::<PeriThermalAtom>("state_thermal_mechanical_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let map = ThermalTagIndex::build(&atoms);
    for i in 0..nlocal {
        let f = state_thermal_force_on_point_in_domain(
            i,
            &atoms,
            &pd,
            &st,
            &th,
            &bond_store,
            &table,
            &state_cfg,
            &thermal_cfg,
            &domain,
            &map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Update system (`Force`): adds the bond-based thermo-mechanical +
/// eigenstrain force contribution to `atoms.force`.
pub fn bond_thermal_mechanical_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("bond_thermal_mechanical_force");
    let pd = registry.expect::<PeriAtom>("bond_thermal_mechanical_force");
    let th = registry.expect::<PeriThermalAtom>("bond_thermal_mechanical_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let map = ThermalTagIndex::build(&atoms);
    for i in 0..nlocal {
        let f = bond_thermal_force_on_point_in_domain(
            i,
            &atoms,
            &pd,
            &th,
            &bond_store,
            &table,
            &thermal_cfg,
            &domain,
            &map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Ordinary state-based thermo-mechanical coupling plugin.
///
/// Couples thermal expansion (`alpha * (T_avg - T_ref)`) and prescribed
/// isotropic eigenstrain (`eigenstrain` / [`crate::plugin::EigenstrainHook`])
/// into the linear peridynamic solid force state of
/// [`peri_state::PeriStatePlugin`].
pub struct PeriThermoMechPlugin;

impl Plugin for PeriThermoMechPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_thermal", "pd_state_forces"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermomech"]
    }

    fn build(&self, app: &mut App) {
        app.add_update_system(
            thermal_inelastic_dilatation
                .after("peri_thermal_ghost_sync")
                .label("peri_thermal_inelastic_dilatation"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            thermal_inelastic_ghost_sync
                .after("peri_thermal_inelastic_dilatation")
                .label("peri_thermal_inelastic_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            state_thermal_mechanical_force.label("peri_thermal_state_mech_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

/// Bond-based thermo-mechanical coupling plugin.
///
/// Couples thermal expansion (`alpha * (T_avg - T_ref)`) and prescribed
/// isotropic eigenstrain (`eigenstrain` / [`crate::plugin::EigenstrainHook`])
/// into the constant-micromodulus bond force of `peri_bond::BondBasedPlugin`.
pub struct PeriBondThermoMechPlugin;

impl Plugin for PeriBondThermoMechPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_thermal", "pd_bond_forces"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermomech"]
    }

    fn build(&self, app: &mut App) {
        app.add_update_system(
            bond_thermal_mechanical_force.label("peri_thermal_bond_mech_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peri_atom::{PeriMaterial, BOND_BASED_POISSON};
    use peri_state::{
        compute_dilatation, directional_moment_matrix, solve_directional_weights,
        state_force_on_point, tag_index_map, InfluenceFn, PartialVolumeScheme, RefBond,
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
                        st.surface_directional[i] = [1.0; 3];
                        drop(st);

                        let mut th = registry.expect_mut::<PeriThermalAtom>("fixture");
                        th.temperature[i] = 300.0;
                        th.conductivity[i] = 1.0;
                        th.heat_capacity[i] = 1.0e6;
                        th.heat_source[i] = 0.0;
                        th.heat_rate[i] = 0.0;
                        th.surface_correction[i] = [1.0; 3];
                        th.eigenstrain[i] = 0.0;
                        th.inelastic_theta[i] = 0.0;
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

        if state_cfg.surface_correction == SurfaceCorrection::Directional {
            let map = tag_index_map(atoms);
            let mut dir_mats = vec![[[0.0f64; 3]; 3]; n];
            let mut m_max = 0.0f64;
            let mut scratch = Vec::new();
            for i in 0..n {
                scratch.clear();
                let mut m_disc = 0.0f64;
                for b in &bond_store.bonds[i] {
                    let Some(j) = map.get(b.partner_tag) else {
                        continue;
                    };
                    let frac = state_cfg
                        .partial_volume
                        .fraction(b.r0, delta, cell_spacing(pd.volume[j]));
                    if frac <= 0.0 {
                        continue;
                    }
                    let xi = [
                        pd.ref_pos[j][0] - pd.ref_pos[i][0],
                        pd.ref_pos[j][1] - pd.ref_pos[i][1],
                        pd.ref_pos[j][2] - pd.ref_pos[i][2],
                    ];
                    let weight = frac * pd.volume[j];
                    m_disc += state_cfg.influence.omega(b.r0, delta) * b.r0 * b.r0 * weight;
                    scratch.push(RefBond {
                        xi,
                        r0: b.r0,
                        weight,
                    });
                }
                m_max = m_max.max(m_disc);
                dir_mats[i] = directional_moment_matrix(&scratch, state_cfg.influence, delta);
            }
            for i in 0..n {
                let c = solve_directional_weights(dir_mats[i], m_max);
                st.surface_directional[i] = c;
                if state_cfg.weighted_volume == WeightedVolumeMode::Discrete {
                    let mut m_eff = 0.0;
                    for row in &dir_mats[i] {
                        for (m_ab, c_b) in row.iter().zip(c.iter()) {
                            m_eff += m_ab * c_b;
                        }
                    }
                    if m_eff > 0.0 {
                        st.weighted_volume[i] = m_eff;
                    }
                }
            }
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
                compute_inelastic_dilatation(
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
                    th.eigenstrain[i] = -2.0e-4 + 1.0e-2 * p[2];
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
            compute_inelastic_dilatation(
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
                let d_theta = (st.theta[i] - th.inelastic_theta[i] - theta_mech[i]).abs();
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

            compute_inelastic_dilatation(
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

    #[test]
    fn directional_surface_correction_free_expansion_zero_force_and_stress() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 2.0e-5;
        let dt = 80.0;
        let eps_th = alpha * dt;

        for wv_mode in [WeightedVolumeMode::Discrete, WeightedVolumeMode::Analytic] {
            run_block_fixture(5, dx, delta, move |atoms, registry| {
                let n = atoms.nlocal() as usize;
                let state_cfg = StateConfig {
                    influence: InfluenceFn::InverseLength,
                    partial_volume: PartialVolumeScheme::Linear,
                    weighted_volume: wv_mode,
                    surface_correction: SurfaceCorrection::Directional,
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
                    let max_c = st
                        .surface_directional
                        .iter()
                        .take(n)
                        .flat_map(|c| c.iter().copied())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_c > 1.2,
                        "expected non-trivial directional surface correction, got max_c={max_c}"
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

                for &nu in &[0.0, 0.25, 0.35] {
                    let table = make_material(10.0e9, nu, delta);
                    let mut st = registry.expect_mut::<PeriStateAtom>("test");
                    let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                    compute_dilatation(
                        atoms,
                        &pd,
                        &mut st,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &st_map,
                    );
                    compute_inelastic_dilatation(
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
                        let d_theta = (st.theta[i] - th.inelastic_theta[i]).abs();
                        assert!(
                            d_theta < 1.0e-14,
                            "directional ({wv_mode:?}, nu={nu}) free expansion theta mismatch at {i}: {d_theta:.3e}"
                        );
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
                            "directional ({wv_mode:?}, nu={nu}) free expansion force nonzero at {i}: {mag:.3e}"
                        );
                        let sig = state_thermo_virial_stress_on_point(
                            i,
                            atoms,
                            &pd,
                            &st,
                            &th,
                            &bond_store,
                            &table,
                            &state_cfg,
                            &thermal_cfg,
                            &st_map,
                        );
                        let sig_mag = sig.iter().map(|s| s * s).sum::<f64>().sqrt();
                        let stress_scale = table.materials[0].youngs_mod * eps_th;
                        assert!(
                            sig_mag / stress_scale < 1.0e-11,
                            "directional ({wv_mode:?}, nu={nu}) free expansion virial stress nonzero at {i}: {sig_mag:.3e} Pa (rel {:.3e})",
                            sig_mag / stress_scale
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn directional_surface_correction_additive_split_matches_single_pass_and_is_antisymmetric() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 1.5e-5;

        run_block_fixture(5, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::Linear,
                weighted_volume: WeightedVolumeMode::Discrete,
                surface_correction: SurfaceCorrection::Directional,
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
                    th.temperature[i] = 310.0 + 1.0e4 * p[0] - 4.0e3 * p[1];
                    th.eigenstrain[i] = -2.0e-4 + 1.0e-2 * p[2];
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
            compute_inelastic_dilatation(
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

            let mut f_th_sum = [0.0f64; 3];
            let mut f_th_max = 0.0f64;
            let mut max_diff_vs_none = 0.0f64;
            let none_cfg = StateConfig {
                surface_correction: SurfaceCorrection::None,
                ..state_cfg
            };

            for i in 0..n {
                let d_theta = (st.theta[i] - th.inelastic_theta[i] - theta_mech[i]).abs();
                assert!(
                    d_theta < 1.0e-14,
                    "directional theta split mismatch at {i}: {d_theta:.3e}"
                );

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
                let f_th_none = state_thermal_force_on_point(
                    i,
                    atoms,
                    &pd,
                    &st,
                    &th,
                    &bond_store,
                    &table,
                    &none_cfg,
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
                let f_th_mag =
                    (f_th[0] * f_th[0] + f_th[1] * f_th[1] + f_th[2] * f_th[2]).sqrt();
                f_th_max = f_th_max.max(f_th_mag);

                for a in 0..3 {
                    f_th_sum[a] += f_th[a];
                    max_diff_vs_none = max_diff_vs_none.max((f_th[a] - f_th_none[a]).abs());
                    let err = (f_el[a] + f_th[a] - f_single[a]).abs() / f_scale;
                    assert!(
                        err < 1.0e-12,
                        "directional state force split mismatch at {i}[{a}]: rel={err:.3e}"
                    );
                }
            }

            let sum_mag = (f_th_sum[0] * f_th_sum[0]
                + f_th_sum[1] * f_th_sum[1]
                + f_th_sum[2] * f_th_sum[2])
                .sqrt();
            assert!(
                sum_mag / f_th_max.max(1.0) < 1.0e-13,
                "directional thermal force global sum nonzero (antisymmetry broken): {sum_mag:.3e} / {f_th_max:.3e}"
            );
            assert!(
                max_diff_vs_none > 1.0e-3 * f_th_max,
                "directional thermal force did not differ meaningfully from uncorrected: {max_diff_vs_none:.3e}"
            );
        });
    }
}
