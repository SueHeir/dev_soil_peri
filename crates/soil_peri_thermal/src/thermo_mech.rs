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
//! - **Bond-based (`PeriBondThermoMechPlugin`):**
//!   evaluates both the pairwise force and critical-stretch bond breakage on
//!   mechanical stretch
//!   `s_mech = s - (1 + nu) * s_inel` in plane strain and `s_mech = s - s_inel` otherwise,
//!   in a single allocation-free, i-centric SoA pass (`F_i = V_i * sum_j c_ij * s_mech * y_hat * V_j`),
//!   and inserts `soil_peri_bond::BondForceCoupledOverride` so `soil_peri_bond::bond_based_force`
//!   yields instead of breaking bonds on total geometric stretch `s`. Thus
//!   constrained thermal/eigenstrain shrinkage (`s = 0`, `s_mech = -s_inel > s_0`)
//!   fractures natively while stress-free thermal expansion (`s = s_inel > s_0`,
//!   `s_mech = 0`) stays intact.
//! - **Ordinary state-based (LPS, `PeriThermoMechPlugin`):**
//!   `e_mech = e - e_inel`, `theta_mech = theta - theta_inel` with
//!   `theta_inel,i = (3 / m_i) * sum_j omega(r0) * r0 * e_inel * w_j * V_j`,
//!   and by linearity of the LPS force state in `(e, theta)`:
//!   `F_i^{LPS}(e_mech, theta_mech) = F_i^{LPS}(e, theta) - V_i * sum_j (t_i^{inel} + t_j^{inel}) * y_hat * w_j * V_j`.
//!   `PeriThermoMechPlugin` synchronises `PeriStateAtom::thermal_stretch`
//!   before `peri_state_dilatation` so `soil_peri_state` evaluates critical-stretch
//!   bond breakage on `mechanical_stretch = stretch - thermal_stretch`, and
//!   composes the inelastic force additively with `soil_peri_state::PeriStatePlugin`
//!   on the surviving intact bonds.
//!
//! In plane strain the blocked out-of-plane expansion adds an in-plane stress, so
//! both tiers multiply `s_inel` by `1 + nu` (`nu = 1/4` in the bond-based tier).
//! The factor is 1 in 3-D and in plane stress.
//!
//! Single-pass combined kernels ([`thermo_bond_force_on_point`],
//! [`thermo_bond_force_and_breakage_on_point_in_domain`],
//! [`compute_thermo_state_dilatation`], [`thermo_state_force_on_point`]) and
//! thermoelastic virial stress helpers ([`bond_thermo_virial_stress_on_point`],
//! [`state_thermo_virial_stress_on_point`],
//! [`state_thermo_virial_stress_on_point_in_domain`]) are provided.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{deformed_bond, dilatation_factor, PeriAtom, PeriMaterialTable};
use soil_peri_bond::{BondConfig, BondForceCoupledOverride, PartialVolumeScheme, BOND_BROKEN};
use soil_peri_state::{
    directional_bond_weight, state_virial_stress_on_point_in_domain_with_inelastic,
    state_virial_stress_on_point_with_inelastic, PeriStateAtom, StateConfig, SurfaceCorrection,
    TagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommResource, CommTopology, Domain,
    ParticleSimScheduleSet,
};

use crate::coupling::bond_inelastic_stretch;
use crate::plugin::{
    bond_displacement, pos_f64, PeriThermalAtom, ThermalConfig, ThermalTagIndex, BOND_INTACT,
};

/// Partial-volume scheme recorded for the family, or `None` when unrecorded.
fn family_scheme(table: &PeriMaterialTable) -> PartialVolumeScheme {
    table
        .family
        .map_or(PartialVolumeScheme::None, |f| f.partial_volume)
}

/// Dimension recorded for the family, or the thermal dimension when unrecorded.
fn family_dim(table: &PeriMaterialTable, cfg: &ThermalConfig) -> usize {
    table.family.map_or_else(|| cfg.dim.n(), |f| f.dim)
}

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
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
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
        th.inelastic_theta[i] = dilatation_factor(state_cfg.dim) * acc / m_i;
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
/// `-F_inel` to the elastic LPS force computed by `soil_peri_state`.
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
    let lps_i = table.lps_constants(atoms.atom_type[i] as usize, state_cfg.dim);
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
        let x_j = pos_f64(atoms.pos[j]);
        let raw_d = [x_j[0] - xi[0], x_j[1] - xi[1], x_j[2] - xi[2]];
        let d = deformed_bond(raw_d, pd.ref_pos[i], pd.ref_pos[j], pflags, box_size);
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
        let lps_j = table.lps_constants(atoms.atom_type[j] as usize, state_cfg.dim);
        let theta_inel_j = th.inelastic_theta[j];

        let t_inel_i = lps_i.inelastic
            * (w_i * lps_i.force_state(theta_inel_i, m_i, e_inel, r0, g_dil, g_dev));
        let t_inel_j = lps_j.inelastic
            * (w_j * lps_j.force_state(theta_inel_j, m_j, e_inel, r0, g_dil, g_dev));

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
/// Adding this force to `soil_peri_bond::bond_based_force` replaces total bond
/// stretch `s` with mechanical stretch `s_mech = s - f * s_inel`
/// (`f` from [`PeriMaterialTable::bond_inelastic_factor`]), preserving exact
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
        let x_j = pos_f64(atoms.pos[j]);
        let raw_d = [x_j[0] - xi[0], x_j[1] - xi[1], x_j[2] - xi[2]];
        let d = deformed_bond(raw_d, pd.ref_pos[i], pd.ref_pos[j], pflags, box_size);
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
        let v_j = pd.volume[j];
        let coeff = -(c_eff * (table.bond_inelastic_factor() * s_inel)) * v_i * (table.family_fraction(bond.r0, v_j) * v_j) / y;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }
    f
}

// ── Single-pass combined kernels ──────────────────────────────────────────────

/// Single-pass combined elastic + inelastic bond-based force on local point `i`,
/// using [`PeriMaterialTable::bond_inelastic_factor`] and [`bond_inelastic_stretch`].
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
        let s_mech = s - table.bond_inelastic_factor()
            * bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let vj = pd.volume[j];
        let coeff = c * s_mech * vi * (table.family_fraction(bond.r0, vj) * vj) / ylen;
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

    for (i, theta_i) in theta_mech.iter_mut().enumerate().take(nlocal) {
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
        let inelastic = table
            .lps_constants(atoms.atom_type[i] as usize, state_cfg.dim)
            .inelastic;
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
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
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
            let s_inel = bond_inelastic_stretch(
                alpha,
                dt_i,
                th.temperature[j] - t_ref,
                eig_i,
                th.eigenstrain[j],
            );
            let e_mech = (y - r0) - inelastic * (s_inel * r0);
            acc += w * r0 * e_mech * frac * v_j;
        }
        *theta_i = dilatation_factor(state_cfg.dim) * acc / m_i;
    }
    theta_mech
}

/// Single-pass combined elastic + inelastic LPS force on local point `i`,
/// using [`bond_inelastic_stretch`] and precomputed mechanical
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
    let lps_i = table.lps_constants(atoms.atom_type[i] as usize, state_cfg.dim);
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
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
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
        let e_inel = r0
            * bond_inelastic_stretch(
                alpha,
                dt_i,
                th.temperature[j] - t_ref,
                eig_i,
                th.eigenstrain[j],
            );
        let lps_j = table.lps_constants(atoms.atom_type[j] as usize, state_cfg.dim);
        let e_i = (y - r0) - lps_i.inelastic * e_inel;
        let e_j = (y - r0) - lps_j.inelastic * e_inel;

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let t_i = w_i * lps_i.force_state(theta_mech[i], m_i, e_i, r0, g_dil, g_dev);
        let t_j = w_j * lps_j.force_state(theta_mech[j], m_j, e_j, r0, g_dil, g_dev);

        let coeff = (t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

// ── Virial Cauchy stress helpers ──────────────────────────────────────────────

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the thermo-mechanically coupled bond-based model (including any
/// prescribed isotropic eigenstrain), weighted by the family's recorded partial-volume scheme.
///
/// Evaluates `sigma_ab = 0.5 * sum_j f_{ij,a} * xi_{ij,b} * V_j` where
/// `f_{ij} = c_ij * (s - f * s_inel) * y_hat`, `f` is [`PeriMaterialTable::bond_inelastic_factor`] and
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
    bond_thermo_virial_stress_on_point_with_partial_volume(
        i,
        atoms,
        pd,
        th,
        bond_store,
        table,
        cfg,
        family_scheme(table),
        map,
    )
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the thermo-mechanically coupled bond-based model with configurable
/// [`PartialVolumeScheme`] horizon volume weighting.
///
/// Evaluates `sigma_ab = 0.5 * sum_j f_{ij,a} * xi_{ij,b} * (frac_j * V_j)`
/// over intact bonds, allocation-free using a prebuilt [`ThermalTagIndex`].
#[allow(clippy::too_many_arguments)]
pub fn bond_thermo_virial_stress_on_point_with_partial_volume(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    partial_volume: PartialVolumeScheme,
    map: &ThermalTagIndex,
) -> [f64; 6] {
    if i >= bond_store.bonds.len() {
        return [0.0; 6];
    }
    let delta = table.horizon;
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
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(bond.r0, delta, vj, family_dim(table, cfg))
        };
        if frac <= 0.0 {
            continue;
        }
        let xj = pos_f64(atoms.pos[j]);
        let dx = xj[0] - xi[0];
        let dy = xj[1] - xi[1];
        let dz = xj[2] - xi[2];
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - bond.r0) / bond.r0;
        let s_mech = s - table.bond_inelastic_factor()
            * bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let f_scale = 0.5 * c * s_mech * (frac * vj) / ylen;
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

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the thermo-mechanically coupled ordinary state-based (LPS) model
/// (including any prescribed isotropic eigenstrain), without periodic
/// minimum-image wrapping.
///
/// Delegates to [`soil_peri_state::state_virial_stress_on_point_with_inelastic`]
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

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the thermo-mechanically coupled ordinary state-based (LPS) model,
/// applying minimum-image wrapping along periodic axes of `domain`.
///
/// Delegates to
/// [`soil_peri_state::state_virial_stress_on_point_in_domain_with_inelastic`].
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

/// Update system (`PreForce`, after [`crate::plugin::thermal_ghost_sync`] and
/// before `peri_state_dilatation`): populates `PeriStateAtom::thermal_stretch`
/// from `alpha * (T - T_ref) + eigenstrain` on local and ghost rows so ordinary
/// state-based critical-stretch bond breakage evaluates
/// `mechanical_stretch = stretch - thermal_stretch`.
pub fn sync_state_thermal_stretch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    thermal_cfg: Res<ThermalConfig>,
) {
    let th = registry.expect::<PeriThermalAtom>("sync_state_thermal_stretch");
    let mut st = registry.expect_mut::<PeriStateAtom>("sync_state_thermal_stretch");
    let ntotal = atoms
        .len()
        .min(th.temperature.len())
        .min(th.eigenstrain.len())
        .min(st.thermal_stretch.len());
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    for i in 0..ntotal {
        st.thermal_stretch[i] = alpha * (th.temperature[i] - t_ref) + th.eigenstrain[i];
    }
}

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

/// Single-pass combined elastic + inelastic bond-based force and
/// mechanical-stretch critical-stretch breakage on local point `i`, respecting
/// periodic minimum-image wrapping in `domain` and the family's recorded partial-volume scheme.
///
/// See [`thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume`]
/// for configurable horizon partial-volume weighting.
#[allow(clippy::too_many_arguments)]
pub fn thermo_bond_force_and_breakage_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bonds_i: &mut [BondEntry],
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> ([f64; 3], f64) {
    thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume(
        i,
        atoms,
        pd,
        th,
        bonds_i,
        table,
        cfg,
        family_scheme(table),
        domain,
        map,
    )
}

/// Single-pass combined elastic + inelastic bond-based force and
/// mechanical-stretch critical-stretch breakage on local point `i`, respecting
/// periodic minimum-image wrapping in `domain` and horizon partial-volume
/// weighting via `partial_volume`.
///
/// For each bond of point `i`, evaluates
/// `s_mech = s - f * s_inel`, with `f` from [`PeriMaterialTable::bond_inelastic_factor`].
/// Intact bonds with `s_mech > table.critical_stretch_ij(ti, tj)` are marked
/// [`soil_peri_bond::BOND_BROKEN`] in place; surviving bonds contribute
/// `c_ij * s_mech * V_i * (frac_j * V_j) * y_hat` to the force on point `i`.
/// Returns `(force, damage)`.
///
/// The loop is allocation-free and i-centric (no `f64` atomics; mutates only
/// point `i`'s own bond slice) for future GPU compatibility.
#[allow(clippy::too_many_arguments)]
pub fn thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bonds_i: &mut [BondEntry],
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    partial_volume: PartialVolumeScheme,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> ([f64; 3], f64) {
    let delta = table.horizon;
    let alpha = cfg.thermal_expansion;
    let t_ref = cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
    let vi = pd.volume[i];
    let ti = atoms.atom_type[i] as usize;
    let xi = pos_f64(atoms.pos[i]);
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut f = [0.0f64; 3];
    let mut nbroken = 0.0f64;

    for bond in bonds_i.iter_mut() {
        if bond.bond_type == BOND_BROKEN {
            nbroken += 1.0;
            continue;
        }
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(r0, delta, vj, family_dim(table, cfg))
        };
        if frac <= 0.0 {
            continue;
        }
        let x_j = pos_f64(atoms.pos[j]);
        let raw_d = [x_j[0] - xi[0], x_j[1] - xi[1], x_j[2] - xi[2]];
        let d = deformed_bond(raw_d, pd.ref_pos[i], pd.ref_pos[j], pflags, box_size);
        let ylen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let s_mech = s - table.bond_inelastic_factor()
            * bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );

        let tj = atoms.atom_type[j] as usize;
        if s_mech > table.critical_stretch_ij(ti, tj) {
            bond.bond_type = BOND_BROKEN;
            nbroken += 1.0;
            continue;
        }

        let c = table.micromodulus_ij(ti, tj);
        let coeff = c * s_mech * vi * (frac * vj) / ylen;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }

    let n0 = pd.n0[i];
    let damage = if n0 > 0.0 { nbroken / n0 } else { 0.0 };
    (f, damage)
}

/// Update system (`Force`): single-pass bond-based thermo-mechanical force and
/// mechanical-stretch critical-stretch breakage system.
///
/// Replaces `soil_peri_bond::bond_based_force` when [`PeriBondThermoMechPlugin`] is
/// registered (which inserts [`soil_peri_bond::BondForceCoupledOverride`]). Evaluates
/// `s_mech = s - f * s_inel` (`f` from [`PeriMaterialTable::bond_inelastic_factor`]), breaks
/// bonds in place when `s_mech > s_0`, accumulates pairwise bond forces on
/// `atoms.force` with `[peri_bond] partial_volume` horizon weighting when
/// configured, and updates `PeriAtom::damage`. Allocation-free after steady
/// state and i-centric without `f64` atomics.
pub fn bond_thermal_mechanical_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    bond_cfg: Option<Res<BondConfig>>,
    domain: Res<Domain>,
    mut map: Local<ThermalTagIndex>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("bond_thermal_mechanical_force");
    let mut pd = registry.expect_mut::<PeriAtom>("bond_thermal_mechanical_force");
    let th = registry.expect::<PeriThermalAtom>("bond_thermal_mechanical_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let partial_volume = bond_cfg
        .as_deref()
        .map_or(PartialVolumeScheme::None, |c| c.partial_volume);
    map.rebuild(&atoms);
    for i in 0..nlocal {
        if bond_store.bonds[i].is_empty() {
            continue;
        }
        let (f, damage) = thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume(
            i,
            &atoms,
            &pd,
            &th,
            &mut bond_store.bonds[i],
            &table,
            &thermal_cfg,
            partial_volume,
            &domain,
            &map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
        pd.damage[i] = damage;
    }
}

/// Ordinary state-based thermo-mechanical coupling plugin.
///
/// Couples thermal expansion (`alpha * (T_avg - T_ref)`) and prescribed
/// isotropic eigenstrain (`eigenstrain` / [`crate::plugin::EigenstrainHook`])
/// into the linear peridynamic solid force state of
/// [`soil_peri_state::PeriStatePlugin`].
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
            sync_state_thermal_stretch
                .after("peri_thermal_ghost_sync")
                .before("peri_state_dilatation")
                .label("peri_thermal_sync_state_stretch"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            thermal_inelastic_dilatation
                .after("peri_state_dilatation")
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
/// into the constant-micromodulus bond force and critical-stretch breakage of
/// `soil_peri_bond::BondBasedPlugin`. Inserts [`soil_peri_bond::BondForceCoupledOverride`]
/// so `soil_peri_bond::bond_based_force` yields to [`bond_thermal_mechanical_force`],
/// which evaluates both force and breakage on mechanical stretch
/// `s_mech = s - f * s_inel` (`f` from [`PeriMaterialTable::bond_inelastic_factor`]) in a
/// single allocation-free SoA pass.
pub struct PeriBondThermoMechPlugin;

impl Plugin for PeriBondThermoMechPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_thermal", "pd_bond_forces"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermomech"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(BondForceCoupledOverride);
        app.add_update_system(
            bond_thermal_mechanical_force.label("peri_thermal_bond_mech_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use soil_peri_atom::{PeriMaterial, BOND_BASED_POISSON};
    use soil_peri_state::{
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
            ..Default::default()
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
            .search_radius_for_volume(delta, pd.volume[0], state_cfg.dim);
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
                        .fraction_for_volume(r, delta, pd.volume[j], state_cfg.dim);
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
            for (i, dir_mat) in dir_mats.iter_mut().enumerate() {
                scratch.clear();
                let mut m_disc = 0.0f64;
                for b in &bond_store.bonds[i] {
                    let Some(j) = map.get(b.partner_tag) else {
                        continue;
                    };
                    let frac = state_cfg
                        .partial_volume
                        .fraction_for_volume(b.r0, delta, pd.volume[j], state_cfg.dim);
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
                *dir_mat = directional_moment_matrix(&scratch, state_cfg.influence, delta);
            }
            for (i, &dir_mat) in dir_mats.iter().enumerate() {
                let c = solve_directional_weights(dir_mat, m_max);
                st.surface_directional[i] = c;
                if state_cfg.weighted_volume == WeightedVolumeMode::Discrete {
                    let mut m_eff = 0.0;
                    for row in &dir_mat {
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

    pub(crate) fn free_expansion_produces_zero_net_force_for_bond_and_state_models() {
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
                surface_correction: soil_peri_state::SurfaceCorrection::None,
                ..StateConfig::default()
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

    pub(crate) fn additive_split_matches_single_pass_for_nonuniform_temperature_and_strain() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 1.5e-5;

        run_block_fixture(4, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::Linear,
                weighted_volume: WeightedVolumeMode::Discrete,
                surface_correction: soil_peri_state::SurfaceCorrection::None,
                ..StateConfig::default()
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

    pub(crate) fn state_and_bond_thermal_forces_coincide_at_poisson_quarter() {
        let dx = 0.001;
        let delta = 0.0025;
        let alpha = 1.2e-5;

        run_block_fixture(4, dx, delta, move |atoms, registry| {
            let n = atoms.nlocal() as usize;
            let state_cfg = StateConfig {
                influence: InfluenceFn::InverseLength,
                partial_volume: PartialVolumeScheme::None,
                weighted_volume: WeightedVolumeMode::Analytic,
                surface_correction: soil_peri_state::SurfaceCorrection::None,
                ..StateConfig::default()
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

    pub(crate) fn directional_surface_correction_free_expansion_zero_force_and_stress() {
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
                    ..StateConfig::default()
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

    pub(crate) fn directional_surface_correction_additive_split_matches_single_pass_and_is_antisymmetric() {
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
                ..StateConfig::default()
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

    /// Captures per-point force, damage, and broken-bond counts after one
    /// `Force` pass through either pure `BondBasedPlugin` or coupled
    /// `BondBasedPlugin + PeriThermalPlugin + PeriBondThermoMechPlugin`.
    struct BondForceSnapshot {
        forces: Vec<[f64; 3]>,
        damage: Vec<f64>,
        broken_bonds: usize,
        total_bonds: usize,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bond_plugin_snapshot(
        with_thermal: bool,
        critical_stretch: f64,
        alpha: f64,
        t_init: f64,
        t_ref: f64,
        eigenstrain_val: f64,
        deform: impl Fn([f64; 3]) -> [f64; 3] + Send + Sync + 'static,
    ) -> BondForceSnapshot {
        use std::sync::{Arc, Mutex};

        let toml_str = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.015
y_low = -0.005
y_high = 0.015
z_low = -0.005
z_high = 0.015
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.004
every = 1
sort_every = 0

[run]
steps = 1
dt = 1.0e-8

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 10.0e9
poisson_ratio = 0.25
density = 1000.0
critical_stretch = {critical_stretch}

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = {t_init}
reference_temperature = {t_ref}
thermal_expansion = {alpha}
update_temperature = false
"#
        );

        let snap = Arc::new(Mutex::new(None::<BondForceSnapshot>));
        let snap_sink = Arc::clone(&snap);

        let mut app = App::new();
        app.add_resource(Config::from_str(&toml_str));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(soil_peri_bond::BondBasedPlugin);
        if with_thermal {
            app.add_plugins(crate::PeriThermalPlugin)
                .add_plugins(PeriBondThermoMechPlugin);
            if eigenstrain_val != 0.0 {
                app.add_resource(crate::EigenstrainHook::new(move |_i, _x, _t| {
                    eigenstrain_val
                }));
            }
        }

        // Apply prescribed deformation and clear forces before the Force pass.
        app.add_update_system(
            move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("deform");
                let nlocal = atoms.nlocal() as usize;
                for i in 0..nlocal {
                    let p = deform(pd.ref_pos[i]);
                    atoms.pos[i] = [
                        p[0] as soil_core::Real,
                        p[1] as soil_core::Real,
                        p[2] as soil_core::Real,
                    ];
                    atoms.force[i] = [0.0; 3];
                }
            },
            ParticleSimScheduleSet::PreForce,
        );

        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("snapshot");
                let bonds = registry.expect::<BondStore>("snapshot");
                let nlocal = atoms.nlocal() as usize;
                let mut forces = Vec::with_capacity(nlocal);
                let mut damage = Vec::with_capacity(nlocal);
                let mut broken_bonds = 0usize;
                let mut total_bonds = 0usize;
                for i in 0..nlocal {
                    forces.push(pos_f64(atoms.force[i]));
                    damage.push(pd.damage[i]);
                    total_bonds += bonds.bonds[i].len();
                    broken_bonds += bonds.bonds[i]
                        .iter()
                        .filter(|b| b.bond_type == BOND_BROKEN)
                        .count();
                }
                *snap_sink.lock().unwrap() = Some(BondForceSnapshot {
                    forces,
                    damage,
                    broken_bonds,
                    total_bonds,
                });
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let out = snap
            .lock()
            .unwrap()
            .take()
            .expect("snapshot system must execute");
        out
    }

    pub(crate) fn zero_eigenstrain_matches_pure_bond_based_force_and_breakage() {
        // Uniaxial stretch eps_xx = 0.015 with critical_stretch = 0.01 breaks
        // x-oriented bonds while leaving y/z-oriented bonds intact.
        let s0 = 0.01;
        let eps_xx = 0.015;
        let deform = move |x: [f64; 3]| [x[0] * (1.0 + eps_xx), x[1], x[2]];

        let pure = run_bond_plugin_snapshot(false, s0, 1.0e-5, 300.0, 300.0, 0.0, deform);
        let coupled = run_bond_plugin_snapshot(true, s0, 1.0e-5, 300.0, 300.0, 0.0, deform);

        assert!(pure.total_bonds > 0);
        assert!(
            pure.broken_bonds > 0 && pure.broken_bonds < pure.total_bonds,
            "expected partial breakage in reference case, got {}/{}",
            pure.broken_bonds,
            pure.total_bonds
        );
        assert_eq!(coupled.total_bonds, pure.total_bonds);
        assert_eq!(coupled.broken_bonds, pure.broken_bonds);

        for i in 0..pure.forces.len() {
            assert!(
                (coupled.damage[i] - pure.damage[i]).abs() < 1.0e-15,
                "damage mismatch at point {i}: coupled={} pure={}",
                coupled.damage[i],
                pure.damage[i]
            );
            let scale = (pure.forces[i][0].powi(2)
                + pure.forces[i][1].powi(2)
                + pure.forces[i][2].powi(2))
            .sqrt()
            .max(1.0);
            for a in 0..3 {
                let err = (coupled.forces[i][a] - pure.forces[i][a]).abs() / scale;
                assert!(
                    err < 1.0e-14,
                    "force mismatch at point {i}[{a}]: rel={err:.3e}"
                );
            }
        }
    }

    pub(crate) fn constrained_negative_eigenstrain_fractures_natively_through_plugin() {
        // Fully constrained body (u = 0, so total geometric stretch s = 0).
        // Critical stretch s0 = 0.01:
        // - Below threshold (eig = -0.008 -> s_mech = +0.008 <= s0): stays intact with tensile force.
        // - Above threshold (eig = -0.012 -> s_mech = +0.012 > s0): fractures natively via plugin.
        let s0 = 0.01;
        let constrained = |x: [f64; 3]| x;

        let below = run_bond_plugin_snapshot(true, s0, 0.0, 300.0, 300.0, -0.008, constrained);
        assert!(below.total_bonds > 0);
        assert_eq!(below.broken_bonds, 0, "bonds must stay intact when s_mech <= s0");
        assert!(below.damage.iter().all(|&d| d == 0.0));
        let max_force_below = below
            .forces
            .iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .fold(0.0f64, f64::max);
        assert!(
            max_force_below > 0.0,
            "constrained shrinkage below s0 must generate nonzero restoring force"
        );

        let above = run_bond_plugin_snapshot(true, s0, 0.0, 300.0, 300.0, -0.012, constrained);
        assert_eq!(
            above.broken_bonds, above.total_bonds,
            "constrained shrinkage with s_mech > s0 must fracture all bonds natively"
        );
        assert!(above.damage.iter().all(|&d| (d - 1.0).abs() < 1.0e-15));
        for (i, f) in above.forces.iter().enumerate() {
            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            assert_eq!(
                mag, 0.0,
                "fully fractured point {i} must carry zero bond force, got {mag:.3e}"
            );
        }

        // Constrained thermal cooling (alpha * dT = -0.012 < -s0) also fractures natively.
        let cooled = run_bond_plugin_snapshot(true, s0, 1.0e-4, 180.0, 300.0, 0.0, constrained);
        assert_eq!(
            cooled.broken_bonds, cooled.total_bonds,
            "constrained cooling with -alpha*dT > s0 must fracture natively"
        );
        assert!(cooled.damage.iter().all(|&d| (d - 1.0).abs() < 1.0e-15));
    }

    pub(crate) fn free_expansion_exceeding_critical_stretch_does_not_fracture() {
        // Free expansion with s = s_inel = 0.01 > critical_stretch = 0.005:
        // geometric stretch exceeds s0 on every bond, but mechanical stretch is
        // s_mech = s - s_inel = 0.0, so no bonds may break and net force must vanish.
        let s0 = 0.005;
        let eps_free = 0.01;
        let expand = move |x: [f64; 3]| [
            x[0] * (1.0 + eps_free),
            x[1] * (1.0 + eps_free),
            x[2] * (1.0 + eps_free),
        ];

        // Case A: free thermal expansion (alpha * dT = 1e-4 * 100 = 0.01 > s0).
        let thermal = run_bond_plugin_snapshot(true, s0, 1.0e-4, 400.0, 300.0, 0.0, expand);
        assert!(thermal.total_bonds > 0);
        assert_eq!(
            thermal.broken_bonds, 0,
            "stress-free thermal expansion must not break bonds even when s > s0"
        );
        assert!(thermal.damage.iter().all(|&d| d == 0.0));
        for (i, f) in thermal.forces.iter().enumerate() {
            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            assert!(
                mag < 1.0e-10,
                "stress-free thermal expansion must have zero net force at {i}, got {mag:.3e}"
            );
        }

        // Case B: free positive eigenstrain (eig = +0.01 > s0).
        let swelling = run_bond_plugin_snapshot(true, s0, 0.0, 300.0, 300.0, eps_free, expand);
        assert_eq!(
            swelling.broken_bonds, 0,
            "stress-free positive eigenstrain must not break bonds even when s > s0"
        );
        assert!(swelling.damage.iter().all(|&d| d == 0.0));
        for (i, f) in swelling.forces.iter().enumerate() {
            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            assert!(
                mag < 1.0e-10,
                "stress-free eigenstrain expansion must have zero net force at {i}, got {mag:.3e}"
            );
        }
    }

    pub(crate) fn bond_thermomech_partial_volume_linear_m_ratio_convergence() {
        use std::sync::{Arc, Mutex};
        use soil_peri_atom::PeriLatticePlugin;
        use soil_peri_bond::BondBasedPlugin;
        use soil_core::{
            CommunicationPlugin, Config, DomainPlugin, NeighborPlugin, RunPlugin,
        };

        // Constrained heated 3-D periodic lattice (u = 0, dT = +100 K, alpha = 1e-5):
        // s = 0, s_mech = -alpha * dT = -1e-3, continuum virial stress = -3 * K_bb * alpha * dT.
        let youngs = 3.0e9;
        let k_bb = 2.0 * youngs / 3.0;
        let alpha = 1.0e-5;
        let dt_temp = 100.0;
        let target_stress = -3.0 * k_bb * alpha * dt_temp;

        let eval_case = |m_ratio: f64, pv: &str| -> (usize, f64, f64) {
            let delta = 0.012;
            let dx = delta / m_ratio;
            let n_side = ((2.0 * m_ratio).ceil() as usize + 4).max(10);
            let l = n_side as f64 * dx;
            let pad = delta + dx;
            let bin_size = (delta + dx).max(0.005);

            let toml_str = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {lo}
x_high = {hi}
y_low = {lo}
y_high = {hi}
z_low = {lo}
z_high = {hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = {youngs}
density = 1200.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[peri_bond]
partial_volume = "{pv}"

[peri_thermal]
dim = "three"
conductivity = 1.0
heat_capacity = 1.0e6
initial_temperature = 400.0
reference_temperature = 300.0
thermal_expansion = {alpha}
surface_correction = false

[run]
steps = 1
dt = 1.0e-7
"#,
                lo = -pad,
                hi = l + pad,
            );

            let out = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));
            let sink = Arc::clone(&out);

            let mut app = App::new();
            app.add_resource(Config::from_str(&toml_str));
            app.add_plugins(CommunicationPlugin)
                .add_plugins(DomainPlugin)
                .add_plugins(NeighborPlugin)
                .add_plugins(RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(BondBasedPlugin)
                .add_plugins(crate::PeriThermalPlugin)
                .add_plugins(PeriBondThermoMechPlugin);

            app.add_update_system(
                |mut atoms: ResMut<Atom>| {
                    for i in 0..atoms.nlocal() as usize {
                        atoms.force[i] = [0.0; 3];
                    }
                },
                ParticleSimScheduleSet::PreForce,
            );

            app.add_update_system(
                move |atoms: Res<Atom>,
                      registry: Res<AtomDataRegistry>,
                      table: Res<PeriMaterialTable>,
                      thermal_cfg: Res<ThermalConfig>,
                      bond_cfg: Res<BondConfig>| {
                    let pd = registry.expect::<PeriAtom>("check");
                    let th = registry.expect::<PeriThermalAtom>("check");
                    let bonds = registry.expect::<BondStore>("check");
                    let map = ThermalTagIndex::build(&atoms);

                    let c = 0.5 * l;
                    let mut best_i = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (i, &p) in pd.ref_pos[..atoms.nlocal() as usize].iter().enumerate() {
                        let d2 = (p[0] - c).powi(2) + (p[1] - c).powi(2) + (p[2] - c).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_i = i;
                        }
                    }

                    let sig = bond_thermo_virial_stress_on_point_with_partial_volume(
                        best_i,
                        &atoms,
                        &pd,
                        &th,
                        &bonds,
                        &table,
                        &thermal_cfg,
                        bond_cfg.partial_volume,
                        &map,
                    );
                    let rel_err = ((sig[0] - target_stress) / target_stress).abs();
                    let f = atoms.force[best_i];
                    let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    *sink.lock().unwrap() = (bonds.bonds[best_i].len(), rel_err, fmag);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let res = *out.lock().unwrap();
            res
        };

        let m_values = [2.05, 2.55, 3.05, 4.05];
        let mut none_errs = Vec::new();
        let mut lin_errs = Vec::new();
        for &m in &m_values {
            let (n_none, err_none, f_none) = eval_case(m, "none");
            let (n_lin, err_lin, f_lin) = eval_case(m, "linear");
            assert!(n_lin > n_none, "m={m}: linear family ({n_lin}) must exceed bare ({n_none})");
            assert!(f_none < 1.0e-8 && f_lin < 1.0e-8);
            none_errs.push(err_none);
            lin_errs.push(err_lin);
        }

        let max_none = none_errs.iter().copied().fold(0.0f64, f64::max);
        let max_lin = lin_errs.iter().copied().fold(0.0f64, f64::max);
        assert!(
            *lin_errs.last().unwrap() < 0.035,
            "Linear partial volume thermo virial stress at m=4.05 must be within 3.5%; errs={lin_errs:?}"
        );
        assert!(
            lin_errs[3] < lin_errs[1] && lin_errs[1] < lin_errs[0],
            "Linear partial volume thermo error must decrease with m; errs={lin_errs:?}"
        );
        assert!(
            max_lin < max_none,
            "Linear partial volume max error ({max_lin:.4}) must beat bare none ({max_none:.4})"
        );
    }

    pub(crate) fn bond_thermomech_interface_critical_stretch_override_with_partial_volume() {
        use std::sync::{Arc, Mutex};
        use soil_peri_bond::BondBasedPlugin;
        use soil_core::{
            CommunicationPlugin, Config, DomainPlugin, NeighborPlugin, RunPlugin,
        };

        // 4 points along x: [0, 1] are mat_a (s0 = 0.01), [2, 3] are mat_b (s0 = 0.01).
        // Constrained negative eigenstrain eig = -0.02 (u = 0) => s_mech = +0.02 > bulk s0.
        // With interface critical_stretch = inf, bulk bonds break while A-B interface stays intact.
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.01
z_low = -0.01
z_high = 0.01
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.004
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0012

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e9
density = 1000.0
critical_stretch = 0.01

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 2.0e9
density = 1500.0
critical_stretch = 0.01

[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = inf

[peri_bond]
partial_volume = "linear"

[peri_thermal]
dim = "three"
conductivity = 1.0
heat_capacity = 1.0e6
initial_temperature = 300.0
reference_temperature = 300.0
thermal_expansion = 0.0
eigenstrain = -0.02
surface_correction = false

[run]
steps = 1
dt = 1.0e-7
"#;

        let out = Arc::new(Mutex::new((0usize, 0usize, 0.0f64)));
        let sink = Arc::clone(&out);

        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(BondBasedPlugin)
            .add_plugins(crate::PeriThermalPlugin)
            .add_plugins(PeriBondThermoMechPlugin);

        app.add_setup_system(
            |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                // Spacing dx = 0.001, volume = 1e-9 => cell_spacing = 0.001.
                // horizon = 0.0012 => delta - 0.5*dx = 0.0007 < r0 = 0.001 < delta + 0.5*dx = 0.0017.
                // So frac = (0.0012 + 0.0005 - 0.001) / 0.001 = 0.7 exactly!
                let pts = [
                    (1u32, [0.0, 0.0, 0.0], 0u32),
                    (2u32, [0.001, 0.0, 0.0], 0u32),
                    (3u32, [0.002, 0.0, 0.0], 1u32),
                    (4u32, [0.003, 0.0, 0.0], 1u32),
                ];
                for (tag, pos, mat_id) in pts {
                    let next_natoms = atoms.natoms() + 1;
                    soil_core::ParticleStore::new(&mut atoms, &registry)
                        .push_default_local(next_natoms)
                        .expect("insert point");
                    let i = atoms.len() - 1;
                    atoms.tag[i] = tag;
                    atoms.pos[i] = pos;
                    atoms.mass[i] = 1.0;
                    atoms.inv_mass[i] = 1.0;
                    atoms.atom_type[i] = mat_id;
                    atoms.cutoff_radius[i] = 0.0012;
                    let mut pd = registry.expect_mut::<PeriAtom>("setup");
                    pd.ref_pos[i] = pos;
                    pd.volume[i] = 1.0e-9;
                    pd.n0[i] = 0.0;
                    pd.damage[i] = 0.0;
                    drop(pd);
                    let mut th = registry.expect_mut::<PeriThermalAtom>("setup");
                    th.temperature[i] = 300.0;
                    th.eigenstrain[i] = -0.02;
                }
            },
            soil_core::ScheduleSetupSet::Setup,
        );

        app.add_update_system(
            |mut atoms: ResMut<Atom>| {
                for i in 0..atoms.nlocal() as usize {
                    atoms.force[i] = [0.0; 3];
                }
            },
            ParticleSimScheduleSet::PreForce,
        );

        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, table: Res<PeriMaterialTable>| {
                let bonds = registry.expect::<BondStore>("check");
                let map = ThermalTagIndex::build(&atoms);
                let mut bulk_broken = 0usize;
                let mut iface_broken = 0usize;
                for i in 0..atoms.nlocal() as usize {
                    let ti = atoms.atom_type[i];
                    for b in &bonds.bonds[i] {
                        let j = map.get(b.partner_tag).expect("partner present");
                        let tj = atoms.atom_type[j];
                        if b.bond_type == BOND_BROKEN {
                            if ti == tj {
                                bulk_broken += 1;
                            } else {
                                iface_broken += 1;
                            }
                        }
                    }
                }
                // Expected force on point 1 from the surviving A-B interface bond (point 1 -> point 2):
                // F = c_ab * s_mech * V_i * (frac * V_j) with frac = 0.7, s_mech = +0.02.
                let c_ab = table.micromodulus_ij(0, 1);
                let expected_f1x = c_ab * 0.02 * 1.0e-9 * (0.7 * 1.0e-9);
                let rel_err = ((atoms.force[1][0] - expected_f1x) / expected_f1x).abs();
                *sink.lock().unwrap() = (bulk_broken, iface_broken, rel_err);
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let (bulk_b, iface_b, rel_err) = *out.lock().unwrap();
        assert_eq!(bulk_b, 4, "bulk bonds must break under constrained shrinkage");
        assert_eq!(iface_b, 0, "unbreakable A-B interface bonds must stay intact");
        assert!(
            rel_err < 1.0e-12,
            "partial_volume=linear force on surviving interface bond must match analytic 0.7 weight, rel_err={rel_err:.3e}"
        );
    }

    pub(crate) fn bond_thermomech_partial_volume_linear_is_dim_aware_in_1d() {
        use std::sync::{Arc, Mutex};

        // 1-D lattice with dx = 1e-3 (V = dx = 1e-3, NOT dx^3 = 1e-9), delta = 2.2*dx.
        // Under old cell_spacing(V) = V.cbrt() = 0.1, search radius would be 0.0522
        // and every point in the 7-point line would bond to every other point.
        // With dim-aware cell_spacing_for_dim(V, 1) = dx = 1e-3, centre point ix=3
        // bonds only to +/-dx (frac=1.0) and +/-2dx (frac=0.7), giving exactly 4 bonds.
        let dx = 1.0e-3;
        let delta = 2.2 * dx;
        let alpha = 1.0e-5;
        let dt_temp = 100.0; // uniform heating dT = 100 K -> constrained s_mech = -alpha * dT = -1e-3.

        let toml_str = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.01
z_low = -0.01
z_high = 0.01
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.5
bin_size = 0.004
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 3.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.007, {dx}, {dx}]
spacing = {dx}
dim = 1

[peri_bond]
partial_volume = "linear"
dim = 1

[peri_thermal]
dim = 1
conductivity = 1.0
heat_capacity = 1.0e6
initial_temperature = 400.0
reference_temperature = 300.0
thermal_expansion = {alpha}
update_temperature = false

[run]
steps = 1
dt = 1.0e-9
"#
        );

        let mut app = App::new();
        app.add_resource(soil_core::Config::from_str(&toml_str));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::GroupPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(soil_core::BondPlugin);
        soil_core::Config::load::<BondConfig>(&mut app, "peri_bond");
        app.add_update_system(
            soil_peri_bond::build_families.label("peri_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_plugins(crate::plugin::PeriThermalPlugin);
        app.add_update_system(bond_thermal_mechanical_force, ParticleSimScheduleSet::Force);

        let out = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));
        let sink = Arc::clone(&out);
        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  table: Res<PeriMaterialTable>,
                  th_cfg: Res<ThermalConfig>,
                  bond_cfg: Res<BondConfig>| {
                let pd = registry.expect::<PeriAtom>("check");
                let th = registry.expect::<PeriThermalAtom>("check");
                let bonds = registry.expect::<BondStore>("check");
                let map = ThermalTagIndex::build(&atoms);
                let nlocal = atoms.nlocal() as usize;

                // Centre point at x = 3.5 * dx.
                let mut best_i = 0usize;
                let mut best_d = f64::INFINITY;
                for (i, rp) in pd.ref_pos[..nlocal].iter().enumerate() {
                    let d = (rp[0] - 3.5 * dx).abs();
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                let sig = bond_thermo_virial_stress_on_point_with_partial_volume(
                    best_i,
                    &atoms,
                    &pd,
                    &th,
                    &bonds,
                    &table,
                    &th_cfg,
                    bond_cfg.partial_volume,
                    &map,
                );
                let f = atoms.force[best_i];
                let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                *sink.lock().unwrap() = (bonds.bonds[best_i].len(), sig[0], fmag);
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let (nbonds, s_xx, fmag) = *out.lock().unwrap();
        assert_eq!(nbonds, 4, "1-D thermal family must have exactly 4 bonds");
        let c = 18.0 * (2.0 * 3.0e9 / 3.0) / (std::f64::consts::PI * delta.powi(4));
        let s_mech: f64 = -alpha * dt_temp;
        let f_scale = c * s_mech.abs() * dx * dx;
        assert!(
            fmag <= 1.0e-12 * f_scale,
            "symmetric 1-D interior force must vanish, got {fmag:.3e} vs scale {f_scale:.3e}"
        );
        let expected_sxx = c * s_mech * dx * (1.0 * dx + 0.7 * (2.0 * dx));
        let rel_err = (s_xx - expected_sxx).abs() / expected_sxx.abs();
        assert!(
            rel_err < 1.0e-12,
            "1-D thermo-bond virial stress mismatch: got {s_xx}, expected {expected_sxx}, rel_err={rel_err:.3e}"
        );
    }

    pub(crate) fn state_thermomech_plugin_syncs_thermal_stretch_for_fracture() {
        use std::sync::{Arc, Mutex};

        let run_state_case = |critical_stretch: f64,
                              alpha: f64,
                              t_init: f64,
                              t_ref: f64,
                              eigenstrain_val: f64,
                              eps_geom: f64|
         -> (usize, usize, f64) {
            let toml_str = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.015
y_low = -0.005
y_high = 0.015
z_low = -0.005
z_high = 0.015
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.004
every = 1
sort_every = 0

[run]
steps = 1
dt = 1.0e-8

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 10.0e9
poisson_ratio = 0.30
density = 1000.0
critical_stretch = {critical_stretch}

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.004, 0.004]
spacing = 0.001

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = {t_init}
reference_temperature = {t_ref}
thermal_expansion = {alpha}
update_temperature = false
"#
            );

            let out = Arc::new(Mutex::new(None::<(usize, usize, f64)>));
            let out_sink = Arc::clone(&out);

            let mut app = App::new();
            app.add_resource(Config::from_str(&toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(soil_peri_atom::PeriLatticePlugin)
                .add_plugins(soil_peri_state::PeriStatePlugin)
                .add_plugins(crate::PeriThermalPlugin)
                .add_plugins(PeriThermoMechPlugin);
            if eigenstrain_val != 0.0 {
                app.add_resource(crate::EigenstrainHook::new(move |_i, _x, _t| {
                    eigenstrain_val
                }));
            }

            app.add_update_system(
                (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("deform");
                    let nlocal = atoms.nlocal() as usize;
                    for i in 0..nlocal {
                        let p = pd.ref_pos[i];
                        atoms.pos[i] = [
                            (p[0] * (1.0 + eps_geom)) as soil_core::Real,
                            (p[1] * (1.0 + eps_geom)) as soil_core::Real,
                            (p[2] * (1.0 + eps_geom)) as soil_core::Real,
                        ];
                    }
                })
                .before("peri_state_dilatation"),
                ParticleSimScheduleSet::PreForce,
            );

            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("snapshot");
                    let bonds = registry.expect::<BondStore>("snapshot");
                    let nlocal = atoms.nlocal() as usize;
                    let mut total = 0usize;
                    let mut broken = 0usize;
                    let mut max_d = 0.0f64;
                    for i in 0..nlocal {
                        max_d = max_d.max(pd.damage[i]);
                        total += bonds.bonds[i].len();
                        broken += bonds.bonds[i]
                            .iter()
                            .filter(|b| b.bond_type == soil_peri_state::BOND_BROKEN)
                            .count();
                    }
                    *out_sink.lock().unwrap() = Some((broken, total, max_d));
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let res = out.lock().unwrap().take().expect("snapshot must execute");
            res
        };

        let s0 = 0.005;
        // Free thermal expansion (+0.01 > s0): mechanical_stretch = 0 -> no breakage.
        let (broken, total, max_d) = run_state_case(s0, 1.0e-4, 400.0, 300.0, 0.0, 0.01);
        assert!(total > 0);
        assert_eq!(broken, 0, "free thermal expansion must not break LPS bonds");
        assert_eq!(max_d, 0.0);

        // Sub-critical constrained eigenstrain (-0.004): s_mech = +0.004 < s0 -> intact.
        let (broken, _, max_d) = run_state_case(s0, 0.0, 300.0, 300.0, -0.004, 0.0);
        assert_eq!(broken, 0, "sub-critical constrained shrinkage must stay intact");
        assert_eq!(max_d, 0.0);

        // Super-critical constrained cooling (-0.012): s_mech = +0.012 > s0 -> fractures all bonds.
        let (broken, total, max_d) = run_state_case(s0, 1.0e-4, 180.0, 300.0, 0.0, 0.0);
        assert_eq!(
            broken, total,
            "super-critical constrained cooling must break LPS bonds via sync_state_thermal_stretch"
        );
        assert!((max_d - 1.0).abs() < 1e-15);
    }
}
