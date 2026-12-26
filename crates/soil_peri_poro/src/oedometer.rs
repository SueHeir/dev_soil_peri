//! 1-D oedometric kinematics, hydraulic boundary conditions, and QuickMin
//! quasi-static mechanical equilibration helpers for non-periodic lateral-collar
//! columns ([`ColumnSlices`]).
//!
//! All per-iteration buffers live in [`OedometerQuickMinWorkspace`] so repeated
//! equilibration calls inside a fixed-stress outer loop perform zero heap
//! allocations.

#![allow(clippy::unnecessary_cast)]

use soil_peri_atom::{dilatation_factor, PeriAtom, PeriMaterialTable};
use soil_peri_state::{
    state_force_on_point, PeriStateAtom, StateConfig, TagIndex, BOND_INTACT,
};
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, BondStore, Real};

use crate::plugin::{poro_force_on_point, PeriPoroAtom, PoroConfig};
use crate::slices::ColumnSlices;

/// Drainage boundary condition for a 1-D oedometer column spanning `[0, H]`.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum OedometerDrainage {
    /// Top drained (`coord = 0`), rigid impermeable base (`coord = H`), `H_d = H`.
    #[default]
    Single,
    /// Both top (`coord = 0`) and base (`coord = H`) drained, rigid midplane, `H_d = H / 2`.
    Double,
}

/// Configuration for [`equilibrate_oedometer_quickmin`].
#[derive(Clone, Copy, Debug)]
pub struct OedometerEquilibrationConfig {
    /// Applied compressive vertical surcharge `q` \[Pa\] (positive along `+axis`).
    pub load: f64,
    /// Lattice spacing `dx` \[m\].
    pub dx: f64,
    /// Longitudinal P-wave speed `c_p = sqrt(M / rho)` [m/s].
    pub c_p: f64,
    /// Single- or double-drained boundary condition.
    pub drainage: OedometerDrainage,
    /// Relative mechanical equilibrium tolerance `max |F| / F_top`.
    pub tol: f64,
    /// Maximum QuickMin iterations per equilibration call.
    pub max_iters: usize,
}

/// Pre-allocated scratch buffers for allocation-free 1-D oedometer QuickMin
/// equilibration ([`equilibrate_oedometer_quickmin`]).
#[derive(Clone, Debug, Default)]
pub struct OedometerQuickMinWorkspace {
    pub is_free: Vec<bool>,
    pub v_ax: Vec<f64>,
    pub f_ax: Vec<f64>,
}

impl OedometerQuickMinWorkspace {
    /// Allocates buffers for `n_slices` planes.
    pub fn new(n_slices: usize) -> Self {
        Self {
            is_free: vec![false; n_slices],
            v_ax: vec![0.0; n_slices],
            f_ax: vec![0.0; n_slices],
        }
    }

    /// Ensures buffers have length `n_slices`, resizing only if needed.
    #[inline]
    pub fn ensure_len(&mut self, n_slices: usize) {
        if self.is_free.len() != n_slices {
            self.is_free.resize(n_slices, false);
            self.v_ax.resize(n_slices, 0.0);
            self.f_ax.resize(n_slices, 0.0);
        }
    }
}

/// Enforces uniaxial 1-D oedometer kinematics along `cols.axis`:
/// - zeroes transverse displacements and velocities on every plane,
/// - clamps the rigid base plane (`Single`) or midplane (`Double`),
/// - projects each free plane's centerline axial displacement and velocity
///   across all atoms in that plane,
/// - applies odd-reflection mirroring to the base collar in `Single` drainage.
pub fn enforce_oedometer_kinematics(
    atoms: &mut Atom,
    pd: &PeriAtom,
    cols: &ColumnSlices,
    drainage: OedometerDrainage,
) {
    let axis = cols.axis;
    let t0 = (axis + 1) % 3;
    let t1 = (axis + 2) % 3;
    let iz_top = cols.top_surface_slice;
    let iz_base = cols.base_surface_slice;
    let n_slices = cols.n_slices();

    match drainage {
        OedometerDrainage::Single => {
            for &i in cols.slice_atoms(iz_base) {
                atoms.image[i] = [0; 3];
                atoms.pos[i] = [
                    pd.ref_pos[i][0] as Real,
                    pd.ref_pos[i][1] as Real,
                    pd.ref_pos[i][2] as Real,
                ];
                atoms.vel[i] = [0.0; 3];
            }
            for s in 0..iz_base {
                let c = cols.representative(s);
                let u_ax = atoms.pos[c][axis] - pd.ref_pos[c][axis];
                let v_ax = atoms.vel[c][axis];
                for &i in cols.slice_atoms(s) {
                    atoms.image[i] = [0; 3];
                    atoms.pos[i][t0] = pd.ref_pos[i][t0] as Real;
                    atoms.pos[i][t1] = pd.ref_pos[i][t1] as Real;
                    atoms.pos[i][axis] = (pd.ref_pos[i][axis] + u_ax) as Real;
                    atoms.vel[i][t0] = 0.0;
                    atoms.vel[i][t1] = 0.0;
                    atoms.vel[i][axis] = v_ax;
                }
            }
            for k in 1..(n_slices - iz_base) {
                let iz_collar = iz_base + k;
                let iz_mirror = iz_base.saturating_sub(k);
                let c_mir = cols.representative(iz_mirror);
                let u_mir = atoms.pos[c_mir][axis] - pd.ref_pos[c_mir][axis];
                let v_mir = atoms.vel[c_mir][axis];
                for &i in cols.slice_atoms(iz_collar) {
                    atoms.image[i] = [0; 3];
                    atoms.pos[i][t0] = pd.ref_pos[i][t0] as Real;
                    atoms.pos[i][t1] = pd.ref_pos[i][t1] as Real;
                    atoms.pos[i][axis] = (pd.ref_pos[i][axis] - u_mir) as Real;
                    atoms.vel[i][t0] = 0.0;
                    atoms.vel[i][t1] = 0.0;
                    atoms.vel[i][axis] = -v_mir;
                }
            }
        }
        OedometerDrainage::Double => {
            let iz_mid = (iz_top + iz_base) / 2;
            for s in 0..n_slices {
                if s == iz_mid {
                    for &i in cols.slice_atoms(s) {
                        atoms.image[i] = [0; 3];
                        atoms.pos[i] = [
                            pd.ref_pos[i][0] as Real,
                            pd.ref_pos[i][1] as Real,
                            pd.ref_pos[i][2] as Real,
                        ];
                        atoms.vel[i] = [0.0; 3];
                    }
                } else {
                    let c = cols.representative(s);
                    let u_ax = atoms.pos[c][axis] - pd.ref_pos[c][axis];
                    let v_ax = atoms.vel[c][axis];
                    for &i in cols.slice_atoms(s) {
                        atoms.image[i] = [0; 3];
                        atoms.pos[i][t0] = pd.ref_pos[i][t0] as Real;
                        atoms.pos[i][t1] = pd.ref_pos[i][t1] as Real;
                        atoms.pos[i][axis] = (pd.ref_pos[i][axis] + u_ax) as Real;
                        atoms.vel[i][t0] = 0.0;
                        atoms.vel[i][t1] = 0.0;
                        atoms.vel[i][axis] = v_ax;
                    }
                }
            }
        }
    }
}

/// Enforces 1-D oedometer hydraulic boundary conditions on `PeriPoroAtom`:
/// - `p = 0` on the drained top collar (`0..=top_surface_slice`),
/// - projects each free plane's centerline pressure across all atoms in that plane,
/// - `p = 0` on the base collar (`Double`) or even-reflection mirroring (`Single`).
pub fn enforce_oedometer_hydraulic_bcs(
    poro: &mut PeriPoroAtom,
    cols: &ColumnSlices,
    drainage: OedometerDrainage,
) {
    let iz_top = cols.top_surface_slice;
    let iz_base = cols.base_surface_slice;
    let n_slices = cols.n_slices();

    for s in 0..=iz_top {
        for &i in cols.slice_atoms(s) {
            poro.pore_pressure[i] = 0.0;
        }
    }
    let last_free = match drainage {
        OedometerDrainage::Single => iz_base,
        OedometerDrainage::Double => iz_base - 1,
    };
    for s in (iz_top + 1)..=last_free {
        let p_c = poro.pore_pressure[cols.representative(s)];
        for &i in cols.slice_atoms(s) {
            poro.pore_pressure[i] = p_c;
        }
    }
    match drainage {
        OedometerDrainage::Double => {
            for s in iz_base..n_slices {
                for &i in cols.slice_atoms(s) {
                    poro.pore_pressure[i] = 0.0;
                }
            }
        }
        OedometerDrainage::Single => {
            for k in 1..(n_slices - iz_base) {
                let iz_collar = iz_base + k;
                let iz_mirror = iz_base.saturating_sub(k);
                let p_mir = poro.pore_pressure[cols.representative(iz_mirror)];
                for &i in cols.slice_atoms(iz_collar) {
                    poro.pore_pressure[i] = p_mir;
                }
            }
        }
    }
}

/// Projects each plane's centerline dilatation `theta` across the plane and
/// mirrors the base collar in `Single` drainage.
pub fn sync_oedometer_theta(
    st: &mut PeriStateAtom,
    cols: &ColumnSlices,
    drainage: OedometerDrainage,
) {
    let iz_base = cols.base_surface_slice;
    let n_slices = cols.n_slices();

    match drainage {
        OedometerDrainage::Single => {
            for s in 0..=iz_base {
                let th_c = st.theta[cols.representative(s)];
                for &i in cols.slice_atoms(s) {
                    st.theta[i] = th_c;
                }
            }
            for k in 1..(n_slices - iz_base) {
                let iz_collar = iz_base + k;
                let iz_mirror = iz_base.saturating_sub(k);
                let th_mir = st.theta[cols.representative(iz_mirror)];
                for &i in cols.slice_atoms(iz_collar) {
                    st.theta[i] = th_mir;
                }
            }
        }
        OedometerDrainage::Double => {
            for s in 0..n_slices {
                let th_c = st.theta[cols.representative(s)];
                for &i in cols.slice_atoms(s) {
                    st.theta[i] = th_c;
                }
            }
        }
    }
}

/// Computes `st.theta[c]` on each plane's centerline representative `c` only
/// (`O(n_slices)` instead of `O(nlocal)`) and projects across every plane via
/// [`sync_oedometer_theta`].
#[allow(clippy::too_many_arguments)]
pub fn compute_oedometer_centerline_dilatation(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    cols: &ColumnSlices,
    drainage: OedometerDrainage,
    map: &TagIndex,
) {
    let delta = table.horizon;
    let n_slices = cols.n_slices();
    for s in 0..n_slices {
        let i = cols.representative(s);
        let m_i = st.weighted_volume[i];
        if m_i <= 0.0 {
            st.theta[i] = 0.0;
            continue;
        }
        let xi = atoms.pos[i];
        let mut sum = 0.0f64;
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
            let dx = atoms.pos[j][0] - xi[0];
            let dy = atoms.pos[j][1] - xi[1];
            let dz = atoms.pos[j][2] - xi[2];
            let y_len = (dx * dx + dy * dy + dz * dz).sqrt();
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let omega = state_cfg.influence.omega(r0, delta);
            sum += omega * r0 * (y_len - r0) * frac * v_j;
        }
        st.theta[i] = dilatation_factor(state_cfg.dim) * sum / m_i;
    }
    sync_oedometer_theta(st, cols, drainage);
}

/// Relaxes 1-D axial displacements on the centerline to quasi-static mechanical
/// equilibrium under the current pore-pressure field using QuickMin with
/// `soil_peri_state` + `soil_peri_poro` forces. Reuses `ws` for zero heap allocations.
/// Returns `(qm_iters, resid_rel)`. For positive surcharge, the residual is
/// the maximum absolute free-plane axial force in the returned configuration
/// divided by `load * dx²`. A zero iteration budget returns `(0, +∞)` without
/// evaluating forces.
#[allow(clippy::too_many_arguments)]
pub fn equilibrate_oedometer_quickmin(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    cols: &ColumnSlices,
    cfg: &OedometerEquilibrationConfig,
    map: &TagIndex,
    ws: &mut OedometerQuickMinWorkspace,
) -> (usize, f64) {
    let nplanes = cols.n_slices();
    let axis = cols.axis;
    let iz_top = cols.top_surface_slice;
    let iz_base = cols.base_surface_slice;
    let f_top = cfg.load * cfg.dx * cfg.dx;
    let dt_qm = 0.25 * cfg.dx / cfg.c_p;
    let iz_mid = (iz_top + iz_base) / 2;

    ws.ensure_len(nplanes);
    ws.is_free.fill(false);
    ws.v_ax.fill(0.0);
    ws.f_ax.fill(0.0);

    match cfg.drainage {
        OedometerDrainage::Single => {
            for f in ws.is_free.iter_mut().take(iz_base) {
                *f = true;
            }
        }
        OedometerDrainage::Double => {
            for (iz, f) in ws.is_free.iter_mut().enumerate() {
                if iz != iz_mid {
                    *f = true;
                }
            }
        }
    }

    let mut iters = 0usize;

    let pd = registry.expect::<PeriAtom>("equilibrate_oedometer_quickmin");
    let bond_store = registry.expect::<BondStore>("equilibrate_oedometer_quickmin");

    loop {
        enforce_oedometer_kinematics(atoms, &pd, cols, cfg.drainage);

        {
            let mut st = registry.expect_mut::<PeriStateAtom>("equilibrate_oedometer_quickmin");
            compute_oedometer_centerline_dilatation(
                atoms,
                &pd,
                &mut st,
                &bond_store,
                table,
                state_cfg,
                cols,
                cfg.drainage,
                map,
            );
        }

        if cfg.max_iters == 0 {
            return (0, f64::INFINITY);
        }

        let st = registry.expect::<PeriStateAtom>("equilibrate_oedometer_quickmin");
        let poro = registry.expect::<PeriPoroAtom>("equilibrate_oedometer_quickmin");
        let mut max_res = 0.0f64;
        for iz in 0..nplanes {
            if !ws.is_free[iz] {
                ws.f_ax[iz] = 0.0;
                continue;
            }
            let c = cols.representative(iz);
            let f_el =
                state_force_on_point(c, atoms, &pd, &st, &bond_store, table, state_cfg, map);
            let f_p = poro_force_on_point(
                c, atoms, &pd, &st, &poro, &bond_store, table, state_cfg, poro_cfg, map,
            );
            let mut f_tot = f_el[axis] + f_p[axis];
            if iz == 0 {
                f_tot += f_top;
            }
            if cfg.drainage == OedometerDrainage::Double && iz == nplanes - 1 {
                f_tot -= f_top;
            }
            ws.f_ax[iz] = f_tot;
            max_res = max_res.max(f_tot.abs());
        }

        // After the last displacement, measure the returned state without
        // counting another iteration or advancing the column again.
        let resid = max_res / f_top;
        if iters == cfg.max_iters {
            return (iters, resid);
        }
        iters += 1;
        if resid <= cfg.tol {
            return (iters, resid);
        }

        let mut power = 0.0f64;
        let mut f_sq = 0.0f64;
        for iz in 0..nplanes {
            if ws.is_free[iz] {
                power += ws.v_ax[iz] * ws.f_ax[iz];
                f_sq += ws.f_ax[iz] * ws.f_ax[iz];
            }
        }
        if power <= 0.0 || f_sq <= 0.0 {
            ws.v_ax.fill(0.0);
        } else {
            let scale = power / f_sq;
            for iz in 0..nplanes {
                if ws.is_free[iz] {
                    ws.v_ax[iz] = scale * ws.f_ax[iz];
                }
            }
        }

        for iz in 0..nplanes {
            if !ws.is_free[iz] {
                continue;
            }
            let c = cols.representative(iz);
            let inv_m = 1.0 / (atoms.mass[c] as f64);
            ws.v_ax[iz] += dt_qm * ws.f_ax[iz] * inv_m;
            atoms.pos[c][axis] += (dt_qm * ws.v_ax[iz]) as Real;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oedometer_workspace_ensure_len_resizes_once() {
        let mut ws = OedometerQuickMinWorkspace::default();
        ws.ensure_len(6);
        assert_eq!(ws.is_free.len(), 6);
        assert_eq!(ws.v_ax.len(), 6);
        assert_eq!(ws.f_ax.len(), 6);
        let ptr = ws.v_ax.as_ptr();
        ws.ensure_len(6);
        assert_eq!(ws.v_ax.as_ptr(), ptr);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::*;
    use soil_core::{BondEntry, ParticleStore};
    use soil_peri_atom::PeriMaterial;
    use soil_peri_state::tag_index_map;

    fn unit_bond(initial_settlement: f64) -> (usize, f64, f64) {
        let mut atoms = Atom::new();
        let mut app = grass_app::prelude::App::new();
        app.add_resource(Atom::new());
        app.add_resource(AtomDataRegistry::new());
        soil_core::register_atom_data!(&mut app, PeriAtom::new());
        soil_core::register_atom_data!(&mut app, PeriStateAtom::new());
        soil_core::register_atom_data!(&mut app, PeriPoroAtom::new());
        soil_core::register_atom_data!(&mut app, BondStore::new());
        let data = app
            .get_mut_resource(std::any::TypeId::of::<AtomDataRegistry>())
            .unwrap()
            .borrow();
        let registry = data.downcast_ref::<AtomDataRegistry>().unwrap();
        for i in 0..2 {
            ParticleStore::new(&mut atoms, registry)
                .push_default_local(i as u64 + 1)
                .expect("insert column point");
            atoms.tag[i] = i as u32 + 1;
            atoms.atom_type[i] = 0;
            atoms.mass[i] = 1.0;
            atoms.inv_mass[i] = 1.0;
            atoms.pos[i] = [0.0, 0.0, i as Real];
            let mut pd = registry.expect_mut::<PeriAtom>("unit bond");
            pd.ref_pos[i] = [0.0, 0.0, i as f64];
            pd.volume[i] = 1.0;
            let mut st = registry.expect_mut::<PeriStateAtom>("unit bond");
            st.weighted_volume[i] = 1.0;
            st.surface_dilatation[i] = 1.0;
            st.surface_deviatoric[i] = 1.0;
            registry.expect_mut::<BondStore>("unit bond").bonds[i].push(BondEntry {
                partner_tag: 2 - i as u32,
                bond_type: BOND_INTACT,
                r0: 1.0,
            });
        }
        let cols = ColumnSlices::from_centerline_column(
            2, &registry.expect::<PeriAtom>("unit bond"), 2, 1.0, 1.0,
        );
        let table = PeriMaterialTable {
            horizon: 2.0,
            materials: vec![PeriMaterial {
                name: "unit bond".into(),
                density: 1.0,
                youngs_mod: 14.4,
                poisson_ratio: 0.2,
                bulk_modulus: 8.0,
                shear_modulus: 6.0,
                micromodulus: 1.0,
                critical_stretch: f64::INFINITY,
            }],
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };
        let cfg = OedometerEquilibrationConfig {
            load: 1.125,
            dx: 1.0,
            c_p: 4.0,
            drainage: OedometerDrainage::Single,
            tol: 1.0e-5,
            max_iters: 1,
        };
        // Unit surface factors represent the uncorrected discrete family.
        let state_cfg = StateConfig {
            surface_correction: soil_peri_state::SurfaceCorrection::None,
            ..StateConfig::default()
        };
        // Seed off-axis motion and a displaced base to exercise projection.
        atoms.pos[0] = [0.125, -0.125, initial_settlement as Real];
        atoms.pos[1][2] += 0.125;
        atoms.vel[0] = [1.0, 2.0, 3.0];
        atoms.vel[1] = [4.0, 5.0, 6.0];
        let map = tag_index_map(&atoms);
        let (iters, resid) = equilibrate_oedometer_quickmin(
            &mut atoms,
            registry,
            &table,
            &state_cfg,
            &PoroConfig::default(),
            &cols,
            &cfg,
            &map,
            &mut OedometerQuickMinWorkspace::default(),
        );
        let u = atoms.pos[0][2] as f64;
        assert_eq!(atoms.pos[0], [0.0, 0.0, u as Real]);
        assert_eq!(atoms.pos[1], [0.0, 0.0, 1.0]);
        assert_eq!(atoms.vel[0], [0.0, 0.0, 3.0]);
        assert_eq!(atoms.vel[1], [0.0; 3]);
        let st = registry.expect::<PeriStateAtom>("returned column");
        assert_eq!(&st.theta[..2], &[-3.0 * u; 2]);
        (iters, resid, u)
    }

    #[test]
    fn iteration_limit_reports_residual_after_last_displacement() {
        let (iters, resid, u) = unit_bond(0.0);
        assert_eq!(iters, 1);
        assert_eq!(u, 1.125 / 256.0);
        // Unit bond: theta = -3u at both ends, so deviatoric extension is zero.
        // Each end contributes -9Ku, with zero pore pressure and K = 8.
        let expected = (1.125 - 18.0 * 8.0 * u).abs() / 1.125;
        assert_eq!(resid, expected);
    }

    #[test]
    fn balanced_column_stops_without_moving() {
        let u = 1.125 / (18.0 * 8.0);
        assert_eq!(unit_bond(u), (1, 0.0, u));
    }

    #[test]
    fn just_inside_tolerance_returns_projected_state_without_stepping() {
        // A dyadic offset gives a nonzero residual 2^-17 < 1e-5.
        let offset = 1.0 / 131072.0;
        let u = (1.0 - offset) / 128.0;
        assert_eq!(unit_bond(u), (1, offset, u));
    }
}
