//! Coupled 2-D plane-strain Mandel consolidation in ordinary state-based
//! peridynamics (`peri_state` + `peri_poro`).
//!
//! Models a poroelastic slab of width `2a` (`x in [-a, a]`, flanked by drained
//! lateral collars `|x| in (a, a + delta]` held at `p = 0`), periodic in `y`
//! (plane strain `eps_yy = 0`), and periodic in `z` under a uniform vertical
//! strain `eps_zz(t)` enforcing the rigid, frictionless, impermeable platen
//! condition with constant total vertical compressive load `2 F` per unit
//! out-of-plane length (`mean_x sigma_zz = -F / a`).
//!
//! Because lateral drainage at `x = +/- a` softens the edges first, vertical
//! load transfers to the undrained core near `x = 0`, producing the classic
//! non-monotonic **Mandel-Cryer** pore-pressure overshoot `p(0, t) > p_0`
//! before diffusive decay to zero while the platen settles from the undrained
//! limit `-F (1 - nu_u) b / (2 G a)` to the drained limit `-F (1 - nu) b / (2 G a)`.
//!
//! ```bash
//! cargo run --release --example pd_poroelastic_mandel \
//!   --no-default-features --features precision-double \
//!   -- examples/pd_poroelastic_mandel/config.toml
//! ```

use peri_core::peri_state::{
    compute_dilatation_in_domain, state_force_on_point_in_domain, tag_index_map, PeriStateAtom,
    PeriStateDataPlugin, StateConfig,
};
use peri_core::prelude::*;
use peri_core::soil_core::Domain;
use peri_poro::{
    compute_fluid_flux_in_domain, compute_stable_dt, effective_stress, poro_force_on_point_in_domain,
    publish_poro_coupling_fields, FluidFluxField, PeriPoroAtom, PeriPoroDataPlugin,
    PorePressureField, PoroConfig,
};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct MandelConfig {
    /// Specimen half-width `a` [m] (`x in [-a, a]`).
    half_width: f64,
    /// Specimen half-height `b` [m] (used to scale `u_z(b, t) = eps_zz(t) * b`).
    half_height: f64,
    /// Lattice spacing `dx` [m].
    dx: f64,
    /// Compressive half-load `F` per unit out-of-plane length [N/m] (mean `sigma_zz = -F / a`).
    half_load: f64,
    /// Target final dimensionless time `tau = c * t / a^2`.
    tau_end: f64,
    /// Explicit Darcy CFL safety factor (`<= 0.4`).
    cfl: f64,
    /// Dimensionless times `tau` at which to emit `PROFILE` snapshots.
    snapshot_taus: Vec<f64>,
    /// Maximum fixed-stress sub-iterations per step.
    max_fs_iters: usize,
    /// Relative fixed-stress pressure convergence tolerance.
    fs_tol: f64,
    /// Emit `HISTORY` every `history_every` steps.
    history_every: usize,
}

impl Default for MandelConfig {
    fn default() -> Self {
        Self {
            half_width: 1.0,
            half_height: 1.0,
            dx: 1.0 / 16.0,
            half_load: 1.0e4,
            tau_end: 0.6,
            cfl: 0.35,
            snapshot_taus: vec![0.02, 0.05, 0.1, 0.2, 0.4, 0.6],
            max_fs_iters: 25,
            fs_tol: 1.0e-7,
            history_every: 10,
        }
    }
}

#[derive(Default)]
struct MandelDone(bool);

struct SlabSlices {
    x_coords: Vec<f64>,
    slices: Vec<Vec<usize>>,
    /// Slices inside the physical specimen `|x| <= a`.
    interior: Vec<usize>,
    /// Slices in the left and right drained collars `|x| > a`.
    drained_collars: Vec<usize>,
    /// `(ghost_idx, local_idx, initial_periodic_offset)` for single-process periodic ghosts.
    ghosts: Vec<(usize, usize, [f64; 3])>,
    /// Initial periodic z-box size `L_z0` [m].
    lz0: f64,
}

fn build_slab_slices(atoms: &Atom, pd: &PeriAtom, domain: &Domain, cfg: &MandelConfig) -> SlabSlices {
    let nlocal = atoms.nlocal() as usize;
    let eps = 0.25 * cfg.dx;

    let mut xs: Vec<(f64, usize)> = (0..nlocal).map(|i| (pd.ref_pos[i][0], i)).collect();
    xs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut x_coords: Vec<f64> = Vec::new();
    let mut slices: Vec<Vec<usize>> = Vec::new();
    for (x, idx) in xs {
        if let Some(&last_x) = x_coords.last() {
            if (x - last_x).abs() < eps {
                slices.last_mut().unwrap().push(idx);
                continue;
            }
        }
        x_coords.push(x);
        slices.push(vec![idx]);
    }

    let mut interior = Vec::new();
    let mut drained_collars = Vec::new();
    for (s_idx, &x) in x_coords.iter().enumerate() {
        if x.abs() <= cfg.half_width + 1.0e-9 * cfg.dx {
            interior.push(s_idx);
        } else {
            drained_collars.push(s_idx);
        }
    }

    let ntotal = atoms.len();
    let max_tag = atoms.tag.iter().copied().max().unwrap_or(0) as usize;
    let mut local_by_tag = vec![usize::MAX; max_tag + 1];
    for i in 0..nlocal {
        local_by_tag[atoms.tag[i] as usize] = i;
    }
    let mut ghosts = Vec::with_capacity(ntotal.saturating_sub(nlocal));
    for g in nlocal..ntotal {
        let l = local_by_tag[atoms.tag[g] as usize];
        if l != usize::MAX {
            let offset = [
                f64::from(atoms.pos[g][0]) - f64::from(atoms.pos[l][0]),
                f64::from(atoms.pos[g][1]) - f64::from(atoms.pos[l][1]),
                f64::from(atoms.pos[g][2]) - f64::from(atoms.pos[l][2]),
            ];
            ghosts.push((g, l, offset));
        }
    }

    SlabSlices {
        x_coords,
        slices,
        interior,
        drained_collars,
        ghosts,
        lz0: domain.size[2],
    }
}

fn sync_ghost_positions(slab: &SlabSlices, eps_zz: f64, atoms: &mut Atom) {
    let sz = 1.0 + eps_zz;
    for &(g, l, offset) in &slab.ghosts {
        atoms.pos[g][0] = f64::from(atoms.pos[l][0]) + offset[0];
        atoms.pos[g][1] = f64::from(atoms.pos[l][1]) + offset[1];
        atoms.pos[g][2] = f64::from(atoms.pos[l][2]) + offset[2] * sz;
    }
}

fn sync_ghost_theta(slab: &SlabSlices, st: &mut PeriStateAtom) {
    for &(g, l, _) in &slab.ghosts {
        st.theta[g] = st.theta[l];
    }
}

fn sync_ghost_poro(slab: &SlabSlices, poro: &mut PeriPoroAtom) {
    for &(g, l, _) in &slab.ghosts {
        poro.pore_pressure[g] = poro.pore_pressure[l];
        poro.mobility[g] = poro.mobility[l];
    }
}

#[inline]
fn min_image(mut d: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

#[allow(clippy::too_many_arguments)]
fn dilatation_on_point(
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
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return 0.0;
    }
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let xi = atoms.pos[i];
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
        let d = min_image(
            [
                f64::from(atoms.pos[j][0]) - f64::from(xi[0]),
                f64::from(atoms.pos[j][1]) - f64::from(xi[1]),
                f64::from(atoms.pos[j][2]) - f64::from(xi[2]),
            ],
            pflags,
            box_size,
        );
        let y_len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let e = y_len - r0;
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let omega = state_cfg.influence.omega(r0, delta);
        sum += omega * r0 * e * frac * v_j;
    }
    3.0 * sum / m_i
}

/// Applies `(u_x, eps_zz)` to the 3-D periodic slab and updates `theta`.
#[allow(clippy::too_many_arguments)]
fn set_kinematics(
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
    for (s_idx, indices) in slab.slices.iter().enumerate() {
        let ux = u_x[s_idx];
        for &i in indices {
            atoms.pos[i][0] = pd.ref_pos[i][0] + ux;
            atoms.pos[i][1] = pd.ref_pos[i][1];
            atoms.pos[i][2] = pd.ref_pos[i][2] * sz;
        }
    }
    sync_ghost_positions(slab, eps_zz, atoms);
    if full_lattice {
        compute_dilatation_in_domain(atoms, pd, st, bond_store, table, state_cfg, domain, map);
    } else {
        for indices in &slab.slices {
            let rep = indices[0];
            let th = dilatation_on_point(
                rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            );
            for &i in indices {
                st.theta[i] = th;
            }
        }
    }
    sync_ghost_theta(slab, st);
}

/// Evaluates the peridynamic virial stress component `sigma_zz` on point `i`
/// from the LPS elastic force state alone (when `poro_opt` is `None`) or from
/// the Biot pore-pressure force state alone (when `poro_opt` is `Some`).
#[allow(clippy::too_many_arguments)]
fn virial_sigma_zz_on_point(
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
) -> f64 {
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return 0.0;
    }
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let ref_box_size = [domain.size[0], domain.size[1], lz0];
    let xi_pos = atoms.pos[i];
    let x_ref_i = pd.ref_pos[i];

    let mat = &table.materials[0];
    let k_mod = mat.bulk_modulus;
    let mu_mod = mat.shear_modulus;
    let theta_i = st.theta[i];

    let mut fam: Vec<([f64; 3], [f64; 3], f64)> = Vec::with_capacity(256);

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
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let xi_vec = min_image(
            [
                pd.ref_pos[j][0] - x_ref_i[0],
                pd.ref_pos[j][1] - x_ref_i[1],
                pd.ref_pos[j][2] - x_ref_i[2],
            ],
            pflags,
            ref_box_size,
        );
        let y_ij = min_image(
            [
                f64::from(atoms.pos[j][0]) - f64::from(xi_pos[0]),
                f64::from(atoms.pos[j][1]) - f64::from(xi_pos[1]),
                f64::from(atoms.pos[j][2]) - f64::from(xi_pos[2]),
            ],
            pflags,
            box_size,
        );
        let omega = state_cfg.influence.omega(r0, delta);

        let (t_i, t_j) = if let Some((poro, poro_cfg)) = poro_opt {
            (
                effective_stress::pressure_scalar_state(
                    poro_cfg.biot_alpha,
                    poro.pore_pressure[i],
                    m_i,
                    omega,
                    r0,
                ),
                effective_stress::pressure_scalar_state(
                    poro_cfg.biot_alpha,
                    poro.pore_pressure[j],
                    m_j,
                    omega,
                    r0,
                ),
            )
        } else {
            let y_len = (y_ij[0] * y_ij[0] + y_ij[1] * y_ij[1] + y_ij[2] * y_ij[2]).sqrt();
            let e = y_len - r0;
            let ed_i = e - theta_i * r0 / 3.0;
            let ed_j = e - st.theta[j] * r0 / 3.0;
            let ti = omega * ((3.0 * k_mod * theta_i / m_i) * r0 + (15.0 * mu_mod / m_i) * ed_i);
            let tj = omega * ((3.0 * k_mod * st.theta[j] / m_j) * r0 + (15.0 * mu_mod / m_j) * ed_j);
            (ti, tj)
        };
        let f_ij = effective_stress::pair_force_density(t_i, t_j, y_ij, 1.0);
        fam.push((xi_vec, f_ij, frac * v_j));
    }

    effective_stress::virial_stress(&fam)[2][2]
}

/// Evaluates `(F_LPS_x[s], mean_interior_sigma_zz_LPS)` for a given `(u_x, eps_zz)`.
#[allow(clippy::too_many_arguments)]
fn eval_lps_response(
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
) -> f64 {
    set_kinematics(
        u_x, eps_zz, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
    );
    for (s_idx, indices) in slab.slices.iter().enumerate() {
        let rep = indices[0];
        let f = state_force_on_point_in_domain(
            rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
        );
        out_fx[s_idx] = f[0] * (indices.len() as f64);
    }
    let mut s_zz_sum = 0.0;
    for &s_idx in &slab.interior {
        let rep = slab.slices[s_idx][0];
        s_zz_sum += virial_sigma_zz_on_point(
            rep, atoms, pd, st, None, bond_store, table, state_cfg, domain, slab.lz0, map,
        );
    }
    s_zz_sum / (slab.interior.len() as f64)
}

/// Dense LU solver for the coupled `(u_x_free, eps_zz)` discrete `peri_state`
/// stiffness system (with rigid-body x-translation removed via zero-mean `u_x`).
struct MandelStiffnessSolver {
    ns: usize,
    lu: Vec<Vec<f64>>,
    piv: Vec<usize>,
    /// Scale factor matching the magnitude of `F_x` and `sigma_zz` rows.
    stress_scale: f64,
}

impl MandelStiffnessSolver {
    #[allow(clippy::too_many_arguments)]
    fn assemble(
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
        let ns = slab.slices.len();
        // DOFs: 0..ns are u_x[0..ns], index ns is eps_zz, index ns+1 is Lagrange
        // multiplier enforcing sum_s u_x[s] = 0 (eliminates x rigid translation).
        let ndof = ns + 2;
        let eps = 1.0e-7;
        let area_yz = domain.size[1] * slab.lz0;
        let stress_scale = area_yz;

        let mut u_probe = vec![0.0; ns];
        let mut fx_probe = vec![0.0; ns];
        let mut a = vec![vec![0.0; ndof]; ndof];

        // Columns 0..ns: unit u_x[col]
        for col in 0..ns {
            u_probe[col] = eps;
            let mean_szz = eval_lps_response(
                &u_probe, 0.0, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map,
                &mut fx_probe,
            );
            for row in 0..ns {
                a[row][col] = -fx_probe[row] / eps;
            }
            a[ns][col] = stress_scale * (mean_szz / eps);
            a[ns + 1][col] = stress_scale;
            a[col][ns + 1] = stress_scale;
            u_probe[col] = 0.0;
        }

        // Column ns: unit eps_zz
        let mean_szz = eval_lps_response(
            &u_probe, eps, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            &mut fx_probe,
        );
        for row in 0..ns {
            a[row][ns] = -fx_probe[row] / eps;
        }
        a[ns][ns] = stress_scale * (mean_szz / eps);

        // Reset to reference state.
        set_kinematics(
            &u_probe, 0.0, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
        );

        // Partial-pivoting LU factorization.
        let mut piv: Vec<usize> = (0..ndof).collect();
        for k in 0..ndof {
            let mut max_row = k;
            let mut max_val = a[k][k].abs();
            for i in (k + 1)..ndof {
                let v = a[i][k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            assert!(max_val > 1.0e-30, "singular Mandel stiffness matrix at row {k}");
            if max_row != k {
                a.swap(k, max_row);
                piv.swap(k, max_row);
            }
            let pivot = a[k][k];
            for i in (k + 1)..ndof {
                let factor = a[i][k] / pivot;
                a[i][k] = factor;
                for j in (k + 1)..ndof {
                    a[i][j] -= factor * a[k][j];
                }
            }
        }

        Self {
            ns,
            lu: a,
            piv,
            stress_scale,
        }
    }

    fn solve(&self, rhs_fx: &[f64], target_lps_szz: f64, u_x: &mut [f64]) -> f64 {
        let ndof = self.ns + 2;
        let mut b = vec![0.0; ndof];
        for i in 0..self.ns {
            b[i] = rhs_fx[i];
        }
        b[self.ns] = self.stress_scale * target_lps_szz;
        b[self.ns + 1] = 0.0;

        let mut y = vec![0.0; ndof];
        for i in 0..ndof {
            y[i] = b[self.piv[i]];
            for j in 0..i {
                y[i] -= self.lu[i][j] * y[j];
            }
        }
        let mut x = vec![0.0; ndof];
        for i in (0..ndof).rev() {
            let mut sum = y[i];
            for j in (i + 1)..ndof {
                sum -= self.lu[i][j] * x[j];
            }
            x[i] = sum / self.lu[i][i];
        }
        u_x.copy_from_slice(&x[..self.ns]);
        x[self.ns]
    }
}

fn apply_drained_collars(slab: &SlabSlices, poro: &mut PeriPoroAtom) {
    for &s_idx in &slab.drained_collars {
        for &i in &slab.slices[s_idx] {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 1.0;
        }
    }
    sync_ghost_poro(slab, poro);
}

#[allow(clippy::too_many_arguments)]
fn solve_mandel_mechanics(
    solver: &MandelStiffnessSolver,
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
) -> (f64, f64) {
    let ns = slab.slices.len();
    let mut rhs_fx = vec![0.0; ns];
    for (s_idx, indices) in slab.slices.iter().enumerate() {
        let rep = indices[0];
        let fp = poro_force_on_point_in_domain(
            rep, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, domain, map,
        );
        rhs_fx[s_idx] = fp[0] * (indices.len() as f64);
    }

    let mut poro_szz_sum = 0.0;
    for &s_idx in &slab.interior {
        let rep = slab.slices[s_idx][0];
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
        );
    }
    let mean_poro_szz = poro_szz_sum / (slab.interior.len() as f64);
    let target_lps_szz = target_mean_szz - mean_poro_szz;

    let eps_zz = solver.solve(&rhs_fx, target_lps_szz, u_x);
    set_kinematics(
        u_x, eps_zz, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map,
        verify_residual,
    );

    if !verify_residual {
        return (eps_zz, 0.0);
    }

    let mut f_lps = vec![0.0; ns];
    let mean_lps_szz = eval_lps_response(
        u_x, eps_zz, slab, atoms, pd, st, bond_store, table, state_cfg, domain, map, &mut f_lps,
    );
    let total_szz = mean_lps_szz + mean_poro_szz;
    let load_err = (total_szz - target_mean_szz).abs() / target_mean_szz.abs().max(1.0);
    (eps_zz, load_err)
}

#[allow(clippy::too_many_arguments)]
fn run_mandel(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<MandelConfig>,
    mut domain: ResMut<Domain>,
    mut pressure_field: ResMut<PorePressureField>,
    mut flux_field: ResMut<FluidFluxField>,
    mut done: ResMut<MandelDone>,
) {
    if done.0 {
        return;
    }
    done.0 = true;

    let bond_store = registry.expect::<BondStore>("mandel");
    let pd = registry.expect::<PeriAtom>("mandel");
    let mut st = registry.expect_mut::<PeriStateAtom>("mandel");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("mandel");
    let map = tag_index_map(&atoms);

    let slab = build_slab_slices(&atoms, &pd, &domain, &cfg);
    let ns = slab.slices.len();

    // Biot poroelastic parameter mapping.
    let mat = &table.materials[0];
    let g_shear = mat.shear_modulus;
    let k_bulk = mat.bulk_modulus;
    let nu = mat.poisson_ratio;
    let m_c = k_bulk + (4.0 / 3.0) * g_shear;
    let alpha = poro_cfg.biot_alpha;
    let s_eps = poro_cfg.storage;
    let s_uni = s_eps + (alpha * alpha) / m_c;
    let k_u = k_bulk + (alpha * alpha) / s_eps;
    let skempton_b = (k_u - k_bulk) / (alpha * k_u);
    let nu_u = (3.0 * k_u - 2.0 * g_shear) / (2.0 * (3.0 * k_u + g_shear));
    let k0 = poro_cfg.permeability.eval(0.0);
    let c_diff = (k0 / poro_cfg.viscosity) / s_uni;

    let p0_analytic = cfg.half_load * skempton_b * (1.0 + nu_u) / (3.0 * cfg.half_width);
    let uz0_analytic = -cfg.half_load * (1.0 - nu_u) * cfg.half_height / (2.0 * g_shear * cfg.half_width);
    let uz_inf_analytic = -cfg.half_load * (1.0 - nu) * cfg.half_height / (2.0 * g_shear * cfg.half_width);
    let target_mean_szz = -cfg.half_load / cfg.half_width;

    // Fixed-stress stabilization parameter S_fs = S_eps + alpha^2 / K (unconditionally stable).
    let s_fs = s_eps + (alpha * alpha) / k_bulk;

    let stiffness = MandelStiffnessSolver::assemble(
        &slab,
        &mut atoms,
        &pd,
        &mut st,
        &bond_store,
        &table,
        &state_cfg,
        &mut domain,
        &map,
    );

    // Step 0: Undrained loading at t = 0+ (S_eps * p + alpha * theta = 0 in interior).
    let mut u_x = vec![0.0; ns];
    for &s_idx in &slab.interior {
        for &i in &slab.slices[s_idx] {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 0.0;
        }
    }
    apply_drained_collars(&slab, &mut poro);

    let mut undrained_fs_res = 0.0;
    for _ in 0..160 {
        solve_mandel_mechanics(
            &stiffness,
            &mut u_x,
            target_mean_szz,
            &slab,
            &mut atoms,
            &pd,
            &mut st,
            &poro,
            &bond_store,
            &table,
            &state_cfg,
            &poro_cfg,
            &mut domain,
            &map,
            false,
        );
        let mut max_dp = 0.0f64;
        for &s_idx in &slab.interior {
            let rep = slab.slices[s_idx][0];
            let p_old = poro.pore_pressure[rep];
            let resid = -(s_eps * p_old + alpha * st.theta[rep]);
            let dp = resid / s_fs;
            let p_new = p_old + dp;
            for &i in &slab.slices[s_idx] {
                poro.pore_pressure[i] = p_new;
            }
            max_dp = max_dp.max(dp.abs());
        }
        apply_drained_collars(&slab, &mut poro);
        undrained_fs_res = max_dp / p0_analytic.max(1.0);
        if undrained_fs_res <= cfg.fs_tol {
            break;
        }
    }
    let (mut eps_zz, load_err0) = solve_mandel_mechanics(
        &stiffness,
        &mut u_x,
        target_mean_szz,
        &slab,
        &mut atoms,
        &pd,
        &mut st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &mut domain,
        &map,
        true,
    );

    // Locate center slice closest to x = 0.
    let center_slice = *slab
        .interior
        .iter()
        .min_by(|&&a, &&b| slab.x_coords[a].abs().total_cmp(&slab.x_coords[b].abs()))
        .unwrap();
    let p0_sim = poro.pore_pressure[slab.slices[center_slice][0]];
    let uz0_sim = eps_zz * cfg.half_height;

    // Explicit Darcy step size based on coupled diffusivity c_diff.
    let dt_crit_rigid = compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
    let dt_crit_coupled = dt_crit_rigid * (s_uni / s_eps);
    let t_end = cfg.tau_end * cfg.half_width * cfg.half_width / c_diff;
    let dt_target = cfg.cfl * dt_crit_coupled;
    let n_steps = (t_end / dt_target).ceil().max(1.0) as usize;
    let dt = t_end / (n_steps as f64);

    println!(
        "CONFIG a={:.6} b={:.6} dx={:.8} delta={:.8} m={:.4} n_slices={} n_interior={} n_atoms={} \
         G={:.6e} nu={:.6} nu_u={:.6} B={:.6} c={:.6e} F={:.6e} \
         p0_analytic={:.6e} p0_sim={:.6e} uz0_analytic={:.6e} uz0_sim={:.6e} \
         uz_inf_analytic={:.6e} dt={:.6e} n_steps={} load_err0={:.3e} undrained_fs_res={:.3e}",
        cfg.half_width,
        cfg.half_height,
        cfg.dx,
        table.horizon,
        table.horizon / cfg.dx,
        ns,
        slab.interior.len(),
        atoms.nlocal(),
        g_shear,
        nu,
        nu_u,
        skempton_b,
        c_diff,
        cfg.half_load,
        p0_analytic,
        p0_sim,
        uz0_analytic,
        uz0_sim,
        uz_inf_analytic,
        dt,
        n_steps,
        load_err0,
        undrained_fs_res,
    );

    let mut snapshots = cfg.snapshot_taus.clone();
    snapshots.sort_by(|a, b| a.total_cmp(b));
    let mut next_snap = 0usize;

    let mut p_prev = vec![0.0; ns];
    let mut theta_prev = vec![0.0; ns];
    let mut flux_div_n = vec![0.0; ns];
    let mut fam_div: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);

    let mut peak_center_ratio = p0_sim / p0_analytic;
    let mut peak_tau = 0.0f64;
    let mut max_load_err = load_err0;
    let mut max_fs_res = undrained_fs_res;

    for step in 1..=n_steps {
        let t = (step as f64) * dt;
        let tau = c_diff * t / (cfg.half_width * cfg.half_width);
        let need_full = step == 1
            || step % cfg.history_every == 0
            || step == n_steps
            || (next_snap < snapshots.len()
                && tau + 0.5 * c_diff * dt / (cfg.half_width * cfg.half_width)
                    >= snapshots[next_snap]);

        // 1. Explicit nonlocal Darcy flux divergence at t^n.
        let delta = table.horizon;
        for &s_idx in &slab.interior {
            let rep = slab.slices[s_idx][0];
            let c_i = poro.mobility[rep];
            let p_i = poro.pore_pressure[rep];
            p_prev[s_idx] = p_i;
            theta_prev[s_idx] = st.theta[rep];
            fam_div.clear();
            for bond in &bond_store.bonds[rep] {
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
                    .fraction(r0, delta, cell_spacing(v_j));
                if frac <= 0.0 {
                    continue;
                }
                let c_ij = peri_poro::darcy::harmonic_mobility(c_i, poro.mobility[j]);
                fam_div.push((c_ij, poro.pore_pressure[j], r0, frac * v_j));
            }
            flux_div_n[s_idx] = peri_poro::darcy::flux_divergence(p_i, &fam_div);
        }

        // 2. Fixed-stress coupled sub-iterations for step n -> n+1.
        let mut step_fs_res = 0.0;
        let mut step_load_err = 0.0;
        for fs_iter in 0..cfg.max_fs_iters {
            let mut max_dp = 0.0f64;
            for &s_idx in &slab.interior {
                let rep = slab.slices[s_idx][0];
                let p_k = poro.pore_pressure[rep];
                let theta_k = st.theta[rep];
                let resid = dt * flux_div_n[s_idx]
                    - s_eps * (p_k - p_prev[s_idx])
                    - alpha * (theta_k - theta_prev[s_idx]);
                let dp = resid / s_fs;
                let p_new = p_k + dp;
                for &i in &slab.slices[s_idx] {
                    poro.pore_pressure[i] = p_new;
                    poro.pressure_rate[i] = (p_new - p_prev[s_idx]) / dt;
                }
                max_dp = max_dp.max(dp.abs());
            }
            apply_drained_collars(&slab, &mut poro);

            let (ez, lerr) = solve_mandel_mechanics(
                &stiffness,
                &mut u_x,
                target_mean_szz,
                &slab,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &mut domain,
                &map,
                false,
            );
            eps_zz = ez;
            step_load_err = lerr;
            step_fs_res = max_dp / p0_analytic.max(1.0);
            if fs_iter > 0 && step_fs_res <= cfg.fs_tol {
                break;
            }
        }

        if need_full {
            let (ez, lerr) = solve_mandel_mechanics(
                &stiffness,
                &mut u_x,
                target_mean_szz,
                &slab,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &mut domain,
                &map,
                true,
            );
            eps_zz = ez;
            step_load_err = lerr;
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            publish_poro_coupling_fields(&atoms, &pd, &poro, &mut pressure_field, &mut flux_field);
        }

        max_load_err = max_load_err.max(step_load_err);
        max_fs_res = max_fs_res.max(step_fs_res);

        let p_center = poro.pore_pressure[slab.slices[center_slice][0]];
        let center_ratio = p_center / p0_analytic;
        if center_ratio > peak_center_ratio {
            peak_center_ratio = center_ratio;
            peak_tau = tau;
        }

        if step == 1 || step % cfg.history_every == 0 || step == n_steps {
            let uz = eps_zz * cfg.half_height;
            println!(
                "HISTORY step={step} t={t:.8e} tau={tau:.8} p_center={p_center:.8e} \
                 p_center_norm={center_ratio:.8} uz={uz:.8e} fs_res={step_fs_res:.3e} \
                 load_err={step_load_err:.3e}"
            );
        }

        while next_snap < snapshots.len()
            && tau + 0.5 * c_diff * dt / (cfg.half_width * cfg.half_width) >= snapshots[next_snap]
        {
            let target_tau = snapshots[next_snap];
            for &s_idx in &slab.interior {
                let x = slab.x_coords[s_idx];
                let rep = slab.slices[s_idx][0];
                let p_s = poro.pore_pressure[rep];
                let qx_s = poro.fluid_flux[rep][0];
                println!(
                    "PROFILE tau_target={target_tau:.6} tau={tau:.8} x={x:.8} p={p_s:.8e} \
                     p_norm={:.8} ux={:.8e} qx={qx_s:.8e}",
                    p_s / p0_analytic,
                    u_x[s_idx],
                );
            }
            next_snap += 1;
        }
    }

    println!(
        "SUMMARY peak_center_ratio={peak_center_ratio:.8} peak_tau={peak_tau:.8} \
         max_fs_res={max_fs_res:.3e} max_load_err={max_load_err:.3e} \
         p_field_len={} q_field_len={}",
        pressure_field.len(),
        flux_field.len(),
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    Config::load::<MandelConfig>(&mut app, "mandel");
    app.add_resource(MandelDone::default());

    app.add_update_system(
        run_mandel
            .after("peri_poro_build_norm")
            .label("mandel_solve"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
}
