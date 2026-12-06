//! Coupled 1-D Terzaghi consolidation in ordinary state-based peridynamics
//! (`peri_state` + `peri_poro`).
//!
//! A 3-D poroelastic column spans `x in [0, H]` with periodic lateral faces
//! (`y`, `z`, enforcing uniaxial strain `u_y = u_z = 0`), a drained loaded top
//! collar `x in [-delta, 0)` (`p = 0`, constant compressive overburden `sigma_0`),
//! and a rigid impermeable base collar `x in (H, H + delta]` (`u_x = 0`, even
//! pressure reflection `dp/dx = 0` at `x = H`).
//!
//! At `t = 0+`, the overburden `sigma_0` is applied under undrained conditions
//! (`S_eps * p + alpha * theta = 0`), producing uniform initial excess pore
//! pressure `p_0 = (alpha / (M_c * S_uni)) * sigma_0` and undrained settlement
//! `s(0+) = (S_eps / (M_c * S_uni)) * sigma_0 * H`.
//!
//! For `t > 0`, the driver advances coupled quasi-static poroelasticity via a
//! fixed-stress staggered scheme using `peri_state` (LPS mechanics),
//! `peri_poro` (Biot effective stress, nonlocal Darcy flux divergence, fluid
//! flux, and coupling-readable `PorePressureField` / `FluidFluxField`
//! resources), and preconditioned conjugate-gradient mechanical equilibrium.
//!
//! ```bash
//! cargo run --release --example pd_terzaghi_consolidation \
//!   --no-default-features --features precision-double \
//!   -- examples/pd_terzaghi_consolidation/config.toml
//! ```

use peri_core::prelude::*;
use peri_poro::{
    compute_fluid_flux_in_domain, compute_stable_dt, publish_poro_coupling_fields,
    FluidFluxField, PeriPoroAtom, PeriPoroDataPlugin, PorePressureField, PoroConfig,
};
use peri_core::peri_state::{
    compute_dilatation_in_domain, state_force_on_point_in_domain, tag_index_map, PeriStateAtom,
    PeriStateDataPlugin, StateConfig,
};
use peri_core::soil_core::Domain;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct TerzaghiConfig {
    /// Physical column height `H` [m].
    height: f64,
    /// Lattice spacing `dx` [m].
    dx: f64,
    /// Compressive overburden traction `sigma_0` [Pa] applied at `x = 0` (+x direction).
    load: f64,
    /// Target final dimensionless Terzaghi time factor `T_v = c_v * t / H^2`.
    tv_end: f64,
    /// Safety factor on the coupled explicit Darcy stability limit (`<= 0.45`).
    cfl: f64,
    /// Dimensionless time factors `T_v` at which to emit `PROFILE` snapshots.
    snapshot_tvs: Vec<f64>,
    /// Maximum fixed-stress sub-iterations per Darcy step.
    max_fs_iters: usize,
    /// Relative tolerance for fixed-stress pressure convergence.
    fs_tol: f64,
    /// Emit `HISTORY` every `history_every` steps.
    history_every: usize,
}

impl Default for TerzaghiConfig {
    fn default() -> Self {
        Self {
            height: 1.0,
            dx: 1.0 / 24.0,
            load: 1.0e4,
            tv_end: 1.0,
            cfl: 0.35,
            snapshot_tvs: vec![0.05, 0.1, 0.2, 0.4, 0.8, 1.0],
            max_fs_iters: 12,
            fs_tol: 1.0e-6,
            history_every: 20,
        }
    }
}

#[derive(Default)]
struct TerzaghiDone(bool);

/// Groups local points into `x`-slices sorted by ascending reference `x`,
/// plus a single-process periodic ghost-to-local map.
struct ColumnSlices {
    /// Reference `x` coordinate of each slice.
    x_coords: Vec<f64>,
    /// Local atom indices belonging to each slice.
    slices: Vec<Vec<usize>>,
    /// Slice indices in the top drained/loaded collar (`x < 0`).
    top_collar: Vec<usize>,
    /// Slice indices in the physical column interior (`0 <= x <= H`).
    interior: Vec<usize>,
    /// Slice indices in the rigid impermeable base collar (`x > H`), paired
    /// with their even-reflection mirror slice inside `interior`.
    base_mirrors: Vec<(usize, usize)>,
    /// `(ghost_idx, local_idx, periodic_offset)` for every ghost row.
    ghosts: Vec<(usize, usize, [f64; 3])>,
    /// Total cross-sectional area `A = L_y * L_z` [m^2].
    area: f64,
}

fn build_slices(atoms: &Atom, pd: &PeriAtom, domain: &Domain, cfg: &TerzaghiConfig) -> ColumnSlices {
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

    let mut top_collar = Vec::new();
    let mut interior = Vec::new();
    let mut base_raw = Vec::new();

    for (s_idx, &x) in x_coords.iter().enumerate() {
        if x < -1.0e-9 * cfg.dx {
            top_collar.push(s_idx);
        } else if x <= cfg.height + 1.0e-9 * cfg.dx {
            interior.push(s_idx);
        } else {
            base_raw.push(s_idx);
        }
    }

    // Even reflection across x = H: a base-collar slice at x = H + d mirrors the
    // interior slice closest to x = H - d.
    let mut base_mirrors = Vec::with_capacity(base_raw.len());
    for s_idx in base_raw {
        let x_target = 2.0 * cfg.height - x_coords[s_idx];
        let mut best_mirror = *interior.last().expect("interior slices must exist");
        let mut best_dist = f64::INFINITY;
        for &m_idx in &interior {
            let d = (x_coords[m_idx] - x_target).abs();
            if d < best_dist {
                best_dist = d;
                best_mirror = m_idx;
            }
        }
        base_mirrors.push((s_idx, best_mirror));
    }

    // Map each ghost row back to its owning local atom (by tag) and record its
    // initial periodic shift so single-process periodic ghosts stay synchronized.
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

    let area = domain.size[1] * domain.size[2];
    ColumnSlices {
        x_coords,
        slices,
        top_collar,
        interior,
        base_mirrors,
        ghosts,
        area,
    }
}

/// Synchronizes periodic ghost positions from local positions.
fn sync_ghost_positions(cols: &ColumnSlices, atoms: &mut Atom) {
    for &(g, l, offset) in &cols.ghosts {
        atoms.pos[g][0] = f64::from(atoms.pos[l][0]) + offset[0];
        atoms.pos[g][1] = f64::from(atoms.pos[l][1]) + offset[1];
        atoms.pos[g][2] = f64::from(atoms.pos[l][2]) + offset[2];
    }
}

/// Synchronizes periodic ghost `theta` from local `theta`.
fn sync_ghost_theta(cols: &ColumnSlices, st: &mut PeriStateAtom) {
    for &(g, l, _) in &cols.ghosts {
        st.theta[g] = st.theta[l];
    }
}

/// Synchronizes periodic ghost pore pressure and mobility from local rows.
fn sync_ghost_poro(cols: &ColumnSlices, poro: &mut PeriPoroAtom) {
    for &(g, l, _) in &cols.ghosts {
        poro.pore_pressure[g] = poro.pore_pressure[l];
        poro.mobility[g] = poro.mobility[l];
    }
}

/// Evaluates dilatation `theta` on a single representative point `i` using the
/// exact `peri_state` formula (with periodic minimum-image wrapping).
#[allow(clippy::too_many_arguments)]
fn dilatation_on_point_in_domain(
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
        let mut d = [
            f64::from(atoms.pos[j][0]) - f64::from(xi[0]),
            f64::from(atoms.pos[j][1]) - f64::from(xi[1]),
            f64::from(atoms.pos[j][2]) - f64::from(xi[2]),
        ];
        for k in 0..3 {
            if pflags[k] && box_size[k] > 0.0 {
                d[k] -= box_size[k] * (d[k] / box_size[k]).round();
            }
        }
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

/// Applies per-slice axial displacements `u_slice` to `atoms.pos` (keeping
/// `u_y = u_z = 0` and clamping base collar slices to `u_x = 0`), then updates
/// `PeriStateAtom::theta` (fast representative evaluation across periodic slices,
/// or full-lattice `peri_state::compute_dilatation_in_domain` when `full_lattice` is true).
#[allow(clippy::too_many_arguments)]
fn set_displacement_and_dilatation(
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
    for (s_idx, indices) in cols.slices.iter().enumerate() {
        let ux = u_slice[s_idx];
        for &i in indices {
            atoms.pos[i][0] = pd.ref_pos[i][0] + ux;
            atoms.pos[i][1] = pd.ref_pos[i][1];
            atoms.pos[i][2] = pd.ref_pos[i][2];
        }
    }
    sync_ghost_positions(cols, atoms);
    if full_lattice {
        compute_dilatation_in_domain(atoms, pd, st, bond_store, table, state_cfg, domain, map);
    } else {
        for indices in &cols.slices {
            let rep = indices[0];
            let th = dilatation_on_point_in_domain(
                rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
            );
            for &i in indices {
                st.theta[i] = th;
            }
        }
    }
    sync_ghost_theta(cols, st);
}

/// Evaluates the slice-summed LPS elastic axial force `F_LPS(u)` for each slice
/// using `peri_state::state_force_on_point_in_domain`.
#[allow(clippy::too_many_arguments)]
fn eval_lps_slice_force(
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
    set_displacement_and_dilatation(
        u_slice, cols, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
    );
    for (s_idx, indices) in cols.slices.iter().enumerate() {
        if !free_mask[s_idx] {
            out_force[s_idx] = 0.0;
            continue;
        }
        // All points in a periodic (y, z) slice are translationally identical;
        // evaluate on the representative point and scale by slice multiplicity.
        let rep = indices[0];
        let f = state_force_on_point_in_domain(
            rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
        );
        out_force[s_idx] = f[0] * (indices.len() as f64);
    }
}

/// Precomputed dense LU factorization of the exact discrete `peri_state` LPS
/// axial stiffness matrix `K` (assembled once via `state_force_on_point_in_domain`
/// on unit slice displacements) for fast, exact small-strain mechanical
/// equilibrium solves.
struct SliceStiffnessSolver {
    free_indices: Vec<usize>,
    lu: Vec<Vec<f64>>,
    piv: Vec<usize>,
}

impl SliceStiffnessSolver {
    #[allow(clippy::too_many_arguments)]
    fn assemble(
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
        let ns = cols.slices.len();
        let free_indices: Vec<usize> = (0..ns).filter(|&s| free_mask[s]).collect();
        let nf = free_indices.len();
        let eps = 1.0e-7 * cols.x_coords.last().copied().unwrap_or(1.0).abs().max(1.0);

        let mut u_probe = vec![0.0; ns];
        let mut f_plus = vec![0.0; ns];
        let mut f_minus = vec![0.0; ns];
        let mut a = vec![vec![0.0; nf]; nf];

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
                a[row_i][col_j] = -(f_plus[s_i] - f_minus[s_i]) / (2.0 * eps);
            }
            u_probe[s_j] = 0.0;
        }
        // Reset atoms to reference configuration.
        set_displacement_and_dilatation(
            &u_probe, cols, atoms, pd, st, bond_store, table, state_cfg, domain, map, false,
        );

        // Partial-pivoting LU factorization.
        let mut piv: Vec<usize> = (0..nf).collect();
        for k in 0..nf {
            let mut max_row = k;
            let mut max_val = a[k][k].abs();
            for i in (k + 1)..nf {
                let v = a[i][k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            assert!(max_val > 1.0e-30, "singular slice stiffness matrix at row {k}");
            if max_row != k {
                a.swap(k, max_row);
                piv.swap(k, max_row);
            }
            let pivot = a[k][k];
            for i in (k + 1)..nf {
                let factor = a[i][k] / pivot;
                a[i][k] = factor;
                for j in (k + 1)..nf {
                    a[i][j] -= factor * a[k][j];
                }
            }
        }

        Self {
            free_indices,
            lu: a,
            piv,
        }
    }

    fn solve(&self, rhs_slice: &[f64], u_slice: &mut [f64]) {
        let nf = self.free_indices.len();
        let mut y = vec![0.0; nf];
        for i in 0..nf {
            y[i] = rhs_slice[self.free_indices[self.piv[i]]];
            for j in 0..i {
                y[i] -= self.lu[i][j] * y[j];
            }
        }
        let mut x = vec![0.0; nf];
        for i in (0..nf).rev() {
            let mut sum = y[i];
            for j in (i + 1)..nf {
                sum -= self.lu[i][j] * x[j];
            }
            x[i] = sum / self.lu[i][i];
        }
        u_slice.fill(0.0);
        for (k, &s_idx) in self.free_indices.iter().enumerate() {
            u_slice[s_idx] = x[k];
        }
    }
}

/// Solves mechanical equilibrium `F_LPS(u) + F_poro(p) + F_ext = 0` using the
/// precomputed discrete `peri_state` stiffness solver, updates `atoms.pos` and
/// `PeriStateAtom::theta`, and optionally verifies the exact nonlinear
/// `peri_state` force residual.
#[allow(clippy::too_many_arguments)]
fn solve_mechanical_equilibrium(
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
) -> f64 {
    let ns = cols.slices.len();

    // Evaluate Biot pore-pressure force on representative point per slice
    // (scaled by slice multiplicity; periodic y/z slices are identical).
    let mut rhs = vec![0.0; ns];
    let mut rhs_norm_sq = 0.0;
    for (s_idx, indices) in cols.slices.iter().enumerate() {
        if !free_mask[s_idx] {
            continue;
        }
        let rep = indices[0];
        let f_p = peri_poro::poro_force_on_point_in_domain(
            rep, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, domain, map,
        );
        rhs[s_idx] = f_ext_slice[s_idx] + f_p[0] * (indices.len() as f64);
        rhs_norm_sq += rhs[s_idx] * rhs[s_idx];
    }

    solver.solve(&rhs, u_slice);
    set_displacement_and_dilatation(
        u_slice, cols, atoms, pd, st, bond_store, table, state_cfg, domain, map, verify_residual,
    );

    if !verify_residual {
        return 0.0;
    }

    let mut f_lps = vec![0.0; ns];
    for (s_idx, indices) in cols.slices.iter().enumerate() {
        if !free_mask[s_idx] {
            continue;
        }
        let rep = indices[0];
        let f = state_force_on_point_in_domain(
            rep, atoms, pd, st, bond_store, table, state_cfg, domain, map,
        );
        f_lps[s_idx] = f[0] * (indices.len() as f64);
    }
    let mut res_sq = 0.0;
    for s_idx in 0..ns {
        if free_mask[s_idx] {
            let diff = rhs[s_idx] + f_lps[s_idx];
            res_sq += diff * diff;
        }
    }
    res_sq.sqrt() / rhs_norm_sq.sqrt().max(1.0e-30)
}

/// Applies hydraulic boundary conditions to `PeriPoroAtom::pore_pressure`:
/// - `p = 0` in the top drained collar (`x < 0`),
/// - even reflection `p(H + s) = p(H - s)` in the impermeable base collar (`x > H`).
fn apply_hydraulic_bcs(cols: &ColumnSlices, poro: &mut PeriPoroAtom) {
    for &s_idx in &cols.top_collar {
        for &i in &cols.slices[s_idx] {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 1.0;
        }
    }
    for &(base_s, mirror_s) in &cols.base_mirrors {
        let p_mirror = poro.pore_pressure[cols.slices[mirror_s][0]];
        for &i in &cols.slices[base_s] {
            poro.pore_pressure[i] = p_mirror;
            poro.fixed_pressure[i] = 1.0;
        }
    }
    sync_ghost_poro(cols, poro);
}

/// Returns the average dilatation of slice `s_idx`.
fn slice_theta(s_idx: usize, cols: &ColumnSlices, st: &PeriStateAtom) -> f64 {
    let indices = &cols.slices[s_idx];
    let sum: f64 = indices.iter().map(|&i| st.theta[i]).sum();
    sum / (indices.len() as f64)
}

/// Returns the average pore pressure of slice `s_idx`.
fn slice_pressure(s_idx: usize, cols: &ColumnSlices, poro: &PeriPoroAtom) -> f64 {
    let indices = &cols.slices[s_idx];
    let sum: f64 = indices.iter().map(|&i| poro.pore_pressure[i]).sum();
    sum / (indices.len() as f64)
}

#[allow(clippy::too_many_arguments)]
fn run_terzaghi_consolidation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<TerzaghiConfig>,
    domain: Res<Domain>,
    mut pressure_field: ResMut<PorePressureField>,
    mut flux_field: ResMut<FluidFluxField>,
    mut done: ResMut<TerzaghiDone>,
) {
    if done.0 {
        return;
    }
    done.0 = true;

    let bond_store = registry.expect::<BondStore>("terzaghi");
    let pd = registry.expect::<PeriAtom>("terzaghi");
    let mut st = registry.expect_mut::<PeriStateAtom>("terzaghi");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("terzaghi");
    let map = tag_index_map(&atoms);

    let cols = build_slices(&atoms, &pd, &domain, &cfg);
    let ns = cols.slices.len();

    // Mechanical material properties from the first material in table.
    let mat = &table.materials[0];
    let k_bulk = mat.bulk_modulus;
    let g_shear = mat.shear_modulus;
    let m_constrained = k_bulk + (4.0 / 3.0) * g_shear;
    let alpha = poro_cfg.biot_alpha;
    let s_eps = poro_cfg.storage;
    let s_uni = s_eps + (alpha * alpha) / m_constrained;
    let k0 = poro_cfg.permeability.eval(0.0);
    let c_v = (k0 / poro_cfg.viscosity) / s_uni;
    let p0_analytic = (alpha / (m_constrained * s_uni)) * cfg.load;
    let s0_analytic = (s_eps / (m_constrained * s_uni)) * cfg.load * cfg.height;
    let s_inf_analytic = (cfg.load / m_constrained) * cfg.height;

    // Free mechanical slices: top collar + interior (base collar is clamped u_x = 0).
    let mut free_mask = vec![false; ns];
    for &s_idx in &cols.top_collar {
        free_mask[s_idx] = true;
    }
    for &s_idx in &cols.interior {
        free_mask[s_idx] = true;
    }

    // External overburden force distributed uniformly over the top collar so
    // total axial force / area == +sigma_0 pushing into the column (+x).
    let mut f_ext_slice = vec![0.0; ns];
    let n_top = cols.top_collar.len() as f64;
    let total_load_force = cfg.load * cols.area;
    for &s_idx in &cols.top_collar {
        f_ext_slice[s_idx] = total_load_force / n_top;
    }

    // Assemble the exact discrete `peri_state` LPS axial stiffness matrix once.
    let stiffness = SliceStiffnessSolver::assemble(
        &free_mask,
        &cols,
        &mut atoms,
        &pd,
        &mut st,
        &bond_store,
        &table,
        &state_cfg,
        &domain,
        &map,
    );

    // Step 0: Undrained instantaneous loading at t = 0+.
    // Solve coupled undrained equilibrium:
    //   F_LPS(u) + F_poro(p) + F_ext = 0,
    //   S_eps * p + alpha * theta = 0  in interior (and base mirror),
    //   p = 0                          in top drained collar.
    let mut u_slice = vec![0.0; ns];
    for &s_idx in &cols.interior {
        for &i in &cols.slices[s_idx] {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 0.0;
        }
    }
    apply_hydraulic_bcs(&cols, &mut poro);

    // Solve undrained state (0+): fixed-stress iterations with zero drainage flux.
    let mut undrained_fs_res = 0.0;
    for _ in 0..cfg.max_fs_iters {
        solve_mechanical_equilibrium(
            &stiffness,
            &mut u_slice,
            &f_ext_slice,
            &free_mask,
            &cols,
            &mut atoms,
            &pd,
            &mut st,
            &poro,
            &bond_store,
            &table,
            &state_cfg,
            &poro_cfg,
            &domain,
            &map,
            false,
        );
        let mut max_dp = 0.0f64;
        for &s_idx in &cols.interior {
            let theta_s = slice_theta(s_idx, &cols, &st);
            let p_old = slice_pressure(s_idx, &cols, &poro);
            let resid = -(s_eps * p_old + alpha * theta_s);
            let dp = resid / s_uni;
            let p_new = p_old + dp;
            for &i in &cols.slices[s_idx] {
                poro.pore_pressure[i] = p_new;
            }
            max_dp = max_dp.max(dp.abs());
        }
        apply_hydraulic_bcs(&cols, &mut poro);
        undrained_fs_res = max_dp / p0_analytic.max(1.0);
        if undrained_fs_res <= cfg.fs_tol {
            break;
        }
    }
    // Re-equilibrate mechanics at converged undrained pressure and verify exact force residual.
    let cg0_res = solve_mechanical_equilibrium(
        &stiffness,
        &mut u_slice,
        &f_ext_slice,
        &free_mask,
        &cols,
        &mut atoms,
        &pd,
        &mut st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &domain,
        &map,
        true,
    );

    // Measure initial undrained response at t = 0+.
    let top_surface_slice = cols.interior[0];
    let base_surface_slice = *cols.interior.last().unwrap();
    let s0_sim = u_slice[top_surface_slice];
    let mid_interior_slice = cols.interior[cols.interior.len() / 2];
    let p0_sim = slice_pressure(mid_interior_slice, &cols, &poro);

    // Compute coupled explicit stability limit and step size.
    let dt_crit_rigid = compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
    let dt_crit_coupled = dt_crit_rigid * (s_uni / s_eps);
    let t_end = cfg.tv_end * cfg.height * cfg.height / c_v;
    let dt_target = cfg.cfl * dt_crit_coupled;
    let n_steps = (t_end / dt_target).ceil().max(1.0) as usize;
    let dt = t_end / (n_steps as f64);

    println!(
        "CONFIG height={:.6} dx={:.8} delta={:.8} m={:.4} n_slices={} n_interior={} n_atoms={} \
         E={:.6e} nu={:.4} M_c={:.6e} alpha={:.4} S_eps={:.6e} S_uni={:.6e} c_v={:.6e} \
         load={:.6e} p0_analytic={:.6e} p0_sim={:.6e} s0_analytic={:.6e} s0_sim={:.6e} \
         s_inf_analytic={:.6e} dt_crit_rigid={:.6e} dt_crit_coupled={:.6e} dt={:.6e} \
         n_steps={} cg0_res={:.3e} undrained_fs_res={:.3e}",
        cfg.height,
        cfg.dx,
        table.horizon,
        table.horizon / cfg.dx,
        ns,
        cols.interior.len(),
        atoms.nlocal(),
        mat.youngs_mod,
        mat.poisson_ratio,
        m_constrained,
        alpha,
        s_eps,
        s_uni,
        c_v,
        cfg.load,
        p0_analytic,
        p0_sim,
        s0_analytic,
        s0_sim,
        s_inf_analytic,
        dt_crit_rigid,
        dt_crit_coupled,
        dt,
        n_steps,
        cg0_res,
        undrained_fs_res,
    );

    // Sort snapshot T_v targets.
    let mut snapshots = cfg.snapshot_tvs.clone();
    snapshots.sort_by(|a, b| a.total_cmp(b));
    let mut next_snap = 0usize;

    let mut max_cg_res = cg0_res;
    let mut max_fs_res = undrained_fs_res;
    let mut max_transverse_rel = 0.0f64;

    let mut p_prev = vec![0.0; ns];
    let mut theta_prev = vec![0.0; ns];
    let mut flux_div_n = vec![0.0; ns];

    // Time-stepping loop for t > 0.
    for step in 1..=n_steps {
        let t = (step as f64) * dt;
        let tv = c_v * t / (cfg.height * cfg.height);

        // 1. Evaluate explicit nonlocal Darcy flux divergence at t^n.
        // Fast representative evaluation per periodic slice; full-lattice
        // `compute_fluid_flux_in_domain` is invoked at history & snapshot steps.
        let need_full = step == 1
            || step % cfg.history_every == 0
            || step == n_steps
            || (next_snap < snapshots.len()
                && tv + 0.5 * c_v * dt / (cfg.height * cfg.height) >= snapshots[next_snap]);
        if need_full {
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            for &s_idx in &cols.interior {
                let indices = &cols.slices[s_idx];
                p_prev[s_idx] = slice_pressure(s_idx, &cols, &poro);
                theta_prev[s_idx] = slice_theta(s_idx, &cols, &st);
                let div_sum: f64 = indices.iter().map(|&i| poro.flux_divergence[i]).sum();
                flux_div_n[s_idx] = div_sum / (indices.len() as f64);
            }
        } else {
            let delta = table.horizon;
            let mut fam: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);
            for &s_idx in &cols.interior {
                let rep = cols.slices[s_idx][0];
                let c_i = poro.mobility[rep];
                let p_i = poro.pore_pressure[rep];
                p_prev[s_idx] = p_i;
                theta_prev[s_idx] = st.theta[rep];
                fam.clear();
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
                    fam.push((c_ij, poro.pore_pressure[j], r0, frac * v_j));
                }
                flux_div_n[s_idx] = peri_poro::darcy::flux_divergence(p_i, &fam);
            }
        }

        // 2. Fixed-stress coupled sub-iterations for step n -> n+1.
        let mut step_fs_res = 0.0;
        let mut step_cg_res = 0.0;
        for fs_iter in 0..cfg.max_fs_iters {
            let mut max_dp = 0.0f64;
            for &s_idx in &cols.interior {
                let p_k = slice_pressure(s_idx, &cols, &poro);
                let theta_k = slice_theta(s_idx, &cols, &st);
                let resid = dt * flux_div_n[s_idx]
                    - s_eps * (p_k - p_prev[s_idx])
                    - alpha * (theta_k - theta_prev[s_idx]);
                let dp = resid / s_uni;
                let p_new = p_k + dp;
                for &i in &cols.slices[s_idx] {
                    poro.pore_pressure[i] = p_new;
                    poro.pressure_rate[i] = (p_new - p_prev[s_idx]) / dt;
                }
                max_dp = max_dp.max(dp.abs());
            }
            apply_hydraulic_bcs(&cols, &mut poro);

            let check_res = step == 1 || step % cfg.history_every == 0 || step == n_steps;
            let cg_res = solve_mechanical_equilibrium(
                &stiffness,
                &mut u_slice,
                &f_ext_slice,
                &free_mask,
                &cols,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &domain,
                &map,
                check_res && fs_iter + 1 == cfg.max_fs_iters,
            );
            step_cg_res = cg_res;
            step_fs_res = max_dp / p0_analytic.max(1.0);
            if fs_iter > 0 && step_fs_res <= cfg.fs_tol {
                if check_res {
                    step_cg_res = solve_mechanical_equilibrium(
                        &stiffness,
                        &mut u_slice,
                        &f_ext_slice,
                        &free_mask,
                        &cols,
                        &mut atoms,
                        &pd,
                        &mut st,
                        &poro,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &poro_cfg,
                        &domain,
                        &map,
                        true,
                    );
                }
                break;
            }
        }

        max_cg_res = max_cg_res.max(step_cg_res);
        max_fs_res = max_fs_res.max(step_fs_res);

        // Publish coupling-readable resources at history/snapshot/final steps.
        if need_full {
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            publish_poro_coupling_fields(&atoms, &pd, &poro, &mut pressure_field, &mut flux_field);
        }

        if step == 1 || step % cfg.history_every == 0 || step == n_steps {
            let s_top = u_slice[top_surface_slice];
            let p_base = slice_pressure(base_surface_slice, &cols, &poro);
            let p_mean_int: f64 = cols
                .interior
                .iter()
                .map(|&s_idx| slice_pressure(s_idx, &cols, &poro))
                .sum::<f64>()
                / (cols.interior.len() as f64);
            let q_top = flux_field.flux[cols.slices[top_surface_slice][0]][0];
            let u_deg_p = 1.0 - p_mean_int / p0_analytic;
            let u_deg_s = (s_top - s0_sim) / (s_inf_analytic - s0_analytic);
            println!(
                "HISTORY step={step} t={t:.8e} tv={tv:.8} s_top={s_top:.8e} \
                 p_base={p_base:.8e} p_mean={p_mean_int:.8e} U_p={u_deg_p:.8} \
                 U_s={u_deg_s:.8} q_top={q_top:.8e} fs_res={step_fs_res:.3e} cg_res={step_cg_res:.3e}"
            );
        }

        while next_snap < snapshots.len() && tv + 0.5 * c_v * dt / (cfg.height * cfg.height) >= snapshots[next_snap] {
            let target_tv = snapshots[next_snap];
            for &s_idx in &cols.interior {
                let x = cols.x_coords[s_idx];
                let p_s = slice_pressure(s_idx, &cols, &poro);
                let qx_s = poro.fluid_flux[cols.slices[s_idx][0]][0];
                let th_s = slice_theta(s_idx, &cols, &st);
                let ux_s = u_slice[s_idx];
                // Check transverse uniformity across the slice
                let mut p_min = f64::INFINITY;
                let mut p_max = f64::NEG_INFINITY;
                for &i in &cols.slices[s_idx] {
                    p_min = p_min.min(poro.pore_pressure[i]);
                    p_max = p_max.max(poro.pore_pressure[i]);
                }
                max_transverse_rel = max_transverse_rel.max((p_max - p_min) / p0_analytic.max(1.0));
                println!(
                    "PROFILE tv_target={target_tv:.6} tv={tv:.8} x={x:.8} p={p_s:.8e} \
                     p_norm={:.8} ux={ux_s:.8e} theta={th_s:.8e} qx={qx_s:.8e}",
                    p_s / p0_analytic,
                );
            }
            next_snap += 1;
        }
    }

    println!(
        "SUMMARY max_fs_res={max_fs_res:.3e} max_cg_res={max_cg_res:.3e} \
         max_transverse_rel={max_transverse_rel:.3e} p_field_len={} q_field_len={} \
         q_max_final={:.6e}",
        pressure_field.len(),
        flux_field.len(),
        flux_field.max_flux_magnitude(),
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    Config::load::<TerzaghiConfig>(&mut app, "terzaghi");
    app.add_resource(TerzaghiDone::default());

    app.add_update_system(
        run_terzaghi_consolidation
            .after("peri_poro_build_norm")
            .label("terzaghi_solve"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
}
