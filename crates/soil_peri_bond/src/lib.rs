//! # soil_peri_bond — Bond-based peridynamics
//!
//! Bond-based peridynamics (PD) on the SOIL substrate. Each material point
//! bonds, once and for all in the **reference configuration**, to every other
//! point inside the horizon δ. Those bonds are stored in SOIL's
//! [`BondStore`] (partner addressed by global tag, so the
//! family survives migration and ghost exchange). Every step, each point sums a
//! pairwise force over its surviving bonds; a bond whose stretch exceeds the
//! critical stretch breaks irreversibly, and the fraction of broken bonds is the
//! point's **damage**.
//!
//! ## Force model
//!
//! For a bond with reference length `|ξ| = r₀` and current length `|y|`, the
//! stretch is `s = (|y| − r₀) / r₀`. The pairwise force *density* is
//! `f = c · s · ŷ`, with constant micromodulus `c = 18K/(πδ⁴)`. Discretised
//! over point volumes with optional horizon partial-volume factor `w_j`
//! ([`PartialVolumeScheme`]), the force on point `i` is
//!
//! ```text
//! F_i = V_i · Σ_j  c · s · (y_j − y_i)/|y_j − y_i| · w_j · V_j
//! ```
//!
//! where `w_j = 1` under [`PartialVolumeScheme::None`] (default) and
//! `w_j = clamp((δ + Δx/2 − r₀)/Δx, 0, 1)` under [`PartialVolumeScheme::Linear`]
//! (Seleson 2014). The force is applied to point `i` only — every point
//! independently accumulates the force *on itself* from each of its bonds. This
//! avoids any Newton's-third-law / reverse-communication bookkeeping and is
//! embarrassingly parallel: a bond `i–j` is evaluated twice (once by `i`, once
//! by `j`), each endpoint using the same ghost-synchronised geometry, so
//! breakage stays consistent without communication.
//!
//! ## Breakage state
//!
//! A broken bond is flagged in place by setting its [`BondEntry::bond_type`] to
//! [`BOND_BROKEN`]; the initial bond count (the damage denominator) is stored as
//! the [`PeriAtom::n0`](soil_peri_atom::PeriAtom) column. Both live in registered
//! `AtomData`, so they are permuted and migrated *with* the atoms by the
//! substrate — no side resource to fall out of sync when SOIL spatially sorts
//! or migrates points.
//!
//! ## Status
//!
//! Family construction ([`build_families`]) walks SOIL's binned neighbour/halo
//! data in the reference configuration. Partners are recorded by global tag, so
//! bonds can cross MPI rank boundaries while the [`BondStore`] still migrates
//! and restarts with the owning atom.

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;

pub use soil_peri_atom::{cell_spacing, cell_spacing_for_dim, PartialVolumeScheme};
use soil_peri_atom::{FamilyQuadrature, ImageCheck, PeriAtom, PeriMaterialTable};
use soil_core::{
    Atom, AtomDataRegistry, BondEntry, BondStore, CommResource, Config, Domain, Neighbor,
    ParticleSimScheduleSet,
};

fn default_partial_volume_none() -> PartialVolumeScheme {
    PartialVolumeScheme::None
}

/// The `[peri_bond]` configuration section.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct BondConfig {
    /// Horizon partial-volume quadrature scheme (`"none"` or `"linear"`).
    ///
    /// Defaults to [`PartialVolumeScheme::None`] (`"none"`) for backward
    /// compatibility with bare bond-based families (`r <= delta`, weight `1.0`).
    /// Setting `"linear"` applies the one-point partial-volume weight
    /// `(delta + dx/2 - r) / dx` clamped to `[0, 1]` on neighbour cells
    /// straddling the horizon (Seleson 2014), extending the family search
    /// radius to `delta + dx/2`, where `dx = V^{1/dim}`.
    #[serde(default = "default_partial_volume_none")]
    pub partial_volume: PartialVolumeScheme,
    /// Spatial dimension `dim` (`2` or `3`; default `3`; `1` without forces) used to recover
    /// cell spacing `dx = V^{1/dim}` from per-point cell volume `V` when
    /// `partial_volume = "linear"`.
    #[serde(
        default = "soil_peri_atom::default_dim",
        deserialize_with = "soil_peri_atom::deserialize_dim"
    )]
    pub dim: usize,
}

impl Default for BondConfig {
    fn default() -> Self {
        Self {
            partial_volume: PartialVolumeScheme::None,
            dim: 3,
        }
    }
}

/// `bond_type` value marking an intact bond.
pub const BOND_INTACT: u32 = 0;
/// `bond_type` value marking a broken bond (set in place when the bond fails).
pub const BOND_BROKEN: u32 = 1;

/// Marker resource inserted by a coupled force plugin (such as
/// `soil_peri_thermal::PeriBondThermoMechPlugin`) when it replaces
/// [`bond_based_force`] with a single-pass coupled force and mechanical-stretch
/// critical-stretch breakage system.
///
/// When this resource is present in the [`App`], [`bond_based_force`] yields
/// without modifying forces, bond breakage state, or damage, avoiding both
/// double-counted elastic forces and premature/missed breakage on geometric
/// stretch `s` instead of mechanical stretch `s_mech = s - s_inel`.
#[derive(Debug, Default, Clone, Copy)]
pub struct BondForceCoupledOverride;

/// Reusable flat tag-to-index lookup table for allocation-free steady-state
/// bond-force sweeps.
#[derive(Default)]
pub struct BondTagIndex {
    table: Vec<i32>,
}

impl BondTagIndex {
    /// Rebuilds the tag-to-index mapping in place for all current local and
    /// ghost rows, reusing the backing buffer.
    pub fn rebuild(&mut self, atoms: &Atom) {
        let ntotal = atoms.len();
        let mut max_tag = 0u32;
        for idx in 0..ntotal {
            max_tag = max_tag.max(atoms.tag[idx]);
        }
        let needed = if ntotal == 0 { 0 } else { max_tag as usize + 1 };
        if self.table.len() < needed {
            self.table.resize(needed, -1);
        }
        self.table.fill(-1);
        for idx in 0..ntotal {
            self.table[atoms.tag[idx] as usize] = idx as i32;
        }
    }

    #[inline]
    pub fn get(&self, tag: u32) -> Option<usize> {
        match self.table.get(tag as usize) {
            Some(&i) if i >= 0 => Some(i as usize),
            _ => None,
        }
    }
}

/// Bond-based peridynamics: builds the reference-config family and integrates
/// the constant-micromodulus bond force with critical-stretch breakage.
pub struct BondBasedPlugin;

impl Plugin for BondBasedPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_bond_forces"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Bond-based peridynamics options
[peri_bond]
partial_volume = "none""#,
        )
    }

    fn build(&self, app: &mut App) {
        // Registers BondStore into the AtomDataRegistry if another PD tier has
        // not already done so.
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        if app.get_resource_ref::<BondConfig>().is_none() {
            Config::load::<BondConfig>(app, "peri_bond");
        }
        let dim = app.get_resource_ref::<BondConfig>().map_or(3, |c| c.dim);
        soil_peri_atom::declare_mechanics(app, "peri_bond", dim);

        app.add_update_system(
            build_families.label("peri_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(bond_based_force, ParticleSimScheduleSet::Force);
    }
}

/// Setup system: forms the peridynamic family in the reference configuration.
///
/// For every local point, scans SOIL's binned neighbour/halo data for points
/// within the horizon, pushes a [`BondEntry`] addressed by global partner tag,
/// and records the point's initial bond count in
/// [`PeriAtom::n0`](soil_peri_atom::PeriAtom). Cross-rank partners are stored only in
/// the local endpoint's list; the partner rank builds the reciprocal endpoint
/// from its own halo.
pub fn build_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut table: ResMut<PeriMaterialTable>,
    bond_cfg: Option<Res<BondConfig>>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("build_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_families");
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reduction for family-count reporting, even when some ranks own
    // zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    let (partial_volume, dim) = bond_cfg
        .as_deref()
        .map_or((PartialVolumeScheme::None, 3), |c| (c.partial_volume, c.dim));
    table.record_family(partial_volume, dim);
    let local_built = if pd.n0.iter().take(nlocal).any(|&n| n > 0.0) {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_sum_f64(local_built) > 0.0 {
        return;
    }
    let local_ready = if nlocal == 0
        || (!neighbor.bin_start.is_empty() && !neighbor.bin_sorted_atoms.is_empty())
    {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_min_f64(local_ready) < 0.5 {
        return;
    }

    let family = FamilyQuadrature {
        partial_volume,
        dim,
    };
    let mut images = ImageCheck::new(&domain, table.horizon, family);
    let nbonds = construct_families_from_neighbor_bins_with_scheme(
        &atoms,
        &mut bond_store,
        &mut pd,
        &neighbor,
        &domain,
        table.horizon,
        partial_volume,
        dim,
        &mut images,
    );
    images.finish(&comm);

    let total = comm.all_reduce_sum_f64(nbonds as f64) as u64;
    if comm.rank() == 0 {
        println!(
            "BondBased: formed {total} peridynamic family entries (reference configuration; partial_volume={partial_volume:?} dim={dim})"
        );
    }
}

#[cfg(test)]
fn construct_families_from_neighbor_bins(
    atoms: &Atom,
    bond_store: &mut BondStore,
    pd: &mut PeriAtom,
    neighbor: &Neighbor,
    domain: &Domain,
    horizon: f64,
) -> u64 {
    construct_families_from_neighbor_bins_with_scheme(
        atoms,
        bond_store,
        pd,
        neighbor,
        domain,
        horizon,
        PartialVolumeScheme::None,
        3,
        &mut ImageCheck::new(
            domain,
            horizon,
            FamilyQuadrature {
                partial_volume: PartialVolumeScheme::None,
                dim: 3,
            },
        ),
    )
}

#[allow(clippy::too_many_arguments)]
fn construct_families_from_neighbor_bins_with_scheme(
    atoms: &Atom,
    bond_store: &mut BondStore,
    pd: &mut PeriAtom,
    neighbor: &Neighbor,
    domain: &Domain,
    horizon: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    images: &mut ImageCheck,
) -> u64 {
    let nlocal = atoms.nlocal() as usize;
    let total = atoms.len();

    // `BondStore` is a registered `AtomData`, so SOIL keeps exactly one row per
    // particle (locals *and* ghosts) through every insertion, migration and
    // ghost rebuild. Dropping or re-sizing those rows here would break the
    // parallel-row invariant that `ParticleStore` enforces on the next
    // structural operation. So only grow (a no-op in a live run, needed by the
    // unit tests that call this with a bare store) and clear the *contents* of
    // the local rows this pass rebuilds.
    while bond_store.bonds.len() < total {
        bond_store.bonds.push(Vec::new());
    }
    for list in bond_store.bonds.iter_mut().take(nlocal) {
        list.clear();
    }

    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let mut family_entries = 0u64;

    for i in 0..nlocal {
        let mut seen: HashSet<u32> = HashSet::new();
        let my_cell = match neighbor.bin_atom_cell.get(i) {
            Some(&cell) => cell as usize,
            None => continue,
        };
        let search = partial_volume.search_radius_for_volume(horizon, pd.volume[i], dim);
        let search_sq = search * search;
        images.visit([0.0; 3], pd.volume[i]);

        scan_family_cell(
            i,
            my_cell,
            atoms,
            pd,
            bond_store,
            &mut seen,
            neighbor,
            horizon,
            search_sq,
            partial_volume,
            dim,
            pflags,
            box_size,
            images,
            &mut family_entries,
        );

        for &raw_offset in &neighbor.bin_stencil {
            if raw_offset == 0 {
                continue;
            }
            for offset in [raw_offset, -raw_offset] {
                let Some(cell) = (my_cell as i32).checked_add(offset) else {
                    continue;
                };
                if cell < 0 {
                    continue;
                }
                let cell = cell as usize;
                if cell + 1 >= neighbor.bin_start.len() {
                    continue;
                }
                scan_family_cell(
                    i,
                    cell,
                    atoms,
                    pd,
                    bond_store,
                    &mut seen,
                    neighbor,
                    horizon,
                    search_sq,
                    partial_volume,
                    dim,
                    pflags,
                    box_size,
                    images,
                    &mut family_entries,
                );
            }
        }

        pd.n0[i] = bond_store.bonds[i].len() as f64;
    }

    debug_assert!(bond_store.bonds.len() >= nlocal);
    debug_assert!(total >= nlocal);
    family_entries
}

#[allow(clippy::too_many_arguments)]
fn scan_family_cell(
    i: usize,
    cell: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &mut BondStore,
    seen: &mut HashSet<u32>,
    neighbor: &Neighbor,
    horizon: f64,
    search_sq: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    pflags: [bool; 3],
    box_size: [f64; 3],
    images: &mut ImageCheck,
    family_entries: &mut u64,
) {
    let Some(&start) = neighbor.bin_start.get(cell) else {
        return;
    };
    let Some(&end) = neighbor.bin_start.get(cell + 1) else {
        return;
    };

    let xi = atoms.pos[i];
    let my_tag = atoms.tag[i];
    for m in start as usize..end as usize {
        let Some(&j_u32) = neighbor.bin_sorted_atoms.get(m) else {
            continue;
        };
        let j = j_u32 as usize;
        if j == i || j >= atoms.len() {
            continue;
        }
        let tag = atoms.tag[j];
        if tag == my_tag || !seen.insert(tag) {
            continue;
        }

        let mut d = [
            atoms.pos[j][0] - xi[0],
            atoms.pos[j][1] - xi[1],
            atoms.pos[j][2] - xi[2],
        ];
        for k in 0..3 {
            if pflags[k] && box_size[k] > 0.0 {
                d[k] -= box_size[k] * (d[k] / box_size[k]).round();
            }
        }
        let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
        if r2 > 0.0 && r2 <= search_sq {
            images.visit(d, pd.volume[j]);
            let r0 = r2.sqrt();
            if partial_volume != PartialVolumeScheme::None {
                let frac = partial_volume.fraction_for_volume(r0, horizon, pd.volume[j], dim);
                if frac <= 0.0 {
                    continue;
                }
            }
            bond_store.bonds[i].push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            *family_entries += 1;
        }
    }
}

/// Force system: accumulates the bond-based PD force on every local point and
/// updates its damage, breaking bonds that exceed the critical stretch.
///
/// Respects `[peri_bond] partial_volume` ([`BondConfig`], defaulting to
/// [`PartialVolumeScheme::None`]) and periodic minimum-image wrapping from
/// [`Domain`]. The bond loop is allocation-free after steady state and
/// i-centric (no `f64` atomics) for future GPU compatibility.
///
/// Yields when [`BondForceCoupledOverride`] is registered (e.g. by
/// `soil_peri_thermal::PeriBondThermoMechPlugin`), which evaluates forces and
/// critical-stretch breakage on mechanical stretch `s_mech = s - s_inel` in a
/// single pass.
pub fn bond_based_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    bond_cfg: Option<Res<BondConfig>>,
    domain: Option<Res<Domain>>,
    coupled_override: Option<Res<BondForceCoupledOverride>>,
    mut tag_to_index: Local<BondTagIndex>,
) {
    if coupled_override.is_some() {
        return;
    }

    let mut bond_store = registry.expect_mut::<BondStore>("bond_based_force");
    let mut pd = registry.expect_mut::<PeriAtom>("bond_based_force");

    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }

    let (partial_volume, dim) = bond_cfg
        .as_deref()
        .map_or((PartialVolumeScheme::None, 3), |c| (c.partial_volume, c.dim));
    let delta = table.horizon;
    let (pflags, box_size) = domain
        .as_deref()
        .map_or(([false; 3], [0.0; 3]), |d| (d.periodic_flags(), d.size));

    // tag → current index (locals + ghosts), so a bond partner that is currently
    // a ghost still resolves to its position and volume without per-step heap
    // allocation after steady state.
    tag_to_index.rebuild(&atoms);

    for i in 0..nlocal {
        let n_bonds = bond_store.bonds[i].len();
        if n_bonds == 0 {
            continue;
        }
        let vi = pd.volume[i];
        let ti = atoms.atom_type[i] as usize;
        let xi = atoms.pos[i];

        let mut f = [0.0f64; 3];
        let mut nbroken = 0.0f64;

        for bond in &mut bond_store.bonds[i] {
            if bond.bond_type == BOND_BROKEN {
                nbroken += 1.0;
                continue;
            }
            let partner_tag = bond.partner_tag;
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }

            let j = match tag_to_index.get(partner_tag) {
                Some(j) => j,
                None => continue, // partner not currently present
            };

            let vj = pd.volume[j];
            let frac = if partial_volume == PartialVolumeScheme::None {
                1.0
            } else {
                partial_volume.fraction_for_volume(r0, delta, vj, dim)
            };
            if frac <= 0.0 {
                continue;
            }

            let mut dx = atoms.pos[j][0] - xi[0];
            let mut dy = atoms.pos[j][1] - xi[1];
            let mut dz = atoms.pos[j][2] - xi[2];
            if pflags[0] && box_size[0] > 0.0 {
                dx -= box_size[0] * (dx / box_size[0]).round();
            }
            if pflags[1] && box_size[1] > 0.0 {
                dy -= box_size[1] * (dy / box_size[1]).round();
            }
            if pflags[2] && box_size[2] > 0.0 {
                dz -= box_size[2] * (dz / box_size[2]).round();
            }
            let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
            if ylen == 0.0 {
                continue;
            }
            let s = (ylen - r0) / r0;

            let tj = atoms.atom_type[j] as usize;
            if s > table.critical_stretch_ij(ti, tj) {
                bond.bond_type = BOND_BROKEN;
                nbroken += 1.0;
                continue;
            }

            // F_i contribution = c · s · ŷ · V_i · (frac · V_j).
            let c = table.micromodulus_ij(ti, tj);
            let coeff = c * s * vi * (frac * vj) / ylen;
            f[0] += coeff * dx;
            f[1] += coeff * dy;
            f[2] += coeff * dz;
        }

        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];

        let n0 = pd.n0[i];
        pd.damage[i] = if n0 > 0.0 { nbroken / n0 } else { 0.0 };
    }
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the bond-based peridynamic model with configurable
/// [`PartialVolumeScheme`] and periodic minimum-image wrapping from `domain`,
/// assuming 3-D cell volumes `V = Δx³`.
///
/// See [`bond_virial_stress_on_point_in_domain_for_dim`] for 1-D and 2-D
/// lattices where `V = Δx^dim`.
#[allow(clippy::too_many_arguments)]
pub fn bond_virial_stress_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    partial_volume: PartialVolumeScheme,
    domain: &Domain,
    tag_to_index: &BondTagIndex,
) -> [f64; 6] {
    bond_virial_stress_on_point_in_domain_for_dim(
        i,
        atoms,
        pd,
        bond_store,
        table,
        partial_volume,
        3,
        domain,
        tag_to_index,
    )
}

/// Per-point virial Cauchy stress `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` \[Pa\]
/// for the bond-based peridynamic model with configurable
/// [`PartialVolumeScheme`], lattice dimension `dim` (`1`, `2`, or `3` for
/// `Δx = V^{1/dim}`), and periodic minimum-image wrapping from `domain`.
///
/// Evaluates `sigma_ab = 0.5 * sum_j f_{ij,a} * xi_{ij,b} * (frac_j * V_j)`
/// over intact bonds, allocation-free using a prebuilt [`BondTagIndex`].
#[allow(clippy::too_many_arguments)]
pub fn bond_virial_stress_on_point_in_domain_for_dim(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    domain: &Domain,
    tag_to_index: &BondTagIndex,
) -> [f64; 6] {
    if i >= bond_store.bonds.len() {
        return [0.0; 6];
    }
    let delta = table.horizon;
    let ti = atoms.atom_type[i] as usize;
    let xi = atoms.pos[i];
    let ri = pd.ref_pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut s_voigt = [0.0f64; 6];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = tag_to_index.get(bond.partner_tag) else {
            continue;
        };
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(bond.r0, delta, vj, dim)
        };
        if frac <= 0.0 {
            continue;
        }

        let mut dx = atoms.pos[j][0] - xi[0];
        let mut dy = atoms.pos[j][1] - xi[1];
        let mut dz = atoms.pos[j][2] - xi[2];
        let mut rx = pd.ref_pos[j][0] - ri[0];
        let mut ry = pd.ref_pos[j][1] - ri[1];
        let mut rz = pd.ref_pos[j][2] - ri[2];
        if pflags[0] && box_size[0] > 0.0 {
            dx -= box_size[0] * (dx / box_size[0]).round();
            rx -= box_size[0] * (rx / box_size[0]).round();
        }
        if pflags[1] && box_size[1] > 0.0 {
            dy -= box_size[1] * (dy / box_size[1]).round();
            ry -= box_size[1] * (ry / box_size[1]).round();
        }
        if pflags[2] && box_size[2] > 0.0 {
            dz -= box_size[2] * (dz / box_size[2]).round();
            rz -= box_size[2] * (rz / box_size[2]).round();
        }
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - bond.r0) / bond.r0;
        let tj = atoms.atom_type[j] as usize;
        let c = table.micromodulus_ij(ti, tj);
        let f_scale = 0.5 * c * s * (frac * vj) / ylen;
        let fx = f_scale * dx;
        let fy = f_scale * dy;
        let fz = f_scale * dz;

        s_voigt[0] += fx * rx;
        s_voigt[1] += fy * ry;
        s_voigt[2] += fz * rz;
        s_voigt[3] += 0.5 * (fy * rz + fz * ry);
        s_voigt[4] += 0.5 * (fx * rz + fz * rx);
        s_voigt[5] += 0.5 * (fx * ry + fy * rx);
    }
    s_voigt
}

#[cfg(test)]
mod tests {
    use super::*;
    use soil_core::BoundaryType;

    /// Build a core-only `Atom` fixture with an explicit local/ghost split.
    ///
    /// `Atom`'s columns and ownership counters are encapsulated in SOIL, so a
    /// test fixture goes through the two `unsafe` test seams the substrate
    /// exports for exactly this: `push_test_atom` appends a core row, and
    /// `set_layout_unchecked` declares the ownership partition. Both are sound
    /// here because there are no registered `AtomData` extensions on this
    /// fixture to keep in lockstep, and the layout set below matches the rows
    /// pushed. Production insertion goes through `ParticleStore` instead (see
    /// `soil_peri_atom::insert_peri_point`).
    fn atom_with_points(points: &[(u32, [f64; 3], bool)]) -> Atom {
        let mut atoms = Atom::new();
        for &(tag, pos, ghost) in points {
            // SAFETY: core-only fixture, no extensions registered; the matching
            // ownership partition is installed immediately below.
            unsafe { atoms.push_test_atom(tag, pos, 0.6, 1.0) };
            let i = atoms.len() - 1;
            atoms.origin_index[i] = if ghost { 0 } else { -1 };
            atoms.is_ghost[i] = ghost;
        }
        let nlocal = points.iter().filter(|(_, _, ghost)| !*ghost).count() as u32;
        let nghost = points.iter().filter(|(_, _, ghost)| *ghost).count() as u32;
        // SAFETY: nlocal + nghost == the rows pushed above, and locals precede
        // ghosts in every caller's point list.
        unsafe { atoms.set_layout_unchecked(nlocal, nghost, nlocal as u64) };
        atoms
    }

    fn single_cell_neighbor(n: usize) -> Neighbor {
        let mut neighbor = Neighbor::new();
        neighbor.bin_atom_cell = vec![0; n];
        neighbor.bin_start = vec![0, n as u32];
        neighbor.bin_sorted_atoms = (0..n as u32).collect();
        neighbor.bin_stencil.clear();
        neighbor
    }

    fn fixed_domain() -> Domain {
        let mut domain = Domain::new();
        domain.boundary_type = [BoundaryType::Fixed; 3];
        domain
    }

    #[test]
    fn neighbor_backed_family_includes_each_local_row_and_ghost_tags() {
        let atoms = atom_with_points(&[
            (10, [0.0, 0.0, 0.0], false),
            (20, [0.5, 0.0, 0.0], false),
            (30, [0.9, 0.0, 0.0], true),
        ]);
        let neighbor = single_cell_neighbor(atoms.len());
        let domain = fixed_domain();
        let mut store = BondStore::new();
        let mut pd = PeriAtom {
            ref_pos: atoms.pos.to_vec(),
            volume: vec![1.0; atoms.len()],
            n0: vec![0.0; atoms.len()],
            damage: vec![0.0; atoms.len()],
            plane: vec![0.0; atoms.len()],
        };

        let entries = construct_families_from_neighbor_bins(
            &atoms, &mut store, &mut pd, &neighbor, &domain, 0.6,
        );

        assert_eq!(entries, 3);
        assert_eq!(pd.n0[..2], [1.0, 2.0]);
        assert!(store.has_bond(0, 20));
        assert!(store.has_bond(1, 10));
        assert!(store.has_bond(1, 30));
    }

    #[test]
    fn neighbor_backed_family_filters_outside_horizon() {
        let atoms = atom_with_points(&[
            (10, [0.0, 0.0, 0.0], false),
            (20, [0.5, 0.0, 0.0], false),
            (30, [0.7, 0.0, 0.0], false),
        ]);
        let neighbor = single_cell_neighbor(atoms.len());
        let domain = fixed_domain();
        let mut store = BondStore::new();
        let mut pd = PeriAtom {
            ref_pos: atoms.pos.to_vec(),
            volume: vec![1.0; atoms.len()],
            n0: vec![0.0; atoms.len()],
            damage: vec![0.0; atoms.len()],
            plane: vec![0.0; atoms.len()],
        };

        let entries = construct_families_from_neighbor_bins(
            &atoms, &mut store, &mut pd, &neighbor, &domain, 0.6,
        );

        assert_eq!(entries, 4);
        assert_eq!(pd.n0[..3], [1.0, 2.0, 1.0]);
        assert!(!store.has_bond(0, 30));
    }

    #[test]
    fn bond_based_plugin_skips_duplicate_bond_plugin() {
        let toml_str = r#"
[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0
"#;
        let mut app = App::new();
        app.add_resource(soil_core::Config::from_str(toml_str));
        app.add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_core::BondPlugin)
            .add_plugins(BondBasedPlugin);

        let registry = app
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry registered");
        assert!(registry.get::<BondStore>().is_some());
    }

    pub(crate) fn bond_force_coupled_override_yields_to_coupled_plugin() {
        use std::sync::{Arc, Mutex};

        let run_case = |with_override: bool| -> (f64, u32, f64) {
            let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.01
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

[run]
steps = 1
dt = 1.0e-7

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0
critical_stretch = 0.01
"#;
            let result = Arc::new(Mutex::new((0.0f64, BOND_INTACT, 0.0f64)));
            let result_sink = Arc::clone(&result);

            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(BondBasedPlugin);
            if with_override {
                app.add_resource(BondForceCoupledOverride);
            }

            app.add_setup_system(
                |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    for (tag, pos) in [(1u32, [0.0, 0.0, 0.0]), (2u32, [0.001, 0.0, 0.0])] {
                        let next_natoms = atoms.natoms() + 1;
                        soil_core::ParticleStore::new(&mut atoms, &registry)
                            .push_default_local(next_natoms)
                            .expect("insert point");
                        let i = atoms.len() - 1;
                        atoms.tag[i] = tag;
                        atoms.pos[i] = pos;
                        atoms.mass[i] = 1.0;
                        atoms.inv_mass[i] = 1.0;
                        atoms.atom_type[i] = 0;
                        atoms.cutoff_radius[i] = 0.0025;
                        let mut pd = registry.expect_mut::<PeriAtom>("setup");
                        pd.ref_pos[i] = pos;
                        pd.volume[i] = 1.0e-9;
                        pd.n0[i] = 1.0;
                        pd.damage[i] = 0.0;
                    }
                    let mut bonds = registry.expect_mut::<BondStore>("setup");
                    bonds.bonds[0].push(BondEntry {
                        partner_tag: 2,
                        bond_type: BOND_INTACT,
                        r0: 0.001,
                    });
                    bonds.bonds[1].push(BondEntry {
                        partner_tag: 1,
                        bond_type: BOND_INTACT,
                        r0: 0.001,
                    });
                },
                soil_core::ScheduleSetupSet::Setup,
            );

            // Stretch bond beyond critical_stretch = 0.01 (s = 0.02).
            app.add_update_system(
                |mut atoms: ResMut<Atom>| {
                    atoms.pos[1][0] = 0.00102;
                    atoms.force[0] = [0.0; 3];
                    atoms.force[1] = [0.0; 3];
                },
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let bonds = registry.expect::<BondStore>("check");
                    let pd = registry.expect::<PeriAtom>("check");
                    *result_sink.lock().unwrap() = (
                        pd.damage[0],
                        bonds.bonds[0][0].bond_type,
                        atoms.force[0][0],
                    );
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let out = *result.lock().unwrap();
            out
        };

        let (dmg_no_ovr, btype_no_ovr, _f_no_ovr) = run_case(false);
        assert_eq!(btype_no_ovr, BOND_BROKEN);
        assert!((dmg_no_ovr - 1.0).abs() < 1e-15);

        let (dmg_ovr, btype_ovr, f_ovr) = run_case(true);
        assert_eq!(btype_ovr, BOND_INTACT);
        assert_eq!(dmg_ovr, 0.0);
        assert_eq!(f_ovr, 0.0);
    }

    pub(crate) fn multi_material_interface_breakage_control() {
        use std::sync::{Arc, Mutex};

        // 4 points along x: [0, 1] are mat_a (s0 = 0.01), [2, 3] are mat_b (s0 = 0.01).
        // Horizon = 0.0015 with spacing = 0.001 connects adjacent pairs (0-1, 1-2, 2-3).
        // Pair 0-1 is bulk A-A, pair 1-2 is interface A-B, pair 2-3 is bulk B-B.
        let run_case = |interface_toml: &str, stretch: f64| -> (usize, usize, f64) {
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
skin_fraction = 1.1
bin_size = 0.004
every = 1
sort_every = 0

[run]
steps = 1
dt = 1.0e-7

[dev_soil_peri]
horizon = 0.0015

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

{interface_toml}
"#
            );

            // (bulk_broken_count, interface_broken_count, force_on_point_1_x)
            let result = Arc::new(Mutex::new((0usize, 0usize, 0.0f64)));
            let sink = Arc::clone(&result);

            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(&toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(BondBasedPlugin);

            app.add_setup_system(
                |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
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
                        atoms.cutoff_radius[i] = 0.0015;
                        let mut pd = registry.expect_mut::<PeriAtom>("setup");
                        pd.ref_pos[i] = pos;
                        pd.volume[i] = 1.0e-9;
                        pd.n0[i] = 0.0;
                        pd.damage[i] = 0.0;
                    }
                },
                soil_core::ScheduleSetupSet::Setup,
            );

            // Apply uniform affine stretch s along x after families are built.
            app.add_update_system(
                move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("deform");
                    for i in 0..atoms.nlocal() as usize {
                        atoms.pos[i][0] = pd.ref_pos[i][0] * (1.0 + stretch);
                        atoms.force[i] = [0.0; 3];
                    }
                },
                ParticleSimScheduleSet::PreForce,
            );

            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let bonds = registry.expect::<BondStore>("check");
                    let mut map = BondTagIndex::default();
                    map.rebuild(&atoms);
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
                    *sink.lock().unwrap() = (bulk_broken, iface_broken, atoms.force[1][0]);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let out = *result.lock().unwrap();
            out
        };

        // 1. Default (no override), stretch = 0.02 > 0.01: both bulk (4 directed) and interface (2 directed) break.
        let (bulk_b, iface_b, f1x) = run_case("", 0.02);
        assert_eq!(bulk_b, 4);
        assert_eq!(iface_b, 2);
        assert_eq!(f1x, 0.0);

        // 2. Unbreakable interface (inf), stretch = 0.02 > 0.01: bulk breaks, interface stays intact and carries tensile force.
        let unbreakable_iface = r#"
[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = inf
"#;
        let (bulk_b, iface_b, f1x) = run_case(unbreakable_iface, 0.02);
        assert_eq!(bulk_b, 4, "bulk bonds should break when s > bulk s0");
        assert_eq!(iface_b, 0, "unbreakable interface bonds must remain intact");
        assert!(
            f1x > 0.0,
            "point 1 must feel tensile pull from intact interface bond to point 2, got {f1x}"
        );

        // 3. Weak interface (0.005 < 0.008 < 0.01): interface breaks, bulk stays intact.
        let weak_iface = r#"
[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = 0.005
"#;
        let (bulk_b, iface_b, f1x) = run_case(weak_iface, 0.008);
        assert_eq!(bulk_b, 0, "bulk bonds must stay intact when s < bulk s0");
        assert_eq!(iface_b, 2, "weak interface bonds must break when s > interface s0");
        assert!(
            f1x < 0.0,
            "point 1 must only feel pull toward point 0 (negative x) after interface breaks, got {f1x}"
        );
    }

    pub(crate) fn partial_volume_linear_extends_family_and_improves_m_ratio_convergence() {
        use std::sync::{Arc, Mutex};

        // Measure hydrostatic virial stress sigma_xx / (3 * K * eps) on a 3-D
        // periodic lattice as m = delta / dx increases for PartialVolumeScheme::None
        // vs PartialVolumeScheme::Linear.
        let youngs = 3.0e9;
        let k_bb = 2.0 * youngs / 3.0; // nu = 0.25 in bond-based PD
        let eps = 1.0e-4;
        let target_hydrostatic = 3.0 * k_bb * eps;

        let eval_case = |m_ratio: f64, pv: &str| -> (usize, f64, f64) {
            let delta = 0.012;
            let dx = delta / m_ratio;
            // Ensure box length >= 2 * (delta + dx) + 2*dx so the center point
            // has a complete interior horizon.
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

[run]
steps = 1
dt = 1.0e-7
"#,
                lo = -pad,
                hi = l + pad,
            );

            // (n_bonds_center, rel_err_hydrostatic, max_force_mag_under_affine)
            let result = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));
            let sink = Arc::clone(&result);

            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(&toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(soil_peri_atom::PeriLatticePlugin)
                .add_plugins(BondBasedPlugin);

            // Apply homogeneous hydrostatic expansion around box center to all rows (local + ghost).
            app.add_update_system(
                move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("deform");
                    let c = 0.5 * l;
                    for i in 0..atoms.len() {
                        let x0 = pd.ref_pos[i];
                        atoms.pos[i] = [
                            c + (x0[0] - c) * (1.0 + eps),
                            c + (x0[1] - c) * (1.0 + eps),
                            c + (x0[2] - c) * (1.0 + eps),
                        ];
                        atoms.force[i] = [0.0; 3];
                    }
                },
                ParticleSimScheduleSet::PreForce,
            );

            app.add_update_system(
                move |atoms: Res<Atom>,
                      registry: Res<AtomDataRegistry>,
                      table: Res<PeriMaterialTable>,
                      bond_cfg: Res<BondConfig>,
                      domain: Res<Domain>| {
                    let pd = registry.expect::<PeriAtom>("check");
                    let bonds = registry.expect::<BondStore>("check");
                    let mut map = BondTagIndex::default();
                    map.rebuild(&atoms);

                    // Pick the interior point closest to box center.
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

                    let sig = bond_virial_stress_on_point_in_domain(
                        best_i,
                        &atoms,
                        &pd,
                        &bonds,
                        &table,
                        bond_cfg.partial_volume,
                        &domain,
                        &map,
                    );
                    let rel_err = ((sig[0] - target_hydrostatic) / target_hydrostatic).abs();
                    let f = atoms.force[best_i];
                    let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    *sink.lock().unwrap() = (bonds.bonds[best_i].len(), rel_err, fmag);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let out = *result.lock().unwrap();
            out
        };

        // Non-integer m-ratios avoid the exact r == delta floating-point knife-edge
        // of bare PartialVolumeScheme::None while spanning m in [2, 4].
        let m_values = [2.05, 2.55, 3.05, 4.05];
        let mut none_errs = Vec::new();
        let mut lin_errs = Vec::new();

        for &m in &m_values {
            let (n_none, err_none, f_none) = eval_case(m, "none");
            let (n_lin, err_lin, f_lin) = eval_case(m, "linear");
            // Linear partial-volume family extends to delta + dx/2, capturing straddling cells.
            assert!(
                n_lin > n_none,
                "m={m}: linear family ({n_lin}) must exceed bare family ({n_none})"
            );
            // Homogeneous deformation on a symmetric interior family produces zero net force.
            assert!(f_none < 1.0e-8, "m={m}: bare interior force should vanish, got {f_none:.3e}");
            assert!(f_lin < 1.0e-8, "m={m}: linear interior force should vanish, got {f_lin:.3e}");
            none_errs.push(err_none);
            lin_errs.push(err_lin);
        }

        // Linear partial volume has analytic O(1/m^2) quadrature bias ~ 0.5/m^2
        // (~3.0% at m = 4.05, Seleson 2014), decreases monotonically with m, and
        // has a strictly smaller worst-case error across the sweep than bare `none`.
        let max_none = none_errs.iter().copied().fold(0.0f64, f64::max);
        let max_lin = lin_errs.iter().copied().fold(0.0f64, f64::max);
        assert!(
            *lin_errs.last().unwrap() < 0.035,
            "Linear partial volume at m=4.05 should be within 3.5% of continuum 3*K*eps; errs={lin_errs:?}"
        );
        assert!(
            lin_errs[3] < lin_errs[1] && lin_errs[1] < lin_errs[0],
            "Linear partial volume error must decrease with m; errs={lin_errs:?}"
        );
        assert!(
            max_lin < max_none,
            "Linear partial volume max error ({max_lin:.4}) should beat bare none ({max_none:.4}); lin={lin_errs:?}, none={none_errs:?}"
        );
    }

    #[test]
    fn bond_config_deserializes_dim_with_3d_default() {
        let load = |toml_str: &str| -> BondConfig {
            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(toml_str));
            soil_core::Config::load::<BondConfig>(&mut app, "peri_bond")
        };

        let def = load("");
        assert_eq!(def.partial_volume, PartialVolumeScheme::None);
        assert_eq!(def.dim, 3);

        let c1 = load("[peri_bond]\npartial_volume = \"linear\"\ndim = 1\n");
        assert_eq!(c1.partial_volume, PartialVolumeScheme::Linear);
        assert_eq!(c1.dim, 1);

        let c2 = load("[peri_bond]\npartial_volume = \"linear\"\ndim = \"2d\"\n");
        assert_eq!(c2.partial_volume, PartialVolumeScheme::Linear);
        assert_eq!(c2.dim, 2);
    }

    pub(crate) fn partial_volume_linear_1d_and_2d_exact_family_and_force() {
        use std::sync::{Arc, Mutex};

        // Test both 1-D (V = dx) and 2-D (V = dx^2) lattices with small dx = 1e-3,
        // where old cell_spacing(V) = V.cbrt() would overestimate dx by 100x (1-D)
        // or 10x (2-D), erroneously pulling in distant points beyond delta + dx/2.
        let dx = 1.0e-3;
        let delta = 2.2 * dx; // straddles r = 2*dx with exact frac = (2.2 + 0.5 - 2.0) = 0.7; excludes r = 3*dx.
        let eps = 1.0e-3;

        for dim in [1usize, 2usize] {
            let max_y = if dim == 1 { dx } else { 7.0 * dx };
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
y_high = 0.02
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
max = [0.007, {max_y}, {dx}]
spacing = {dx}
dim = {dim}

[peri_bond]
partial_volume = "linear"
dim = {dim}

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
                .add_plugins(soil_peri_atom::PeriLatticePlugin);
            if dim == 1 {
                app.add_plugins(soil_core::BondPlugin);
                soil_core::Config::load::<BondConfig>(&mut app, "peri_bond");
                app.add_update_system(build_families, ParticleSimScheduleSet::Neighbor);
                app.add_update_system(bond_based_force, ParticleSimScheduleSet::Force);
            } else {
                app.add_plugins(BondBasedPlugin);
            }

            // Apply small uniaxial strain along x in PreForce.
            app.add_update_system(
                move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("strain");
                    for i in 0..atoms.nlocal() as usize {
                        atoms.pos[i][0] = ((1.0 + eps) * pd.ref_pos[i][0]) as soil_core::Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as soil_core::Real;
                        atoms.pos[i][2] = pd.ref_pos[i][2] as soil_core::Real;
                    }
                },
                ParticleSimScheduleSet::PreForce,
            );

            let result = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64, 0.0f64)));
            let sink = Arc::clone(&result);
            app.add_update_system(
                move |atoms: Res<Atom>,
                      registry: Res<AtomDataRegistry>,
                      table: Res<PeriMaterialTable>,
                      bond_cfg: Res<BondConfig>,
                      domain: Res<Domain>| {
                    let pd = registry.expect::<PeriAtom>("check");
                    let bonds = registry.expect::<BondStore>("check");
                    let nlocal = atoms.nlocal() as usize;
                    let mut tag_idx = BondTagIndex::default();
                    tag_idx.rebuild(&atoms);

                    // Pick the centre point (ix = 3, and iy = 3 in 2-D).
                    let target = if dim == 1 {
                        [3.5 * dx, 0.5 * dx, 0.5 * dx]
                    } else {
                        [3.5 * dx, 3.5 * dx, 0.5 * dx]
                    };
                    let mut best_i = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (i, rp) in pd.ref_pos[..nlocal].iter().enumerate() {
                        let d2 = (0..3)
                            .map(|a| (rp[a] - target[a]).powi(2))
                            .sum::<f64>();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_i = i;
                        }
                    }

                    let max_r0 = bonds.bonds[best_i]
                        .iter()
                        .map(|b| b.r0)
                        .fold(0.0f64, f64::max);
                    let sig = bond_virial_stress_on_point_in_domain_for_dim(
                        best_i,
                        &atoms,
                        &pd,
                        &bonds,
                        &table,
                        bond_cfg.partial_volume,
                        bond_cfg.dim,
                        &domain,
                        &tag_idx,
                    );
                    let f = atoms.force[best_i];
                    let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    *sink.lock().unwrap() = (bonds.bonds[best_i].len(), max_r0, sig[0], fmag);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let (nbonds, max_r0, s_xx, fmag) = *result.lock().unwrap();
            let search = delta + 0.5 * dx;
            assert!(
                max_r0 <= search + 1.0e-12,
                "dim={dim}: max_r0={max_r0} exceeded exact search radius {search}"
            );
            let c = 18.0 * (2.0 * 3.0e9 / 3.0) / (std::f64::consts::PI * delta.powi(4));
            let vol = soil_peri_atom::lattice_cell_volume(dx, dim as u8);
            let f_scale = c * eps * vol * vol;
            assert!(
                fmag <= 1.0e-12 * f_scale,
                "dim={dim}: symmetric interior force under uniform strain must vanish, got {fmag:.3e} vs scale {f_scale:.3e}"
            );
            if dim == 1 {
                // Centre point at ix=3 on 7-point 1-D line has exact 4 neighbours: +/-dx (frac=1), +/-2dx (frac=0.7).
                assert_eq!(nbonds, 4, "1-D interior family must have exactly 4 bonds");
                let expected_sxx = c * eps * dx * (1.0 * dx + 0.7 * (2.0 * dx));
                let rel_err = (s_xx - expected_sxx).abs() / expected_sxx;
                assert!(
                    rel_err < 1.0e-12,
                    "1-D virial stress mismatch: got {s_xx}, expected {expected_sxx}, rel_err={rel_err:.3e}"
                );
            } else {
                // 2-D lattice with search = 2.7*dx: all (ix, iy) with 0 < ix^2 + iy^2 < 2.7^2 = 7.29
                // => r^2 in {1, 2, 4, 5}: 4 + 4 + 4 + 8 = 20 bonds (excludes r^2 = 8, 9).
                assert_eq!(nbonds, 20, "2-D interior family must have exactly 20 bonds");
                assert!(s_xx > 0.0, "2-D tensile virial stress must be positive");
            }
        }
    }
}

#[cfg(test)]
mod mpi_app_suite {
    /// The single `#[test]` in this binary that builds GRASS `App`s with
    /// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
    /// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
    /// `App`-driven test here as a case, not as its own `#[test]`.
    #[test]
    fn mpi_app_cases() {
        soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
            crate::tests::bond_force_coupled_override_yields_to_coupled_plugin,
            crate::tests::multi_material_interface_breakage_control,
            crate::tests::partial_volume_linear_extends_family_and_improves_m_ratio_convergence,
            crate::tests::partial_volume_linear_1d_and_2d_exact_family_and_force,
        ]);
    }
}
