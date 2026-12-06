//! Reusable planar crack-slit (pre-notch) severing helper for peridynamics.
//!
//! Severs reference-configuration bonds that cross a specified axis-aligned
//! planar slit by marking them [`BOND_BROKEN`] in place, and refreshes local
//! damage (and, for state-based simulations, intact and active weighted volume).
//!
//! The hot bond loop uses a pre-built flat [`TagIndex`] (`Vec<i32>`) and
//! operates directly over SoA columns (`PeriAtom::ref_pos`, `PeriAtom::n0`,
//! `PeriAtom::damage`, `BondStore::bonds`) with zero heap allocations inside
//! the loop, keeping it compatible with future device/GPU execution paths.

use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_bond::BOND_BROKEN;
use peri_state::{
    refresh_state_damage_and_weighted_volume_in_domain, PeriStateAtom, StateConfig, TagIndex,
};
use soil_core::{Atom, BondStore, Domain};

/// Axis-aligned planar crack slit in reference coordinates.
///
/// A reference bond `(xi, xj)` is severed when it strictly straddles the plane
/// `x[normal_axis] = plane_coord` — i.e., `(xi[a] - plane_coord) * (xj[a] - plane_coord) < 0`
/// — and its linear intersection point `x_cross = xi + t * (xj - xi)` lies
/// within `[bounds_min[k], bounds_max[k]]` for every in-plane axis `k != normal_axis`.
///
/// Both endpoints of a crossing bond evaluate the same symmetric predicate
/// (including across MPI rank boundaries via ghost `PeriAtom::ref_pos`), so
/// bond severing is automatically symmetric without reverse communication.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarNotch {
    /// Axis normal to the crack plane (`0 = x`, `1 = y`, `2 = z`).
    pub normal_axis: usize,
    /// Coordinate of the crack plane along `normal_axis` [m].
    pub plane_coord: f64,
    /// Inclusive lower bounds `[x_min, y_min, z_min]` for the plane-crossing
    /// point. The `normal_axis` component is ignored. Use `f64::NEG_INFINITY`
    /// for an unbounded side.
    pub bounds_min: [f64; 3],
    /// Inclusive upper bounds `[x_max, y_max, z_max]` for the plane-crossing
    /// point. The `normal_axis` component is ignored. Use `f64::INFINITY` for
    /// an unbounded side.
    pub bounds_max: [f64; 3],
}

impl PlanarNotch {
    /// Constructs a general axis-aligned planar crack slit.
    ///
    /// # Panics
    ///
    /// Panics if `normal_axis >= 3`.
    #[inline]
    pub fn new(
        normal_axis: usize,
        plane_coord: f64,
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
    ) -> Self {
        assert!(
            normal_axis < 3,
            "PlanarNotch::new: normal_axis must be 0, 1, or 2 (got {normal_axis})"
        );
        Self {
            normal_axis,
            plane_coord,
            bounds_min,
            bounds_max,
        }
    }

    /// Horizontal mode-I edge pre-notch on the plane `y = y_mid` extending from
    /// `x = -∞` to `x = notch_len` through the full `z` thickness.
    #[inline]
    pub fn y_edge(y_mid: f64, notch_len: f64) -> Self {
        Self {
            normal_axis: 1,
            plane_coord: y_mid,
            bounds_min: [f64::NEG_INFINITY; 3],
            bounds_max: [notch_len, f64::INFINITY, f64::INFINITY],
        }
    }

    /// Horizontal center crack on the plane `y = y_mid` for `x ∈ [x_min, x_max]`
    /// through the full `z` thickness.
    #[inline]
    pub fn y_center(y_mid: f64, x_min: f64, x_max: f64) -> Self {
        Self {
            normal_axis: 1,
            plane_coord: y_mid,
            bounds_min: [x_min, f64::NEG_INFINITY, f64::NEG_INFINITY],
            bounds_max: [x_max, f64::INFINITY, f64::INFINITY],
        }
    }

    /// Returns `true` if the reference-configuration segment `(xi, xj)` strictly
    /// straddles this crack plane and intersects it within the slit bounds.
    #[inline]
    pub fn bond_crosses(&self, xi: [f64; 3], xj: [f64; 3]) -> bool {
        let a = self.normal_axis;
        let di = xi[a] - self.plane_coord;
        let dj = xj[a] - self.plane_coord;
        if di * dj >= 0.0 {
            return false;
        }
        let t = (self.plane_coord - xi[a]) / (xj[a] - xi[a]);
        for axis in 0..3 {
            if axis == a {
                continue;
            }
            let c_min = self.bounds_min[axis];
            let c_max = self.bounds_max[axis];
            if c_min.is_finite() || c_max.is_finite() {
                let cross = xi[axis] + t * (xj[axis] - xi[axis]);
                if cross < c_min || cross > c_max {
                    return false;
                }
            }
        }
        true
    }
}

/// Severs all intact reference bonds crossing `notch` and updates
/// `PeriAtom::damage` in a single allocation-free SoA pass over local points.
///
/// Returns the number of bond-endpoints newly marked [`BOND_BROKEN`] on this
/// rank. Callers in MPI runs can sum this count across ranks with
/// `comm.all_reduce_sum_f64`.
///
/// For ordinary state-based (`peri_state`) simulations that also maintain
/// `PeriStateAtom::intact_weighted_volume` and `PeriStateAtom::weighted_volume`,
/// prefer [`introduce_state_notch_in_domain`].
pub fn introduce_notch(
    atoms: &Atom,
    pd: &mut PeriAtom,
    bond_store: &mut BondStore,
    notch: &PlanarNotch,
    map: &TagIndex,
) -> u64 {
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal || pd.ref_pos.len() < nlocal {
        return 0;
    }

    let mut severed = 0u64;
    for i in 0..nlocal {
        let xi = pd.ref_pos[i];
        let mut n_broken = 0usize;
        for bond in bond_store.bonds[i].iter_mut() {
            if bond.bond_type == BOND_BROKEN {
                n_broken += 1;
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            if notch.bond_crosses(xi, pd.ref_pos[j]) {
                bond.bond_type = BOND_BROKEN;
                n_broken += 1;
                severed += 1;
            }
        }
        let n0 = pd.n0[i];
        if n0 > 0.0 {
            pd.damage[i] = (n_broken as f64 / n0).clamp(0.0, 1.0);
        }
    }
    severed
}

/// Severs all intact reference bonds crossing `notch` and refreshes both
/// `PeriAtom::damage` and `PeriStateAtom`'s `intact_weighted_volume` /
/// `weighted_volume` bookkeeping (respecting periodic boundaries in `domain`).
///
/// Returns the number of bond-endpoints newly marked [`BOND_BROKEN`] on this
/// rank.
#[allow(clippy::too_many_arguments)]
pub fn introduce_state_notch_in_domain(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    notch: &PlanarNotch,
    map: &TagIndex,
) -> u64 {
    let severed = introduce_notch(atoms, pd, bond_store, notch, map);
    refresh_state_damage_and_weighted_volume_in_domain(
        atoms, pd, st, bond_store, table, state_cfg, domain, map,
    );
    severed
}

#[cfg(test)]
mod tests {
    use super::*;
    use peri_bond::BOND_INTACT;
    use peri_state::{DamageWeightedVolume, InfluenceFn, PartialVolumeScheme, WeightedVolumeMode};
    use soil_core::BondEntry;

    /// Builds a minimal 2x2x1 lattice of 4 points with symmetric full bonds:
    /// - tag 1: (0.0, 0.0, 0.0)
    /// - tag 2: (1.0, 0.0, 0.0)
    /// - tag 3: (0.0, 1.0, 0.0)
    /// - tag 4: (1.0, 1.0, 0.0)
    fn make_four_point_patch() -> (Atom, PeriAtom, BondStore, TagIndex) {
        let coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        let mut bond_store = BondStore::new();

        for (idx, &p) in coords.iter().enumerate() {
            // SAFETY: standalone unit-test fixture with no AtomDataRegistry;
            // layout is installed immediately below.
            unsafe { atoms.push_test_atom((idx + 1) as u32, p, 2.0, 1.0) };
            atoms.origin_index[idx] = -1;
            atoms.is_ghost[idx] = false;
            atoms.atom_type[idx] = 0;
            pd.ref_pos.push(p);
            pd.volume.push(1.0);
            pd.n0.push(3.0);
            pd.damage.push(0.0);

            let mut bonds = Vec::new();
            for (j, &q) in coords.iter().enumerate() {
                if idx == j {
                    continue;
                }
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let r0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                bonds.push(BondEntry {
                    partner_tag: (j + 1) as u32,
                    bond_type: BOND_INTACT,
                    r0,
                });
            }
            bond_store.bonds.push(bonds);
        }
        // SAFETY: nlocal == 4 == pushed rows, nghost == 0.
        unsafe { atoms.set_layout_unchecked(4, 0, 4) };
        let map = TagIndex::build(&atoms);
        (atoms, pd, bond_store, map)
    }

    #[test]
    fn planar_notch_predicate_handles_edge_center_and_on_plane_bonds() {
        let edge = PlanarNotch::y_edge(0.5, 0.6);
        // Vertical crossing at x = 0.0 <= 0.6 -> severed.
        assert!(edge.bond_crosses([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        // Diagonal crossing at x = 0.5 <= 0.6 -> severed (symmetric).
        assert!(edge.bond_crosses([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]));
        assert!(edge.bond_crosses([1.0, 1.0, 0.0], [0.0, 0.0, 0.0]));
        // Vertical crossing at x = 1.0 > 0.6 -> intact.
        assert!(!edge.bond_crosses([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]));
        // Same side of plane -> intact.
        assert!(!edge.bond_crosses([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        // Endpoint lying directly on plane (di * dj == 0) -> not strictly straddling.
        assert!(!edge.bond_crosses([0.0, 0.5, 0.0], [0.0, 1.0, 0.0]));

        let center = PlanarNotch::y_center(0.5, 0.25, 0.75);
        assert!(!center.bond_crosses([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        assert!(center.bond_crosses([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]));
        assert!(!center.bond_crosses([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]));

        // Finite rectangular slit normal to x = 0.5, y in [0.2, 0.8], z in [-0.5, 0.5].
        let rect = PlanarNotch::new(0, 0.5, [0.0, 0.2, -0.5], [0.0, 0.8, 0.5]);
        assert!(rect.bond_crosses([0.0, 0.5, 0.0], [1.0, 0.5, 0.0]));
        assert!(!rect.bond_crosses([0.0, 0.5, 0.8], [1.0, 0.5, 0.8]));
        assert!(!rect.bond_crosses([0.0, 0.1, 0.0], [1.0, 0.1, 0.0]));
    }

    #[test]
    fn introduce_notch_severs_symmetrically_updates_damage_and_is_idempotent() {
        let (atoms, mut pd, mut bond_store, map) = make_four_point_patch();
        // Slit on y = 0.5 for x <= 0.6:
        // - (1,3): x_cross = 0.0 <= 0.6 -> broken (2 endpoints)
        // - (1,4) and (2,3): diagonals cross at x = 0.5 <= 0.6 -> broken (4 endpoints)
        // - (2,4): x_cross = 1.0 > 0.6 -> intact
        // - (1,2) and (3,4): same side -> intact
        let notch = PlanarNotch::y_edge(0.5, 0.6);
        let severed = introduce_notch(&atoms, &mut pd, &mut bond_store, &notch, &map);
        assert_eq!(severed, 6, "expected 3 crossing bonds = 6 bond endpoints");

        // Verify symmetry: bond_type(i -> j) == bond_type(j -> i).
        for i in 0..4 {
            for b in &bond_store.bonds[i] {
                let j = map.get(b.partner_tag).unwrap();
                let rev = bond_store.bonds[j]
                    .iter()
                    .find(|rb| rb.partner_tag == atoms.tag[i])
                    .unwrap();
                assert_eq!(b.bond_type, rev.bond_type, "bond ({i}, {j}) must be symmetric");
            }
        }

        // Points 1 and 3 lost 2/3 of their bonds; points 2 and 4 lost 1/3.
        assert!((pd.damage[0] - 2.0 / 3.0).abs() < 1.0e-15);
        assert!((pd.damage[2] - 2.0 / 3.0).abs() < 1.0e-15);
        assert!((pd.damage[1] - 1.0 / 3.0).abs() < 1.0e-15);
        assert!((pd.damage[3] - 1.0 / 3.0).abs() < 1.0e-15);

        // Second call with the same notch is idempotent (0 newly severed).
        let severed_again = introduce_notch(&atoms, &mut pd, &mut bond_store, &notch, &map);
        assert_eq!(severed_again, 0);
        assert!((pd.damage[0] - 2.0 / 3.0).abs() < 1.0e-15);
    }

    #[test]
    fn introduce_state_notch_refreshes_current_weighted_volume() {
        let (atoms, mut pd, mut bond_store, map) = make_four_point_patch();
        let mut st = PeriStateAtom::new();
        for _ in 0..4 {
            st.theta.push(0.0);
            st.weighted_volume.push(0.0);
            st.ref_weighted_volume.push(0.0);
            st.intact_weighted_volume.push(0.0);
            st.surface_dilatation.push(1.0);
            st.surface_deviatoric.push(1.0);
            st.surface_directional.push([1.0; 3]);
            st.thermal_stretch.push(0.0);
        }

        let state_cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: peri_state::SurfaceCorrection::None,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.05,
            dim: 3,
        };
        let table = PeriMaterialTable {
            horizon: 2.0,
            materials: Vec::new(),
            critical_stretch_overrides: Vec::new(),
        };
        let domain = Domain::new();

        // Populate undamaged reference weighted volume first.
        refresh_state_damage_and_weighted_volume_in_domain(
            &atoms, &mut pd, &mut st, &bond_store, &table, &state_cfg, &domain, &map,
        );
        for i in 0..4 {
            st.ref_weighted_volume[i] = st.intact_weighted_volume[i];
            st.weighted_volume[i] = st.intact_weighted_volume[i];
        }
        // For InverseLength (omega = 1/r0), each bond contributes r0 * V_j:
        // two axis bonds of length 1 and one diagonal of length sqrt(2).
        let m_full = 2.0 + 2.0f64.sqrt();
        for i in 0..4 {
            assert!((st.ref_weighted_volume[i] - m_full).abs() < 1.0e-14);
        }

        let notch = PlanarNotch::y_edge(0.5, 0.6);
        let severed = introduce_state_notch_in_domain(
            &atoms, &mut pd, &mut st, &mut bond_store, &table, &state_cfg, &domain, &notch, &map,
        );
        assert_eq!(severed, 6);

        // Point 0 (0,0,0) keeps only its horizontal bond to (1,0,0) of length 1.0 -> m = 1.0.
        assert!((st.intact_weighted_volume[0] - 1.0).abs() < 1.0e-14);
        assert!((st.weighted_volume[0] - 1.0).abs() < 1.0e-14);
        // Point 1 (1,0,0) keeps (1,0)-(0,0) and (1,0)-(1,1) -> m = 2.0.
        assert!((st.intact_weighted_volume[1] - 2.0).abs() < 1.0e-14);
        assert!((st.weighted_volume[1] - 2.0).abs() < 1.0e-14);
    }

    #[test]
    fn introduce_notch_handles_ghost_partners_across_rank_cut() {
        let (mut atoms, mut pd, mut bond_store, _) = make_four_point_patch();
        // Treat points 0,1 (y = 0) as local and points 2,3 (y = 1) as ghosts.
        atoms.is_ghost[2] = true;
        atoms.is_ghost[3] = true;
        // SAFETY: nlocal = 2, nghost = 2, total pushed rows = 4.
        unsafe { atoms.set_layout_unchecked(2, 2, 4) };
        let map = TagIndex::build(&atoms);

        let notch = PlanarNotch::y_edge(0.5, 0.6);
        let severed = introduce_notch(&atoms, &mut pd, &mut bond_store, &notch, &map);
        // Local points 0 and 1 have 3 crossing bond-endpoints to ghosts: (0->2), (0->3), (1->2).
        assert_eq!(severed, 3);
        assert!((pd.damage[0] - 2.0 / 3.0).abs() < 1.0e-15);
        assert!((pd.damage[1] - 1.0 / 3.0).abs() < 1.0e-15);
        // Ghost rows (indices 2, 3) are untouched on this rank.
        assert_eq!(pd.damage[2], 0.0);
        assert_eq!(pd.damage[3], 0.0);
    }
}
