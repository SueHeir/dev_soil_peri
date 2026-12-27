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

use soil_peri_atom::{PeriAtom, PeriMaterialTable};
use soil_peri_bond::BOND_BROKEN;
use soil_peri_state::{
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
/// When invoked through [`introduce_notch`], [`introduce_notch_in_domain`], or
/// [`introduce_state_notch_in_domain`], bond endpoints are canonicalized by
/// global atom tag (`atoms.tag[i] < bond.partner_tag`) before evaluating the
/// crossing predicate, guaranteeing bit-identical `BOND_BROKEN` symmetry
/// across both endpoints and across MPI rank boundaries without reverse
/// communication (even for bonds whose crossing point lands within 1 ULP of a
/// slit bound).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarNotch {
    /// Axis normal to the crack plane (`0 = x`, `1 = y`, `2 = z`).
    pub normal_axis: usize,
    /// Coordinate of the crack plane along `normal_axis` \[m\].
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
    /// straddles this crack plane and intersects it within the slit bounds,
    /// without periodic minimum-image handling.
    ///
    /// When any domain axis is periodic (especially `normal_axis`), prefer
    /// [`Self::bond_crosses_in_domain`] so bonds wrapped across a periodic
    /// boundary are never spuriously severed.
    #[inline]
    pub fn bond_crosses(&self, xi: [f64; 3], xj: [f64; 3]) -> bool {
        self.bond_crosses_periodic(xi, xj, [false; 3], [0.0; 3])
    }

    /// Periodic-safe version of [`Self::bond_crosses`] respecting the periodic
    /// flags and box lengths of `domain`.
    ///
    /// Bonds that wrap across a periodic boundary along `normal_axis`
    /// (`|xj[a] - xi[a]| > 0.5 * L_a`) are never severed. On periodic in-plane
    /// axes with finite slit bounds, minimum-image displacement is used so the
    /// crossing coordinate is invariant to periodic wrapping and symmetric in
    /// `(xi, xj)`.
    #[inline]
    pub fn bond_crosses_in_domain(
        &self,
        xi: [f64; 3],
        xj: [f64; 3],
        domain: &Domain,
    ) -> bool {
        self.bond_crosses_periodic(xi, xj, domain.periodic_flags(), domain.size)
    }

    /// Low-level periodic-safe crossing predicate taking pre-fetched
    /// `pflags` and `box_size` so hot loops avoid repeated domain lookups.
    #[inline]
    pub fn bond_crosses_periodic(
        &self,
        xi: [f64; 3],
        xj: [f64; 3],
        pflags: [bool; 3],
        box_size: [f64; 3],
    ) -> bool {
        let a = self.normal_axis;
        if pflags[a] && box_size[a] > 0.0 && (xj[a] - xi[a]).abs() > 0.5 * box_size[a] {
            return false;
        }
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
                let cross = if pflags[axis] && box_size[axis] > 0.0 {
                    let l = box_size[axis];
                    let d_raw = xj[axis] - xi[axis];
                    let d_min = d_raw - l * (d_raw / l).round();
                    let raw_cross = xi[axis] + t * d_min;
                    if c_min.is_finite() && c_max.is_finite() {
                        let mid = 0.5 * (c_min + c_max);
                        mid + (raw_cross - mid) - l * ((raw_cross - mid) / l).round()
                    } else if d_raw.abs() > 0.5 * l {
                        let (p, q) = if xi[a] < xj[a] { (xi, xj) } else { (xj, xi) };
                        let t_canon = (self.plane_coord - p[a]) / (q[a] - p[a]);
                        let dq_raw = q[axis] - p[axis];
                        let dq_min = dq_raw - l * (dq_raw / l).round();
                        p[axis] + t_canon * dq_min
                    } else {
                        raw_cross
                    }
                } else {
                    xi[axis] + t * (xj[axis] - xi[axis])
                };
                if cross < c_min || cross > c_max {
                    return false;
                }
            }
        }
        true
    }
}

fn introduce_notch_with_periodicity(
    atoms: &Atom,
    pd: &mut PeriAtom,
    bond_store: &mut BondStore,
    notch: &PlanarNotch,
    map: &TagIndex,
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> u64 {
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal || pd.ref_pos.len() < nlocal || atoms.tag.len() < nlocal {
        return 0;
    }

    let mut severed = 0u64;
    for i in 0..nlocal {
        let tag_i = atoms.tag[i];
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
            // Canonicalize endpoint order by global atom tag so both ends of
            // every bond (including across MPI rank boundaries) evaluate the
            // exact same IEEE-754 arithmetic.
            let (p0, p1) = if tag_i < bond.partner_tag {
                (xi, pd.ref_pos[j])
            } else {
                (pd.ref_pos[j], xi)
            };
            if notch.bond_crosses_periodic(p0, p1, pflags, box_size) {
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

/// Severs all intact reference bonds crossing `notch` and updates
/// `PeriAtom::damage` in a single allocation-free SoA pass over local points
/// (without periodic boundary checks; prefer [`introduce_notch_in_domain`]
/// whenever any axis may be periodic).
///
/// Returns the number of bond-endpoints newly marked [`BOND_BROKEN`] on this
/// rank. Callers in MPI runs can sum this count across ranks with
/// `comm.all_reduce_sum_f64`.
///
/// For ordinary state-based (`soil_peri_state`) simulations that also maintain
/// `PeriStateAtom::intact_weighted_volume` and `PeriStateAtom::weighted_volume`,
/// prefer [`introduce_state_notch_in_domain`].
pub fn introduce_notch(
    atoms: &Atom,
    pd: &mut PeriAtom,
    bond_store: &mut BondStore,
    notch: &PlanarNotch,
    map: &TagIndex,
) -> u64 {
    introduce_notch_with_periodicity(atoms, pd, bond_store, notch, map, [false; 3], [0.0; 3])
}

/// Periodic-safe planar pre-notch severing helper for bond-based and general
/// peridynamic simulations.
///
/// Severs all intact reference bonds crossing `notch` (skipping bonds wrapped
/// across periodic boundaries in `domain`) and refreshes `PeriAtom::damage` in
/// a single allocation-free SoA pass over local points.
///
/// Returns the number of bond-endpoints newly marked [`BOND_BROKEN`] on this
/// rank. For ordinary state-based (`soil_peri_state`) simulations that also maintain
/// weighted-volume bookkeeping, use [`introduce_state_notch_in_domain`].
pub fn introduce_notch_in_domain(
    atoms: &Atom,
    pd: &mut PeriAtom,
    bond_store: &mut BondStore,
    domain: &Domain,
    notch: &PlanarNotch,
    map: &TagIndex,
) -> u64 {
    introduce_notch_with_periodicity(
        atoms,
        pd,
        bond_store,
        notch,
        map,
        domain.periodic_flags(),
        domain.size,
    )
}

/// Periodic-safe planar pre-notch severing helper for ordinary state-based
/// (`soil_peri_state`) simulations.
///
/// Severs all intact reference bonds crossing `notch` (respecting periodic
/// boundaries in `domain`) and refreshes both `PeriAtom::damage` and
/// `PeriStateAtom`'s `intact_weighted_volume` / `weighted_volume` bookkeeping
/// via [`refresh_state_damage_and_weighted_volume_in_domain`].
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
    let severed = introduce_notch_in_domain(atoms, pd, bond_store, domain, notch, map);
    refresh_state_damage_and_weighted_volume_in_domain(
        atoms, pd, st, bond_store, table, state_cfg, domain, map,
    );
    severed
}

#[cfg(test)]
mod tests {
    use super::*;
    use soil_peri_bond::BOND_INTACT;
    use soil_peri_state::{DamageWeightedVolume, InfluenceFn, PartialVolumeScheme, WeightedVolumeMode};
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
            pd.displacement.push([f64::NAN; 3]);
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
            surface_correction: soil_peri_state::SurfaceCorrection::None,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.05,
            dim: 3,
        };
        let table = PeriMaterialTable {
            horizon: 2.0,
            materials: Vec::new(),
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };
        let mut domain = Domain::new();
        domain.boundary_type = [soil_core::BoundaryType::Fixed; 3];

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
        for &m_ref in &st.ref_weighted_volume[..4] {
            assert!((m_ref - m_full).abs() < 1.0e-14);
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

    #[test]
    fn bond_crosses_in_domain_skips_periodic_normal_wrapped_bonds() {
        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Periodic,
        ];
        domain.size = [10.0, 10.0, 4.0];

        let notch = PlanarNotch::y_edge(5.0, 6.0);

        // Bond wrapped across periodic y = 0 / 10 seam: |9.5 - 0.5| = 9.0 > 5.0.
        // Without domain awareness, raw straddling would falsely sever it;
        // bond_crosses_in_domain must skip it symmetrically.
        assert!(notch.bond_crosses([2.0, 0.5, 1.0], [2.0, 9.5, 1.0]));
        assert!(!notch.bond_crosses_in_domain(
            [2.0, 0.5, 1.0],
            [2.0, 9.5, 1.0],
            &domain
        ));
        assert!(!notch.bond_crosses_in_domain(
            [2.0, 9.5, 1.0],
            [2.0, 0.5, 1.0],
            &domain
        ));

        // Genuine interior bond crossing y = 5.0 at x = 2.0 <= 6.0 is severed.
        assert!(notch.bond_crosses_in_domain(
            [2.0, 4.5, 1.0],
            [2.0, 5.5, 1.0],
            &domain
        ));
        assert!(notch.bond_crosses_in_domain(
            [2.0, 5.5, 1.0],
            [2.0, 4.5, 1.0],
            &domain
        ));

        // Interior bond past notch tip (x = 7.0 > 6.0) stays intact.
        assert!(!notch.bond_crosses_in_domain(
            [7.0, 4.5, 1.0],
            [7.0, 5.5, 1.0],
            &domain
        ));
    }

    #[test]
    fn bond_crosses_in_domain_wraps_periodic_in_plane_bounds_symmetrically() {
        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Fixed,
        ];
        domain.size = [10.0, 10.0, 4.0];

        // Finite center slit along y = 5.0 for x in [9.5, 10.5] (straddling periodic x=0/10).
        let slit = PlanarNotch::y_center(5.0, 9.5, 10.5);
        // Bond crossing y = 5.0 while wrapping across periodic x: (9.8, 4.5) <-> (0.2, 5.5)
        // Minimum-image crossing is at x = 10.0 (equivalent to 0.0) -> inside [9.5, 10.5].
        assert!(slit.bond_crosses_in_domain(
            [9.8, 4.5, 0.0],
            [0.2, 5.5, 0.0],
            &domain
        ));
        assert!(slit.bond_crosses_in_domain(
            [0.2, 5.5, 0.0],
            [9.8, 4.5, 0.0],
            &domain
        ));

        // Slit in interior x in [3.0, 7.0]: the same wrapped bond crosses at x = 0.0 -> outside.
        let interior_slit = PlanarNotch::y_center(5.0, 3.0, 7.0);
        assert!(!interior_slit.bond_crosses_in_domain(
            [9.8, 4.5, 0.0],
            [0.2, 5.5, 0.0],
            &domain
        ));
        assert!(!interior_slit.bond_crosses_in_domain(
            [0.2, 5.5, 0.0],
            [9.8, 4.5, 0.0],
            &domain
        ));
    }

    #[test]
    fn introduce_state_notch_in_domain_preserves_periodic_y_wrapped_bonds() {
        // 4 points at x = 1.0 in a periodic-y box of height L_y = 10.0:
        //   0: y = 0.5  <-- periodic-y bond (r0 = 1.0) to 3: y = 9.5
        //   1: y = 4.5  <-- interior bond   (r0 = 1.0) across y = 5.0 to 2: y = 5.5
        //   2: y = 5.5
        //   3: y = 9.5
        let coords = [
            [1.0, 0.5, 0.0],
            [1.0, 4.5, 0.0],
            [1.0, 5.5, 0.0],
            [1.0, 9.5, 0.0],
        ];
        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        let mut st = PeriStateAtom::new();
        let mut bond_store = BondStore::new();

        for (idx, &p) in coords.iter().enumerate() {
            // SAFETY: standalone unit-test fixture; layout is set below.
            unsafe { atoms.push_test_atom((idx + 1) as u32, p, 2.0, 1.0) };
            atoms.origin_index[idx] = -1;
            atoms.is_ghost[idx] = false;
            atoms.atom_type[idx] = 0;
            pd.ref_pos.push(p);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(1.0);
            pd.n0.push(1.0);
            pd.damage.push(0.0);
            st.theta.push(0.0);
            st.weighted_volume.push(0.0);
            st.ref_weighted_volume.push(0.0);
            st.intact_weighted_volume.push(0.0);
            st.surface_dilatation.push(1.0);
            st.surface_deviatoric.push(1.0);
            st.surface_directional.push([1.0; 3]);
            st.thermal_stretch.push(0.0);
            bond_store.bonds.push(Vec::new());
        }
        // Periodic wrapped pair (0 <-> 3) with r0 = 1.0.
        bond_store.bonds[0].push(BondEntry {
            partner_tag: 4,
            bond_type: BOND_INTACT,
            r0: 1.0,
        });
        bond_store.bonds[3].push(BondEntry {
            partner_tag: 1,
            bond_type: BOND_INTACT,
            r0: 1.0,
        });
        // Interior crossing pair (1 <-> 2) with r0 = 1.0.
        bond_store.bonds[1].push(BondEntry {
            partner_tag: 3,
            bond_type: BOND_INTACT,
            r0: 1.0,
        });
        bond_store.bonds[2].push(BondEntry {
            partner_tag: 2,
            bond_type: BOND_INTACT,
            r0: 1.0,
        });
        // SAFETY: nlocal = 4, nghost = 0, total = 4.
        unsafe { atoms.set_layout_unchecked(4, 0, 4) };
        let map = TagIndex::build(&atoms);

        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Fixed,
        ];
        domain.size = [10.0, 10.0, 4.0];

        let state_cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: soil_peri_state::SurfaceCorrection::None,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.05,
            dim: 3,
        };
        let table = PeriMaterialTable {
            horizon: 2.0,
            materials: Vec::new(),
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };

        refresh_state_damage_and_weighted_volume_in_domain(
            &atoms, &mut pd, &mut st, &bond_store, &table, &state_cfg, &domain, &map,
        );
        for i in 0..4 {
            st.ref_weighted_volume[i] = st.intact_weighted_volume[i];
            st.weighted_volume[i] = st.intact_weighted_volume[i];
        }

        let notch = PlanarNotch::y_edge(5.0, 5.0);
        let severed = introduce_state_notch_in_domain(
            &atoms, &mut pd, &mut st, &mut bond_store, &table, &state_cfg, &domain, &notch, &map,
        );
        // Only the interior pair (1 <-> 2) is severed (2 endpoints); periodic pair (0 <-> 3) stays intact.
        assert_eq!(severed, 2);
        assert_eq!(bond_store.bonds[0][0].bond_type, BOND_INTACT);
        assert_eq!(bond_store.bonds[3][0].bond_type, BOND_INTACT);
        assert_eq!(bond_store.bonds[1][0].bond_type, BOND_BROKEN);
        assert_eq!(bond_store.bonds[2][0].bond_type, BOND_BROKEN);

        assert!((pd.damage[0] - 0.0).abs() < 1e-15);
        assert!((pd.damage[3] - 0.0).abs() < 1e-15);
        assert!((pd.damage[1] - 1.0).abs() < 1e-15);
        assert!((pd.damage[2] - 1.0).abs() < 1e-15);

        // Periodic pair retains intact weighted volume m = r0 * V = 1.0; severed pair drops to 0.
        assert!((st.intact_weighted_volume[0] - 1.0).abs() < 1e-14);
        assert!((st.intact_weighted_volume[3] - 1.0).abs() < 1e-14);
        assert!((st.intact_weighted_volume[1] - 0.0).abs() < 1e-14);
        assert!((st.intact_weighted_volume[2] - 0.0).abs() < 1e-14);
    }

    /// Helper building a 2-atom fixture with custom tags, coordinates, and
    /// optional rank-split layout (`nlocal = 1` with atom 1 as ghost, or
    /// `nlocal = 2` with both local).
    fn make_pair_state_fixture(
        tags: [u32; 2],
        coords: [[f64; 3]; 2],
        r0: f64,
        nlocal: usize,
    ) -> (Atom, PeriAtom, PeriStateAtom, BondStore, TagIndex) {
        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        let mut st = PeriStateAtom::new();
        let mut bond_store = BondStore::new();

        for idx in 0..2 {
            let p = coords[idx];
            // SAFETY: standalone unit-test fixture; layout is set immediately below.
            unsafe { atoms.push_test_atom(tags[idx], p, 2.0, 1.0) };
            atoms.origin_index[idx] = -1;
            atoms.is_ghost[idx] = idx >= nlocal;
            atoms.atom_type[idx] = 0;
            pd.ref_pos.push(p);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(1.0);
            pd.n0.push(1.0);
            pd.damage.push(0.0);
            st.theta.push(0.0);
            st.weighted_volume.push(0.0);
            st.ref_weighted_volume.push(0.0);
            st.intact_weighted_volume.push(0.0);
            st.surface_dilatation.push(1.0);
            st.surface_deviatoric.push(1.0);
            st.surface_directional.push([1.0; 3]);
            st.thermal_stretch.push(0.0);
            bond_store.bonds.push(vec![BondEntry {
                partner_tag: tags[1 - idx],
                bond_type: BOND_INTACT,
                r0,
            }]);
        }
        let nghost = 2 - nlocal;
        // SAFETY: nlocal + nghost == 2 == pushed rows.
        unsafe { atoms.set_layout_unchecked(nlocal as u32, nghost as u32, 2) };
        let map = TagIndex::build(&atoms);
        (atoms, pd, st, bond_store, map)
    }

    fn default_test_state_cfg_and_table() -> (StateConfig, PeriMaterialTable) {
        let state_cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: soil_peri_state::SurfaceCorrection::None,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.05,
            dim: 3,
        };
        let table = PeriMaterialTable {
            horizon: 2.0,
            materials: Vec::new(),
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };
        (state_cfg, table)
    }

    #[test]
    fn introduce_notch_non_periodic_tag_canonical_symmetry_at_ulp_boundary() {
        // Find a concrete non-periodic crossing where raw (xi, xj) vs (xj, xi)
        // evaluate to distinct IEEE-754 crossing coordinates (1-ULP difference),
        // then place the slit upper bound at the smaller of the two so the raw
        // predicate disagrees on direction.
        let y_mid = 0.008;
        let mut found = None;
        for k in 1..200 {
            let xi = [0.007 + 1e-6 * k as f64, 0.0065, 0.0];
            let xj = [0.009 + 3e-6 * k as f64, 0.0105, 0.0];
            let t_ij = (y_mid - xi[1]) / (xj[1] - xi[1]);
            let c_ij = xi[0] + t_ij * (xj[0] - xi[0]);
            let t_ji = (y_mid - xj[1]) / (xi[1] - xj[1]);
            let c_ji = xj[0] + t_ji * (xi[0] - xj[0]);
            if c_ij != c_ji {
                let bound = c_ij.min(c_ji);
                let notch = PlanarNotch::y_edge(y_mid, bound);
                if notch.bond_crosses(xi, xj) != notch.bond_crosses(xj, xi) {
                    found = Some((xi, xj, notch));
                    break;
                }
            }
        }
        let (xi, xj, notch) =
            found.expect("expected a non-periodic 1-ULP asymmetric crossing pair");
        assert_ne!(
            notch.bond_crosses(xi, xj),
            notch.bond_crosses(xj, xi),
            "raw uncanonicalized predicate must disagree at the 1-ULP boundary"
        );

        let d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
        let r0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let (state_cfg, table) = default_test_state_cfg_and_table();
        let mut domain = Domain::new();
        domain.boundary_type = [soil_core::BoundaryType::Fixed; 3];
        domain.size = [0.02, 0.02, 0.02];

        for tags in [[10u32, 20u32], [20u32, 10u32]] {
            // Single-rank: introduce_notch must mark both endpoints identically.
            let (atoms1, mut pd1, mut st1, mut bs1, map1) =
                make_pair_state_fixture(tags, [xi, xj], r0, 2);
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms1, &mut pd1, &mut st1, &bs1, &table, &state_cfg, &domain, &map1,
            );
            for i in 0..2 {
                st1.ref_weighted_volume[i] = st1.intact_weighted_volume[i];
                st1.weighted_volume[i] = st1.intact_weighted_volume[i];
            }
            let sev1 = introduce_state_notch_in_domain(
                &atoms1, &mut pd1, &mut st1, &mut bs1, &table, &state_cfg, &domain, &notch, &map1,
            );
            assert_eq!(
                bs1.bonds[0][0].bond_type, bs1.bonds[1][0].bond_type,
                "single-rank bond endpoints must agree for tags {tags:?}"
            );
            assert_eq!(sev1 % 2, 0, "severed endpoint count must be even");

            // Simulated 2-rank split: Rank A owns atom 0 (ghost atom 1),
            // Rank B owns atom 1 (ghost atom 0).
            let (atoms_a, mut pd_a, mut st_a, mut bs_a, map_a) =
                make_pair_state_fixture(tags, [xi, xj], r0, 1);
            let (atoms_b, mut pd_b, mut st_b, mut bs_b, map_b) =
                make_pair_state_fixture([tags[1], tags[0]], [xj, xi], r0, 1);
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms_a, &mut pd_a, &mut st_a, &bs_a, &table, &state_cfg, &domain, &map_a,
            );
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms_b, &mut pd_b, &mut st_b, &bs_b, &table, &state_cfg, &domain, &map_b,
            );
            st_a.ref_weighted_volume[0] = st_a.intact_weighted_volume[0];
            st_a.weighted_volume[0] = st_a.intact_weighted_volume[0];
            st_b.ref_weighted_volume[0] = st_b.intact_weighted_volume[0];
            st_b.weighted_volume[0] = st_b.intact_weighted_volume[0];

            let sev_a = introduce_state_notch_in_domain(
                &atoms_a, &mut pd_a, &mut st_a, &mut bs_a, &table, &state_cfg, &domain, &notch,
                &map_a,
            );
            let sev_b = introduce_state_notch_in_domain(
                &atoms_b, &mut pd_b, &mut st_b, &mut bs_b, &table, &state_cfg, &domain, &notch,
                &map_b,
            );

            assert_eq!(
                bs_a.bonds[0][0].bond_type, bs_b.bonds[0][0].bond_type,
                "cross-rank bond endpoints must match for tags {tags:?}"
            );
            assert_eq!(bs_a.bonds[0][0].bond_type, bs1.bonds[0][0].bond_type);
            assert_eq!(sev_a + sev_b, sev1);
            assert_eq!(pd_a.damage[0], pd1.damage[0]);
            assert_eq!(pd_b.damage[0], pd1.damage[1]);
            assert!((st_a.weighted_volume[0] - st1.weighted_volume[0]).abs() < 1e-15);
            assert!((st_b.weighted_volume[0] - st1.weighted_volume[1]).abs() < 1e-15);
        }
    }

    #[test]
    fn introduce_state_notch_periodic_tag_canonical_symmetry_across_ranks() {
        // Periodic x and y domain (L_x = 10, L_y = 10, fixed z):
        // find a wrapped in-plane bond crossing y = 5.0 where raw
        // bond_crosses_in_domain(xi, xj) != bond_crosses_in_domain(xj, xi)
        // due to 1-ULP rounding at the slit upper bound.
        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Fixed,
        ];
        domain.size = [10.0, 10.0, 4.0];
        let l = domain.size[0];
        let y_mid = 5.0;

        let mut found = None;
        for k in 1..200 {
            let xi = [9.7 + 1e-4 * k as f64, 4.3, 0.0];
            let xj = [0.2 + 3e-4 * k as f64, 5.9, 0.0];
            let t_ij = (y_mid - xi[1]) / (xj[1] - xi[1]);
            let d_ij = (xj[0] - xi[0]) - l * ((xj[0] - xi[0]) / l).round();
            let raw_ij = xi[0] + t_ij * d_ij;
            let t_ji = (y_mid - xj[1]) / (xi[1] - xj[1]);
            let d_ji = (xi[0] - xj[0]) - l * ((xi[0] - xj[0]) / l).round();
            let raw_ji = xj[0] + t_ji * d_ji;

            let mid_est = 9.85;
            let c_ij = mid_est + (raw_ij - mid_est) - l * ((raw_ij - mid_est) / l).round();
            let c_ji = mid_est + (raw_ji - mid_est) - l * ((raw_ji - mid_est) / l).round();
            if c_ij != c_ji {
                let c_max = c_ij.min(c_ji);
                let c_min = c_max - 0.5;
                let notch = PlanarNotch::y_center(y_mid, c_min, c_max);
                if notch.bond_crosses_in_domain(xi, xj, &domain)
                    != notch.bond_crosses_in_domain(xj, xi, &domain)
                {
                    found = Some((xi, xj, notch));
                    break;
                }
            }
        }
        let (xi, xj, notch) =
            found.expect("expected a periodic 1-ULP asymmetric crossing pair");
        assert_ne!(
            notch.bond_crosses_in_domain(xi, xj, &domain),
            notch.bond_crosses_in_domain(xj, xi, &domain),
            "raw periodic predicate must disagree at the 1-ULP boundary"
        );

        let dx_min = (xj[0] - xi[0]) - l * ((xj[0] - xi[0]) / l).round();
        let dy = xj[1] - xi[1];
        let r0 = (dx_min * dx_min + dy * dy).sqrt();
        let (state_cfg, table) = default_test_state_cfg_and_table();

        for tags in [[100u32, 200u32], [200u32, 100u32]] {
            let (atoms1, mut pd1, mut st1, mut bs1, map1) =
                make_pair_state_fixture(tags, [xi, xj], r0, 2);
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms1, &mut pd1, &mut st1, &bs1, &table, &state_cfg, &domain, &map1,
            );
            for i in 0..2 {
                st1.ref_weighted_volume[i] = st1.intact_weighted_volume[i];
                st1.weighted_volume[i] = st1.intact_weighted_volume[i];
            }
            let sev1 = introduce_state_notch_in_domain(
                &atoms1, &mut pd1, &mut st1, &mut bs1, &table, &state_cfg, &domain, &notch, &map1,
            );
            assert_eq!(
                bs1.bonds[0][0].bond_type, bs1.bonds[1][0].bond_type,
                "single-rank periodic bond endpoints must agree for tags {tags:?}"
            );
            assert_eq!(sev1 % 2, 0);

            // Simulated 2-rank split across the y = 5.0 plane.
            let (atoms_a, mut pd_a, mut st_a, mut bs_a, map_a) =
                make_pair_state_fixture(tags, [xi, xj], r0, 1);
            let (atoms_b, mut pd_b, mut st_b, mut bs_b, map_b) =
                make_pair_state_fixture([tags[1], tags[0]], [xj, xi], r0, 1);
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms_a, &mut pd_a, &mut st_a, &bs_a, &table, &state_cfg, &domain, &map_a,
            );
            refresh_state_damage_and_weighted_volume_in_domain(
                &atoms_b, &mut pd_b, &mut st_b, &bs_b, &table, &state_cfg, &domain, &map_b,
            );
            st_a.ref_weighted_volume[0] = st_a.intact_weighted_volume[0];
            st_a.weighted_volume[0] = st_a.intact_weighted_volume[0];
            st_b.ref_weighted_volume[0] = st_b.intact_weighted_volume[0];
            st_b.weighted_volume[0] = st_b.intact_weighted_volume[0];

            let sev_a = introduce_state_notch_in_domain(
                &atoms_a, &mut pd_a, &mut st_a, &mut bs_a, &table, &state_cfg, &domain, &notch,
                &map_a,
            );
            let sev_b = introduce_state_notch_in_domain(
                &atoms_b, &mut pd_b, &mut st_b, &mut bs_b, &table, &state_cfg, &domain, &notch,
                &map_b,
            );

            assert_eq!(
                bs_a.bonds[0][0].bond_type, bs_b.bonds[0][0].bond_type,
                "cross-rank periodic bond endpoints must match for tags {tags:?}"
            );
            assert_eq!(bs_a.bonds[0][0].bond_type, bs1.bonds[0][0].bond_type);
            assert_eq!(sev_a + sev_b, sev1);
            assert_eq!(pd_a.damage[0], pd1.damage[0]);
            assert_eq!(pd_b.damage[0], pd1.damage[1]);
            assert!((st_a.weighted_volume[0] - st1.weighted_volume[0]).abs() < 1e-15);
            assert!((st_b.weighted_volume[0] - st1.weighted_volume[1]).abs() < 1e-15);
        }

        // Also verify a periodic-y wrapped bond across the y = 0 / 10 seam
        // stays intact symmetrically on both ranks.
        let (atoms_a, mut pd_a, mut st_a, mut bs_a, map_a) =
            make_pair_state_fixture([1, 2], [[9.8, 0.4, 0.0], [9.8, 9.6, 0.0]], 0.8, 1);
        let (atoms_b, mut pd_b, mut st_b, mut bs_b, map_b) =
            make_pair_state_fixture([2, 1], [[9.8, 9.6, 0.0], [9.8, 0.4, 0.0]], 0.8, 1);
        let sev_a = introduce_state_notch_in_domain(
            &atoms_a, &mut pd_a, &mut st_a, &mut bs_a, &table, &state_cfg, &domain, &notch, &map_a,
        );
        let sev_b = introduce_state_notch_in_domain(
            &atoms_b, &mut pd_b, &mut st_b, &mut bs_b, &table, &state_cfg, &domain, &notch, &map_b,
        );
        assert_eq!(sev_a, 0);
        assert_eq!(sev_b, 0);
        assert_eq!(bs_a.bonds[0][0].bond_type, BOND_INTACT);
        assert_eq!(bs_b.bonds[0][0].bond_type, BOND_INTACT);
    }
}
