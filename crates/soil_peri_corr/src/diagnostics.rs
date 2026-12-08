//! Diagnostic helpers for correspondence peridynamics (`soil_peri_corr`):
//!
//! - [`cauchy_from_f_and_pk1`]: Piola push-forward from first Piola-Kirchhoff
//!   stress `P` and deformation gradient `F` to Cauchy stress
//!   `sigma = (1 / det(F)) * P * F^T`.
//! - [`corr_interior_mask`], [`InteriorMask`], [`DEFAULT_INTERIOR_SLACK`]:
//!   classification of local points into family-complete (`interior`) and
//!   surface-free (`deep_interior`) masks using `PeriCorrAtom::shape_trace` and
//!   intact bonds in `BondStore`.

use soil_core::BondStore;

use crate::plugin::{PeriCorrAtom, TagIndex, BOND_INTACT};
use crate::tensor::{det, mul, transpose, Mat3};

/// Default relative slack below `max(shape_trace)` for classifying a point as
/// family-complete (interior).
pub const DEFAULT_INTERIOR_SLACK: f64 = 1.0e-9;

/// Push-forward of the first Piola-Kirchhoff stress tensor `P` to the Cauchy
/// stress tensor:
///
/// ```text
/// sigma = (1 / det(F)) * P * F^T
/// ```
///
/// Returns `None` if `det(F) <= 0` or `det(F)` is non-finite.
pub fn cauchy_from_f_and_pk1(f: &Mat3, p: &Mat3) -> Option<Mat3> {
    let j = det(f);
    if !j.is_finite() || j <= 0.0 {
        return None;
    }
    let p_ft = mul(p, &transpose(f));
    let inv_j = 1.0 / j;
    let mut s = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            s[r][c] = p_ft[r][c] * inv_j;
        }
    }
    Some(s)
}

/// Interior and deep-interior point masks for a correspondence point cloud.
///
/// - `interior[i]` is `true` when local point `i` has a complete reference
///   family (`shape_trace[i] >= (1 - rel_slack) * shape_trace_max` with
///   `shape_trace_max > 0`).
/// - `deep_interior[i]` is `true` when `interior[i]` is `true`, the point has
///   at least one bond, and every intact bond partner `j` is local (`j < nlocal`)
///   and satisfies `interior[j]`. Deep-interior points have zero surface-effect
///   contamination in their pairwise correspondence force sum.
#[derive(Clone, Debug)]
pub struct InteriorMask {
    /// Per-local-point flag indicating a family-complete interior point.
    pub interior: Vec<bool>,
    /// Per-local-point flag indicating a deep-interior point whose intact
    /// family lies entirely inside `interior`.
    pub deep_interior: Vec<bool>,
    /// Maximum reference shape-tensor trace `tr(K)` across local points.
    pub shape_trace_max: f64,
}

impl InteriorMask {
    /// Number of local points classified as `interior`.
    pub fn n_interior(&self) -> usize {
        self.interior.iter().filter(|&&b| b).count()
    }

    /// Number of local points classified as `deep_interior`.
    pub fn n_deep_interior(&self) -> usize {
        self.deep_interior.iter().filter(|&&b| b).count()
    }
}

/// Classifies local points `0..nlocal` into family-complete (`interior`) and
/// surface-free (`deep_interior`) sets using `PeriCorrAtom::shape_trace` and
/// intact bonds in `BondStore`.
///
/// A typical relative slack is [`DEFAULT_INTERIOR_SLACK`] (`1e-9`).
pub fn corr_interior_mask(
    nlocal: usize,
    corr: &PeriCorrAtom,
    bond_store: &BondStore,
    tag_map: &TagIndex,
    rel_slack: f64,
) -> InteriorMask {
    let shape_trace_max = corr
        .shape_trace
        .iter()
        .take(nlocal)
        .copied()
        .fold(0.0f64, f64::max);

    if nlocal == 0 || shape_trace_max <= 0.0 {
        return InteriorMask {
            interior: vec![false; nlocal],
            deep_interior: vec![false; nlocal],
            shape_trace_max,
        };
    }

    let threshold = (1.0 - rel_slack) * shape_trace_max;
    let interior: Vec<bool> = (0..nlocal)
        .map(|i| corr.shape_trace[i] >= threshold)
        .collect();

    let deep_interior: Vec<bool> = (0..nlocal)
        .map(|i| {
            let bonds = bond_store.bonds.get(i);
            interior[i]
                && bonds.is_some_and(|list| {
                    !list.is_empty()
                        && list.iter().all(|b| {
                            b.bond_type != BOND_INTACT
                                || tag_map
                                    .get(b.partner_tag)
                                    .is_some_and(|j| j < nlocal && interior[j])
                        })
                })
        })
        .collect();

    InteriorMask {
        interior,
        deep_interior,
        shape_trace_max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo_hookean::NeoHookean;
    use crate::plugin::tag_index_map;
    use crate::tensor::{frob, identity, rotation, sub};
    use soil_core::{Atom, AtomDataRegistry, BondEntry, ParticleStore, Real};

    #[test]
    fn cauchy_from_f_and_pk1_matches_neo_hookean_and_is_objective() {
        let nh = NeoHookean::from_youngs(1.0e9, 0.3);
        let cases: [Mat3; 3] = [
            [[1.25, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.9]],
            [[1.0, 0.35, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.15, 0.2, -0.05], [0.05, 0.95, 0.1], [0.0, -0.08, 1.05]],
        ];
        let r = rotation(&[1.0, -2.0, 3.0], 0.7);
        let r_t = transpose(&r);

        for f in &cases {
            let p = nh.pk1(f).expect("valid F");
            let sigma = cauchy_from_f_and_pk1(f, &p).expect("det(F) > 0");
            let sigma_ref = nh.cauchy(f).expect("valid F");
            let scale = frob(&sigma_ref).max(1.0);

            assert!(
                frob(&sub(&sigma, &sigma_ref)) / scale < 1e-14,
                "push-forward must match NeoHookean::cauchy"
            );
            assert!(
                frob(&sub(&sigma, &transpose(&sigma))) / scale < 1e-12,
                "Cauchy stress must be symmetric"
            );

            // Frame indifference: F' = R F, P' = R P => sigma' = R sigma R^T.
            let f_rot = mul(&r, f);
            let p_rot = mul(&r, &p);
            let sigma_rot = cauchy_from_f_and_pk1(&f_rot, &p_rot).expect("det(R F) > 0");
            let expected_rot = mul(&mul(&r, &sigma), &r_t);
            assert!(
                frob(&sub(&sigma_rot, &expected_rot)) / scale < 1e-12,
                "Cauchy push-forward must satisfy objectivity"
            );
        }
    }

    #[test]
    fn cauchy_from_f_and_pk1_rejects_nonpositive_or_nonfinite_det() {
        let p = identity();
        let singular = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(cauchy_from_f_and_pk1(&singular, &p).is_none());

        let inverted = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(cauchy_from_f_and_pk1(&inverted, &p).is_none());

        let mut nan_f = identity();
        nan_f[1][1] = f64::NAN;
        assert!(cauchy_from_f_and_pk1(&nan_f, &p).is_none());
    }

    #[test]
    fn corr_interior_mask_separates_boundary_interior_and_deep_interior() {
        let mut atoms = Atom::new();
        let reg = AtomDataRegistry::new();
        for tag in 0..5u32 {
            let next = atoms.natoms() + 1;
            ParticleStore::new(&mut atoms, &reg)
                .push_default_local(next)
                .expect("push local atom");
            let i = atoms.len() - 1;
            atoms.tag[i] = tag;
            atoms.pos[i] = [tag as Real, 0.0 as Real, 0.0 as Real];
        }
        let map = tag_index_map(&atoms);

        let mut corr = PeriCorrAtom::new();
        // 0: deep interior (all intact bonds to interior points 1, 2)
        // 1: interior, bonded to boundary point 3 -> NOT deep interior
        // 2: interior, intact bond to 0, broken bond to boundary 3 -> deep interior
        // 3: boundary (shape_trace = 0.7 < 1.0)
        // 4: interior shape_trace = 1.0, but empty bond list -> NOT deep interior
        corr.shape_trace = vec![1.0, 1.0 - 1e-12, 1.0, 0.7, 1.0];

        let mk_bond = |partner_tag: u32, bond_type: u32| BondEntry {
            partner_tag,
            bond_type,
            r0: 1.0,
        };

        let mut bond_store = BondStore::new();
        bond_store.bonds = vec![
            vec![mk_bond(1, BOND_INTACT), mk_bond(2, BOND_INTACT)],
            vec![mk_bond(0, BOND_INTACT), mk_bond(3, BOND_INTACT)],
            vec![mk_bond(0, BOND_INTACT), mk_bond(3, BOND_INTACT + 1)],
            vec![mk_bond(1, BOND_INTACT)],
            vec![],
        ];

        let mask = corr_interior_mask(5, &corr, &bond_store, &map, DEFAULT_INTERIOR_SLACK);
        assert!((mask.shape_trace_max - 1.0).abs() < 1e-15);
        assert_eq!(mask.interior, vec![true, true, true, false, true]);
        assert_eq!(mask.deep_interior, vec![true, false, true, false, false]);
        assert_eq!(mask.n_interior(), 4);
        assert_eq!(mask.n_deep_interior(), 2);

        // Zero shape_trace yields empty masks.
        corr.shape_trace = vec![0.0; 5];
        let zero_mask = corr_interior_mask(5, &corr, &bond_store, &map, DEFAULT_INTERIOR_SLACK);
        assert_eq!(zero_mask.n_interior(), 0);
        assert_eq!(zero_mask.n_deep_interior(), 0);
    }
}
