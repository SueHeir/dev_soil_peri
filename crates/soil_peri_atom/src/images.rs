//! Detection of periodic axes too narrow for a bond to name its partner's image.
//!
//! A bond stores its partner's tag, so it can hold one periodic image only. If another image of
//! the partner, or of the point itself, also has weight in the family, that bond is missing.

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, BondStore, CommResource, Domain};

use crate::resume::{wrong_box, RESIZED};
use crate::{FamilyQuadrature, PeriAtom, PeriMaterialTable};

/// Relative distance by which an image on the horizon counts as inside it.
const EDGE: f64 = 1.0e-9;
/// Partial-volume fraction below which a missing image does not matter.
const NO_WEIGHT: f64 = 1.0e-6;

/// Records, while a family is built, the axes on which a bond is missing.
pub struct ImageCheck {
    pflags: [bool; 3],
    box_size: [f64; 3],
    horizon: f64,
    family: FamilyQuadrature,
    /// Largest search radius for which each axis was too narrow, zero if none.
    narrow: [f64; 3],
}

impl ImageCheck {
    /// A check for families of `horizon` in `domain`.
    pub fn new(domain: &Domain, horizon: f64, family: FamilyQuadrature) -> Self {
        ImageCheck {
            pflags: domain.periodic_flags(),
            box_size: domain.size,
            horizon,
            family,
            narrow: [0.0; 3],
        }
    }

    /// Checks a member at minimum-image separation `d` with cell `volume`; `d = 0` is the point itself.
    #[inline]
    pub fn visit(&mut self, d: [f64; 3], volume: f64) {
        for axis in 0..3 {
            if !self.pflags[axis] || self.box_size[axis] <= 0.0 {
                continue;
            }
            let mut image = d;
            image[axis] = self.box_size[axis] - d[axis].abs();
            let r = (image[0] * image[0] + image[1] * image[1] + image[2] * image[2]).sqrt();
            let FamilyQuadrature {
                partial_volume,
                dim,
            } = self.family;
            let r = r * (1.0 - EDGE);
            if partial_volume.fraction_for_volume(r, self.horizon, volume, dim) > NO_WEIGHT {
                let search = partial_volume.search_radius_for_volume(self.horizon, volume, dim);
                self.narrow[axis] = self.narrow[axis].max(search);
            }
        }
    }

    /// Panics on every rank if any rank found a missing bond; every rank must call it.
    pub fn finish(self, comm: &CommResource) {
        self.stop_if_narrow(comm, "");
    }

    /// [`Self::finish`] for families read from a checkpoint.
    fn finish_resumed(self, comm: &CommResource) {
        let cause = "cannot resume this checkpoint, whose families miss bonds; restart from step 0 in a wider box: ";
        self.stop_if_narrow(comm, cause);
    }

    fn stop_if_narrow(self, comm: &CommResource, cause: &str) {
        let narrow = self.narrow.map(|search| -comm.all_reduce_min_f64(-search));
        let axes: Vec<String> = (0..3)
            .filter(|&axis| narrow[axis] > 0.0)
            .map(|axis| {
                format!(
                    "the periodic {} axis is too narrow: it is {:.6e} m wide and must be wider than {:.6e} m",
                    ["x", "y", "z"][axis],
                    self.box_size[axis],
                    2.0 * narrow[axis]
                )
            })
            .collect();
        assert!(
            axes.is_empty(),
            "{cause}{} (twice the search radius of the peridynamic family). A point has a neighbour \
             within reach through two periodic images, and a bond can hold only one of them",
            axes.join("; ")
        );
    }
}

/// Whether this run resumed a checkpoint that already holds families, and they are still unchecked.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResumedFamilies(pub bool);

/// Update system (first step after a resume): stops every rank if the stored families miss bonds.
pub fn check_resumed_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut resumed: ResMut<ResumedFamilies>,
) {
    if !std::mem::take(&mut resumed.0) {
        return;
    }
    let (Some(family), Some(store)) = (table.family, registry.get::<BondStore>()) else {
        return;
    };
    let pd = registry.expect::<PeriAtom>("check_resumed_families");
    let mut rows = vec![usize::MAX; atoms.tag.iter().max().map_or(0, |&tag| tag as usize + 1)];
    for (row, &tag) in atoms.tag.iter().enumerate() {
        rows[tag as usize] = row;
    }
    let mut images = ImageCheck::new(&domain, table.horizon, family);
    images.box_size = pd.reference_size(domain.size);
    let pflags = domain.periodic_flags();
    let untracked = pd.other_box[0].is_infinite();
    let (mut crossed, mut unknown) = ([0.0; 3], 0.0);
    for (i, bonds) in store.bonds.iter().enumerate().take(atoms.nlocal() as usize) {
        images.visit([0.0; 3], pd.volume[i]);
        for bond in bonds {
            let Some(&j) = rows.get(bond.partner_tag as usize).filter(|&&j| j != usize::MAX) else {
                continue;
            };
            let xi = pd.reference_bond(i, j, pflags, domain.size);
            images.visit(xi, pd.volume[j]);
            let length = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
            for k in 0..3 {
                if xi[k] != pd.ref_pos[j][k] - pd.ref_pos[i][k] {
                    crossed[k] = 1.0;
                    if untracked && (length - bond.r0).abs() > RESIZED * bond.r0 {
                        unknown = 1.0;
                    }
                }
            }
        }
    }
    images.finish_resumed(&comm);
    for k in (0..3).filter(|&k| pd.other_box[k].is_finite()) {
        let (written, now) = (pd.other_box[k], pd.resumed_box[k]);
        assert!(comm.all_reduce_sum_f64(crossed[k]) == 0.0, "{}", wrong_box(k, written, now));
    }
    assert!(
        comm.all_reduce_sum_f64(unknown) == 0.0,
        "cannot resume this checkpoint: its bonds were built in a periodic box of another width, \
         which the version that wrote it did not record. Finish the run with that version, or \
         restart from step 0"
    );
}
