//! Detection of periodic axes too narrow for a bond to name its partner's image.
//!
//! A bond stores its partner's tag, so it can hold one periodic image only. If another image of
//! the partner, or of the point itself, also has weight in the family, that bond is missing.

use soil_core::{CommResource, Domain};

use crate::FamilyQuadrature;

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
    pub(crate) fn finish_resumed(self, comm: &CommResource) {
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
