//! The current vector of a bond in a periodic box, at any deformation.
//!
//! [`PeriAtom::displacement`] counts the box widths a point has crossed. A row therefore knows the
//! place its point had in the reference shape next to its present copy. The box widths between two
//! such places are those between the two copies, whatever the length of the bond. Reference
//! positions belong to the box of the first step, [`PeriAtom::reference_box`], also if it changes size.

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, Domain};

use crate::{PeriAtom, PeriMaterialTable};

/// Bits of a [`PeriAtom::place`] below one box width; the others tell bonds of up to 2048 widths apart.
const FRACTION: u32 = 20;

/// Current bond vector `raw = x_j - x_i`, wrapped to the image that belongs to the bond of rows `i` and `j`.
///
/// Without places, as before the first step, it is the shortest image.
#[inline]
pub fn deformed_bond(
    raw: [f64; 3],
    pd: &PeriAtom,
    i: usize,
    j: usize,
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let (Some(a), Some(b)) = (pd.place.get(i), pd.place.get(j)) else {
        return shortest(raw, pflags, box_size);
    };
    let widths: [i32; 3] = std::array::from_fn(|k| {
        let half = 1 << (FRACTION - 1);
        b[k].wrapping_sub(a[k]).wrapping_add(half) >> FRACTION
    });
    if widths[0] | widths[1] | widths[2] == 0 {
        return raw;
    }
    std::array::from_fn(|k| raw[k] - box_size[k] * f64::from(widths[k]))
}

#[cold]
fn shortest(mut d: [f64; 3], pflags: [bool; 3], size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && size[k] > 0.0 {
            d[k] -= size[k] * (d[k] / size[k]).round();
        }
    }
    d
}

impl PeriAtom {
    /// Width of the box to wrap reference positions with; `current` in a run without [`track_displacements`].
    #[inline]
    pub fn reference_size(&self, current: [f64; 3]) -> [f64; 3] {
        if self.reference_box[0].is_nan() {
            current
        } else {
            self.reference_box
        }
    }

    /// Reference vector of the bond of rows `i` and `j` in a box that is now `box_size` wide.
    #[inline]
    pub fn reference_bond(
        &self,
        i: usize,
        j: usize,
        pflags: [bool; 3],
        box_size: [f64; 3],
    ) -> [f64; 3] {
        let size = self.reference_size(box_size);
        std::array::from_fn(|k| {
            let d = self.ref_pos[j][k] - self.ref_pos[i][k];
            if pflags[k] && size[k] > 0.0 {
                d - size[k] * (d / size[k]).round()
            } else {
                d
            }
        })
    }

    /// Sets the displacement of local row `i` from its position and its count of box crossings.
    #[inline]
    pub fn track(&mut self, i: usize, atoms: &Atom, size: [f64; 3]) {
        let x = atoms.pos[i].map(f64::from);
        for k in 0..3 {
            let crossed = f64::from(atoms.image[i][k]) * size[k];
            self.displacement[i][k] = x[k] + crossed - self.ref_pos[i][k];
        }
    }

    /// Whole box widths between the tracked place of row `i` and its position.
    fn crossings(&self, i: usize, atoms: &Atom, domain: &Domain) -> [f64; 3] {
        self.crossings_of(i, atoms, domain.periodic_flags(), domain.size)
    }

    /// [`Self::crossings`] of a box of another width.
    fn crossings_of(&self, i: usize, atoms: &Atom, pflags: [bool; 3], size: [f64; 3]) -> [f64; 3] {
        let x = atoms.pos[i].map(f64::from);
        std::array::from_fn(|k| {
            if pflags[k] && size[k] > 0.0 {
                (self.ref_pos[i][k] + self.displacement[i][k] - x[k]) / size[k]
            } else {
                0.0
            }
        })
    }

    /// Sets the place of every row, in fractions of a box width that wrap around after many widths.
    fn place_references(&mut self, atoms: &Atom, domain: &Domain) {
        let mut place = std::mem::take(&mut self.place);
        place.clear();
        let (pflags, one) = (domain.periodic_flags(), f64::from(1 << FRACTION));
        let reference = self.reference_size(domain.size);
        if pflags.contains(&true) {
            place.extend((0..atoms.len()).map(|i| {
                let crossed = self.crossings(i, atoms, domain);
                std::array::from_fn(|k| {
                    if pflags[k] && domain.size[k] > 0.0 {
                        let inside = (self.ref_pos[i][k] / reference[k] * one).floor();
                        (inside - crossed[k].round() * one) as i64 as i32
                    } else {
                        0
                    }
                })
            }));
        }
        self.place = place;
    }

    /// Recounts the box crossings of a local row whose position was overwritten by one less than half a width away.
    pub fn recount(&mut self, i: usize, atoms: &mut Atom, domain: &Domain) {
        if self.displacement[i][0].is_nan() {
            return;
        }
        atoms.image[i] = self.crossings(i, atoms, domain).map(|n| n.round() as i32);
        self.track(i, atoms, domain.size);
    }

    /// Takes the box crossings of local row `i` from the displacement stored in a box of width [`Self::current_box`].
    pub(crate) fn restore_crossings(&self, i: usize, atoms: &mut Atom, pflags: [bool; 3]) {
        let n = self.crossings_of(i, atoms, pflags, self.current_box);
        atoms.image[i] = n.map(|n| n.round() as i32);
    }
}

/// Update system (once ghost points are current): sets [`PeriAtom::place`] of every row and stores its cell edge.
pub fn place_references(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    table: Res<PeriMaterialTable>,
) {
    assert!(
        !domain.triclinic || domain.periodic_flags() == [false; 3],
        "peridynamics does not support a tilted periodic box, as made by [deform] xy: a bond across a \
         tilted boundary would get a wrong vector. Shear the body between fixed boundaries instead"
    );
    let mut pd = registry.expect_mut::<PeriAtom>("place_references");
    pd.place_references(&atoms, &domain);
    if let Some(family) = table.family {
        pd.store_edges(family.dim);
    }
}

/// Update system (after the periodic wrap): records the displacement of every local point.
pub fn track_displacements(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    untracked: Res<crate::UntrackedCheckpoint>,
) {
    if *untracked != crate::UntrackedCheckpoint::None {
        return;
    }
    let mut pd = registry.expect_mut::<PeriAtom>("track_displacements");
    pd.current_box = domain.size;
    for i in 0..atoms.nlocal() as usize {
        pd.track(i, &atoms, domain.size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y: [bool; 3] = [false, true, false];
    const BOX: [f64; 3] = [1.0, 5.0, 1.0];

    /// Two points whose reference bond is (2, 1) across the boundary, and their positions.
    fn pair(u: [f64; 2], image: [i32; 2]) -> (PeriAtom, [f64; 2]) {
        let (mut pd, mut atoms, mut domain) = (PeriAtom::new(), Atom::new(), Domain::new());
        domain.size = BOX;
        domain.boundary_type[1] = soil_core::BoundaryType::Periodic;
        let x = [4.5, 0.5];
        for i in 0..2 {
            let y = x[i] + u[i] - 5.0 * f64::from(image[i]);
            // SAFETY: the store has no other rows or extensions.
            unsafe { atoms.push_test_atom(i as u32, [0.0, y, 0.0], 1.0, 1.0) };
            pd.ref_pos.push([2.0 * i as f64, x[i], 0.0]);
            pd.displacement.push([0.0, u[i], 0.0]);
        }
        pd.place_references(&atoms, &domain);
        (pd, [atoms.pos[0][1], atoms.pos[1][1]])
    }

    #[test]
    fn a_bond_of_any_length_is_exact() {
        for u in [0.0, 1.8, 2.6, -9.0, 44.0, -701.0] {
            for image in [[0, 0], [1, 0], [-3, 2], [150, 149]] {
                let (pd, x) = pair([7.0, 7.0 + u], image);
                let d = deformed_bond([2.0, x[1] - x[0], 0.0], &pd, 0, 1, Y, BOX);
                assert!((d[1] - 1.0 - u).abs() < 1.0e-9, "{u} {image:?}: {d:?}");
                let back = deformed_bond([-2.0, x[0] - x[1], 0.0], &pd, 1, 0, Y, BOX);
                assert_eq!(back, d.map(|v| -v));
            }
        }
    }

    #[test]
    fn a_bond_without_places_takes_the_shortest_vector() {
        let d = deformed_bond([2.0, -4.0, 7.0], &PeriAtom::new(), 0, 1, Y, BOX);
        assert_eq!(d, [2.0, 1.0, 7.0]);
    }
}
