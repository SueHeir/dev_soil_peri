//! The current vector of a bond in a periodic box, at any deformation.
//!
//! [`PeriAtom::displacement`] counts the box widths a point has crossed, so the bond vector is the
//! reference one plus the difference of two displacements, whatever the bond's length. That sum
//! only selects the periodic image; the vector itself is the difference of the two positions.

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, Domain};

use crate::PeriAtom;

/// Current bond vector `raw = x_j - x_i`, wrapped to the image that belongs to the bond of rows `i` and `j`.
#[inline]
pub fn deformed_bond(
    raw: [f64; 3],
    pd: &PeriAtom,
    i: usize,
    j: usize,
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    deformed_bond_from(raw, pd, i, j, pflags, box_size, box_size)
}

/// [`deformed_bond`] for a box whose size was `ref_size` in the reference shape.
#[inline]
pub fn deformed_bond_from(
    mut raw: [f64; 3],
    pd: &PeriAtom,
    i: usize,
    j: usize,
    pflags: [bool; 3],
    box_size: [f64; 3],
    ref_size: [f64; 3],
) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            let xi = pd.ref_pos[j][k] - pd.ref_pos[i][k];
            // A whole number of box widths, up to round-off.
            let gap = raw[k] - xi - (pd.displacement[j][k] - pd.displacement[i][k]);
            if !(gap.abs() < 0.5 * box_size[k] && xi.abs() < 0.5 * ref_size[k]) {
                raw[k] -= box_size[k] * widths(raw[k], xi, gap, box_size[k], ref_size[k]);
            }
        }
    }
    raw
}

/// Box widths to take off `raw`; without a tracked displacement, those that leave the shortest vector.
#[cold]
fn widths(raw: f64, xi: f64, gap: f64, size: f64, ref_size: f64) -> f64 {
    if gap.is_nan() {
        (raw / size).round()
    } else {
        (gap / size).round() + (xi / ref_size).round()
    }
}

impl PeriAtom {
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
        let (x, pflags) = (atoms.pos[i].map(f64::from), domain.periodic_flags());
        std::array::from_fn(|k| {
            if pflags[k] && domain.size[k] > 0.0 {
                (self.ref_pos[i][k] + self.displacement[i][k] - x[k]) / domain.size[k]
            } else {
                0.0
            }
        })
    }

    /// Recounts the box crossings of a local row whose position was overwritten by one less than half a width away.
    pub fn recount(&mut self, i: usize, atoms: &mut Atom, domain: &Domain) {
        if self.displacement[i][0].is_nan() {
            return;
        }
        atoms.image[i] = self.crossings(i, atoms, domain).map(|n| n.round() as i32);
        self.track(i, atoms, domain.size);
    }

    /// Takes the box crossings of local row `i` from its stored displacement; false if they are not whole.
    pub(crate) fn restore_crossings(&self, i: usize, atoms: &mut Atom, domain: &Domain) -> bool {
        let n = self.crossings(i, atoms, domain);
        atoms.image[i] = n.map(|n| n.round() as i32);
        n.iter().all(|n| (n - n.round()).abs() < 0.25)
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
    for i in 0..atoms.nlocal() as usize {
        pd.track(i, &atoms, domain.size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y: [bool; 3] = [false, true, false];
    const BOX: [f64; 3] = [1.0, 5.0, 1.0];

    fn pair(u: f64) -> PeriAtom {
        let mut pd = PeriAtom::new();
        for (ref_pos, displacement) in [([0.0, 4.5, 0.0], 7.0), ([2.0, 0.5, 0.0], 7.0 + u)] {
            pd.ref_pos.push(ref_pos);
            pd.displacement.push([0.0, displacement, 0.0]);
        }
        pd
    }

    #[test]
    fn a_bond_of_any_length_is_exact() {
        // The reference bond is (2, 1) across the boundary.
        for u in [0.0, 1.8, 2.6, -9.0, 44.0] {
            let pd = pair(u);
            for wrap in [-10.0, -5.0, 0.0, 5.0] {
                let d = deformed_bond([2.0, 1.0 + u + wrap, 0.0], &pd, 0, 1, Y, BOX);
                assert!((d[1] - 1.0 - u).abs() < 1.0e-12, "{d:?}");
                let back = deformed_bond([-2.0, -1.0 - u - wrap, 0.0], &pd, 1, 0, Y, BOX);
                assert_eq!(back, d.map(|v| -v));
            }
        }
        let free = deformed_bond([7.0, 0.0, 9.0], &pair(0.0), 0, 0, Y, BOX);
        assert_eq!(free, [7.0, 0.0, 9.0]);
    }

    #[test]
    fn an_untracked_bond_takes_the_shortest_vector() {
        let mut pd = pair(0.0);
        pd.displacement[1] = [f64::NAN; 3];
        let d = deformed_bond([2.0, -4.0, 0.0], &pd, 0, 1, Y, BOX);
        assert_eq!(d, [2.0, 1.0, 0.0]);
    }
}
