//! Which periodic image a bond connects to while the body deforms.
//!
//! A bond keeps the image it had in the reference shape: of all images of the partner, the one
//! whose separation is nearest to the reference bond vector. That image is certain while the ends
//! have moved less than half the box relative to each other, and [`guard_bond_images`] stops the
//! run before.

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, BondStore, CommResource, Domain};

use crate::{ImageCheck, PeriAtom, PeriMaterialTable};

/// `bond_type` of an intact bond in every tier.
const INTACT: u32 = 0;
/// Relative motion of a bond's ends, in box widths, at which the run stops.
const LIMIT: f64 = 0.45;

/// Separation nearest to zero among the images of `d`.
#[inline]
fn nearest(d: f64, size: f64) -> f64 {
    if d.abs() < 0.5 * size {
        d
    } else {
        d - size * (d / size).round()
    }
}

/// Current bond vector `raw = x_j - x_i`, wrapped to the image of the reference bond `ref_j - ref_i`.
#[inline]
pub fn deformed_bond(
    raw: [f64; 3],
    ref_i: [f64; 3],
    ref_j: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    deformed_bond_from(raw, ref_i, ref_j, pflags, box_size, box_size)
}

/// [`deformed_bond`] for a box whose size was `ref_size` in the reference shape.
#[inline]
pub fn deformed_bond_from(
    mut raw: [f64; 3],
    ref_i: [f64; 3],
    ref_j: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
    ref_size: [f64; 3],
) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            let moved = raw[k] - nearest(ref_j[k] - ref_i[k], ref_size[k]);
            if moved.abs() >= 0.5 * box_size[k] {
                raw[k] -= box_size[k] * (moved / box_size[k]).round();
            }
        }
    }
    raw
}

/// Whether this run resumed a checkpoint that already holds families.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResumedFamilies(pub bool);

/// What [`guard_bond_images`] knows from its last pass over the bonds.
#[derive(Default)]
pub struct ImageGuard {
    started: bool,
    /// Largest relative motion of a bond's ends, in box widths, over all ranks.
    reach: f64,
    /// Tag and position of every local point at that pass.
    seen: Vec<(u32, [f64; 3])>,
}

impl ImageGuard {
    /// Largest motion of a local point since the last pass, in box widths; infinite if the points changed.
    fn motion(&self, atoms: &Atom, pflags: [bool; 3], size: [f64; 3]) -> f64 {
        let nlocal = atoms.nlocal() as usize;
        if !self.started || self.seen.len() != nlocal {
            return f64::INFINITY;
        }
        let mut largest = 0.0f64;
        for (i, (tag, old)) in self.seen.iter().enumerate() {
            if atoms.tag[i] != *tag {
                return f64::INFINITY;
            }
            let x = atoms.pos[i].map(f64::from);
            for k in (0..3).filter(|&k| pflags[k] && size[k] > 0.0) {
                let moved = nearest(x[k] - old[k], size[k]);
                largest = largest.max(moved.abs() / size[k]);
            }
        }
        largest
    }
}

/// Update system: stops every rank before a bond could connect to another image of its partner.
pub fn guard_bond_images(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    resumed: Res<ResumedFamilies>,
    mut guard: Local<ImageGuard>,
) {
    let pflags = domain.periodic_flags();
    let size = domain.size;
    let Some(store) = registry.get::<BondStore>() else {
        return;
    };
    if !pflags.contains(&true) {
        return;
    }
    let motion = guard.motion(&atoms, pflags, size).min(1.0);
    let motion = -comm.all_reduce_min_f64(-motion);
    if guard.reach + 2.0 * motion < LIMIT {
        return;
    }

    let nlocal = (atoms.nlocal() as usize).min(store.bonds.len());
    if !guard.started {
        let bonds: usize = store.bonds[..nlocal].iter().map(Vec::len).sum();
        if comm.all_reduce_sum_f64(bonds as f64) == 0.0 {
            return;
        }
    }
    let pd = registry.expect::<PeriAtom>("guard_bond_images");
    let mut rows = vec![u32::MAX; atoms.tag.iter().max().map_or(0, |&tag| tag as usize + 1)];
    for (row, &tag) in atoms.tag.iter().enumerate() {
        rows[tag as usize] = row as u32;
    }
    let first = !std::mem::replace(&mut guard.started, true);
    let mut images = match table.family {
        Some(family) if first && resumed.0 => Some(ImageCheck::new(&domain, table.horizon, family)),
        _ => None,
    };
    let mut reach = [0.0f64; 3];
    for i in 0..nlocal {
        if let Some(images) = &mut images {
            images.visit([0.0; 3], pd.volume[i]);
        }
        let x = atoms.pos[i].map(f64::from);
        for bond in &store.bonds[i] {
            let Some(&j) = rows.get(bond.partner_tag as usize) else {
                continue;
            };
            if j == u32::MAX {
                continue;
            }
            let j = j as usize;
            let xi: [f64; 3] = std::array::from_fn(|k| {
                let raw = pd.ref_pos[j][k] - pd.ref_pos[i][k];
                if pflags[k] {
                    nearest(raw, size[k])
                } else {
                    raw
                }
            });
            if let Some(images) = &mut images {
                images.visit(xi, pd.volume[j]);
            }
            if bond.bond_type != INTACT {
                continue;
            }
            let y = atoms.pos[j].map(f64::from);
            for k in (0..3).filter(|&k| pflags[k] && size[k] > 0.0) {
                let moved = nearest(y[k] - x[k] - xi[k], size[k]);
                reach[k] = reach[k].max(moved.abs() / size[k]);
            }
        }
    }
    if let Some(images) = images {
        images.finish_resumed(&comm);
    }
    let reach = reach.map(|r| -comm.all_reduce_min_f64(-r));
    for k in 0..3 {
        assert!(
            reach[k] < LIMIT,
            "the ends of a bond have moved {:.6e} m relative to each other in the periodic {} direction, \
             {:.0}% of its width of {:.6e} m. Beyond half the width it is not certain which image of its \
             partner a bond connects to. Make the periodic box wider",
            reach[k] * size[k],
            ["x", "y", "z"][k],
            100.0 * reach[k],
            size[k]
        );
    }
    guard.reach = reach.into_iter().fold(0.0, f64::max);
    let guard = &mut *guard;
    guard.seen.clear();
    let points = 0..atoms.nlocal() as usize;
    guard.seen.extend(points.map(|i| (atoms.tag[i], atoms.pos[i].map(f64::from))));
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y: [bool; 3] = [false, true, false];
    const BOX: [f64; 3] = [1.0, 5.0, 1.0];

    #[test]
    fn a_bond_keeps_its_reference_image() {
        // Reference bond (2, 1) sheared by 0.9 to (2, 2.8), beyond half the width of 5.
        let (a, b) = ([0.0, 4.5, 0.0], [2.0, 0.5, 0.0]);
        for wrap in [-10.0, -5.0, 0.0, 5.0] {
            let d = deformed_bond([2.0, 2.8 + wrap, 0.0], a, b, Y, BOX);
            assert!((d[1] - 2.8).abs() < 1.0e-12, "{d:?}");
            let back = deformed_bond([-2.0, -2.8 - wrap, 0.0], b, a, Y, BOX);
            assert_eq!(back, d.map(|v| -v));
        }
        assert_eq!(deformed_bond([7.0, 0.0, 9.0], a, a, Y, BOX), [7.0, 0.0, 9.0]);
    }
}
