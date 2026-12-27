//! Box crossings of a resumed run.
//!
//! Rows that record a displacement give them directly. Older checkpoints do not, but the stored
//! positions fix every crossing if no intact bond was longer than half the box width. Bonds that
//! are far too short for that join the points; the shortest vectors of all bonds must agree.

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, BondStore, CommResource, Domain};

use crate::{PeriAtom, PeriMaterialTable, ResumedFamilies};

/// `bond_type` of an intact bond in every tier.
const INTACT: u32 = 0;
/// Mismatch of two paths of bonds, in box widths, above which they disagree.
const MISMATCH: f64 = 1.0e-6;
/// Relative difference between the written and the present box width that a resumed run accepts.
const OTHER_WIDTH: f64 = 1.0e-6;
/// Relative difference between two lengths of a bond that shows another first width in an old checkpoint.
pub(crate) const RESIZED: f64 = 0.01;
/// Length, in reference lengths, that no intact bond is assumed to exceed.
const LONGEST: f64 = 2.0;

/// State of a resumed checkpoint that records no displacements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UntrackedCheckpoint {
    /// The run is new, or its displacements are known.
    #[default]
    None,
    /// The displacements are still to be recovered.
    Pending,
    /// The displacements cannot be recovered.
    Lost,
}

/// Update system (first step only): continues the count of box crossings of a resumed run.
pub fn restore_box_crossings(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    resumed: Res<ResumedFamilies>,
    mut untracked: ResMut<UntrackedCheckpoint>,
    mut done: Local<bool>,
) {
    if std::mem::replace(&mut *done, true) {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let any = |hit: bool| comm.all_reduce_sum_f64(f64::from(u8::from(hit))) > 0.0;
    let mut pd = registry.expect_mut::<PeriAtom>("restore_box_crossings");
    if !resumed.0 {
        pd.reference_box = domain.size;
        return;
    }
    if any(pd.displacement[..nlocal].iter().flatten().any(|u| u.is_nan())) {
        pd.reference_box = domain.size;
        pd.other_box = [f64::INFINITY; 3];
        // Until the bonds are known everywhere, rows carry the stored position.
        for i in 0..nlocal {
            pd.track(i, &atoms, domain.size);
        }
        if domain.periodic_flags().contains(&true) {
            *untracked = UntrackedCheckpoint::Pending;
        }
        return;
    }
    // A rank without points takes the widths of the others.
    let widest = |size: [f64; 3]| {
        size.map(|s| -comm.all_reduce_min_f64(if nlocal > 0 { -s } else { f64::INFINITY }))
    };
    (pd.reference_box, pd.current_box) = (widest(pd.reference_box), widest(pd.current_box));
    let mut crossed = [false; 3];
    for i in 0..nlocal {
        pd.restore_crossings(i, &mut atoms, domain.periodic_flags());
        for (crossed, n) in crossed.iter_mut().zip(atoms.image[i]) {
            *crossed |= n != 0;
        }
    }
    let written = pd.current_box;
    pd.resumed_box = domain.size;
    for k in (0..3).filter(|&k| domain.is_periodic(k)) {
        if (written[k] - domain.size[k]).abs() > OTHER_WIDTH * written[k] {
            assert!(!any(crossed[k]), "{}", wrong_box(k, written[k], domain.size[k]));
            pd.other_box[k] = written[k];
        }
    }
}

/// Message for a checkpoint resumed in a box of another width.
pub(crate) fn wrong_box(axis: usize, written: f64, now: f64) -> String {
    format!(
        "cannot resume this checkpoint: the periodic {} direction was {written:.9e} m wide when it was \
         written and is {now:.9e} m now, but bonds or points cross it. Set [domain] to the width at \
         which the checkpoint was written",
        ["x", "y", "z"][axis]
    )
}

/// Displacement of nodes relative to each other, joined by bonds.
struct Linked {
    parent: Vec<u32>,
    /// Displacement relative to the parent.
    offset: Vec<[f64; 3]>,
    tolerance: [f64; 3],
}

impl Linked {
    fn new(nodes: usize, tolerance: [f64; 3]) -> Self {
        Linked {
            parent: (0..nodes as u32).collect(),
            offset: vec![[0.0; 3]; nodes],
            tolerance,
        }
    }

    /// Root of `node`, and the displacement of `node` relative to it.
    fn find(&mut self, node: usize) -> (usize, [f64; 3]) {
        let (mut root, mut total) = (node, [0.0; 3]);
        while self.parent[root] as usize != root {
            total = add(total, self.offset[root]);
            root = self.parent[root] as usize;
        }
        let (mut at, mut rest) = (node, total);
        while at != root {
            let next = self.parent[at] as usize;
            let step = self.offset[at];
            self.parent[at] = root as u32;
            self.offset[at] = rest;
            rest = sub(rest, step);
            at = next;
        }
        (root, total)
    }

    /// Joins `b` to `a` at displacement `rel` from it; false if another path disagrees.
    fn join(&mut self, a: usize, b: usize, rel: [f64; 3]) -> bool {
        let ((root_a, from_a), (root_b, from_b)) = (self.find(a), self.find(b));
        let shift = sub(add(from_a, rel), from_b);
        if root_a == root_b {
            return (0..3).all(|k| shift[k].abs() <= self.tolerance[k]);
        }
        self.parent[root_b] = root_a as u32;
        self.offset[root_b] = shift;
        true
    }
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

/// Update system (first step after a resume): recovers the crossings of a checkpoint without displacements.
#[allow(clippy::too_many_arguments)]
pub fn recover_box_crossings(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut untracked: ResMut<UntrackedCheckpoint>,
) {
    if *untracked != UntrackedCheckpoint::Pending {
        return;
    }
    let (pflags, size) = (domain.periodic_flags(), domain.size);
    let shortest = |d: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|k| {
            if pflags[k] && size[k] > 0.0 {
                d[k] - size[k] * (d[k] / size[k]).round()
            } else {
                d[k]
            }
        })
    };
    let half = (0..3)
        .filter(|&k| pflags[k] && size[k] > 0.0)
        .fold(f64::INFINITY, |half, k| half.min(0.5 * size[k]));
    let nlocal = atoms.nlocal() as usize;
    let mut pd = registry.expect_mut::<PeriAtom>("recover_box_crossings");

    let mut rows = vec![usize::MAX; atoms.tag.iter().max().map_or(0, |&tag| tag as usize + 1)];
    for (row, &tag) in atoms.tag.iter().enumerate().rev() {
        rows[tag as usize] = row;
    }
    let mut linked = Linked::new(atoms.len(), size.map(|s| MISMATCH * s));
    let mut agree = true;
    let mut long_bonds = Vec::new();
    if let Some(store) = registry.get::<BondStore>() {
        for (i, bonds) in store.bonds.iter().enumerate().take(nlocal) {
            for bond in bonds.iter().filter(|bond| bond.bond_type == INTACT) {
                let Some(&j) = rows.get(bond.partner_tag as usize).filter(|&&j| j != usize::MAX)
                else {
                    continue;
                };
                let xi = sub(pd.ref_pos[j], pd.ref_pos[i]);
                let now = add(xi, sub(pd.displacement[j], pd.displacement[i]));
                let rel = sub(shortest(now), shortest(xi));
                let types = [i, j].map(|row| atoms.atom_type[row] as usize);
                let longest = LONGEST.min(1.0 + table.critical_stretch_ij(types[0], types[1]));
                if bond.r0 * longest <= half * (1.0 + MISMATCH) {
                    agree &= linked.join(i, j, rel);
                } else {
                    long_bonds.push((i, j, rel));
                }
            }
        }
    }
    let found = join_ranks(&atoms, &pd, &rows, &mut linked, &shortest, &comm);
    if let Some(found) = &found {
        agree &= long_bonds.iter().all(|&(i, j, rel)| {
            let ((group_i, u_i), (group_j, u_j)) = (found[i], found[j]);
            let off = sub(sub(u_j, u_i), rel);
            group_i == group_j && (0..3).all(|k| off[k].abs() <= linked.tolerance[k])
        });
    }
    let lost = f64::from(u8::from(!agree || found.is_none()));
    let any_lost = comm.all_reduce_sum_f64(lost) > 0.0;
    let Some(found) = found.filter(|_| !any_lost) else {
        *untracked = UntrackedCheckpoint::Lost;
        return;
    };
    *untracked = UntrackedCheckpoint::None;
    for row in 0..atoms.len() {
        let (_, u) = found[rows[atoms.tag[row] as usize]];
        if row < nlocal {
            for k in (0..3).filter(|&k| pflags[k] && size[k] > 0.0) {
                let widths = (u[k] - pd.displacement[row][k]) / size[k];
                atoms.image[row][k] += widths.round() as i32;
            }
            pd.track(row, &atoms, size);
        } else {
            pd.displacement[row] = u;
        }
    }
}

/// Update system: stops every rank if [`recover_box_crossings`] failed.
pub fn refuse_lost_crossings(untracked: Res<UntrackedCheckpoint>) {
    assert!(
        *untracked != UntrackedCheckpoint::Lost,
        "cannot resume this checkpoint: it was written by a version that did not record how often \
         each point crossed the periodic box, and some bonds may be longer than half the box, so \
         the crossings cannot be recovered. Finish the run with the version that wrote it, or \
         restart from step 0"
    );
}

/// Group and displacement of every first row of a tag after joining all ranks, or `None` if they disagree.
fn join_ranks(
    atoms: &Atom,
    pd: &PeriAtom,
    rows: &[usize],
    linked: &mut Linked,
    shortest: &dyn Fn([f64; 3]) -> [f64; 3],
    comm: &CommResource,
) -> Option<Vec<(f64, [f64; 3])>> {
    // One record per tag: the tag, the tag of its root, its displacement from the root, and the stored one.
    let first: Vec<usize> = rows.iter().copied().filter(|&row| row != usize::MAX).collect();
    let mut records = Vec::with_capacity(8 * first.len());
    for &row in &first {
        let (root, offset) = linked.find(row);
        records.extend([f64::from(atoms.tag[row]), f64::from(atoms.tag[root])]);
        records.extend(offset);
        records.extend(pd.displacement[row]);
    }
    let answer = if comm.rank() == 0 {
        let mut all = vec![records];
        all.extend((1..comm.size()).map(|rank| comm.recv_f64(rank)));
        let top = all.iter().flat_map(|r| r.as_chunks::<8>().0).fold(0.0f64, |m, r| m.max(r[0]));
        let mut global = Linked::new(top as usize + 1, linked.tolerance);
        let mut agree = true;
        for r in all.iter().flat_map(|records| records.as_chunks::<8>().0) {
            agree &= global.join(r[1] as usize, r[0] as usize, [r[2], r[3], r[4]]);
        }
        // A group of bonded points starts within half a box of its reference place.
        let mut base = vec![[f64::NAN; 3]; top as usize + 1];
        for r in all.iter().flat_map(|records| records.as_chunks::<8>().0) {
            let (root, offset) = global.find(r[0] as usize);
            if base[root][0].is_nan() {
                base[root] = sub(shortest([r[5], r[6], r[7]]), offset);
            }
        }
        let mut own = Vec::new();
        for (rank, records) in all.iter().enumerate() {
            let mut reply = vec![f64::from(u8::from(agree))];
            for r in records.as_chunks::<8>().0 {
                let (root, offset) = global.find(r[0] as usize);
                reply.push(root as f64);
                reply.extend(add(base[root], offset));
            }
            if rank == 0 {
                own = reply;
            } else {
                comm.send_f64(rank as i32, &reply);
            }
        }
        own
    } else {
        comm.send_f64(0, &records);
        comm.recv_f64(0)
    };
    if answer[0] == 0.0 {
        return None;
    }
    let mut found = vec![(0.0, [0.0; 3]); atoms.len()];
    for (&row, u) in first.iter().zip(answer[1..].as_chunks::<4>().0) {
        found[row] = (u[0], [u[1], u[2], u[3]]);
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_of_bonds_must_agree() {
        let mut linked = Linked::new(4, [1.0e-9; 3]);
        assert!(linked.join(0, 1, [0.0, 1.0, 0.0]));
        assert!(linked.join(2, 3, [0.0, 2.0, 0.0]));
        assert!(linked.join(1, 3, [0.0, -5.0, 0.0]));
        assert_eq!(linked.find(2).1[1] - linked.find(0).1[1], -6.0);
        assert!(linked.join(0, 2, [0.0, -6.0, 0.0]));
        assert!(!linked.join(0, 2, [0.0, -1.0, 0.0]));
    }
}
