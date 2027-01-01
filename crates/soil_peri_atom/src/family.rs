//! Detection of points that were added beside a body after its families were built.

use std::collections::HashSet;

use grass_scheduler::prelude::*;
use soil_core::{Atom, AtomDataRegistry, BondStore, CommResource, Domain};

use crate::{FamilyQuadrature, PeriAtom, PeriMaterialTable, ResumedFamilies};

/// What the check knows from earlier steps.
#[derive(Default)]
pub(crate) struct Watch {
    /// Whether families exist.
    begun: bool,
    /// Tags of points that have no bonds because nothing is in their reach.
    alone: HashSet<u32>,
}

/// Update system (`PreForce`): stops every rank if a point has no bonds although a neighbour is in reach.
///
/// Families are built once, so a point that comes later, or is added to a resumed run, gets no bonds
/// and would feel nothing. A point with bonds set by the program is accepted.
pub(crate) fn refuse_points_without_family(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    resumed: Res<ResumedFamilies>,
    mut watch: Local<Watch>,
) {
    let (Some(family), Some(store)) = (table.family, registry.get::<BondStore>()) else {
        return;
    };
    let pd = registry.expect::<PeriAtom>("refuse_points_without_family");
    let nlocal = atoms.nlocal() as usize;
    let bondless = |i: &usize| {
        let unbonded = store.bonds.get(*i).is_none_or(Vec::is_empty);
        unbonded && pd.n0[*i] == 0.0 && pd.volume[*i] > 0.0
    };
    if !watch.begun {
        let built = f64::from(u8::from(pd.n0[..nlocal].iter().any(|&n| n > 0.0)));
        watch.begun = comm.all_reduce_sum_f64(built) > 0.0;
        if !watch.begun {
            return;
        }
        if !resumed.0 {
            // The families of all present points were built in this step.
            watch.alone.extend((0..nlocal).filter(bondless).map(|i| atoms.tag[i]));
            return;
        }
    }
    let mut lost = f64::INFINITY;
    for i in (0..nlocal).filter(bondless) {
        if watch.alone.contains(&atoms.tag[i]) {
            continue;
        }
        if has_neighbour(i, &atoms, &pd, &domain, table.horizon, family) {
            lost = lost.min(f64::from(atoms.tag[i]));
        } else {
            watch.alone.insert(atoms.tag[i]);
        }
    }
    let lost = comm.all_reduce_min_f64(lost);
    assert!(
        lost.is_infinite(),
        "point {lost} has no peridynamic family and would feel nothing: it was added after the \
         families were built, or to a resumed run. Insert every point before the first step of a new run"
    );
}

/// Whether any point has weight in the reference family of row `i`.
fn has_neighbour(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    domain: &Domain,
    horizon: f64,
    family: FamilyQuadrature,
) -> bool {
    let (pflags, size) = (domain.periodic_flags(), domain.size);
    (0..atoms.len()).any(|j| {
        if atoms.tag[j] == atoms.tag[i] || pd.volume[j] <= 0.0 {
            return false;
        }
        let xi = pd.reference_bond(i, j, pflags, size);
        let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
        pd.cell_fraction(family.partial_volume, r, horizon, j, family.dim) > 0.0
    })
}
