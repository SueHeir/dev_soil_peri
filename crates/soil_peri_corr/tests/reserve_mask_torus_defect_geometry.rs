use soil_core::{Atom, AtomDataRegistry, BondEntry, BondStore, ParticleStore, Real};
use soil_peri_corr::{
    diagnostics::{corr_interior_mask, InteriorMask},
    plugin::{tag_index_map, PeriCorrAtom, BOND_INTACT},
    shape::shape_tensor,
    tensor::trace,
};

const N: i32 = 7;
type Point = [i32; 3];

enum Defect {
    Vacancy,
    CrossedCuts,
}

fn tag([x, y, z]: Point) -> u32 {
    1000 + 3 * (x + N * (y + N * z)) as u32
}

fn classify(
    defect: Defect,
    weights: [f64; 3],
    slack: f64,
) -> (Vec<Point>, PeriCorrAtom, InteriorMask) {
    let mut atoms = Atom::new();
    let registry = AtomDataRegistry::new();
    let mut points = Vec::new();
    for x in 0..N {
        for y in 0..N {
            for z in 0..N {
                let p = [x, y, z];
                if matches!(defect, Defect::Vacancy) && p == [0; 3] {
                    continue;
                }
                let i = points.len();
                let next = atoms.natoms() + 1;
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(next)
                    .expect("add local point");
                atoms.tag[i] = tag(p);
                atoms.pos[i] = p.map(|c| c as Real);
                points.push(p);
            }
        }
    }

    let mut corr = PeriCorrAtom::new();
    let mut store = BondStore::new();
    for &p in &points {
        let mut bonds = Vec::new();
        let mut xi = Vec::new();
        let mut omega = Vec::new();
        for axis in 0..3 {
            for step in [-1, 1] {
                let mut q = p;
                q[axis] = (p[axis] + step).rem_euclid(N);
                let omit = match defect {
                    Defect::Vacancy => q == [0; 3],
                    Defect::CrossedCuts => {
                        axis < 2 && matches!((p[axis], q[axis]), (0, 1) | (1, 0))
                    }
                };
                if omit {
                    continue;
                }
                bonds.push(BondEntry {
                    partner_tag: tag(q),
                    bond_type: BOND_INTACT,
                    r0: 1.0,
                });
                let mut delta = [0.0; 3];
                delta[axis] = f64::from(step);
                xi.push(delta);
                omega.push(weights[axis]);
            }
        }
        let k = shape_tensor(&xi, &omega, &[1.0; 6][..bonds.len()]);
        corr.shape_trace.push(trace(&k));
        store.bonds.push(bonds);
    }
    let mask = corr_interior_mask(points.len(), &corr, &store, &tag_index_map(&atoms), slack);
    (points, corr, mask)
}

#[test]
fn vacancy_excludes_one_shell_from_interior_and_two_from_deep_interior() {
    let (points, corr, mask) = classify(Defect::Vacancy, [1.0; 3], 0.0);
    assert_eq!(points.len(), 342);
    assert_eq!(mask.shape_trace_max, 6.0);
    for (i, &p) in points.iter().enumerate() {
        let d: i32 = p.into_iter().map(|c| c.min(N - c)).sum();
        assert_ne!(d, 0);
        assert_eq!(
            corr.shape_trace[i],
            if d == 1 { 5.0 } else { 6.0 },
            "trace at {p:?}"
        );
        assert_eq!(mask.interior[i], d >= 2, "interior at {p:?}");
        assert_eq!(mask.deep_interior[i], d >= 3, "deep at {p:?}");
    }
    assert_eq!(mask.n_interior(), 336);
    assert_eq!(mask.n_deep_interior(), 318);
}

#[test]
fn crossed_cuts_include_threshold_and_exclude_intersection() {
    let slack = 1.0 / 8.0;
    let (points, corr, mask) = classify(Defect::CrossedCuts, [1.0, 2.0, 5.0], slack);
    assert_eq!(points.len(), 343);
    assert_eq!(mask.shape_trace_max, 16.0);
    assert_eq!((1.0 - slack) * mask.shape_trace_max, 14.0);
    let distance = |c: i32| (c - 1).max(0).min(N - c);
    for (i, &p @ [x, y, _]) in points.iter().enumerate() {
        let expected = match (x <= 1, y <= 1) {
            (true, true) => 13.0,
            (false, true) => 14.0,
            (true, false) => 15.0,
            (false, false) => 16.0,
        };
        assert_eq!(corr.shape_trace[i], expected, "trace at {p:?}");
        assert_eq!(mask.interior[i], !(x <= 1 && y <= 1), "interior at {p:?}");
        assert_eq!(
            mask.deep_interior[i],
            distance(x) + distance(y) >= 2,
            "deep at {p:?}"
        );
    }
    assert_eq!(mask.n_interior(), 315);
    assert_eq!(mask.n_deep_interior(), 259);
}
