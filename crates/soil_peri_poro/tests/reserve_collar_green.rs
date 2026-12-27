use soil_core::{Atom, AtomDataRegistry, ParticleStore, Real};
use soil_peri_atom::PeriAtom;
use soil_peri_poro::{
    boundary::{
        apply_mirror_collar_pairs, build_mirror_collar_pairs_for_dim, MirrorCollarConfig,
        MirrorFaceBc, MirrorPair,
    },
    darcy::flux_divergence,
    PeriPoroAtom,
};
use soil_peri_state::{tag_index_map, TagIndex};
use std::f64::consts::PI;

struct Line {
    poro: PeriPoroAtom,
    pairs: Vec<MirrorPair>,
    map: TagIndex,
}

impl Line {
    fn new(low: MirrorFaceBc, high: MirrorFaceBc) -> Self {
        let mut atoms = Atom::new();
        let registry = AtomDataRegistry::new();
        let mut pd = PeriAtom::new();
        let mut poro = PeriPoroAtom::new();
        for index in 0..10 {
            let tag = index as u32 + 1;
            let x = index as f64 - 0.5;
            ParticleStore::new(&mut atoms, &registry)
                .push_default_local(u64::from(tag))
                .unwrap();
            atoms.tag[index] = tag;
            atoms.pos[index] = [x as Real, 0.0, 0.0];
            pd.ref_pos.push([x, 0.0, 0.0]);
            pd.displacement.push([f64::NAN; 3]);
            pd.volume.push(1.0);
            poro.pore_pressure.push(0.0);
            poro.fixed_pressure.push(0.0);
        }
        let cfg = MirrorCollarConfig {
            box_min: [0.0, -1.0, -1.0],
            box_max: [8.0, 1.0, 1.0],
            low_faces: [low, MirrorFaceBc::None, MirrorFaceBc::None],
            high_faces: [high, MirrorFaceBc::None, MirrorFaceBc::None],
        };
        let pairs = build_mirror_collar_pairs_for_dim(&atoms, &pd, &mut poro, &cfg, 1);
        assert_eq!(pairs.len(), 2);
        Self {
            poro,
            pairs,
            map: tag_index_map(&atoms),
        }
    }

    fn assign(&mut self, pressure: impl Fn(f64) -> f64) -> &[f64] {
        for (i, p) in self.poro.pore_pressure[1..=8].iter_mut().enumerate() {
            *p = pressure(i as f64 + 0.5);
        }
        apply_mirror_collar_pairs(&self.pairs, &self.map, &mut self.poro);
        &self.poro.pore_pressure
    }
}

fn divergence(p: &[f64], i: usize) -> f64 {
    flux_divergence(
        p[i + 1],
        &[(1.0, p[i], 1.0, 1.0), (1.0, p[i + 2], 1.0, 1.0)],
    )
}

#[track_caller]
fn check(actual: f64, expected: f64, case: usize, cell: usize) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "case {case}, cell {cell}: got {actual}, expected {expected}"
    );
}

#[test]
fn mixed_collar_modes_have_discrete_eigenvalues() {
    let mut line = Line::new(
        MirrorFaceBc::Dirichlet { value: 3.0 },
        MirrorFaceBc::Neumann,
    );
    for m in [0, 2, 7] {
        let k = (m as f64 + 0.5) * PI / 8.0;
        let p = line.assign(|x| 3.0 + (k * x).sin());
        let eigenvalue = -4.0 * (k / 2.0).sin().powi(2);
        for i in 0..8 {
            check(divergence(p, i), eigenvalue * (p[i + 1] - 3.0), m, i);
        }
    }
}

#[test]
fn dirichlet_green_columns_recover_unit_sources_and_outward_currents() {
    let zero = MirrorFaceBc::Dirichlet { value: 0.0 };
    let mut line = Line::new(zero, zero);
    for j in 0..8 {
        let xj = j as f64 + 0.5;
        let p = line.assign(|x| x.min(xj) * (8.0 - x.max(xj)) / 8.0);
        for i in 0..8 {
            check(-divergence(p, i), if i == j { 1.0 } else { 0.0 }, j, i);
        }
        check(2.0 * p[1], (8.0 - xj) / 8.0, j, 0);
        check(2.0 * p[8], xj / 8.0, j, 7);
    }
}
