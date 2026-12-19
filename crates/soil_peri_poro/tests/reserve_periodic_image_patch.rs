use soil_core::{Atom, AtomDataRegistry, ParticleStore};
use soil_peri_poro::{darcy, plugin::PeriPoroAtom, slices::PeriodicGhostMap};

#[test]
fn oblique_image_bonds_follow_y_stretch() {
    let mut atoms = Atom::new();
    let registry = AtomDataRegistry::new();
    for _ in 0..4 {
        ParticleStore::new(&mut atoms, &registry)
            .push_default_local(4)
            .expect("allocate patch row");
    }
    let images = PeriodicGhostMap {
        ghost_idx: vec![2, 3],
        local_idx: vec![1, 0],
        offset_x: vec![4.0, -4.0],
        offset_y: vec![-6.0, 6.0],
        offset_z: vec![8.0, -8.0],
    };
    let reference = [[3.0, 0.0, 7.0], [0.0, 5.0, 0.0]];
    for (s, length_sq) in [(1.5, 4.25), (0.5, 2.25), (1.0, 3.0)] {
        let locals = reference.map(|[x, y, z]| [x + 2.0, s * y - 3.0, z + 5.0]);
        for (i, local) in locals.into_iter().enumerate() {
            atoms.pos[i] = local;
            atoms.pos[i + 2] = [f64::NAN; 3];
        }
        images.sync_positions_scaled_axis(1, s, &mut atoms);

        assert_eq!(atoms.pos[..2], locals);
        for (i, expected) in [[1.0, -s, 1.0], [-1.0, s, -1.0]].into_iter().enumerate() {
            let bond: [f64; 3] = std::array::from_fn(|k| atoms.pos[i + 2][k] - atoms.pos[i][k]);
            assert_eq!(bond, expected, "stretch {s}, site {i}");
            let squared = bond.iter().map(|x| x * x).sum::<f64>();
            assert_eq!(squared, length_sq, "stretch {s}, site {i}");
        }
    }
}

#[test]
fn periodic_darcy_ring_balances_flux_and_dissipation() {
    let images = PeriodicGhostMap {
        ghost_idx: vec![4, 5],
        local_idx: vec![3, 0],
        offset_x: vec![-4.0, 4.0],
        offset_y: vec![0.0; 2],
        offset_z: vec![0.0; 2],
    };
    let mut poro = PeriPoroAtom::new();
    poro.pore_pressure = vec![1.0, 4.0, 2.0, 8.0, f64::NAN, f64::NAN];
    poro.mobility = vec![1.0, 1.0, 3.0, 3.0, f64::NAN, f64::NAN];
    images.sync_poro(&mut poro);

    let check = |actual: f64, expected: f64| {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-12,
            "expected {expected}, got {actual}"
        );
    };
    let neighbors = [[4, 1], [0, 2], [1, 3], [2, 5]];
    let expected = [13.5, -6.0, 21.0, -28.5];
    let mut sum = 0.0;
    let mut dissipation = 0.0;
    for (i, pair) in neighbors.into_iter().enumerate() {
        let family = pair.map(|j| {
            let mobility = darcy::harmonic_mobility(poro.mobility[i], poro.mobility[j]);
            (mobility, poro.pore_pressure[j], 1.0, 1.0)
        });
        let divergence = darcy::flux_divergence(poro.pore_pressure[i], &family);
        check(divergence, expected[i]);
        sum += divergence;
        dissipation -= poro.pore_pressure[i] * divergence;
    }
    check(sum, 0.0);
    check(dissipation, 196.5);
}
