use soil_peri_corr::force_state::micromodulus_3d;
use std::f64::consts::PI;

#[test]
fn isotropic_bond_energy_matches_bulk_dilation() {
    for (bulk, delta, s) in [(5.0, 0.5, 0.02), (7.0, 2.0, 0.03)] {
        let c = micromodulus_3d(bulk, delta);
        let shell = |r: f64| (c / 4.0) * s * s * r * (4.0 * PI * r * r);
        let energy = delta / 6.0 * (shell(0.0) + 4.0 * shell(delta / 2.0) + shell(delta));
        let expected = 9.0 * bulk * s * s / 2.0;
        assert!(
            energy.is_finite() && (energy - expected).abs() <= 1e-12,
            "bulk={bulk}, delta={delta}, s={s}: energy={energy}, expected={expected}"
        );
    }
}

#[test]
fn bond_virial_distinguishes_free_and_constrained_contraction() {
    let (bulk, delta, e) = (8.0, 1.5, 0.01);
    let c = micromodulus_3d(bulk, delta);
    let q = 1.0 / 3.0_f64.sqrt();
    let mut directions = Vec::with_capacity(14);
    for sign in [-1.0, 1.0] {
        for axis in 0..3 {
            let mut n = [0.0; 3];
            n[axis] = sign;
            directions.push((n, 4.0 * PI / 15.0));
        }
        for y in [-q, q] {
            for z in [-q, q] {
                directions.push(([sign * q, y, z], 4.0 * PI * 3.0 / 40.0));
            }
        }
    }

    let scale = bulk * e;
    for (strain, diagonal) in [
        ([e, -e / 4.0, -e / 4.0], [3.0 * scale / 2.0, 0.0, 0.0]),
        ([e, 0.0, 0.0], [9.0, 3.0, 3.0].map(|a| a * scale / 5.0)),
    ] {
        let mut stress = [[0.0; 3]; 3];
        for node in [-q, q] {
            let r = delta / 2.0 * (1.0 + node);
            let radial_weight = delta / 2.0 * r * r;
            for &(n, angular_weight) in &directions {
                let stretch: f64 = (0..3).map(|i| strain[i] * n[i] * n[i]).sum();
                let factor = (c / 2.0) * r * stretch * radial_weight * angular_weight;
                for (i, row) in stress.iter_mut().enumerate() {
                    for (j, value) in row.iter_mut().enumerate() {
                        *value += factor * n[i] * n[j];
                    }
                }
            }
        }
        for (i, row) in stress.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                let expected = if i == j { diagonal[i] } else { 0.0 };
                assert!(
                    value.is_finite() && (value - expected).abs() <= 1e-12,
                    "strain={strain:?}: stress[{i}][{j}]={value}, expected={expected}"
                );
            }
        }
    }
}
