use soil_peri_poro::{
    darcy,
    effective_stress::{pair_force_density, pressure_scalar_state},
};

type Vector = [f64; 3];

fn difference(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn biot_power_balances_for_each_tetrahedron_velocity_basis() {
    let x = [[0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [0., 0., 3.]];
    let y = [
        [0.1, -0.2, 0.3],
        [2.3, 0.4, -0.1],
        [-0.3, 1.1, 0.5],
        [0.7, -0.6, 3.2],
    ];
    let volume = [1.2, 0.7, 2.1, 1.6];
    let alpha = [0.4, 0.65, 0.8, 0.95];
    let storage = [0.3, 1.4, 0.9, 2.2];
    let p = [1.5, -2.3, 0.6, -0.8];
    let w = [
        [0., 0.5, 0.7, 0.9],
        [0.5, 0., 1.1, 1.3],
        [0.7, 1.1, 0., 1.5],
        [0.9, 1.3, 1.5, 0.],
    ];
    let neighbors = |i: usize| (0..4).filter(move |&j| i != j);
    let length = |i: usize, j: usize| {
        let xi = difference(x[j], x[i]);
        dot(xi, xi).sqrt()
    };
    let m: [f64; 4] = std::array::from_fn(|i| {
        neighbors(i)
            .map(|j| w[i][j] * length(i, j).powi(2) * volume[j])
            .sum()
    });

    let mut force_density = [[0.; 3]; 4];
    for (i, force) in force_density.iter_mut().enumerate() {
        for j in neighbors(i) {
            let r = length(i, j);
            let tij = pressure_scalar_state(alpha[i], p[i], m[i], w[i][j], r);
            let tji = pressure_scalar_state(alpha[j], p[j], m[j], w[j][i], r);
            let pair = pair_force_density(tij, tji, difference(y[j], y[i]), volume[j]);
            for (component, contribution) in force.iter_mut().zip(pair) {
                *component += contribution;
            }
        }
        assert!(force.iter().all(|value| value.is_finite()));
    }

    let mut active_modes = 0;
    for node in 0..4 {
        for axis in 0..3 {
            let mut v = [[0.; 3]; 4];
            v[node][axis] = 1.;
            let mut mechanical = 0.;
            let mut fluid = 0.;
            for i in 0..4 {
                let mut extension_sum = 0.;
                for j in neighbors(i) {
                    let bond = difference(y[j], y[i]);
                    let speed = dot(bond, difference(v[j], v[i])) / dot(bond, bond).sqrt();
                    extension_sum += w[i][j] * length(i, j) * volume[j] * speed;
                }
                let theta_dot = 3. * extension_sum / m[i];
                let pdot = darcy::pressure_rate(storage[i], 0., alpha[i], theta_dot);
                assert!(theta_dot.is_finite() && pdot.is_finite());
                mechanical += volume[i] * dot(force_density[i], v[i]);
                fluid += volume[i] * storage[i] * p[i] * pdot;
            }
            assert!(
                (mechanical + fluid).abs() < 1e-11,
                "node {node}, axis {axis}: mechanical={mechanical}, fluid={fluid}"
            );
            if mechanical.abs() > 1e-11 && fluid.abs() > 1e-11 {
                active_modes += 1;
            }
        }
    }
    assert!(active_modes >= 2, "insufficient nonzero power transfer");
}

#[test]
fn fixed_pressure_bond_tangent_has_two_transverse_modes_and_radial_null() {
    let volume = [2., 3.];
    let t01 = pressure_scalar_state(1., 1., 12., 1., 2.);
    let t10 = pressure_scalar_state(1., 2., 8., 1., 2.);
    let force = |bond| {
        let f = pair_force_density(t01, t10, bond, volume[1]).map(|density| volume[0] * density);
        assert!(f.iter().all(|value| value.is_finite()));
        f
    };

    let y = [3., 4., 0.];
    let n = [0.6, 0.8, 0.];
    let h = 1e-4;
    let transverse = -12. / 5.;
    let mut tangent = [[0.; 3]; 3];
    for col in 0..3 {
        let mut plus = y;
        let mut minus = y;
        plus[col] += h;
        minus[col] -= h;
        let delta = difference(force(plus), force(minus));
        for (row, entries) in tangent.iter_mut().enumerate() {
            let actual = delta[row] / (2. * h);
            entries[col] = actual;
            let identity = if row == col { 1. } else { 0. };
            let expected = transverse * (identity - n[row] * n[col]);
            assert!(
                actual.is_finite() && (actual - expected).abs() < 1e-8,
                "tangent[{row}][{col}]={actual}, expected {expected}"
            );
        }
    }

    for (mode, eigenvalue) in [
        (n, 0.),
        ([-0.8, 0.6, 0.], transverse),
        ([0., 0., 1.], transverse),
    ] {
        let residual = std::array::from_fn(|i| dot(tangent[i], mode) - eigenvalue * mode[i]);
        assert!(
            dot(residual, residual).sqrt() < 1e-8,
            "mode {mode:?}, eigenvalue {eigenvalue}, residual {residual:?}"
        );
    }
}
