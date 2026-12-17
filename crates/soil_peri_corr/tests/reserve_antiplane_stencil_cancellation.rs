use soil_peri_corr::{
    force_state::{correspondence_force_states, net_force_density, stabilisation_force_states},
    shape::deformation_gradient,
    tensor::Vec3,
    NeoHookean,
};
use std::{array::from_fn, f64::consts::PI};

const N: usize = 12;
const TOL: f64 = 1e-11;
const XI: [Vec3; 6] = [
    [1., 0., 0.],
    [-1., 0., 0.],
    [0., 1., 0.],
    [0., -1., 0.],
    [0., 0., 1.],
    [0., 0., -1.],
];
const UNIT: [f64; 6] = [1.; 6];
const K_INV: [Vec3; 3] = [[0.5, 0., 0.], [0., 0.5, 0.], [0., 0., 0.5]];

fn neighbors(i: usize, j: usize) -> [(usize, usize); 6] {
    // Both z neighbors have the same displacement and states as this layer.
    [
        ((i + 1) % N, j),
        ((i + N - 1) % N, j),
        (i, (j + 1) % N),
        (i, (j + N - 1) % N),
        (i, j),
        (i, j),
    ]
}

fn check_tile(u: impl Fn(usize, usize) -> f64, g: f64, check: impl Fn(usize, usize, f64, f64)) {
    let material = NeoHookean {
        lambda: 5.0,
        mu: 4.0,
    };
    let states: [[[Vec<Vec3>; 2]; N]; N] = from_fn(|i| {
        from_fn(|j| {
            let mut y = XI;
            for (bond, (a, b)) in y.iter_mut().zip(neighbors(i, j)) {
                bond[2] += u(a, b) - u(i, j);
            }
            let f =
                deformation_gradient(&XI, &y, &UNIT, &UNIT).expect("invertible cubic shape tensor");
            let p = material.pk1(&f).expect("volume-preserving antiplane shear");
            [
                correspondence_force_states(&p, &K_INV, &XI, &UNIT),
                stabilisation_force_states(&f, &XI, &y, &UNIT, 4.0, g),
            ]
        })
    });

    let mut active = [false; 2];
    for i in 0..N {
        for j in 0..N {
            let adjacent = neighbors(i, j);
            let [corr, stab] = [0, 1].map(|kind| {
                let incoming: [Vec3; 6] = from_fn(|d| {
                    let (a, b) = adjacent[d];
                    states[a][b][kind][d ^ 1]
                });
                let force = net_force_density(&states[i][j][kind], &incoming, &UNIT);
                assert!(
                    force.iter().all(|v| v.is_finite())
                        && force[0].abs() <= TOL
                        && force[1].abs() <= TOL,
                    "site ({i},{j}), state {kind}: {force:?}"
                );
                active[kind] |= force[2].abs() > TOL;
                force[2]
            });
            check(i, j, corr, stab);
        }
    }
    assert!(active[0], "no correspondence force");
    assert!(active[1], "no stabilisation force");
}

#[test]
fn antiplane_fourier_mode_has_separate_force_symbols() {
    let u = |i: usize, j: usize| (PI * i as f64 / 3.0 + PI * j as f64 / 2.0).cos();
    check_tile(u, 0.25, |i, j, corr, stab| {
        let value = u(i, j);
        assert!(
            (corr + 7.0 * value).abs() <= TOL,
            "({i},{j}): corr={corr}, u={value}"
        );
        assert!(
            (stab + 2.5 * value).abs() <= TOL,
            "({i},{j}): stab={stab}, u={value}"
        );
    });
}

#[test]
fn half_gain_cancels_radius_two_terms_to_five_point_laplacian() {
    let u = |i: usize, j: usize| ((7 * i + 3 * j + i * j) % 13) as f64 / 8.0;
    check_tile(u, 0.5, |i, j, corr, stab| {
        let lap =
            u((i + 1) % N, j) + u((i + N - 1) % N, j) + u(i, (j + 1) % N) + u(i, (j + N - 1) % N)
                - 4.0 * u(i, j);
        assert!(
            (corr + stab - 4.0 * lap).abs() <= TOL,
            "({i},{j}): corr={corr}, stab={stab}, lap={lap}"
        );
    });
}
