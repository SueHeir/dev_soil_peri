use soil_peri_corr::{force_state, shape};
use std::array::from_fn;

type State = [[f64; 3]; 7];
const XI: State = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 2., 0.],
    [-1., 0., 1.],
    [0., 1., 2.],
    [1., -1., 1.],
];
const OMEGA: [f64; 7] = [1., 2., 1., 3., 2., 4., 1.];
const VOL: [f64; 7] = [2., 1., 3., 1., 4., 2., 5.];
const TOL: f64 = 1e-9;

fn force(u: &State) -> State {
    let y: State = from_fn(|i| from_fn(|j| XI[i][j] + u[i][j]));
    let f = shape::deformation_gradient(&XI, &y, &OMEGA, &VOL).expect("full-rank family");
    assert!(f.iter().flatten().all(|x| x.is_finite()));
    let t = force_state::stabilisation_force_states(&f, &XI, &y, &OMEGA, 6., 0.5);
    assert!(t.iter().flatten().all(|x| x.is_finite()));
    t.try_into().expect("one force per bond")
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn work(u: &State, t: &State) -> f64 {
    let sum: f64 = (0..7).map(|i| VOL[i] * dot(u[i], t[i])).sum();
    assert!(sum.is_finite());
    sum
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= TOL,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn sparse_work_is_reciprocal_and_force_has_zero_first_moment() {
    let mut u = [[0.; 3]; 7];
    let mut v = [[0.; 3]; 7];
    u[3] = [1., 2., -1.];
    v[6] = [2., 1., 1.];
    let tu = force(&u);
    let tv = force(&v);
    let uv = work(&u, &tv);
    let vu = work(&v, &tu);
    close(uv, vu);
    assert!(uv.abs() > TOL && vu.abs() > TOL);
    assert!(work(&u, &tu) > TOL);
    assert!(work(&v, &tv) > TOL);

    for a in 0..3 {
        for b in 0..3 {
            let moment = (0..7).map(|i| VOL[i] * tu[i][a] * XI[i][b]).sum();
            close(moment, 0.);
        }
    }
}

#[test]
fn residual_preserves_force_and_accounts_for_all_work() {
    let u: State = from_fn(|k| {
        let i = (k + 1) as f64;
        [i, i * i, if k % 2 == 0 { -1. } else { 1. }]
    });
    let tu = force(&u);
    let r: State = from_fn(|i| tu[i].map(|x| x / (3. * OMEGA[i])));
    assert!(r.iter().flatten().any(|x| x.abs() > TOL));
    let affine: State = from_fn(|i| from_fn(|j| u[i][j] - r[i][j]));
    let tr = force(&r);
    let ta = force(&affine);
    for i in 0..7 {
        for j in 0..3 {
            close(tr[i][j], tu[i][j]);
            close(ta[i][j], 0.);
        }
    }
    let norm_sq: f64 = (0..7).map(|i| VOL[i] * OMEGA[i] * dot(r[i], r[i])).sum();
    close(work(&u, &tu), 3. * norm_sq);
}
