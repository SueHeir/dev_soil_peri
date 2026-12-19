use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::FRAC_PI_6;

const SITES: usize = 5;
const N: usize = 2 * SITES;

fn slab(upper_right: f64) -> Vec<f64> {
    let mut a = vec![0.0; N * N];
    for i in 0..SITES {
        let t = SITES + i;
        a[i * N + i] = 4.0;
        a[t * N + t] = 2.0;
        a[i * N + t] = upper_right;
        a[t * N + i] = -1.0;
        if i > 0 {
            a[i * N + i - 1] = -1.0;
            a[(i - 1) * N + i] = -1.0;
            a[t * N + t - 1] = -0.5;
            a[(t - 1) * N + t] = -0.5;
        }
    }
    a
}

fn solve(lu: &DenseLu, rhs: &[f64; N]) -> [f64; N] {
    let mut x = [0.0; N];
    lu.solve_with_scratch(rhs, &mut [0.0; N], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));
    x
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-11,
        "actual={actual}, expected={expected}"
    );
}

#[test]
fn thermal_iteration_matches_fundamental_dirichlet_mode() {
    let lu = DenseLu::factor(N, slab(0.0));
    let mut t = [1.0, 2.0, 3.0, 4.0, 5.0].map(|v| v / 15.0);
    let mut k = 0.0;
    for _ in 0..60 {
        let mut rhs = [0.0; N];
        rhs[..SITES].copy_from_slice(&t.map(|v| 3.0 * v));
        let x = solve(&lu, &rhs);
        let u = &x[SITES..];
        k = u.iter().sum::<f64>();
        assert!(k.is_finite() && k > 0.0);
        for (value, flux) in t.iter_mut().zip(u) {
            *value = flux / k;
            assert!(value.is_finite());
        }
    }

    let lambda = 2.0 - 2.0 * FRAC_PI_6.cos();
    check(k, 3.0 / ((2.0 + lambda) * (1.0 + lambda / 2.0)));
    let mode: [f64; SITES] = std::array::from_fn(|i| ((i + 1) as f64 * FRAC_PI_6).sin());
    let norm = mode.iter().sum::<f64>();
    for (value, sine) in t.into_iter().zip(mode) {
        check(value, sine / norm);
    }
}

#[test]
fn adjoint_reciprocity_and_absorber_worth_match_direct_solves() {
    let source = 0;
    let detector = SITES + 3;
    let absorber = SITES + 1;
    let unit = |index: usize| {
        let mut rhs = [0.0; N];
        rhs[index] = 1.0;
        rhs
    };
    let b = slab(-1.0);
    let mut bt = b.clone();
    for i in 0..N {
        for j in 0..i {
            bt.swap(i * N + j, j * N + i);
        }
    }
    let lu = DenseLu::factor(N, b.clone());
    let q = unit(source);
    let x = solve(&lu, &q);
    let y = solve(&DenseLu::factor(N, bt), &unit(detector));
    let z = solve(&lu, &unit(absorber));
    check(x[detector], y[source]);

    let mut previous = 0.0;
    for h in [0.25, 2.0] {
        let mut perturbed = b.clone();
        perturbed[absorber * N + absorber] += h;
        let updated = solve(&DenseLu::factor(N, perturbed), &q);
        let drop = x[detector] - updated[detector];
        let predicted = h * y[absorber] * x[absorber] / (1.0 + h * z[absorber]);
        check(drop, predicted);
        assert!(drop > previous, "h={h}, drop={drop}, previous={previous}");
        previous = drop;
    }
}
