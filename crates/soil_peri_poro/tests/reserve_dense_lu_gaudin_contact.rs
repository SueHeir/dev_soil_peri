use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::PI;

fn solve<const N: usize>(lu: &DenseLu, rhs: [f64; N]) -> [f64; N] {
    let mut x = [0.0; N];
    lu.solve_with_scratch(&rhs, &mut [0.0; N], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));
    x
}

fn roots<const N: usize>(length: f64, c: f64, numbers: [f64; N]) -> ([f64; N], DenseLu) {
    let target = numbers.map(|q| 2.0 * PI * q);
    let mut k = target.map(|t| t / length);
    for step in 0..=25 {
        let mut residual = [0.0; N];
        let mut g = vec![0.0; N * N];
        for i in 0..N {
            residual[i] = length * k[i] - target[i];
            g[i * N + i] = length;
            for j in 0..N {
                if i == j {
                    continue;
                }
                let d = k[i] - k[j];
                residual[i] += 2.0 * (d / c).atan();
                let weight = 2.0 * c / (c * c + d * d);
                g[i * N + i] += weight;
                g[i * N + j] = -weight;
            }
        }
        assert!(residual.iter().all(|r| r.is_finite()));
        let max_residual = residual.iter().map(|r| r.abs()).fold(0.0, f64::max);
        let lu = DenseLu::factor(N, g);
        if max_residual <= 1e-12 {
            assert!(k.iter().all(|v| v.is_finite()));
            assert!(k.windows(2).all(|pair| pair[0] < pair[1]));
            return (k, lu);
        }
        assert!(step < 25, "residual after 25 updates: {max_residual}");
        let delta = solve(&lu, residual);
        for i in 0..N {
            k[i] -= delta[i];
        }
    }
    unreachable!()
}

fn contact_derivative<const N: usize>(lu: &DenseLu, k: &[f64; N], c: f64) -> [f64; N] {
    let rhs = k.map(|ki| {
        k.iter()
            .map(|kj| {
                let d = ki - kj;
                2.0 * d / (c * c + d * d)
            })
            .sum()
    });
    solve(lu, rhs)
}

fn check(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "got {actual}, expected {expected} within {tol}"
    );
}

#[test]
fn two_body_roots_and_contact_derivatives() {
    let (k, lu) = roots(1.0, PI, [-0.5, 0.5]);
    let dk = contact_derivative(&lu, &k, PI);
    for (i, sign) in [-1.0, 1.0].into_iter().enumerate() {
        check(k[i], sign * PI / 2.0, 1e-12);
        check(dk[i], sign / (PI + 2.0), 1e-12);
    }
}

#[test]
fn four_body_energy_sensitivities_and_scaling() {
    let numbers = [-1.5, -0.5, 0.5, 2.5];
    let (length, c, h) = (4.0, 2.0, 1e-5);
    let (k, lu) = roots(length, c, numbers);
    let sensitivity = |dk: [f64; 4]| k.iter().zip(dk).map(|(ki, di)| 2.0 * ki * di).sum::<f64>();
    let e_c = sensitivity(contact_derivative(&lu, &k, c));
    let e_l = sensitivity(solve(&lu, k.map(|ki| -ki)));
    assert!(e_c > 0.0 && e_l < 0.0);

    let energy = |ks: [f64; 4]| ks.iter().map(|x| x * x).sum::<f64>();
    let reconverged = |l, coupling| energy(roots(l, coupling, numbers).0);
    let fd_c = (reconverged(length, c + h) - reconverged(length, c - h)) / (2.0 * h);
    let fd_l = (reconverged(length + h, c) - reconverged(length - h, c)) / (2.0 * h);
    check(e_c, fd_c, 1e-8);
    check(e_l, fd_l, 1e-8);
    check(length * e_l - c * e_c, -2.0 * energy(k), 1e-11);
}
