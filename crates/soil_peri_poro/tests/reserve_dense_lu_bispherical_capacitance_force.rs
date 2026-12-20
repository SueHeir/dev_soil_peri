use soil_peri_poro::DenseLu;

const MODES: usize = 12;
const TERMS: i32 = 50;
const TOL: f64 = 1e-11;

fn translation(i: usize, j: usize, d: f64) -> f64 {
    let mut binomial = 1;
    for k in 1..=i {
        binomial = binomial * (j + k) / k;
    }
    binomial as f64 / d.powi((i + j + 1) as i32)
}

#[test]
fn two_sphere_monopoles_match_bispherical_capacitance() {
    const DIM: usize = 2 * MODES;
    for d in [5.0_f64, 6.0] {
        let mut matrix = vec![0.0; DIM * DIM];
        for i in 0..MODES {
            matrix[i * DIM + i] = 1.0;
            matrix[(MODES + i) * DIM + MODES + i] = 1.0;
            for j in 0..MODES {
                let t = translation(i, j, d);
                matrix[i * DIM + MODES + j] = t;
                matrix[(MODES + i) * DIM + j] = t;
            }
        }
        let lu = DenseLu::factor(DIM, matrix);

        let a = (d / 2.0).acosh();
        let u = |n: i32| a.sinh() / (f64::from(n) * a).sinh();
        let diagonal: f64 = (1..=TERMS).step_by(2).map(u).sum();
        let mutual = -(2..=TERMS).step_by(2).map(u).sum::<f64>();

        let mut scratch = [0.0; DIM];
        let mut q = [0.0; DIM];
        for col in 0..2 {
            let mut rhs = [0.0; DIM];
            rhs[col * MODES] = 1.0;
            lu.solve_with_scratch(&rhs, &mut scratch, &mut q);
            for row in 0..2 {
                let expected = if row == col { diagonal } else { mutual };
                let actual = q[row * MODES];
                let error = (actual - expected).abs();
                assert!(
                    error.is_finite() && error <= TOL,
                    "D={d}, C[{row},{col}]: got {actual}, expected {expected}, error={error:e}"
                );
            }
        }
    }
}

#[test]
fn grounded_plane_traction_matches_fixed_charge_energy_derivative() {
    const DIM: usize = MODES - 1;
    for d in [5.0_f64, 6.0] {
        let mut matrix = vec![0.0; DIM * DIM];
        let mut rhs = [0.0; DIM];
        for i in 1..MODES {
            rhs[i - 1] = translation(i, 0, d);
            for j in 1..MODES {
                let identity = if i == j { 1.0 } else { 0.0 };
                matrix[(i - 1) * DIM + j - 1] = identity - translation(i, j, d);
            }
        }
        let lu = DenseLu::factor(DIM, matrix);
        let mut q = [0.0; MODES];
        q[0] = 1.0;
        lu.solve_with_scratch(&rhs, &mut [0.0; DIM], &mut q[1..]);
        let traction: f64 = (1..MODES).map(|i| i as f64 * q[i] * q[i - 1]).sum();

        let a = (d / 2.0).acosh();
        let mut capacitance = 0.0;
        let mut numerator = 0.0;
        for n in 1..=TERMS {
            let n = f64::from(n);
            let u = a.sinh() / (n * a).sinh();
            capacitance += u;
            numerator += u * (n / (n * a).tanh() - 1.0 / a.tanh());
        }
        let expected = numerator / (2.0 * a.sinh() * capacitance.powi(2));
        let error = (traction - expected).abs();
        assert!(
            error.is_finite() && error <= TOL,
            "D={d}, traction={traction}, energy derivative={expected}, error={error:e}"
        );
    }
}
