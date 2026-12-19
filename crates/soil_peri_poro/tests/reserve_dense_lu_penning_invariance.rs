use soil_peri_poro::fixed_stress::DenseLu;

fn inverse_response(s: f64) -> f64 {
    let k = [-1.25, -0.75, 2.0];
    let c = [[0.0, -4.0, 0.25], [4.0, 0.0, -0.5], [-0.25, 0.5, 0.0]];
    let mut blocks = vec![0.0; 36];
    for i in 0..3 {
        blocks[6 * i + i] = k[i] - s;
        blocks[6 * (i + 3) + i + 3] = k[i] - s;
        for j in 0..3 {
            let imaginary = s.sqrt() * c[i][j];
            blocks[6 * i + j + 3] = -imaginary;
            blocks[6 * (i + 3) + j] = imaginary;
        }
    }
    let mut x = [0.0; 6];
    DenseLu::factor(6, blocks).solve_with_scratch(
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &mut [0.0; 6],
        &mut x,
    );
    assert!(x.iter().all(|v| v.is_finite()), "s={s}, x={x:?}");
    let response = x[0].recip();
    assert!(response.is_finite(), "s={s}, x={x:?}");
    response
}

#[test]
fn tilted_trap_resonance_sum_and_product() {
    let modes = [(0.0, 0.2), (1.875, 2.0), (12.0, 16.0)].map(|(mut lo, mut hi)| {
        let left = inverse_response(lo);
        let right = inverse_response(hi);
        assert!(left * right < 0.0, "interval [{lo}, {hi}]: {left}, {right}");
        for _ in 0..39 {
            let mid = (lo + hi) * 0.5;
            if inverse_response(mid).is_sign_positive() == left.is_sign_positive() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lo + hi) * 0.5
    });
    let sum: f64 = modes.iter().sum();
    let product: f64 = modes.iter().product();
    assert!((sum - 16.3125).abs() <= 1e-10, "sum={sum}, modes={modes:?}");
    assert!(
        (product - 1.875).abs() <= 1e-10,
        "product={product}, modes={modes:?}"
    );
}

#[test]
fn ideal_trap_midpoint_phase_and_signed_energy() {
    let h = 1.0 / 8.0;
    let a = [
        [0., 0., 0., 1., 0., 0.],
        [0., 0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 0., 1.],
        [1., 0., 0., 0., 4., 0.],
        [0., 1., 0., -4., 0., 0.],
        [0., 0., -2., 0., 0., 0.],
    ];
    let mut lhs = vec![0.0; 36];
    for (i, row) in a.iter().enumerate() {
        lhs[6 * i + i] = 1.0;
        for (j, value) in row.iter().enumerate() {
            lhs[6 * i + j] -= h * value / 2.0;
        }
    }
    let lu = DenseLu::factor(6, lhs);
    let mut scratch = [0.0; 6];
    for (w, sign) in [(2.0 - 3.0_f64.sqrt(), -1.0), (2.0 + 3.0_f64.sqrt(), 1.0)] {
        let mut state = [1.0, 0.0, 0.0, 0.0, -w, 0.0];
        for n in 1..=128 {
            let mut rhs = state;
            for (entry, row) in rhs.iter_mut().zip(&a) {
                let rate: f64 = row.iter().zip(state).map(|(coef, x)| coef * x).sum();
                *entry += h * rate / 2.0;
            }
            lu.solve_with_scratch(&rhs, &mut scratch, &mut state);
            let t = 2.0 * f64::from(n) * (h * w / 2.0).atan();
            let (sin, cos) = t.sin_cos();
            let expected = [cos, -sin, 0.0, -w * sin, -w * cos, 0.0];
            for (actual, target) in state.iter().zip(expected) {
                assert!(
                    actual.is_finite() && (actual - target).abs() <= 1e-11,
                    "w={w}, step={n}, state={state:?}, expected={expected:?}"
                );
            }
            let [x, y, z, vx, vy, vz] = state;
            let energy = (vx * vx + vy * vy + vz * vz - x * x - y * y + 2.0 * z * z) / 2.0;
            assert!(
                energy.is_finite()
                    && sign * energy > 0.0
                    && (energy - (w * w - 1.0) / 2.0).abs() <= 1e-11,
                "w={w}, step={n}, energy={energy}"
            );
        }
    }
}
