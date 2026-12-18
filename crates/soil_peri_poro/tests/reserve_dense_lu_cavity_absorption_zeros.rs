use soil_peri_poro::fixed_stress::DenseLu;

type State = [f64; 4]; // Re(a), Im(a), Re(b), Im(b)

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "got {actual:e}, expected {expected:e}"
    );
}

struct Cavity {
    g: f64,
    w: f64,
    lu: DenseLu,
}

impl Cavity {
    fn new(g: f64, w: f64) -> Self {
        let rows = [
            [5.0, -w, 0.0, -g],
            [w, 5.0, g, 0.0],
            [0.0, -g, 1.0, -w],
            [g, 0.0, w, 1.0],
        ];
        Self {
            g,
            w,
            lu: DenseLu::factor(4, rows.concat()),
        }
    }

    fn solve(&self, rhs: State) -> State {
        let mut x = [f64::NAN; 4];
        self.lu.solve_with_scratch(&rhs, &mut [0.0; 4], &mut x);
        assert!(x.iter().all(|v| v.is_finite()));

        let [ar, ai, br, bi] = x;
        let (g, w) = (self.g, self.w);
        check(5.0 * ar - w * ai - g * bi, rhs[0]);
        check(5.0 * ai + w * ar + g * br, rhs[1]);
        check(br - w * bi - g * ai, rhs[2]);
        check(bi + w * br + g * ar, rhs[3]);
        x
    }

    fn driven(&self) -> State {
        self.solve([6.0_f64.sqrt(), 0.0, 0.0, 0.0])
    }
}

fn minus_i([ar, ai, br, bi]: State) -> State {
    [ai, -ar, bi, -br]
}

fn reflection([ar, ai, ..]: State) -> (f64, f64) {
    (6.0_f64.sqrt() * ar - 1.0, 6.0_f64.sqrt() * ai)
}

fn power((re, im): (f64, f64)) -> f64 {
    re * re + im * im
}

#[test]
fn split_zeros_conserve_power_and_partition_losses() {
    let zero = 3.0_f64.sqrt();
    for (w, expected) in [
        (0.0, 1.0 / 9.0),
        (-1.0, 1.0 / 25.0),
        (1.0, 1.0 / 25.0),
        (-zero, 0.0),
        (zero, 0.0),
        (-2.0, 1.0 / 169.0),
        (2.0, 1.0 / 169.0),
    ] {
        let x = Cavity::new(2.0, w).driven();
        let [ar, ai, br, bi] = x;
        let reflected = power(reflection(x));
        let bright = 4.0 * power((ar, ai));
        let dark = 2.0 * power((br, bi));
        check(reflected, expected);
        check(reflected + bright + dark, 1.0);
        if expected == 0.0 {
            check(bright, 2.0 / 3.0);
            check(dark, 1.0 / 3.0);
        }
    }
}

#[test]
fn coalesced_zero_has_real_curvature_and_quartic_power_notch() {
    let cavity = Cavity::new(1.0, 0.0);
    let x = cavity.driven();
    let dx = cavity.solve(minus_i(x));
    let ddx = cavity.solve(minus_i(dx).map(|v| 2.0 * v));

    let (re, im) = reflection(x);
    check(re, 0.0);
    check(im, 0.0);
    let scale = 6.0_f64.sqrt();
    check(scale * dx[0], 0.0);
    check(scale * dx[1], 0.0);
    check(scale * ddx[0], 1.0 / 3.0);
    check(scale * ddx[1], 0.0);

    for w in [-0.5_f64, 0.5, -1.0, 1.0, -2.0, 2.0] {
        let expected = w.powi(4) / ((6.0 - w * w).powi(2) + 36.0 * w * w);
        check(power(reflection(Cavity::new(1.0, w).driven())), expected);
    }
}
