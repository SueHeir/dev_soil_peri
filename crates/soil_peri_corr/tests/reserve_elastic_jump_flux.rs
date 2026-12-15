use soil_peri_corr::NeoHookean;

type Vector = [f64; 3];
type Matrix = [Vector; 3];

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct State {
    f: Matrix,
    v: Vector,
    traction: Vector,
    w: f64,
}

impl State {
    fn new(f: Matrix, v: Vector) -> Self {
        let material = NeoHookean {
            lambda: 4.0,
            mu: 2.0,
        };
        let p = material.pk1(&f).expect("valid PK1 stress");
        let w = material.energy(&f).expect("valid strain energy");
        assert!(p.iter().flatten().all(|x| x.is_finite()));
        assert!(w.is_finite() && v.iter().all(|x| x.is_finite()));
        Self {
            f,
            v,
            traction: p.map(|row| row[0]),
            w,
        }
    }

    fn energy(&self) -> f64 {
        self.w + dot(self.v, self.v)
    }
}

fn check_jump_and_loss(left: &State, right: &State, s: f64, expected_loss: f64) {
    assert!(s.is_finite());
    for i in 0..3 {
        let df_n = right.f[i][0] - left.f[i][0];
        let dv = right.v[i] - left.v[i];
        let dt = right.traction[i] - left.traction[i];
        close(s * df_n + dv, 0.0);
        close(2.0 * s * dv + dt, 0.0);
    }
    let power_jump = dot(right.v, right.traction) - dot(left.v, left.traction);
    let loss = s * (right.energy() - left.energy()) + power_jump;
    close(loss, expected_loss);
}

#[test]
fn longitudinal_compression_satisfies_lax_bounds_and_dissipates_energy() {
    let s = (3.0 + 8.0 * std::f64::consts::LN_2).sqrt();
    assert!(2.0 < s && s < 4.306411202437543);
    let right = State::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    );
    let left = State::new(
        [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.5 * s, 0.0, 0.0],
    );
    for (actual, expected) in left
        .traction
        .into_iter()
        .zip([-8.545177444479563, 0.0, 0.0])
    {
        close(actual, expected);
    }
    check_jump_and_loss(&left, &right, s, 1.575886802821923);
}

#[test]
fn isochoric_shear_on_prestressed_state_has_zero_loss() {
    let right = State::new(
        [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.5]],
        [0.0; 3],
    );
    let left = State::new(
        [[1.5, 0.5, 0.0], [1.0, 1.0, 0.0], [-0.75, 0.0, 1.5]],
        [-0.5, -1.0, 0.75],
    );
    for (i, expected) in [-1.0, -2.0, 1.5].into_iter().enumerate() {
        close(right.traction[i] - left.traction[i], expected);
    }
    close(right.w - left.w, -2.8125);
    check_jump_and_loss(&left, &right, 1.0, 0.0);
}
