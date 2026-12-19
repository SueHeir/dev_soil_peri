use soil_peri_corr::NeoHookean;

struct State {
    a: f64,
    v: f64,
    p: f64,
    e: f64,
}

fn fan(x: f64) -> State {
    let material = NeoHookean {
        lambda: 0.0,
        mu: 4.0,
    };
    let a = 2.0 / (x * x - 4.0).sqrt();
    let h = |z: f64| 2.0 * ((1.0 + z * z).sqrt() - (1.0 / z).asinh());
    let v = h(1.0) - h(a);
    let f = [[a, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let stress = material.pk1(&f).expect("fan deformation must admit PK1");
    let w = material
        .energy(&f)
        .expect("fan deformation must admit energy");
    let e = w + v * v / 2.0;
    assert!(
        stress.iter().flatten().all(|s| s.is_finite()),
        "PK1 at x={x}"
    );
    assert!([a, v, w, e].iter().all(|s| s.is_finite()), "state at x={x}");
    State {
        a,
        v,
        p: stress[0][0],
        e,
    }
}

#[test]
fn local_momentum_and_energy_balances() {
    let h = 0.0005;
    for x in [2.9, 3.1, 3.4, 3.55] {
        let [left2, left, _, right, right2] = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|offset| {
            let at = x + offset * h;
            let s = fan(at);
            assert!(s.p < 0.0, "P={} at x={at}", s.p);
            s
        });
        let derivative = |f: fn(&State) -> f64| {
            (8.0 * (f(&right) - f(&left)) - (f(&right2) - f(&left2))) / (12.0 * h)
        };
        let da = -2.0 * x / (x * x - 4.0).powf(1.5);
        let dv = -x * da;
        let momentum = derivative(|s| s.p) + x * dv;
        let energy = derivative(|s| s.v * s.p) + x * derivative(|s| s.e);
        assert!(
            momentum.abs() < 1e-9,
            "momentum residual {momentum} at x={x}"
        );
        assert!(energy.abs() < 1e-9, "energy residual {energy} at x={x}");
    }
}

#[test]
fn simpson_inventory_matches_reference_and_moving_boundaries() {
    const N: usize = 1024;
    let lo = 8.0_f64.sqrt();
    let hi = 13.0_f64.sqrt();
    let dx = (hi - lo) / N as f64;
    let mut sum = [0.0; 3];
    for i in 0..=N {
        let s = fan(lo + i as f64 * dx);
        let weight = match i {
            0 | N => 1.0,
            _ if i % 2 == 1 => 4.0,
            _ => 2.0,
        };
        for (total, value) in sum.iter_mut().zip([s.a, s.v, s.e]) {
            *total += weight * value;
        }
    }
    let boundary = |x| {
        let s = fan(x);
        [x * s.a + s.v, x * s.v + s.p, x * s.e + s.v * s.p]
    };
    let lower = boundary(lo);
    let upper = boundary(hi);
    let reference = [0.6267792605351321, 0.45792378944239365, 0.3297783415769544];
    for (i, name) in ["a", "v", "E"].iter().enumerate() {
        let inventory = sum[i] * dx / 3.0;
        let balance = upper[i] - lower[i];
        assert!(
            (inventory - reference[i]).abs() < 1e-11,
            "{name}: inventory {inventory}, reference {}",
            reference[i]
        );
        assert!(
            (inventory - balance).abs() < 1e-11,
            "{name}: inventory {inventory}, boundary {balance}"
        );
    }
}
