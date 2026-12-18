use soil_peri_poro::fixed_stress::DenseLu;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

fn mean_velocity_and_power(x: f64, y: f64, xdot: f64, ydot: f64) -> (f64, f64) {
    let (a, b, c) = (1.0 / x, 1.0 / y, 1.0 / (x + y));
    let mobility = [[1.0, a, c], [a, 1.0, b], [c, b, 1.0]];
    let mut system = Vec::with_capacity(9);
    for pair in mobility.windows(2) {
        system.extend((0..3).map(|j| pair[1][j] - pair[0][j]));
    }
    system.extend([1.0; 3]);

    let mut force = [0.0; 3];
    DenseLu::factor(3, system).solve_with_scratch(&[xdot, ydot, 0.0], &mut [0.0; 3], &mut force);
    let velocity = mobility.map(|row| dot(row, force));
    assert!(force.iter().chain(&velocity).all(|v| v.is_finite()));
    let mean = velocity.iter().sum::<f64>() / 3.0;
    let power = dot(force, velocity);
    assert!(mean.is_finite() && power.is_finite());
    (mean, power)
}

fn simpson(duration: f64, sample: impl Fn(f64) -> f64) -> f64 {
    const PANELS: usize = 256;
    let h = duration / PANELS as f64;
    let mut sum = sample(0.0) + sample(duration);
    for i in 1..PANELS {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * sample(i as f64 * h);
    }
    sum * h / 3.0
}

#[test]
fn rectangular_stroke_reverses_displacement() {
    let mut path = [(5.0, 6.0), (8.0, 6.0), (8.0, 9.0), (5.0, 9.0), (5.0, 6.0)];
    let expected = 0.08205500072618455;
    for target in [expected, -expected] {
        let mut displacement = 0.0;
        for leg in path.windows(2) {
            let (x, y) = leg[0];
            let (dx, dy) = (leg[1].0 - x, leg[1].1 - y);
            displacement += simpson(1.0, |t| {
                mean_velocity_and_power(x + dx * t, y + dy * t, dx, dy).0
            });
        }
        assert!(
            displacement.is_finite() && (displacement - target).abs() <= 1e-11,
            "displacement={displacement}, expected={target}"
        );
        path.reverse();
    }
}

#[test]
fn symmetric_breathing_does_work_without_translation() {
    let mut work = 0.0;
    for (start, speed) in [(5.0, 1.0), (8.0, -1.0)] {
        work += simpson(3.0, |t| {
            let length = start + speed * t;
            let (mean, power) = mean_velocity_and_power(length, length, speed, speed);
            assert!(
                mean.abs() < 1e-13,
                "mean={mean} at L={length}, speed={speed}"
            );
            power
        });
    }
    let expected = 12.0 + 2.0 * (15.0_f64 / 9.0).ln();
    assert!(
        work.is_finite() && (work - expected).abs() <= 1e-10,
        "work={work}, expected={expected}"
    );
}
