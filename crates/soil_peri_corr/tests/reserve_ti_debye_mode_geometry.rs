use soil_peri_corr::TransverselyIsotropic;

const PANELS: usize = 2048;
const MODES: [(&str, f64, f64); 3] = [("qL", 6.0, 3.0), ("qT", 2.0, 2.0), ("SH", 3.0, 2.0)];

fn speeds() -> impl Fn(f64) -> [f64; 3] {
    let material = TransverselyIsotropic::from_engineering(3.0, 6.0, 0.0, 0.0, 2.0).unwrap();
    move |mu| {
        let (ql, qt, sh) = material.christoffel_wave_speeds(mu.acos(), 1.0);
        [ql, qt, sh]
    }
}

fn simpson(f: impl Fn(f64) -> f64) -> f64 {
    let mut sum = f(0.0) + f(1.0);
    for i in 1..PANELS {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * f(i as f64 / PANELS as f64);
    }
    sum / (3.0 * PANELS as f64)
}

fn derivative(v: impl Fn(f64) -> f64, mu: f64) -> f64 {
    let h = 1e-4;
    if mu == 0.0 || mu == 1.0 {
        let step = if mu == 0.0 { h } else { -h };
        return (-25.0 * v(mu) + 48.0 * v(mu + step) - 36.0 * v(mu + 2.0 * step)
            + 16.0 * v(mu + 3.0 * step)
            - 3.0 * v(mu + 4.0 * step))
            / (12.0 * step);
    }
    (8.0 * (v(mu + h) - v(mu - h)) - (v(mu + 2.0 * h) - v(mu - 2.0 * h))) / (12.0 * h)
}

fn check(mode: &str, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-9,
        "{mode}: actual={actual}, expected={expected}, absolute error={error}"
    );
}

#[test]
fn inverse_cubic_speed_matches_slowness_ellipsoid_volume_factor() {
    let speed = speeds();
    for (i, (mode, a, b)) in MODES.into_iter().enumerate() {
        let integral = simpson(|mu| 1.0 / speed(mu)[i].powi(3));
        check(mode, integral, 1.0 / (a * b.sqrt()));
    }
}

#[test]
fn positive_axial_group_flux_matches_projected_slowness_disk() {
    let speed = speeds();
    for (i, (mode, a, _)) in MODES.into_iter().enumerate() {
        let v = |mu| speed(mu)[i];
        let flux = simpson(|mu| {
            let phase = v(mu);
            (mu * phase + (1.0 - mu * mu) * derivative(v, mu)) / phase.powi(3)
        });
        check(mode, flux, 1.0 / (2.0 * a));
    }
}
