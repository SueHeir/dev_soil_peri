use soil_peri_poro::darcy::{flux_divergence, pressure_rate, stable_dt};

const STORAGE: f64 = 2.0;
const BONDS: [(f64, f64, f64); 2] = [(2.0, 1.0, 1.0), (3.0, 2.0, 2.0)];

fn euler_step(center: f64, neighbors: [f64; 2], dt: f64) -> f64 {
    let family = [0, 1].map(|i| {
        let (c, r, volume) = BONDS[i];
        (c, neighbors[i], r, volume)
    });
    let flux = flux_divergence(center, &family);
    center + dt * pressure_rate(STORAGE, flux, 1.0, 0.0)
}

#[test]
fn critical_step_gives_neighbor_average_independent_of_center() {
    let dt = stable_dt(STORAGE, &BONDS);
    assert_eq!(dt, 0.4);

    for center in [0.0, 3.0, 9.0] {
        assert_eq!(euler_step(center, [1.0, 6.0], dt), 4.0, "center={center}");
    }
}

#[test]
fn ten_percent_above_critical_step_undershoots_zero_neighbors() {
    let dt = stable_dt(STORAGE, &BONDS);
    let next = euler_step(1.0, [0.0, 0.0], 1.1 * dt);
    assert!(next < 0.0, "expected an undershoot, got {next}");
    assert!(
        (next + 0.1).abs() <= f64::EPSILON,
        "expected -0.1, got {next}"
    );
}
