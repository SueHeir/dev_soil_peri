use soil_peri_poro::{darcy, Dim};
use std::f64::consts::PI;

const D: f64 = 0.75;
const HORIZON: f64 = 1.5;

fn gauss_legendre(a: f64, b: f64) -> impl Iterator<Item = (f64, f64)> {
    const RULE: [(f64, f64); 4] = [
        (-0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
        (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
        (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ];
    let width = (b - a) / 16.0;
    (0..16).flat_map(move |i| {
        let mid = a + (f64::from(i) + 0.5) * width;
        RULE.into_iter()
            .map(move |(x, w)| (mid + x * width / 2.0, w * width / 2.0))
    })
}

#[test]
fn full_ball_matches_fourier_symbol() {
    let d = HORIZON;
    let mobility = darcy::micro_mobility(3.0, 4.0, d, Dim::Three);
    for z in [1.0, PI, 2.0 * PI] {
        let mut family = Vec::new();
        for (r, wr) in gauss_legendre(0.0, d) {
            for (u, wu) in gauss_legendre(-1.0, 1.0) {
                let volume = 2.0 * PI * r * r * wr * wu;
                family.push((mobility, (z * r * u / d).cos(), r, volume));
            }
        }
        let actual = darcy::flux_divergence(1.0, &family);
        let expected = 24.0 * D / d.powi(2) * ((1.0 - z.cos()) / z.powi(2) - 0.5);
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-10,
            "z={z}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn planar_pressure_step_matches_unscaled_cap_integral() {
    let d = HORIZON;
    let mobility = darcy::micro_mobility(3.0, 4.0, d, Dim::Three);
    for s in [0.25, 0.75, 1.25] {
        let mut family = Vec::new();
        for (r, wr) in gauss_legendre(s, d) {
            for (_, wu) in gauss_legendre(s / r, 1.0) {
                let volume = 2.0 * PI * r * r * wr * wu;
                family.push((mobility, 3.0, r, volume));
            }
        }
        let actual = darcy::flux_divergence(0.0, &family);
        let expected = 18.0 * D * (d - s).powi(2) / d.powi(4);
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-10,
            "s={s}: got {actual}, expected {expected}"
        );
    }
}
