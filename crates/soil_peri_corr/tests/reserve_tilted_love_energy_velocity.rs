use soil_peri_corr::Orthotropic;
use std::f64::consts::FRAC_PI_4 as H;

type Pair = [f64; 2];
const LAYER_RHO: f64 = 3.5;
const SUBSTRATE_RHO: f64 = 3.0;

fn material(g13: f64, g23: f64) -> Orthotropic {
    Orthotropic::from_engineering(8.0, 8.0, 8.0, 0.0, 0.0, 0.0, 2.0, g13, g23).unwrap()
}

fn layer(y: f64) -> (Pair, Pair, Pair) {
    let (s, c) = y.sin_cos();
    let (b, a) = (-0.5 * y).sin_cos();
    let u = [a * c, b * c];
    let du = [-a * s + 0.5 * u[1], -b * s - 0.5 * u[0]];
    let ddu = [-1.25 * u[0] - b * s, -1.25 * u[1] + a * s];
    (u, du, ddu)
}

fn substrate(y: f64) -> (Pair, Pair, Pair) {
    let decay = (-0.5 * (y - H)).exp();
    let u = layer(H).0.map(|v| v * decay);
    (u, u.map(|v| -0.5 * v), u.map(|v| 0.25 * v))
}

fn traction(m: &Orthotropic, u: Pair, du: Pair) -> (Pair, Pair) {
    let stress = |dx: f64, dy: f64| {
        let (x, y) = (0.5 * dx, 0.5 * dy);
        let strain = [[0.0, 0.0, x], [0.0, 0.0, y], [x, y, 0.0]];
        let t = m
            .pk2_from_strain(&strain, [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0])
            .unwrap();
        assert!(t[2][0].is_finite() && t[2][1].is_finite());
        (t[2][0], t[2][1])
    };
    let (xr, yr) = stress(-u[1], du[0]);
    let (xi, yi) = stress(u[0], du[1]);
    ([xr, xi], [yr, yi])
}

fn check_zero(y: f64, [re, im]: Pair) {
    let error = re.hypot(im);
    assert!(
        error.is_finite() && error <= 1e-12,
        "y={y}, residual=({re}, {im})"
    );
}

#[test]
fn free_surface_interface_and_momentum_balance() {
    let top = material(3.0, 1.0);
    let base = material(4.0, 4.0);
    let (u, du, _) = layer(0.0);
    check_zero(0.0, traction(&top, u, du).1);

    let (u, du, _) = layer(H);
    let upper = traction(&top, u, du).1;
    let (u, du, _) = substrate(H);
    let lower = traction(&base, u, du).1;
    check_zero(H, [upper[0] - lower[0], upper[1] - lower[1]]);

    for y in [0.13, 0.55, H + 0.2, H + 1.3] {
        let (m, rho, (u, du, ddu)) = if y < H {
            (&top, LAYER_RHO, layer(y))
        } else {
            (&base, SUBSTRATE_RHO, substrate(y))
        };
        let (tx, _) = traction(m, u, du);
        let (_, dty) = traction(m, du, ddu);
        check_zero(
            y,
            [-tx[1] + dty[0] + rho * u[0], tx[0] + dty[1] + rho * u[1]],
        );
    }
}

fn integrands(m: &Orthotropic, rho: f64, y: f64, (u, du, _): (Pair, Pair, Pair)) -> (f64, f64) {
    let (tx, ty) = traction(m, u, du);
    let flux = |t: Pair| t[1] * u[0] - t[0] * u[1];
    let vertical = flux(ty);
    assert!(
        vertical.is_finite() && vertical.abs() <= 1e-12,
        "y={y}, vertical flux={vertical}"
    );
    (flux(tx), rho * (u[0] * u[0] + u[1] * u[1]))
}

#[test]
fn energy_velocity_matches_dispersion_group_speed() {
    const N: usize = 256;
    let top = material(3.0, 1.0);
    let base = material(4.0, 4.0);
    let step = H / N as f64;
    let (mut flux, mut mass) = (0.0, 0.0);
    for j in 0..=N {
        let weight = match j {
            0 | N => 1.0,
            _ if j % 2 == 1 => 4.0,
            _ => 2.0,
        };
        let y = j as f64 * step;
        let (f, w) = integrands(&top, LAYER_RHO, y, layer(y));
        flux += weight * f;
        mass += weight * w;
    }
    // Both substrate integrands decay as exp(-(y-H)), with unit depth integral.
    let (tail_flux, tail_mass) = integrands(&base, SUBSTRATE_RHO, H, substrate(H));
    flux = flux * step / 3.0 + tail_flux;
    mass = mass * step / 3.0 + tail_mass;
    assert!(flux.is_finite() && mass.is_finite() && mass > 0.0);
    let speed = flux / mass;
    assert!(
        speed.is_finite() && (speed - 0.7905295879004223).abs() <= 1e-11,
        "energy velocity={speed}"
    );
}
