use soil_peri_poro::permeability::{kozeny_carman, porosity_from_volumetric_strain};

const PHI0: f64 = 0.4;
const J1: f64 = 0.8;
const J2: f64 = 1.5;

fn porosity_path() -> (f64, f64) {
    let phi1 = porosity_from_volumetric_strain(PHI0, J1 - 1.0);
    let phi2 = porosity_from_volumetric_strain(phi1, J2 - 1.0);
    (phi1, phi2)
}

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-14 * expected.abs(),
        "expected {expected:e}, got {actual:e}"
    );
}

#[test]
fn compression_then_expansion_conserves_solid_volume() {
    let (phi1, phi2) = porosity_path();
    assert_close(phi1, 0.25);
    assert_close(J1 * (1.0 - phi1), 0.6);
    assert_close(phi2, 0.5);
    assert_close(J1 * J2 * (1.0 - phi2), 0.6);
    assert_close(phi2, porosity_from_volumetric_strain(PHI0, J1 * J2 - 1.0));
}

#[test]
fn sequential_kozeny_carman_matches_direct_update() {
    let (phi1, phi2) = porosity_path();
    let k0 = 2.0e-12;
    let k1 = kozeny_carman(k0, PHI0, phi1);
    let sequential = kozeny_carman(k1, phi1, phi2);
    let direct = kozeny_carman(k0, PHI0, 0.5);

    assert_close(k1, 0.15625 * k0);
    assert_close(sequential, 2.8125 * k0);
    assert_close(direct, 2.8125 * k0);
    assert_close(sequential, direct);
}
