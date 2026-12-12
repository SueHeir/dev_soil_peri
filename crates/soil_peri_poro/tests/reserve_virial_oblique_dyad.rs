use soil_peri_poro::effective_stress::virial_stress;

const XI: [f64; 3] = [1.0, 2.0, 0.0];
const FORCE: [f64; 3] = [0.0, 3.0, 4.0];
const VOLUME: f64 = 4.0;
const SIGMA: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [6.0, 12.0, 0.0], [8.0, 16.0, 0.0]];

#[test]
fn oblique_dyad_has_force_rows_and_bond_columns() {
    let sigma = virial_stress(&[(XI, FORCE, VOLUME)]);
    assert_eq!(sigma, SIGMA);

    let trace = sigma[0][0] + sigma[1][1] + sigma[2][2];
    let dot = FORCE[0] * XI[0] + FORCE[1] * XI[1] + FORCE[2] * XI[2];
    assert_eq!(trace, 0.5 * VOLUME * dot);
}

#[test]
fn quarter_turn_about_z_rotates_both_stress_indices() {
    let rotate = |[x, y, z]: [f64; 3]| [-y, x, z];
    let rotated = virial_stress(&[(rotate(XI), rotate(FORCE), VOLUME)]);

    // R sigma R^T for R(x, y, z) = (-y, x, z).
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = SIGMA;
    let expected = [[yy, -yx, -yz], [-xy, xx, xz], [-zy, zx, zz]];
    assert_eq!(rotated, expected);
}
