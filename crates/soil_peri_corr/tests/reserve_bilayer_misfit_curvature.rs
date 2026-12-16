use soil_peri_corr::TransverselyIsotropic;

const D: f64 = 1.0 / 64.0;

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

struct Section {
    n: f64,
    m: f64,
    energy: f64,
}

fn section(e: f64, k: f64) -> Section {
    let mut result = Section {
        n: 0.0,
        m: 0.0,
        energy: 0.0,
    };
    let offset = 0.5 / 3.0_f64.sqrt();
    let weight = 0.5;
    for (center, young, misfit) in [(-0.5, 4.0, 0.0), (0.5, 1.0, D)] {
        let material =
            TransverselyIsotropic::from_engineering(young, young, 0.25, 0.25, young / 2.5)
                .expect("valid isotropic layer");
        for z in [center - offset, center + offset] {
            let q = e + k * z - misfit;
            let strain = [[q, 0.0, 0.0], [0.0, -q / 4.0, 0.0], [0.0, 0.0, -q / 4.0]];
            let stress = material.pk2_from_strain(&strain, [0.0, 0.0, 1.0]);
            for (i, row) in stress.iter().enumerate() {
                for (j, &s) in row.iter().enumerate() {
                    if (i, j) != (0, 0) {
                        check(s / D, 0.0);
                    }
                    result.energy += 0.5 * weight * s * strain[i][j];
                }
            }
            result.n += weight * stress[0][0];
            result.m += weight * z * stress[0][0];
        }
    }
    assert!(result.n.is_finite() && result.m.is_finite() && result.energy.is_finite());
    result
}

#[test]
fn free_section_balances_force_and_moment() {
    let base = section(0.0, 0.0);
    let axial = section(D, 0.0);
    let bending = section(0.0, D);

    let ne = (axial.n - base.n) / D;
    let me = (axial.m - base.m) / D;
    let nk = (bending.n - base.n) / D;
    let mk = (bending.m - base.m) / D;
    let det = ne * mk - nk * me;
    assert!(det.is_finite() && det != 0.0);
    let e = (nk * base.m - mk * base.n) / det;
    let k = (me * base.n - ne * base.m) / det;
    check(e / D, 29.0 / 73.0);
    check(k / D, 48.0 / 73.0);

    let free = section(e, k);
    check(free.n / D, 0.0);
    check(free.m / D, 0.0);
}

#[test]
fn flat_section_moment_and_energy_release() {
    let n0 = section(0.0, 0.0).n;
    let n1 = section(D, 0.0).n;
    assert!(n0 < 0.0 && n1 > 0.0);
    let e = -D * n0 / (n1 - n0);
    check(e / D, 1.0 / 5.0);

    let flat = section(e, 0.0);
    check(flat.n / D, 0.0);
    check(flat.m / D, -4.0 / 5.0);
    check(flat.energy / (D * D), 2.0 / 5.0);

    let released = section(29.0 * D / 73.0, 48.0 * D / 73.0);
    check((flat.energy - released.energy) / (D * D), 96.0 / 365.0);
}
