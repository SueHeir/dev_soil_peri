use soil_peri_atom::PeriAtom;
use soil_peri_poro::slices::SliceTable;

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "got {actual}, expected {expected}"
    );
}

fn broadcast(table: &SliceTable, field: &[f64], expected: &[f64]) -> Vec<f64> {
    assert_eq!(table.n_slices(), expected.len());
    let mut result = field.to_vec();
    for (s, &target) in expected.iter().enumerate() {
        let mean = table.slice_mean(s, field);
        close(mean, target);
        table.fill_slice(s, &mut result, mean);
    }
    result
}

#[test]
fn plane_pressure_dilatation_work_partition() {
    let mut pd = PeriAtom::new();
    let y = [-2.0, 0.0, 3.0];
    let planes = [1, 0, 1, 2, 1, 0, 1];
    let pressure = [2., 1., 4., 7., 6., 5., 12., 999.];
    let theta = [1., 3., 3., 4., -1., 1., 5., -777.];
    for (row, &s) in planes.iter().enumerate() {
        pd.ref_pos.push([row as f64, y[s], 0.]);
        pd.displacement.push([f64::NAN; 3]);
    }
    let ghost = planes.len();
    pd.ref_pos.push([8., 0., 0.]);
    pd.displacement.push([f64::NAN; 3]);
    pd.volume.resize(ghost + 1, 1.0);

    let table = SliceTable::from_sorted_axis(ghost, &pd, 1, 0.125);
    let p_mean = [3., 6., 7.];
    let t_mean = [2., 2., 4.];
    let p = broadcast(&table, &pressure, &p_mean);
    let t = broadcast(&table, &theta, &t_mean);
    assert_eq!((p[ghost], t[ghost]), (pressure[ghost], theta[ghost]));

    let mut microscopic = 0.;
    let mut resolved = [0.; 3];
    let mut cross = [0.; 3];
    let mut mixed_p = [0.; 3];
    let mut mixed_t = [0.; 3];
    for (i, &s) in planes.iter().enumerate() {
        close(p[i], p_mean[s]);
        close(t[i], t_mean[s]);
        let dp = pressure[i] - p[i];
        let dt = theta[i] - t[i];
        microscopic += pressure[i] * theta[i];
        resolved[s] += p[i] * t[i];
        cross[s] += dp * dt;
        mixed_p[s] += dp * t[i];
        mixed_t[s] += p[i] * dt;
    }
    for s in 0..3 {
        close(table.coords[s], y[s]);
        close(resolved[s], [12., 48., 28.][s]);
        close(cross[s], [-4., 20., 0.][s]);
        close(mixed_p[s], 0.);
        close(mixed_t[s], 0.);
    }
    let resolved_total = resolved.iter().sum::<f64>();
    let cross_total = cross.iter().sum::<f64>();
    close(resolved_total, 88.);
    close(cross_total, 16.);
    close(microscopic, 104.);
    close(microscopic, resolved_total + cross_total);
}

#[test]
fn nested_pressure_fluctuation_partition() {
    let mut pd = PeriAtom::new();
    let order = [5, 2, 7, 0, 4, 3, 1, 6];
    let pressure = order.map(|i| {
        pd.ref_pos.push([0., 0., i as f64 / 4.]);
        pd.displacement.push([f64::NAN; 3]);
        [1., 3., 6., 10., 2., 4., 5., 9.][i]
    });
    let fine = SliceTable::from_sorted_axis(order.len(), &pd, 2, 0.5);
    let coarse = SliceTable::from_sorted_axis(order.len(), &pd, 2, 1.0);
    let fine_means = [2., 8., 3., 7.];
    let f = broadcast(&fine, &pressure, &fine_means);
    let c = broadcast(&coarse, &pressure, &[5., 5.]);
    let nested = broadcast(&coarse, &f, &[5., 5.]);

    let mut within = 0.;
    let mut between = 0.;
    let mut total = 0.;
    for (row, &i) in order.iter().enumerate() {
        close(f[row], fine_means[i / 2]);
        close(c[row], 5.);
        close(nested[row], c[row]);
        within += (pressure[row] - f[row]).powi(2);
        between += (f[row] - c[row]).powi(2);
        total += (pressure[row] - c[row]).powi(2);
    }
    close(within, 20.);
    close(between, 52.);
    close(total, 72.);
    close(total, within + between);
}
