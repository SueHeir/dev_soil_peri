//! Thermomechanical coupling for linear isotropic thermal expansion in
//! bond-based and ordinary state-based peridynamics, together with classical
//! constrained linear thermoelastic reference solutions.
//!
//! All quantities use SI-consistent `f64` units. Temperature changes `dt` are
//! measured relative to a stress-free reference temperature (`dt = T - T_ref`),
//! so positive `dt` corresponds to heating and positive normal stress
//! corresponds to tension.

/// Thermal bond stretch for linear isotropic thermal expansion.
///
/// Uses the arithmetic mean of the endpoint temperature changes:
///
/// `s_th = alpha * (dt_i + dt_j) / 2`
///
/// where `alpha` is the linear coefficient of thermal expansion and `dt_i`,
/// `dt_j` are the temperature changes from the reference temperature at bond
/// endpoints `i` and `j`.
///
/// Reference: Oterkus, S., Madenci, E., and Agwai, A. (2014), "Fully coupled
/// peridynamic thermomechanics", *Journal of the Mechanics and Physics of
/// Solids*, 64, 1-23, doi:10.1016/j.jmps.2013.10.011.
pub fn bond_thermal_stretch(alpha: f64, dt_i: f64, dt_j: f64) -> f64 {
    alpha * (dt_i + dt_j) * 0.5
}

/// Mechanical (elastic/stress-producing) bond stretch.
///
/// Subtracts the thermal bond stretch from the total geometric bond stretch:
///
/// `s_mech = total_stretch - alpha * (dt_i + dt_j) / 2`
///
/// Reference: Oterkus, S., Madenci, E., and Agwai, A. (2014), "Fully coupled
/// peridynamic thermomechanics", *Journal of the Mechanics and Physics of
/// Solids*, 64, 1-23, doi:10.1016/j.jmps.2013.10.011.
pub fn mechanical_stretch(total_stretch: f64, alpha: f64, dt_i: f64, dt_j: f64) -> f64 {
    total_stretch - bond_thermal_stretch(alpha, dt_i, dt_j)
}

/// Mechanical extension scalar for ordinary state-based peridynamics.
///
/// Subtracts the thermal elongation from the total extension scalar `e`:
///
/// `e_mech = e - bond_thermal_stretch(alpha, dt_i, dt_j) * xi_len`
///
/// where `xi_len = |xi|` is the reference bond length.
///
/// Reference: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Fully coupled
/// peridynamic thermomechanics", *Journal of the Mechanics and Physics of
/// Solids*, 64, 1-23, doi:10.1016/j.jmps.2013.10.011.
pub fn mechanical_extension(e: f64, xi_len: f64, alpha: f64, dt_i: f64, dt_j: f64) -> f64 {
    e - bond_thermal_stretch(alpha, dt_i, dt_j) * xi_len
}

/// Combined isotropic inelastic bond stretch from thermal expansion and
/// prescribed eigenstrain (e.g. shrinkage or swelling).
///
/// Formula:
/// `s_inel = alpha * (dt_i + dt_j) / 2 + (eig_i + eig_j) / 2`
///
/// where `eig_i` and `eig_j` are the per-point isotropic eigenstrains (negative
/// for shrinkage, positive for swelling). The expression is symmetric in
/// `(i, j)`, preserving pairwise force antisymmetry.
pub fn bond_inelastic_stretch(alpha: f64, dt_i: f64, dt_j: f64, eig_i: f64, eig_j: f64) -> f64 {
    bond_thermal_stretch(alpha, dt_i, dt_j) + 0.5 * (eig_i + eig_j)
}

/// Mechanical (elastic) bond stretch after subtracting both thermal expansion
/// and prescribed eigenstrain.
///
/// `s_mech = total_stretch - bond_inelastic_stretch(alpha, dt_i, dt_j, eig_i, eig_j)`
pub fn mechanical_stretch_with_eigenstrain(
    total_stretch: f64,
    alpha: f64,
    dt_i: f64,
    dt_j: f64,
    eig_i: f64,
    eig_j: f64,
) -> f64 {
    total_stretch - bond_inelastic_stretch(alpha, dt_i, dt_j, eig_i, eig_j)
}

/// Mechanical (elastic) extension scalar for ordinary state-based peridynamics
/// after subtracting both thermal expansion and prescribed eigenstrain.
///
/// `e_mech = e - bond_inelastic_stretch(alpha, dt_i, dt_j, eig_i, eig_j) * xi_len`
pub fn mechanical_extension_with_eigenstrain(
    e: f64,
    xi_len: f64,
    alpha: f64,
    dt_i: f64,
    dt_j: f64,
    eig_i: f64,
    eig_j: f64,
) -> f64 {
    e - bond_inelastic_stretch(alpha, dt_i, dt_j, eig_i, eig_j) * xi_len
}

/// Unconstrained linear isotropic thermal strain.
///
/// `epsilon_th = alpha * dt`
///
/// where `alpha` is the linear coefficient of thermal expansion and `dt` is
/// the temperature change from the reference temperature.
///
/// Primary sources: Timoshenko, S. P. & Goodier, J. N. (1970), *Theory of
/// Elasticity*, 3rd ed., McGraw-Hill, Ch. 13, ISBN 978-0070647206; Boley, B. A.
/// & Weiner, J. H. (1960), *Theory of Thermal Stresses*, John Wiley & Sons,
/// Ch. 8, ISBN 978-0471086796.
pub fn free_strain(alpha: f64, dt: f64) -> f64 {
    alpha * dt
}

/// Hydrostatic normal stress in a fully constrained 3D linear isotropic body.
///
/// `sigma = -youngs * alpha * dt / (1 - 2 * nu)`
///
/// Valid for `nu != 0.5`. Heating (`dt > 0`) with `youngs > 0`, `alpha > 0`,
/// and `nu < 0.5` produces compressive (negative) stress.
///
/// Primary sources: Timoshenko, S. P. & Goodier, J. N. (1970), *Theory of
/// Elasticity*, 3rd ed., McGraw-Hill, Ch. 13, ISBN 978-0070647206; Boley, B. A.
/// & Weiner, J. H. (1960), *Theory of Thermal Stresses*, John Wiley & Sons,
/// Ch. 8, ISBN 978-0471086796.
pub fn constrained_stress_3d(youngs: f64, nu: f64, alpha: f64, dt: f64) -> f64 {
    -youngs * alpha * dt / (1.0 - 2.0 * nu)
}

/// Axial normal stress in a fully constrained 1D linear isotropic bar.
///
/// `sigma = -youngs * alpha * dt`
///
/// Heating (`dt > 0`) with `youngs > 0` and `alpha > 0` produces compressive
/// (negative) stress.
///
/// Primary sources: Timoshenko, S. P. & Goodier, J. N. (1970), *Theory of
/// Elasticity*, 3rd ed., McGraw-Hill, Ch. 13, ISBN 978-0070647206; Boley, B. A.
/// & Weiner, J. H. (1960), *Theory of Thermal Stresses*, John Wiley & Sons,
/// Ch. 8, ISBN 978-0471086796.
pub fn constrained_stress_bar(youngs: f64, alpha: f64, dt: f64) -> f64 {
    -youngs * alpha * dt
}

/// Equal biaxial in-plane normal stress in a fully constrained 2D plane-stress
/// linear isotropic body.
///
/// `sigma = -youngs * alpha * dt / (1 - nu)`
///
/// Valid for `nu != 1.0`. Heating (`dt > 0`) with `youngs > 0`, `alpha > 0`,
/// and `nu < 1.0` produces compressive (negative) stress.
///
/// Primary sources: Timoshenko, S. P. & Goodier, J. N. (1970), *Theory of
/// Elasticity*, 3rd ed., McGraw-Hill, Ch. 13, ISBN 978-0070647206; Boley, B. A.
/// & Weiner, J. H. (1960), *Theory of Thermal Stresses*, John Wiley & Sons,
/// Ch. 8, ISBN 978-0471086796.
pub fn plane_stress_biaxial(youngs: f64, nu: f64, alpha: f64, dt: f64) -> f64 {
    -youngs * alpha * dt / (1.0 - nu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_thermal_expansion_gives_zero_mechanical_stretch_and_extension() {
        let alphas = [1.0e-6, 1.2e-5, 2.3e-5, 5.0e-4];
        let dts = [-120.0, -15.5, 0.0, 25.0, 300.0];
        let xi_lens = [1.0e-3, 0.25, 3.5];
        let tol = 1.0e-14;

        for &alpha in &alphas {
            for &dt in &dts {
                let s_free = free_strain(alpha, dt);
                let s_mech = mechanical_stretch(s_free, alpha, dt, dt);
                assert!(
                    s_mech.abs() <= tol,
                    "expected zero mechanical stretch for alpha={alpha}, dt={dt}, got {s_mech}"
                );

                for &xi_len in &xi_lens {
                    let e_free = s_free * xi_len;
                    let e_mech = mechanical_extension(e_free, xi_len, alpha, dt, dt);
                    assert!(
                        e_mech.abs() <= tol,
                        "expected zero mechanical extension for alpha={alpha}, dt={dt}, xi_len={xi_len}, got {e_mech}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_uniform_endpoint_temperatures_use_arithmetic_mean() {
        let alpha = 1.5e-5;
        let dt_i = 10.0;
        let dt_j = 50.0;
        let expected_stretch = alpha * 30.0;
        let tol = 1.0e-15;

        let s_ij = bond_thermal_stretch(alpha, dt_i, dt_j);
        let s_ji = bond_thermal_stretch(alpha, dt_j, dt_i);
        assert!((s_ij - expected_stretch).abs() <= tol);
        assert!((s_ji - expected_stretch).abs() <= tol);

        // Opposite endpoint temperature changes have zero mean thermal stretch.
        let s_cancel = bond_thermal_stretch(alpha, -40.0, 40.0);
        assert!(s_cancel.abs() <= tol);

        // Mechanical stretch and extension match the mean temperature change.
        let total_stretch = 1.0e-3;
        let s_mech = mechanical_stretch(total_stretch, alpha, dt_i, dt_j);
        assert!((s_mech - (total_stretch - expected_stretch)).abs() <= tol);

        let xi_len = 0.4;
        let total_ext = total_stretch * xi_len;
        let e_mech = mechanical_extension(total_ext, xi_len, alpha, dt_i, dt_j);
        assert!((e_mech - (total_ext - expected_stretch * xi_len)).abs() <= tol);
    }

    #[test]
    fn sign_conventions_and_reference_values() {
        let youngs = 200.0e9;
        let nu = 0.25;
        let alpha = 1.0e-5;
        let dt_heat = 100.0;
        let dt_cool = -100.0;
        let rel_tol = 1.0e-12;

        // Heating under constraint produces compressive (negative) stress.
        let s_bar_heat = constrained_stress_bar(youngs, alpha, dt_heat);
        let s_biax_heat = plane_stress_biaxial(youngs, nu, alpha, dt_heat);
        let s_3d_heat = constrained_stress_3d(youngs, nu, alpha, dt_heat);

        assert!(free_strain(alpha, dt_heat) > 0.0);
        assert!(s_bar_heat < 0.0);
        assert!(s_biax_heat < 0.0);
        assert!(s_3d_heat < 0.0);

        let expected_bar = -200.0e6;
        let expected_biax = -200.0e6 / 0.75;
        let expected_3d = -400.0e6;

        assert!((s_bar_heat - expected_bar).abs() <= rel_tol * expected_bar.abs());
        assert!((s_biax_heat - expected_biax).abs() <= rel_tol * expected_biax.abs());
        assert!((s_3d_heat - expected_3d).abs() <= rel_tol * expected_3d.abs());

        // Cooling under constraint produces tensile (positive) stress.
        assert!(free_strain(alpha, dt_cool) < 0.0);
        assert!(constrained_stress_bar(youngs, alpha, dt_cool) > 0.0);
        assert!(plane_stress_biaxial(youngs, nu, alpha, dt_cool) > 0.0);
        assert!(constrained_stress_3d(youngs, nu, alpha, dt_cool) > 0.0);
    }

    #[test]
    fn zero_poissons_ratio_reduces_3d_and_biaxial_to_bar() {
        let youngs_values = [1.0e7, 70.0e9, 210.0e9];
        let alphas = [5.0e-6, 1.2e-5];
        let dts = [-80.0, 0.0, 45.0];
        let rel_tol = 1.0e-14;

        for &youngs in &youngs_values {
            for &alpha in &alphas {
                for &dt in &dts {
                    let bar = constrained_stress_bar(youngs, alpha, dt);
                    let stress_3d = constrained_stress_3d(youngs, 0.0, alpha, dt);
                    let stress_biax = plane_stress_biaxial(youngs, 0.0, alpha, dt);
                    let scale = bar.abs().max(1.0);

                    assert!(
                        (stress_3d - bar).abs() <= rel_tol * scale,
                        "nu=0 3D stress {stress_3d} did not match bar stress {bar}"
                    );
                    assert!(
                        (stress_biax - bar).abs() <= rel_tol * scale,
                        "nu=0 biaxial stress {stress_biax} did not match bar stress {bar}"
                    );
                }
            }
        }
    }

    #[test]
    fn eigenstrain_shrinkage_enters_inelastic_stretch_symmetrically() {
        let alpha = 1.0e-5;
        let dt_i = 20.0;
        let dt_j = 40.0;
        let eig_i = -0.02;
        let eig_j = -0.04;
        let expected = alpha * 30.0 - 0.03;
        let s_ij = bond_inelastic_stretch(alpha, dt_i, dt_j, eig_i, eig_j);
        let s_ji = bond_inelastic_stretch(alpha, dt_j, dt_i, eig_j, eig_i);
        assert!((s_ij - expected).abs() < 1e-15);
        assert!((s_ji - expected).abs() < 1e-15);
        assert!(
            mechanical_stretch_with_eigenstrain(expected, alpha, dt_i, dt_j, eig_i, eig_j).abs()
                < 1e-15
        );
        assert!(
            mechanical_extension_with_eigenstrain(
                expected * 0.5,
                0.5,
                alpha,
                dt_i,
                dt_j,
                eig_i,
                eig_j
            )
            .abs()
                < 1e-15
        );
    }
}
