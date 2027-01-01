//! Discrete plane-crossing LPS Griffith fracture-energy diagnostic.
//!
//! Evaluates the discrete 3-D linear peridynamic solid (LPS) fracture energy
//! `G₀` [J/m²] directly on an intact reference family by summing the stored
//! bond energy of all intact bonds crossing an interior planar patch under
//! uniform isotropic critical stretch `s₀`:
//!
//! Under uniform isotropic stretch `s₀`, `θ = 3 s₀` and `e^d = 0`, so the
//! pairwise LPS bond force density is
//! `t_ij + t_ji = (9 K_i / m_i + 9 K_j / m_j) g_dil ω(r₀) r₀ s₀`.
//! Integrating from `0` to `s₀ r₀` gives the energy per crossing bond:
//! `U_ij = 0.5 * (9 K / m_i + 9 K / m_j) * g_dil * ω(r₀) * r₀² * s₀² * V_i * w_j * V_j`.
//! Summing over all intact bonds anchored on the negative side of the plane
//! within the patch and crossing to the positive side, then dividing by the
//! patch area, yields `G₀_measured`, which is compared against the continuum
//! integral `G₀_analytic = lps_fracture_energy(s₀, K, δ, influence)`.
//!
//! Both sides assume uniform stretch, so the check tests the quadrature, not the toughness of a crack.
//! The two agree only at `ν = 1/4`; see [`crate::lps_critical_stretch`].
//!
//! In 2-D (`dim = 2`) `θ = 2 s₀`, `9 K` becomes `4 K₂` with the in-plane bulk
//! modulus `K₂`, and the energy is per unit thickness.
//!
//! The hot bond scan operates directly over SoA columns (`PeriAtom::ref_pos`,
//! `PeriAtom::volume`, `PeriStateAtom::weighted_volume`,
//! `PeriStateAtom::surface_dilatation`, `BondStore::bonds`) using a pre-built
//! flat [`TagIndex`] with zero heap allocations and no `f64` atomics, keeping
//! it compatible with future device/GPU execution paths.

use soil_peri_atom::{PeriAtom, PeriMaterialTable};
use soil_core::{Atom, BondStore, CommResource};

use crate::{
    directional_bond_weight, lps_fracture_energy, lps_fracture_energy_planar, PeriStateAtom, StateConfig,
    SurfaceCorrection, TagIndex, BOND_INTACT,
};

/// Axis-aligned planar sampling patch for discrete plane-crossing Griffith
/// fracture-energy evaluation.
///
/// Counts every intact bond `(i, j)` whose negative-side endpoint `i` satisfies
/// `ref_pos[i][normal_axis] < plane_coord` and lies within
/// `[bounds_min[k], bounds_max[k]]` for both in-plane axes `k != normal_axis`,
/// and whose partner `j` lies on the positive side
/// `ref_pos[j][normal_axis] > plane_coord`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GriffithPatch {
    /// Axis normal to the fracture plane (`0 = x`, `1 = y`, `2 = z`).
    pub normal_axis: usize,
    /// Coordinate of the fracture plane along `normal_axis` \[m\].
    pub plane_coord: f64,
    /// Inclusive lower bounds `[x_min, y_min, z_min]` of the sampling patch.
    /// The `normal_axis` component is ignored.
    pub bounds_min: [f64; 3],
    /// Inclusive upper bounds `[x_max, y_max, z_max]` of the sampling patch.
    /// The `normal_axis` component is ignored.
    pub bounds_max: [f64; 3],
}

impl GriffithPatch {
    /// Constructs a general axis-aligned planar sampling patch.
    ///
    /// # Panics
    ///
    /// Panics if `normal_axis >= 3`.
    #[inline]
    pub fn new(
        normal_axis: usize,
        plane_coord: f64,
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
    ) -> Self {
        assert!(
            normal_axis < 3,
            "GriffithPatch::new: normal_axis must be 0, 1, or 2 (got {normal_axis})"
        );
        Self {
            normal_axis,
            plane_coord,
            bounds_min,
            bounds_max,
        }
    }

    /// Convenience constructor for a patch on the horizontal plane `y = y_mid`
    /// spanning `x ∈ [x0, x1]` and `z ∈ [z0, z1]`.
    #[inline]
    pub fn y_plane(y_mid: f64, x0: f64, x1: f64, z0: f64, z1: f64) -> Self {
        Self {
            normal_axis: 1,
            plane_coord: y_mid,
            bounds_min: [x0, y_mid, z0],
            bounds_max: [x1, y_mid, z1],
        }
    }

    /// Returns the in-plane area of the sampling patch \[m²\] (clamped to `>= 0`).
    #[inline]
    pub fn area(&self) -> f64 {
        let mut area = 1.0;
        for axis in 0..3 {
            if axis == self.normal_axis {
                continue;
            }
            let span = (self.bounds_max[axis] - self.bounds_min[axis]).max(0.0);
            area *= span;
        }
        area
    }

    /// Returns the length of the patch in the x-y plane \[m\], its area per unit thickness.
    #[inline]
    pub fn area_per_unit_thickness(&self) -> f64 {
        match self.normal_axis {
            0 => (self.bounds_max[1] - self.bounds_min[1]).max(0.0),
            1 => (self.bounds_max[0] - self.bounds_min[0]).max(0.0),
            _ => 0.0,
        }
    }
}

/// Output of the discrete plane-crossing LPS Griffith fracture-energy check.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GriffithEnergyReport {
    /// Material critical stretch `s₀` used in the check.
    pub critical_stretch: f64,
    /// Material bulk modulus `K` \[Pa\].
    pub bulk_modulus: f64,
    /// Material Poisson's ratio `ν`.
    pub poisson_ratio: f64,
    /// Peridynamic horizon `δ` \[m\].
    pub horizon: f64,
    /// Area of the planar sampling patch \[m²\].
    pub patch_area: f64,
    /// Rank-local sum of crossing-bond fracture energies \[J\].
    pub local_energy: f64,
    /// Global (MPI-reduced) sum of crossing-bond fracture energies \[J\].
    pub total_energy: f64,
    /// Number of intact crossing bonds counted on this rank.
    pub crossing_bonds: u64,
    /// Discrete measured fracture energy `G₀_measured = total_energy / patch_area` [J/m²].
    pub g0_measured: f64,
    /// Continuum analytic fracture energy `G₀_analytic = lps_fracture_energy(...)` [J/m²].
    pub g0_analytic: f64,
    /// Relative error `|G₀_measured - G₀_analytic| / G₀_analytic` (`0.0` if `G₀_analytic <= 0`).
    pub rel_err: f64,
}

/// Evaluates the rank-local discrete plane-crossing LPS fracture energy on
/// `patch` for material `material_index`, with no MPI reduction.
///
/// Uses an allocation-free SoA scan over `0..nlocal` and `bond_store.bonds[i]`
/// with direct-address [`TagIndex`] lookups and no `f64` atomics.
#[allow(clippy::too_many_arguments)]
pub fn griffith_energy_local(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    patch: &GriffithPatch,
    map: &TagIndex,
    material_index: usize,
) -> GriffithEnergyReport {
    let Some(mat) = table.materials.get(material_index) else {
        return GriffithEnergyReport::default();
    };
    let delta = table.horizon;
    let s0 = mat.critical_stretch;
    let k_mod = mat.bulk_modulus;
    let nu = mat.poisson_ratio;
    let lps = table.lps_constants(material_index, state_cfg.dim);
    let planar = state_cfg.dim == 2;
    let area = if planar {
        patch.area_per_unit_thickness()
    } else {
        patch.area()
    };
    let a = patch.normal_axis;
    let plane = patch.plane_coord;
    let in_plane = match a {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };

    let nlocal = atoms.nlocal() as usize;
    let n = nlocal
        .min(pd.ref_pos.len())
        .min(pd.volume.len())
        .min(st.weighted_volume.len())
        .min(bond_store.bonds.len());

    let energy_factor = if planar {
        lps.dim * lps.volumetric
    } else {
        9.0 * k_mod
    };
    let mut energy = 0.0f64;
    let mut crossing_bonds = 0u64;
    if s0.is_finite() && area > 0.0 {
        for i in 0..n {
            let xi = pd.ref_pos[i];
            if xi[a] >= plane {
                continue;
            }
            if xi[in_plane.0] < patch.bounds_min[in_plane.0]
                || xi[in_plane.0] > patch.bounds_max[in_plane.0]
                || xi[in_plane.1] < patch.bounds_min[in_plane.1]
                || xi[in_plane.1] > patch.bounds_max[in_plane.1]
            {
                continue;
            }
            let m_i = st.weighted_volume[i];
            if m_i <= 0.0 {
                continue;
            }
            let vi = pd.volume[i];
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                    continue;
                }
                let Some(j) = map.get(bond.partner_tag) else {
                    continue;
                };
                let xj = pd.ref_pos[j];
                if xj[a] <= plane {
                    continue;
                }
                let m_j = st.weighted_volume[j];
                if m_j <= 0.0 {
                    continue;
                }
                let vj = pd.volume[j];
                let frac = state_cfg
                    .partial_volume
                    .fraction_for_volume(bond.r0, delta, vj, state_cfg.dim);
                if frac <= 0.0 {
                    continue;
                }
                let w = state_cfg.influence.omega(bond.r0, delta);
                let g_dil = match state_cfg.surface_correction {
                    SurfaceCorrection::Directional => {
                        let dxi = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                        0.5 * (directional_bond_weight(st.surface_directional[i], dxi, bond.r0)
                            + directional_bond_weight(st.surface_directional[j], dxi, bond.r0))
                    }
                    SurfaceCorrection::None | SurfaceCorrection::Energy => {
                        0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j])
                    }
                };
                let pair_k = 0.5 * (energy_factor / m_i + energy_factor / m_j) * g_dil;
                energy += pair_k * w * bond.r0 * bond.r0 * s0 * s0 * vi * frac * vj;
                crossing_bonds += 1;
            }
        }
    }

    let g0_measured = if area > 0.0 { energy / area } else { 0.0 };
    let g0_analytic = if s0.is_finite() && planar {
        lps_fracture_energy_planar(s0, lps.volumetric / lps.dim, delta, state_cfg.influence)
    } else if s0.is_finite() {
        lps_fracture_energy(s0, k_mod, delta, state_cfg.influence)
    } else {
        0.0
    };
    let rel_err = if g0_analytic > 0.0 {
        (g0_measured - g0_analytic).abs() / g0_analytic
    } else {
        0.0
    };

    GriffithEnergyReport {
        critical_stretch: s0,
        bulk_modulus: k_mod,
        poisson_ratio: nu,
        horizon: delta,
        patch_area: area,
        local_energy: energy,
        total_energy: energy,
        crossing_bonds,
        g0_measured,
        g0_analytic,
        rel_err,
    }
}

/// Evaluates the discrete plane-crossing LPS fracture energy on `patch` for
/// material `material_index` and reduces the crossing-bond energy across all
/// MPI ranks via `comm.all_reduce_sum_f64`.
#[allow(clippy::too_many_arguments)]
pub fn griffith_energy_check_material(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    patch: &GriffithPatch,
    map: &TagIndex,
    material_index: usize,
    comm: &CommResource,
) -> GriffithEnergyReport {
    let mut report = griffith_energy_local(
        atoms,
        pd,
        st,
        bond_store,
        table,
        state_cfg,
        patch,
        map,
        material_index,
    );
    let total_energy = comm.all_reduce_sum_f64(report.local_energy);
    let g0_measured = if report.patch_area > 0.0 {
        total_energy / report.patch_area
    } else {
        0.0
    };
    let rel_err = if report.g0_analytic > 0.0 {
        (g0_measured - report.g0_analytic).abs() / report.g0_analytic
    } else {
        0.0
    };
    report.total_energy = total_energy;
    report.g0_measured = g0_measured;
    report.rel_err = rel_err;
    report
}

/// Evaluates the discrete plane-crossing LPS fracture energy on `patch` for
/// material `0` and reduces across MPI ranks via `comm`.
#[allow(clippy::too_many_arguments)]
pub fn griffith_energy_check(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    patch: &GriffithPatch,
    map: &TagIndex,
    comm: &CommResource,
) -> GriffithEnergyReport {
    griffith_energy_check_material(
        atoms, pd, st, bond_store, table, state_cfg, patch, map, 0, comm,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use soil_peri_atom::PeriMaterial;
    use soil_core::BondEntry;

    use crate::{
        DamageWeightedVolume, InfluenceFn, PartialVolumeScheme, WeightedVolumeMode, BOND_BROKEN,
    };

    fn make_material_table(
        horizon: f64,
        youngs_mod: f64,
        poisson_ratio: f64,
        s0: f64,
    ) -> PeriMaterialTable {
        let bulk_modulus = youngs_mod / (3.0 * (1.0 - 2.0 * poisson_ratio));
        let shear_modulus = youngs_mod / (2.0 * (1.0 + poisson_ratio));
        PeriMaterialTable {
            horizon,
            materials: vec![PeriMaterial {
                name: "test".to_string(),
                youngs_mod,
                poisson_ratio,
                bulk_modulus,
                shear_modulus,
                density: 2440.0,
                micromodulus: 0.0,
                critical_stretch: s0,
            }],
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        }
    }

    fn make_two_point_crossing_fixture(
        s0: f64,
        broken: bool,
        ghost_partner: bool,
    ) -> (Atom, PeriAtom, PeriStateAtom, BondStore, PeriMaterialTable, TagIndex) {
        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        let mut st = PeriStateAtom::new();
        let mut bonds = BondStore::new();

        let coords = [[0.5, 0.25, 0.5], [0.5, 0.75, 0.5]];
        let vol = 0.001f64.powi(3);
        let r0 = 0.5;
        let m = 2.0;

        for (idx, &p) in coords.iter().enumerate() {
            // SAFETY: standalone test fixture; layout set immediately below.
            unsafe { atoms.push_test_atom((idx + 1) as u32, p, 1.0, 1.0) };
            atoms.origin_index[idx] = -1;
            atoms.is_ghost[idx] = ghost_partner && idx == 1;
            atoms.atom_type[idx] = 0;
            pd.ref_pos.push(p);
            pd.volume.push(vol);
            pd.n0.push(1.0);
            pd.damage.push(0.0);
            st.theta.push(0.0);
            st.weighted_volume.push(m);
            st.ref_weighted_volume.push(m);
            st.intact_weighted_volume.push(m);
            st.surface_dilatation.push(1.0);
            st.surface_deviatoric.push(1.0);
            st.surface_directional.push([1.0; 3]);
            st.thermal_stretch.push(0.0);
            bonds.bonds.push(vec![BondEntry {
                partner_tag: if idx == 0 { 2 } else { 1 },
                bond_type: if broken { BOND_BROKEN } else { BOND_INTACT },
                r0,
            }]);
        }
        let (nlocal, nghost) = if ghost_partner { (1, 1) } else { (2, 0) };
        // SAFETY: nlocal + nghost == 2 == pushed rows.
        unsafe { atoms.set_layout_unchecked(nlocal, nghost, 2) };
        let map = TagIndex::build(&atoms);
        let table = make_material_table(1.0, 72.0e9, 0.22, s0);
        (atoms, pd, st, bonds, table, map)
    }

    #[test]
    fn griffith_patch_area_and_single_bond_exact_formula() {
        let s0 = 7.5e-4;
        let (atoms, pd, st, bonds, table, map) =
            make_two_point_crossing_fixture(s0, false, false);
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            min_weighted_volume_ratio: 0.05,
        };
        let patch = GriffithPatch::y_plane(0.5, 0.0, 1.0, 0.0, 1.0);
        assert!((patch.area() - 1.0).abs() < 1e-15);

        let report =
            griffith_energy_local(&atoms, &pd, &st, &bonds, &table, &cfg, &patch, &map, 0);
        let k = table.materials[0].bulk_modulus;
        let m = 2.0;
        let r0 = 0.5;
        let v = 0.001f64.powi(3);
        let w = 1.0 / r0;
        let expected_energy = (9.0 * k / m) * w * r0 * r0 * s0 * s0 * v * v;
        assert_eq!(report.crossing_bonds, 1);
        assert!((report.local_energy - expected_energy).abs() <= 1e-24 * expected_energy);
        assert!((report.g0_measured - expected_energy).abs() <= 1e-24 * expected_energy);
        assert!(
            (report.g0_analytic - lps_fracture_energy(s0, k, 1.0, InfluenceFn::InverseLength))
                .abs()
                < 1e-12
        );
    }

    /// A square lattice cut by a line recovers the 2-D fracture energy per unit thickness.
    #[test]
    fn planar_lattice_recovers_the_planar_fracture_energy() {
        let (dx, m_ratio, s0) = (1.0e-3, 6.01, 7.5e-4);
        let delta = m_ratio * dx;
        let n = 30usize;
        for plane in [soil_peri_atom::PlaneCondition::Strain, soil_peri_atom::PlaneCondition::Stress] {
            for influence in [
                InfluenceFn::InverseLength,
                InfluenceFn::Constant,
                InfluenceFn::LinearDecay,
            ] {
                let cfg = StateConfig { influence, dim: 2, ..StateConfig::default() };
                let mut table = make_material_table(delta, 72.0e9, 0.22, s0);
                table.planar = Some(plane);
                let mut atoms = Atom::new();
                let mut pd = PeriAtom::new();
                let mut st = PeriStateAtom::new();
                let mut bonds = BondStore::new();
                let vol = dx * dx;
                let m = influence.analytic_weighted_volume_for_dim(delta, 2);
                let at = |i: usize| [(i % n) as f64 * dx, (i / n) as f64 * dx, 0.0];
                for i in 0..n * n {
                    let p = at(i);
                    // SAFETY: standalone test fixture; layout set immediately below.
                    unsafe { atoms.push_test_atom((i + 1) as u32, p, delta, 1.0) };
                    atoms.origin_index[i] = -1;
                    atoms.is_ghost[i] = false;
                    atoms.atom_type[i] = 0;
                    pd.ref_pos.push(p);
                    pd.volume.push(vol);
                    st.weighted_volume.push(m);
                    st.surface_dilatation.push(1.0);
                    let family = (0..n * n).filter(|&j| j != i).filter_map(|j| {
                        let q = at(j);
                        let r0 = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
                        (r0 < delta + 0.5 * dx).then_some(BondEntry {
                            partner_tag: (j + 1) as u32,
                            bond_type: BOND_INTACT,
                            r0,
                        })
                    });
                    bonds.bonds.push(family.collect());
                }
                // SAFETY: nlocal == n * n == pushed rows, nghost == 0.
                unsafe { atoms.set_layout_unchecked((n * n) as u32, 0, (n * n) as u64) };
                let map = TagIndex::build(&atoms);
                let patch = GriffithPatch::y_plane(14.5 * dx, 9.5 * dx, 19.5 * dx, 0.0, dx);
                let report =
                    griffith_energy_local(&atoms, &pd, &st, &bonds, &table, &cfg, &patch, &map, 0);
                assert!((report.patch_area - 10.0 * dx).abs() < 1.0e-15);
                assert!(report.rel_err < 0.05, "{plane:?} {influence:?}: {report:?}");
            }
        }
    }

    #[test]
    fn griffith_ignores_broken_bonds_and_handles_ghost_partners() {
        let s0 = 7.5e-4;
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            min_weighted_volume_ratio: 0.05,
        };
        let patch = GriffithPatch::y_plane(0.5, 0.0, 1.0, 0.0, 1.0);

        let (atoms_b, pd_b, st_b, bonds_b, table_b, map_b) =
            make_two_point_crossing_fixture(s0, true, false);
        let rep_broken = griffith_energy_local(
            &atoms_b, &pd_b, &st_b, &bonds_b, &table_b, &cfg, &patch, &map_b, 0,
        );
        assert_eq!(rep_broken.crossing_bonds, 0);
        assert_eq!(rep_broken.local_energy, 0.0);

        let (atoms_g, pd_g, st_g, bonds_g, table_g, map_g) =
            make_two_point_crossing_fixture(s0, false, true);
        let rep_ghost = griffith_energy_local(
            &atoms_g, &pd_g, &st_g, &bonds_g, &table_g, &cfg, &patch, &map_g, 0,
        );
        let (atoms_l, pd_l, st_l, bonds_l, table_l, map_l) =
            make_two_point_crossing_fixture(s0, false, false);
        let rep_local = griffith_energy_local(
            &atoms_l, &pd_l, &st_l, &bonds_l, &table_l, &cfg, &patch, &map_l, 0,
        );
        assert_eq!(rep_ghost.crossing_bonds, 1);
        assert!((rep_ghost.local_energy - rep_local.local_energy).abs() < 1e-30);
    }

    #[test]
    fn griffith_discrete_matches_continuum_integral_for_all_influence_functions() {
        // 3-D interior lattice around y = 0 with horizon delta = 3 * dx.
        let dx = 1.0e-3;
        let m_ratio = 3usize;
        let delta = m_ratio as f64 * dx;
        let vol = dx * dx * dx;
        let nx = 9usize; // x centers at (0.5..8.5)*dx
        let ny = 10usize; // y centers at (0.5..9.5)*dx -> y_mid = 5.0*dx lies between iy=4 and iy=5
        let nz = 9usize; // z centers at (0.5..8.5)*dx
        let y_mid = 5.0 * dx;

        let mut coords = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    coords.push([
                        (ix as f64 + 0.5) * dx,
                        (iy as f64 + 0.5) * dx,
                        (iz as f64 + 0.5) * dx,
                    ]);
                }
            }
        }
        let n = coords.len();

        let youngs = 72.0e9;
        let nu = 0.30; // non-quarter Poisson's ratio
        let k_mod = youngs / (3.0 * (1.0 - 2.0 * nu));
        let g0_target = 135.0;

        for influence in [
            InfluenceFn::InverseLength,
            InfluenceFn::Constant,
            InfluenceFn::LinearDecay,
        ] {
            let s0 = crate::lps_critical_stretch(g0_target, k_mod, delta, influence);
            let cfg = StateConfig {
                influence,
                partial_volume: PartialVolumeScheme::Linear,
                weighted_volume: WeightedVolumeMode::Discrete,
                surface_correction: SurfaceCorrection::None,
                dim: 3,
                damage_weighted_volume: DamageWeightedVolume::Reference,
                min_weighted_volume_ratio: 0.05,
            };
            let mut atoms = Atom::new();
            let mut pd = PeriAtom::new();
            let mut st = PeriStateAtom::new();
            let mut bonds = BondStore::new();

            for (i, &p) in coords.iter().enumerate() {
                // SAFETY: standalone test fixture; layout installed below.
                unsafe { atoms.push_test_atom((i + 1) as u32, p, 1.0, 1.0) };
                atoms.origin_index[i] = -1;
                atoms.is_ghost[i] = false;
                atoms.atom_type[i] = 0;
                pd.ref_pos.push(p);
                pd.volume.push(vol);
                pd.n0.push(0.0);
                pd.damage.push(0.0);
                st.theta.push(0.0);
                st.weighted_volume.push(0.0);
                st.ref_weighted_volume.push(0.0);
                st.intact_weighted_volume.push(0.0);
                st.surface_dilatation.push(1.0);
                st.surface_deviatoric.push(1.0);
                st.surface_directional.push([1.0; 3]);
                st.thermal_stretch.push(0.0);
                bonds.bonds.push(Vec::new());
            }
            // SAFETY: nlocal == n, nghost == 0.
            unsafe { atoms.set_layout_unchecked(n as u32, 0, n as u64) };

            let cutoff = delta + 0.5 * dx;
            let mut m_bulk = 0.0f64;
            for i in 0..n {
                let mut m_i = 0.0;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let d = [
                        coords[j][0] - coords[i][0],
                        coords[j][1] - coords[i][1],
                        coords[j][2] - coords[i][2],
                    ];
                    let r0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if r0 <= cutoff {
                        let frac = cfg.partial_volume.fraction(r0, delta, dx);
                        if frac > 0.0 {
                            bonds.bonds[i].push(BondEntry {
                                partner_tag: (j + 1) as u32,
                                bond_type: BOND_INTACT,
                                r0,
                            });
                            m_i += influence.omega(r0, delta) * r0 * r0 * frac * vol;
                        }
                    }
                }
                m_bulk = m_bulk.max(m_i);
                pd.n0[i] = bonds.bonds[i].len() as f64;
            }
            // Assign uniform interior discrete weighted volume m_bulk so partners
            // near the finite test-box faces do not inject surface-truncation bias.
            for i in 0..n {
                st.weighted_volume[i] = m_bulk;
                st.ref_weighted_volume[i] = m_bulk;
                st.intact_weighted_volume[i] = m_bulk;
            }

            let map = TagIndex::build(&atoms);
            let table = make_material_table(delta, youngs, nu, s0);
            // Interior 3x3 patch in x and z, >= delta away from lateral faces.
            let patch = GriffithPatch::y_plane(y_mid, 3.0 * dx, 6.0 * dx, 3.0 * dx, 6.0 * dx);
            let report =
                griffith_energy_local(&atoms, &pd, &st, &bonds, &table, &cfg, &patch, &map, 0);

            assert!(
                (report.g0_analytic - g0_target).abs() / g0_target < 1e-12,
                "{influence:?}: analytic round-trip failed"
            );
            // At m = 3, one-point cubic-lattice quadrature is within ~1% for
            // InverseLength/Constant and ~6.2% for LinearDecay (concentrated near r = 0).
            assert!(
                report.rel_err < 0.08,
                "{influence:?}: discrete G0={:.4} vs analytic {:.4} (rel_err={:.4})",
                report.g0_measured,
                report.g0_analytic,
                report.rel_err
            );
        }
    }
}
