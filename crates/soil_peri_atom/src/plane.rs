//! Elastic constants of 2-D peridynamic solids in plane strain and plane stress.
//!
//! Every tier shares one form of the linear peridynamic solid, with `d` the
//! dimension of the family (Silling et al., J. Elasticity 88 (2007) 151;
//! Le, Chan & Schwartz, Int. J. Numer. Meth. Engng 98 (2014) 547):
//!
//! ```text
//! theta = (d/m) sum_j omega r e w_j V_j
//! t     = omega [ d K_d (theta/m) r + (c_d mu/m) (e - theta r/d) ]
//! ```
//!
//! | family | `d` | `K_d` | `c_d` |
//! |---|---|---|---|
//! | 3-D | 3 | `K` | 15 |
//! | plane strain | 2 | `K + mu/3` | 8 |
//! | plane stress | 2 | `9 K mu / (3K + 4 mu)` | 8 |
//!
//! The bond-based constants follow at the one Poisson's ratio where the
//! dilatation drops out: `nu = 1/4` in 3-D and plane strain, `nu = 1/3` in
//! plane stress.
//!
//! There is no 1-D formulation: [`declare_mechanics`] and [`LpsConstants::new`] refuse it.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, CommResource};

use crate::{PeriAtom, PeriMaterialTable, PondConfig, ResumedFamilies, BOND_BASED_POISSON};

/// Out-of-plane condition of a 2-D solid.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum PlaneCondition {
    /// No out-of-plane strain: a slab of a 3-D solid.
    #[default]
    Strain,
    /// No out-of-plane stress: a thin sheet.
    Stress,
}

impl PlaneCondition {
    /// Value stored in [`PeriAtom::plane`].
    #[inline]
    pub fn code(self) -> f64 {
        match self {
            PlaneCondition::Strain => 1.0,
            PlaneCondition::Stress => 2.0,
        }
    }

    /// In-plane bulk modulus `K_2`, the ratio of equibiaxial stress to `2 eps`.
    #[inline]
    pub fn bulk_modulus(self, bulk: f64, shear: f64) -> f64 {
        match self {
            PlaneCondition::Strain => bulk + shear / 3.0,
            PlaneCondition::Stress => 9.0 * bulk * shear / (3.0 * bulk + 4.0 * shear),
        }
    }

    /// Bond-based in-plane bulk modulus `K_2` of a material with Young's modulus `youngs`.
    #[inline]
    pub fn bond_bulk_modulus(self, youngs: f64) -> f64 {
        match self {
            PlaneCondition::Strain => 0.8 * youngs,
            PlaneCondition::Stress => 0.75 * youngs,
        }
    }

    /// Bond micromodulus `12 K_2 / (pi delta^3)` [N/m^6] for unit thickness.
    #[inline]
    pub fn micromodulus(self, youngs: f64, delta: f64) -> f64 {
        12.0 * self.bond_bulk_modulus(youngs) / (std::f64::consts::PI * delta.powi(3))
    }

    /// Bond-based critical stretch `sqrt(pi G0 / (3 K_2 delta))`.
    #[inline]
    pub fn critical_stretch(self, fracture_energy: f64, youngs: f64, delta: f64) -> f64 {
        let denom = 3.0 * self.bond_bulk_modulus(youngs) * delta;
        (std::f64::consts::PI * fracture_energy / denom).sqrt()
    }
}

/// Coefficients of the linear peridynamic solid force state of one material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LpsConstants {
    /// Family dimension `d` in `theta` and in the deviatoric extension.
    pub dim: f64,
    /// `d K_d` \[Pa\].
    pub volumetric: f64,
    /// `c_d mu` \[Pa\].
    pub deviatoric: f64,
    /// In-plane stress-free strain per unit isotropic inelastic strain.
    pub inelastic: f64,
}

impl LpsConstants {
    /// Constants for a family of dimension `dim`, under `plane` when `dim` is 2; panics if `dim` is 1.
    #[inline]
    pub fn new(bulk: f64, shear: f64, dim: usize, plane: PlaneCondition) -> Self {
        assert!(dim != 1, "a 1-D family has no elastic constants; use dim = 2 or 3");
        if dim != 2 {
            return LpsConstants {
                dim: 3.0,
                volumetric: 3.0 * bulk,
                deviatoric: 15.0 * shear,
                inelastic: 1.0,
            };
        }
        let planar_bulk = plane.bulk_modulus(bulk, shear);
        LpsConstants {
            dim: 2.0,
            volumetric: 2.0 * planar_bulk,
            deviatoric: 8.0 * shear,
            inelastic: match plane {
                PlaneCondition::Strain => 1.5 * bulk / planar_bulk,
                PlaneCondition::Stress => 1.0,
            },
        }
    }

    /// Scalar force state per unit influence at extension `e` of a bond of length `r0`.
    #[inline]
    pub fn force_state(&self, theta: f64, m: f64, e: f64, r0: f64, g_dil: f64, g_dev: f64) -> f64 {
        self.volumetric * g_dil * (theta / m) * r0
            + self.deviatoric * g_dev / m * (e - theta * r0 / self.dim)
    }
}

/// Factor `d` in the dilatation of a family of dimension `dim`.
#[inline]
pub fn dilatation_factor(dim: usize) -> f64 {
    if dim == 2 {
        2.0
    } else {
        3.0
    }
}

/// Dimension shared by the mechanical tiers of one app.
struct ElasticDimension {
    tier: &'static str,
    dim: usize,
}

/// [`declare_dimension`] for a tier that computes forces; also panics if the family or a lattice block is 1-D.
pub fn declare_mechanics(app: &mut App, tier: &'static str, dim: usize) {
    let lattice_is_line = app
        .get_resource_ref::<PondConfig>()
        .is_some_and(|cfg| cfg.lattice.iter().flatten().any(|lattice| lattice.dim == 1));
    assert!(
        dim != 1 && !lattice_is_line,
        "[{tier}] has no 1-D mechanics: its elastic constants exist for dim = 2 and 3 only. \
         dim = 1 is for heat conduction and pressure diffusion without mechanical forces"
    );
    declare_dimension(app, tier, dim);
}

/// Sets the 2-D bond constants for a tier of dimension `dim`; panics if a lattice block, another tier or `plane` disagrees.
pub fn declare_dimension(app: &mut App, tier: &'static str, dim: usize) {
    if let Some(other) = app.get_resource_ref::<ElasticDimension>() {
        assert!(
            other.dim == dim || (other.dim != 2 && dim != 2),
            "[{tier}] dim = {dim} disagrees with [{}] dim = {}; a 2-D run needs dim = 2 in both",
            other.tier,
            other.dim
        );
    }
    app.add_resource(ElasticDimension { tier, dim });
    let Some(cfg) = app.get_resource_ref::<PondConfig>().map(|c| c.clone()) else {
        return;
    };
    for lattice in cfg.lattice.iter().flatten() {
        let lattice_dim = usize::from(lattice.dim);
        assert!(
            lattice_dim == dim || (lattice_dim != 2 && dim != 2),
            "[[dev_soil_peri.lattice]] dim = {lattice_dim} disagrees with [{tier}] dim = {dim}; a 2-D run needs dim = 2 in both"
        );
    }
    if dim != 2 {
        assert!(
            cfg.plane != Some(PlaneCondition::Stress),
            "[dev_soil_peri] plane = \"stress\" needs a 2-D run, but [{tier}] dim = {dim}"
        );
        return;
    }
    let table = app.get_resource_ref::<PeriMaterialTable>().map(|t| t.clone());
    if let Some(mut table) = table {
        table.set_planar(&cfg);
        app.add_resource(table);
    }
}

/// Update system (first step only): records the plane condition of a new run, and panics on a checkpoint of another one.
pub fn check_checkpoint_plane(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    comm: Res<CommResource>,
    mut resumed: ResMut<ResumedFamilies>,
    mut checked: Local<bool>,
) {
    if std::mem::replace(&mut *checked, true) {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let mut pd = registry.expect_mut::<PeriAtom>("check_checkpoint_plane");
    let any = |hit: bool| comm.all_reduce_sum_f64(f64::from(u8::from(hit))) > 0.0;
    let has_family = any(pd.n0[..nlocal].iter().any(|&n| n > 0.0));
    resumed.0 = has_family;
    let recorded = [PlaneCondition::Strain, PlaneCondition::Stress]
        .into_iter()
        .find(|plane| any(pd.plane[..nlocal].contains(&plane.code())));
    let name = |plane: Option<PlaneCondition>| match plane {
        Some(PlaneCondition::Strain) => "plane = \"strain\"",
        Some(PlaneCondition::Stress) => "plane = \"stress\"",
        None => "no plane condition, as in 3-D runs and in 2-D runs of revisions that used 3-D elastic constants",
    };
    assert!(
        !has_family || recorded == table.planar,
        "cannot resume this checkpoint: it records {}, but this run has {}. Resume with the \
         dev_soil_peri revision and settings that wrote it, or restart from step 0",
        name(recorded),
        table.planar.map_or("no 2-D mechanics", |plane| name(Some(plane))),
    );
    let code = table.planar.map_or(0.0, PlaneCondition::code);
    pd.plane[..nlocal].fill(code);
}

impl PeriMaterialTable {
    /// Replaces the bond constants of every configured material by their 2-D values.
    pub fn set_planar(&mut self, cfg: &PondConfig) {
        let plane = cfg.plane.unwrap_or_default();
        self.planar = Some(plane);
        for def in cfg.materials.iter().flatten() {
            let Some(index) = self.index_of(&def.name) else {
                continue;
            };
            let material = &mut self.materials[index];
            material.micromodulus = plane.micromodulus(def.youngs_mod, self.horizon);
            if let (None, Some(g0)) = (def.critical_stretch, def.fracture_energy) {
                material.critical_stretch =
                    plane.critical_stretch(g0, def.youngs_mod, self.horizon);
            }
        }
    }

    /// State-based constants of material `index` for a family of dimension `dim`.
    #[inline]
    pub fn lps_constants(&self, index: usize, dim: usize) -> LpsConstants {
        let material = &self.materials[index];
        LpsConstants::new(
            material.bulk_modulus,
            material.shear_modulus,
            dim,
            self.planar.unwrap_or_default(),
        )
    }

    /// In-plane stress-free strain per unit isotropic inelastic strain in the bond-based model.
    #[inline]
    pub fn bond_inelastic_factor(&self) -> f64 {
        match self.planar {
            Some(PlaneCondition::Strain) => 1.0 + BOND_BASED_POISSON,
            _ => 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1.0e-12 * b.abs(), "{a} vs {b}");
    }

    #[test]
    fn plane_moduli_match_classical_elasticity() {
        let e = 7.0e10;
        for nu in [-0.3, 0.0, 0.25, 1.0 / 3.0, 0.45] {
            let (k, mu) = (e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)));
            let strain = LpsConstants::new(k, mu, 2, PlaneCondition::Strain);
            close(strain.volumetric, e / ((1.0 + nu) * (1.0 - 2.0 * nu)));
            close(strain.inelastic, 1.0 + nu);
            let stress = LpsConstants::new(k, mu, 2, PlaneCondition::Stress);
            close(stress.volumetric, e / (1.0 - nu));
        }
    }

    #[test]
    fn bond_constants_match_the_published_planar_values() {
        let (e, delta, g0) = (7.2e10, 3.0e-3, 135.0);
        let pi = std::f64::consts::PI;
        let strain = PlaneCondition::Strain;
        close(strain.micromodulus(e, delta), 48.0 * e / (5.0 * pi * delta.powi(3)));
        close(strain.critical_stretch(g0, e, delta), (5.0 * pi * g0 / (12.0 * e * delta)).sqrt());
        let stress = PlaneCondition::Stress;
        close(stress.micromodulus(e, delta), 9.0 * e / (pi * delta.powi(3)));
        close(stress.critical_stretch(g0, e, delta), (4.0 * pi * g0 / (9.0 * e * delta)).sqrt());
    }

    #[test]
    fn dilatation_drops_out_at_the_bond_based_poisson_ratio() {
        for (plane, nu) in [(PlaneCondition::Strain, 0.25), (PlaneCondition::Stress, 1.0 / 3.0)] {
            let (k, mu) = (1.0 / (3.0 * (1.0 - 2.0 * nu)), 1.0 / (2.0 * (1.0 + nu)));
            let c = LpsConstants::new(k, mu, 2, plane);
            close(c.volumetric, c.deviatoric / c.dim);
            close(plane.bond_bulk_modulus(1.0), plane.bulk_modulus(k, mu));
        }
    }
}
