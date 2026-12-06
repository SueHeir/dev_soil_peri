//! GRASS/SOIL plugin wiring [`DirectionalLaw`] micromodulus laws into the
//! bond-based peridynamics force path via a per-material direction field in
//! TOML configuration.
//!
//! # Configuration
//!
//! ```toml
//! [peri_aniso]
//!
//! [[peri_aniso.materials]]
//! material = "lamina"
//! direction = [1.0, 0.0, 0.0]   # normalised to unit length; must be non-zero
//! law = "smooth"                 # "isotropic" | "fiber_matrix" | "smooth"
//! c_par = 4.0e19
//! c_perp = 1.0e19
//! ```
//!
//! Any material declared in `[[dev_soil_peri.materials]]` that does not appear
//! in `[[peri_aniso.materials]]` automatically uses
//! [`DirectionalLaw::Isotropic`] with that material's scalar bond-based
//! micromodulus `c = 18 K_bb / (pi delta^4)`.
//!
//! # Scope and MPI note
//!
//! Reference bond vectors `xi = ref_pos[j] - ref_pos[i]` are read from
//! [`PeriAtom::ref_pos`]. Because `PeriAtom::ref_pos` is not marked
//! `#[forward]` in `peri_atom`, the anisotropic force path is currently
//! validated for single-process runs (`--no-default-features`).

use std::collections::{HashMap, HashSet};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;

use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_bond::{build_families, BOND_BROKEN, BOND_INTACT};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, Config, Domain, ParticleSimScheduleSet, ScheduleSetupSet,
};

use crate::micromodulus::{normalise, DirectionalLaw};

// ── Config structs ───────────────────────────────────────────────────────────

/// The `[peri_aniso]` configuration section: per-material directional
/// micromodulus definitions.
#[derive(Deserialize, Clone, Debug, Default)]
pub struct AnisoConfig {
    /// Per-material anisotropic definitions (`[[peri_aniso.materials]]`).
    #[serde(default)]
    pub materials: Vec<AnisoMaterialDef>,
}

/// A single `[[peri_aniso.materials]]` configuration entry.
#[derive(Deserialize, Clone, Debug)]
pub struct AnisoMaterialDef {
    /// Material name matching a `[[dev_soil_peri.materials]]` entry.
    pub material: String,
    /// Principal material direction vector `d` (normalised to unit length).
    pub direction: [f64; 3],
    /// Direction-dependent micromodulus law.
    #[serde(flatten)]
    pub law: DirectionalLawConfig,
}

/// Serde-friendly specification of a [`DirectionalLaw`].
#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "law", rename_all = "snake_case")]
pub enum DirectionalLawConfig {
    /// Constant isotropic micromodulus. If `c` is omitted, defaults to the
    /// material's scalar bond-based micromodulus `18 K_bb / (pi delta^4)`.
    Isotropic {
        /// Optional override for the constant micromodulus `c` [N/m^6].
        c: Option<f64>,
    },
    /// Discrete fiber/matrix bond-family micromodulus.
    FiberMatrix {
        /// Additional micromodulus for bonds with `|cos(theta)| >= cos_tol`.
        c_fiber: f64,
        /// Baseline micromodulus applied to all bonds.
        c_matrix: f64,
        /// Alignment cosine threshold in `[0, 1]`.
        cos_tol: f64,
    },
    /// Smooth transversely isotropic micromodulus:
    /// `c(xi, d) = c_par * cos^2(theta) + c_perp * sin^2(theta)`.
    Smooth {
        /// Micromodulus for bonds parallel to `d`.
        c_par: f64,
        /// Micromodulus for bonds perpendicular to `d`.
        c_perp: f64,
    },
}

// ── Resolved material table ──────────────────────────────────────────────────

/// Resolved directional micromodulus parameters for one material type.
#[derive(Clone, Copy, Debug)]
pub struct AnisoMaterial {
    /// Unit principal material direction `d_hat`.
    pub direction: [f64; 3],
    /// Direction-dependent micromodulus law.
    pub law: DirectionalLaw,
}

impl AnisoMaterial {
    /// Evaluates the directional micromodulus `c(xi, d_hat)` for reference bond
    /// vector `xi`.
    #[inline]
    pub fn micromodulus(&self, xi: [f64; 3]) -> f64 {
        self.law.micromodulus(xi, self.direction)
    }
}

/// Per-material directional micromodulus table indexed by atom type (matching
/// [`PeriMaterialTable::materials`]).
#[derive(Clone, Debug, Default)]
pub struct AnisoMaterialTable {
    /// Resolved anisotropic material entries, indexed by `atom_type`.
    pub materials: Vec<AnisoMaterial>,
}

impl AnisoMaterialTable {
    /// Builds the resolved anisotropic material table from [`AnisoConfig`] and
    /// [`PeriMaterialTable`].
    ///
    /// Materials not listed in `cfg.materials` default to
    /// [`DirectionalLaw::Isotropic`] using `PeriMaterial::micromodulus`.
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - an entry references a material name absent from `table`;
    /// - a material name appears more than once in `cfg.materials`;
    /// - a direction vector is zero or non-finite;
    /// - `cos_tol` for `FiberMatrix` is non-finite or outside `[0, 1]`.
    pub fn from_config(cfg: &AnisoConfig, table: &PeriMaterialTable) -> Self {
        let mut materials: Vec<AnisoMaterial> = table
            .materials
            .iter()
            .map(|mat| AnisoMaterial {
                direction: [1.0, 0.0, 0.0],
                law: DirectionalLaw::Isotropic {
                    c: mat.micromodulus,
                },
            })
            .collect();

        let mut seen = HashSet::with_capacity(cfg.materials.len());
        for def in &cfg.materials {
            assert!(
                seen.insert(def.material.as_str()),
                "peri_aniso.materials: duplicate entry for material '{}'",
                def.material
            );
            let idx = table.index_of(&def.material).unwrap_or_else(|| {
                panic!(
                    "peri_aniso.materials references unknown material '{}'",
                    def.material
                )
            });
            let d_hat = normalise(def.direction).unwrap_or_else(|| {
                panic!(
                    "peri_aniso.materials '{}': direction {:?} must be finite and non-zero",
                    def.material, def.direction
                )
            });
            let law = match def.law {
                DirectionalLawConfig::Isotropic { c } => DirectionalLaw::Isotropic {
                    c: c.unwrap_or(table.materials[idx].micromodulus),
                },
                DirectionalLawConfig::FiberMatrix {
                    c_fiber,
                    c_matrix,
                    cos_tol,
                } => {
                    assert!(
                        cos_tol.is_finite() && (0.0..=1.0).contains(&cos_tol),
                        "peri_aniso.materials '{}': cos_tol must lie in [0, 1], got {cos_tol}",
                        def.material
                    );
                    DirectionalLaw::FiberMatrix {
                        c_fiber,
                        c_matrix,
                        cos_tol,
                    }
                }
                DirectionalLawConfig::Smooth { c_par, c_perp } => {
                    DirectionalLaw::Smooth { c_par, c_perp }
                }
            };
            materials[idx] = AnisoMaterial {
                direction: d_hat,
                law,
            };
        }

        AnisoMaterialTable { materials }
    }

    /// Effective directional micromodulus for a bond with reference vector `xi`
    /// between material types `ti` and `tj` — the arithmetic mean of the two
    /// single-material micromoduli.
    ///
    /// Because every [`DirectionalLaw`] is even in `xi` (`c(xi, d) == c(-xi, d)`),
    /// `micromodulus_ij(ti, tj, xi) == micromodulus_ij(tj, ti, -xi)`.
    #[inline]
    pub fn micromodulus_ij(&self, ti: usize, tj: usize, xi: [f64; 3]) -> f64 {
        let ci = self.materials[ti].micromodulus(xi);
        if ti == tj {
            ci
        } else {
            let cj = self.materials[tj].micromodulus(xi);
            0.5 * (ci + cj)
        }
    }
}

// ── Reference bond vector helper ─────────────────────────────────────────────

/// Computes the minimum-image reference bond vector `xi = ref_pos[j] - ref_pos[i]`.
#[inline]
pub fn reference_bond_vector(
    ref_pos_i: [f64; 3],
    ref_pos_j: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let mut xi = [
        ref_pos_j[0] - ref_pos_i[0],
        ref_pos_j[1] - ref_pos_i[1],
        ref_pos_j[2] - ref_pos_i[2],
    ];
    for axis in 0..3 {
        if pflags[axis] && box_size[axis] > 0.0 {
            xi[axis] -= box_size[axis] * (xi[axis] / box_size[axis]).round();
        }
    }
    xi
}

// ── Pure kernel helpers ──────────────────────────────────────────────────────

/// Evaluates the anisotropic bond-based force on local point `i` without
/// mutating breakage state. Useful for patch tests and probing.
#[allow(clippy::too_many_arguments)]
pub fn aniso_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    let n_bonds = bond_store.bonds[i].len();
    if n_bonds == 0 {
        return f;
    }
    let vi = pd.volume[i];
    let ti = atoms.atom_type[i] as usize;
    let xi_cur = atoms.pos[i];
    let xi_ref_i = pd.ref_pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        let dx = atoms.pos[j][0] as f64 - xi_cur[0] as f64;
        let dy = atoms.pos[j][1] as f64 - xi_cur[1] as f64;
        let dz = atoms.pos[j][2] as f64 - xi_cur[2] as f64;
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
        let vj = pd.volume[j];
        let coeff = c * s * vi * vj / ylen;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Evaluates the bond-based strain-energy density `W_i` at local point `i`:
///
/// `W_i = (1/4) * sum_j c_ij(xi) * s^2 * r0 * V_j`
///
/// where the factor `1/4 = (1/2) * (1/2)` combines the bond micropotential
/// `(1/2) * c * s^2 * r0` with the half-split between the two endpoints.
#[allow(clippy::too_many_arguments)]
pub fn aniso_strain_energy_density_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
) -> f64 {
    let mut w = 0.0f64;
    let ti = atoms.atom_type[i] as usize;
    let xi_cur = atoms.pos[i];
    let xi_ref_i = pd.ref_pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        let dx = atoms.pos[j][0] as f64 - xi_cur[0] as f64;
        let dy = atoms.pos[j][1] as f64 - xi_cur[1] as f64;
        let dz = atoms.pos[j][2] as f64 - xi_cur[2] as f64;
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 || r0 == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
        let vj = pd.volume[j];
        w += 0.25 * c * s * s * r0 * vj;
    }
    w
}

// ── Systems ──────────────────────────────────────────────────────────────────

/// Setup system: populates [`AnisoMaterialTable`] from [`AnisoConfig`] and
/// [`PeriMaterialTable`].
pub fn init_aniso_material_table(
    cfg: Res<AnisoConfig>,
    table: Res<PeriMaterialTable>,
    mut aniso_table: ResMut<AnisoMaterialTable>,
) {
    *aniso_table = AnisoMaterialTable::from_config(&cfg, &table);
}

/// Force system: accumulates the anisotropic bond-based PD force on every local
/// point and updates its damage, breaking bonds that exceed the critical
/// stretch.
pub fn aniso_bond_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    aniso_table: Res<AnisoMaterialTable>,
    domain: Res<Domain>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("aniso_bond_force");
    let mut pd = registry.expect_mut::<PeriAtom>("aniso_bond_force");

    let nlocal = atoms.nlocal() as usize;
    let ntotal = atoms.len();
    if bond_store.bonds.len() < nlocal {
        return;
    }

    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut tag_to_index: HashMap<u32, usize> = HashMap::with_capacity(ntotal);
    for idx in 0..ntotal {
        tag_to_index.insert(atoms.tag[idx], idx);
    }

    for i in 0..nlocal {
        let n_bonds = bond_store.bonds[i].len();
        if n_bonds == 0 {
            continue;
        }
        let vi = pd.volume[i];
        let ti = atoms.atom_type[i] as usize;
        let xi_cur = atoms.pos[i];
        let xi_ref_i = pd.ref_pos[i];

        let mut f = [0.0f64; 3];
        let mut nbroken = 0.0f64;

        for k in 0..n_bonds {
            let bond = &bond_store.bonds[i][k];
            if bond.bond_type == BOND_BROKEN {
                nbroken += 1.0;
                continue;
            }
            let partner_tag = bond.partner_tag;
            let r0 = bond.r0;

            let j = match tag_to_index.get(&partner_tag) {
                Some(&j) => j,
                None => continue,
            };

            let dx = atoms.pos[j][0] as f64 - xi_cur[0] as f64;
            let dy = atoms.pos[j][1] as f64 - xi_cur[1] as f64;
            let dz = atoms.pos[j][2] as f64 - xi_cur[2] as f64;
            let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
            if ylen == 0.0 {
                continue;
            }
            let s = (ylen - r0) / r0;

            let tj = atoms.atom_type[j] as usize;
            if s > table.critical_stretch_ij(ti, tj) {
                bond_store.bonds[i][k].bond_type = BOND_BROKEN;
                nbroken += 1.0;
                continue;
            }

            let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
            let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
            let vj = pd.volume[j];
            let coeff = c * s * vi * vj / ylen;
            f[0] += coeff * dx;
            f[1] += coeff * dy;
            f[2] += coeff * dz;
        }

        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];

        let n0 = pd.n0[i];
        pd.damage[i] = if n0 > 0.0 { nbroken / n0 } else { 0.0 };
    }
}

// ── Plugins ──────────────────────────────────────────────────────────────────

/// Loads `[peri_aniso]`, resolves [`AnisoMaterialTable`], and builds the
/// reference-configuration bond family — without registering the force system.
///
/// Use this when an example or test drives [`aniso_force_on_point`] or
/// [`aniso_strain_energy_density_on_point`] directly across multiple load cases.
pub struct PeriAnisoDataPlugin;

impl Plugin for PeriAnisoDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_aniso_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Direction-dependent bond-based peridynamics
[peri_aniso]"#,
        )
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(soil_core::BondPlugin);
        Config::load::<AnisoConfig>(app, "peri_aniso");
        app.add_resource(AnisoMaterialTable::default());
        app.add_setup_system(init_aniso_material_table, ScheduleSetupSet::Setup);
        app.add_update_system(
            build_families.label("peri_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Anisotropic bond-based peridynamics plugin: builds the reference family and
/// integrates the direction-dependent bond force with critical-stretch breakage.
pub struct PeriAnisoPlugin;

impl Plugin for PeriAnisoPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_bond_forces"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriAnisoDataPlugin);
        app.add_update_system(aniso_bond_force, ParticleSimScheduleSet::Force);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peri_atom::{PeriMaterialDef, PondConfig};

    fn sample_table() -> PeriMaterialTable {
        PeriMaterialTable::from_config(&PondConfig {
            horizon: 0.003,
            materials: Some(vec![
                PeriMaterialDef {
                    name: "lamina".to_string(),
                    youngs_mod: 2.0e11,
                    poisson_ratio: None,
                    density: 7850.0,
                    critical_stretch: None,
                    fracture_energy: None,
                },
                PeriMaterialDef {
                    name: "matrix".to_string(),
                    youngs_mod: 1.0e11,
                    poisson_ratio: None,
                    density: 2500.0,
                    critical_stretch: None,
                    fracture_energy: None,
                },
            ]),
            lattice: None,
        })
    }

    #[test]
    fn omitted_material_falls_back_to_isotropic_scalar_micromodulus() {
        let table = sample_table();
        let cfg = AnisoConfig {
            materials: vec![AnisoMaterialDef {
                material: "lamina".to_string(),
                direction: [3.0, 4.0, 0.0],
                law: DirectionalLawConfig::Smooth {
                    c_par: 4.0e19,
                    c_perp: 1.0e19,
                },
            }],
        };
        let aniso = AnisoMaterialTable::from_config(&cfg, &table);
        assert_eq!(aniso.materials.len(), 2);

        // Direction normalised to [0.6, 0.8, 0.0]
        assert!((aniso.materials[0].direction[0] - 0.6).abs() < 1e-15);
        assert!((aniso.materials[0].direction[1] - 0.8).abs() < 1e-15);
        assert!(aniso.materials[0].direction[2].abs() < 1e-15);

        // Unlisted material uses scalar micromodulus
        let c_mat = aniso.micromodulus_ij(1, 1, [1.0, 2.0, -3.0]);
        assert!((c_mat - table.materials[1].micromodulus).abs() < 1e-15);
    }

    #[test]
    fn mixed_material_micromodulus_is_symmetric_and_even_in_xi() {
        let table = sample_table();
        let cfg = AnisoConfig {
            materials: vec![
                AnisoMaterialDef {
                    material: "lamina".to_string(),
                    direction: [1.0, 0.0, 0.0],
                    law: DirectionalLawConfig::Smooth {
                        c_par: 8.0e19,
                        c_perp: 2.0e19,
                    },
                },
                AnisoMaterialDef {
                    material: "matrix".to_string(),
                    direction: [0.0, 1.0, 0.0],
                    law: DirectionalLawConfig::FiberMatrix {
                        c_fiber: 5.0e19,
                        c_matrix: 1.0e19,
                        cos_tol: 0.8,
                    },
                },
            ],
        };
        let aniso = AnisoMaterialTable::from_config(&cfg, &table);
        let xi = [0.3, 0.9, 0.1];
        let neg_xi = [-xi[0], -xi[1], -xi[2]];
        let c_ij = aniso.micromodulus_ij(0, 1, xi);
        let c_ji = aniso.micromodulus_ij(1, 0, neg_xi);
        assert!((c_ij - c_ji).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "must be finite and non-zero")]
    fn rejects_zero_direction() {
        let table = sample_table();
        let cfg = AnisoConfig {
            materials: vec![AnisoMaterialDef {
                material: "lamina".to_string(),
                direction: [0.0, 0.0, 0.0],
                law: DirectionalLawConfig::Smooth {
                    c_par: 2.0,
                    c_perp: 1.0,
                },
            }],
        };
        let _ = AnisoMaterialTable::from_config(&cfg, &table);
    }

    #[test]
    #[should_panic(expected = "unknown material")]
    fn rejects_unknown_material() {
        let table = sample_table();
        let cfg = AnisoConfig {
            materials: vec![AnisoMaterialDef {
                material: "nonexistent".to_string(),
                direction: [1.0, 0.0, 0.0],
                law: DirectionalLawConfig::Isotropic { c: None },
            }],
        };
        let _ = AnisoMaterialTable::from_config(&cfg, &table);
    }

    #[test]
    #[should_panic(expected = "duplicate entry")]
    fn rejects_duplicate_material() {
        let table = sample_table();
        let cfg = AnisoConfig {
            materials: vec![
                AnisoMaterialDef {
                    material: "lamina".to_string(),
                    direction: [1.0, 0.0, 0.0],
                    law: DirectionalLawConfig::Isotropic { c: None },
                },
                AnisoMaterialDef {
                    material: "lamina".to_string(),
                    direction: [0.0, 1.0, 0.0],
                    law: DirectionalLawConfig::Isotropic { c: None },
                },
            ],
        };
        let _ = AnisoMaterialTable::from_config(&cfg, &table);
    }
}
