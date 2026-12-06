//! GRASS/SOIL plugin wiring for non-ordinary state-based (correspondence)
//! peridynamics with compressible neo-Hookean elasticity and zero-energy-mode
//! stabilisation.
//!
//! # Model & Scheduling
//!
//! Each step runs three stages across the SOIL particle schedule:
//!
//! 1. **Reference family & shape tensor** (`ParticleSimScheduleSet::Neighbor`,
//!    once): [`build_corr_families`] populates SOIL's [`BondStore`] (or reuses
//!    an existing family), copies `PeriAtom::ref_pos` into [`PeriCorrAtom`],
//!    and precomputes the inverse nonlocal shape tensor `K^{-1}` for every
//!    local material point. A forward ghost sync immediately propagates
//!    `ref_pos` to ghost rows.
//! 2. **Kinematics, constitutive stress & ghost sync**
//!    (`ParticleSimScheduleSet::PreForce`): [`corr_kinematics_and_stress`]
//!    computes the nonlocal deformation gradient `F`, the compressible
//!    neo-Hookean first Piola–Kirchhoff stress `P(F)`, and `P K^{-1}` for every
//!    local point; [`corr_ghost_sync`] then forwards `F`, `P K^{-1}`, and
//!    validity flags to ghosts.
//! 3. **Correspondence + stabilisation force** (`ParticleSimScheduleSet::Force`):
//!    [`correspondence_force`] evaluates the pairwise force states `T_ij` and
//!    `T_ji` (correspondence plus Littlewood-style non-affine stabilisation)
//!    via [`crate::force_state`] and accumulates `V_i sum_j (T_ij - T_ji) w_j V_j`
//!    into `Atom::force`.
//!
//! # TOML Configuration
//!
//! ```toml
//! [peri_corr]
//! influence = "inverse_length"   # constant | inverse_length | linear_decay
//! partial_volume = "linear"      # none | linear
//! stabilisation_coeff = 0.1      # dimensionless gain g >= 0 (0 disables)
//! ```

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore, CommBuffers,
    CommResource, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet,
};
use soil_derive::AtomData;

use peri_atom::{PeriAtom, PeriMaterialTable};

use crate::constitutive::ConstitutiveLaw;
use crate::force_state::{
    correspondence_bond_force_state, micromodulus_3d, stabilisation_bond_force_state,
};
use crate::neo_hookean::NeoHookean;
use crate::shape::shape_tensor;
use crate::tensor::{identity, inverse, mul, outer, trace, zero, Mat3, Vec3};
use crate::transversely_isotropic::{normalise_direction, TransverselyIsotropic};

/// `bond_type` value of an intact bond participating in the correspondence force.
/// Matches `peri_bond::BOND_INTACT` and `peri_state::BOND_INTACT`.
pub const BOND_INTACT: u32 = 0;

/// Default dimensionless zero-energy-mode stabilisation gain `g`.
pub const DEFAULT_STABILISATION_COEFF: f64 = 0.1;

fn default_stabilisation_coeff() -> f64 {
    DEFAULT_STABILISATION_COEFF
}

// ── Configuration ─────────────────────────────────────────────────────────────

/// Influence (weight) function `omega(|xi|)` for correspondence peridynamics.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum CorrInfluenceFn {
    /// `omega = 1`.
    Constant,
    /// `omega = 1 / |xi|`.
    #[default]
    InverseLength,
    /// `omega = max(1 - |xi| / delta, 0)`.
    LinearDecay,
}

impl CorrInfluenceFn {
    /// Evaluates `omega(r)` for reference bond length `r` under horizon `delta`.
    #[inline]
    pub fn omega(self, r: f64, delta: f64) -> f64 {
        match self {
            CorrInfluenceFn::Constant => 1.0,
            CorrInfluenceFn::InverseLength => {
                if r > 0.0 {
                    1.0 / r
                } else {
                    0.0
                }
            }
            CorrInfluenceFn::LinearDecay => {
                if delta > 0.0 {
                    (1.0 - r / delta).max(0.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// One-point quadrature treatment of neighbour cells straddling the horizon.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum PartialVolumeScheme {
    /// Full cell volume inside `delta`, zero outside.
    None,
    /// Linear partial-volume ramp `(delta + dx/2 - r) / dx` clamped to `[0, 1]`.
    ///
    /// Primary sources: Parks, M. L., Lehoucq, R. B., Plimpton, S. J. & Silling, S. A.
    /// (2008), "Implementing peridynamics within a molecular dynamics code",
    /// *Comput. Phys. Commun.* 179(11), 777-783, doi:10.1016/j.cpc.2008.06.011;
    /// Seleson, P. (2014), "Improved one-point quadrature algorithms for two-dimensional
    /// peridynamic models based on analytical calculations", *Comput. Methods Appl.
    /// Mech. Eng.* 282, 184-217, doi:10.1016/j.cma.2014.06.016.
    #[default]
    Linear,
}

impl PartialVolumeScheme {
    /// Reference-configuration search radius needed to capture all weighted cells.
    #[inline]
    pub fn search_radius(self, delta: f64, dx: f64) -> f64 {
        match self {
            PartialVolumeScheme::None => delta,
            PartialVolumeScheme::Linear => delta + 0.5 * dx,
        }
    }

    /// Fraction of a neighbour cell of edge `dx` at distance `r` inside `delta`.
    #[inline]
    pub fn fraction(self, r: f64, delta: f64, dx: f64) -> f64 {
        match self {
            PartialVolumeScheme::None => {
                if r <= delta {
                    1.0
                } else {
                    0.0
                }
            }
            PartialVolumeScheme::Linear => {
                if dx <= 0.0 {
                    return if r <= delta { 1.0 } else { 0.0 };
                }
                if r <= delta - 0.5 * dx {
                    1.0
                } else if r < delta + 0.5 * dx {
                    (delta + 0.5 * dx - r) / dx
                } else {
                    0.0
                }
            }
        }
    }
}

fn default_direction() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}

/// Optional `[peri_corr.transversely_isotropic]` TOML subtable selecting the
/// 5-constant transversely isotropic correspondence constitutive law.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct TransverselyIsotropicConfig {
    /// Young's modulus along the principal symmetry axis `d` (`E_a`).
    pub e_axial: f64,
    /// Young's modulus in the isotropy plane perpendicular to `d` (`E_t`).
    pub e_transverse: f64,
    /// Axial-to-transverse Poisson's ratio (`nu_a`).
    pub nu_axial: f64,
    /// In-plane transverse Poisson's ratio (`nu_t`).
    pub nu_transverse: f64,
    /// Axial shear modulus (`G_a`).
    pub g_axial: f64,
    /// Default principal material direction `d` (normalised to unit length;
    /// may be overridden per point via [`PeriCorrAtom::direction`]).
    #[serde(default = "default_direction")]
    pub direction: [f64; 3],
}

impl TransverselyIsotropicConfig {
    /// Builds and validates the [`TransverselyIsotropic`] constitutive model.
    pub fn build(&self) -> Result<TransverselyIsotropic, String> {
        TransverselyIsotropic::from_engineering(
            self.e_axial,
            self.e_transverse,
            self.nu_axial,
            self.nu_transverse,
            self.g_axial,
        )
    }

    /// Returns the normalised default material direction.
    pub fn normalised_direction(&self) -> Option<[f64; 3]> {
        normalise_direction(self.direction)
    }
}

/// The `[peri_corr]` TOML configuration section.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct CorrConfig {
    /// Influence function `omega(|xi|)`.
    #[serde(default)]
    pub influence: CorrInfluenceFn,
    /// Partial-volume quadrature treatment at the horizon.
    #[serde(default)]
    pub partial_volume: PartialVolumeScheme,
    /// Dimensionless zero-energy-mode stabilisation gain `g >= 0` (`0.0` disables
    /// stabilisation). Accepts both `stabilisation_coeff` and `stabilization_coeff`.
    #[serde(
        default = "default_stabilisation_coeff",
        alias = "stabilization_coeff"
    )]
    pub stabilisation_coeff: f64,
    /// Optional 5-constant transversely isotropic constitutive law. When `None`
    /// (default), the isotropic compressible neo-Hookean law is used.
    #[serde(default)]
    pub transversely_isotropic: Option<TransverselyIsotropicConfig>,
}

impl Default for CorrConfig {
    fn default() -> Self {
        Self {
            influence: CorrInfluenceFn::default(),
            partial_volume: PartialVolumeScheme::default(),
            stabilisation_coeff: DEFAULT_STABILISATION_COEFF,
            transversely_isotropic: None,
        }
    }
}

impl CorrConfig {
    /// Returns the normalised default material direction from
    /// `transversely_isotropic.direction` (or `[1, 0, 0]` when isotropic).
    pub fn default_direction(&self) -> [f64; 3] {
        match self.transversely_isotropic {
            Some(ti) => ti
                .normalised_direction()
                .expect("peri_corr.transversely_isotropic.direction must be finite and non-zero"),
            None => [1.0, 0.0, 0.0],
        }
    }
}

// ── Per-point state ───────────────────────────────────────────────────────────

/// Per-point correspondence peridynamics state, registered as a SOIL
/// [`AtomData`] column.
///
/// Tensor columns are stored in row-major flattened `[f64; 9]` form so they
/// remain contiguous SoA columns compatible with SOIL's `AtomData` derive and
/// future device backends.
#[derive(AtomData)]
pub struct PeriCorrAtom {
    /// Reference (undeformed) position `[m]`, forwarded to ghosts so partner
    /// reference bond vectors `xi_ij = X_j - X_i` are always available.
    #[forward]
    pub ref_pos: Vec<[f64; 3]>,
    /// Inverse of the reference nonlocal shape tensor `K^{-1}`, row-major.
    pub k_inv: Vec<[f64; 9]>,
    /// Approximate nonlocal deformation gradient `F`, row-major, forwarded for
    /// partner stabilisation force evaluation.
    #[forward]
    pub def_grad: Vec<[f64; 9]>,
    /// First Piola–Kirchhoff stress tensor `P(F)`, row-major (diagnostic / local).
    pub pk1: Vec<[f64; 9]>,
    /// Pre-multiplied `P(F) K^{-1}`, row-major, forwarded for partner
    /// correspondence force state evaluation.
    #[forward]
    pub pk_inv: Vec<[f64; 9]>,
    /// Validity flag (`1.0` if `K` is invertible and `det(F) > 0`, `0.0` otherwise).
    #[forward]
    pub valid: Vec<f64>,
    /// Trace of the reference shape tensor `tr(K)` (diagnostic / interior mask).
    pub shape_trace: Vec<f64>,
    /// Per-point unit principal material direction `d_hat` in the reference
    /// configuration for anisotropic correspondence laws, forwarded to ghosts.
    #[forward]
    pub direction: Vec<[f64; 3]>,
}

impl Default for PeriCorrAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriCorrAtom {
    /// Creates an empty column set.
    pub fn new() -> Self {
        Self {
            ref_pos: Vec::new(),
            k_inv: Vec::new(),
            def_grad: Vec::new(),
            pk1: Vec::new(),
            pk_inv: Vec::new(),
            valid: Vec::new(),
            shape_trace: Vec::new(),
            direction: Vec::new(),
        }
    }
}

/// Sets the normalised per-point principal material direction on [`PeriCorrAtom`].
///
/// # Panics
/// Panics if `d` is zero or non-finite.
#[inline]
pub fn set_corr_point_direction(corr: &mut PeriCorrAtom, i: usize, d: [f64; 3]) {
    let d_hat = normalise_direction(d).unwrap_or_else(|| {
        panic!("set_corr_point_direction: direction {d:?} must be finite and non-zero")
    });
    corr.direction[i] = d_hat;
}

/// Prescribes a spatially varying per-point material direction field `d(X)`
/// on [`PeriCorrAtom::direction`] over all local points using `PeriAtom::ref_pos`.
pub fn set_corr_direction_field<F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    mut field: F,
) where
    F: FnMut([f64; 3]) -> [f64; 3],
{
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let d = field(pd.ref_pos[i]);
        set_corr_point_direction(corr, i, d);
    }
}

#[inline]
fn is_nonzero_dir(d: [f64; 3]) -> bool {
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.0
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Flattens a row-major `Mat3` into `[f64; 9]`.
#[inline]
pub fn mat3_to_flat(m: &Mat3) -> [f64; 9] {
    [
        m[0][0], m[0][1], m[0][2],
        m[1][0], m[1][1], m[1][2],
        m[2][0], m[2][1], m[2][2],
    ]
}

/// Unflattens a row-major `[f64; 9]` into `Mat3`.
#[inline]
pub fn flat_to_mat3(a: &[f64; 9]) -> Mat3 {
    [
        [a[0], a[1], a[2]],
        [a[3], a[4], a[5]],
        [a[6], a[7], a[8]],
    ]
}

/// Cell edge length from cell volume (`dx = V^{1/3}`).
#[inline]
pub fn cell_spacing(volume: f64) -> f64 {
    if volume > 0.0 {
        volume.cbrt()
    } else {
        0.0
    }
}

#[inline]
fn min_image(mut d: Vec3, pflags: [bool; 3], box_size: [f64; 3]) -> Vec3 {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

/// Direct-address `tag -> current row index` table over locals and ghosts.
///
/// Uses a contiguous `Vec<i32>` rather than a hash map so partner lookups in
/// the force loop remain O(1) and SoA-friendly.
pub struct TagIndex {
    table: Vec<i32>,
}

impl TagIndex {
    /// Builds the lookup table from current atom rows (locals + ghosts).
    pub fn build(atoms: &Atom) -> Self {
        let ntotal = atoms.len();
        let mut max_tag = 0u32;
        for idx in 0..ntotal {
            max_tag = max_tag.max(atoms.tag[idx]);
        }
        let mut table = vec![-1i32; max_tag as usize + 1];
        for idx in 0..ntotal {
            table[atoms.tag[idx] as usize] = idx as i32;
        }
        Self { table }
    }

    /// Returns the row index of `tag`, or `None` if not present on this rank.
    #[inline]
    pub fn get(&self, tag: u32) -> Option<usize> {
        match self.table.get(tag as usize) {
            Some(&i) if i >= 0 => Some(i as usize),
            _ => None,
        }
    }
}

/// Builds a [`TagIndex`] for the current atom rows.
pub fn tag_index_map(atoms: &Atom) -> TagIndex {
    TagIndex::build(atoms)
}

// ── Kernels ───────────────────────────────────────────────────────────────────

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using the configured constitutive model (`TransverselyIsotropic` when
/// `[peri_corr.transversely_isotropic]` is set, otherwise compressible neo-Hookean).
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
) {
    if let Some(ti_cfg) = cfg.transversely_isotropic {
        let ti = ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters");
        let default_d = ti_cfg
            .normalised_direction()
            .expect("validated peri_corr.transversely_isotropic.direction");
        compute_kinematics_and_stress_by_point(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |_i, _mat_id, dir| {
                let d_i = if is_nonzero_dir(dir) { dir } else { default_d };
                ti.with_direction(d_i)
            },
        );
    } else {
        compute_kinematics_and_stress_with(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |mat_id| {
                let mat = &table.materials[mat_id];
                NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio)
            },
        );
    }
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using an arbitrary classical [`ConstitutiveLaw`] selected by material index.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_with<L, F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    law_for_material: F,
) where
    L: ConstitutiveLaw,
    F: Fn(usize) -> L,
{
    compute_kinematics_and_stress_by_point(
        atoms,
        pd,
        corr,
        bond_store,
        table,
        cfg,
        domain,
        map,
        |_i, mat_id, _dir| law_for_material(mat_id),
    );
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using an arbitrary classical [`ConstitutiveLaw`] selected per point
/// `(point_index, material_id, per_point_direction)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_by_point<L, F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    law_for_point: F,
) where
    L: ConstitutiveLaw,
    F: Fn(usize, usize, Vec3) -> L,
{
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let zero_flat = mat3_to_flat(&zero());

    for i in 0..nlocal {
        if corr.shape_trace[i] <= 0.0 {
            corr.valid[i] = 0.0;
            corr.pk1[i] = zero_flat;
            corr.pk_inv[i] = zero_flat;
            continue;
        }
        let k_inv = flat_to_mat3(&corr.k_inv[i]);
        let ref_i = corr.ref_pos[i];
        let pos_i = atoms.pos[i];

        let mut num = zero();
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let vj = pd.volume[j];
            let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
            if frac <= 0.0 {
                continue;
            }
            let w = cfg.influence.omega(r0, delta);
            let wv = w * frac * vj;

            let xi_ij = min_image(
                [
                    corr.ref_pos[j][0] - ref_i[0],
                    corr.ref_pos[j][1] - ref_i[1],
                    corr.ref_pos[j][2] - ref_i[2],
                ],
                pflags,
                box_size,
            );
            let y_ij = min_image(
                [
                    atoms.pos[j][0] as f64 - pos_i[0] as f64,
                    atoms.pos[j][1] as f64 - pos_i[1] as f64,
                    atoms.pos[j][2] as f64 - pos_i[2] as f64,
                ],
                pflags,
                box_size,
            );

            let yx = outer(&y_ij, &xi_ij);
            for r in 0..3 {
                for c in 0..3 {
                    num[r][c] += wv * yx[r][c];
                }
            }
        }

        let f_i = mul(&num, &k_inv);
        corr.def_grad[i] = mat3_to_flat(&f_i);

        let dir_i = if i < corr.direction.len() {
            corr.direction[i]
        } else {
            [0.0; 3]
        };
        let law = law_for_point(i, atoms.atom_type[i] as usize, dir_i);
        match law.pk1(&f_i) {
            Some(p_i) => {
                let pk_inv_i = mul(&p_i, &k_inv);
                corr.pk1[i] = mat3_to_flat(&p_i);
                corr.pk_inv[i] = mat3_to_flat(&pk_inv_i);
                corr.valid[i] = 1.0;
            }
            None => {
                corr.pk1[i] = zero_flat;
                corr.pk_inv[i] = zero_flat;
                corr.valid[i] = 0.0;
            }
        }
    }
}

/// Computes the total correspondence + stabilisation force on local point `i`.
///
/// Formula:
/// ```text
/// F_i = V_i * sum_j (T_ij - T_ji) * w_j * V_j
/// ```
/// where `T_ij = T_corr(i, xi_ij) + T_stab(i, xi_ij, y_ij)` and
/// `T_ji = T_corr(j, -xi_ij) + T_stab(j, -xi_ij, -y_ij)`.
#[allow(clippy::too_many_arguments)]
pub fn corr_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
) -> Vec3 {
    let mut force_density = [0.0f64; 3];
    if corr.valid[i] <= 0.0 {
        return force_density;
    }

    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let v_i = pd.volume[i];
    let ref_i = corr.ref_pos[i];
    let pos_i = atoms.pos[i];
    let f_i = flat_to_mat3(&corr.def_grad[i]);
    let pk_inv_i = flat_to_mat3(&corr.pk_inv[i]);
    let ti_bulk = cfg.transversely_isotropic.map(|ti_cfg| {
        ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters")
            .voigt_bulk_modulus()
    });
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let c_i = micromodulus_3d(ti_bulk.unwrap_or(mat_i.bulk_modulus), delta);
    let g = cfg.stabilisation_coeff;

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        if corr.valid[j] <= 0.0 {
            continue;
        }
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let omega = cfg.influence.omega(r0, delta);

        let xi_ij = min_image(
            [
                corr.ref_pos[j][0] - ref_i[0],
                corr.ref_pos[j][1] - ref_i[1],
                corr.ref_pos[j][2] - ref_i[2],
            ],
            pflags,
            box_size,
        );
        let xi_ji = [-xi_ij[0], -xi_ij[1], -xi_ij[2]];

        let pk_inv_j = flat_to_mat3(&corr.pk_inv[j]);
        let mut t_ij = correspondence_bond_force_state(&pk_inv_i, &xi_ij, omega);
        let mut t_ji = correspondence_bond_force_state(&pk_inv_j, &xi_ji, omega);

        if g > 0.0 {
            let y_ij = min_image(
                [
                    atoms.pos[j][0] as f64 - pos_i[0] as f64,
                    atoms.pos[j][1] as f64 - pos_i[1] as f64,
                    atoms.pos[j][2] as f64 - pos_i[2] as f64,
                ],
                pflags,
                box_size,
            );
            let y_ji = [-y_ij[0], -y_ij[1], -y_ij[2]];
            let f_j = flat_to_mat3(&corr.def_grad[j]);
            let mat_j = &table.materials[atoms.atom_type[j] as usize];
            let c_j = micromodulus_3d(ti_bulk.unwrap_or(mat_j.bulk_modulus), delta);

            let ts_ij = stabilisation_bond_force_state(&f_i, &xi_ij, &y_ij, omega, c_i, g);
            let ts_ji = stabilisation_bond_force_state(&f_j, &xi_ji, &y_ji, omega, c_j, g);
            for k in 0..3 {
                t_ij[k] += ts_ij[k];
                t_ji[k] += ts_ji[k];
            }
        }

        let wv = frac * v_j;
        for k in 0..3 {
            force_density[k] += (t_ij[k] - t_ji[k]) * wv;
        }
    }

    [
        v_i * force_density[0],
        v_i * force_density[1],
        v_i * force_density[2],
    ]
}

// ── Family construction ───────────────────────────────────────────────────────

/// Builds the reference family (if not already present) and precomputes the
/// inverse nonlocal shape tensor `K^{-1}` for every local point.
pub fn build_corr_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("build_corr_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_corr_families");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("build_corr_families");
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reduction for family-count reporting, even when some ranks own
    // zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    let local_built = if corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_sum_f64(local_built) > 0.0 {
        return;
    }
    let local_ready = if nlocal == 0
        || (!neighbor.bin_start.is_empty() && !neighbor.bin_sorted_atoms.is_empty())
    {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_min_f64(local_ready) < 0.5 {
        return;
    }

    let total = atoms.len();
    while bond_store.bonds.len() < total {
        bond_store.bonds.push(Vec::new());
    }

    let default_d = cfg.default_direction();
    for i in 0..nlocal {
        corr.ref_pos[i] = pd.ref_pos[i];
        if i < corr.direction.len() && !is_nonzero_dir(corr.direction[i]) {
            corr.direction[i] = default_d;
        }
    }

    let delta = table.horizon;
    let family_preexisting = pd.n0.iter().take(nlocal).any(|&n| n > 0.0);
    let existing_map = if family_preexisting {
        Some(tag_index_map(&atoms))
    } else {
        None
    };

    let id_flat = mat3_to_flat(&identity());
    let zero_flat = mat3_to_flat(&zero());

    let mut xi_buf: Vec<Vec3> = Vec::with_capacity(512);
    let mut omega_buf: Vec<f64> = Vec::with_capacity(512);
    let mut weight_buf: Vec<f64> = Vec::with_capacity(512);
    let mut family_entries = 0u64;

    for i in 0..nlocal {
        let dx_i = cell_spacing(pd.volume[i]);
        let search = cfg.partial_volume.search_radius(delta, dx_i);

        xi_buf.clear();
        omega_buf.clear();
        weight_buf.clear();

        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("pre-existing family implies tag map was built");
            collect_existing_family(
                i,
                &atoms,
                &bond_store,
                &pd,
                &cfg,
                &domain,
                delta,
                map,
                &mut xi_buf,
                &mut omega_buf,
                &mut weight_buf,
            );
        } else {
            bond_store.bonds[i].clear();
            scan_family(
                i,
                &atoms,
                &neighbor,
                &domain,
                &pd,
                &cfg,
                delta,
                search,
                &mut bond_store.bonds[i],
                &mut xi_buf,
                &mut omega_buf,
                &mut weight_buf,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        family_entries += xi_buf.len() as u64;

        let k_mat = shape_tensor(&xi_buf, &omega_buf, &weight_buf);
        corr.shape_trace[i] = trace(&k_mat);
        corr.def_grad[i] = id_flat;
        corr.pk1[i] = zero_flat;
        corr.pk_inv[i] = zero_flat;

        match inverse(&k_mat) {
            Some(k_inv) => {
                corr.k_inv[i] = mat3_to_flat(&k_inv);
                corr.valid[i] = 1.0;
            }
            None => {
                corr.k_inv[i] = zero_flat;
                corr.valid[i] = 0.0;
            }
        }
    }

    let entries = comm.all_reduce_sum_f64(family_entries as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriCorr: {entries} peridynamic family entries{reused}; influence={:?} partial_volume={:?} stabilisation_coeff={}",
            cfg.influence, cfg.partial_volume, cfg.stabilisation_coeff
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_existing_family(
    i: usize,
    atoms: &Atom,
    bond_store: &BondStore,
    pd: &PeriAtom,
    cfg: &CorrConfig,
    domain: &Domain,
    delta: f64,
    map: &TagIndex,
    xi_buf: &mut Vec<Vec3>,
    omega_buf: &mut Vec<f64>,
    weight_buf: &mut Vec<f64>,
) {
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let xi = atoms.pos[i];
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let vj = pd.volume[j];
        let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
        if frac <= 0.0 {
            continue;
        }
        let d = min_image(
            [
                atoms.pos[j][0] as f64 - xi[0] as f64,
                atoms.pos[j][1] as f64 - xi[1] as f64,
                atoms.pos[j][2] as f64 - xi[2] as f64,
            ],
            pflags,
            box_size,
        );
        xi_buf.push(d);
        omega_buf.push(cfg.influence.omega(r0, delta));
        weight_buf.push(frac * vj);
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_family(
    i: usize,
    atoms: &Atom,
    neighbor: &Neighbor,
    domain: &Domain,
    pd: &PeriAtom,
    cfg: &CorrConfig,
    delta: f64,
    search: f64,
    bonds: &mut Vec<BondEntry>,
    xi_buf: &mut Vec<Vec3>,
    omega_buf: &mut Vec<f64>,
    weight_buf: &mut Vec<f64>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let search_sq = search * search;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let xi = atoms.pos[i];
    let my_tag = atoms.tag[i];

    for pass in 0..=neighbor.bin_stencil.len() {
        let cell = if pass == 0 {
            my_cell
        } else {
            let offset = neighbor.bin_stencil[pass - 1];
            if offset == 0 {
                continue;
            }
            let Some(c) = (my_cell as i32).checked_add(offset) else {
                continue;
            };
            if c < 0 {
                continue;
            }
            c as usize
        };
        if cell + 1 >= neighbor.bin_start.len() {
            continue;
        }
        let Some(&start) = neighbor.bin_start.get(cell) else {
            continue;
        };
        let Some(&end) = neighbor.bin_start.get(cell + 1) else {
            continue;
        };
        for m in start as usize..end as usize {
            let Some(&j_u32) = neighbor.bin_sorted_atoms.get(m) else {
                continue;
            };
            let j = j_u32 as usize;
            if j == i || j >= atoms.len() {
                continue;
            }
            let tag = atoms.tag[j];
            if tag == my_tag || !seen.insert(tag) {
                continue;
            }
            let d = min_image(
                [
                    atoms.pos[j][0] as f64 - xi[0] as f64,
                    atoms.pos[j][1] as f64 - xi[1] as f64,
                    atoms.pos[j][2] as f64 - xi[2] as f64,
                ],
                pflags,
                box_size,
            );
            let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
            if r2 <= 0.0 || r2 > search_sq {
                continue;
            }
            let r0 = r2.sqrt();
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            let vj = pd.volume[j];
            let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
            if frac > 0.0 {
                xi_buf.push(d);
                omega_buf.push(cfg.influence.omega(r0, delta));
                weight_buf.push(frac * vj);
            }
        }
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Update system: recomputes `F`, `P(F)`, and `P(F) K^{-1}` for every local point.
pub fn corr_kinematics_and_stress(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("corr_kinematics_and_stress");
    let pd = registry.expect::<PeriAtom>("corr_kinematics_and_stress");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("corr_kinematics_and_stress");
    let map = tag_index_map(&atoms);
    compute_kinematics_and_stress(
        &atoms,
        &pd,
        &mut corr,
        &bond_store,
        &table,
        &cfg,
        &domain,
        &map,
    );
}

/// Update system: forwards `ref_pos`, `def_grad`, `pk_inv`, and `valid` to ghosts.
pub fn corr_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Update system: accumulates correspondence + stabilisation forces on every local point.
pub fn correspondence_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("correspondence_force");
    let pd = registry.expect::<PeriAtom>("correspondence_force");
    let corr = registry.expect::<PeriCorrAtom>("correspondence_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let map = tag_index_map(&atoms);
    for i in 0..nlocal {
        let f = corr_force_on_point(
            i,
            &atoms,
            &pd,
            &corr,
            &bond_store,
            &table,
            &cfg,
            &domain,
            &map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

// ── Plugins ───────────────────────────────────────────────────────────────────

/// Registers [`PeriCorrAtom`], loads `[peri_corr]`, and builds the reference
/// family and inverse shape tensor `K^{-1}` — without registering the force
/// systems.
///
/// Useful for patch tests or drivers that invoke [`compute_kinematics_and_stress`]
/// and [`corr_force_on_point`] directly across multiple load cases in one process.
pub struct PeriCorrDataPlugin;

impl Plugin for PeriCorrDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_corr_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Non-ordinary state-based (correspondence) peridynamics
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1"#,
        )
    }

    fn build(&self, app: &mut App) {
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        register_atom_data!(app, PeriCorrAtom::new());
        let cfg = Config::load::<CorrConfig>(app, "peri_corr");
        assert!(
            cfg.stabilisation_coeff.is_finite() && cfg.stabilisation_coeff >= 0.0,
            "peri_corr.stabilisation_coeff must be finite and >= 0, got {}",
            cfg.stabilisation_coeff
        );
        if let Some(ti_cfg) = cfg.transversely_isotropic {
            ti_cfg
                .build()
                .unwrap_or_else(|e| panic!("invalid [peri_corr.transversely_isotropic]: {e}"));
            assert!(
                ti_cfg.normalised_direction().is_some(),
                "peri_corr.transversely_isotropic.direction {:?} must be finite and non-zero",
                ti_cfg.direction
            );
        }
        app.add_update_system(
            build_corr_families.label("peri_corr_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            corr_ghost_sync
                .after("peri_corr_build_families")
                .label("peri_corr_ref_ghost_sync"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Non-ordinary state-based (correspondence) peridynamics plugin with
/// compressible neo-Hookean elasticity and zero-energy-mode stabilisation.
pub struct PeriCorrPlugin;

impl Plugin for PeriCorrPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_corr_forces"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriCorrDataPlugin);
        app.add_update_system(
            corr_kinematics_and_stress.label("peri_corr_kinematics"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            corr_ghost_sync
                .after("peri_corr_kinematics")
                .label("peri_corr_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            correspondence_force.label("peri_corr_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peri_corr_data_plugin_skips_duplicate_bond_plugin() {
        let toml_str = r#"
[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0
"#;
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(peri_atom::PeriAtomPlugin)
            .add_plugins(soil_core::BondPlugin)
            .add_plugins(PeriCorrDataPlugin);

        let registry = app
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry registered");
        assert!(registry.get::<BondStore>().is_some());
        assert!(registry.get::<PeriCorrAtom>().is_some());
    }
}
