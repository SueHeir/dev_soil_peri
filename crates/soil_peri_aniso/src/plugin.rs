//! GRASS/SOIL plugin wiring [`DirectionalLaw`] micromodulus laws into the
//! bond-based peridynamics force path via a per-material direction field in
//! TOML configuration.
//!
//! # Configuration
//!
//! ```toml
//! [peri_aniso]
//! partial_volume = "linear"      # optional: "none" (default) | "linear"
//! surface_correction = "energy"  # optional: "none" (default) | "energy"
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
//! `#[forward]` in `soil_peri_atom`, the anisotropic force path is currently
//! validated for single-process runs (`--no-default-features`).

use std::collections::{HashMap, HashSet};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_derive::AtomData;

use soil_peri_atom::{deformed_bond, FamilyQuadrature, ImageCheck, PeriAtom, PeriMaterialTable};
use soil_peri_bond::{BOND_BROKEN, BOND_INTACT};
use soil_peri_state::{PartialVolumeScheme, SurfaceCorrection};
use soil_core::{
    register_atom_data, Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommConfig,
    CommResource, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet, ScheduleSetupSet,
};

use crate::micromodulus::{normalise, DirectionalLaw};

/// Relative slack used to decide which points count as "family complete" when
/// forming the discrete-bulk surface-correction reference (matches `soil_peri_state`).
const INTERIOR_SLACK: f64 = 1.0e-9;

fn default_partial_volume_none() -> PartialVolumeScheme {
    PartialVolumeScheme::None
}

fn default_surface_correction_none() -> SurfaceCorrection {
    SurfaceCorrection::None
}

// ── Config structs ───────────────────────────────────────────────────────────

/// The `[peri_aniso]` configuration section: per-material directional
/// micromodulus definitions, plus optional horizon partial-volume weighting and
/// energy surface correction.
#[derive(Deserialize, Clone, Debug)]
pub struct AnisoConfig {
    /// Per-material anisotropic definitions (`[[peri_aniso.materials]]`).
    #[serde(default)]
    pub materials: Vec<AnisoMaterialDef>,
    /// Optional horizon partial-volume weighting (`"none"` or `"linear"`),
    /// matching [`soil_peri_state::PartialVolumeScheme`]. Defaults to `"none"` for
    /// backward compatibility with bare bond-based families.
    #[serde(default = "default_partial_volume_none")]
    pub partial_volume: PartialVolumeScheme,
    /// Optional free-surface energy correction (`"none"` or `"energy"`),
    /// matching [`soil_peri_state::SurfaceCorrection`]. Defaults to `"none"`.
    #[serde(default = "default_surface_correction_none")]
    pub surface_correction: SurfaceCorrection,
    /// Spatial dimension `dim` (`2` or `3`; default `3`; `1` without forces) used to recover
    /// cell spacing `dx = V^{1/dim}` from per-point cell volume `V` when
    /// `partial_volume = "linear"`.
    #[serde(
        default = "soil_peri_atom::default_dim",
        deserialize_with = "soil_peri_atom::deserialize_dim"
    )]
    pub dim: usize,
}

impl Default for AnisoConfig {
    fn default() -> Self {
        Self {
            materials: Vec::new(),
            partial_volume: PartialVolumeScheme::None,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
        }
    }
}

// ── Per-point state ──────────────────────────────────────────────────────────

/// Per-point anisotropic bond-based peridynamic data, registered as a SOIL
/// [`AtomData`] column.
#[derive(AtomData)]
pub struct PeriAnisoAtom {
    /// Axis-wise energy surface-correction factors `[g_x, g_y, g_z]`
    /// (Madenci, E. & Oterkus, E., 2014, *Peridynamic Theory and Its
    /// Applications*, Springer, Ch. 4-5, doi:10.1007/978-1-4614-8465-3;
    /// Le, Q. V. & Bobaru, F., 2018, *Comput. Mech.* 61(4), 499-518,
    /// doi:10.1007/s00466-017-1469-1). `[1.0, 1.0, 1.0]`
    /// means no correction (interior points or `surface_correction = "none"`).
    #[forward]
    pub surface_correction: Vec<[f64; 3]>,
    /// Reference (undeformed) position `[m]`, forwarded to ghosts so partner
    /// reference bond vectors `xi_ij = X_j - X_i` are available across periodic
    /// and MPI boundaries without modifying `soil_peri_atom::PeriAtom`.
    #[forward]
    pub ref_pos: Vec<[f64; 3]>,
    /// Per-point unit principal material direction `d_hat` in the reference
    /// configuration, forwarded to ghosts so partner directions are available
    /// for symmetric bond micromodulus evaluation.
    #[forward]
    pub direction: Vec<[f64; 3]>,
}

impl Default for PeriAnisoAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriAnisoAtom {
    /// Creates an empty column set. Rows are appended by SOIL's `ParticleStore`
    /// when points are inserted.
    pub fn new() -> Self {
        Self {
            surface_correction: Vec::new(),
            ref_pos: Vec::new(),
            direction: Vec::new(),
        }
    }
}

/// Sets the normalised principal material direction for point `i`.
///
/// # Panics
///
/// Panics if `d` is the zero vector or contains non-finite components.
#[inline]
pub fn set_point_direction(aniso: &mut PeriAnisoAtom, i: usize, d: [f64; 3]) {
    let d_hat = normalise(d).unwrap_or_else(|| {
        panic!("set_point_direction: direction {d:?} must be finite and non-zero")
    });
    aniso.direction[i] = d_hat;
}

/// Prescribes a spatially varying per-point material direction field `d(X)`
/// over all local points using each point's reference position `PeriAtom::ref_pos[i]`.
///
/// Every returned vector is normalised to unit length.
pub fn set_direction_field<F>(atoms: &Atom, pd: &PeriAtom, aniso: &mut PeriAnisoAtom, mut field: F)
where
    F: FnMut([f64; 3]) -> [f64; 3],
{
    let nlocal = atoms.nlocal() as usize;
    for (i, &rp) in pd.ref_pos[..nlocal].iter().enumerate() {
        let d = field(rp);
        set_point_direction(aniso, i, d);
    }
}

#[inline]
fn is_nonzero_dir(d: [f64; 3]) -> bool {
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.0
}

#[inline]
fn resolve_point_direction(
    directions: Option<&[[f64; 3]]>,
    aniso_table: &AnisoMaterialTable,
    idx: usize,
    mat_type: usize,
) -> [f64; 3] {
    if let Some(dirs) = directions {
        if let Some(&d) = dirs.get(idx) {
            if is_nonzero_dir(d) {
                return d;
            }
        }
    }
    aniso_table.materials[mat_type].direction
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

    /// Effective directional micromodulus for a bond with reference vector `xi`
    /// between points of material types `ti` and `tj` carrying per-point unit
    /// directions `d_i` and `d_j`:
    ///
    /// `c_ij(xi) = 0.5 * (c_i(xi, d_i) + c_j(xi, d_j))`.
    ///
    /// Guarantees exact Newton's-third-law force symmetry even when the
    /// direction field varies spatially across a body.
    #[inline]
    pub fn micromodulus_ij_dirs(
        &self,
        ti: usize,
        tj: usize,
        d_i: [f64; 3],
        d_j: [f64; 3],
        xi: [f64; 3],
    ) -> f64 {
        let ci = self.materials[ti].law.micromodulus(xi, d_i);
        let cj = self.materials[tj].law.micromodulus(xi, d_j);
        0.5 * (ci + cj)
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

/// Evaluates the pair-averaged directional ellipsoidal surface-correction
/// factor `g_ij(n)` for a bond with unit reference direction `n = xi / |xi|`
/// between points with nodal axis-wise factors `g_i` and `g_j`, using harmonic
/// pair averaging along each coordinate axis (Madenci, E. & Oterkus, E., 2014,
/// *Peridynamic Theory and Its Applications*, Springer, Ch. 4-5,
/// doi:10.1007/978-1-4614-8465-3; Le, Q. V. & Bobaru, F., 2018, "Surface
/// corrections for peridynamic models in elasticity and fracture", *Comput.
/// Mech.* 61(4), 499-518, doi:10.1007/s00466-017-1469-1):
///
/// ```text
/// g_bar_a = 2 * g_i_a * g_j_a / (g_i_a + g_j_a)
/// g_ij(n) = [ (n_x / g_bar_x)^2 + (n_y / g_bar_y)^2 + (n_z / g_bar_z)^2 ]^{-1/2}
/// ```
///
/// Properties:
/// - `g_ij(n) == 1.0` identically when `g_i == g_j == [1, 1, 1]` (interior);
/// - `g_ij(n) == g_ji(-n)` (exact pairwise symmetry / Newton's third law);
/// - `g_ij(e_a) == g_bar_a` along each coordinate axis.
///
/// Returns `1.0` if either endpoint has uninitialised (`<= 0`) factors.
#[inline]
pub fn bond_surface_factor(g_i: [f64; 3], g_j: [f64; 3], n: [f64; 3]) -> f64 {
    if g_i[0] <= 0.0 || g_j[0] <= 0.0 {
        return 1.0;
    }
    let harmonic = |a: f64, b: f64| -> f64 {
        let s = a + b;
        if a > 0.0 && b > 0.0 && s > 0.0 {
            2.0 * a * b / s
        } else {
            1.0
        }
    };
    let gx = harmonic(g_i[0], g_j[0]);
    let gy = harmonic(g_i[1], g_j[1]);
    let gz = harmonic(g_i[2], g_j[2]);
    if (gx - 1.0).abs() <= 1e-15 && (gy - 1.0).abs() <= 1e-15 && (gz - 1.0).abs() <= 1e-15 {
        return 1.0;
    }
    let mut denom_sq = 0.0;
    if gx > 0.0 {
        let t = n[0] / gx;
        denom_sq += t * t;
    }
    if gy > 0.0 {
        let t = n[1] / gy;
        denom_sq += t * t;
    }
    if gz > 0.0 {
        let t = n[2] / gz;
        denom_sq += t * t;
    }
    if denom_sq > 0.0 && denom_sq.is_finite() {
        denom_sq.sqrt().recip()
    } else {
        1.0
    }
}

/// Evaluates the anisotropic bond-based force on local point `i` without
/// mutating breakage state, using bare full-volume bonds and no surface
/// correction. Useful for patch tests and probing.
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
    aniso_force_on_point_with_options(
        i,
        atoms,
        pd,
        None,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        0.0,
        PartialVolumeScheme::None,
        SurfaceCorrection::None,
    )
}

/// Evaluates the anisotropic bond-based force on local point `i` using an
/// optional per-point direction slice `directions` (falling back to
/// `aniso_table` per-material directions for `None` or zero entries).
#[allow(clippy::too_many_arguments)]
pub fn aniso_force_on_point_with_directions(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    directions: Option<&[[f64; 3]]>,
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
    let d_i = resolve_point_direction(directions, aniso_table, i, ti);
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
        if r0 <= 0.0 {
            continue;
        }
        let [dx, dy, dz] = deformed_bond(
            [
                atoms.pos[j][0] - xi_cur[0],
                atoms.pos[j][1] - xi_cur[1],
                atoms.pos[j][2] - xi_cur[2],
            ],
            xi_ref_i,
            pd.ref_pos[j],
            pflags,
            box_size,
        );
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let d_j = resolve_point_direction(directions, aniso_table, j, tj);
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij_dirs(ti, tj, d_i, d_j, xi_ref);
        let vj = pd.volume[j];
        let coeff = c * s * vi * vj / ylen;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Evaluates the anisotropic bond-based force on local point `i` with explicit
/// [`PartialVolumeScheme`] horizon weighting and [`SurfaceCorrection`] options
/// (assuming 3-D cell volumes `V = Δx³`), without mutating breakage state.
///
/// See [`aniso_force_on_point_with_options_for_dim`] for 1-D and 2-D lattices
/// where `V = Δx^dim`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_force_on_point_with_options(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    surface_correction: SurfaceCorrection,
) -> [f64; 3] {
    aniso_force_on_point_with_options_for_dim(
        i,
        atoms,
        pd,
        aniso_atom,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        delta,
        partial_volume,
        3,
        surface_correction,
    )
}

/// Evaluates the anisotropic bond-based force on local point `i` with explicit
/// [`PartialVolumeScheme`] horizon weighting, lattice dimension `dim` (`1`,
/// `2`, or `3` for `Δx = V^{1/dim}`), and [`SurfaceCorrection`] options,
/// without mutating breakage state.
#[allow(clippy::too_many_arguments)]
pub fn aniso_force_on_point_with_options_for_dim(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    surface_correction: SurfaceCorrection,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    let n_bonds = bond_store.bonds[i].len();
    if n_bonds == 0 {
        return f;
    }
    let vi = pd.volume[i];
    let ti = atoms.atom_type[i] as usize;
    let directions = aniso_atom.map(|a| a.direction.as_slice());
    let d_i = resolve_point_direction(directions, aniso_table, i, ti);
    let xi_cur = atoms.pos[i];
    let aniso_ref_pos = aniso_atom
        .filter(|a| a.ref_pos.len() >= atoms.len())
        .map(|a| a.ref_pos.as_slice());
    let xi_ref_i = aniso_ref_pos.map_or(pd.ref_pos[i], |r| r[i]);
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let use_surf = surface_correction == SurfaceCorrection::Energy && aniso_atom.is_some();

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(r0, delta, vj, dim)
        };
        if frac <= 0.0 {
            continue;
        }
        let [dx, dy, dz] = deformed_bond(
            [
                atoms.pos[j][0] - xi_cur[0],
                atoms.pos[j][1] - xi_cur[1],
                atoms.pos[j][2] - xi_cur[2],
            ],
            xi_ref_i,
            pd.ref_pos[j],
            pflags,
            box_size,
        );
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let d_j = resolve_point_direction(directions, aniso_table, j, tj);
        let xi_ref_j = aniso_ref_pos.map_or(pd.ref_pos[j], |r| r[j]);
        let xi_ref = reference_bond_vector(xi_ref_i, xi_ref_j, pflags, box_size);
        let c = aniso_table.micromodulus_ij_dirs(ti, tj, d_i, d_j, xi_ref);
        let g = if use_surf {
            let aa = aniso_atom.expect("checked is_some");
            let inv_r0 = 1.0 / r0;
            let n_ref = [xi_ref[0] * inv_r0, xi_ref[1] * inv_r0, xi_ref[2] * inv_r0];
            bond_surface_factor(aa.surface_correction[i], aa.surface_correction[j], n_ref)
        } else {
            1.0
        };
        let coeff = g * c * s * vi * (frac * vj) / ylen;
        f[0] += coeff * dx;
        f[1] += coeff * dy;
        f[2] += coeff * dz;
    }
    f
}

/// Evaluates the bond-based strain-energy density `W_i` at local point `i`
/// using bare full-volume bonds and no surface correction:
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
    aniso_strain_energy_density_on_point_with_options(
        i,
        atoms,
        pd,
        None,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        0.0,
        PartialVolumeScheme::None,
        SurfaceCorrection::None,
    )
}

/// Evaluates the bond-based strain-energy density `W_i` at local point `i`
/// using an optional per-point direction slice `directions`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_strain_energy_density_on_point_with_directions(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    directions: Option<&[[f64; 3]]>,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
) -> f64 {
    let mut w = 0.0f64;
    let ti = atoms.atom_type[i] as usize;
    let d_i = resolve_point_direction(directions, aniso_table, i, ti);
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
        if r0 <= 0.0 {
            continue;
        }
        let [dx, dy, dz] = deformed_bond(
            [
                atoms.pos[j][0] - xi_cur[0],
                atoms.pos[j][1] - xi_cur[1],
                atoms.pos[j][2] - xi_cur[2],
            ],
            xi_ref_i,
            pd.ref_pos[j],
            pflags,
            box_size,
        );
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let d_j = resolve_point_direction(directions, aniso_table, j, tj);
        let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
        let c = aniso_table.micromodulus_ij_dirs(ti, tj, d_i, d_j, xi_ref);
        let vj = pd.volume[j];
        w += 0.25 * c * s * s * r0 * vj;
    }
    w
}

/// Evaluates the bond-based strain-energy density `W_i` at local point `i`
/// with explicit [`PartialVolumeScheme`] horizon weighting and
/// [`SurfaceCorrection`] options (assuming 3-D cell volumes `V = Δx³`):
///
/// `W_i = (1/4) * sum_j g_ij(n) * c_ij(xi) * s^2 * r0 * w_j * V_j`.
///
/// See [`aniso_strain_energy_density_on_point_with_options_for_dim`] for 1-D
/// and 2-D lattices where `V = Δx^dim`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_strain_energy_density_on_point_with_options(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    surface_correction: SurfaceCorrection,
) -> f64 {
    aniso_strain_energy_density_on_point_with_options_for_dim(
        i,
        atoms,
        pd,
        aniso_atom,
        bond_store,
        aniso_table,
        domain,
        tag_to_index,
        delta,
        partial_volume,
        3,
        surface_correction,
    )
}

/// Evaluates the bond-based strain-energy density `W_i` at local point `i`
/// with explicit [`PartialVolumeScheme`] horizon weighting, lattice dimension
/// `dim` (`1`, `2`, or `3` for `Δx = V^{1/dim}`), and [`SurfaceCorrection`]
/// options:
///
/// `W_i = (1/4) * sum_j g_ij(n) * c_ij(xi) * s^2 * r0 * w_j * V_j`.
#[allow(clippy::too_many_arguments)]
pub fn aniso_strain_energy_density_on_point_with_options_for_dim(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    aniso_atom: Option<&PeriAnisoAtom>,
    bond_store: &BondStore,
    aniso_table: &AnisoMaterialTable,
    domain: &Domain,
    tag_to_index: &HashMap<u32, usize>,
    delta: f64,
    partial_volume: PartialVolumeScheme,
    dim: usize,
    surface_correction: SurfaceCorrection,
) -> f64 {
    let mut w = 0.0f64;
    let ti = atoms.atom_type[i] as usize;
    let directions = aniso_atom.map(|a| a.direction.as_slice());
    let d_i = resolve_point_direction(directions, aniso_table, i, ti);
    let xi_cur = atoms.pos[i];
    let aniso_ref_pos = aniso_atom
        .filter(|a| a.ref_pos.len() >= atoms.len())
        .map(|a| a.ref_pos.as_slice());
    let xi_ref_i = aniso_ref_pos.map_or(pd.ref_pos[i], |r| r[i]);
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let use_surf = surface_correction == SurfaceCorrection::Energy && aniso_atom.is_some();

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(&j) = tag_to_index.get(&bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let vj = pd.volume[j];
        let frac = if partial_volume == PartialVolumeScheme::None {
            1.0
        } else {
            partial_volume.fraction_for_volume(r0, delta, vj, dim)
        };
        if frac <= 0.0 {
            continue;
        }
        let [dx, dy, dz] = deformed_bond(
            [
                atoms.pos[j][0] - xi_cur[0],
                atoms.pos[j][1] - xi_cur[1],
                atoms.pos[j][2] - xi_cur[2],
            ],
            xi_ref_i,
            pd.ref_pos[j],
            pflags,
            box_size,
        );
        let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
        if ylen == 0.0 {
            continue;
        }
        let s = (ylen - r0) / r0;
        let tj = atoms.atom_type[j] as usize;
        let d_j = resolve_point_direction(directions, aniso_table, j, tj);
        let xi_ref_j = aniso_ref_pos.map_or(pd.ref_pos[j], |r| r[j]);
        let xi_ref = reference_bond_vector(xi_ref_i, xi_ref_j, pflags, box_size);
        let c = aniso_table.micromodulus_ij_dirs(ti, tj, d_i, d_j, xi_ref);
        let g = if use_surf {
            let aa = aniso_atom.expect("checked is_some");
            let inv_r0 = 1.0 / r0;
            let n_ref = [xi_ref[0] * inv_r0, xi_ref[1] * inv_r0, xi_ref[2] * inv_r0];
            bond_surface_factor(aa.surface_correction[i], aa.surface_correction[j], n_ref)
        } else {
            1.0
        };
        w += 0.25 * g * c * s * s * r0 * (frac * vj);
    }
    w
}

// ── Family construction & surface correction ─────────────────────────────────

/// Builds the reference family (if one is not already present) using the
/// configured [`PartialVolumeScheme`] search radius, and computes per-point
/// axis-wise energy surface-correction factors when
/// `cfg.surface_correction == SurfaceCorrection::Energy`.
#[allow(clippy::too_many_arguments)]
pub fn build_aniso_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut table: ResMut<PeriMaterialTable>,
    aniso_table: Res<AnisoMaterialTable>,
    cfg: Res<AnisoConfig>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("build_aniso_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_aniso_families");
    let mut aniso_atom = registry.expect_mut::<PeriAnisoAtom>("build_aniso_families");
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reductions in `apply_aniso_energy_surface_correction` and
    // family-count reporting, even when some ranks own zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    table.record_family(cfg.partial_volume, cfg.dim);
    let local_built = if aniso_atom
        .surface_correction
        .iter()
        .take(nlocal)
        .any(|g| g[0] > 0.0)
    {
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

    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let family_preexisting = pd.n0.iter().take(nlocal).any(|&n| n > 0.0);

    let existing_map = if family_preexisting {
        let mut map = HashMap::with_capacity(total);
        for idx in 0..total {
            map.insert(atoms.tag[idx], idx);
        }
        Some(map)
    } else {
        None
    };

    let ntypes = table.materials.len().max(1);
    let mut m_discrete = vec![0.0f64; nlocal];
    let mut probe_w = vec![[0.0f64; 3]; nlocal];
    let mut m_max_by_type = vec![0.0f64; ntypes];
    let mut family_entries = 0u64;

    let mut images = ImageCheck::new(
        &domain,
        delta,
        FamilyQuadrature {
            partial_volume: cfg.partial_volume,
            dim: cfg.dim,
        },
    );
    for i in 0..nlocal {
        aniso_atom.surface_correction[i] = [1.0, 1.0, 1.0];
        if i < aniso_atom.ref_pos.len() {
            aniso_atom.ref_pos[i] = pd.ref_pos[i];
        }
        let search = cfg
            .partial_volume
            .search_radius_for_volume(delta, pd.volume[i], cfg.dim);
        images.visit([0.0; 3], pd.volume[i]);
        let ti = atoms.atom_type[i] as usize;
        if i < aniso_atom.direction.len() && !is_nonzero_dir(aniso_atom.direction[i]) {
            if let Some(mat) = aniso_table.materials.get(ti) {
                aniso_atom.direction[i] = mat.direction;
            }
        }

        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("pre-existing family implies tag map was built");
            let xi_ref_i = pd.ref_pos[i];
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT {
                    continue;
                }
                let Some(&j) = map.get(&bond.partner_tag) else {
                    continue;
                };
                let r0 = bond.r0;
                if r0 <= 0.0 {
                    continue;
                }
                let vj = pd.volume[j];
                let frac = cfg
                    .partial_volume
                    .fraction_for_volume(r0, delta, vj, cfg.dim);
                if frac <= 0.0 {
                    continue;
                }
                family_entries += 1;
                if cfg.surface_correction == SurfaceCorrection::Energy {
                    let xi_ref = reference_bond_vector(xi_ref_i, pd.ref_pos[j], pflags, box_size);
                    let tj = atoms.atom_type[j] as usize;
                    let c = aniso_table.micromodulus_ij(ti, tj, xi_ref);
                    let w_j = frac * vj;
                    m_discrete[i] += r0 * w_j;
                    let inv_r0 = 1.0 / r0;
                    for a in 0..3 {
                        let na = xi_ref[a] * inv_r0;
                        let na2 = na * na;
                        probe_w[i][a] += 0.25 * c * (na2 * na2) * r0 * w_j;
                    }
                }
            }
        } else {
            bond_store.bonds[i].clear();
            scan_aniso_family(
                i,
                &atoms,
                &neighbor,
                &domain,
                &pd,
                &aniso_table,
                &cfg,
                delta,
                search,
                &mut images,
                &mut bond_store.bonds[i],
                &mut m_discrete[i],
                &mut probe_w[i],
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
            family_entries += bond_store.bonds[i].len() as u64;
        }

        if cfg.surface_correction == SurfaceCorrection::Energy {
            let ty = ti.min(ntypes - 1);
            if m_discrete[i] > m_max_by_type[ty] {
                m_max_by_type[ty] = m_discrete[i];
            }
        }
    }
    images.finish(&comm);

    if cfg.surface_correction == SurfaceCorrection::Energy {
        apply_aniso_energy_surface_correction(
            nlocal,
            &atoms,
            &m_discrete,
            &probe_w,
            &mut m_max_by_type,
            ntypes,
            &mut aniso_atom,
            &comm,
        );
    }

    let entries = comm.all_reduce_sum_f64(family_entries as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriAniso: {entries} peridynamic family entries{reused}; partial_volume={:?} surface_correction={:?}",
            cfg.partial_volume, cfg.surface_correction
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_aniso_family(
    i: usize,
    atoms: &Atom,
    neighbor: &Neighbor,
    domain: &Domain,
    pd: &PeriAtom,
    aniso_table: &AnisoMaterialTable,
    cfg: &AnisoConfig,
    delta: f64,
    search: f64,
    images: &mut ImageCheck,
    bonds: &mut Vec<BondEntry>,
    m_discrete_out: &mut f64,
    probe_w_out: &mut [f64; 3],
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
    let ti = atoms.atom_type[i] as usize;
    let compute_probes = cfg.surface_correction == SurfaceCorrection::Energy;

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
            let mut d = [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
            ];
            for k in 0..3 {
                if pflags[k] && box_size[k] > 0.0 {
                    d[k] -= box_size[k] * (d[k] / box_size[k]).round();
                }
            }
            let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
            if r2 <= 0.0 || r2 > search_sq {
                continue;
            }
            images.visit(d, pd.volume[j]);
            let r0 = r2.sqrt();
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            if compute_probes {
                let vj = pd.volume[j];
                let frac = cfg
                    .partial_volume
                    .fraction_for_volume(r0, delta, vj, cfg.dim);
                if frac > 0.0 {
                    let tj = atoms.atom_type[j] as usize;
                    let c = aniso_table.micromodulus_ij(ti, tj, d);
                    let w_j = frac * vj;
                    *m_discrete_out += r0 * w_j;
                    let inv_r0 = 1.0 / r0;
                    for a in 0..3 {
                        let na = d[a] * inv_r0;
                        let na2 = na * na;
                        probe_w_out[a] += 0.25 * c * (na2 * na2) * r0 * w_j;
                    }
                }
            }
        }
    }
}

/// Computes discrete-bulk axis-wise surface-correction factors
/// `g_i[a] = W_bulk[a] / W_i[a]` for each local point `i`, using points whose
/// geometric weighted volume is within [`INTERIOR_SLACK`] of the global
/// per-type maximum as the discrete-bulk reference.
#[allow(clippy::too_many_arguments)]
fn apply_aniso_energy_surface_correction(
    nlocal: usize,
    atoms: &Atom,
    m_discrete: &[f64],
    probe_w: &[[f64; 3]],
    m_max_by_type: &mut [f64],
    ntypes: usize,
    aniso_atom: &mut PeriAnisoAtom,
    comm: &CommResource,
) {
    for m_max in m_max_by_type.iter_mut().take(ntypes) {
        *m_max = -comm.all_reduce_min_f64(-*m_max);
    }

    let mut w_sum = vec![[0.0f64; 3]; ntypes];
    let mut count = vec![0.0f64; ntypes];
    for i in 0..nlocal {
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        let m_max = m_max_by_type[ty];
        if m_max <= 0.0 {
            continue;
        }
        if m_discrete[i] >= (1.0 - INTERIOR_SLACK) * m_max {
            for a in 0..3 {
                w_sum[ty][a] += probe_w[i][a];
            }
            count[ty] += 1.0;
        }
    }

    for (ws, cnt) in w_sum.iter_mut().zip(count.iter_mut()).take(ntypes) {
        for elem in ws.iter_mut() {
            *elem = comm.all_reduce_sum_f64(*elem);
        }
        *cnt = comm.all_reduce_sum_f64(*cnt);
    }

    for (i, &pw) in probe_w.iter().enumerate().take(nlocal) {
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        if count[ty] <= 0.0 {
            continue;
        }
        let mut g = [1.0f64; 3];
        for ((g_a, &ws_a), &pw_a) in g.iter_mut().zip(w_sum[ty].iter()).zip(pw.iter()) {
            let w_ref = ws_a / count[ty];
            if pw_a > 0.0 && w_ref > 0.0 {
                *g_a = w_ref / pw_a;
            }
        }
        aniso_atom.surface_correction[i] = g;
    }
}

// ── Systems ──────────────────────────────────────────────────────────────────

/// Update system: forwards per-point [`PeriAnisoAtom::surface_correction`]
/// factors to ghost rows after [`build_aniso_families`], so bonds crossing
/// periodic or rank boundaries see valid partner factors on step 0. It is a
/// no-op when there are no ghost atoms.
pub fn aniso_ghost_sync(
    comm: Res<CommResource>,
    config: Res<CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Setup system: populates [`AnisoMaterialTable`] from [`AnisoConfig`] and
/// [`PeriMaterialTable`].
pub fn init_aniso_material_table(
    cfg: Res<AnisoConfig>,
    table: Res<PeriMaterialTable>,
    mut aniso_table: ResMut<AnisoMaterialTable>,
) {
    *aniso_table = AnisoMaterialTable::from_config(&cfg, &table);
}

/// Idempotent helper system: fills any unset (`[0, 0, 0]`) entries in
/// [`PeriAnisoAtom::direction`] from [`AnisoMaterialTable`] and copies
/// `PeriAtom::ref_pos` into [`PeriAnisoAtom::ref_pos`].
pub fn init_aniso_directions(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    aniso_table: Res<AnisoMaterialTable>,
) {
    let pd = registry.expect::<PeriAtom>("init_aniso_directions");
    let mut aniso_atom = registry.expect_mut::<PeriAnisoAtom>("init_aniso_directions");
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        if i < aniso_atom.ref_pos.len() {
            aniso_atom.ref_pos[i] = pd.ref_pos[i];
        }
        if i < aniso_atom.direction.len() && !is_nonzero_dir(aniso_atom.direction[i]) {
            let ti = atoms.atom_type[i] as usize;
            if let Some(mat) = aniso_table.materials.get(ti) {
                aniso_atom.direction[i] = mat.direction;
            }
        }
    }
}

/// Alias for [`aniso_ghost_sync`]: forwards `PeriAnisoAtom` columns (`ref_pos`,
/// `direction`, `surface_correction`) and positions to ghost atoms.
pub fn aniso_direction_ghost_sync(
    comm: Res<CommResource>,
    config: Res<CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    aniso_ghost_sync(comm, config, topo, atoms, registry, buffers);
}

/// Force system: accumulates the anisotropic bond-based PD force on every local
/// point and updates its damage, breaking bonds that exceed the critical
/// stretch. Honours [`AnisoConfig::partial_volume`],
/// [`AnisoConfig::surface_correction`], and per-point [`PeriAnisoAtom::direction`].
pub fn aniso_bond_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    aniso_table: Res<AnisoMaterialTable>,
    cfg: Res<AnisoConfig>,
    domain: Res<Domain>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("aniso_bond_force");
    let mut pd = registry.expect_mut::<PeriAtom>("aniso_bond_force");
    let aniso_atom = registry.expect::<PeriAnisoAtom>("aniso_bond_force");

    let nlocal = atoms.nlocal() as usize;
    let ntotal = atoms.len();
    if bond_store.bonds.len() < nlocal {
        return;
    }

    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let use_surf = cfg.surface_correction == SurfaceCorrection::Energy;
    let directions = Some(aniso_atom.direction.as_slice());
    let aniso_ref_pos = (aniso_atom.ref_pos.len() >= ntotal).then_some(aniso_atom.ref_pos.as_slice());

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
        let d_i = resolve_point_direction(directions, &aniso_table, i, ti);
        let xi_cur = atoms.pos[i];
        let xi_ref_i = aniso_ref_pos.map_or(pd.ref_pos[i], |r| r[i]);

        let mut f = [0.0f64; 3];
        let mut nbroken = 0.0f64;

        for bond in &mut bond_store.bonds[i] {
            if bond.bond_type == BOND_BROKEN {
                nbroken += 1.0;
                continue;
            }
            let partner_tag = bond.partner_tag;
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }

            let j = match tag_to_index.get(&partner_tag) {
                Some(&j) => j,
                None => continue,
            };

            let vj = pd.volume[j];
            let frac = if cfg.partial_volume == PartialVolumeScheme::None {
                1.0
            } else {
                cfg.partial_volume
                    .fraction_for_volume(r0, delta, vj, cfg.dim)
            };
            if frac <= 0.0 {
                continue;
            }

            let [dx, dy, dz] = deformed_bond(
                [
                    atoms.pos[j][0] - xi_cur[0],
                    atoms.pos[j][1] - xi_cur[1],
                    atoms.pos[j][2] - xi_cur[2],
                ],
                xi_ref_i,
                pd.ref_pos[j],
                pflags,
                box_size,
            );
            let ylen = (dx * dx + dy * dy + dz * dz).sqrt();
            if ylen == 0.0 {
                continue;
            }
            let s = (ylen - r0) / r0;

            let tj = atoms.atom_type[j] as usize;
            if s > table.critical_stretch_ij(ti, tj) {
                bond.bond_type = BOND_BROKEN;
                nbroken += 1.0;
                continue;
            }

            let d_j = resolve_point_direction(directions, &aniso_table, j, tj);
            let xi_ref_j = aniso_ref_pos.map_or(pd.ref_pos[j], |r| r[j]);
            let xi_ref = reference_bond_vector(xi_ref_i, xi_ref_j, pflags, box_size);
            let c = aniso_table.micromodulus_ij_dirs(ti, tj, d_i, d_j, xi_ref);
            let g = if use_surf {
                let inv_r0 = 1.0 / r0;
                let n_ref = [xi_ref[0] * inv_r0, xi_ref[1] * inv_r0, xi_ref[2] * inv_r0];
                bond_surface_factor(
                    aniso_atom.surface_correction[i],
                    aniso_atom.surface_correction[j],
                    n_ref,
                )
            } else {
                1.0
            };
            let coeff = g * c * s * vi * (frac * vj) / ylen;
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

/// Loads `[peri_aniso]`, resolves [`AnisoMaterialTable`], registers
/// [`PeriAnisoAtom`], and builds the reference-configuration bond family (with
/// optional partial-volume horizon weighting and energy surface correction) —
/// without registering the force system.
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
[peri_aniso]
partial_volume = "none"
surface_correction = "none""#,
        )
    }

    fn build(&self, app: &mut App) {
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        register_atom_data!(app, PeriAnisoAtom::new());
        let cfg = Config::load::<AnisoConfig>(app, "peri_aniso");
        soil_peri_atom::declare_dimension(app, "peri_aniso", cfg.dim);
        app.add_resource(AnisoMaterialTable::default());
        app.add_setup_system(init_aniso_material_table, ScheduleSetupSet::Setup);
        app.add_update_system(
            build_aniso_families.label("peri_aniso_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            aniso_ghost_sync
                .after("peri_aniso_build_families")
                .label("peri_aniso_ghost_sync"),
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
        let dim = app.get_resource_ref::<AnisoConfig>().map_or(3, |c| c.dim);
        soil_peri_atom::declare_mechanics(app, "peri_aniso", dim);
        app.add_update_system(aniso_bond_force, ParticleSimScheduleSet::Force);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use soil_peri_atom::{PeriMaterialDef, PondConfig};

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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
        };
        let _ = AnisoMaterialTable::from_config(&cfg, &table);
    }

    #[test]
    fn bond_surface_factor_invariants() {
        let one = [1.0, 1.0, 1.0];
        let n = normalise([1.0, -2.0, 3.0]).unwrap();
        assert!((bond_surface_factor(one, one, n) - 1.0).abs() < 1e-15);

        // Uninitialised fallback returns 1.0
        assert!((bond_surface_factor([0.0, 0.0, 0.0], one, n) - 1.0).abs() < 1e-15);

        let g_i = [1.8, 2.0, 1.6];
        let g_j = [1.2, 1.4, 1.0];
        let hx = 2.0 * 1.8 * 1.2 / (1.8 + 1.2);
        let hy = 2.0 * 2.0 * 1.4 / (2.0 + 1.4);
        let hz = 2.0 * 1.6 * 1.0 / (1.6 + 1.0);
        // Axis alignment recovers harmonic mean along each coordinate axis
        assert!((bond_surface_factor(g_i, g_j, [1.0, 0.0, 0.0]) - hx).abs() < 1e-15);
        assert!((bond_surface_factor(g_i, g_j, [0.0, 1.0, 0.0]) - hy).abs() < 1e-15);
        assert!((bond_surface_factor(g_i, g_j, [0.0, 0.0, 1.0]) - hz).abs() < 1e-15);

        // Pairwise symmetry (Newton's third law): g_ij(n) == g_ji(-n)
        let neg_n = [-n[0], -n[1], -n[2]];
        let g_ij = bond_surface_factor(g_i, g_j, n);
        let g_ji = bond_surface_factor(g_j, g_i, neg_n);
        assert!((g_ij - g_ji).abs() < 1e-15);
        assert!(g_ij >= hz && g_ij <= hy);
    }

    #[test]
    fn aniso_config_defaults_are_backward_compatible() {
        let cfg = AnisoConfig::default();
        assert_eq!(cfg.partial_volume, PartialVolumeScheme::None);
        assert_eq!(cfg.surface_correction, SurfaceCorrection::None);
        assert_eq!(cfg.dim, 3);

        let load = |toml_str: &str| -> AnisoConfig {
            let mut app = App::new();
            app.add_resource(Config::from_str(toml_str));
            Config::load::<AnisoConfig>(&mut app, "peri_aniso")
        };

        let c1 = load("[peri_aniso]\npartial_volume = \"linear\"\ndim = 1\n");
        assert_eq!(c1.partial_volume, PartialVolumeScheme::Linear);
        assert_eq!(c1.dim, 1);

        let c2 = load("[peri_aniso]\npartial_volume = \"linear\"\ndim = \"2d\"\n");
        assert_eq!(c2.partial_volume, PartialVolumeScheme::Linear);
        assert_eq!(c2.dim, 2);
    }

    pub(crate) fn aniso_plugin_partial_volume_linear_is_dim_aware_in_1d_and_2d() {
        use std::sync::{Arc, Mutex};

        let dx = 1.0e-3;
        let delta = 2.2 * dx; // exact linear straddle at r = 2*dx (frac = 0.7), excludes r = 3*dx.
        let eps = 1.0e-3;

        for dim in [1usize, 2usize] {
            let max_y = if dim == 1 { dx } else { 7.0 * dx };
            let toml_str = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.02
z_low = -0.01
z_high = 0.01
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.5
bin_size = 0.004
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 3.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.007, {max_y}, {dx}]
spacing = {dx}
dim = {dim}

[peri_aniso]
partial_volume = "linear"
surface_correction = "none"
dim = {dim}

[[peri_aniso.materials]]
material = "solid"
direction = [1.0, 0.0, 0.0]
law = "isotropic"

[run]
steps = 1
dt = 1.0e-9
"#
            );

            let mut app = App::new();
            app.add_resource(Config::from_str(&toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::GroupPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(soil_peri_atom::PeriLatticePlugin);
            if dim == 1 {
                app.add_plugins(PeriAnisoDataPlugin);
                app.add_update_system(aniso_bond_force, ParticleSimScheduleSet::Force);
            } else {
                app.add_plugins(PeriAnisoPlugin);
            }

            app.add_update_system(
                move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("strain");
                    for i in 0..atoms.nlocal() as usize {
                        atoms.pos[i][0] = ((1.0 + eps) * pd.ref_pos[i][0]) as soil_core::Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as soil_core::Real;
                        atoms.pos[i][2] = pd.ref_pos[i][2] as soil_core::Real;
                    }
                },
                ParticleSimScheduleSet::PreForce,
            );

            let out = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));
            let sink = Arc::clone(&out);
            app.add_update_system(
                move |atoms: Res<Atom>,
                      registry: Res<AtomDataRegistry>,
                      table: Res<PeriMaterialTable>,
                      aniso_table: Res<AnisoMaterialTable>,
                      cfg: Res<AnisoConfig>,
                      domain: Res<Domain>| {
                    let pd = registry.expect::<PeriAtom>("check");
                    let aniso_atom = registry.expect::<PeriAnisoAtom>("check");
                    let bonds = registry.expect::<BondStore>("check");
                    let nlocal = atoms.nlocal() as usize;
                    let mut tag_map = HashMap::with_capacity(atoms.len());
                    for idx in 0..atoms.len() {
                        tag_map.insert(atoms.tag[idx], idx);
                    }
                    let target = if dim == 1 {
                        [3.5 * dx, 0.5 * dx, 0.5 * dx]
                    } else {
                        [3.5 * dx, 3.5 * dx, 0.5 * dx]
                    };
                    let mut best_i = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (i, rp) in pd.ref_pos[..nlocal].iter().enumerate() {
                        let d2 = (0..3)
                            .map(|a| (rp[a] - target[a]).powi(2))
                            .sum::<f64>();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_i = i;
                        }
                    }
                    let sig = crate::diagnostics::aniso_virial_stress_on_point_with_options_for_dim(
                        best_i,
                        &atoms,
                        &pd,
                        Some(&aniso_atom),
                        &bonds,
                        &aniso_table,
                        &domain,
                        &tag_map,
                        table.horizon,
                        cfg.partial_volume,
                        cfg.dim,
                        cfg.surface_correction,
                    );
                    let f = atoms.force[best_i];
                    let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    *sink.lock().unwrap() = (bonds.bonds[best_i].len(), sig[0][0], fmag);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let (nbonds, s_xx, fmag) = *out.lock().unwrap();
            let c = 18.0 * (2.0 * 3.0e9 / 3.0) / (std::f64::consts::PI * delta.powi(4));
            let vol = soil_peri_atom::lattice_cell_volume(dx, dim as u8);
            let f_scale = c * eps * vol * vol;
            assert!(
                fmag <= 1.0e-12 * f_scale,
                "dim={dim}: interior force must vanish, got {fmag:.3e} vs scale {f_scale:.3e}"
            );
            if dim == 1 {
                assert_eq!(nbonds, 4, "1-D aniso family must have exactly 4 bonds");
                let expected_sxx = c * eps * dx * (1.0 * dx + 0.7 * (2.0 * dx));
                let rel_err = (s_xx - expected_sxx).abs() / expected_sxx;
                assert!(
                    rel_err < 1.0e-12,
                    "1-D aniso virial stress mismatch: got {s_xx}, expected {expected_sxx}, rel_err={rel_err:.3e}"
                );
            } else {
                assert_eq!(nbonds, 20, "2-D aniso family must have exactly 20 bonds");
                assert!(s_xx > 0.0, "2-D tensile stress must be positive");
            }
        }
    }

    #[test]
    fn peri_aniso_data_plugin_skips_duplicate_bond_plugin() {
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
        app.add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_core::BondPlugin)
            .add_plugins(PeriAnisoDataPlugin);

        let registry = app
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry registered");
        assert!(registry.get::<BondStore>().is_some());
        assert!(registry.get::<PeriAnisoAtom>().is_some());
    }
}
