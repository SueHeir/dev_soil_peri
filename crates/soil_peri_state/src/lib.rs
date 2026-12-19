//! # soil_peri_state — Ordinary state-based peridynamics (linear peridynamic solid)
//!
//! The second peridynamic tier in dev_soil_peri. Where `soil_peri_bond` carries a
//! *pairwise* bond force and is therefore locked to Poisson's ratio ν = ¼, this
//! crate implements the **ordinary state-based** constitutive model of Silling,
//! Epton, Weckner, Xu & Askari, *Peridynamic States and Constitutive Modeling*,
//! Journal of Elasticity **88** (2007) 151–184 (doi:10.1007/s10659-007-9125-1) —
//! the **linear peridynamic solid** (LPS). A point's force state depends on the
//! deformation of its *whole family*, not on one bond at a time, which buys an
//! independent bulk and shear modulus and so **any** ν in (−1, ½).
//!
//! ## The model
//!
//! With reference bond `ξ = x′ − x`, relative displacement `η`, bond extension
//! `e = |ξ+η| − |ξ|` and influence function `ω(|ξ|)`:
//!
//! ```text
//! weighted volume   m   = ∫_H ω(|ξ|) |ξ|²  dV_ξ
//! dilatation        θ   = (3/m) ∫_H ω(|ξ|) |ξ| e  dV_ξ
//! deviatoric ext.   e^d = e − θ|ξ|/3
//! force state       t   = ω(|ξ|) [ 3K (θ/m) |ξ|  +  (15μ/m) e^d ]
//!                       = ω(|ξ|) [ (3K − 5μ)(θ/m)|ξ|  +  (15μ/m) e ]
//! ```
//!
//! and the force on point `i`, for an *ordinary* material (force parallel to the
//! deformed bond direction `M`), is
//!
//! ```text
//! F_i = V_i Σ_j ( t_ij + t_ji ) M_ij  V_j
//! ```
//!
//! where `t_ij` is built from `i`'s own `θ_i`, `m_i` and material constants and
//! `t_ji` from `j`'s. Both endpoints see the same `|ξ|` and the same `e`.
//!
//! ## Reduction to the bond-based model
//!
//! At ν = ¼ one has `K = 2E/3`, `μ = 2E/5`, so `3K − 5μ = 2E − 2E = 0`: the
//! dilatation drops out and `t = (15μ/m) ω e`. Choosing the influence function
//! `ω(|ξ|) = 1/|ξ|` makes `m = ∫_H |ξ| dV_ξ = πδ⁴`, hence
//!
//! ```text
//! t_ij + t_ji = 2 · 15μ e / (πδ⁴ |ξ|) = (18 K_bb / (πδ⁴)) · s  = c · s
//! ```
//!
//! with `s = e/|ξ|` and `c = 18K_bb/(πδ⁴)`, `K_bb = 2E/3` — *exactly* the
//! constant-micromodulus bond-based force of `soil_peri_bond`. That identity is
//! the regression gate in `examples/st_bond_based_equivalence`, and it holds
//! pointwise, including at free surfaces, when
//! `weighted_volume = "analytic"` (so that `m` is `πδ⁴` rather than the
//! truncated discrete sum).
//!
//! ## Quadrature treatments
//!
//! | option | meaning |
//! |---|---|
//! | [`InfluenceFn`] | `constant` (ω = 1), `inverse_length` (ω = 1/\|ξ\|, the bond-based-equivalent choice), `linear_decay` (ω = 1 − \|ξ\|/δ) |
//! | [`PartialVolumeScheme`] | `none`, or `linear` — the one-point partial-volume weight `(δ + Δx/2 − r)/Δx` on cells straddling the horizon (Seleson 2014) |
//! | [`WeightedVolumeMode`] | `discrete` (m from the same truncated family sum used for θ) or `analytic` (m from the closed-form integral) |
//! | [`SurfaceCorrection`] | `none`, `energy` (scalar strain-energy-density factors from isotropic and shear probes), or `directional` (variational 3×3 axis-wise bond-weight correction restoring `Σ ω g_i(n) ξ_a² w_j V_j = m_bulk / 3` at free surfaces) |
//!
//! ### Surface correction, and the reference it corrects *to*
//!
//! The strain-energy-density method (Madenci & Oterkus 2014 §4.3; Le & Bobaru,
//! *Comput. Mech.* **61** (2018) 499) applies a homogeneous probe deformation,
//! compares the point's peridynamic strain-energy density with a reference
//! value, and scales the constitutive coefficients by the ratio, pair-averaged
//! over the bond.
//!
//! This implementation deliberately takes the reference to be the **discrete
//! bulk** value — the probe energy of a point whose family is complete on the
//! same lattice — not the classical continuum value. Using the continuum value
//! would fold the one-point quadrature error of the *bulk* operator into the
//! surface factor, which would silently repair the very error the moduli and
//! convergence gates are measuring. With this choice `g ≡ 1` in the interior by
//! construction and `g > 1` only where the family is truncated.
//!
//! Note a consequence of the discrete weighted volume: with
//! `weighted_volume = "discrete"`, `θ` is *exact* for any homogeneous isotropic
//! strain at every point, truncated family or not, because the same truncated
//! sum appears in `m` and in `θ`. The dilatational surface factor is then
//! identically 1 and only the deviatoric part needs correcting. The gate
//! `examples/st_moduli_recovery` reports this.
//!
//! ## MPI status
//!
//! A state-based material needs each point's *neighbours'* `θ`, `m` and
//! surface-correction factors, so one extra forward ghost exchange is required
//! per step, between the dilatation pass and the force pass. [`PeriStatePlugin`]
//! registers [`state_ghost_sync`] in `PreForce` (after [`state_dilatation`]),
//! [`PeriStateDataPlugin`] runs [`state_ghost_sync`] right after
//! [`build_state_families`] so ghost rows receive `m` and surface factors on
//! step 0, and every neighbour-read column of [`PeriStateAtom`] (`theta`,
//! `weighted_volume`, `intact_weighted_volume`, `surface_dilatation`,
//! `surface_deviatoric`, `surface_directional`, `thermal_stretch`) is marked
//! `#[forward]`.
//! Multi-rank decomposition invariance (`1×1×1`, `2×1×1`, `2×2×1`) for both
//! `discrete` and `analytic` weighted-volume modes with energy surface
//! correction is verified by `examples/pd_state_mpi_invariance` (see
//! `examples/VERIFICATION.md`).
//!
//! ## Fracture and damage
//!
//! Ordinary state-based critical-stretch bond breakage runs in [`state_dilatation`]
//! (via [`update_state_bonds_and_dilatation_in_domain`]) using an allocation-free
//! SoA bond loop:
//!
//! ```text
//! stretch            = (|y_j − y_i| − r₀) / r₀
//! thermal_stretch    = ½ (ε_th,i + ε_th,j)
//! mechanical_stretch = stretch − thermal_stretch
//! ```
//!
//! When `mechanical_stretch > s₀` (`PeriMaterialTable::critical_stretch_ij`),
//! the bond is irreversibly marked [`BOND_BROKEN`]. Materials with neither
//! `critical_stretch` nor `fracture_energy` configured have `s₀ = ∞` and remain
//! purely elastic. Local damage `PeriAtom::damage[i]` is updated to the broken
//! bond fraction `n_broken / n₀`, `PeriStateAtom::intact_weighted_volume[i]`
//! tracks the surviving discrete weighted volume, and
//! [`DamageWeightedVolume`] controls whether `PeriStateAtom::weighted_volume[i]`
//! stays at its reference value (`reference`, default) or is recomputed from
//! surviving intact bonds (`current`, with a `min_weighted_volume_ratio` guard).
//!
//! ## TOML configuration
//!
//! ```toml
//! [peri_state]
//! influence = "inverse_length"       # constant | inverse_length | linear_decay
//! partial_volume = "linear"          # none | linear
//! weighted_volume = "discrete"       # discrete | analytic
//! surface_correction = "energy"      # none | energy | directional
//! damage_weighted_volume = "reference" # reference | current
//! min_weighted_volume_ratio = 0.05   # guard for damage_weighted_volume = "current"
//!
//! [[dev_soil_peri.materials]]
//! name = "steel"
//! youngs_mod = 200.0e9
//! poisson_ratio = 0.3            # the whole point of this tier
//! density = 7850.0
//! ```

pub mod griffith;
pub use griffith::{
    griffith_energy_check, griffith_energy_check_material, griffith_energy_local,
    GriffithEnergyReport, GriffithPatch,
};

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_derive::AtomData;

use soil_peri_atom::{PeriAtom, PeriMaterialTable};
pub use soil_peri_atom::{cell_spacing, cell_spacing_for_dim, PartialVolumeScheme};
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore, CommBuffers,
    CommResource, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet,
};

/// `bond_type` value of a bond that participates in the state-based force.
/// Matches `soil_peri_bond::BOND_INTACT`, so a family built or carved by the
/// bond-based tier is interpreted identically here.
pub const BOND_INTACT: u32 = 0;

/// `bond_type` value marking a broken bond (set in place when the bond fails).
/// Matches `soil_peri_bond::BOND_BROKEN`.
pub const BOND_BROKEN: u32 = 1;

/// Default minimum intact-to-reference weighted-volume ratio in
/// [`DamageWeightedVolume::Current`] mode before a point's active weighted
/// volume is zeroed to prevent a `1/m` singularity.
const DEFAULT_MIN_WEIGHTED_VOLUME_RATIO: f64 = 0.05;

fn default_min_weighted_volume_ratio() -> f64 {
    DEFAULT_MIN_WEIGHTED_VOLUME_RATIO
}

/// Relative slack used to decide which points count as "family complete" when
/// forming the discrete-bulk surface-correction reference.
const INTERIOR_SLACK: f64 = 1.0e-9;

// ── Configuration ─────────────────────────────────────────────────────────────

/// Influence (weight) function ω(|ξ|) of the linear peridynamic solid.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum InfluenceFn {
    /// ω = 1. Weighted volume `m = 4πδ⁵/5`.
    Constant,
    /// ω = 1/|ξ|. Weighted volume `m = πδ⁴`. This is the choice under which the
    /// LPS reduces exactly to the constant-micromodulus bond-based model at
    /// ν = ¼, and is the default for that reason.
    #[default]
    InverseLength,
    /// ω = 1 − |ξ|/δ (clamped at 0). Weighted volume `m = 2πδ⁵/15`.
    LinearDecay,
}

impl InfluenceFn {
    /// ω(r) for a bond of reference length `r` under horizon `delta`.
    #[inline]
    pub fn omega(self, r: f64, delta: f64) -> f64 {
        match self {
            InfluenceFn::Constant => 1.0,
            InfluenceFn::InverseLength => {
                if r > 0.0 {
                    1.0 / r
                } else {
                    0.0
                }
            }
            InfluenceFn::LinearDecay => {
                if delta > 0.0 {
                    (1.0 - r / delta).max(0.0)
                } else {
                    0.0
                }
            }
        }
    }

    /// Closed-form weighted volume `m = ∫_H ω(|ξ|)|ξ|² dV_ξ` over the full
    /// 3-D horizon sphere of radius `delta`.
    #[inline]
    pub fn analytic_weighted_volume(self, delta: f64) -> f64 {
        let pi = std::f64::consts::PI;
        match self {
            // ∫₀^δ r² · 4πr² dr = 4πδ⁵/5
            InfluenceFn::Constant => 4.0 * pi * delta.powi(5) / 5.0,
            // ∫₀^δ (1/r) r² · 4πr² dr = πδ⁴
            InfluenceFn::InverseLength => pi * delta.powi(4),
            // ∫₀^δ (1 − r/δ) r² · 4πr² dr = 4πδ⁵(1/5 − 1/6) = 2πδ⁵/15
            InfluenceFn::LinearDecay => 2.0 * pi * delta.powi(5) / 15.0,
        }
    }

    /// Continuum Griffith coefficient `C_ω` relating critical stretch `s₀` and
    /// 3-D fracture energy `G₀ = C_ω K δ s₀²` under uniform isotropic stretch.
    ///
    /// Derived by integrating the pairwise LPS bond energy `(9K/m) ω(r) r² s₀²`
    /// over all bonds crossing a unit crack plane:
    /// - `InverseLength` (`ω = 1/r`): `9/5` (matches Silling & Askari 2005)
    /// - `Constant` (`ω = 1`): `15/8`
    /// - `LinearDecay` (`ω = 1 − r/δ`): `45/28`
    #[inline]
    pub fn griffith_factor(self) -> f64 {
        match self {
            InfluenceFn::Constant => 15.0 / 8.0,
            InfluenceFn::InverseLength => 9.0 / 5.0,
            InfluenceFn::LinearDecay => 45.0 / 28.0,
        }
    }
}

/// 3-D ordinary state-based LPS critical stretch `s₀` from fracture energy
/// `G₀` [J/m²], bulk modulus `K` \[Pa\], horizon `delta` \[m\], and influence
/// function `influence`:
///
/// `s₀ = sqrt(G₀ / (C_ω K δ))`
///
/// where `C_ω = influence.griffith_factor()` (`9/5` for `InverseLength`,
/// giving `s₀ = sqrt(5 G₀ / (9 K δ))` with the material's actual bulk modulus `K`).
#[inline]
pub fn lps_critical_stretch(
    fracture_energy: f64,
    bulk_modulus: f64,
    delta: f64,
    influence: InfluenceFn,
) -> f64 {
    let denom = influence.griffith_factor() * bulk_modulus * delta;
    if fracture_energy <= 0.0 || denom <= 0.0 {
        0.0
    } else {
        (fracture_energy / denom).sqrt()
    }
}

/// Inverse of [`lps_critical_stretch`]: continuum 3-D LPS fracture energy
/// `G₀ = C_ω K δ s₀²` [J/m²].
#[inline]
pub fn lps_fracture_energy(
    critical_stretch: f64,
    bulk_modulus: f64,
    delta: f64,
    influence: InfluenceFn,
) -> f64 {
    influence.griffith_factor() * bulk_modulus * delta * critical_stretch * critical_stretch
}

/// Mechanical (stress- and fracture-producing) bond stretch:
///
/// `s_mech = (y − r₀) / r₀ − ½ (ε_th,i + ε_th,j)`
///
/// Symmetric in `(i, j)`. Under stress-free uniform thermal expansion
/// (`(y − r₀)/r₀ = ε_th`), `s_mech = 0`.
#[inline]
pub fn mechanical_bond_stretch(
    y: f64,
    r0: f64,
    thermal_stretch_i: f64,
    thermal_stretch_j: f64,
) -> f64 {
    (y - r0) / r0 - 0.5 * (thermal_stretch_i + thermal_stretch_j)
}

/// Which weighted volume `m` the constitutive model divides by.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum WeightedVolumeMode {
    /// `m_i = Σ_j ω(r₀) r₀² w_j V_j` over the point's actual family. Standard
    /// implementation practice; makes `θ` exact for homogeneous isotropic
    /// strain at every point, truncated family or not.
    #[default]
    Discrete,
    /// `m = ∫_H ω|ξ|² dV`, the closed form, for every point. Required for the
    /// exact pointwise reduction to the bond-based model.
    Analytic,
}

/// Free-surface treatment.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceCorrection {
    /// No correction: points near a free surface are softer than the bulk.
    None,
    /// Strain-energy-density correction factors from reference probe
    /// deformations, pair-averaged over each bond. See the crate docs for the
    /// reference value this corrects *to*.
    #[default]
    Energy,
    /// Variational directional bond-weight surface correction.
    ///
    /// For each point `i`, solves the 3×3 linear system
    /// `Σ_j ω(r₀) (c_x n_x² + c_y n_y² + c_z n_z²) ξ_a² w_j V_j = m_bulk / 3`
    /// (`a ∈ {x, y, z}`) against the discrete-bulk weighted volume `m_bulk`.
    /// Each bond of point `i` then carries the direction-dependent factor
    /// `g_i(n) = c_i · (n_x², n_y², n_z²)` in both dilatation and force state,
    /// eliminating the lateral-skin axial over-stiffening of truncated
    /// `weighted_volume = "discrete"` families while remaining identically
    /// `[1, 1, 1]` in the interior, strictly variational, and pairwise
    /// symmetric.
    Directional,
}

/// How the active weighted volume `m` responds as bonds break.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum DamageWeightedVolume {
    /// Hold `weighted_volume` at its undamaged reference value `m_0` as bonds
    /// break (PDLAMMPS / Peridigm convention). Unconditionally CFL-stable
    /// during fracture and preserves exact reduction to `soil_peri_bond` at ν = ¼.
    #[default]
    Reference,
    /// Recompute `weighted_volume` over surviving intact bonds each step when
    /// `weighted_volume = "discrete"` (Silling et al. 2007 dynamic-influence
    /// convention). Points whose intact weighted volume falls below
    /// `min_weighted_volume_ratio * ref_weighted_volume` have their active
    /// `weighted_volume` zeroed to avoid a `1/m` singularity.
    Current,
}

/// The `[peri_state]` configuration section.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct StateConfig {
    /// Influence function ω(|ξ|).
    #[serde(default)]
    pub influence: InfluenceFn,
    /// Partial-volume treatment at the horizon.
    #[serde(default)]
    pub partial_volume: PartialVolumeScheme,
    /// Discrete or analytic weighted volume.
    #[serde(default)]
    pub weighted_volume: WeightedVolumeMode,
    /// Free-surface treatment.
    #[serde(default)]
    pub surface_correction: SurfaceCorrection,
    /// Spatial dimension `dim` (`1`, `2`, or `3`; default `3`) used to recover
    /// cell spacing `dx = V^{1/dim}` from per-point cell volume `V` when
    /// `partial_volume = "linear"`.
    #[serde(
        default = "soil_peri_atom::default_dim",
        deserialize_with = "soil_peri_atom::deserialize_dim"
    )]
    pub dim: usize,
    /// How `weighted_volume` is updated as bonds break.
    #[serde(default)]
    pub damage_weighted_volume: DamageWeightedVolume,
    /// Minimum ratio `intact_weighted_volume / ref_weighted_volume` below
    /// which `weighted_volume` is zeroed in [`DamageWeightedVolume::Current`]
    /// mode (default `0.05`).
    #[serde(default = "default_min_weighted_volume_ratio")]
    pub min_weighted_volume_ratio: f64,
}

impl Default for StateConfig {
    fn default() -> Self {
        Self {
            influence: InfluenceFn::default(),
            partial_volume: PartialVolumeScheme::default(),
            weighted_volume: WeightedVolumeMode::default(),
            surface_correction: SurfaceCorrection::default(),
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::default(),
            min_weighted_volume_ratio: DEFAULT_MIN_WEIGHTED_VOLUME_RATIO,
        }
    }
}

// ── Per-point state ───────────────────────────────────────────────────────────

/// Per-point state-based peridynamic data, registered as a SOIL [`AtomData`]
/// column.
///
/// Columns marked `#[forward]` are synchronised to ghost rows by
/// [`state_ghost_sync`] each step, between the breakage/dilatation pass and
/// the force pass.
#[derive(AtomData)]
pub struct PeriStateAtom {
    /// Dilatation θ of the point in the current configuration.
    #[forward]
    pub theta: Vec<f64>,
    /// Active weighted volume `m` of the point (discrete or analytic, per
    /// [`WeightedVolumeMode`] and [`DamageWeightedVolume`]). Zero means
    /// "no usable family".
    #[forward]
    pub weighted_volume: Vec<f64>,
    /// Undamaged reference weighted volume `m_0` set when the family is built.
    pub ref_weighted_volume: Vec<f64>,
    /// Current discrete weighted volume summed over surviving intact bonds.
    #[forward]
    pub intact_weighted_volume: Vec<f64>,
    /// Dilatational surface-correction factor (1 = no correction).
    #[forward]
    pub surface_dilatation: Vec<f64>,
    /// Deviatoric surface-correction factor (1 = no correction).
    #[forward]
    pub surface_deviatoric: Vec<f64>,
    /// Axis-wise directional bond-weight surface-correction coefficients
    /// `[c_x, c_y, c_z]` for [`SurfaceCorrection::Directional`] (`[1, 1, 1]`
    /// in the interior or when another surface-correction mode is active).
    #[forward]
    pub surface_directional: Vec<[f64; 3]>,
    /// Per-point isotropic thermal/inelastic stretch (`alpha * (T - T_ref) + eigenstrain`).
    /// Used in `mechanical_stretch = stretch - 0.5 * (thermal_stretch[i] + thermal_stretch[j])`
    /// when evaluating critical-stretch bond breakage. Defaults to `0.0`.
    #[forward]
    pub thermal_stretch: Vec<f64>,
}

impl Default for PeriStateAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriStateAtom {
    /// Creates an empty column set. Rows are appended by [`ParticleStore`]
    /// through the normal structural seam when points are inserted.
    ///
    /// [`ParticleStore`]: soil_core::ParticleStore
    pub fn new() -> Self {
        PeriStateAtom {
            theta: Vec::new(),
            weighted_volume: Vec::new(),
            ref_weighted_volume: Vec::new(),
            intact_weighted_volume: Vec::new(),
            surface_dilatation: Vec::new(),
            surface_deviatoric: Vec::new(),
            surface_directional: Vec::new(),
            thermal_stretch: Vec::new(),
        }
    }
}

// ── Reference-family geometry ─────────────────────────────────────────────────

/// One reference bond of a point, as needed by the weighted volume and the
/// surface-correction probes.
#[derive(Clone, Copy, Debug)]
pub struct RefBond {
    /// Reference bond vector ξ = x_j − x_i \[m\].
    pub xi: [f64; 3],
    /// Reference bond length |ξ| \[m\].
    pub r0: f64,
    /// Quadrature weight of the partner cell: partial-volume fraction × V_j.
    pub weight: f64,
}

/// Geometric probe response of one point's reference family, with the material
/// constants factored out so the surface-correction ratios are pure geometry.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeResponse {
    /// Discrete weighted volume `Σ ω r₀² w_j` of the family.
    pub m_discrete: f64,
    /// `θ²` under an isotropic probe strain of unit magnitude — proportional to
    /// the dilatational strain-energy density.
    pub dilatational: f64,
    /// `(1/m) Σ ω (e^d)² w_j` under a unit shear probe, averaged over the three
    /// coordinate shear planes — proportional to the deviatoric strain-energy
    /// density.
    pub deviatoric: f64,
}

/// Evaluates the surface-correction probes on one point's reference family.
///
/// Two probe deformations are applied analytically to the reference bonds (the
/// small-strain bond extension of a homogeneous strain `ε` is
/// `e = ξᵀ ε ξ / |ξ|`):
///
/// 1. isotropic `ε = I` → `θ`, and hence the dilatational energy `∝ θ²`;
/// 2. unit shear in each of the `xy`, `yz`, `zx` planes → the deviatoric energy
///    `∝ (1/m) Σ ω (e − θ|ξ|/3)² w`, averaged over the three planes to keep the
///    factor a scalar.
///
/// `m_used` is the weighted volume the constitutive model will actually divide
/// by, so the probe is consistent with the running model.
pub fn probe_reference_family(
    bonds: &[RefBond],
    influence: InfluenceFn,
    delta: f64,
    m_used: f64,
) -> ProbeResponse {
    let mut m_discrete = 0.0;
    for b in bonds {
        let w = influence.omega(b.r0, delta);
        m_discrete += w * b.r0 * b.r0 * b.weight;
    }
    if m_used <= 0.0 {
        return ProbeResponse {
            m_discrete,
            ..Default::default()
        };
    }

    // Probe 1: isotropic unit strain, e = r0.
    let mut acc = 0.0;
    for b in bonds {
        let w = influence.omega(b.r0, delta);
        acc += w * b.r0 * b.r0 * b.weight;
    }
    let theta_iso = 3.0 * acc / m_used;

    // Probe 2: unit engineering shear in each coordinate plane.
    const PLANES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
    let mut dev_sum = 0.0;
    for (a, c) in PLANES {
        let mut t_acc = 0.0;
        for b in bonds {
            let w = influence.omega(b.r0, delta);
            let e = b.xi[a] * b.xi[c] / b.r0;
            t_acc += w * b.r0 * e * b.weight;
        }
        let theta = 3.0 * t_acc / m_used;
        let mut dev = 0.0;
        for b in bonds {
            let w = influence.omega(b.r0, delta);
            let e = b.xi[a] * b.xi[c] / b.r0;
            let ed = e - theta * b.r0 / 3.0;
            dev += w * ed * ed * b.weight;
        }
        dev_sum += dev / m_used;
    }

    ProbeResponse {
        m_discrete,
        dilatational: theta_iso * theta_iso,
        deviatoric: dev_sum / 3.0,
    }
}

/// Assembles the 3×3 directional moment matrix
/// `M[a][b] = Σ_j ω(r₀) (ξ_b / r₀)² ξ_a² w_j V_j` for a point's reference
/// family.
pub fn directional_moment_matrix(
    bonds: &[RefBond],
    influence: InfluenceFn,
    delta: f64,
) -> [[f64; 3]; 3] {
    let mut m = [[0.0f64; 3]; 3];
    for b in bonds {
        if b.r0 <= 0.0 {
            continue;
        }
        let w = influence.omega(b.r0, delta) * b.weight;
        let inv_r2 = 1.0 / (b.r0 * b.r0);
        let n2 = [
            b.xi[0] * b.xi[0] * inv_r2,
            b.xi[1] * b.xi[1] * inv_r2,
            b.xi[2] * b.xi[2] * inv_r2,
        ];
        for (row, &xi_a) in m.iter_mut().zip(b.xi.iter()) {
            let xa2 = xi_a * xi_a;
            for (m_ac, &n2_c) in row.iter_mut().zip(n2.iter()) {
                *m_ac += w * n2_c * xa2;
            }
        }
    }
    m
}

/// Solves `M c = [m_ref / 3; 3]` for the directional bond-weight coefficients
/// `[c_x, c_y, c_z]`. Returns `[1.0, 1.0, 1.0]` if `M` is singular or if any
/// resulting coefficient is non-positive (e.g. a degenerate lower-dimensional
/// or isolated point cloud).
pub fn solve_directional_weights(m: [[f64; 3]; 3], m_ref: f64) -> [f64; 3] {
    if m_ref <= 0.0 {
        return [1.0; 3];
    }
    let rhs = m_ref / 3.0;
    let mut a = [
        [m[0][0], m[0][1], m[0][2], rhs],
        [m[1][0], m[1][1], m[1][2], rhs],
        [m[2][0], m[2][1], m[2][2], rhs],
    ];
    for i in 0..3 {
        let mut piv_row = i;
        let mut piv_abs = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            let v = row[i].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_abs <= 1.0e-30 * m_ref {
            return [1.0; 3];
        }
        if piv_row != i {
            a.swap(i, piv_row);
        }
        let piv = a[i][i];
        for val in a[i].iter_mut().skip(i) {
            *val /= piv;
        }
        let piv_vals = a[i];
        for (r, row) in a.iter_mut().enumerate() {
            if r == i {
                continue;
            }
            let f = row[i];
            for (dst, &src) in row[i..4].iter_mut().zip(&piv_vals[i..4]) {
                *dst -= f * src;
            }
        }
    }
    let c = [a[0][3], a[1][3], a[2][3]];
    if c.iter().all(|&v| v.is_finite() && v > 0.0) {
        c
    } else {
        [1.0; 3]
    }
}

/// Direction-dependent bond weight `g(n) = c_x n_x² + c_y n_y² + c_z n_z²`
/// for a reference bond vector `xi` of length `r0`. Even in `xi`, so
/// `g(n) = g(-n)`.
#[inline]
pub fn directional_bond_weight(c: [f64; 3], xi: [f64; 3], r0: f64) -> f64 {
    if r0 <= 0.0 {
        return 1.0;
    }
    let inv_r2 = 1.0 / (r0 * r0);
    (c[0] * xi[0] * xi[0] + c[1] * xi[1] * xi[1] + c[2] * xi[2] * xi[2]) * inv_r2
}

// ── Kernels ───────────────────────────────────────────────────────────────────

/// Applies minimum-image wrapping along periodic domain axes.
#[inline]
fn min_image(mut d: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

/// `tag → current row index` over locals *and* ghosts, so a bond partner that
/// is presently a ghost still resolves to its position and state.
///
/// A direct-address table rather than a hash map: peridynamic tags are dense by
/// construction (the lattice hands out one contiguous interval), and this
/// lookup runs once per bond per pass — twice per bond per step for a
/// state-based material. One `Vec<i32>` indexed by tag is roughly an order of
/// magnitude cheaper than hashing in that loop, and is an SoA column rather
/// than a per-particle map, so it stays usable on a device path.
#[derive(Default)]
pub struct TagIndex {
    table: Vec<i32>,
}

impl TagIndex {
    /// Creates an empty tag lookup table.
    pub fn new() -> Self {
        Self { table: Vec::new() }
    }

    /// Builds the table from the current atom rows (locals followed by ghosts).
    pub fn build(atoms: &Atom) -> Self {
        let mut idx = Self::new();
        idx.rebuild(atoms);
        idx
    }

    /// Rebuilds the table in place, reusing the backing buffer so repeated
    /// per-step calls perform zero heap allocations once sized.
    pub fn rebuild(&mut self, atoms: &Atom) {
        let ntotal = atoms.len();
        let mut max_tag = 0u32;
        for idx in 0..ntotal {
            max_tag = max_tag.max(atoms.tag[idx]);
        }
        let needed = if ntotal == 0 { 0 } else { max_tag as usize + 1 };
        self.table.clear();
        self.table.resize(needed, -1i32);
        for idx in 0..ntotal {
            self.table[atoms.tag[idx] as usize] = idx as i32;
        }
    }

    /// Row index of `tag`, or `None` if that tag is not present on this rank.
    #[inline]
    pub fn get(&self, tag: u32) -> Option<usize> {
        match self.table.get(tag as usize) {
            Some(&i) if i >= 0 => Some(i as usize),
            _ => None,
        }
    }
}

/// Reusable scratch workspace owned by [`PeriStateDataPlugin`] so per-step
/// `PreForce` and `Force` passes avoid reallocating [`TagIndex`] or `cell_dx`.
#[derive(Default)]
pub struct StateWorkspace {
    /// Direct-address `tag -> row index` table refreshed each pass.
    pub tag_index: TagIndex,
    /// Cached per-atom cell spacing `V^(1/3)` refreshed each pass without reallocation.
    pub cell_dx: Vec<f64>,
}

impl StateWorkspace {
    /// Recomputes `cell_dx` from `volumes` in place using `dim = 3`, reusing existing capacity.
    #[inline]
    pub fn refresh_cell_dx(&mut self, volumes: &[f64]) {
        self.refresh_cell_dx_for_dim(volumes, 3);
    }

    /// Recomputes `cell_dx = V^(1/dim)` from `volumes` in place, reusing existing capacity.
    #[inline]
    pub fn refresh_cell_dx_for_dim(&mut self, volumes: &[f64], dim: usize) {
        self.cell_dx.clear();
        self.cell_dx
            .extend(volumes.iter().map(|&v| cell_spacing_for_dim(v, dim)));
    }
}

/// Builds a [`TagIndex`] for the current atom rows.
pub fn tag_index_map(atoms: &Atom) -> TagIndex {
    TagIndex::build(atoms)
}

/// Resolves the active weighted volume `m` for point `i` given its undamaged
/// reference weighted volume `m_ref`, surviving intact discrete weighted
/// volume `m_intact`, and surviving intact bond count `n_intact`.
#[inline]
fn resolve_active_weighted_volume(
    m_ref: f64,
    m_intact: f64,
    n_intact: usize,
    cfg: &StateConfig,
) -> f64 {
    if n_intact == 0 || m_ref <= 0.0 {
        return 0.0;
    }
    match (cfg.weighted_volume, cfg.damage_weighted_volume) {
        (WeightedVolumeMode::Discrete, DamageWeightedVolume::Current) => {
            let min_m = cfg.min_weighted_volume_ratio.max(0.0) * m_ref;
            if m_intact > 0.0 && m_intact >= min_m {
                m_intact
            } else {
                0.0
            }
        }
        _ => m_ref,
    }
}

/// Evaluates critical-stretch bond breakage (thermal-stretch-aware) and
/// updates local damage and weighted-volume bookkeeping for every local point
/// (without periodic minimum-image wrapping; use [`break_state_bonds_in_domain`]
/// when any axis is periodic).
///
/// Returns the number of bond-endpoints newly broken in this pass.
#[allow(clippy::too_many_arguments)]
pub fn break_state_bonds(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) -> u64 {
    update_state_bonds_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
        None,
        true,
        false,
    )
}

/// Evaluates critical-stretch bond breakage (thermal-stretch-aware) and
/// updates local damage and weighted-volume bookkeeping for every local point,
/// applying minimum-image wrapping along periodic axes of `domain`.
///
/// Returns the number of bond-endpoints newly broken in this pass.
#[allow(clippy::too_many_arguments)]
pub fn break_state_bonds_in_domain(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) -> u64 {
    update_state_bonds_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
        None,
        true,
        false,
    )
}

/// Recomputes `PeriAtom::damage`, `PeriStateAtom::intact_weighted_volume`, and
/// `PeriStateAtom::weighted_volume` from the current `bond_type` flags without
/// breaking any additional bonds (e.g. immediately after carving a pre-notch;
/// without periodic minimum-image wrapping — use
/// [`refresh_state_damage_and_weighted_volume_in_domain`] when any axis is
/// periodic).
#[allow(clippy::too_many_arguments)]
pub fn refresh_state_damage_and_weighted_volume(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) {
    refresh_state_damage_and_weighted_volume_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
    );
}

/// Recomputes `PeriAtom::damage`, `PeriStateAtom::intact_weighted_volume`, and
/// `PeriStateAtom::weighted_volume` from the current `bond_type` flags without
/// breaking any additional bonds, applying minimum-image wrapping along
/// periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn refresh_state_damage_and_weighted_volume_in_domain(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) {
    refresh_state_damage_and_weighted_volume_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
    );
}

#[allow(clippy::too_many_arguments)]
fn refresh_state_damage_and_weighted_volume_impl(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &TagIndex,
) {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = cfg.surface_correction == SurfaceCorrection::Directional;
    for i in 0..nlocal {
        let x0_i = pd.ref_pos[i];
        let c_i = if use_dir {
            st.surface_directional[i]
        } else {
            [1.0; 3]
        };
        let mut n_broken = 0usize;
        let mut n_intact = 0usize;
        let mut m_intact = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                n_broken += 1;
                continue;
            }
            n_intact += 1;
            let Some(j) = map.get(bond.partner_tag) else {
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
            let mut w = cfg.influence.omega(r0, delta);
            if use_dir {
                let raw_xi = [
                    pd.ref_pos[j][0] - x0_i[0],
                    pd.ref_pos[j][1] - x0_i[1],
                    pd.ref_pos[j][2] - x0_i[2],
                ];
                let xi_ref = if any_periodic {
                    min_image(raw_xi, pflags, box_size)
                } else {
                    raw_xi
                };
                w *= directional_bond_weight(c_i, xi_ref, r0);
            }
            m_intact += w * r0 * r0 * frac * vj;
        }
        let n0 = pd.n0[i];
        pd.damage[i] = if n0 > 0.0 {
            (n_broken as f64 / n0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        st.intact_weighted_volume[i] = m_intact;
        let m_ref = if st.ref_weighted_volume[i] > 0.0 {
            st.ref_weighted_volume[i]
        } else {
            st.weighted_volume[i]
        };
        st.weighted_volume[i] = resolve_active_weighted_volume(m_ref, m_intact, n_intact, cfg);
    }
}

/// Fused, allocation-free SoA pass that performs thermal-stretch-aware
/// critical-stretch bond breakage, updates `PeriAtom::damage`,
/// `PeriStateAtom::intact_weighted_volume`, and `PeriStateAtom::weighted_volume`,
/// and recomputes the dilatation `PeriStateAtom::theta` for every local point.
///
/// Returns the number of bond-endpoints newly broken in this pass.
#[allow(clippy::too_many_arguments)]
pub fn update_state_bonds_and_dilatation_in_domain(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) -> u64 {
    update_state_bonds_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
        None,
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn update_state_bonds_impl(
    atoms: &Atom,
    pd: &mut PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &mut BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &TagIndex,
    cell_dx: Option<&[f64]>,
    evaluate_breakage: bool,
    compute_theta: bool,
) -> u64 {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return 0;
    }
    let has_thermal = st.thermal_stretch.len() >= atoms.len();
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = cfg.surface_correction == SurfaceCorrection::Directional;
    let mut newly_broken = 0u64;

    for i in 0..nlocal {
        let m_ref = if st.ref_weighted_volume[i] > 0.0 {
            st.ref_weighted_volume[i]
        } else {
            st.weighted_volume[i]
        };
        let xi = atoms.pos[i];
        let x0_i = pd.ref_pos[i];
        let ti = atoms.atom_type[i] as usize;
        let th_i = if has_thermal {
            st.thermal_stretch[i]
        } else {
            0.0
        };
        let c_i = if use_dir {
            st.surface_directional[i]
        } else {
            [1.0; 3]
        };

        let mut n_broken = 0usize;
        let mut n_intact = 0usize;
        let mut m_intact = 0.0f64;
        let mut theta_acc = 0.0f64;

        let bonds_i = &mut bond_store.bonds[i];
        for bond in bonds_i.iter_mut() {
            if bond.bond_type != BOND_INTACT {
                n_broken += 1;
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                n_intact += 1;
                continue;
            };
            let r0 = bond.r0;
            if r0 <= 0.0 {
                n_intact += 1;
                continue;
            }
            let raw_d = [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
            ];
            let d = if any_periodic {
                min_image(raw_d, pflags, box_size)
            } else {
                raw_d
            };
            let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();

            if evaluate_breakage {
                let tj = atoms.atom_type[j] as usize;
                let s_crit = table.critical_stretch_ij(ti, tj);
                if s_crit.is_finite() {
                    let th_j = if has_thermal {
                        st.thermal_stretch[j]
                    } else {
                        0.0
                    };
                    let s_mech = mechanical_bond_stretch(y, r0, th_i, th_j);
                    if s_mech > s_crit {
                        bond.bond_type = BOND_BROKEN;
                        n_broken += 1;
                        newly_broken += 1;
                        continue;
                    }
                }
            }

            n_intact += 1;
            if y == 0.0 {
                continue;
            }
            let vj = pd.volume[j];
            let dx_j = match cell_dx {
                Some(slice) => slice[j],
                None => cell_spacing_for_dim(vj, cfg.dim),
            };
            let frac = cfg.partial_volume.fraction(r0, delta, dx_j);
            if frac <= 0.0 {
                continue;
            }
            let mut w = cfg.influence.omega(r0, delta);
            if use_dir {
                let raw_xi = [
                    pd.ref_pos[j][0] - x0_i[0],
                    pd.ref_pos[j][1] - x0_i[1],
                    pd.ref_pos[j][2] - x0_i[2],
                ];
                let xi_ref = if any_periodic {
                    min_image(raw_xi, pflags, box_size)
                } else {
                    raw_xi
                };
                w *= directional_bond_weight(c_i, xi_ref, r0);
            }
            let wr = w * r0 * frac * vj;
            m_intact += wr * r0;
            if compute_theta {
                theta_acc += wr * (y - r0);
            }
        }

        let n0 = pd.n0[i];
        pd.damage[i] = if n0 > 0.0 {
            (n_broken as f64 / n0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        st.intact_weighted_volume[i] = m_intact;
        let m_eff = resolve_active_weighted_volume(m_ref, m_intact, n_intact, cfg);
        st.weighted_volume[i] = m_eff;
        if compute_theta {
            st.theta[i] = if m_eff > 0.0 {
                3.0 * theta_acc / m_eff
            } else {
                0.0
            };
        }
    }

    newly_broken
}

/// Recomputes the dilatation `θ` of every local point from the current
/// configuration (without periodic minimum-image wrapping; use
/// [`compute_dilatation_in_domain`] when any axis is periodic).
///
/// `θ_i = (3/m_i) Σ_j ω(r₀) r₀ e_ij w_j V_j` with `e_ij = |y_j − y_i| − r₀`.
pub fn compute_dilatation(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) {
    compute_dilatation_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
    );
}

/// Recomputes the dilatation `θ` of every local point from the current
/// configuration, applying minimum-image wrapping along periodic axes of
/// `domain`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dilatation_in_domain(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) {
    compute_dilatation_impl(
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
    );
}

#[allow(clippy::too_many_arguments)]
fn compute_dilatation_impl(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &TagIndex,
) {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = cfg.surface_correction == SurfaceCorrection::Directional;
    for i in 0..nlocal {
        let m = st.weighted_volume[i];
        if m <= 0.0 {
            st.theta[i] = 0.0;
            continue;
        }
        let xi = atoms.pos[i];
        let x0_i = pd.ref_pos[i];
        let c_i = if use_dir {
            st.surface_directional[i]
        } else {
            [1.0; 3]
        };
        let mut acc = 0.0f64;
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
            let raw_d = [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
            ];
            let d = if any_periodic {
                min_image(raw_d, pflags, box_size)
            } else {
                raw_d
            };
            let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if y == 0.0 {
                continue;
            }
            let vj = pd.volume[j];
            let frac = cfg
                .partial_volume
                .fraction_for_volume(r0, delta, vj, cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let mut w = cfg.influence.omega(r0, delta);
            if use_dir {
                let raw_xi = [
                    pd.ref_pos[j][0] - x0_i[0],
                    pd.ref_pos[j][1] - x0_i[1],
                    pd.ref_pos[j][2] - x0_i[2],
                ];
                let xi_ref = if any_periodic {
                    min_image(raw_xi, pflags, box_size)
                } else {
                    raw_xi
                };
                w *= directional_bond_weight(c_i, xi_ref, r0);
            }
            acc += w * r0 * (y - r0) * frac * vj;
        }
        st.theta[i] = 3.0 * acc / m;
    }
}

/// Force on one local point from the ordinary state-based (LPS) force state
/// (without periodic minimum-image wrapping; use [`state_force_on_point_in_domain`]
/// when any axis is periodic).
///
/// `F_i = V_i Σ_j (t_ij + t_ji) M_ij w_j V_j`, with
/// `t = ω [ 3K g_dil (θ/m) r₀ + (15μ g_dev/m)(e − θ r₀/3) ]` built separately
/// for each endpoint from that endpoint's own `θ`, `m` and material constants.
/// `g_dil`, `g_dev` are the bond's pair-averaged surface-correction factors.
///
/// Requires `θ`, `m` and both surface factors to be valid on the partner row —
/// under MPI that means [`state_ghost_sync`] has run this step.
#[allow(clippy::too_many_arguments)]
pub fn state_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) -> [f64; 3] {
    state_force_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
        None,
    )
}

/// Force on one local point from the ordinary state-based (LPS) force state,
/// applying minimum-image wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn state_force_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) -> [f64; 3] {
    state_force_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn state_force_on_point_impl(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &TagIndex,
    cell_dx: Option<&[f64]>,
) -> [f64; 3] {
    let delta = table.horizon;
    let mut f = [0.0f64; 3];
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return f;
    }
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let v_i = pd.volume[i];
    let theta_i = st.theta[i];
    let xi = atoms.pos[i];
    let x0_i = pd.ref_pos[i];
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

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
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let raw_d = [
            atoms.pos[j][0] - xi[0],
            atoms.pos[j][1] - xi[1],
            atoms.pos[j][2] - xi[2],
        ];
        let d = if any_periodic {
            min_image(raw_d, pflags, box_size)
        } else {
            raw_d
        };
        let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y == 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let dx_j = match cell_dx {
            Some(slice) => slice[j],
            None => cell_spacing_for_dim(v_j, cfg.dim),
        };
        let frac = cfg.partial_volume.fraction(r0, delta, dx_j);
        if frac <= 0.0 {
            continue;
        }
        let w = cfg.influence.omega(r0, delta);
        let e = y - r0;

        let (w_i, w_j) = if use_dir {
            let raw_xi = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            let xi_ref = if any_periodic {
                min_image(raw_xi, pflags, box_size)
            } else {
                raw_xi
            };
            (
                w * directional_bond_weight(c_i, xi_ref, r0),
                w * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (w, w)
        };

        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);

        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_j = st.theta[j];

        let t_i = w_i
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_i / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e - theta_i * r0 / 3.0));
        let t_j = w_j
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_j / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e - theta_j * r0 / 3.0));

        let coeff = (t_i + t_j) * v_i * frac * v_j / y;
        f[0] += coeff * d[0];
        f[1] += coeff * d[1];
        f[2] += coeff * d[2];
    }
    f
}

/// Computes the symmetric peridynamic virial Cauchy stress tensor at local
/// point `i` in Voigt ordering `[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]` \[Pa\]
/// from the ordinary state-based (LPS) force state (without periodic
/// minimum-image wrapping; use [`state_virial_stress_on_point_in_domain`]
/// when any axis is periodic).
///
/// Formula:
/// `σ_ab(x_i) = (1/2) Σ_j (t_ij + t_ji) (d_a / |d|) d_b w_j V_j`,
/// where `d = y_j − y_i` is the deformed bond vector.
///
/// Allocation-free SoA loop over `bond_store.bonds[i]` and [`TagIndex`].
#[allow(clippy::too_many_arguments)]
pub fn state_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) -> [f64; 6] {
    state_virial_stress_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
        None,
        |_, _| 0.0,
    )
}

/// Computes the symmetric peridynamic virial Cauchy stress tensor at local
/// point `i` in Voigt ordering `[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]` \[Pa\],
/// applying minimum-image wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn state_virial_stress_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) -> [f64; 6] {
    state_virial_stress_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
        None,
        |_, _| 0.0,
    )
}

/// Computes the symmetric peridynamic virial Cauchy stress tensor at local
/// point `i` in Voigt ordering `[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]` \[Pa\]
/// with optional per-point inelastic dilatation (`inelastic_theta`) and
/// pairwise inelastic bond stretch `bond_inelastic_stretch(i, j)` (without
/// periodic minimum-image wrapping).
///
/// Allocation-free SoA loop: callers pass SoA slices and a zero-allocation
/// closure (e.g. thermal expansion + eigenstrain) without intermediate buffers.
#[allow(clippy::too_many_arguments)]
pub fn state_virial_stress_on_point_with_inelastic<F>(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
    inelastic_theta: Option<&[f64]>,
    bond_inelastic_stretch: F,
) -> [f64; 6]
where
    F: Fn(usize, usize) -> f64,
{
    state_virial_stress_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        [false; 3],
        [0.0; 3],
        map,
        inelastic_theta,
        bond_inelastic_stretch,
    )
}

/// Computes the symmetric peridynamic virial Cauchy stress tensor at local
/// point `i` in Voigt ordering `[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]` \[Pa\]
/// with optional inelastic dilatation and pairwise inelastic bond stretch,
/// applying minimum-image wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn state_virial_stress_on_point_in_domain_with_inelastic<F>(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
    inelastic_theta: Option<&[f64]>,
    bond_inelastic_stretch: F,
) -> [f64; 6]
where
    F: Fn(usize, usize) -> f64,
{
    state_virial_stress_on_point_impl(
        i,
        atoms,
        pd,
        st,
        bond_store,
        table,
        cfg,
        domain.periodic_flags(),
        domain.size,
        map,
        inelastic_theta,
        bond_inelastic_stretch,
    )
}

#[allow(clippy::too_many_arguments)]
fn state_virial_stress_on_point_impl<F>(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    pflags: [bool; 3],
    box_size: [f64; 3],
    map: &TagIndex,
    inelastic_theta: Option<&[f64]>,
    bond_inelastic_stretch: F,
) -> [f64; 6]
where
    F: Fn(usize, usize) -> f64,
{
    let delta = table.horizon;
    let mut stress = [0.0f64; 6];
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 || i >= bond_store.bonds.len() {
        return stress;
    }
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let theta_mech_i = st.theta[i] - inelastic_theta.map_or(0.0, |slice| slice[i]);
    let xi_pos = atoms.pos[i];
    let x0_i = pd.ref_pos[i];
    let any_periodic = pflags[0] || pflags[1] || pflags[2];
    let use_dir = cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let raw_d = [
            atoms.pos[j][0] - xi_pos[0],
            atoms.pos[j][1] - xi_pos[1],
            atoms.pos[j][2] - xi_pos[2],
        ];
        let d = if any_periodic {
            min_image(raw_d, pflags, box_size)
        } else {
            raw_d
        };
        let y = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if y == 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let w = cfg.influence.omega(r0, delta);
        let (w_i, w_j) = if use_dir {
            let raw_xi = [
                pd.ref_pos[j][0] - x0_i[0],
                pd.ref_pos[j][1] - x0_i[1],
                pd.ref_pos[j][2] - x0_i[2],
            ];
            let xi_ref = if any_periodic {
                min_image(raw_xi, pflags, box_size)
            } else {
                raw_xi
            };
            (
                w * directional_bond_weight(c_i, xi_ref, r0),
                w * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (w, w)
        };
        let s_inel = bond_inelastic_stretch(i, j);
        let e_mech = (y - r0) - s_inel * r0;
        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);
        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_mech_j = st.theta[j] - inelastic_theta.map_or(0.0, |slice| slice[j]);

        let t_i = w_i
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_mech_i / m_i) * r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_mech - theta_mech_i * r0 / 3.0));
        let t_j = w_j
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_mech_j / m_j) * r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_mech - theta_mech_j * r0 / 3.0));

        // Symmetric virial stress: sigma_ab = 0.5 * sum_j (t_i + t_j) * (d_a / y) * d_b * frac * V_j.
        let coeff = 0.5 * (t_i + t_j) * frac * v_j / y;
        stress[0] += coeff * d[0] * d[0];
        stress[1] += coeff * d[1] * d[1];
        stress[2] += coeff * d[2] * d[2];
        stress[3] += coeff * d[1] * d[2];
        stress[4] += coeff * d[0] * d[2];
        stress[5] += coeff * d[0] * d[1];
    }
    stress
}

/// Material-independent geometric response of every local point in the current
/// configuration: `[θ, (1/m) Σ_j ω (e^d)² w_j V_j]`.
///
/// These two numbers carry the whole deformation dependence of the LPS energy
/// and force; the material constants enter only as multipliers:
///
/// ```text
/// W_dilatational = K θ² / 2
/// W_deviatoric   = (15 μ / 2) · [second component]
/// ```
///
/// Reported separately because the geometry is Poisson-ratio independent — one
/// measured load case then yields the recovered moduli at *every* ν, which is
/// what `examples/st_moduli_recovery` exploits.
pub fn compute_geometric_response(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) -> Vec<[f64; 2]> {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    let mut out = vec![[0.0f64; 2]; nlocal];
    if bond_store.bonds.len() < nlocal {
        return out;
    }
    for (i, out_i) in out.iter_mut().enumerate() {
        let m = st.weighted_volume[i];
        if m <= 0.0 {
            continue;
        }
        let theta = st.theta[i];
        let xi = atoms.pos[i];
        let mut dev = 0.0f64;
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
            let dx = atoms.pos[j][0] - xi[0];
            let dy = atoms.pos[j][1] - xi[1];
            let dz = atoms.pos[j][2] - xi[2];
            let y = (dx * dx + dy * dy + dz * dz).sqrt();
            if y == 0.0 {
                continue;
            }
            let vj = pd.volume[j];
            let frac = cfg
                .partial_volume
                .fraction_for_volume(r0, delta, vj, cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let w = cfg.influence.omega(r0, delta);
            let ed = (y - r0) - theta * r0 / 3.0;
            dev += w * ed * ed * frac * vj;
        }
        *out_i = [theta, dev / m];
    }
    out
}

/// Strain-energy density `[W_dilatational, W_deviatoric]` of every local point
/// in the current configuration.
///
/// `W = K θ²/2 + (15μ/2) · (1/m) Σ_j ω (e^d)² w_j V_j`, the LPS energy whose
/// derivative is the force state. Surface correction is **not** applied: this
/// is the raw measured response, which is what the moduli-recovery gate wants
/// to see.
pub fn compute_energy_densities(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    map: &TagIndex,
) -> Vec<[f64; 2]> {
    let geom = compute_geometric_response(atoms, pd, st, bond_store, table, cfg, map);
    let nlocal = geom.len();
    let mut out = vec![[0.0f64; 2]; nlocal];
    for i in 0..nlocal {
        let mat = &table.materials[atoms.atom_type[i] as usize];
        out[i] = [
            0.5 * mat.bulk_modulus * geom[i][0] * geom[i][0],
            7.5 * mat.shear_modulus * geom[i][1],
        ];
    }
    out
}

// ── Family construction ───────────────────────────────────────────────────────

/// Builds the reference family (if one is not already present), the weighted
/// volume `m`, and the surface-correction factors.
///
/// The family is recorded in SOIL's [`BondStore`] exactly as the bond-based
/// tier records it: partner addressed by global tag, reference length in `r0`.
/// If a family is already present (`PeriAtom::n0 > 0` — i.e. `soil_peri_bond`
/// built it), it is **reused unchanged** and only the state-based quantities are
/// derived from it. That is what lets one app hold both tiers over one family.
pub fn build_state_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<StateConfig>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("build_state_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_state_families");
    let mut st = registry.expect_mut::<PeriStateAtom>("build_state_families");
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reductions in `apply_energy_surface_correction` and family-count
    // reporting, even when some ranks own zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    let local_built = if st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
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
    let family_preexisting = pd.n0.iter().take(nlocal).any(|&n| n > 0.0);
    // Built once, not per point: resolving partner tags is O(ntotal).
    let existing_map = if family_preexisting {
        Some(tag_index_map(&atoms))
    } else {
        None
    };

    // Per-type accumulators for the discrete-bulk surface reference.
    let ntypes = table.materials.len().max(1);
    let mut probes: Vec<ProbeResponse> = vec![ProbeResponse::default(); nlocal];
    let mut dir_matrices: Vec<[[f64; 3]; 3]> =
        if cfg.surface_correction == SurfaceCorrection::Directional {
            vec![[[0.0; 3]; 3]; nlocal]
        } else {
            Vec::new()
        };
    let mut m_max_by_type = vec![0.0f64; ntypes];
    let mut scratch: Vec<RefBond> = Vec::with_capacity(512);
    let mut family_entries = 0u64;

    for i in 0..nlocal {
        let search = cfg
            .partial_volume
            .search_radius_for_volume(delta, pd.volume[i], cfg.dim);

        scratch.clear();
        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("a pre-existing family implies the tag map was built");
            bond_store.bonds[i].sort_unstable_by_key(|b| b.partner_tag);
            collect_existing_family(
                i,
                &atoms,
                &bond_store,
                &pd,
                &cfg,
                &domain,
                delta,
                map,
                &mut scratch,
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
                &mut scratch,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        family_entries += scratch.len() as u64;

        // m_used must be the weighted volume the model will divide by, so the
        // probe response is consistent with the running constitutive model.
        let m_discrete_raw: f64 = scratch
            .iter()
            .map(|b| cfg.influence.omega(b.r0, delta) * b.r0 * b.r0 * b.weight)
            .sum();
        let m_used = match cfg.weighted_volume {
            WeightedVolumeMode::Discrete => m_discrete_raw,
            WeightedVolumeMode::Analytic => cfg.influence.analytic_weighted_volume(delta),
        };
        st.weighted_volume[i] = m_used;
        st.ref_weighted_volume[i] = m_used;
        st.intact_weighted_volume[i] = m_discrete_raw;
        st.theta[i] = 0.0;
        st.surface_dilatation[i] = 1.0;
        st.surface_deviatoric[i] = 1.0;
        st.surface_directional[i] = [1.0; 3];

        if cfg.surface_correction == SurfaceCorrection::Directional {
            dir_matrices[i] = directional_moment_matrix(&scratch, cfg.influence, delta);
        }

        let probe = probe_reference_family(&scratch, cfg.influence, delta, m_used);
        probes[i] = probe;
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        if probe.m_discrete > m_max_by_type[ty] {
            m_max_by_type[ty] = probe.m_discrete;
        }
    }

    if cfg.surface_correction == SurfaceCorrection::Energy {
        apply_energy_surface_correction(
            nlocal,
            &atoms,
            &probes,
            &mut m_max_by_type,
            ntypes,
            &mut st,
            &comm,
        );
    } else if cfg.surface_correction == SurfaceCorrection::Directional {
        apply_directional_surface_correction(
            nlocal,
            &atoms,
            &dir_matrices,
            &mut m_max_by_type,
            ntypes,
            cfg.weighted_volume,
            &mut st,
            &comm,
        );
    }

    let entries = comm.all_reduce_sum_f64(family_entries as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriState: {entries} peridynamic family entries{reused}; influence={:?} partial_volume={:?} weighted_volume={:?} surface_correction={:?}",
            cfg.influence, cfg.partial_volume, cfg.weighted_volume, cfg.surface_correction
        );
    }
}

/// Derives [`RefBond`]s from a family that is already in the [`BondStore`],
/// using the current (reference-configuration) positions for the bond vectors.
#[allow(clippy::too_many_arguments)]
fn collect_existing_family(
    i: usize,
    atoms: &Atom,
    bond_store: &BondStore,
    pd: &PeriAtom,
    cfg: &StateConfig,
    domain: &Domain,
    delta: f64,
    map: &TagIndex,
    out: &mut Vec<RefBond>,
) {
    let xi = atoms.pos[i];
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let xi_vec = min_image(
            [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
            ],
            pflags,
            box_size,
        );
        let vj = pd.volume[j];
        let frac = cfg
            .partial_volume
            .fraction_for_volume(bond.r0, delta, vj, cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        out.push(RefBond {
            xi: xi_vec,
            r0: bond.r0,
            weight: frac * vj,
        });
    }
}

/// Scans SOIL's binned neighbour/halo data for point `i`'s reference family,
/// pushing a [`BondEntry`] per partner and a [`RefBond`] per weighted partner.
#[allow(clippy::too_many_arguments)]
fn scan_family(
    i: usize,
    atoms: &Atom,
    neighbor: &Neighbor,
    domain: &Domain,
    pd: &PeriAtom,
    cfg: &StateConfig,
    delta: f64,
    search: f64,
    bonds: &mut Vec<BondEntry>,
    out: &mut Vec<RefBond>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let mut paired: Vec<(BondEntry, Option<RefBond>)> = Vec::with_capacity(256);
    let search_sq = search * search;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let xi = atoms.pos[i];
    let my_tag = atoms.tag[i];

    // Self cell first, then every stencil cell. The stencil is built by SOIL
    // from the pair cutoff (2 * cutoff_radius * skin_fraction = 2 * delta * skin
    // for a PD point cloud), which comfortably covers the partial-volume search
    // radius delta + dx/2.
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
            if tag == my_tag {
                // A periodic self-image is not a family member of itself.
                continue;
            }
            if !seen.insert(tag) {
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
            let r0 = r2.sqrt();
            let entry = BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            };
            let vj = pd.volume[j];
            let frac = cfg
                .partial_volume
                .fraction_for_volume(r0, delta, vj, cfg.dim);
            let ref_bond = if frac > 0.0 {
                Some(RefBond {
                    xi: d,
                    r0,
                    weight: frac * vj,
                })
            } else {
                None
            };
            paired.push((entry, ref_bond));
        }
    }

    // Canonicalize bond order by global partner_tag so every per-point bond
    // reduction (weighted volume, surface-correction probes, dilatation, force
    // state, virial stress) executes in an identical floating-point order
    // across 1/2/4/8-rank MPI decompositions.
    paired.sort_unstable_by_key(|(entry, _)| entry.partner_tag);
    for (entry, ref_bond) in paired {
        bonds.push(entry);
        if let Some(rb) = ref_bond {
            out.push(rb);
        }
    }
}

/// Forms the discrete-bulk surface-correction factors.
///
/// For each atom type, the reference probe response is the mean over points
/// whose discrete weighted volume is within [`INTERIOR_SLACK`] of the global
/// per-type maximum — i.e. points whose family is complete on this lattice. The
/// factor is the ratio of that reference to the point's own probe response.
fn apply_energy_surface_correction(
    nlocal: usize,
    atoms: &Atom,
    probes: &[ProbeResponse],
    m_max_by_type: &mut [f64],
    ntypes: usize,
    st: &mut PeriStateAtom,
    comm: &CommResource,
) {
    // Global per-type maximum of the discrete weighted volume. SOIL exposes a
    // deterministic MIN reduction; negation gives MAX.
    for m_max in m_max_by_type.iter_mut().take(ntypes) {
        *m_max = -comm.all_reduce_min_f64(-*m_max);
    }

    let mut dil_sum = vec![0.0f64; ntypes];
    let mut dev_sum = vec![0.0f64; ntypes];
    let mut count = vec![0.0f64; ntypes];
    for (i, probe) in probes.iter().enumerate().take(nlocal) {
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        let m_max = m_max_by_type[ty];
        if m_max <= 0.0 {
            continue;
        }
        if probe.m_discrete >= (1.0 - INTERIOR_SLACK) * m_max {
            dil_sum[ty] += probe.dilatational;
            dev_sum[ty] += probe.deviatoric;
            count[ty] += 1.0;
        }
    }
    for ty in 0..ntypes {
        dil_sum[ty] = comm.all_reduce_sum_f64(dil_sum[ty]);
        dev_sum[ty] = comm.all_reduce_sum_f64(dev_sum[ty]);
        count[ty] = comm.all_reduce_sum_f64(count[ty]);
    }

    for (i, probe) in probes.iter().enumerate().take(nlocal) {
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        if count[ty] <= 0.0 {
            continue;
        }
        let dil_ref = dil_sum[ty] / count[ty];
        let dev_ref = dev_sum[ty] / count[ty];
        if probe.dilatational > 0.0 && dil_ref > 0.0 {
            st.surface_dilatation[i] = dil_ref / probe.dilatational;
        }
        if probe.deviatoric > 0.0 && dev_ref > 0.0 {
            st.surface_deviatoric[i] = dev_ref / probe.deviatoric;
        }
    }
}

/// Forms the variational directional bond-weight surface-correction factors
/// `[c_x, c_y, c_z]` for each point against the global per-type discrete-bulk
/// weighted volume `m_max`.
///
/// Under `WeightedVolumeMode::Discrete`, also updates `st.weighted_volume[i]`
/// to the directionally weighted `m_eff = Σ_a Σ_b M_i[a][b] c_i[b]` (= `m_max`
/// whenever the 3×3 solve succeeds) so that the dilatation and force state
/// remain strictly variational derivatives of the same strain energy.
#[allow(clippy::too_many_arguments)]
fn apply_directional_surface_correction(
    nlocal: usize,
    atoms: &Atom,
    dir_matrices: &[[[f64; 3]; 3]],
    m_max_by_type: &mut [f64],
    ntypes: usize,
    wv_mode: WeightedVolumeMode,
    st: &mut PeriStateAtom,
    comm: &CommResource,
) {
    for m_max in m_max_by_type.iter_mut().take(ntypes) {
        *m_max = -comm.all_reduce_min_f64(-*m_max);
    }
    for (i, &m_mat) in dir_matrices.iter().enumerate().take(nlocal) {
        let ty = (atoms.atom_type[i] as usize).min(ntypes - 1);
        let m_max = m_max_by_type[ty];
        if m_max <= 0.0 {
            continue;
        }
        let c = solve_directional_weights(m_mat, m_max);
        st.surface_directional[i] = c;
        if wv_mode == WeightedVolumeMode::Discrete {
            let mut m_eff = 0.0;
            for row in &m_mat {
                for (m_ab, c_b) in row.iter().zip(c.iter()) {
                    m_eff += m_ab * c_b;
                }
            }
            if m_eff > 0.0 {
                st.weighted_volume[i] = m_eff;
                st.ref_weighted_volume[i] = m_eff;
                st.intact_weighted_volume[i] = m_eff;
            }
        }
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Update system: evaluates critical-stretch bond breakage (including
/// thermal-stretch-aware mechanical stretch), updates damage and weighted
/// volume bookkeeping, and recomputes `θ` for every local point in a single
/// allocation-free SoA pass.
pub fn state_dilatation(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<StateConfig>,
    domain: Res<Domain>,
    mut ws: ResMut<StateWorkspace>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("state_dilatation");
    let mut pd = registry.expect_mut::<PeriAtom>("state_dilatation");
    let mut st = registry.expect_mut::<PeriStateAtom>("state_dilatation");
    ws.tag_index.rebuild(&atoms);
    let ntotal = atoms.len().min(pd.volume.len());
    ws.refresh_cell_dx_for_dim(&pd.volume[..ntotal], cfg.dim);
    update_state_bonds_impl(
        &atoms,
        &mut pd,
        &mut st,
        &mut bond_store,
        &table,
        &cfg,
        domain.periodic_flags(),
        domain.size,
        &ws.tag_index,
        Some(&ws.cell_dx),
        true,
        true,
    );
}

/// Update system: pushes the freshly computed `θ` (and `m`, and the surface
/// factors) out to ghost rows.
///
/// A state-based material is **not** a pairwise one: the force on `i` reads
/// `θ_j`, so an ordinary end-of-step ghost exchange is one pass too late. This
/// is the extra mid-step forward communication the model needs, and it is the
/// whole of what makes a multi-rank state-based solve possible. It is a no-op
/// when there are no ghosts.
pub fn state_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Update system: accumulates the ordinary state-based force on every local
/// point.
pub fn state_based_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<StateConfig>,
    domain: Res<Domain>,
    mut ws: ResMut<StateWorkspace>,
) {
    let bond_store = registry.expect::<BondStore>("state_based_force");
    let pd = registry.expect::<PeriAtom>("state_based_force");
    let st = registry.expect::<PeriStateAtom>("state_based_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    ws.tag_index.rebuild(&atoms);
    let ntotal = atoms.len().min(pd.volume.len());
    ws.refresh_cell_dx_for_dim(&pd.volume[..ntotal], cfg.dim);
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    for i in 0..nlocal {
        let f = state_force_on_point_impl(
            i,
            &atoms,
            &pd,
            &st,
            &bond_store,
            &table,
            &cfg,
            pflags,
            box_size,
            &ws.tag_index,
            Some(&ws.cell_dx),
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

// ── Plugins ───────────────────────────────────────────────────────────────────

/// Registers [`PeriStateAtom`], loads `[peri_state]`, and builds the reference
/// family, weighted volume and surface-correction factors — but **no force
/// system**.
///
/// Use this when the example drives the kernels itself (the moduli-recovery and
/// bond-based-equivalence gates do, so that several load cases can be evaluated
/// in one process).
pub struct PeriStateDataPlugin;

impl Plugin for PeriStateDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_state_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Ordinary state-based peridynamics (linear peridynamic solid)
[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy""#,
        )
    }

    fn build(&self, app: &mut App) {
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        register_atom_data!(app, PeriStateAtom::new());
        Config::load::<StateConfig>(app, "peri_state");
        app.add_resource(StateWorkspace::default());
        app.add_update_system(
            build_state_families.label("peri_state_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            state_ghost_sync
                .after("peri_state_build_families")
                .label("peri_state_ref_ghost_sync"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Ordinary state-based peridynamics: reference family, dilatation, mid-step
/// ghost sync of the state, and the LPS force.
pub struct PeriStatePlugin;

impl Plugin for PeriStatePlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_state_forces"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriStateDataPlugin);
        app.add_update_system(
            state_dilatation.label("peri_state_dilatation"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            state_ghost_sync
                .after("peri_state_dilatation")
                .label("peri_state_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(state_based_force, ParticleSimScheduleSet::Force);
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const PI: f64 = std::f64::consts::PI;

    #[test]
    fn analytic_weighted_volumes_match_the_closed_form_integrals() {
        let d = 0.0015;
        assert!(
            (InfluenceFn::Constant.analytic_weighted_volume(d) - 4.0 * PI * d.powi(5) / 5.0).abs()
                < 1e-30
        );
        assert!(
            (InfluenceFn::InverseLength.analytic_weighted_volume(d) - PI * d.powi(4)).abs() < 1e-30
        );
        assert!(
            (InfluenceFn::LinearDecay.analytic_weighted_volume(d) - 2.0 * PI * d.powi(5) / 15.0)
                .abs()
                < 1e-30
        );
    }

    /// Monte-Carlo check that the discrete weighted volume converges to the
    /// closed form the force state divides by. Deterministic LCG, no rand dep.
    #[test]
    fn discrete_weighted_volume_converges_to_the_analytic_one() {
        let delta = 1.0;
        for influence in [
            InfluenceFn::Constant,
            InfluenceFn::InverseLength,
            InfluenceFn::LinearDecay,
        ] {
            // Uniform lattice of spacing dx inside the horizon.
            let dx = 1.0 / 8.0;
            let n = 12i64;
            let mut m = 0.0;
            for ix in -n..=n {
                for iy in -n..=n {
                    for iz in -n..=n {
                        if ix == 0 && iy == 0 && iz == 0 {
                            continue;
                        }
                        let p = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
                        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                        let frac =
                            PartialVolumeScheme::Linear.fraction(r, delta, dx);
                        if frac <= 0.0 {
                            continue;
                        }
                        m += influence.omega(r, delta) * r * r * frac * dx * dx * dx;
                    }
                }
            }
            let exact = influence.analytic_weighted_volume(delta);
            let rel = (m - exact).abs() / exact;
            assert!(
                rel < 0.02,
                "{influence:?}: discrete m = {m}, analytic = {exact}, rel = {rel}"
            );
        }
    }

    /// The deviatoric probe of a complete family must reproduce the continuum
    /// value `m/15` (the sphere average of `(n_a n_b)²` is 1/15), so that
    /// `W_dev = μγ²/2` for unit engineering shear.
    #[test]
    fn deviatoric_probe_of_a_complete_family_matches_the_sphere_average() {
        let delta = 1.0;
        let dx = 1.0 / 10.0;
        let n = 12i64;
        let influence = InfluenceFn::Constant;
        let mut bonds = Vec::new();
        for ix in -n..=n {
            for iy in -n..=n {
                for iz in -n..=n {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let p = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
                    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    let frac = PartialVolumeScheme::Linear.fraction(r, delta, dx);
                    if frac <= 0.0 {
                        continue;
                    }
                    bonds.push(RefBond {
                        xi: p,
                        r0: r,
                        weight: frac * dx * dx * dx,
                    });
                }
            }
        }
        let m: f64 = bonds
            .iter()
            .map(|b| influence.omega(b.r0, delta) * b.r0 * b.r0 * b.weight)
            .sum();
        let probe = probe_reference_family(&bonds, influence, delta, m);
        // θ = 3 under unit isotropic strain, so dilatational = 9.
        assert!((probe.dilatational - 9.0).abs() < 1e-9, "{probe:?}");
        // deviatoric = (1/m) Σ ω (e^d)² w → 1/15 of m/m = 1/15.
        let rel = (probe.deviatoric - 1.0 / 15.0).abs() / (1.0 / 15.0);
        assert!(rel < 0.01, "deviatoric = {}, rel = {rel}", probe.deviatoric);
    }

    #[test]
    fn partial_volume_fraction_is_a_clamped_linear_ramp() {
        let d = 1.0;
        let dx = 0.2;
        assert_eq!(PartialVolumeScheme::Linear.fraction(0.5, d, dx), 1.0);
        assert_eq!(PartialVolumeScheme::Linear.fraction(0.89, d, dx), 1.0);
        assert!((PartialVolumeScheme::Linear.fraction(1.0, d, dx) - 0.5).abs() < 1e-15);
        assert_eq!(PartialVolumeScheme::Linear.fraction(1.11, d, dx), 0.0);
        // The bare one-point rule is a step at the horizon.
        assert_eq!(PartialVolumeScheme::None.fraction(1.0, d, dx), 1.0);
        assert_eq!(PartialVolumeScheme::None.fraction(1.0001, d, dx), 0.0);
    }

    /// `3K − 5μ = 0` exactly at ν = ¼ — the algebraic reason the LPS collapses
    /// onto the bond-based model there.
    #[test]
    fn the_dilatational_coefficient_vanishes_at_poisson_one_quarter() {
        let e: f64 = 3.0e9;
        let nu: f64 = 0.25;
        let k = e / (3.0 * (1.0 - 2.0 * nu));
        let mu = e / (2.0 * (1.0 + nu));
        assert!((3.0 * k - 5.0 * mu).abs() < 1e-6, "3K - 5mu = {}", 3.0 * k - 5.0 * mu);
        // And the surviving coefficient is the bond-based micromodulus.
        let delta = 0.0015;
        let m = InfluenceFn::InverseLength.analytic_weighted_volume(delta);
        let c_bb = 18.0 * (2.0 * e / 3.0) / (PI * delta.powi(4));
        // t_ij + t_ji = 2 * 15 mu e / (m r0); the bond-based pair force is c s = c e / r0.
        let lhs = 2.0 * 15.0 * mu / m;
        assert!((lhs - c_bb).abs() / c_bb < 1e-14, "{lhs} vs {c_bb}");
    }

    #[test]
    fn peri_state_data_plugin_skips_duplicate_bond_plugin() {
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
            .add_plugins(PeriStateDataPlugin);

        let registry = app
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry registered");
        assert!(registry.get::<BondStore>().is_some());
        assert!(registry.get::<PeriStateAtom>().is_some());
    }

    #[test]
    fn min_image_wraps_only_periodic_axes() {
        let d = min_image([0.015, 0.015, -0.015], [true, false, true], [0.016, 0.016, 0.016]);
        assert!((d[0] - (-0.001)).abs() < 1e-15, "got {}", d[0]);
        assert!((d[1] - 0.015).abs() < 1e-15, "got {}", d[1]);
        assert!((d[2] - 0.001).abs() < 1e-15, "got {}", d[2]);
    }

    /// Helper: builds a small cubic lattice centered at the origin with complete
    /// horizon family around the center point `center_idx` for virial stress tests.
    fn make_virial_test_lattice(
        half_n: i64,
        dx: f64,
        delta: f64,
        youngs: f64,
        nu: f64,
    ) -> (
        usize,
        Atom,
        AtomDataRegistry,
        PeriMaterialTable,
        StateConfig,
    ) {
        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry
            .register_for_atoms(PeriAtom::new(), &atoms)
            .expect("register PeriAtom");
        registry
            .register_for_atoms(PeriStateAtom::new(), &atoms)
            .expect("register PeriStateAtom");
        registry
            .register_for_atoms(BondStore::new(), &atoms)
            .expect("register BondStore");
        let vol = dx * dx * dx;
        let mut tag = 1u32;
        let mut center_idx = 0usize;

        for ix in -half_n..=half_n {
            for iy in -half_n..=half_n {
                for iz in -half_n..=half_n {
                    let x = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
                    let next_natoms = atoms.natoms() + 1;
                    soil_core::ParticleStore::new(&mut atoms, &registry)
                        .push_default_local(next_natoms)
                        .expect("transactional insert");
                    let idx = atoms.len() - 1;
                    if ix == 0 && iy == 0 && iz == 0 {
                        center_idx = idx;
                    }
                    atoms.tag[idx] = tag;
                    atoms.pos[idx] = [
                        x[0] as soil_core::Real,
                        x[1] as soil_core::Real,
                        x[2] as soil_core::Real,
                    ];
                    atoms.vel[idx] = [0.0; 3];
                    atoms.force[idx] = [0.0; 3];
                    atoms.mass[idx] = 1.0;
                    atoms.inv_mass[idx] = 1.0;
                    atoms.atom_type[idx] = 0;
                    atoms.cutoff_radius[idx] = delta as soil_core::Real;
                    atoms.origin_index[idx] = 0;
                    atoms.image[idx] = [0; 3];
                    atoms.is_ghost[idx] = false;
                    tag += 1;

                    let mut pd = registry.expect_mut::<PeriAtom>("test");
                    pd.ref_pos[idx] = x;
                    pd.volume[idx] = vol;
                    pd.n0[idx] = 0.0;
                    pd.damage[idx] = 0.0;
                    drop(pd);

                    let mut st = registry.expect_mut::<PeriStateAtom>("test");
                    st.theta[idx] = 0.0;
                    st.weighted_volume[idx] = 0.0;
                    st.surface_dilatation[idx] = 1.0;
                    st.surface_deviatoric[idx] = 1.0;
                    st.surface_directional[idx] = [1.0; 3];
                }
            }
        }
        let n = atoms.len();

        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::Linear,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
            ..Default::default()
        };
        let search = cfg.partial_volume.search_radius(delta, dx);
        {
            let mut pd = registry.expect_mut::<PeriAtom>("test");
            let mut st = registry.expect_mut::<PeriStateAtom>("test");
            let mut bond_store = registry.expect_mut::<BondStore>("test");
            for i in 0..n {
                let mut m_i = 0.0;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let d = [
                        pd.ref_pos[j][0] - pd.ref_pos[i][0],
                        pd.ref_pos[j][1] - pd.ref_pos[i][1],
                        pd.ref_pos[j][2] - pd.ref_pos[i][2],
                    ];
                    let r0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if r0 > 0.0 && r0 <= search {
                        bond_store.bonds[i].push(BondEntry {
                            partner_tag: atoms.tag[j],
                            bond_type: BOND_INTACT,
                            r0,
                        });
                        let frac = cfg.partial_volume.fraction(r0, delta, dx);
                        if frac > 0.0 {
                            m_i += cfg.influence.omega(r0, delta) * r0 * r0 * frac * vol;
                        }
                    }
                }
                pd.n0[i] = bond_store.bonds[i].len() as f64;
                st.weighted_volume[i] = m_i;
            }
        }

        let bulk_modulus = youngs / (3.0 * (1.0 - 2.0 * nu));
        let shear_modulus = youngs / (2.0 * (1.0 + nu));
        let k_bb = 2.0 * youngs / 3.0;
        let micromodulus = 18.0 * k_bb / (PI * delta.powi(4));
        let mat = soil_peri_atom::PeriMaterial {
            name: "solid".to_string(),
            density: 1000.0,
            youngs_mod: youngs,
            poisson_ratio: nu,
            bulk_modulus,
            shear_modulus,
            micromodulus,
            critical_stretch: f64::INFINITY,
        };
        let table = PeriMaterialTable {
            horizon: delta,
            materials: vec![mat],
            ..Default::default()
        };
        (center_idx, atoms, registry, table, cfg)
    }

    #[test]
    fn virial_stress_is_zero_in_reference_configuration() {
        let (c, atoms, registry, table, cfg) =
            make_virial_test_lattice(4, 0.001, 0.003, 1.0e9, 0.3);
        let pd = registry.expect::<PeriAtom>("test");
        let st = registry.expect::<PeriStateAtom>("test");
        let bonds = registry.expect::<BondStore>("test");
        let map = TagIndex::build(&atoms);
        let sig = state_virial_stress_on_point(c, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        for (k, &val) in sig.iter().enumerate() {
            assert_eq!(val, 0.0, "component {k} should be identically zero");
        }
    }

    #[test]
    fn virial_stress_matches_isotropic_hydrostatic_and_simple_shear() {
        let youngs = 1.0e9;
        let nu = 0.3;
        let bulk = youngs / (3.0 * (1.0 - 2.0 * nu));
        let shear = youngs / (2.0 * (1.0 + nu));
        let (c, mut atoms, registry, table, cfg) =
            make_virial_test_lattice(7, 0.001, 0.003, youngs, nu);
        let pd = registry.expect::<PeriAtom>("test");
        let mut st = registry.expect_mut::<PeriStateAtom>("test");
        let bonds = registry.expect::<BondStore>("test");
        let map = TagIndex::build(&atoms);

        // 1. Homogeneous isotropic strain eps = 1e-4 -> sigma_ii = 3 * K * eps, shear = 0.
        let eps = 1.0e-4;
        for i in 0..atoms.len() {
            for a in 0..3 {
                atoms.pos[i][a] = ((1.0 + eps) * pd.ref_pos[i][a]) as soil_core::Real;
            }
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let sig_iso = state_virial_stress_on_point(c, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        let expected_p = 3.0 * bulk * eps;
        for (a, &val) in sig_iso.iter().enumerate().take(3) {
            let rel = (val - expected_p).abs() / expected_p.abs();
            assert!(
                rel < 1.0e-3,
                "isotropic sigma[{a}] = {val}, expected {expected_p}, rel = {rel}",
            );
        }
        for (a, &val) in sig_iso.iter().enumerate().skip(3) {
            assert!(
                val.abs() < 1.0e-6 * expected_p.abs(),
                "isotropic shear sigma[{a}] = {val} should vanish",
            );
        }

        // 2. Homogeneous simple shear u_x = gamma * y -> sigma_xy = mu * gamma, normal ~ 0.
        let gamma = 1.0e-4;
        for i in 0..atoms.len() {
            let r = pd.ref_pos[i];
            atoms.pos[i] = [
                (r[0] + gamma * r[1]) as soil_core::Real,
                r[1] as soil_core::Real,
                r[2] as soil_core::Real,
            ];
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let sig_sh = state_virial_stress_on_point(c, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        let expected_xy = shear * gamma;
        let rel_xy = (sig_sh[5] - expected_xy).abs() / expected_xy.abs();
        assert!(
            rel_xy < 0.08,
            "simple shear sigma_xy = {}, expected {expected_xy}, rel = {rel_xy}",
            sig_sh[5]
        );
        for (a, &val) in sig_sh.iter().enumerate().take(5) {
            assert!(
                val.abs() < 1.0e-3 * expected_xy.abs(),
                "simple shear off-component sigma[{a}] = {val} should vanish",
            );
        }
    }

    #[test]
    fn virial_stress_with_inelastic_matches_constrained_and_free_expansion() {
        let youngs = 1.0e9;
        let nu = 0.3;
        let (c, mut atoms, registry, table, cfg) =
            make_virial_test_lattice(7, 0.001, 0.003, youngs, nu);
        let pd = registry.expect::<PeriAtom>("test");
        let mut st = registry.expect_mut::<PeriStateAtom>("test");
        let bonds = registry.expect::<BondStore>("test");
        let map = TagIndex::build(&atoms);
        let eps_inel = 1.0e-3;
        let theta_inel = vec![3.0 * eps_inel; atoms.len()];

        // 1. Fully constrained (u = 0): sigma_ii = -E * eps_inel / (1 - 2*nu).
        let sig_con = state_virial_stress_on_point_with_inelastic(
            c,
            &atoms,
            &pd,
            &st,
            &bonds,
            &table,
            &cfg,
            &map,
            Some(&theta_inel),
            |_, _| eps_inel,
        );
        let expected = -youngs * eps_inel / (1.0 - 2.0 * nu);
        for (a, &val) in sig_con.iter().enumerate().take(3) {
            let rel = (val - expected).abs() / expected.abs();
            assert!(
                rel < 1.0e-12,
                "constrained inelastic sigma[{a}] = {val}, expected {expected}, rel = {rel}",
            );
        }
        for &val in &sig_con[3..6] {
            assert!(val.abs() < 1.0e-12 * expected.abs());
        }

        // 2. Free expansion (u = eps_inel * x): stress vanishes identically.
        for i in 0..atoms.len() {
            for a in 0..3 {
                atoms.pos[i][a] = ((1.0 + eps_inel) * pd.ref_pos[i][a]) as soil_core::Real;
            }
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let sig_free = state_virial_stress_on_point_with_inelastic(
            c,
            &atoms,
            &pd,
            &st,
            &bonds,
            &table,
            &cfg,
            &map,
            Some(&theta_inel),
            |_, _| eps_inel,
        );
        for (a, &val) in sig_free.iter().enumerate() {
            assert!(
                val.abs() < 1.0e-10 * expected.abs(),
                "free expansion sigma[{a}] = {val} should vanish",
            );
        }
    }

    #[test]
    fn virial_stress_in_domain_wraps_periodic_bonds() {
        let (c, mut atoms, registry, table, cfg) =
            make_virial_test_lattice(4, 0.001, 0.003, 1.0e9, 0.3);
        let pd = registry.expect::<PeriAtom>("test");
        let mut st = registry.expect_mut::<PeriStateAtom>("test");
        let bonds = registry.expect::<BondStore>("test");
        let map = TagIndex::build(&atoms);
        let eps = 1.0e-4;
        for i in 0..atoms.len() {
            for a in 0..3 {
                atoms.pos[i][a] = ((1.0 + eps) * pd.ref_pos[i][a]) as soil_core::Real;
            }
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let sig_ref = state_virial_stress_on_point(c, &atoms, &pd, &st, &bonds, &table, &cfg, &map);

        // Shift one neighbor by +L_x and verify periodic minimum-image recovers sig_ref.
        let domain = Domain {
            size: [0.020, 0.020, 0.020],
            boundary_type: [
                soil_core::BoundaryType::Periodic,
                soil_core::BoundaryType::Fixed,
                soil_core::BoundaryType::Fixed,
            ],
            ..Domain::default()
        };
        let shifted_j = if c == 0 { 1 } else { 0 };
        atoms.pos[shifted_j][0] += domain.size[0] as soil_core::Real;
        let sig_per = state_virial_stress_on_point_in_domain(
            c, &atoms, &pd, &st, &bonds, &table, &cfg, &domain, &map,
        );
        for k in 0..6 {
            assert!(
                (sig_per[k] - sig_ref[k]).abs() <= 1.0e-12 * sig_ref[0].abs().max(1.0),
                "periodic component {k}: {} vs {}",
                sig_per[k],
                sig_ref[k]
            );
        }
    }

    #[test]
    fn directional_surface_correction_is_unit_in_interior_and_restores_axes_on_free_surface() {
        let dx = 1.0;
        let delta = 3.0;
        let influence = InfluenceFn::InverseLength;
        let build = |ix0: i64, iy0: i64, iz0: i64, ny: i64| -> Vec<RefBond> {
            let mut out = Vec::new();
            for ix in (ix0 - 4)..=(ix0 + 4) {
                for iy in 0.max(iy0 - 4)..ny.min(iy0 + 5) {
                    for iz in 0.max(iz0 - 4)..ny.min(iz0 + 5) {
                        if ix == ix0 && iy == iy0 && iz == iz0 {
                            continue;
                        }
                        let xi = [(ix - ix0) as f64 * dx, (iy - iy0) as f64 * dx, (iz - iz0) as f64 * dx];
                        let r0 = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                        let frac = PartialVolumeScheme::Linear.fraction(r0, delta, dx);
                        if frac > 0.0 {
                            out.push(RefBond { xi, r0, weight: frac * dx * dx * dx });
                        }
                    }
                }
            }
            out
        };

        let interior = build(5, 5, 5, 11);
        let m_bulk: f64 = interior
            .iter()
            .map(|b| influence.omega(b.r0, delta) * b.r0 * b.r0 * b.weight)
            .sum();
        let m_int = directional_moment_matrix(&interior, influence, delta);
        let c_int = solve_directional_weights(m_int, m_bulk);
        for (a, &c_val) in c_int.iter().enumerate() {
            assert!((c_val - 1.0).abs() < 1e-12, "interior c[{a}] = {c_val}");
        }

        // Face (iy0 = 0) and edge (iy0 = 0, iz0 = 0): all coefficients strictly positive
        // and axial moments restored to m_bulk / 3 along every axis.
        for (iy0, iz0) in [(0, 5), (1, 5), (0, 0), (1, 1)] {
            let bonds = build(5, iy0, iz0, 11);
            let mat = directional_moment_matrix(&bonds, influence, delta);
            let c = solve_directional_weights(mat, m_bulk);
            for a in 0..3 {
                assert!(c[a] > 0.0, "({iy0},{iz0}) c[{a}] = {} must be > 0", c[a]);
                let mut axis_sum = 0.0;
                for b in &bonds {
                    let g = directional_bond_weight(c, b.xi, b.r0);
                    axis_sum += influence.omega(b.r0, delta) * g * b.xi[a] * b.xi[a] * b.weight;
                }
                let rel = (axis_sum - m_bulk / 3.0).abs() / (m_bulk / 3.0);
                assert!(rel < 1e-12, "({iy0},{iz0}) axis {a} rel = {rel}");
            }
        }
    }

    #[test]
    fn directional_surface_correction_conserves_momentum_and_recovers_interior_virial_stress() {
        // half = 6 with delta = 2.5*dx keeps the center point `c` AND all its
        // neighbors strictly in the bulk interior (c_w = [1, 1, 1]), while
        // outer layers |x| >= 4 sit in the free-surface skin with c_w != 1.
        let (c, mut atoms, registry, table, mut cfg) =
            make_virial_test_lattice(6, 0.001, 0.0025, 1.0e9, 0.3);
        cfg.surface_correction = SurfaceCorrection::Directional;
        let pd = registry.expect::<PeriAtom>("test");
        let mut st = registry.expect_mut::<PeriStateAtom>("test");
        let bonds = registry.expect::<BondStore>("test");
        let map = TagIndex::build(&atoms);

        // Build directional moment matrices and weights for all points on the finite block.
        let n = atoms.len();
        let mut m_bulk = 0.0f64;
        let mut mats = vec![[[0.0f64; 3]; 3]; n];
        for (i, mat) in mats.iter_mut().enumerate() {
            let mut ref_bonds = Vec::new();
            for b in &bonds.bonds[i] {
                if let Some(j) = map.get(b.partner_tag) {
                    let xi = [
                        pd.ref_pos[j][0] - pd.ref_pos[i][0],
                        pd.ref_pos[j][1] - pd.ref_pos[i][1],
                        pd.ref_pos[j][2] - pd.ref_pos[i][2],
                    ];
                    let frac = cfg.partial_volume.fraction(b.r0, table.horizon, cell_spacing(pd.volume[j]));
                    ref_bonds.push(RefBond { xi, r0: b.r0, weight: frac * pd.volume[j] });
                }
            }
            let m_raw: f64 = ref_bonds
                .iter()
                .map(|rb| cfg.influence.omega(rb.r0, table.horizon) * rb.r0 * rb.r0 * rb.weight)
                .sum();
            m_bulk = m_bulk.max(m_raw);
            *mat = directional_moment_matrix(&ref_bonds, cfg.influence, table.horizon);
        }
        for (i, &mat) in mats.iter().enumerate() {
            let c_w = solve_directional_weights(mat, m_bulk);
            st.surface_directional[i] = c_w;
            let mut m_eff = 0.0;
            for row in &mat {
                for (m_ab, c_b) in row.iter().zip(c_w.iter()) {
                    m_eff += m_ab * c_b;
                }
            }
            st.weighted_volume[i] = m_eff;
        }

        // Apply a non-uniform axial + transverse strain field so boundary and interior both carry force.
        for i in 0..n {
            let r = pd.ref_pos[i];
            atoms.pos[i][0] = (r[0] + 1.0e-4 * r[0] + 2.0e-5 * r[1] * r[1] / 0.004) as soil_core::Real;
            atoms.pos[i][1] = (r[1] - 3.0e-5 * r[1]) as soil_core::Real;
            atoms.pos[i][2] = (r[2] - 3.0e-5 * r[2]) as soil_core::Real;
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);

        // Global force sum must vanish to machine precision (pairwise symmetry).
        let mut f_sum = [0.0f64; 3];
        let mut f_max = 0.0f64;
        for i in 0..n {
            let fi = state_force_on_point(i, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
            for a in 0..3 {
                f_sum[a] += fi[a];
                f_max = f_max.max(fi[a].abs());
            }
        }
        assert!(f_max > 0.0);
        for (a, &val) in f_sum.iter().enumerate() {
            assert!(
                val.abs() <= 1.0e-12 * f_max * (n as f64),
                "directional force sum[{a}] = {val} vs f_max = {f_max}",
            );
        }

        // Under uniform hydrostatic strain, interior virial stress matches
        // (1 + eps) * 3 K eps (deformed-configuration virial factor).
        let eps = 1.0e-4;
        for i in 0..n {
            for a in 0..3 {
                atoms.pos[i][a] = ((1.0 + eps) * pd.ref_pos[i][a]) as soil_core::Real;
            }
        }
        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let sig = state_virial_stress_on_point(c, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        let expected = 3.0 * table.materials[0].bulk_modulus * eps * (1.0 + eps);
        for (a, &val) in sig.iter().enumerate().take(3) {
            let rel = (val - expected).abs() / expected.abs();
            assert!(rel < 1.0e-10, "interior directional sigma[{a}] = {val} vs {expected} (rel {rel})");
        }
    }

    #[test]
    fn state_config_deserializes_dim_with_3d_default() {
        let load = |toml_str: &str| -> StateConfig {
            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(toml_str));
            soil_core::Config::load::<StateConfig>(&mut app, "peri_state")
        };

        let def = load("");
        assert_eq!(def.dim, 3);
        assert_eq!(StateConfig::default().dim, 3);

        let c1 = load("[peri_state]\npartial_volume = \"linear\"\ndim = 1\n");
        assert_eq!(c1.dim, 1);

        let c2 = load("[peri_state]\npartial_volume = \"linear\"\ndim = \"two\"\n");
        assert_eq!(c2.dim, 2);
    }

    pub(crate) fn state_plugin_partial_volume_linear_is_dim_aware_in_1d_and_2d() {
        use std::sync::{Arc, Mutex};

        let dx = 1.0e-3;
        let delta = 2.2 * dx; // exact linear straddle at r = 2*dx (frac = 0.7), excludes r = 3*dx.
        let eps = 1.0e-4;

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
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.007, {max_y}, {dx}]
spacing = {dx}
dim = {dim}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "none"
dim = {dim}

[run]
steps = 1
dt = 1.0e-9
"#
            );

            let mut app = App::new();
            app.add_resource(soil_core::Config::from_str(&toml_str));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::GroupPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(soil_peri_atom::PeriLatticePlugin)
                .add_plugins(PeriStatePlugin);

            // Apply isotropic stretch (1 + eps) * ref_pos in PreForce before dilatation.
            app.add_update_system(
                (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("strain");
                    for i in 0..atoms.nlocal() as usize {
                        for a in 0..3 {
                            atoms.pos[i][a] = ((1.0 + eps) * pd.ref_pos[i][a]) as soil_core::Real;
                        }
                    }
                })
                .before("peri_state_dilatation"),
                ParticleSimScheduleSet::PreForce,
            );

            let out = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64, 0.0f64)));
            let sink = Arc::clone(&out);
            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let pd = registry.expect::<PeriAtom>("check");
                    let st = registry.expect::<PeriStateAtom>("check");
                    let bonds = registry.expect::<BondStore>("check");
                    let nlocal = atoms.nlocal() as usize;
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
                    let f = atoms.force[best_i];
                    let fmag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                    *sink.lock().unwrap() = (
                        bonds.bonds[best_i].len(),
                        st.weighted_volume[best_i],
                        st.theta[best_i],
                        fmag,
                    );
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let (nbonds, m_i, theta_i, fmag) = *out.lock().unwrap();
            if dim == 1 {
                // 4 bonds: +/-dx (frac=1) and +/-2dx (frac=0.7).
                // With omega(r) = 1/r, m = sum (1/r) * r^2 * frac * V = sum r * frac * dx.
                assert_eq!(nbonds, 4, "1-D state family must have exactly 4 bonds");
                let expected_m = 2.0 * (1.0 * dx * dx + 0.7 * (2.0 * dx) * dx);
                let rel_m = (m_i - expected_m).abs() / expected_m;
                assert!(
                    rel_m < 1.0e-12,
                    "1-D weighted volume mismatch: got {m_i}, expected {expected_m}, rel={rel_m:.3e}"
                );
            } else {
                assert_eq!(nbonds, 20, "2-D state family must have exactly 20 bonds");
                assert!(m_i > 0.0);
            }
            let rel_theta = (theta_i - 3.0 * eps).abs() / (3.0 * eps);
            assert!(
                rel_theta < 1.0e-11,
                "dim={dim}: isotropic stretch must give theta = 3*eps, got {theta_i} (rel={rel_theta:.3e})"
            );
            let vol = soil_peri_atom::lattice_cell_volume(dx, dim as u8);
            let f_scale = 9.0 * (2.0 * 3.0e9 / 3.0) * eps * vol * vol / m_i;
            assert!(
                fmag <= 1.0e-9 * f_scale,
                "dim={dim}: interior force under isotropic stretch must vanish, got {fmag:.3e} vs scale {f_scale:.3e}"
            );
        }
    }

    fn make_test_fixture(
        positions: &[[f64; 3]],
        vol: f64,
        horizon: f64,
        youngs: f64,
        nu: f64,
        critical_stretch: f64,
        cfg: &StateConfig,
    ) -> (Atom, PeriAtom, PeriStateAtom, BondStore, PeriMaterialTable) {
        let n = positions.len();
        let mut atoms = Atom::new();
        for (idx, &pos) in positions.iter().enumerate() {
            // SAFETY: core-only unit-test fixture with no registered AtomData
            // extensions; layout is installed immediately below.
            unsafe { atoms.push_test_atom((idx + 1) as u32, pos, horizon, 1.0) };
            atoms.origin_index[idx] = -1;
            atoms.is_ghost[idx] = false;
            atoms.atom_type[idx] = 0;
        }
        // SAFETY: nlocal == n == pushed rows, nghost == 0.
        unsafe { atoms.set_layout_unchecked(n as u32, 0, n as u64) };

        let k_bb = youngs / (3.0 * (1.0 - 2.0 * 0.25));
        let table = PeriMaterialTable {
            horizon,
            materials: vec![soil_peri_atom::PeriMaterial {
                name: "test".to_string(),
                density: 1000.0,
                youngs_mod: youngs,
                poisson_ratio: nu,
                bulk_modulus: youngs / (3.0 * (1.0 - 2.0 * nu)),
                shear_modulus: youngs / (2.0 * (1.0 + nu)),
                micromodulus: 18.0 * k_bb / (PI * horizon.powi(4)),
                critical_stretch,
            }],
            ..Default::default()
        };

        let mut bond_store = BondStore::new();
        bond_store.bonds = vec![Vec::new(); n];
        let mut pd = PeriAtom {
            ref_pos: positions.to_vec(),
            volume: vec![vol; n],
            n0: vec![0.0; n],
            damage: vec![0.0; n],
        };
        let mut st = PeriStateAtom {
            theta: vec![0.0; n],
            weighted_volume: vec![0.0; n],
            ref_weighted_volume: vec![0.0; n],
            intact_weighted_volume: vec![0.0; n],
            surface_dilatation: vec![1.0; n],
            surface_deviatoric: vec![1.0; n],
            surface_directional: vec![[1.0; 3]; n],
            thermal_stretch: vec![0.0; n],
        };

        let dx = cell_spacing(vol);
        let search = cfg.partial_volume.search_radius(horizon, dx);
        for i in 0..n {
            let mut m_disc = 0.0;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = [
                    positions[j][0] - positions[i][0],
                    positions[j][1] - positions[i][1],
                    positions[j][2] - positions[i][2],
                ];
                let r0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if r0 > 0.0 && r0 <= search {
                    bond_store.bonds[i].push(BondEntry {
                        partner_tag: atoms.tag[j],
                        bond_type: BOND_INTACT,
                        r0,
                    });
                    let frac = cfg.partial_volume.fraction(r0, horizon, dx);
                    if frac > 0.0 {
                        m_disc += cfg.influence.omega(r0, horizon) * r0 * r0 * frac * vol;
                    }
                }
            }
            pd.n0[i] = bond_store.bonds[i].len() as f64;
            let m_used = match cfg.weighted_volume {
                WeightedVolumeMode::Discrete => m_disc,
                WeightedVolumeMode::Analytic => cfg.influence.analytic_weighted_volume(horizon),
            };
            st.weighted_volume[i] = m_used;
            st.ref_weighted_volume[i] = m_used;
            st.intact_weighted_volume[i] = m_disc;
        }

        (atoms, pd, st, bond_store, table)
    }

    #[test]
    fn lps_critical_stretch_and_fracture_energy_round_trip_all_influences() {
        let g0 = 135.0;
        let e = 72.0e9;
        let delta = 0.003;
        for nu in [0.0, 0.22, 0.25, 0.35] {
            let k = e / (3.0 * (1.0 - 2.0 * nu));
            for inf in [
                InfluenceFn::InverseLength,
                InfluenceFn::Constant,
                InfluenceFn::LinearDecay,
            ] {
                let s0 = lps_critical_stretch(g0, k, delta, inf);
                assert!(s0 > 0.0 && s0.is_finite());
                let g_back = lps_fracture_energy(s0, k, delta, inf);
                assert!(
                    (g_back - g0).abs() / g0 < 1e-14,
                    "round-trip failed for nu={nu}, inf={inf:?}: {g_back} vs {g0}"
                );
            }
        }
        // At nu = 1/4 with InverseLength, matches Silling & Askari (2005).
        let k_bb = 2.0 * e / 3.0;
        let s0_lps = lps_critical_stretch(g0, k_bb, delta, InfluenceFn::InverseLength);
        let s0_bb = (5.0 * g0 / (9.0 * k_bb * delta)).sqrt();
        assert!((s0_lps - s0_bb).abs() / s0_bb < 1e-15);

        // Verify griffith_factor() against direct 1-D radial quadrature of the
        // 3-D crack-plane crossing integral:
        //   C_ω = (9π / (m δ)) ∫₀^δ ω(r) r⁵ dr
        let n_quad = 10_000usize;
        let dr = delta / n_quad as f64;
        for inf in [
            InfluenceFn::InverseLength,
            InfluenceFn::Constant,
            InfluenceFn::LinearDecay,
        ] {
            let m = inf.analytic_weighted_volume(delta);
            let mut integral = 0.0f64;
            for k_idx in 0..n_quad {
                let r = (k_idx as f64 + 0.5) * dr;
                integral += inf.omega(r, delta) * r.powi(5) * dr;
            }
            let c_num = (9.0 * PI / (m * delta)) * integral;
            let c_exact = inf.griffith_factor();
            assert!(
                (c_num - c_exact).abs() / c_exact < 1e-6,
                "griffith_factor mismatch for {inf:?}: exact={c_exact}, quad={c_num}"
            );
        }
    }

    #[test]
    fn critical_stretch_breaks_overstretched_bonds_irreversibly_and_updates_damage() {
        let cfg = StateConfig {
            partial_volume: PartialVolumeScheme::None,
            ..Default::default()
        };
        let (mut atoms, mut pd, mut st, mut bonds, table) = make_test_fixture(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            1.0,
            1.2,
            10.0e9,
            0.3,
            0.01,
            &cfg,
        );
        let map = tag_index_map(&atoms);
        let m_center_initial = st.intact_weighted_volume[1];

        // Stretch right bond (1-2) to 0.02 > 0.01; left bond (0-1) stays at 0.0.
        atoms.pos[2][0] = 2.02;
        let broken = break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken, 2, "both endpoints of bond (1,2) must break");
        assert!((pd.damage[0] - 0.0).abs() < 1e-15);
        assert!((pd.damage[1] - 0.5).abs() < 1e-15);
        assert!((pd.damage[2] - 1.0).abs() < 1e-15);
        assert!(
            (st.intact_weighted_volume[1] - 0.5 * m_center_initial).abs() < 1e-14,
            "intact_weighted_volume must drop by half on center point"
        );
        assert_eq!(st.intact_weighted_volume[2], 0.0);
        assert_eq!(st.weighted_volume[2], 0.0);

        // Unloading point 2 back to reference position must NOT heal the broken bond.
        atoms.pos[2][0] = 2.0;
        let broken_again =
            break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken_again, 0);
        assert!((pd.damage[1] - 0.5).abs() < 1e-15);
        assert!((pd.damage[2] - 1.0).abs() < 1e-15);
        let f2 = state_force_on_point(2, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        assert_eq!(f2, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn thermal_stretch_aware_mechanical_stretch_governs_breakage() {
        let cfg = StateConfig {
            partial_volume: PartialVolumeScheme::None,
            ..Default::default()
        };
        let (mut atoms, mut pd, mut st, mut bonds, table) = make_test_fixture(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            1.0,
            1.5,
            10.0e9,
            0.3,
            0.01,
            &cfg,
        );
        let map = tag_index_map(&atoms);

        // Case 1: Free thermal expansion s = 0.02 > s0 = 0.01, with matching
        // thermal_stretch = 0.02 -> mechanical_stretch = 0 -> NO breakage.
        atoms.pos[1][0] = 1.02;
        st.thermal_stretch = vec![0.02, 0.02];
        let broken = break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken, 0, "stress-free thermal expansion must not break bonds");
        assert_eq!(pd.damage[0], 0.0);
        assert_eq!(pd.damage[1], 0.0);

        // Case 2: Non-uniform endpoint thermal stretch with mean 0.02 -> still 0.
        st.thermal_stretch = vec![0.01, 0.03];
        let broken = break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken, 0);

        // Case 3: Constrained cooling (geometric stretch = 0, thermal_stretch = -0.015)
        // -> mechanical_stretch = +0.015 > s0 = 0.01 -> BOTH endpoints break.
        atoms.pos[1][0] = 1.0;
        st.thermal_stretch = vec![-0.015, -0.015];
        let broken = break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken, 2, "constrained cooling exceeding s0 must break bond");
        assert!((pd.damage[0] - 1.0).abs() < 1e-15);
        assert!((pd.damage[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn weighted_volume_bookkeeping_reference_vs_current_and_singularity_guard() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        // Reference mode: weighted_volume stays at m_0 when partial bonds break.
        let cfg_ref = StateConfig {
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            ..Default::default()
        };
        let (mut atoms, mut pd, mut st, mut bonds, table) =
            make_test_fixture(&positions, 1.0, 1.2, 10.0e9, 0.3, 0.01, &cfg_ref);
        let map = tag_index_map(&atoms);
        let m0 = st.ref_weighted_volume[0];
        atoms.pos[1][0] = 1.05; // breaks bond (0, 1) -> 1 of 4 broken on point 0
        break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg_ref, &map);
        assert!((pd.damage[0] - 0.25).abs() < 1e-15);
        assert!((st.weighted_volume[0] - m0).abs() < 1e-15);
        assert!((st.intact_weighted_volume[0] - 0.75 * m0).abs() < 1e-15);

        // Current mode with min_weighted_volume_ratio = 0.4:
        // 1 broken (75% intact >= 40%) -> weighted_volume updates to 0.75 * m0.
        // 3 broken (25% intact < 40%) -> singularity guard zeroes weighted_volume.
        let cfg_cur = StateConfig {
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.4,
            ..Default::default()
        };
        let (mut atoms, mut pd, mut st, mut bonds, table) =
            make_test_fixture(&positions, 1.0, 1.2, 10.0e9, 0.3, 0.01, &cfg_cur);
        let map = tag_index_map(&atoms);
        let m0 = st.ref_weighted_volume[0];

        atoms.pos[1][0] = 1.05;
        break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg_cur, &map);
        assert!((st.weighted_volume[0] - 0.75 * m0).abs() < 1e-15);

        atoms.pos[2][0] = -1.05;
        atoms.pos[3][1] = 1.05;
        break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg_cur, &map);
        assert!((pd.damage[0] - 0.75).abs() < 1e-15);
        assert!((st.intact_weighted_volume[0] - 0.25 * m0).abs() < 1e-15);
        assert_eq!(
            st.weighted_volume[0], 0.0,
            "singularity guard must zero active weighted_volume below min_weighted_volume_ratio"
        );
    }

    #[test]
    fn elastic_infinite_critical_stretch_never_breaks() {
        let cfg = StateConfig {
            partial_volume: PartialVolumeScheme::None,
            ..Default::default()
        };
        let (mut atoms, mut pd, mut st, mut bonds, table) = make_test_fixture(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            1.0,
            1.5,
            10.0e9,
            0.3,
            f64::INFINITY,
            &cfg,
        );
        let map = tag_index_map(&atoms);
        atoms.pos[1][0] = 10.0;
        let broken = break_state_bonds(&atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &map);
        assert_eq!(broken, 0);
        assert_eq!(pd.damage[0], 0.0);
    }

    #[test]
    fn state_based_with_breakage_reduces_to_bond_based_at_nu_quarter() {
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Analytic,
            surface_correction: SurfaceCorrection::None,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            ..Default::default()
        };
        let horizon = 1.5;
        let vol = 1.0;
        let youngs = 72.0e9;
        let (mut atoms, mut pd, mut st, mut bonds, table) = make_test_fixture(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            vol,
            horizon,
            youngs,
            0.25,
            0.01,
            &cfg,
        );
        let map = tag_index_map(&atoms);
        // Stretch bond (0, 1) to 0.005 (intact), break bond (1, 2) at 0.02 > 0.01.
        atoms.pos[1][0] = 1.005;
        atoms.pos[2][0] = 2.03;
        let mut domain = Domain::new();
        domain.boundary_type = [soil_core::BoundaryType::Fixed; 3];
        let broken = update_state_bonds_and_dilatation_in_domain(
            &atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &domain, &map,
        );
        assert_eq!(broken, 2);

        let f0 = state_force_on_point(0, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        let f1 = state_force_on_point(1, &atoms, &pd, &st, &bonds, &table, &cfg, &map);
        let c_bb = table.materials[0].micromodulus;
        let actual_s = 1.005f64 - 1.0f64;
        let expected_fx = c_bb * actual_s * vol * vol;
        assert!(
            (f0[0] - expected_fx).abs() / expected_fx < 1e-14,
            "f0={f0:?} vs expected={expected_fx}"
        );
        assert!(
            (f1[0] + expected_fx).abs() / expected_fx < 1e-14,
            "f1={f1:?} vs expected={}",
            -expected_fx
        );
    }

    #[test]
    fn tag_index_rebuild_reuses_capacity() {
        let cfg = StateConfig::default();
        let (atoms, _, _, _, _) = make_test_fixture(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            1.0,
            1.5,
            10.0e9,
            0.3,
            f64::INFINITY,
            &cfg,
        );
        let mut idx = TagIndex::new();
        idx.rebuild(&atoms);
        let cap = idx.table.capacity();
        let ptr = idx.table.as_ptr();
        idx.rebuild(&atoms);
        assert_eq!(idx.table.capacity(), cap);
        assert_eq!(idx.table.as_ptr(), ptr);
        assert_eq!(idx.get(1), Some(0));
        assert_eq!(idx.get(2), Some(1));
        assert_eq!(idx.get(3), Some(2));
        assert_eq!(idx.get(99), None);

        // Shrinking max_tag must not leave stale entries behind and must keep capacity.
        let (smaller, _, _, _, _) = make_test_fixture(
            &[[0.0, 0.0, 0.0]],
            1.0,
            1.5,
            10.0e9,
            0.3,
            f64::INFINITY,
            &cfg,
        );
        idx.rebuild(&smaller);
        assert_eq!(idx.table.capacity(), cap);
        assert_eq!(idx.table.as_ptr(), ptr);
        assert_eq!(idx.get(1), Some(0));
        assert_eq!(idx.get(2), None);
        assert_eq!(idx.get(3), None);

        // StateWorkspace::refresh_cell_dx reuses backing capacity without reallocating.
        let mut ws = StateWorkspace::default();
        ws.refresh_cell_dx(&[1.0, 8.0, 27.0]);
        let dx_cap = ws.cell_dx.capacity();
        let dx_ptr = ws.cell_dx.as_ptr();
        ws.refresh_cell_dx(&[8.0, 27.0]);
        assert_eq!(ws.cell_dx.capacity(), dx_cap);
        assert_eq!(ws.cell_dx.as_ptr(), dx_ptr);
        assert!((ws.cell_dx[0] - 2.0).abs() < 1e-15);
        assert!((ws.cell_dx[1] - 3.0).abs() < 1e-15);

        ws.refresh_cell_dx_for_dim(&[4.0, 9.0], 2);
        assert_eq!(ws.cell_dx.capacity(), dx_cap);
        assert_eq!(ws.cell_dx.as_ptr(), dx_ptr);
        assert!((ws.cell_dx[0] - 2.0).abs() < 1e-15);
        assert!((ws.cell_dx[1] - 3.0).abs() < 1e-15);

        ws.refresh_cell_dx_for_dim(&[2.5, 5.0], 1);
        assert_eq!(ws.cell_dx.capacity(), dx_cap);
        assert_eq!(ws.cell_dx.as_ptr(), dx_ptr);
        assert!((ws.cell_dx[0] - 2.5).abs() < 1e-15);
        assert!((ws.cell_dx[1] - 5.0).abs() < 1e-15);
    }

    #[test]
    fn fused_pass_matches_compute_dilatation_with_directional_surface_correction() {
        let (_c, mut atoms, registry, table, mut cfg) =
            make_virial_test_lattice(3, 0.001, 0.0025, 1.0e9, 0.3);
        cfg.surface_correction = SurfaceCorrection::Directional;
        let mut pd = registry.expect_mut::<PeriAtom>("test");
        let mut st = registry.expect_mut::<PeriStateAtom>("test");
        let mut bonds = registry.expect_mut::<BondStore>("test");
        let map = TagIndex::build(&atoms);
        let n = atoms.len();

        let mut m_bulk = 0.0f64;
        let mut mats = vec![[[0.0f64; 3]; 3]; n];
        for (i, mat) in mats.iter_mut().enumerate() {
            let mut ref_bonds = Vec::new();
            for b in &bonds.bonds[i] {
                if let Some(j) = map.get(b.partner_tag) {
                    let xi = [
                        pd.ref_pos[j][0] - pd.ref_pos[i][0],
                        pd.ref_pos[j][1] - pd.ref_pos[i][1],
                        pd.ref_pos[j][2] - pd.ref_pos[i][2],
                    ];
                    let frac = cfg
                        .partial_volume
                        .fraction(b.r0, table.horizon, cell_spacing(pd.volume[j]));
                    ref_bonds.push(RefBond {
                        xi,
                        r0: b.r0,
                        weight: frac * pd.volume[j],
                    });
                }
            }
            let m_raw: f64 = ref_bonds
                .iter()
                .map(|rb| cfg.influence.omega(rb.r0, table.horizon) * rb.r0 * rb.r0 * rb.weight)
                .sum();
            m_bulk = m_bulk.max(m_raw);
            *mat = directional_moment_matrix(&ref_bonds, cfg.influence, table.horizon);
        }
        for (i, &mat) in mats.iter().enumerate() {
            let c_w = solve_directional_weights(mat, m_bulk);
            st.surface_directional[i] = c_w;
            let mut m_eff = 0.0;
            for row in &mat {
                for (m_ab, c_b) in row.iter().zip(c_w.iter()) {
                    m_eff += m_ab * c_b;
                }
            }
            st.weighted_volume[i] = m_eff;
            st.ref_weighted_volume[i] = m_eff;
            st.intact_weighted_volume[i] = m_eff;
        }
        for i in 0..n {
            let r = pd.ref_pos[i];
            atoms.pos[i][0] = (r[0] * 1.0002) as soil_core::Real;
            atoms.pos[i][1] = (r[1] * 0.9999) as soil_core::Real;
            atoms.pos[i][2] = (r[2] * 0.9999) as soil_core::Real;
        }

        compute_dilatation(&atoms, &pd, &mut st, &bonds, &table, &cfg, &map);
        let theta_ref = st.theta.clone();

        let mut domain = Domain::new();
        domain.boundary_type = [soil_core::BoundaryType::Fixed; 3];
        st.theta.fill(0.0);
        let broken = update_state_bonds_and_dilatation_in_domain(
            &atoms, &mut pd, &mut st, &mut bonds, &table, &cfg, &domain, &map,
        );
        assert_eq!(broken, 0);
        for (i, &th_ref) in theta_ref.iter().enumerate().take(n) {
            assert!(
                (st.theta[i] - th_ref).abs() <= 1e-14 * th_ref.abs().max(1.0),
                "point {i}: fused theta {} vs compute_dilatation {}",
                st.theta[i],
                th_ref
            );
            assert!(
                (st.intact_weighted_volume[i] - st.ref_weighted_volume[i]).abs()
                    <= 1e-13 * st.ref_weighted_volume[i],
                "point {i}: intact_m {} vs ref_m {}",
                st.intact_weighted_volume[i],
                st.ref_weighted_volume[i]
            );
        }
    }

    #[test]
    fn refresh_damage_in_domain_wraps_periodic_directional_bonds() {
        let dx = 0.001;
        let box_z = 0.010;
        let vol = dx * dx * dx;
        let positions = [[0.0, 0.0, 0.0005], [0.0, 0.0, 0.0095]];
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::Directional,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.0,
        };
        let (atoms, mut pd, mut st, mut bonds, table) =
            make_test_fixture(&positions, vol, 0.003, 1.0e9, 0.3, f64::INFINITY, &cfg);
        bonds.bonds[0].clear();
        bonds.bonds[0].push(BondEntry {
            partner_tag: 2,
            bond_type: BOND_INTACT,
            r0: dx,
        });
        bonds.bonds[1].push(BondEntry {
            partner_tag: 1,
            bond_type: BOND_INTACT,
            r0: dx,
        });
        pd.n0 = vec![1.0, 1.0];
        st.surface_directional = vec![[1.0, 1.0, 2.0]; 2];
        st.weighted_volume = vec![1.0, 1.0];
        st.ref_weighted_volume = vec![1.0, 1.0];

        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Periodic,
        ];
        domain.size = [0.01, 0.01, box_z];
        let map = TagIndex::build(&atoms);

        refresh_state_damage_and_weighted_volume_in_domain(
            &atoms, &mut pd, &mut st, &bonds, &table, &cfg, &domain, &map,
        );
        // Wrapped xi_ref = [0, 0, -dx], so n_z^2 = 1 and g(n) = c_z = 2.0.
        // Expected m_intact = (1/dx) * 2.0 * dx^2 * vol = 2.0 * dx * vol.
        let expected = 2.0 * dx * vol;
        assert!(
            (st.intact_weighted_volume[0] - expected).abs() < 1e-24,
            "got {}, expected {expected}",
            st.intact_weighted_volume[0]
        );
        assert!(
            (st.intact_weighted_volume[1] - expected).abs() < 1e-24,
            "got {}, expected {expected}",
            st.intact_weighted_volume[1]
        );
    }

    #[test]
    fn refresh_damage_in_domain_handles_broken_bonds_and_contrasts_unwrapped() {
        let dx = 0.001;
        let box_x = 0.010;
        let vol = dx * dx * dx;
        let positions = [
            [0.0005, 0.005, 0.005],
            [0.0095, 0.005, 0.005], // wraps across periodic x at distance dx
            [0.0005, 0.006, 0.005], // broken bond along y
        ];
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::None,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::Directional,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Current,
            min_weighted_volume_ratio: 0.0,
        };
        let (atoms, mut pd, mut st, mut bonds, table) =
            make_test_fixture(&positions, vol, 0.003, 1.0e9, 0.3, f64::INFINITY, &cfg);
        bonds.bonds[0].clear();
        bonds.bonds[0].push(BondEntry {
            partner_tag: 2,
            bond_type: BOND_INTACT,
            r0: dx,
        });
        bonds.bonds[0].push(BondEntry {
            partner_tag: 3,
            bond_type: BOND_BROKEN,
            r0: dx,
        });
        pd.n0 = vec![2.0, 1.0, 1.0];
        st.surface_directional = vec![[3.0, 1.0, 1.0]; 3];
        st.weighted_volume = vec![1.0; 3];
        st.ref_weighted_volume = vec![1.0; 3];

        let mut domain = Domain::new();
        domain.boundary_type = [
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Fixed,
        ];
        domain.size = [box_x, 0.01, 0.01];
        let map = TagIndex::build(&atoms);

        refresh_state_damage_and_weighted_volume_in_domain(
            &atoms, &mut pd, &mut st, &bonds, &table, &cfg, &domain, &map,
        );
        let expected = 3.0 * dx * vol;
        assert!((pd.damage[0] - 0.5).abs() < 1e-15);
        assert!(
            (st.intact_weighted_volume[0] - expected).abs() < 1e-24,
            "wrapped m_intact got {}, expected {expected}",
            st.intact_weighted_volume[0]
        );
        assert!(
            (st.weighted_volume[0] - expected).abs() < 1e-24,
            "active weighted_volume got {}, expected {expected}",
            st.weighted_volume[0]
        );

        // Without periodic wrapping, raw_xi = 9*dx inflates directional weight by 81x.
        refresh_state_damage_and_weighted_volume(
            &atoms, &mut pd, &mut st, &bonds, &table, &cfg, &map,
        );
        assert!(
            st.intact_weighted_volume[0] > 50.0 * expected,
            "unwrapped refresh should inflate periodic directional weight, got {}",
            st.intact_weighted_volume[0]
        );
    }

    #[test]
    fn arbitrary_poisson_ratio_across_full_thermodynamic_range() {
        // OSB/LPS (Silling et al. 2007) carries independent dilatational (K)
        // and deviatoric (mu) force-state parts, so any nu in (-1, 1/2) is
        // admissible. Verify across auxetic, zero, bond-based (1/4) and
        // near-incompressible nu that
        //   (1) theta is exact under hydrostatic strain and e^d vanishes,
        //   (2) K is recovered exactly from the hydrostatic energy,
        //   (3) the recovered mu / mu_exact ratio is nu-independent (the
        //       geometric response does not depend on nu) and within the
        //       one-point quadrature error of the continuum value,
        //   (4) a complete-family point is in equilibrium under homogeneous
        //       hydrostatic strain to round-off.
        let dx = 1.0e-3;
        let delta = 3.0 * dx;
        let vol = dx * dx * dx;
        let youngs = 190.0e9;
        let n_side = 9;
        let mut positions = Vec::new();
        for iz in 0..n_side {
            for iy in 0..n_side {
                for ix in 0..n_side {
                    positions.push([ix as f64 * dx, iy as f64 * dx, iz as f64 * dx]);
                }
            }
        }
        let c = n_side / 2;
        let center = (c * n_side + c) * n_side + c; // complete interior family
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::Linear,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            min_weighted_volume_ratio: 0.05,
        };
        let eps = 1.0e-5;
        let mut mu_ratio_ref: Option<f64> = None;

        for &nu in &[-0.8, -0.5, -0.25, 0.0, 0.25, 0.30, 0.45, 0.49] {
            let k_exact = youngs / (3.0 * (1.0 - 2.0 * nu));
            let mu_exact = youngs / (2.0 * (1.0 + nu));

            // (1)+(2) hydrostatic strain eps*I: theta = 3 eps, e^d = 0.
            let (mut atoms_h, pd_h, mut st_h, bonds_h, table_h) =
                make_test_fixture(&positions, vol, delta, youngs, nu, f64::INFINITY, &cfg);
            for (i, p0) in positions.iter().enumerate() {
                atoms_h.pos[i] = p0.map(|c| c * (1.0 + eps));
            }
            let map_h = TagIndex::build(&atoms_h);
            compute_dilatation(&atoms_h, &pd_h, &mut st_h, &bonds_h, &table_h, &cfg, &map_h);
            let theta_h = st_h.theta[center];
            assert!(
                ((theta_h - 3.0 * eps) / (3.0 * eps)).abs() < 1.0e-9,
                "nu={nu}: hydrostatic theta={theta_h}, expected {}",
                3.0 * eps
            );
            let geom_h =
                compute_geometric_response(&atoms_h, &pd_h, &st_h, &bonds_h, &table_h, &cfg, &map_h);
            // e^d = e - theta r0/3 = r0 eps - r0 eps = 0 up to round-off of y - r0.
            assert!(
                geom_h[center][1] < 1.0e-18 * eps * eps,
                "nu={nu}: hydrostatic deviatoric response should vanish, got {}",
                geom_h[center][1]
            );
            let w_h =
                compute_energy_densities(&atoms_h, &pd_h, &st_h, &bonds_h, &table_h, &cfg, &map_h);
            let k_rec = 2.0 * (w_h[center][0] + w_h[center][1]) / ((3.0 * eps) * (3.0 * eps));
            assert!(
                ((k_rec - k_exact) / k_exact).abs() < 1.0e-8,
                "nu={nu}: K_rec={k_rec}, expected {k_exact}"
            );

            // (4) equilibrium of the complete-family centre point.
            let f_h = state_force_on_point(
                center, &atoms_h, &pd_h, &st_h, &bonds_h, &table_h, &cfg, &map_h,
            );
            let f_norm = (f_h[0] * f_h[0] + f_h[1] * f_h[1] + f_h[2] * f_h[2]).sqrt();
            // Scale: sum over the family of the magnitude of the two
            // force-state terms per bond, (3K theta + 15 mu e) V_i V_j / m.
            // The deviatoric part e^d = e - theta r0/3 is a difference of
            // nearly equal numbers, so round-off is amplified by ~1/eps;
            // 1e-9 of this scale is still far below any physical force.
            let m_c = st_h.weighted_volume[center];
            let n_fam = bonds_h.bonds[center].len() as f64;
            let f_scale =
                (3.0 * k_exact * 3.0 * eps + 15.0 * mu_exact * eps) * vol * vol / m_c * n_fam;
            assert!(
                f_norm < 1.0e-9 * f_scale,
                "nu={nu}: interior hydrostatic force residual {f_norm} (scale {f_scale})"
            );

            // (3) simple shear u_x = eps*y, u_y = eps*x (pure shear, eps_xy = eps):
            //     theta = 0 and continuum W = 2 mu eps^2.
            let (mut atoms_s, pd_s, mut st_s, bonds_s, table_s) =
                make_test_fixture(&positions, vol, delta, youngs, nu, f64::INFINITY, &cfg);
            for (i, p0) in positions.iter().enumerate() {
                atoms_s.pos[i][0] = p0[0] + eps * p0[1];
                atoms_s.pos[i][1] = p0[1] + eps * p0[0];
                atoms_s.pos[i][2] = p0[2];
            }
            let map_s = TagIndex::build(&atoms_s);
            compute_dilatation(&atoms_s, &pd_s, &mut st_s, &bonds_s, &table_s, &cfg, &map_s);
            assert!(
                st_s.theta[center].abs() < 1.0e-3 * eps,
                "nu={nu}: pure-shear theta should be ~0, got {}",
                st_s.theta[center]
            );
            let w_s =
                compute_energy_densities(&atoms_s, &pd_s, &st_s, &bonds_s, &table_s, &cfg, &map_s);
            assert!(w_s[center][1] > 0.0);
            let mu_rec = (w_s[center][0] + w_s[center][1]) / (2.0 * eps * eps);
            let ratio = mu_rec / mu_exact;
            assert!(
                (ratio - 1.0).abs() < 0.10,
                "nu={nu}: mu_rec={mu_rec}, expected {mu_exact} (ratio {ratio})"
            );
            match mu_ratio_ref {
                None => mu_ratio_ref = Some(ratio),
                Some(r) => assert!(
                    ((ratio - r) / r).abs() < 1.0e-9,
                    "nu={nu}: shear recovery ratio {ratio} differs from nu-independent value {r}"
                ),
            }
        }
    }

    #[test]
    fn canonical_partner_tag_order_gives_bit_exact_dilatation_and_force() {
        // The MPI decomposition changes the order in which a point's family is
        // discovered (cell scan over local + ghost rows). Every per-point
        // reduction is therefore order-canonicalized by global partner tag in
        // build_state_families. Verify that a reversed family, once
        // canonicalized, reproduces the forward-ordered family bit for bit
        // under a non-affine deformation.
        let dx = 1.0e-3;
        let delta = 2.5 * dx;
        let vol = dx * dx * dx;
        let mut positions = Vec::new();
        for iz in 0..4 {
            for iy in 0..4 {
                for ix in 0..4 {
                    positions.push([ix as f64 * dx, iy as f64 * dx, iz as f64 * dx]);
                }
            }
        }
        let cfg = StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::Linear,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::None,
            dim: 3,
            damage_weighted_volume: DamageWeightedVolume::Reference,
            min_weighted_volume_ratio: 0.05,
        };
        let (mut atoms_a, pd_a, mut st_a, mut bonds_a, table_a) =
            make_test_fixture(&positions, vol, delta, 190.0e9, 0.30, f64::INFINITY, &cfg);
        let (mut atoms_b, pd_b, mut st_b, mut bonds_b, table_b) =
            make_test_fixture(&positions, vol, delta, 190.0e9, 0.30, f64::INFINITY, &cfg);

        for (idx, p0) in positions.iter().enumerate() {
            let disp = [
                1.0e-4 * (p0[0] / dx) + 2.0e-5 * (p0[1] / dx).sin(),
                -0.7e-4 * (p0[1] / dx) + 1.5e-5 * (p0[2] / dx).cos(),
                0.5e-4 * (p0[2] / dx) + 1.0e-5 * (p0[0] / dx).sin(),
            ];
            for k in 0..3 {
                atoms_a.pos[idx][k] = p0[k] + disp[k] * dx;
                atoms_b.pos[idx][k] = p0[k] + disp[k] * dx;
            }
        }

        for b in &mut bonds_b.bonds {
            b.reverse();
        }
        for b in &mut bonds_a.bonds {
            b.sort_unstable_by_key(|e| e.partner_tag);
        }
        for b in &mut bonds_b.bonds {
            b.sort_unstable_by_key(|e| e.partner_tag);
        }

        let map_a = TagIndex::build(&atoms_a);
        let map_b = TagIndex::build(&atoms_b);
        compute_dilatation(&atoms_a, &pd_a, &mut st_a, &bonds_a, &table_a, &cfg, &map_a);
        compute_dilatation(&atoms_b, &pd_b, &mut st_b, &bonds_b, &table_b, &cfg, &map_b);

        for i in 0..positions.len() {
            assert_eq!(
                st_a.theta[i].to_bits(),
                st_b.theta[i].to_bits(),
                "atom {i}: dilatation not bit-identical"
            );
            let fa =
                state_force_on_point(i, &atoms_a, &pd_a, &st_a, &bonds_a, &table_a, &cfg, &map_a);
            let fb =
                state_force_on_point(i, &atoms_b, &pd_b, &st_b, &bonds_b, &table_b, &cfg, &map_b);
            for k in 0..3 {
                assert_eq!(
                    fa[k].to_bits(),
                    fb[k].to_bits(),
                    "atom {i} component {k}: force not bit-identical"
                );
            }
        }
    }
}

#[cfg(test)]
mod mpi_app_suite {
    /// The single `#[test]` in this binary that builds GRASS `App`s with
    /// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
    /// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
    /// `App`-driven test here as a case, not as its own `#[test]`.
    #[test]
    fn mpi_app_cases() {
        soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
            crate::tests::state_plugin_partial_volume_linear_is_dim_aware_in_1d_and_2d,
        ]);
    }
}
