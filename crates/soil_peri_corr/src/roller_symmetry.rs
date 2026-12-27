//! Untruncated `2*delta` antisymmetric roller-symmetry mirror collar plugin
//! (`RollerSymmetryCollarPlugin`) and allocation-free SoA kernels for
//! correspondence peridynamics.
//!
//! # Method
//!
//! On a frictionless planar symmetry / roller boundary `X[axis] = face`:
//! - The normal displacement component is antisymmetric (odd) across the plane:
//!   `u_mirror[axis] = -u_phys[axis]`, equivalently
//!   `x_mirror[axis] = 2 * face - x_phys[axis]`.
//! - The two transverse displacement components are symmetric (even) across the
//!   plane: `u_mirror[t] = +u_phys[t]`, equivalently `x_mirror[t] = x_phys[t]`
//!   for `t != axis`, leaving tangential slip and lateral Poisson expansion
//!   unconstrained.
//!
//! In non-ordinary state-based (correspondence) peridynamics (`soil_peri_corr`), the
//! nodal force on a physical point `i` adjacent to the symmetry plane depends
//! on both `P_i(F_i) K_i^{-1}` and `P_j(F_j) K_j^{-1}` of its collar neighbors
//! `j` within distance `delta` beyond `face`. For every inner collar point `j`
//! in `[face - delta, face)` (for a `Low` face) to possess a full, untruncated
//! spherical horizon — and therefore an exact nonlocal shape tensor `K_j`,
//! deformation gradient `F_j`, and first Piola–Kirchhoff stress `P_j` — the
//! fictitious mirror collar must extend at least `2 * delta` beyond `face`
//! (Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E., 2007,
//! "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*
//! 88(2), 151–184, doi:10.1007/s10659-007-9125-1).
//!
//! Inner collar points (`distance <= delta`) obtain their exact mirrored
//! deformation gradient from both physical points and outer collar points
//! (`delta < distance <= 2 * delta`). Outer collar points never enter the
//! horizon of any physical point; only their reflected deformed positions enter
//! `F_j` of the inner collar points.
//!
//! # Scheduling & MPI
//!
//! [`RollerSymmetryCollarPlugin`] schedules three systems:
//! 1. [`roller_symmetry_apply_system`] in [`ParticleSimScheduleSet::PreForce`]
//!    (`.before("peri_corr_kinematics")`): mirrors collar positions from their
//!    physical reference partners, zeroes collar velocities, and clamps the
//!    normal coordinate/velocity of any on-plane points (`|X[axis] - face| <= tol`).
//!    When an MPI decomposition places a collar point and its physical partner
//!    on different ranks (up to `4 * delta` apart, beyond the `delta` ghost
//!    halo), the prebuilt peer plan exchanges partner positions via
//!    `CommResource::sendrecv_batch_f64_into` using pre-allocated buffers.
//! 2. [`corr_ghost_sync`] in
//!    [`ParticleSimScheduleSet::PreForce`]
//!    (`.after(ROLLER_SYMMETRY_APPLY_LABEL).before("peri_corr_kinematics")`):
//!    forwards updated collar positions to neighbor ghosts before
//!    `peri_corr_kinematics` computes `F` and `P K^{-1}`.
//! 3. [`roller_symmetry_post_force_system`] in [`ParticleSimScheduleSet::PostForce`]:
//!    accumulates rank-local collar reaction forces and zeroes forces and
//!    velocities on collar points (and normal force/velocity on on-plane
//!    points) so explicit integration neither drifts collar points nor adds
//!    spurious kinetic energy to global relaxers such as
//!    [`CundallRelaxPlugin`](crate::CundallRelaxPlugin).
//!
//! # Layout and future GPU path
//!
//! The per-step hot loops ([`apply_roller_symmetry_pairs_soa`],
//! [`apply_roller_symmetry_remote_soa`], [`apply_roller_symmetry_on_plane_soa`],
//! [`pack_partner_positions_soa`], [`zero_roller_collar_forces_soa`]) operate
//! directly on contiguous SoA slices with zero heap allocations, no hash-map
//! lookups, and no `f64` atomics: each collar point is written exclusively by
//! its own slot in the precomputed flat index arrays.

use std::collections::HashMap;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriMaterialTable};
use serde::Deserialize;
use soil_core::{
    Atom, AtomDataRegistry, CommResource, Config, Domain, ParticleSimScheduleSet, Real, SendRecvOp,
};

use crate::plugin::corr_ghost_sync;

/// Schedule label for [`roller_symmetry_apply_system`].
pub const ROLLER_SYMMETRY_APPLY_LABEL: &str = "peri_corr_roller_symmetry_apply";

/// Schedule label for the [`corr_ghost_sync`] pass scheduled immediately after
/// [`roller_symmetry_apply_system`] and before `"peri_corr_kinematics"`.
pub const ROLLER_SYMMETRY_GHOST_SYNC_LABEL: &str = "peri_corr_roller_symmetry_ghost_sync";

/// Schedule label for [`roller_symmetry_post_force_system`].
pub const ROLLER_SYMMETRY_POST_FORCE_LABEL: &str = "peri_corr_roller_symmetry_post_force";

/// Default TOML section name read by [`RollerSymmetryCollarPlugin::default`]
/// and [`RollerSymmetryCollarPlugin::from_toml`].
pub const DEFAULT_ROLLER_SYMMETRY_TOML_SECTION: &str = "peri_corr_roller_symmetry";

fn default_enabled() -> bool {
    true
}

/// Side of a coordinate axis on which the roller-symmetry collar lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RollerSymmetrySide {
    /// Symmetry plane at `X[axis] = face`; the physical body lies on
    /// `X[axis] >= face` and the mirror collar lies on
    /// `face - thickness <= X[axis] < face`.
    Low,
    /// Symmetry plane at `X[axis] = face`; the physical body lies on
    /// `X[axis] <= face` and the mirror collar lies on
    /// `face < X[axis] <= face + thickness`.
    High,
}

/// Definition of a single planar roller-symmetry mirror collar.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct RollerSymmetryPlane {
    /// Coordinate axis normal to the symmetry plane (`0` = x, `1` = y, `2` = z).
    pub axis: usize,
    /// Side of `face` on which the fictitious mirror collar lies.
    pub side: RollerSymmetrySide,
    /// Reference-configuration coordinate of the symmetry plane along `axis` \[m\].
    pub face: f64,
    /// Mirror collar thickness \[m\].
    ///
    /// When `0.0` (the TOML default if omitted), the plugin resolves the
    /// thickness automatically to `2.0 * horizon` (`PeriMaterialTable::horizon`)
    /// so every inner collar point within `horizon` of `face` has an untruncated
    /// correspondence horizon.
    #[serde(default)]
    pub thickness: f64,
}

impl RollerSymmetryPlane {
    /// Constructs and validates a [`RollerSymmetryPlane`] with explicit
    /// `thickness` (`0.0` resolves automatically to `2.0 * horizon`).
    pub fn new(axis: usize, side: RollerSymmetrySide, face: f64, thickness: f64) -> Self {
        let plane = Self {
            axis,
            side,
            face,
            thickness,
        };
        plane.validate();
        plane
    }

    /// Convenience constructor for an untruncated `2 * horizon` mirror collar.
    pub fn untruncated(axis: usize, side: RollerSymmetrySide, face: f64, horizon: f64) -> Self {
        assert!(
            horizon > 0.0 && horizon.is_finite(),
            "RollerSymmetryPlane::untruncated: horizon must be positive and finite (got {horizon})"
        );
        Self::new(axis, side, face, 2.0 * horizon)
    }

    /// Validates geometric invariants.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= 3`, `face` is non-finite, or `thickness < 0.0` or
    /// non-finite.
    pub fn validate(&self) {
        assert!(
            self.axis < 3,
            "RollerSymmetryPlane: axis must be 0, 1, or 2 (got {})",
            self.axis
        );
        assert!(
            self.face.is_finite(),
            "RollerSymmetryPlane: face must be finite (got {})",
            self.face
        );
        assert!(
            self.thickness.is_finite() && self.thickness >= 0.0,
            "RollerSymmetryPlane: thickness must be finite and >= 0 (got {})",
            self.thickness
        );
    }

    /// Resolves the effective collar thickness: returns `self.thickness` if
    /// `> 0.0`, otherwise `2.0 * horizon`.
    ///
    /// # Panics
    ///
    /// Panics if the resolved thickness is not strictly positive and finite.
    #[inline]
    pub fn resolved_thickness(&self, horizon: f64) -> f64 {
        let t = if self.thickness > 0.0 {
            self.thickness
        } else {
            2.0 * horizon
        };
        assert!(
            t > 0.0 && t.is_finite(),
            "RollerSymmetryPlane: resolved thickness must be positive and finite (got {t}, horizon={horizon})"
        );
        t
    }

    /// Returns `true` if `ref_pos` lies on the symmetry plane within `tol`.
    #[inline]
    pub fn is_on_plane(&self, ref_pos: [f64; 3], tol: f64) -> bool {
        (ref_pos[self.axis] - self.face).abs() <= tol
    }

    /// Returns `true` if `ref_pos` lies strictly inside the fictitious mirror
    /// collar of resolved thickness `thickness`.
    #[inline]
    pub fn is_collar(&self, ref_pos: [f64; 3], thickness: f64, tol: f64) -> bool {
        let coord = ref_pos[self.axis];
        match self.side {
            RollerSymmetrySide::Low => {
                coord >= self.face - thickness - tol && coord < self.face - tol
            }
            RollerSymmetrySide::High => {
                coord > self.face + tol && coord <= self.face + thickness + tol
            }
        }
    }

    /// Returns `true` if `ref_pos` lies in the physical partner strip of width
    /// `thickness` on the physical side of the symmetry plane.
    #[inline]
    pub fn is_partner_zone(&self, ref_pos: [f64; 3], thickness: f64, tol: f64) -> bool {
        let coord = ref_pos[self.axis];
        match self.side {
            RollerSymmetrySide::Low => {
                coord > self.face + tol && coord <= self.face + thickness + tol
            }
            RollerSymmetrySide::High => {
                coord >= self.face - thickness - tol && coord < self.face - tol
            }
        }
    }

    /// Reflects `pos` across the symmetry plane `X[axis] = face`:
    /// `out[axis] = 2 * face - pos[axis]`, transverse components unchanged.
    #[inline]
    pub fn reflect_point(&self, mut pos: [f64; 3]) -> [f64; 3] {
        pos[self.axis] = 2.0 * self.face - pos[self.axis];
        pos
    }
}

/// Configuration for [`RollerSymmetryCollarPlugin`].
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RollerSymmetryCollarConfig {
    /// Planar roller-symmetry mirror collars applied sequentially each step.
    ///
    /// Applying orthogonal planes sequentially automatically handles edge and
    /// corner collar points in quarter- or eighth-symmetry domains.
    #[serde(default)]
    pub planes: Vec<RollerSymmetryPlane>,
    /// Initial enabled flag copied into [`RollerSymmetryCollarState::enabled`]
    /// (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Reference-coordinate matching tolerance \[m\] used when pairing collar
    /// points to reflected physical partners. When `0.0` (the default), a
    /// scale-aware tolerance `(1e-6 * thickness).max(1e-12)` is used per plane.
    #[serde(default)]
    pub match_tol: f64,
}

impl Default for RollerSymmetryCollarConfig {
    fn default() -> Self {
        Self {
            planes: Vec::new(),
            enabled: true,
            match_tol: 0.0,
        }
    }
}

impl RollerSymmetryCollarConfig {
    /// Creates a configuration from an explicit list of symmetry planes.
    pub fn new(planes: Vec<RollerSymmetryPlane>) -> Self {
        let cfg = Self {
            planes,
            enabled: true,
            match_tol: 0.0,
        };
        cfg.validate();
        cfg
    }

    /// Convenience constructor for a single roller-symmetry plane.
    pub fn single(plane: RollerSymmetryPlane) -> Self {
        Self::new(vec![plane])
    }

    /// Builder helper to set the initial [`Self::enabled`] flag.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Builder helper to set the reference-coordinate matching tolerance \[m\].
    pub fn with_match_tol(mut self, match_tol: f64) -> Self {
        self.match_tol = match_tol;
        self
    }

    /// Validates all planes and `match_tol`.
    ///
    /// # Panics
    ///
    /// Panics if `match_tol` is negative or non-finite, or if any plane fails
    /// [`RollerSymmetryPlane::validate`].
    pub fn validate(&self) {
        assert!(
            self.match_tol.is_finite() && self.match_tol >= 0.0,
            "RollerSymmetryCollarConfig: match_tol must be finite and >= 0 (got {})",
            self.match_tol
        );
        for plane in &self.planes {
            plane.validate();
        }
    }
}

/// Precomputed cross-rank mirror communication plan for a single MPI peer.
#[derive(Clone, Debug, Default)]
struct RemotePeerPlan {
    /// MPI rank of the remote peer.
    peer: i32,
    /// Local physical partner indices whose positions are sent to `peer`.
    send_partner_indices: Vec<usize>,
    /// Local collar indices whose reflected partner positions are received from `peer`.
    recv_collar_indices: Vec<usize>,
    /// Pre-allocated send buffer of length `3 * send_partner_indices.len()`.
    send_buf: Vec<f64>,
    /// Pre-allocated receive buffer of length `3 * recv_collar_indices.len()`.
    recv_buf: Vec<f64>,
}

/// Precomputed flat SoA mirror plan for one [`RollerSymmetryPlane`].
#[derive(Clone, Debug, Default)]
struct PlaneMirrorPlan {
    axis: usize,
    face: f64,
    /// Local collar indices paired with local partners on the same rank.
    local_collar_indices: Vec<usize>,
    /// Corresponding local physical partner indices (same length as `local_collar_indices`).
    local_partner_indices: Vec<usize>,
    /// Cross-rank peer plans (empty on 1-rank runs and transverse MPI splits).
    remote_peers: Vec<RemotePeerPlan>,
    /// Flat union of all local collar indices (both locally and remotely paired)
    /// for allocation-free `PostForce` zeroing and reaction accumulation.
    all_collar_indices: Vec<usize>,
    /// Local indices lying directly on the symmetry plane (`|X[axis] - face| <= tol`).
    on_plane_indices: Vec<usize>,
    /// Rank-local count of collar points that could not be matched to any partner.
    unmatched_count: usize,
}

/// Runtime state, precomputed SoA mirror plans, and reaction readout for
/// [`RollerSymmetryCollarPlugin`].
#[derive(Clone, Debug)]
pub struct RollerSymmetryCollarState {
    /// Whether roller-symmetry collar enforcement is active (defaults to `true`).
    pub enabled: bool,
    /// `true` once the mirror pairing plans have been built for a non-empty
    /// point cloud.
    pub active: bool,
    /// Rank-local count of collar points paired with a local partner on this
    /// rank (summed across all configured planes).
    pub matched_local_pairs: usize,
    /// Rank-local count of collar points paired with a remote partner on
    /// another MPI rank (summed across all configured planes).
    pub matched_remote_pairs: usize,
    /// Rank-local count of points lying directly on a configured symmetry plane.
    pub on_plane_points: usize,
    /// Rank-local count of collar points with no matching partner across all
    /// ranks. Should be `0` on properly constructed symmetric lattices.
    pub unmatched_collar_points: usize,
    /// Rank-local sum of forces `[Fx, Fy, Fz]` \[N\] removed from collar and
    /// on-plane points on the most recent `PostForce` pass.
    pub last_reaction_force: [f64; 3],
    /// Number of times the mirror pairing plans have been built/rebuilt.
    pub rebuild_count: usize,
    // Internal plan cache invalidation keys and flat SoA plans.
    last_nlocal: usize,
    last_tag_fingerprint: u64,
    plans: Vec<PlaneMirrorPlan>,
}

impl Default for RollerSymmetryCollarState {
    fn default() -> Self {
        Self {
            enabled: true,
            active: false,
            matched_local_pairs: 0,
            matched_remote_pairs: 0,
            on_plane_points: 0,
            unmatched_collar_points: 0,
            last_reaction_force: [0.0; 3],
            rebuild_count: 0,
            last_nlocal: usize::MAX,
            last_tag_fingerprint: 0,
            plans: Vec::new(),
        }
    }
}

impl RollerSymmetryCollarState {
    /// Creates a state initialized from a [`RollerSymmetryCollarConfig`].
    pub fn from_config(cfg: &RollerSymmetryCollarConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            ..Self::default()
        }
    }

    /// Forces the mirror pairing plans to be rebuilt on the next `PreForce` step.
    pub fn invalidate(&mut self) {
        self.active = false;
        self.last_nlocal = usize::MAX;
    }
}

// ── Pure allocation-free SoA kernels ─────────────────────────────────────────

/// Allocation-free SoA kernel: mirrors local physical partner positions into
/// their paired local collar points across `X[axis] = face` and zeroes collar
/// velocities.
///
/// For each `k in 0..collar_indices.len()`:
/// - `pos[m][axis] = 2 * face - pos[p][axis]` (antisymmetric normal displacement)
/// - `pos[m][t]    = pos[p][t]` for `t != axis` (symmetric transverse displacement)
/// - `vel[m]       = [0, 0, 0]`
///
/// # Panics
///
/// Panics if `axis >= 3`, `face` is non-finite, or `collar_indices.len() !=
/// partner_indices.len()`.
#[inline]
pub fn apply_roller_symmetry_pairs_soa(
    pos: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    collar_indices: &[usize],
    partner_indices: &[usize],
    axis: usize,
    face: f64,
) {
    assert!(
        axis < 3,
        "apply_roller_symmetry_pairs_soa: axis out of range ({axis})"
    );
    assert!(
        face.is_finite(),
        "apply_roller_symmetry_pairs_soa: face must be finite ({face})"
    );
    assert_eq!(
        collar_indices.len(),
        partner_indices.len(),
        "apply_roller_symmetry_pairs_soa: collar/partner slice length mismatch"
    );
    let two_face = 2.0 * face;
    for k in 0..collar_indices.len() {
        let m = collar_indices[k];
        let p = partner_indices[k];
        let mut reflected = pos[p];
        reflected[axis] = two_face - reflected[axis];
        pos[m] = reflected;
        vel[m] = [0.0; 3];
    }
}

/// Allocation-free SoA kernel: packs local physical partner positions into a
/// flat `3 * partner_indices.len()` buffer for MPI transfer.
///
/// # Panics
///
/// Panics if `out_buf.len() < 3 * partner_indices.len()`.
#[inline]
pub fn pack_partner_positions_soa(
    pos: &[[Real; 3]],
    partner_indices: &[usize],
    out_buf: &mut [f64],
) {
    assert!(
        out_buf.len() >= 3 * partner_indices.len(),
        "pack_partner_positions_soa: output buffer too small"
    );
    for (k, &p) in partner_indices.iter().enumerate() {
        let base = 3 * k;
        let xp = pos[p];
        out_buf[base] = xp[0];
        out_buf[base + 1] = xp[1];
        out_buf[base + 2] = xp[2];
    }
}

/// Allocation-free SoA kernel: unpacks remote physical partner positions from
/// `partner_pos_buf` (3 `f64`s per entry), reflects them across `X[axis] = face`,
/// writes the reflected positions into `pos[m]`, and zeroes `vel[m]`.
///
/// # Panics
///
/// Panics if `axis >= 3`, `face` is non-finite, or `partner_pos_buf.len() <
/// 3 * collar_indices.len()`.
#[inline]
pub fn apply_roller_symmetry_remote_soa(
    pos: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    collar_indices: &[usize],
    partner_pos_buf: &[f64],
    axis: usize,
    face: f64,
) {
    assert!(
        axis < 3,
        "apply_roller_symmetry_remote_soa: axis out of range ({axis})"
    );
    assert!(
        face.is_finite(),
        "apply_roller_symmetry_remote_soa: face must be finite ({face})"
    );
    assert!(
        partner_pos_buf.len() >= 3 * collar_indices.len(),
        "apply_roller_symmetry_remote_soa: partner buffer too small"
    );
    let two_face = 2.0 * face;
    for (k, &m) in collar_indices.iter().enumerate() {
        let base = 3 * k;
        let mut reflected = [
            partner_pos_buf[base],
            partner_pos_buf[base + 1],
            partner_pos_buf[base + 2],
        ];
        reflected[axis] = two_face - reflected[axis];
        pos[m] = reflected;
        vel[m] = [0.0; 3];
    }
}

/// Allocation-free SoA kernel: clamps normal coordinate to `face` and zeroes
/// normal velocity for points lying directly on the symmetry plane, leaving
/// transverse components unconstrained.
///
/// # Panics
///
/// Panics if `axis >= 3` or `face` is non-finite.
#[inline]
pub fn apply_roller_symmetry_on_plane_soa(
    pos: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    on_plane_indices: &[usize],
    axis: usize,
    face: f64,
) {
    assert!(
        axis < 3,
        "apply_roller_symmetry_on_plane_soa: axis out of range ({axis})"
    );
    assert!(
        face.is_finite(),
        "apply_roller_symmetry_on_plane_soa: face must be finite ({face})"
    );
    let face_r = face as Real;
    for &i in on_plane_indices {
        pos[i][axis] = face_r;
        vel[i][axis] = 0.0;
    }
}

/// Allocation-free SoA kernel: accumulates rank-local reaction force on collar
/// and on-plane points, then zeroes all force/velocity components on collar
/// points and the normal force/velocity component on on-plane points.
///
/// # Panics
///
/// Panics if `axis >= 3`.
#[inline]
pub fn zero_roller_collar_forces_soa(
    force: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    collar_indices: &[usize],
    on_plane_indices: &[usize],
    axis: usize,
) -> [f64; 3] {
    assert!(
        axis < 3,
        "zero_roller_collar_forces_soa: axis out of range ({axis})"
    );
    let mut reaction = [0.0f64; 3];
    for &m in collar_indices {
        reaction[0] += force[m][0];
        reaction[1] += force[m][1];
        reaction[2] += force[m][2];
        force[m] = [0.0; 3];
        vel[m] = [0.0; 3];
    }
    for &i in on_plane_indices {
        reaction[axis] += force[i][axis];
        force[i][axis] = 0.0;
        vel[i][axis] = 0.0;
    }
    reaction
}

// ── Spatial pairing helpers (setup / rebuild only) ───────────────────────────

/// Spatial hash grid over candidate physical partner reference positions.
struct PartnerGrid {
    inv_cell: f64,
    tol_sq: f64,
    buckets: HashMap<[i64; 3], Vec<usize>>,
}

impl PartnerGrid {
    fn build(ref_pos: &[[f64; 3]], partner_indices: &[usize], tol: f64) -> Self {
        let cell = (2.0 * tol).max(1e-9);
        let inv_cell = 1.0 / cell;
        let mut buckets: HashMap<[i64; 3], Vec<usize>> =
            HashMap::with_capacity(partner_indices.len());
        for &p in partner_indices {
            let key = quantize_coord(ref_pos[p], inv_cell);
            buckets.entry(key).or_default().push(p);
        }
        Self {
            inv_cell,
            tol_sq: tol * tol,
            buckets,
        }
    }

    fn find_closest(&self, target: [f64; 3], ref_pos: &[[f64; 3]]) -> Option<usize> {
        let [cx, cy, cz] = quantize_coord(target, self.inv_cell);
        let mut best_idx: Option<usize> = None;
        let mut best_d2 = self.tol_sq;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.buckets.get(&[cx + dx, cy + dy, cz + dz]) {
                        for &p in bucket {
                            let xp = ref_pos[p];
                            let d0 = xp[0] - target[0];
                            let d1 = xp[1] - target[1];
                            let d2 = xp[2] - target[2];
                            let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                            if dist2 <= best_d2 {
                                best_d2 = dist2;
                                best_idx = Some(p);
                            }
                        }
                    }
                }
            }
        }
        best_idx
    }
}

#[inline]
fn quantize_coord(p: [f64; 3], inv_cell: f64) -> [i64; 3] {
    [
        (p[0] * inv_cell).floor() as i64,
        (p[1] * inv_cell).floor() as i64,
        (p[2] * inv_cell).floor() as i64,
    ]
}

/// Builds local `(collar_indices, partner_indices, on_plane_indices, unmatched)`
/// pairing arrays for a single [`RollerSymmetryPlane`] on a single-rank point
/// cloud `ref_pos[..nlocal]`.
///
/// Useful for standalone tests and custom drivers that invoke
/// [`apply_roller_symmetry_pairs_soa`] directly.
pub fn build_local_roller_pairs(
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    plane: &RollerSymmetryPlane,
    thickness: f64,
    tol: f64,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, usize) {
    assert!(
        ref_pos.len() >= nlocal,
        "build_local_roller_pairs: ref_pos shorter than nlocal ({nlocal})"
    );
    plane.validate();
    assert!(
        thickness > 0.0 && thickness.is_finite(),
        "build_local_roller_pairs: thickness must be positive and finite (got {thickness})"
    );
    assert!(
        tol > 0.0 && tol.is_finite(),
        "build_local_roller_pairs: tol must be positive and finite (got {tol})"
    );

    let mut collar_candidates = Vec::new();
    let mut partner_candidates = Vec::new();
    let mut on_plane = Vec::new();

    for (i, &x0) in ref_pos.iter().enumerate().take(nlocal) {
        if plane.is_on_plane(x0, tol) {
            on_plane.push(i);
        } else if plane.is_collar(x0, thickness, tol) {
            collar_candidates.push(i);
        } else if plane.is_partner_zone(x0, thickness, tol) {
            partner_candidates.push(i);
        }
    }

    let grid = PartnerGrid::build(ref_pos, &partner_candidates, tol);
    let mut local_collar = Vec::with_capacity(collar_candidates.len());
    let mut local_partner = Vec::with_capacity(collar_candidates.len());
    let mut unmatched = 0usize;

    for m in collar_candidates {
        let target = plane.reflect_point(ref_pos[m]);
        if let Some(p) = grid.find_closest(target, ref_pos) {
            local_collar.push(m);
            local_partner.push(p);
        } else {
            unmatched += 1;
        }
    }

    (local_collar, local_partner, on_plane, unmatched)
}

#[inline]
fn tag_fingerprint(tags: &[u32], nlocal: usize) -> u64 {
    let mut h: u64 = (nlocal as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &t in tags.iter().take(nlocal) {
        h = h
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(t as u64 ^ 0xA076_1D64_78BD_642F);
    }
    h
}

/// Collects local + cross-rank mirror pairing plan for one plane across all MPI
/// ranks. Every rank (including empty ranks with `nlocal == 0`) must call this
/// collectively.
fn build_plane_mirror_plan(
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    plane: &RollerSymmetryPlane,
    horizon: f64,
    match_tol_override: f64,
    comm: &CommResource,
) -> PlaneMirrorPlan {
    let thickness = plane.resolved_thickness(horizon);
    let tol = if match_tol_override > 0.0 {
        match_tol_override
    } else {
        (1e-6 * thickness).max(1e-12)
    };

    let mut collar_candidates = Vec::new();
    let mut partner_candidates = Vec::new();
    let mut on_plane_indices = Vec::new();

    for (i, &x0) in ref_pos.iter().enumerate().take(nlocal) {
        if plane.is_on_plane(x0, tol) {
            on_plane_indices.push(i);
        } else if plane.is_collar(x0, thickness, tol) {
            collar_candidates.push(i);
        } else if plane.is_partner_zone(x0, thickness, tol) {
            partner_candidates.push(i);
        }
    }

    let grid = PartnerGrid::build(ref_pos, &partner_candidates, tol);
    let mut local_collar_indices = Vec::new();
    let mut local_partner_indices = Vec::new();
    let mut unmatched_collars: Vec<(usize, [f64; 3])> = Vec::new();

    for m in collar_candidates {
        let target = plane.reflect_point(ref_pos[m]);
        if let Some(p) = grid.find_closest(target, ref_pos) {
            local_collar_indices.push(m);
            local_partner_indices.push(p);
        } else {
            unmatched_collars.push((m, target));
        }
    }

    let nprocs = comm.size();
    let my_rank = comm.rank();
    let mut remote_peers: Vec<RemotePeerPlan> = Vec::new();
    let mut matched_flags = vec![false; unmatched_collars.len()];

    if nprocs > 1 {
        let global_unmatched = comm.all_reduce_sum_f64(unmatched_collars.len() as f64);
        if global_unmatched > 0.0 {
            // Map peer rank -> index in `remote_peers` so send and recv for the
            // same peer share a single RemotePeerPlan entry.
            let mut peer_slot: HashMap<i32, usize> = HashMap::new();
            let mut get_or_insert_peer = |peer: i32, peers: &mut Vec<RemotePeerPlan>| -> usize {
                if let Some(&idx) = peer_slot.get(&peer) {
                    idx
                } else {
                    let idx = peers.len();
                    peers.push(RemotePeerPlan {
                        peer,
                        ..RemotePeerPlan::default()
                    });
                    peer_slot.insert(peer, idx);
                    idx
                }
            };

            let mut query_send: Vec<f64> = Vec::new();
            let mut reply_send: Vec<f64> = Vec::new();

            for step in 1..nprocs {
                let dest = (my_rank + step) % nprocs;
                let src = (my_rank + nprocs - step) % nprocs;

                query_send.clear();
                for (q_idx, &(_, target)) in unmatched_collars.iter().enumerate() {
                    if !matched_flags[q_idx] {
                        query_send.push(q_idx as f64);
                        query_send.push(target[0]);
                        query_send.push(target[1]);
                        query_send.push(target[2]);
                    }
                }

                // Ring exchange: send our unmatched collar targets to `dest`,
                // receive `src`'s unmatched collar targets.
                let query_recv = comm.sendrecv_f64(dest, &query_send, src);

                reply_send.clear();
                let mut send_partners_for_src: Vec<usize> = Vec::new();
                for chunk in query_recv.as_chunks::<4>().0 {
                    let q_idx_f = chunk[0];
                    let target = [chunk[1], chunk[2], chunk[3]];
                    if let Some(p) = grid.find_closest(target, ref_pos) {
                        send_partners_for_src.push(p);
                        reply_send.push(q_idx_f);
                    }
                }

                // Reply in reverse ring direction: send matched query indices
                // back to `src`, receive matched query indices from `dest`.
                let reply_recv = comm.sendrecv_f64(src, &reply_send, dest);

                if !send_partners_for_src.is_empty() {
                    let slot = get_or_insert_peer(src, &mut remote_peers);
                    remote_peers[slot]
                        .send_partner_indices
                        .extend_from_slice(&send_partners_for_src);
                }

                if !reply_recv.is_empty() {
                    let slot = get_or_insert_peer(dest, &mut remote_peers);
                    for &q_idx_f in &reply_recv {
                        let q_idx = q_idx_f.round() as usize;
                        debug_assert!(q_idx < unmatched_collars.len());
                        debug_assert!(!matched_flags[q_idx]);
                        matched_flags[q_idx] = true;
                        let m = unmatched_collars[q_idx].0;
                        remote_peers[slot].recv_collar_indices.push(m);
                    }
                }
            }

            // Pre-allocate send/recv buffers once for zero-allocation hot loops.
            for rp in &mut remote_peers {
                rp.send_buf.resize(3 * rp.send_partner_indices.len(), 0.0);
                rp.recv_buf.resize(3 * rp.recv_collar_indices.len(), 0.0);
            }
        }
    }

    let unmatched_count = matched_flags.iter().filter(|&&m| !m).count();

    let total_collars = local_collar_indices.len()
        + remote_peers
            .iter()
            .map(|rp| rp.recv_collar_indices.len())
            .sum::<usize>();
    let mut all_collar_indices = Vec::with_capacity(total_collars);
    all_collar_indices.extend_from_slice(&local_collar_indices);
    for rp in &remote_peers {
        all_collar_indices.extend_from_slice(&rp.recv_collar_indices);
    }

    PlaneMirrorPlan {
        axis: plane.axis,
        face: plane.face,
        local_collar_indices,
        local_partner_indices,
        remote_peers,
        all_collar_indices,
        on_plane_indices,
        unmatched_count,
    }
}

fn make_remote_op(rp: &mut RemotePeerPlan) -> SendRecvOp<'_> {
    let dest = if rp.send_partner_indices.is_empty() {
        -1
    } else {
        rp.peer
    };
    let source = if rp.recv_collar_indices.is_empty() {
        -1
    } else {
        rp.peer
    };
    SendRecvOp {
        dest,
        send_buf: &rp.send_buf,
        source,
        recv_buf: &mut rp.recv_buf,
    }
}

/// Applies one precomputed [`PlaneMirrorPlan`] with zero hot-loop allocations
/// on the local SoA arrays (and pre-allocated peer buffers on MPI splits that
/// cut across the mirror zone).
fn apply_plane_plan(
    atoms: &mut Atom,
    plan: &mut PlaneMirrorPlan,
    comm: &CommResource,
) {
    // 1. Local collar-partner pairs (flat SoA loop, zero allocations).
    apply_roller_symmetry_pairs_soa(
        atoms.pos.iter_mut().into_slice(),
        atoms.vel.iter_mut().into_slice(),
        &plan.local_collar_indices,
        &plan.local_partner_indices,
        plan.axis,
        plan.face,
    );

    // 2. Cross-rank remote partner pairs (only when MPI splits the mirror zone).
    if !plan.remote_peers.is_empty() {
        for rp in &mut plan.remote_peers {
            if !rp.send_partner_indices.is_empty() {
                pack_partner_positions_soa(&atoms.pos, &rp.send_partner_indices, &mut rp.send_buf);
            }
        }

        // Dispatch all peer swaps in a single nonblocking batch. Use stack
        // storage for the common 1- and 2-peer cases so the hot loop performs
        // zero heap allocations even across MPI splits.
        match plan.remote_peers.as_mut_slice() {
            [rp0] => {
                let mut ops = [make_remote_op(rp0)];
                comm.sendrecv_batch_f64_into(&mut ops);
            }
            [rp0, rp1] => {
                let mut ops = [make_remote_op(rp0), make_remote_op(rp1)];
                comm.sendrecv_batch_f64_into(&mut ops);
            }
            peers => {
                let mut ops: Vec<SendRecvOp<'_>> = Vec::with_capacity(peers.len());
                for rp in peers {
                    ops.push(make_remote_op(rp));
                }
                comm.sendrecv_batch_f64_into(&mut ops);
            }
        }

        for rp in &plan.remote_peers {
            if !rp.recv_collar_indices.is_empty() {
                apply_roller_symmetry_remote_soa(
                    atoms.pos.iter_mut().into_slice(),
                    atoms.vel.iter_mut().into_slice(),
                    &rp.recv_collar_indices,
                    &rp.recv_buf,
                    plan.axis,
                    plan.face,
                );
            }
        }
    }

    // 3. Points lying directly on the symmetry plane.
    if !plan.on_plane_indices.is_empty() {
        apply_roller_symmetry_on_plane_soa(
            atoms.pos.iter_mut().into_slice(),
            atoms.vel.iter_mut().into_slice(),
            &plan.on_plane_indices,
            plan.axis,
            plan.face,
        );
    }
}

// ── GRASS systems & plugin ───────────────────────────────────────────────────

/// Update system scheduled in [`ParticleSimScheduleSet::PreForce`] (before
/// `"peri_corr_kinematics"`) that enforces every configured
/// [`RollerSymmetryPlane`] on local collar points and on-plane points.
pub fn roller_symmetry_apply_system(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<RollerSymmetryCollarConfig>,
    mut state: ResMut<RollerSymmetryCollarState>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
) {
    if !state.enabled || cfg.planes.is_empty() {
        return;
    }

    let nlocal = atoms.nlocal() as usize;
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }

    let mut pd = registry.expect_mut::<PeriAtom>("roller_symmetry_apply_system");
    let fp = tag_fingerprint(&atoms.tag, nlocal);
    let local_needs_rebuild =
        !state.active || state.last_nlocal != nlocal || state.last_tag_fingerprint != fp;
    let any_rebuild = comm.all_reduce_sum_f64(if local_needs_rebuild { 1.0 } else { 0.0 }) > 0.0;

    if any_rebuild {
        state.plans.clear();
        let mut matched_local = 0usize;
        let mut matched_remote = 0usize;
        let mut on_plane_total = 0usize;
        let mut unmatched_total = 0usize;

        for plane in &cfg.planes {
            let plan = build_plane_mirror_plan(
                &pd.ref_pos,
                nlocal,
                plane,
                table.horizon,
                cfg.match_tol,
                &comm,
            );
            matched_local += plan.local_collar_indices.len();
            matched_remote += plan
                .remote_peers
                .iter()
                .map(|rp| rp.recv_collar_indices.len())
                .sum::<usize>();
            on_plane_total += plan.on_plane_indices.len();
            unmatched_total += plan.unmatched_count;
            state.plans.push(plan);
        }

        state.matched_local_pairs = matched_local;
        state.matched_remote_pairs = matched_remote;
        state.on_plane_points = on_plane_total;
        state.unmatched_collar_points = unmatched_total;
        state.last_nlocal = nlocal;
        state.last_tag_fingerprint = fp;
        state.active = true;
        state.rebuild_count += 1;
    }

    // Apply planes sequentially so multi-plane corner collar points compose
    // reflections cleanly.
    for plan in &mut state.plans {
        apply_plane_plan(&mut atoms, plan, &comm);
    }
    // A mirrored position can be on the other side of a periodic boundary.
    for plan in &state.plans {
        for &m in &plan.all_collar_indices {
            pd.recount(m, &mut atoms, &domain);
        }
    }
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostForce`] that
/// accumulates rank-local collar reaction forces and zeroes forces/velocities
/// on collar points (and normal force/velocity on on-plane points).
pub fn roller_symmetry_post_force_system(
    mut atoms: ResMut<Atom>,
    mut state: ResMut<RollerSymmetryCollarState>,
) {
    if !state.enabled || !state.active || state.plans.is_empty() || atoms.nlocal() == 0 {
        state.last_reaction_force = [0.0; 3];
        return;
    }
    let atoms_ref = &mut *atoms;
    let mut total_reaction = [0.0f64; 3];
    for plan in &state.plans {
        let r = zero_roller_collar_forces_soa(
            atoms_ref.force.iter_mut().into_slice(),
            atoms_ref.vel.iter_mut().into_slice(),
            &plan.all_collar_indices,
            &plan.on_plane_indices,
            plan.axis,
        );
        total_reaction[0] += r[0];
        total_reaction[1] += r[1];
        total_reaction[2] += r[2];
    }
    state.last_reaction_force = total_reaction;
}

/// GRASS plugin providing untruncated `2 * delta` antisymmetric roller-symmetry
/// mirror collars for correspondence peridynamics (`soil_peri_corr`).
///
/// Can be configured programmatically via [`RollerSymmetryCollarPlugin::new`]
/// or loaded from a TOML section (default `[peri_corr_roller_symmetry]`) via
/// [`RollerSymmetryCollarPlugin::from_toml`] /
/// [`RollerSymmetryCollarPlugin::from_toml_section`].
#[derive(Clone, Debug)]
pub struct RollerSymmetryCollarPlugin {
    config: Option<RollerSymmetryCollarConfig>,
    toml_section: String,
}

impl Default for RollerSymmetryCollarPlugin {
    fn default() -> Self {
        Self::from_toml()
    }
}

impl RollerSymmetryCollarPlugin {
    /// Creates a plugin with an explicit programmatic
    /// [`RollerSymmetryCollarConfig`].
    pub fn new(config: RollerSymmetryCollarConfig) -> Self {
        config.validate();
        Self {
            config: Some(config),
            toml_section: DEFAULT_ROLLER_SYMMETRY_TOML_SECTION.to_string(),
        }
    }

    /// Creates a plugin that loads `[peri_corr_roller_symmetry]` from the
    /// application's TOML [`Config`], falling back to
    /// [`RollerSymmetryCollarConfig::default`] when the section is absent.
    pub fn from_toml() -> Self {
        Self {
            config: None,
            toml_section: DEFAULT_ROLLER_SYMMETRY_TOML_SECTION.to_string(),
        }
    }

    /// Creates a plugin that loads a custom TOML section name from the
    /// application's [`Config`].
    pub fn from_toml_section(section: impl Into<String>) -> Self {
        Self {
            config: None,
            toml_section: section.into(),
        }
    }
}

impl Plugin for RollerSymmetryCollarPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_corr_roller_symmetry_collar"]
    }

    fn build(&self, app: &mut App) {
        let cfg = match &self.config {
            Some(c) => {
                c.validate();
                app.add_resource(c.clone());
                c.clone()
            }
            None => {
                let c = Config::load::<RollerSymmetryCollarConfig>(app, &self.toml_section);
                c.validate();
                c
            }
        };
        app.add_resource(RollerSymmetryCollarState::from_config(&cfg));

        app.add_update_system(
            roller_symmetry_apply_system
                .before("peri_corr_kinematics")
                .label(ROLLER_SYMMETRY_APPLY_LABEL),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            corr_ghost_sync
                .after(ROLLER_SYMMETRY_APPLY_LABEL)
                .before("peri_corr_kinematics")
                .label(ROLLER_SYMMETRY_GHOST_SYNC_LABEL),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            soil_peri_atom::place_references
                .after(ROLLER_SYMMETRY_GHOST_SYNC_LABEL)
                .before("peri_corr_kinematics"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            roller_symmetry_post_force_system.label(ROLLER_SYMMETRY_POST_FORCE_LABEL),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::neo_hookean::NeoHookean;
    use crate::plugin::{flat_to_mat3, PeriCorrAtom, PeriCorrPlugin};
    use crate::tensor::{frob, sub};
    use crate::traction::{TractionLayer, TractionLayerConfig, TractionLayerPlugin, TractionSide};
    use soil_peri_atom::{PeriAtomPlugin, PeriLatticePlugin};
    use soil_core::{
        CommunicationPlugin, Config, DomainPlugin, NeighborPlugin, RunPlugin, ScheduleSetupSet,
    };
    use soil_verlet::VelocityVerletPlugin;
    use std::sync::{Arc, Mutex};

    #[test]
    fn plane_predicates_and_reflection_all_axes() {
        let tol = 1e-9;
        let thickness = 0.06;

        for axis in 0..3 {
            let p_low = RollerSymmetryPlane::new(axis, RollerSymmetrySide::Low, 0.1, thickness);
            let mut x_collar = [0.02, 0.03, 0.04];
            x_collar[axis] = 0.075; // 0.025 below face
            let mut x_partner = [0.02, 0.03, 0.04];
            x_partner[axis] = 0.125; // 0.025 above face
            let mut x_on = [0.02, 0.03, 0.04];
            x_on[axis] = 0.1;

            assert!(p_low.is_collar(x_collar, thickness, tol));
            assert!(!p_low.is_partner_zone(x_collar, thickness, tol));
            assert!(p_low.is_partner_zone(x_partner, thickness, tol));
            assert!(!p_low.is_collar(x_partner, thickness, tol));
            assert!(p_low.is_on_plane(x_on, tol));
            assert!(!p_low.is_collar(x_on, thickness, tol));
            assert!(!p_low.is_partner_zone(x_on, thickness, tol));

            let reflected = p_low.reflect_point(x_collar);
            for k in 0..3 {
                assert!((reflected[k] - x_partner[k]).abs() < 1e-14);
            }

            let p_high = RollerSymmetryPlane::new(axis, RollerSymmetrySide::High, 0.1, thickness);
            assert!(p_high.is_collar(x_partner, thickness, tol));
            assert!(p_high.is_partner_zone(x_collar, thickness, tol));
            assert!(p_high.is_on_plane(x_on, tol));
        }
    }

    #[test]
    fn resolved_thickness_defaults_to_two_horizon() {
        let p = RollerSymmetryPlane::new(0, RollerSymmetrySide::Low, 0.0, 0.0);
        assert!((p.resolved_thickness(0.03) - 0.06).abs() < 1e-15);

        let p2 = RollerSymmetryPlane::untruncated(1, RollerSymmetrySide::High, 0.5, 0.025);
        assert!((p2.resolved_thickness(0.03) - 0.05).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "axis must be 0, 1, or 2")]
    fn plane_rejects_invalid_axis() {
        let _ = RollerSymmetryPlane::new(3, RollerSymmetrySide::Low, 0.0, 0.06);
    }

    #[test]
    #[should_panic(expected = "thickness must be finite and >= 0")]
    fn plane_rejects_negative_thickness() {
        let _ = RollerSymmetryPlane::new(0, RollerSymmetrySide::Low, 0.0, -0.01);
    }

    #[test]
    fn soa_kernels_enforce_antisymmetric_normal_and_symmetric_transverse() {
        // 4 points along x: collar at -0.015, -0.005; physical at +0.005, +0.015; plus 1 on-plane point.
        let ref_pos = vec![
            [-0.015, 0.02, 0.03],
            [-0.005, 0.02, 0.03],
            [0.005, 0.02, 0.03],
            [0.015, 0.02, 0.03],
            [0.0, 0.02, 0.03],
        ];
        let plane = RollerSymmetryPlane::new(0, RollerSymmetrySide::Low, 0.0, 0.02);
        let (collars, partners, on_plane, unmatched) =
            build_local_roller_pairs(&ref_pos, ref_pos.len(), &plane, 0.02, 1e-9);
        assert_eq!(unmatched, 0);
        assert_eq!(collars, vec![0, 1]);
        assert_eq!(partners, vec![3, 2]);
        assert_eq!(on_plane, vec![4]);

        // Deform physical points: u_x = -0.1 * X_x, u_y = +0.04 * X_y + 0.002, u_z = -0.003.
        let mut pos: Vec<[Real; 3]> = ref_pos
            .iter()
            .map(|x| [x[0] as Real, x[1] as Real, x[2] as Real])
            .collect();
        pos[2] = [0.0045, 0.0228, 0.027];
        pos[3] = [0.0135, 0.0235, 0.026];
        pos[4] = [0.001, 0.021, 0.029]; // perturbed normal on-plane

        let mut vel = vec![[1.0, 2.0, 3.0]; 5];
        apply_roller_symmetry_pairs_soa(&mut pos, &mut vel, &collars, &partners, 0, 0.0);
        apply_roller_symmetry_on_plane_soa(&mut pos, &mut vel, &on_plane, 0, 0.0);

        // Collar 0 mirrors partner 3; collar 1 mirrors partner 2.
        assert!((pos[0][0] as f64 + 0.0135).abs() < 1e-14);
        assert!((pos[0][1] as f64 - 0.0235).abs() < 1e-14);
        assert!((pos[0][2] as f64 - 0.026).abs() < 1e-14);
        assert_eq!(vel[0], [0.0; 3]);

        assert!((pos[1][0] as f64 + 0.0045).abs() < 1e-14);
        assert!((pos[1][1] as f64 - 0.0228).abs() < 1e-14);
        assert!((pos[1][2] as f64 - 0.027).abs() < 1e-14);
        assert_eq!(vel[1], [0.0; 3]);

        // On-plane point 4: x clamped to 0, v_x = 0, transverse free.
        assert!((pos[4][0] as f64).abs() < 1e-14);
        assert!((pos[4][1] as f64 - 0.021).abs() < 1e-14);
        assert!((pos[4][2] as f64 - 0.029).abs() < 1e-14);
        assert_eq!(vel[4], [0.0, 2.0, 3.0]);

        // Test pack + remote unpack roundtrip.
        let mut buf = vec![0.0f64; 3 * partners.len()];
        pack_partner_positions_soa(&pos, &partners, &mut buf);
        let mut pos_remote = pos.clone();
        pos_remote[0] = [99.0; 3];
        pos_remote[1] = [99.0; 3];
        let mut vel_remote = vec![[5.0; 3]; 5];
        apply_roller_symmetry_remote_soa(&mut pos_remote, &mut vel_remote, &collars, &buf, 0, 0.0);
        for k in 0..2 {
            for c in 0..3 {
                assert!((pos_remote[k][c] - pos[k][c]).abs() < 1e-14);
            }
            assert_eq!(vel_remote[k], [0.0; 3]);
        }

        // Test force zeroing + reaction accumulation.
        let mut force = vec![
            [10.0, 1.0, 2.0],
            [20.0, 3.0, 4.0],
            [5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0],
            [30.0, 11.0, 12.0],
        ];
        let reaction = zero_roller_collar_forces_soa(&mut force, &mut vel, &collars, &on_plane, 0);
        assert!((reaction[0] - 60.0).abs() < 1e-12);
        assert!((reaction[1] - 4.0).abs() < 1e-12);
        assert!((reaction[2] - 6.0).abs() < 1e-12);
        assert_eq!(force[0], [0.0; 3]);
        assert_eq!(force[1], [0.0; 3]);
        // On-plane point: normal force zeroed, transverse forces preserved.
        assert_eq!(force[4], [0.0, 11.0, 12.0]);
    }

    /// Untruncated 2*delta exactness test:
    /// Under a homogeneous finite uniaxial compression `F = diag(l1, l2, l2)`
    /// (with `l2` chosen so neo-Hookean lateral stress `P_22 = P_33 = 0`), a
    /// physical slab `x in [0, L]` with a `2*delta` roller-symmetry mirror
    /// collar in `x in [-2*delta, 0)` must recover the EXACT deformation
    /// gradient `F` and zero nodal force on physical points right up to the
    /// symmetry plane `x = 0.5*dx` (completely eliminating boundary truncation
    /// at the roller plane).
    pub(crate) fn untruncated_2delta_collar_recovers_exact_f_and_zero_force_at_plane() {
        let dx = 0.01;
        let delta = 0.03; // m = 3
        let collar = 2.0 * delta; // 0.06 (6 cells)
        let lx = 0.14; // physical [0, 0.14]
        let ly = 0.14; // fixed lateral box so free Poisson expansion l2 != 1 has no periodic jump
        let lz = 0.14;

        // Neo-Hookean E = 1e9, nu = 0.3, compressed to lambda_1 = 0.85.
        // Solve lateral stretch lambda_2 where P_22(diag(l1, l2, l2)) = 0.
        let mat = NeoHookean::from_youngs(1.0e9, 0.3);
        let l1 = 0.85f64;
        let mut l2 = 1.05f64;
        for _ in 0..30 {
            let f = [[l1, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l2]];
            let p = mat.pk1(&f).unwrap();
            let eps = 1e-7;
            let fp = [[l1, 0.0, 0.0], [0.0, l2 + eps, 0.0], [0.0, 0.0, l2 + eps]];
            let dp = (mat.pk1(&fp).unwrap()[1][1] - p[1][1]) / eps;
            l2 -= p[1][1] / dp;
        }
        let f_exact = [[l1, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l2]];
        let p_exact = mat.pk1(&f_exact).unwrap();
        assert!(p_exact[1][1].abs() < 1e-4, "lateral stress not zeroed");

        let toml = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.10
x_high = 0.24
y_low = -0.04
y_high = {y_hi}
z_low = -0.04
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.036
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1200.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [{x_min}, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_corr_roller_symmetry]
enabled = true

[[peri_corr_roller_symmetry.planes]]
axis = 0
side = "low"
face = 0.0
# thickness omitted -> resolves automatically to 2 * delta = 0.06

[run]
steps = 1
dt = 1.0e-7
"#,
            x_min = -collar,
            y_hi = ly + 0.04,
            z_hi = lz + 0.04,
        );

        let mut app = App::new();
        app.add_resource(Config::from_str(&toml));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(PeriCorrPlugin)
            .add_plugins(RollerSymmetryCollarPlugin::from_toml());

        // Deform ONLY physical points (x >= 0) homogeneously; intentionally
        // scramble collar points (x < 0) beforehand to prove the plugin
        // overwrites them from their physical partners.
        app.add_update_system(
            (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("deform");
                let nlocal = atoms.nlocal() as usize;
                for i in 0..nlocal {
                    let x0 = pd.ref_pos[i];
                    if x0[0] >= 0.0 {
                        atoms.pos[i] = [
                            (l1 * x0[0]) as Real,
                            (l2 * x0[1]) as Real,
                            (l2 * x0[2]) as Real,
                        ];
                    } else {
                        atoms.pos[i] = [999.0, -888.0, 777.0];
                    }
                    atoms.force[i] = [0.0; 3];
                }
            })
            .before(ROLLER_SYMMETRY_APPLY_LABEL),
            ParticleSimScheduleSet::PreForce,
        );

        let results = Arc::new(Mutex::new((0.0f64, 0.0f64, 0usize, 0usize, 0usize)));
        let sink = Arc::clone(&results);
        app.add_update_system(
            (move |atoms: Res<Atom>,
                   registry: Res<AtomDataRegistry>,
                   state: Res<RollerSymmetryCollarState>| {
                let pd = registry.expect::<PeriAtom>("check");
                let corr = registry.expect::<PeriCorrAtom>("check");
                let nlocal = atoms.nlocal() as usize;
                let mut max_f_err = 0.0f64;
                let mut max_force = 0.0f64;
                let mut near_plane_count = 0usize;
                for i in 0..nlocal {
                    let x0 = pd.ref_pos[i];
                    // Check physical points right next to the symmetry plane
                    // (0 < x0 < lx - 2*delta) and interior in y, z (>= 2*delta
                    // from the free lateral faces).
                    let in_yz_bulk = x0[1] >= 2.0 * delta
                        && x0[1] <= ly - 2.0 * delta
                        && x0[2] >= 2.0 * delta
                        && x0[2] <= lz - 2.0 * delta;
                    if x0[0] > 0.0 && x0[0] < lx - 2.0 * delta && in_yz_bulk {
                        let f_i = flat_to_mat3(&corr.def_grad[i]);
                        let err = frob(&sub(&f_i, &f_exact));
                        max_f_err = max_f_err.max(err);
                        let fi = atoms.force[i];
                        let fmag = (fi[0] * fi[0] + fi[1] * fi[1] + fi[2] * fi[2]).sqrt();
                        max_force = max_force.max(fmag);
                        near_plane_count += 1;
                    }
                }
                *sink.lock().unwrap() = (
                    max_f_err,
                    max_force,
                    near_plane_count,
                    state.matched_local_pairs,
                    state.unmatched_collar_points,
                );
            })
            .after(ROLLER_SYMMETRY_POST_FORCE_LABEL),
            ParticleSimScheduleSet::PostForce,
        );

        app.start();

        let (max_f_err, max_force, near_plane_count, matched_local, unmatched) =
            *results.lock().unwrap();
        assert!(near_plane_count > 0, "expected physical points near plane");
        assert_eq!(unmatched, 0, "every collar point must find its partner");
        assert_eq!(matched_local, 6 * 14 * 14, "6x14x14 collar points");
        assert!(
            max_f_err < 1e-12,
            "untruncated 2*delta collar must recover exact F up to symmetry plane (got {max_f_err:.3e})"
        );
        // Scale reference: |P_11| * dx^2 ~ 1.5e8 * 1e-4 = 1.5e4 N.
        assert!(
            max_force < 1e-7,
            "untruncated 2*delta collar must produce zero spurious force near symmetry plane (got {max_force:.3e})"
        );
    }

    /// Half-domain vs full-domain dynamic equivalence test:
    /// A symmetric bar `x in [-L, +L]` under opposing end tractions at `-L` and
    /// `+L` is compared against the half-domain `x in [0, +L]` equipped with a
    /// `2*delta` roller-symmetry collar in `[-2*delta, 0)` and traction on `+L`.
    /// After 15 explicit velocity-Verlet steps, all physical points `x in [0, L]`
    /// must match the full-domain solution to machine precision.
    pub(crate) fn half_domain_with_roller_collar_matches_full_symmetric_domain() {
        let dx = 0.01;
        let delta = 0.03;
        let collar = 2.0 * delta;
        let half_l = 0.10;
        let ly = 0.07;
        let lz = 0.07;
        let steps = 15usize;
        let pressure = 5.0e6;

        let run_case = |half_domain: bool| -> Vec<([i64; 3], [f64; 3], [f64; 3])> {
            let x_min = if half_domain { -collar } else { -half_l };
            let toml = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.16
x_high = 0.16
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.036
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1500.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [{x_min}, 0.0, 0.0]
max = [{half_l}, {ly}, {lz}]
spacing = {dx}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[run]
steps = {steps}
dt = 1.0e-6
"#
            );

            let mut app = App::new();
            app.add_resource(Config::from_str(&toml));
            app.add_plugins(CommunicationPlugin)
                .add_plugins(DomainPlugin)
                .add_plugins(NeighborPlugin)
                .add_plugins(RunPlugin)
                .add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(VelocityVerletPlugin::new())
                .add_plugins(PeriCorrPlugin);
            app.add_setup_system(
                |mut atoms: ResMut<Atom>| {
                    atoms.dt = 1.0e-6;
                },
                ScheduleSetupSet::PostSetup,
            );

            if half_domain {
                app.add_plugins(RollerSymmetryCollarPlugin::new(
                    RollerSymmetryCollarConfig::single(RollerSymmetryPlane::untruncated(
                        0,
                        RollerSymmetrySide::Low,
                        0.0,
                        delta,
                    )),
                ));
                app.add_plugins(TractionLayerPlugin::new(TractionLayerConfig::single(
                    TractionLayer::normal_pressure(0, TractionSide::High, half_l, 2.0 * dx, pressure),
                )));
            } else {
                app.add_plugins(TractionLayerPlugin::new(TractionLayerConfig::new(vec![
                    TractionLayer::normal_pressure(0, TractionSide::Low, -half_l, 2.0 * dx, pressure),
                    TractionLayer::normal_pressure(0, TractionSide::High, half_l, 2.0 * dx, pressure),
                ])));
            }

            let out = Arc::new(Mutex::new(Vec::new()));
            let sink = Arc::clone(&out);
            let step_counter = Arc::new(Mutex::new(0usize));
            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let mut sc = step_counter.lock().unwrap();
                    *sc += 1;
                    if *sc < steps {
                        return;
                    }
                    let pd = registry.expect::<PeriAtom>("capture");
                    let nlocal = atoms.nlocal() as usize;
                    let mut rows = Vec::new();
                    for i in 0..nlocal {
                        let x0 = pd.ref_pos[i];
                        if x0[0] > 0.0 {
                            let key = [
                                (x0[0] / dx - 0.5).round() as i64,
                                (x0[1] / dx - 0.5).round() as i64,
                                (x0[2] / dx - 0.5).round() as i64,
                            ];
                            rows.push((key, atoms.pos[i], atoms.vel[i]));
                        }
                    }
                    rows.sort_by_key(|r| r.0);
                    *sink.lock().unwrap() = rows;
                },
                ParticleSimScheduleSet::PostFinalIntegration,
            );

            app.start();
            let res = out.lock().unwrap().clone();
            res
        };

        let full = run_case(false);
        let half = run_case(true);
        assert_eq!(full.len(), half.len());
        assert!(!full.is_empty());

        let mut max_pos_diff = 0.0f64;
        let mut max_vel_diff = 0.0f64;
        let mut max_disp = 0.0f64;
        for (f, h) in full.iter().zip(half.iter()) {
            assert_eq!(f.0, h.0);
            for k in 0..3 {
                max_pos_diff = max_pos_diff.max((f.1[k] - h.1[k]).abs());
                max_vel_diff = max_vel_diff.max((f.2[k] - h.2[k]).abs());
            }
            let x0 = (f.0[0] as f64 + 0.5) * dx;
            max_disp = max_disp.max((f.1[0] - x0).abs());
        }

        assert!(max_disp > 1e-6, "system should have deformed (max_disp={max_disp:.3e})");
        // Free flight p t^2 / (2 rho h) of the loaded layer, of depth h = 2 dx, bounds both runs.
        let time = steps as f64 * 1.0e-6;
        let free_flight = pressure * time * time / (2.0 * 1500.0 * 2.0 * dx);
        assert!(
            max_disp < free_flight,
            "a loaded layer cannot move farther than free flight ({max_disp:.3e} >= {free_flight:.3e})"
        );
        assert!(
            max_pos_diff < 1e-13,
            "half-domain + 2*delta roller collar must match full symmetric domain (max_pos_diff={max_pos_diff:.3e})"
        );
        assert!(
            max_vel_diff < 1e-8,
            "half-domain velocity must match full symmetric domain (max_vel_diff={max_vel_diff:.3e})"
        );
    }

    /// Multi-plane quarter-symmetry corner reflection test: two orthogonal
    /// roller planes (`x = 0` Low and `y = 0` Low) must compose reflections so
    /// corner collar points `(-dx, -dy, z)` mirror `(+dx, +dy, z)` with both
    /// `u_x` and `u_y` negated and `u_z` preserved.
    #[test]
    fn two_orthogonal_planes_reflect_corner_collar_points() {
        let ref_pos = vec![
            [-0.005, -0.005, 0.005], // 0: corner collar (x < 0, y < 0)
            [-0.005, 0.005, 0.005],  // 1: x-collar (x < 0, y > 0)
            [0.005, -0.005, 0.005],  // 2: y-collar (x > 0, y < 0)
            [0.005, 0.005, 0.005],   // 3: physical quadrant (x > 0, y > 0)
        ];
        let p_x = RollerSymmetryPlane::new(0, RollerSymmetrySide::Low, 0.0, 0.02);
        let p_y = RollerSymmetryPlane::new(1, RollerSymmetrySide::Low, 0.0, 0.02);

        let (cx, px, _, ux) = build_local_roller_pairs(&ref_pos, 4, &p_x, 0.02, 1e-9);
        let (cy, py, _, uy) = build_local_roller_pairs(&ref_pos, 4, &p_y, 0.02, 1e-9);
        assert_eq!(ux, 0);
        assert_eq!(uy, 0);

        let mut pos: Vec<[Real; 3]> = ref_pos
            .iter()
            .map(|r| [r[0] as Real, r[1] as Real, r[2] as Real])
            .collect();
        let mut vel = vec![[1.0; 3]; 4];
        // Physical point 3 moves to (0.004, 0.006, 0.007).
        pos[3] = [0.004, 0.006, 0.007];

        // Apply plane x, then plane y sequentially.
        apply_roller_symmetry_pairs_soa(&mut pos, &mut vel, &cx, &px, 0, 0.0);
        apply_roller_symmetry_pairs_soa(&mut pos, &mut vel, &cy, &py, 1, 0.0);

        // Corner point 0 must reflect both x and y, preserving z.
        assert!((pos[0][0] as f64 + 0.004).abs() < 1e-14);
        assert!((pos[0][1] as f64 + 0.006).abs() < 1e-14);
        assert!((pos[0][2] as f64 - 0.007).abs() < 1e-14);
        assert_eq!(vel[0], [0.0; 3]);
    }
}
