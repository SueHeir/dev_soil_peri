//! Volumetric boundary conditions and surface correction for nonlocal heat conduction.

use serde::Deserialize;

/// Side of a coordinate axis on which a planar boundary face lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Low-coordinate side of the domain (fictitious layer lies at `x[axis] <= face`).
    Low,
    /// High-coordinate side of the domain (fictitious layer lies at `x[axis] >= face`).
    High,
}

/// Mode used by [`FixedLayer`] to populate scalar values in the fictitious
/// boundary collar.
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71–96,
/// doi:10.1016/j.jcp.2014.01.027 (§3.1, Eqs. 51–55).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixedLayerMode {
    /// Uniform clamping: `T(x_i) = value` for every point in the fictitious
    /// collar (default; preserves backward compatibility). Produces an
    /// `O(delta)` boundary-layer shift relative to a local isothermal boundary.
    #[default]
    Constant,
    /// Mirror-image (odd-reflected) Dirichlet collar: for each collar point
    /// `x_i` strictly outside `face`, sets `T(x_i) = 2 * value - T(x_i*)`,
    /// where `x_i*` is the reflection of `x_i` across the boundary plane
    /// `x[axis] = face` (points lying directly on the face plane are clamped
    /// to `value`). Exact for any linear temperature gradient normal to the
    /// face and recovers second-order `O(delta^2)` convergence to local
    /// isothermal boundaries.
    ///
    /// Note: fictitious collar values may lie outside the physical interior
    /// range (for example at `t = 0` when a discontinuous jump is applied at
    /// the face); physical interior points remain bounded.
    Mirror,
}

/// Sentinel [`FixedLayerTable::mirror_idx`] entry indicating direct constant
/// clamping (`T[dst] = face_value`) rather than odd reflection.
pub const NO_MIRROR: u32 = u32::MAX;

/// Volumetric boundary layer prescribing a fixed scalar value in a fictitious region
/// outside a planar domain face.
///
/// Convention: the fictitious layer lies outside the body, extending a thickness
/// `depth` (typically equal to the peridynamic horizon) beyond `face` along
/// coordinate axis `axis` (`0` = x, `1` = y, `2` = z):
/// - [`Side::Low`]: `face - depth <= x[axis] <= face`
/// - [`Side::High`]: `face <= x[axis] <= face + depth`
///
/// In [`FixedLayerMode::Constant`] (the default), every collar point is held at
/// `value`. In [`FixedLayerMode::Mirror`], each collar point `x_i` strictly
/// outside `face` is odd-reflected across `x[axis] = face` against its interior
/// mirror partner `x_i*`: `T(x_i) = 2 * value - T(x_i*)` (points on the face
/// plane itself are clamped to `value`).
///
/// Primary sources: Macek, R. W. & Silling, S. A. (2007), "Peridynamics via
/// finite element analysis", *Finite Elem. Anal. Des.* 43(15), 1169-1178,
/// doi:10.1016/j.finel.2007.08.012; Bobaru, F. & Duangpanya, M. (2010), "The
/// peridynamic formulation for transient heat conduction", *Int. J. Heat Mass
/// Transf.* 53(19-20), 4047-4059, doi:10.1016/j.ijheatmasstransfer.2010.05.024;
/// Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and Its Applications*,
/// Springer, Ch. 6, doi:10.1007/978-1-4614-8465-3; Oterkus, S., Madenci, E. &
/// Agwai, A. (2014), "Peridynamic thermal diffusion", *J. Comput. Phys.* 265,
/// 71-96,
/// doi:10.1016/j.jcp.2014.01.027.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FixedLayer {
    /// Coordinate axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Side of the domain on which the boundary face lies.
    pub side: Side,
    /// Coordinate of the boundary face along `axis`.
    pub face: f64,
    /// Thickness of the fictitious layer outside `face` (typically equal to the horizon).
    pub depth: f64,
    /// Prescribed scalar value imposed on the boundary face (or uniformly across the layer in [`FixedLayerMode::Constant`]).
    pub value: f64,
    /// Collar enforcement mode (`"constant"` by default, or `"mirror"` for odd-reflected Dirichlet).
    #[serde(default)]
    pub mode: FixedLayerMode,
}

impl FixedLayer {
    /// Constructs a [`FixedLayer`] in [`FixedLayerMode::Constant`] mode.
    pub const fn constant(axis: usize, side: Side, face: f64, depth: f64, value: f64) -> Self {
        Self {
            axis,
            side,
            face,
            depth,
            value,
            mode: FixedLayerMode::Constant,
        }
    }

    /// Constructs a [`FixedLayer`] in [`FixedLayerMode::Mirror`] (odd-reflected) mode.
    pub const fn mirror(axis: usize, side: Side, face: f64, depth: f64, value: f64) -> Self {
        Self {
            axis,
            side,
            face,
            depth,
            value,
            mode: FixedLayerMode::Mirror,
        }
    }

    /// Returns the reflection of point `x` across the boundary plane `x[axis] = face`.
    #[inline]
    pub fn mirror_point(&self, mut x: [f64; 3]) -> [f64; 3] {
        if self.axis < 3 {
            x[self.axis] = 2.0 * self.face - x[self.axis];
        }
        x
    }

    /// Returns `true` if point `x` lies within the fictitious boundary layer.
    ///
    /// Membership criterion:
    /// - [`Side::Low`]: `self.face - self.depth <= x[self.axis] && x[self.axis] <= self.face`
    /// - [`Side::High`]: `self.face <= x[self.axis] && x[self.axis] <= self.face + self.depth`
    ///
    /// Returns `false` if `self.axis >= 3` or `self.depth < 0.0`.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth < 0.0 {
            return false;
        }
        let coord = x[self.axis];
        match self.side {
            Side::Low => coord >= self.face - self.depth && coord <= self.face,
            Side::High => coord >= self.face && coord <= self.face + self.depth,
        }
    }

    /// Enforces this boundary layer on `t` according to [`Self::mode`].
    ///
    /// - [`FixedLayerMode::Constant`]: sets `t[i] = self.value` for every point
    ///   `xs[i]` in the layer (allocation-free).
    /// - [`FixedLayerMode::Mirror`]: builds a [`FixedLayerTable`] and applies
    ///   odd reflection `t[i] = 2 * self.value - t[j]` against each collar
    ///   point's interior mirror partner `j` (points on the face plane are set
    ///   to `self.value`). For repeated hot-loop calls, prebuild a
    ///   [`FixedLayerTable`] once and call [`FixedLayerTable::apply`].
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != t.len()`.
    pub fn apply(&self, xs: &[[f64; 3]], t: &mut [f64]) {
        assert_eq!(
            xs.len(),
            t.len(),
            "position and field slices must have equal length"
        );
        match self.mode {
            FixedLayerMode::Constant => {
                for (x, val) in xs.iter().zip(t.iter_mut()) {
                    if self.contains(*x) {
                        *val = self.value;
                    }
                }
            }
            FixedLayerMode::Mirror => {
                let table = FixedLayerTable::build(&[*self], xs);
                table.apply(t);
            }
        }
    }
}

/// Default cylinder centerline `[0.0, 0.0, 0.0]` for [`RadialFixedLayer`].
fn default_center() -> [f64; 3] {
    [0.0, 0.0, 0.0]
}

/// Returns the two transverse coordinate axis indices perpendicular to `axis`.
#[inline]
fn transverse_axes(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2),
        1 => (0, 2),
        2 => (0, 1),
        _ => unreachable!("axis must be 0, 1, or 2"),
    }
}

/// Rank-independent deterministic tie-breaker for nearest-neighbor mirror
/// partner selection. Compares squared distance first, then lexicographically
/// by reference coordinates `xj` (which are identical across MPI ranks), and
/// finally by index `j`.
#[inline]
fn is_better_mirror_candidate(
    d2_sq: f64,
    xj: [f64; 3],
    j: u32,
    best_dist_sq: f64,
    best_x: [f64; 3],
    best_idx: u32,
) -> bool {
    if best_idx == NO_MIRROR || d2_sq < best_dist_sq {
        return true;
    }
    if d2_sq > best_dist_sq {
        return false;
    }
    match xj[0]
        .total_cmp(&best_x[0])
        .then_with(|| xj[1].total_cmp(&best_x[1]))
        .then_with(|| xj[2].total_cmp(&best_x[2]))
    {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => j < best_idx,
    }
}

/// Maximum reflection weight `w = d_collar / d_mirror` used for radial mirror
/// reflection on non-conforming lattices, keeping explicit time stepping stable.
const MAX_RADIAL_MIRROR_WEIGHT: f64 = 2.0;

/// Volumetric boundary layer prescribing a fixed scalar value in a fictitious
/// cylindrical collar adjacent to the cylindrical surface `r = radius`.
///
/// The radial distance `r` is measured perpendicular to coordinate axis `axis`
/// (`0` = x, `1` = y, `2` = z) from the cylinder centerline passing through
/// `center` (the `center[axis]` component is ignored):
/// - [`Side::Low`] (inner collar, physical interior `r > radius`):
///   `max(0, radius - depth) <= r <= radius`
/// - [`Side::High`] (outer collar, physical interior `r < radius`):
///   `radius <= r <= radius + depth`
///
/// In [`FixedLayerMode::Constant`] (the default), every collar point is held at
/// `value`. In [`FixedLayerMode::Mirror`], each collar point `x_i` strictly
/// outside the physical interior is reflected radially across `r = radius` to
/// `r* = 2 * radius - r_i` along the same radial ray and axial coordinate,
/// matched to its nearest strictly-interior partner `x_j` (local or cross-rank
/// ghost), and assigned the distance-weighted odd reflection
/// `T(x_i) = (1 + w) * value - w * T(x_j)` with
/// `w = |r_i - radius| / |r_j - radius|` (capped at `2.0` by preferring
/// interior partners with `|r_j - radius| >= 0.5 * |r_i - radius|`). When
/// `|r_j - radius| == |r_i - radius|`, `w = 1.0` and the update reduces
/// identically to `2 * value - T(x_j)`. Points lying directly on `r = radius`
/// are clamped directly to `value`.
///
/// Primary sources: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71–96,
/// doi:10.1016/j.jcp.2014.01.027 (§3.1, mirror-image Dirichlet collar);
/// Bobaru, F. & Duangpanya, M. (2010), "The peridynamic formulation for
/// transient heat conduction", *Int. J. Heat Mass Transf.* 53(19-20),
/// 4047–4059, doi:10.1016/j.ijheatmasstransfer.2010.05.024.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct RadialFixedLayer {
    /// Cylinder axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Point on the cylinder centerline (`center[axis]` is ignored; defaults to `[0, 0, 0]`).
    #[serde(default = "default_center")]
    pub center: [f64; 3],
    /// Side of `r = radius` occupied by the fictitious collar (`Low` = inner, `High` = outer).
    pub side: Side,
    /// Radius `R` of the cylindrical boundary surface (`>= 0.0`).
    pub radius: f64,
    /// Radial thickness of the fictitious collar (`>= 0.0`, typically equal to the horizon).
    pub depth: f64,
    /// Prescribed scalar value imposed on `r = radius` (or uniformly across the collar in [`FixedLayerMode::Constant`]).
    pub value: f64,
    /// Collar enforcement mode (`"constant"` by default, or `"mirror"` for radial odd-reflected Dirichlet).
    #[serde(default)]
    pub mode: FixedLayerMode,
}

impl RadialFixedLayer {
    /// Constructs a [`RadialFixedLayer`] in [`FixedLayerMode::Constant`] mode.
    pub const fn constant(
        axis: usize,
        center: [f64; 3],
        side: Side,
        radius: f64,
        depth: f64,
        value: f64,
    ) -> Self {
        Self {
            axis,
            center,
            side,
            radius,
            depth,
            value,
            mode: FixedLayerMode::Constant,
        }
    }

    /// Constructs a [`RadialFixedLayer`] in [`FixedLayerMode::Mirror`] (radial odd-reflected) mode.
    pub const fn mirror(
        axis: usize,
        center: [f64; 3],
        side: Side,
        radius: f64,
        depth: f64,
        value: f64,
    ) -> Self {
        Self {
            axis,
            center,
            side,
            radius,
            depth,
            value,
            mode: FixedLayerMode::Mirror,
        }
    }

    /// Returns `true` if `axis`, `radius`, and `depth` are valid.
    #[inline]
    fn is_valid(&self) -> bool {
        self.axis < 3
            && self.radius >= 0.0
            && self.radius.is_finite()
            && self.depth >= 0.0
            && self.depth.is_finite()
    }

    /// Returns the radial distance `r` of point `x` from the cylinder centerline.
    ///
    /// Returns `0.0` if `self.axis >= 3`.
    #[inline]
    pub fn radius_of(&self, x: [f64; 3]) -> f64 {
        if self.axis >= 3 {
            return 0.0;
        }
        let (t0, t1) = transverse_axes(self.axis);
        (x[t0] - self.center[t0]).hypot(x[t1] - self.center[t1])
    }

    /// Returns the radial reflection of point `x` across the cylindrical surface
    /// `r = self.radius` along the same radial ray and axial coordinate.
    ///
    /// For a point lying directly on the cylinder axis (`r <= 1e-12 * max(radius, 1)`),
    /// reflects deterministically along the first transverse coordinate axis to
    /// radius `2 * radius`.
    #[inline]
    pub fn mirror_point(&self, mut x: [f64; 3]) -> [f64; 3] {
        if self.axis >= 3 {
            return x;
        }
        let (t0, t1) = transverse_axes(self.axis);
        let d0 = x[t0] - self.center[t0];
        let d1 = x[t1] - self.center[t1];
        let r = d0.hypot(d1);
        let r_mirror = 2.0 * self.radius - r;
        let axis_tol = 1e-12 * self.radius.max(1.0);
        if r > axis_tol {
            let scale = r_mirror / r;
            x[t0] = self.center[t0] + scale * d0;
            x[t1] = self.center[t1] + scale * d1;
        } else {
            x[t0] = self.center[t0] + r_mirror;
            x[t1] = self.center[t1];
        }
        x
    }

    /// Returns `true` if point `x` lies within the fictitious cylindrical collar.
    ///
    /// Membership criterion:
    /// - [`Side::Low`]: `self.radius - self.depth <= r && r <= self.radius`
    /// - [`Side::High`]: `self.radius <= r && r <= self.radius + self.depth`
    ///
    /// Returns `false` if `self.axis >= 3`, `self.radius < 0.0`, `self.depth < 0.0`,
    /// or either geometric parameter is non-finite.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if !self.is_valid() {
            return false;
        }
        let r = self.radius_of(x);
        match self.side {
            Side::Low => r >= self.radius - self.depth && r <= self.radius,
            Side::High => r >= self.radius && r <= self.radius + self.depth,
        }
    }

    /// Enforces this cylindrical boundary collar on `t` according to [`Self::mode`].
    ///
    /// - [`FixedLayerMode::Constant`]: sets `t[i] = self.value` for every point
    ///   `xs[i]` in the collar (allocation-free).
    /// - [`FixedLayerMode::Mirror`]: builds a [`FixedLayerTable`] via
    ///   [`FixedLayerTable::build_radial`] and applies radial odd reflection.
    ///   For repeated hot-loop calls, prebuild a [`FixedLayerTable`] once and
    ///   call [`FixedLayerTable::apply`].
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != t.len()`.
    pub fn apply(&self, xs: &[[f64; 3]], t: &mut [f64]) {
        assert_eq!(
            xs.len(),
            t.len(),
            "position and field slices must have equal length"
        );
        match self.mode {
            FixedLayerMode::Constant => {
                for (x, val) in xs.iter().zip(t.iter_mut()) {
                    if self.contains(*x) {
                        *val = self.value;
                    }
                }
            }
            FixedLayerMode::Mirror => {
                let table = FixedLayerTable::build_radial(&[*self], xs);
                table.apply(t);
            }
        }
    }
}

/// Precomputed Structure-of-Arrays (SoA) lookup table for allocation-free
/// enforcement of one or more planar ([`FixedLayer`]) and/or cylindrical
/// ([`RadialFixedLayer`]) boundary conditions.
///
/// Built once from reference coordinates (e.g. during setup or after domain
/// decomposition) and applied on every timestep in a single flat loop with zero
/// heap allocations, zero hash lookups, and no `f64` atomics — matching a flat
/// device-buffer layout for future GPU execution.
#[derive(Clone, Debug, Default)]
pub struct FixedLayerTable {
    /// Local index (`< nlocal`) of each boundary-collar point to write.
    pub collar_idx: Vec<u32>,
    /// Index (`0..ntotal`, either a local point `< nlocal` or a cross-rank
    /// ghost `>= nlocal`) of the interior mirror partner for odd reflection,
    /// or [`NO_MIRROR`] (`u32::MAX`) for direct constant clamping.
    pub mirror_idx: Vec<u32>,
    /// Prescribed boundary face value `T*` for each entry.
    pub face_value: Vec<f64>,
    /// Reflection weight `w` applied as `T[dst] = (1 + w) * T* - w * T[src]`
    /// (`1.0` for planar equidistant reflection `2 * T* - T[src]`, or
    /// `|r_collar - R| / |r_mirror - R|` for radial mirror reflection).
    /// Ignored when `mirror_idx[k] == NO_MIRROR`.
    pub mirror_weight: Vec<f64>,
}

impl FixedLayerTable {
    /// Creates an empty table with no boundary entries.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the table contains no collar entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.collar_idx.is_empty()
    }

    /// Returns the number of precomputed collar entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.collar_idx.len()
    }

    /// Returns `true` if any mirror entry references a cross-rank ghost partner
    /// (`mirror_idx[k] != NO_MIRROR && mirror_idx[k] as usize >= nlocal`).
    #[inline]
    pub fn has_ghost_mirror(&self, nlocal: usize) -> bool {
        self.mirror_idx
            .iter()
            .any(|&src| src != NO_MIRROR && (src as usize) >= nlocal)
    }

    /// Precomputes the flat SoA collar-to-mirror table for planar `layers` over
    /// the local reference point cloud `xs`.
    ///
    /// Equivalent to [`Self::build_with_ghosts`]`(layers, xs, xs.len())`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() >= u32::MAX as usize`.
    pub fn build(layers: &[FixedLayer], xs: &[[f64; 3]]) -> Self {
        Self::build_with_ghosts(layers, xs, xs.len())
    }

    /// Precomputes the flat SoA collar-to-mirror table for radial/cylindrical
    /// `layers` over the local reference point cloud `xs`.
    ///
    /// Equivalent to [`Self::build_radial_with_ghosts`]`(layers, xs, xs.len())`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() >= u32::MAX as usize`.
    pub fn build_radial(layers: &[RadialFixedLayer], xs: &[[f64; 3]]) -> Self {
        Self::build_radial_with_ghosts(layers, xs, xs.len())
    }

    /// Precomputes the flat SoA collar-to-mirror table for both planar and
    /// radial/cylindrical layers over the local reference point cloud `xs`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() >= u32::MAX as usize`.
    pub fn build_all(
        planar: &[FixedLayer],
        radial: &[RadialFixedLayer],
        xs: &[[f64; 3]],
    ) -> Self {
        Self::build_all_with_ghosts(planar, radial, xs, xs.len())
    }

    /// Precomputes the flat SoA collar-to-mirror table for planar `layers` over
    /// a combined local + ghost reference point cloud `xs`, where `xs[..nlocal]`
    /// are local points owned by this rank and `xs[nlocal..]` are cross-rank
    /// ghost points.
    ///
    /// Only local collar points (`0..nlocal`) are added to `collar_idx`, so
    /// [`Self::apply`] writes exclusively to local rows. For each
    /// [`FixedLayerMode::Mirror`] layer, every local collar point strictly
    /// outside `face` is matched to the nearest strictly-interior point in
    /// `xs[..]` (both local and ghost) to its exact mirror reflection
    /// `x* = (..., 2*face - x[axis], ...)`. This supports MPI decompositions
    /// where a rank boundary coincides with a [`FixedLayerMode::Mirror`] face
    /// plane and the interior mirror partners reside in the neighbor rank's
    /// ghost halo.
    ///
    /// Points lying on the face plane (`|x[axis] - face| <= 1e-12 * max(depth, 1)`)
    /// or layers with no interior points receive [`NO_MIRROR`] (direct clamping
    /// to `layer.value`).
    ///
    /// # Panics
    ///
    /// Panics if `nlocal > xs.len()` or `xs.len() >= u32::MAX as usize`.
    pub fn build_with_ghosts(layers: &[FixedLayer], xs: &[[f64; 3]], nlocal: usize) -> Self {
        Self::build_all_with_ghosts(layers, &[], xs, nlocal)
    }

    /// Precomputes the flat SoA collar-to-mirror table for radial/cylindrical
    /// `layers` over a combined local + ghost reference point cloud `xs`, where
    /// `xs[..nlocal]` are local points owned by this rank and `xs[nlocal..]` are
    /// cross-rank ghost points.
    ///
    /// # Panics
    ///
    /// Panics if `nlocal > xs.len()` or `xs.len() >= u32::MAX as usize`.
    pub fn build_radial_with_ghosts(
        layers: &[RadialFixedLayer],
        xs: &[[f64; 3]],
        nlocal: usize,
    ) -> Self {
        Self::build_all_with_ghosts(&[], layers, xs, nlocal)
    }

    /// Precomputes the flat SoA collar-to-mirror table for both planar
    /// (`FixedLayer`) and radial/cylindrical (`RadialFixedLayer`) boundary
    /// layers over a combined local + ghost reference point cloud `xs`.
    ///
    /// # Panics
    ///
    /// Panics if `nlocal > xs.len()` or `xs.len() >= u32::MAX as usize`.
    pub fn build_all_with_ghosts(
        planar: &[FixedLayer],
        radial: &[RadialFixedLayer],
        xs: &[[f64; 3]],
        nlocal: usize,
    ) -> Self {
        assert!(
            nlocal <= xs.len(),
            "nlocal ({nlocal}) exceeds total point count ({})",
            xs.len()
        );
        assert!(
            xs.len() < NO_MIRROR as usize,
            "point count {} exceeds u32::MAX - 1",
            xs.len()
        );
        let mut table = Self::new();
        table.push_planar_layers(planar, xs, nlocal);
        table.push_radial_layers(radial, xs, nlocal);
        table
    }

    fn push_planar_layers(&mut self, layers: &[FixedLayer], xs: &[[f64; 3]], nlocal: usize) {
        for layer in layers {
            if layer.axis >= 3 || layer.depth < 0.0 {
                continue;
            }
            match layer.mode {
                FixedLayerMode::Constant => {
                    for (i, &x) in xs[..nlocal].iter().enumerate() {
                        if layer.contains(x) {
                            self.collar_idx.push(i as u32);
                            self.mirror_idx.push(NO_MIRROR);
                            self.face_value.push(layer.value);
                            self.mirror_weight.push(1.0);
                        }
                    }
                }
                FixedLayerMode::Mirror => {
                    let axis = layer.axis;
                    let face = layer.face;
                    let face_tol = 1e-12 * layer.depth.max(1.0);

                    // Collect strictly interior points across both local and ghost rows
                    // and sort by (coordinate along `axis`, index) so local indices
                    // deterministically precede ghosts on exact ties.
                    let mut interior: Vec<(f64, u32)> = Vec::new();
                    for (j, &xj) in xs.iter().enumerate() {
                        let c = xj[axis];
                        let is_interior = match layer.side {
                            Side::Low => c > face + face_tol,
                            Side::High => c < face - face_tol,
                        };
                        if is_interior {
                            interior.push((c, j as u32));
                        }
                    }
                    interior.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                    for (i, &x) in xs[..nlocal].iter().enumerate() {
                        if !layer.contains(x) {
                            continue;
                        }
                        if (x[axis] - face).abs() <= face_tol || interior.is_empty() {
                            self.collar_idx.push(i as u32);
                            self.mirror_idx.push(NO_MIRROR);
                            self.face_value.push(layer.value);
                            self.mirror_weight.push(1.0);
                            continue;
                        }

                        let xm = layer.mirror_point(x);
                        let target = xm[axis];
                        let pos = interior.partition_point(|&(c, _)| c < target);

                        let mut best_dist_sq = f64::INFINITY;
                        let mut best_idx = NO_MIRROR;
                        let mut best_x = [0.0; 3];

                        // Scan upward from `pos`.
                        for &(c, j) in &interior[pos..] {
                            let da = c - target;
                            if da * da > best_dist_sq * (1.0 + 1e-12) {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            if is_better_mirror_candidate(
                                d2_sq,
                                xj,
                                j,
                                best_dist_sq,
                                best_x,
                                best_idx,
                            ) {
                                best_dist_sq = d2_sq;
                                best_idx = j;
                                best_x = xj;
                            }
                        }

                        // Scan downward below `pos`.
                        for &(c, j) in interior[..pos].iter().rev() {
                            let da = target - c;
                            if da * da > best_dist_sq * (1.0 + 1e-12) {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            if is_better_mirror_candidate(
                                d2_sq,
                                xj,
                                j,
                                best_dist_sq,
                                best_x,
                                best_idx,
                            ) {
                                best_dist_sq = d2_sq;
                                best_idx = j;
                                best_x = xj;
                            }
                        }

                        self.collar_idx.push(i as u32);
                        self.mirror_idx.push(best_idx);
                        self.face_value.push(layer.value);
                        self.mirror_weight.push(1.0);
                    }
                }
            }
        }
    }

    fn push_radial_layers(&mut self, layers: &[RadialFixedLayer], xs: &[[f64; 3]], nlocal: usize) {
        for layer in layers {
            if !layer.is_valid() {
                continue;
            }
            match layer.mode {
                FixedLayerMode::Constant => {
                    for (i, &x) in xs[..nlocal].iter().enumerate() {
                        if layer.contains(x) {
                            self.collar_idx.push(i as u32);
                            self.mirror_idx.push(NO_MIRROR);
                            self.face_value.push(layer.value);
                            self.mirror_weight.push(1.0);
                        }
                    }
                }
                FixedLayerMode::Mirror => {
                    let radius = layer.radius;
                    let face_tol = 1e-12 * layer.depth.max(radius).max(1.0);

                    // Collect strictly interior points across both local and ghost rows,
                    // sorted by radial distance `r_j`. By the reverse triangle inequality,
                    // `|x_j - x_m| >= |r_j - r_m|`, giving an exact pruning bound.
                    let mut interior: Vec<(f64, u32)> = Vec::new();
                    for (j, &xj) in xs.iter().enumerate() {
                        let rj = layer.radius_of(xj);
                        let is_interior = match layer.side {
                            Side::Low => rj > radius + face_tol,
                            Side::High => rj < radius - face_tol,
                        };
                        if is_interior {
                            interior.push((rj, j as u32));
                        }
                    }
                    interior.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                    for (i, &x) in xs[..nlocal].iter().enumerate() {
                        if !layer.contains(x) {
                            continue;
                        }
                        let ri = layer.radius_of(x);
                        let di = (ri - radius).abs();
                        if di <= face_tol || interior.is_empty() {
                            self.collar_idx.push(i as u32);
                            self.mirror_idx.push(NO_MIRROR);
                            self.face_value.push(layer.value);
                            self.mirror_weight.push(1.0);
                            continue;
                        }

                        let xm = layer.mirror_point(x);
                        let target_r = layer.radius_of(xm);
                        let pos = interior.partition_point(|&(rj, _)| rj < target_r);
                        let min_safe_dj = di / MAX_RADIAL_MIRROR_WEIGHT;

                        let mut best_safe_dist_sq = f64::INFINITY;
                        let mut best_safe_idx = NO_MIRROR;
                        let mut best_safe_x = [0.0; 3];
                        let mut best_safe_dj = 0.0_f64;

                        let mut best_any_dist_sq = f64::INFINITY;
                        let mut best_any_idx = NO_MIRROR;
                        let mut best_any_x = [0.0; 3];
                        let mut best_any_dj = 0.0_f64;

                        // Scan upward from `pos`.
                        for &(rj, j) in &interior[pos..] {
                            let dr = rj - target_r;
                            if dr * dr > best_safe_dist_sq * (1.0 + 1e-12) {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            let dj = (rj - radius).abs();
                            if dj >= min_safe_dj
                                && is_better_mirror_candidate(
                                    d2_sq,
                                    xj,
                                    j,
                                    best_safe_dist_sq,
                                    best_safe_x,
                                    best_safe_idx,
                                )
                            {
                                best_safe_dist_sq = d2_sq;
                                best_safe_idx = j;
                                best_safe_x = xj;
                                best_safe_dj = dj;
                            }
                            if is_better_mirror_candidate(
                                d2_sq,
                                xj,
                                j,
                                best_any_dist_sq,
                                best_any_x,
                                best_any_idx,
                            ) {
                                best_any_dist_sq = d2_sq;
                                best_any_idx = j;
                                best_any_x = xj;
                                best_any_dj = dj;
                            }
                        }

                        // Scan downward below `pos`.
                        for &(rj, j) in interior[..pos].iter().rev() {
                            let dr = target_r - rj;
                            if dr * dr > best_safe_dist_sq * (1.0 + 1e-12) {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            let dj = (rj - radius).abs();
                            if dj >= min_safe_dj
                                && is_better_mirror_candidate(
                                    d2_sq,
                                    xj,
                                    j,
                                    best_safe_dist_sq,
                                    best_safe_x,
                                    best_safe_idx,
                                )
                            {
                                best_safe_dist_sq = d2_sq;
                                best_safe_idx = j;
                                best_safe_x = xj;
                                best_safe_dj = dj;
                            }
                            if is_better_mirror_candidate(
                                d2_sq,
                                xj,
                                j,
                                best_any_dist_sq,
                                best_any_x,
                                best_any_idx,
                            ) {
                                best_any_dist_sq = d2_sq;
                                best_any_idx = j;
                                best_any_x = xj;
                                best_any_dj = dj;
                            }
                        }

                        let (chosen_idx, chosen_dj) = if best_safe_idx != NO_MIRROR {
                            (best_safe_idx, best_safe_dj)
                        } else {
                            (best_any_idx, best_any_dj)
                        };
                        let weight = if chosen_idx == NO_MIRROR || chosen_dj <= face_tol {
                            1.0
                        } else {
                            (di / chosen_dj).min(MAX_RADIAL_MIRROR_WEIGHT)
                        };

                        self.collar_idx.push(i as u32);
                        self.mirror_idx.push(chosen_idx);
                        self.face_value.push(layer.value);
                        self.mirror_weight.push(weight);
                    }
                }
            }
        }
    }

    /// Applies all precomputed boundary-collar updates to `t` in a single
    /// allocation-free SoA pass.
    ///
    /// - When `mirror_idx[k] == NO_MIRROR`: `t[dst] = face_value[k]`
    /// - Otherwise: `t[dst] = (1.0 + mirror_weight[k]) * face_value[k] - mirror_weight[k] * t[src]`
    ///   (which reduces bit-for-bit to `2.0 * face_value[k] - t[src]` when `mirror_weight[k] == 1.0`).
    ///
    /// For non-overlapping collars, reads (`src`) lie strictly inside the
    /// physical interior and writes (`dst`) lie inside the fictitious collar,
    /// so every entry is independent and race-free without atomics.
    pub fn apply(&self, t: &mut [f64]) {
        debug_assert_eq!(self.collar_idx.len(), self.mirror_idx.len());
        debug_assert_eq!(self.collar_idx.len(), self.face_value.len());
        debug_assert_eq!(self.collar_idx.len(), self.mirror_weight.len());
        for k in 0..self.collar_idx.len() {
            let dst = self.collar_idx[k] as usize;
            let src = self.mirror_idx[k];
            let val = self.face_value[k];
            t[dst] = if src == NO_MIRROR {
                val
            } else {
                let w = self.mirror_weight[k];
                (1.0 + w) * val - w * t[src as usize]
            };
        }
    }
}

/// Volumetric boundary layer prescribing an inward surface heat flux `flux`
/// [W/m^2] over an interior boundary region adjacent to a planar domain face.
///
/// Convention: the flux layer lies *inside* the body, extending a thickness
/// `depth` (typically one grid spacing `dx` or one horizon `delta`) inward from
/// `face` along coordinate axis `axis` (`0` = x, `1` = y, `2` = z):
/// - [`Side::Low`]: `face <= x[axis] <= face + depth`
/// - [`Side::High`]: `face - depth <= x[axis] <= face`
///
/// A positive `flux` injects thermal energy into the body via the equivalent
/// volumetric heat generation `q_vol = flux / depth` [W/m^3]; a negative `flux`
/// extracts heat. When the layer spans an integer number of uniform grid planes
/// with `depth = n_planes * dx`, total injected power `sum_{i in layer} q_vol * V_i`
/// equals `flux * A` exactly.
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71–96,
/// doi:10.1016/j.jcp.2014.01.027 (§3.2, volumetric heat-flux boundary layer).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FluxLayer {
    /// Coordinate axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Side of the domain on which the boundary face lies.
    pub side: Side,
    /// Coordinate of the boundary face along `axis`.
    pub face: f64,
    /// Thickness of the interior volumetric flux layer (> 0).
    pub depth: f64,
    /// Prescribed inward surface heat flux `q_s` [W/m^2] (positive = heating).
    pub flux: f64,
}

impl FluxLayer {
    /// Returns `true` if point `x` lies within the interior flux boundary layer.
    ///
    /// Membership criterion:
    /// - [`Side::Low`]: `self.face <= x[self.axis] && x[self.axis] <= self.face + self.depth`
    /// - [`Side::High`]: `self.face - self.depth <= x[self.axis] && x[self.axis] <= self.face`
    ///
    /// Returns `false` if `self.axis >= 3` or `self.depth <= 0.0`.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth <= 0.0 {
            return false;
        }
        let coord = x[self.axis];
        match self.side {
            Side::Low => coord >= self.face && coord <= self.face + self.depth,
            Side::High => coord >= self.face - self.depth && coord <= self.face,
        }
    }

    /// Returns the equivalent volumetric heat source `flux / depth` [W/m^3].
    ///
    /// # Panics
    ///
    /// Panics if `self.depth <= 0.0` or `!self.depth.is_finite()` or `!self.flux.is_finite()`.
    pub fn volumetric_source(&self) -> f64 {
        assert!(
            self.depth > 0.0 && self.depth.is_finite(),
            "FluxLayer depth must be positive and finite, got {}",
            self.depth
        );
        assert!(
            self.flux.is_finite(),
            "FluxLayer flux must be finite, got {}",
            self.flux
        );
        self.flux / self.depth
    }

    /// Adds `self.volumetric_source()` to `q[i]` for every point `xs[i]` in the layer.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != q.len()`.
    pub fn apply_source(&self, xs: &[[f64; 3]], q: &mut [f64]) {
        assert_eq!(
            xs.len(),
            q.len(),
            "position and heat-source slices must have equal length"
        );
        let q_vol = self.volumetric_source();
        for (x, val) in xs.iter().zip(q.iter_mut()) {
            if self.contains(*x) {
                *val += q_vol;
            }
        }
    }
}

/// Volumetric boundary layer prescribing a Newton-cooling (Robin) convective
/// boundary condition on an interior region adjacent to a planar domain face.
///
/// Convention: mirrors [`FluxLayer`] — the volumetric layer lies **inside**
/// the physical body, extending a thickness `depth` (typically one grid
/// spacing `dx` or one horizon `delta`) inward from `face` along coordinate
/// axis `axis` (`0` = x, `1` = y, `2` = z):
/// - [`Side::Low`]: `face <= x[axis] <= face + depth`
/// - [`Side::High`]: `face - depth <= x[axis] <= face`
///
/// For each point `i` in the layer at temperature `T_i`, Newton's law of
/// cooling imposes inward surface heat flux `q_s = h * (T_inf - T_i)` (W/m^2),
/// distributed as the volumetric heat generation density
/// `q_vol(T_i) = h * (T_inf - T_i) / depth` (W/m^3).
///
/// # Horizon-consistent (`m`-consistent) layers
///
/// With the legacy point-membership rule (`cell_size = 0`), the sink is
/// conservative only when `depth` is a whole number of lattice planes, so
/// `depth` is usually set to `dx`. That ties the layer to the grid: under
/// `m = delta / dx` refinement at fixed horizon the whole sink collapses into a
/// layer much thinner than the horizon, and the error against the local Robin
/// solution grows with `m` (in the 1-D Carslaw & Jaeger test it rises from
/// 0.46% at `m = 3` to 2.6% at `m = 24`).
///
/// Setting [`ConvectiveLayer::cell_size`] to the lattice spacing switches to
/// cell-overlap weighting: point `i` is treated as owning the slab
/// `[s_i - cell_size/2, s_i + cell_size/2]` along `axis` (`s_i` = distance into
/// the body from `face`), and receives the fraction of that slab lying inside
/// `[0, depth]` (see [`ConvectiveLayer::weight`]). The summed sink per unit face
/// area is then exactly `h * (T_inf - T)` for **any** `depth >= cell_size / 2`,
/// so `depth` can be a fixed fraction of the horizon (for example
/// `depth = delta / 3`, which equals `dx` at `m = 3`) and the layer keeps its
/// physical thickness as `m` grows. This assumes a regular lattice with planes
/// normal to `axis` at spacing `cell_size`.
///
/// Primary sources: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71–96,
/// doi:10.1016/j.jcp.2014.01.027 (§3.2); Madenci, E. & Oterkus, E. (2014),
/// *Peridynamic Theory and Its Applications*, Springer, Ch. 6.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct ConvectiveLayer {
    /// Coordinate axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Side of the domain on which the boundary face lies.
    pub side: Side,
    /// Coordinate of the boundary face along `axis`.
    pub face: f64,
    /// Thickness of the interior volumetric convective layer (> 0).
    pub depth: f64,
    /// Convective heat transfer coefficient `h` (W/(m^2*K), >= 0).
    pub heat_transfer_coeff: f64,
    /// Ambient / fluid bath temperature `T_inf` (K).
    pub ambient_temperature: f64,
    /// Lattice spacing normal to the face used for cell-overlap weighting
    /// (see [`ConvectiveLayer::weight`]). `0` (the default) keeps the legacy
    /// point-membership rule: weight `1` inside the layer, `0` outside.
    #[serde(default)]
    pub cell_size: f64,
}

impl ConvectiveLayer {
    /// Constructs a [`ConvectiveLayer`].
    pub const fn new(
        axis: usize,
        side: Side,
        face: f64,
        depth: f64,
        heat_transfer_coeff: f64,
        ambient_temperature: f64,
    ) -> Self {
        Self {
            axis,
            side,
            face,
            depth,
            heat_transfer_coeff,
            ambient_temperature,
            cell_size: 0.0,
        }
    }

    /// Returns a copy that uses cell-overlap weighting with lattice spacing
    /// `cell_size` normal to the face (see [`ConvectiveLayer::weight`]).
    pub const fn with_cell_size(mut self, cell_size: f64) -> Self {
        self.cell_size = cell_size;
        self
    }

    /// Fraction in `[0, 1]` of the convective sink density applied at point `x`.
    ///
    /// With `cell_size <= 0` this is `1` if [`ConvectiveLayer::contains`] and `0`
    /// otherwise. With `cell_size > 0` it is the length of
    /// `[s - cell_size/2, s + cell_size/2] ∩ [0, depth]` divided by `cell_size`,
    /// where `s` is the signed distance of `x` into the body from `face`.
    /// Weights within `1e-9` of `0` or `1` are snapped, so a layer whose depth
    /// is a whole number of planes reproduces the legacy rule exactly.
    pub fn weight(&self, x: [f64; 3]) -> f64 {
        if self.axis >= 3 || self.depth <= 0.0 {
            return 0.0;
        }
        if self.cell_size <= 0.0 {
            return if self.contains(x) { 1.0 } else { 0.0 };
        }
        let s = match self.side {
            Side::Low => x[self.axis] - self.face,
            Side::High => self.face - x[self.axis],
        };
        let half = 0.5 * self.cell_size;
        let overlap = (s + half).min(self.depth) - (s - half).max(0.0);
        let w = (overlap / self.cell_size).clamp(0.0, 1.0);
        if w < 1e-9 {
            0.0
        } else if w > 1.0 - 1e-9 {
            1.0
        } else {
            w
        }
    }

    /// Returns `true` if point `x` lies within the interior convective layer.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth <= 0.0 {
            return false;
        }
        let coord = x[self.axis];
        match self.side {
            Side::Low => coord >= self.face && coord <= self.face + self.depth,
            Side::High => coord >= self.face - self.depth && coord <= self.face,
        }
    }

    /// Returns the volumetric convective rate coefficient `h / depth` [W/(m^3*K)].
    pub fn volumetric_rate_coeff(&self) -> f64 {
        assert!(
            self.depth > 0.0 && self.depth.is_finite(),
            "ConvectiveLayer depth must be positive and finite, got {}",
            self.depth
        );
        assert!(
            self.heat_transfer_coeff >= 0.0 && self.heat_transfer_coeff.is_finite(),
            "ConvectiveLayer heat_transfer_coeff must be non-negative and finite, got {}",
            self.heat_transfer_coeff
        );
        self.heat_transfer_coeff / self.depth
    }

    /// Returns the equivalent volumetric convective heat source
    /// `h * (T_inf - temperature) / depth` [W/m^3].
    pub fn volumetric_source(&self, temperature: f64) -> f64 {
        assert!(
            self.ambient_temperature.is_finite() && temperature.is_finite(),
            "ConvectiveLayer temperatures must be finite"
        );
        self.volumetric_rate_coeff() * (self.ambient_temperature - temperature)
    }

    /// Adds `self.volumetric_source(temperatures[i])` to `q[i]` for every point
    /// `xs[i]` in the layer.
    pub fn apply_source(&self, xs: &[[f64; 3]], temperatures: &[f64], q: &mut [f64]) {
        assert!(
            xs.len() == temperatures.len() && xs.len() == q.len(),
            "position, temperature, and heat-source slices must have equal length"
        );
        let coeff = self.volumetric_rate_coeff();
        assert!(
            self.ambient_temperature.is_finite(),
            "ConvectiveLayer ambient_temperature must be finite"
        );
        for ((x, &t), val) in xs.iter().zip(temperatures.iter()).zip(q.iter_mut()) {
            let w = self.weight(*x);
            if w > 0.0 {
                *val += w * coeff * (self.ambient_temperature - t);
            }
        }
    }
}

/// Solves the coupled 3x3 fourth-moment linear system
///
/// ```text
/// sum_{b=0..3} M[a][b] * f[b] = target[a]
/// ```
///
/// where `M[a][b] = sum_j kappa_j * (xi_a^2 * xi_b^2 / |xi|^3) * vol_j` and
/// `rates[a] = sum_b M[a][b] = sum_j kappa_j * (xi_a^2 / |xi|) * vol_j`, so
/// that applying the directional bond correction
/// `g(xi) = sum_b (xi_b^2 / |xi|^2) * f[b]` recovers the exact classical
/// principal conduction rate `target[a] = 2 * k[a]` along every active axis
/// even when `f[0], f[1], f[2]` are unequal (as in orthotropic media on low-`m`
/// cubic lattices or near truncated boundaries).
///
/// Inactive axes (`rates[a] == 0.0`) are decoupled with `f[a] = 1.0`. If the
/// equilibrated system is singular/ill-conditioned, or if any active component
/// is non-positive or non-finite (which can occur for extreme anisotropy in
/// oblique rotated frames on coarse lattices), falls back to the strictly
/// positive uncoupled diagonal ratio `target[a] / rates[a]`.
///
/// Allocation-free (stack-only arrays), suitable for future GPU porting.
pub(crate) fn solve_moment_correction_factors(
    m: [[f64; 3]; 3],
    target: [f64; 3],
    rates: [f64; 3],
) -> [f64; 3] {
    let mut fallback = [1.0_f64; 3];
    let mut active = [false; 3];
    let mut any_active = false;
    let mut all_positive_target = true;

    for a in 0..3 {
        if rates[a] > 0.0 {
            active[a] = true;
            any_active = true;
            fallback[a] = target[a] / rates[a];
            if !(target[a] > 0.0 && target[a].is_finite()) {
                all_positive_target = false;
            }
        }
    }

    if !any_active || !all_positive_target {
        return fallback;
    }

    // Build row-equilibrated 3x3 augmented matrix [A | b] where each active row
    // is divided by rates[a] so A[a][b] in [0, 1] with row sum 1.0, making the
    // pivot threshold completely scale-invariant. Inactive axes get identity rows.
    let mut aug = [[0.0_f64; 4]; 3];
    for a in 0..3 {
        if active[a] {
            let inv_r = 1.0 / rates[a];
            for b in 0..3 {
                aug[a][b] = m[a][b] * inv_r;
            }
            aug[a][3] = target[a] * inv_r;
        } else {
            aug[a][a] = 1.0;
            aug[a][3] = 1.0;
        }
    }

    // Gaussian elimination with partial pivoting on the 3x3 system.
    for col in 0..3 {
        let mut piv_row = col;
        let mut piv_abs = aug[col][col].abs();
        for (row, aug_row) in aug.iter().enumerate().skip(col + 1) {
            let v = aug_row[col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = row;
            }
        }
        if !(piv_abs > 1e-12 && piv_abs.is_finite()) {
            return fallback;
        }
        if piv_row != col {
            aug.swap(col, piv_row);
        }
        let (head, tail) = aug.split_at_mut(col + 1);
        let piv_vals = &head[col];
        let piv = piv_vals[col];
        for dst_row in tail {
            let factor = dst_row[col] / piv;
            dst_row[col] = 0.0;
            for (dst, &src) in dst_row[(col + 1)..4].iter_mut().zip(&piv_vals[(col + 1)..4]) {
                *dst -= factor * src;
            }
        }
    }

    let mut sol = [1.0_f64; 3];
    for row in (0..3).rev() {
        let mut rhs = aug[row][3];
        for c in (row + 1)..3 {
            rhs -= aug[row][c] * sol[c];
        }
        let val = rhs / aug[row][row];
        if !(val > 0.0 && val.is_finite()) {
            return fallback;
        }
        sol[row] = val;
    }

    // Preserve exact 1.0 for inactive axes.
    for a in 0..3 {
        if !active[a] {
            sol[a] = 1.0;
        }
    }
    sol
}

/// Computes axis-wise surface correction factors for nonlocal heat conduction.
///
/// Each entry in `family` is `(xi, vol_j)`, where `xi` is the bond vector
/// `x_j - x_i` and `vol_j` is the volume associated with neighbor `j`.
///
/// For each axis `a in {0, 1, 2}`, the quadratic test field `T(x) = x_a^2` has
/// classical conduction rate `div(k grad T) = 2 * k`. When each bond is scaled
/// by the directional factor `g(xi) = sum_b (xi[b]^2 / |xi|^2) * f[b]` from
/// [`bond_correction`], the discrete nonlocal rate at `x = 0` is the coupled
/// linear system:
///
/// ```text
/// sum_{b=0..3} M[a][b] * f[b] = 2 * k
/// M[a][b] = sum_{(xi, vol_j) in family, |xi| > 0}
///     kappa * (xi[a]^2 * xi[b]^2 / |xi|^3) * vol_j
/// ```
///
/// Solving this 3x3 symmetric fourth-moment system eliminates cross-axis
/// quadrature coupling whenever `f[0], f[1], f[2]` differ (e.g. near truncated
/// boundaries), while reducing identically to `f[a] = (2 * k) / rate[a]` on
/// cubic-symmetric interior families. Axes with zero nonlocal rate return
/// `1.0`.
///
/// Primary sources: Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and
/// Its Applications*, Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3;
/// Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic thermal
/// diffusion", *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Le, Q. V. & Bobaru, F. (2018), "Surface corrections for peridynamic models
/// in elasticity and fracture", *Comput. Mech.* 61(4), 499-518,
/// doi:10.1007/s00466-017-1469-1 (energy/flux-matching surface correction
/// framework adapted to quadratic thermal test fields).
pub fn correction_factors(k: f64, kappa: f64, family: &[([f64; 3], f64)]) -> [f64; 3] {
    let mut rates = [0.0_f64; 3];
    let mut moment = [[0.0_f64; 3]; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let coeff = kappa * vol / dist;
        let inv_norm_sq = 1.0 / norm_sq;
        let x2 = [xi[0] * xi[0], xi[1] * xi[1], xi[2] * xi[2]];
        for a in 0..3 {
            let ca = coeff * x2[a];
            rates[a] += ca;
            let ca_n = ca * inv_norm_sq;
            for b in 0..3 {
                moment[a][b] += ca_n * x2[b];
            }
        }
    }

    let classical = 2.0 * k;
    solve_moment_correction_factors(moment, [classical; 3], rates)
}

/// Combines endpoint surface correction factors into a scalar bond correction factor.
///
/// With unit bond direction `n = xi / |xi|`, the bond correction factor is:
///
/// `g = 0.5 * (sum_{a=0..3} n_a^2 * f_i[a] + sum_{a=0..3} n_a^2 * f_j[a])`
///
/// Returns `1.0` if `|xi| == 0.0`.
///
/// Primary sources: Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and
/// Its Applications*, Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3;
/// Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic thermal
/// diffusion", *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Le, Q. V. & Bobaru, F. (2018), "Surface corrections for peridynamic models
/// in elasticity and fracture", *Comput. Mech.* 61(4), 499-518,
/// doi:10.1007/s00466-017-1469-1. Note: this function uses the symmetric
/// quadratic-form directional average `sum_a n_a^2 f[a]`, which matches the
/// axis factors along coordinate directions, rather than the ellipsoid
/// interpolation `((n_a / f[a])^2)^{-1/2}` of Madenci & Oterkus (2014).
pub fn bond_correction(f_i: [f64; 3], f_j: [f64; 3], xi: [f64; 3]) -> f64 {
    let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    if norm_sq == 0.0 {
        return 1.0;
    }
    let mut g_i = 0.0;
    let mut g_j = 0.0;
    for a in 0..3 {
        let n_sq = (xi[a] * xi[a]) / norm_sq;
        g_i += n_sq * f_i[a];
        g_j += n_sq * f_j[a];
    }
    0.5 * (g_i + g_j)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic_lattice_family(dx: f64, radius_steps: i32) -> Vec<([f64; 3], f64)> {
        let vol = dx * dx * dx;
        let delta = (radius_steps as f64) * dx;
        let delta_sq = delta * delta + 1e-12;
        let mut family = Vec::new();
        for ix in -radius_steps..=radius_steps {
            for iy in -radius_steps..=radius_steps {
                for iz in -radius_steps..=radius_steps {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    let r_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
                    if r_sq <= delta_sq {
                        family.push((xi, vol));
                    }
                }
            }
        }
        family
    }

    #[test]
    fn complete_family_factors_are_unity() {
        let family = cubic_lattice_family(0.25, 3);
        let k = 1.75;
        let sum_x: f64 = family
            .iter()
            .map(|&(xi, vol)| {
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                (xi[0] * xi[0] / r) * vol
            })
            .sum();
        let kappa = (2.0 * k) / sum_x;
        let factors = correction_factors(k, kappa, &family);
        for (a, &f) in factors.iter().enumerate() {
            assert!(
                (f - 1.0).abs() < 1e-12,
                "axis {a}: expected 1.0 within 1e-12, got {f}"
            );
        }
    }

    #[test]
    fn half_space_truncated_family_factors() {
        let full_family = cubic_lattice_family(0.5, 1);
        let k = 2.0;
        let sum_x: f64 = full_family
            .iter()
            .map(|&(xi, vol)| {
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                (xi[0] * xi[0] / r) * vol
            })
            .sum();
        let kappa = (2.0 * k) / sum_x;

        let half_family: Vec<([f64; 3], f64)> = full_family
            .into_iter()
            .filter(|&(xi, _)| xi[0] >= 0.0)
            .collect();
        let factors = correction_factors(k, kappa, &half_family);

        assert!(
            (factors[0] - 2.0).abs() / 2.0 < 0.10,
            "x-factor expected near 2.0 (within 10%), got {}",
            factors[0]
        );
        assert!(
            (factors[1] - 1.0).abs() < 0.10,
            "y-factor expected near 1.0 (within 10%), got {}",
            factors[1]
        );
        assert!(
            (factors[2] - 1.0).abs() < 0.10,
            "z-factor expected near 1.0 (within 10%), got {}",
            factors[2]
        );
    }

    #[test]
    fn zero_nonlocal_rate_axis_returns_one() {
        let family = [([1.0, 0.0, 0.0], 1.0), ([0.0, 1.0, 0.0], 1.0)];
        let factors = correction_factors(1.5, 3.0, &family);
        assert!((factors[0] - 1.0).abs() < 1e-12);
        assert!((factors[1] - 1.0).abs() < 1e-12);
        assert!((factors[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bond_correction_projection_and_symmetry() {
        let f_i = [2.0, 1.2, 1.5];
        let f_j = [1.4, 1.8, 1.1];

        let gx = bond_correction(f_i, f_j, [2.5, 0.0, 0.0]);
        assert!((gx - 0.5 * (f_i[0] + f_j[0])).abs() < 1e-12);

        let gy = bond_correction(f_i, f_j, [0.0, -3.0, 0.0]);
        assert!((gy - 0.5 * (f_i[1] + f_j[1])).abs() < 1e-12);

        let diag = [1.0, 1.0, 1.0];
        let expected_diag =
            0.5 * ((f_i[0] + f_i[1] + f_i[2]) / 3.0 + (f_j[0] + f_j[1] + f_j[2]) / 3.0);
        let gd = bond_correction(f_i, f_j, diag);
        assert!((gd - expected_diag).abs() < 1e-12);

        let gd_rev = bond_correction(f_j, f_i, [-2.0, -2.0, -2.0]);
        assert!((gd - gd_rev).abs() < 1e-12);

        assert!((bond_correction(f_i, f_j, [0.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fixed_layer_contains_and_apply() {
        let low_layer = FixedLayer::constant(0, Side::Low, 0.0, 0.3, 100.0);
        let xs = [
            [-0.35, 0.0, 0.0],
            [-0.30, 0.5, -0.5],
            [-0.15, 0.0, 0.0],
            [0.00, 1.0, 0.0],
            [0.05, 0.0, 0.0],
        ];
        let expected_contains = [false, true, true, true, false];
        for (x, &exp) in xs.iter().zip(expected_contains.iter()) {
            assert_eq!(low_layer.contains(*x), exp);
        }

        let mut t = [10.0, 20.0, 30.0, 40.0, 50.0];
        low_layer.apply(&xs, &mut t);
        let expected_t = [10.0, 100.0, 100.0, 100.0, 50.0];
        for (val, exp) in t.iter().zip(expected_t.iter()) {
            assert!((val - exp).abs() < 1e-12);
        }

        let high_layer = FixedLayer::constant(1, Side::High, 1.0, 0.25, 250.0);
        let ys = [
            [0.0, 0.90, 0.0],
            [0.0, 1.00, 0.0],
            [0.0, 1.20, 0.0],
            [0.0, 1.25, 0.0],
            [0.0, 1.30, 0.0],
        ];
        let expected_high_contains = [false, true, true, true, false];
        for (y, &exp) in ys.iter().zip(expected_high_contains.iter()) {
            assert_eq!(high_layer.contains(*y), exp);
        }

        let mut t_high = [1.0, 2.0, 3.0, 4.0, 5.0];
        high_layer.apply(&ys, &mut t_high);
        let expected_t_high = [1.0, 250.0, 250.0, 250.0, 5.0];
        for (val, exp) in t_high.iter().zip(expected_t_high.iter()) {
            assert!((val - exp).abs() < 1e-12);
        }
    }

    #[test]
    fn fixed_layer_mirror_odd_reflection_1d_and_linear_exactness() {
        // Cell-centered 1D lattice on [-0.3, 1.3] with dx = 0.1.
        // Low face at x = 0.0 (T_a = 20.0), high face at x = 1.0 (T_b = 100.0).
        let dx = 0.1;
        let xs: Vec<[f64; 3]> = (-3..13)
            .map(|k| [(k as f64 + 0.5) * dx, 0.0, 0.0])
            .collect();
        let low = FixedLayer::mirror(0, Side::Low, 0.0, 0.3, 20.0);
        let high = FixedLayer::mirror(0, Side::High, 1.0, 0.3, 100.0);

        let table = FixedLayerTable::build(&[low, high], &xs);
        assert_eq!(table.len(), 6, "3 low collar + 3 high collar points");
        assert!(
            table.mirror_idx.iter().all(|&m| m != NO_MIRROR),
            "all cell-centered collar points should have interior mirror partners"
        );

        // Linear profile T(x) = 20 + 80 * x on interior, perturbed arbitrarily in collars.
        let mut t: Vec<f64> = xs
            .iter()
            .map(|x| {
                if x[0] < 0.0 || x[0] > 1.0 {
                    999.0
                } else {
                    20.0 + 80.0 * x[0]
                }
            })
            .collect();

        table.apply(&mut t);

        // Odd reflection of a linear profile reproduces the exact linear extrapolation.
        for (i, x) in xs.iter().enumerate() {
            let expected = 20.0 + 80.0 * x[0];
            assert!(
                (t[i] - expected).abs() < 1e-12,
                "point {i} (x={}): got {}, expected {}",
                x[0],
                t[i],
                expected
            );
        }

        // FixedLayer::apply in Mirror mode must match FixedLayerTable::apply bit-for-bit.
        let mut t_direct = vec![0.0; xs.len()];
        for (i, x) in xs.iter().enumerate() {
            t_direct[i] = if x[0] < 0.0 || x[0] > 1.0 {
                -123.0
            } else {
                20.0 + 80.0 * x[0]
            };
        }
        low.apply(&xs, &mut t_direct);
        high.apply(&xs, &mut t_direct);
        for i in 0..xs.len() {
            assert_eq!(t_direct[i], t[i]);
        }
    }

    #[test]
    fn fixed_layer_mirror_face_point_clamps_directly() {
        // Lattice with a point sitting directly on the boundary plane x = 0.0.
        let xs = [
            [-0.2, 0.0, 0.0],
            [-0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ];
        let low = FixedLayer::mirror(0, Side::Low, 0.0, 0.25, 50.0);
        let table = FixedLayerTable::build(&[low], &xs);
        assert_eq!(table.len(), 3);
        assert_eq!(table.mirror_idx[0], 4); // -0.2 -> +0.2
        assert_eq!(table.mirror_idx[1], 3); // -0.1 -> +0.1
        assert_eq!(table.mirror_idx[2], NO_MIRROR); // 0.0 -> direct clamp

        let mut t = [0.0, 0.0, 999.0, 70.0, 85.0];
        table.apply(&mut t);
        assert!((t[0] - (2.0 * 50.0 - 85.0)).abs() < 1e-12);
        assert!((t[1] - (2.0 * 50.0 - 70.0)).abs() < 1e-12);
        assert!((t[2] - 50.0).abs() < 1e-12);
        // Repeated application is idempotent (no oscillation on the face point).
        let t_once = t;
        table.apply(&mut t);
        assert_eq!(t, t_once);
    }

    #[test]
    fn fixed_layer_mirror_3d_matches_transverse_coordinates() {
        // 3D grid with 2x2 points in (y, z) and 4 planes in x: -0.15, -0.05, +0.05, +0.15.
        let x_coords = [-0.15, -0.05, 0.05, 0.15];
        let yz = [0.05, 0.15];
        let mut xs = Vec::new();
        for &x in &x_coords {
            for &y in &yz {
                for &z in &yz {
                    xs.push([x, y, z]);
                }
            }
        }
        let low = FixedLayer::mirror(0, Side::Low, 0.0, 0.2, 10.0);
        let table = FixedLayerTable::build(&[low], &xs);
        assert_eq!(table.len(), 8);

        // Give each transverse (y, z) column a distinct interior temperature profile.
        let mut t: Vec<f64> = xs
            .iter()
            .map(|p| {
                if p[0] < 0.0 {
                    -500.0
                } else {
                    10.0 + 100.0 * p[0] + 1000.0 * p[1] + 10000.0 * p[2]
                }
            })
            .collect();
        table.apply(&mut t);

        for (i, p) in xs.iter().enumerate() {
            if p[0] < 0.0 {
                let xm = [ -p[0], p[1], p[2] ];
                let t_mirror = 10.0 + 100.0 * xm[0] + 1000.0 * xm[1] + 10000.0 * xm[2];
                let expected = 2.0 * 10.0 - t_mirror;
                assert!(
                    (t[i] - expected).abs() < 1e-12,
                    "3D mirror mismatch at {:?}: got {}, expected {}",
                    p,
                    t[i],
                    expected
                );
            }
        }
    }

    #[test]
    fn fixed_layer_serde_defaults_to_constant_and_parses_mirror() {
        let toml_default = r#"
axis = 0
side = "low"
face = 0.0
depth = 0.03
value = 20.0
"#;
        let layer_default: FixedLayer = toml::from_str(toml_default).expect("parse default mode");
        assert_eq!(layer_default.mode, FixedLayerMode::Constant);

        let toml_mirror = r#"
axis = 0
side = "high"
face = 1.0
depth = 0.03
value = 100.0
mode = "mirror"
"#;
        let layer_mirror: FixedLayer = toml::from_str(toml_mirror).expect("parse mirror mode");
        assert_eq!(layer_mirror.mode, FixedLayerMode::Mirror);
    }

    #[test]
    fn flux_layer_contains_and_apply_source() {
        let low_flux = FluxLayer {
            axis: 0,
            side: Side::Low,
            face: 0.0,
            depth: 0.1,
            flux: 500.0,
        };
        let xs = [
            [-0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.15, 0.0, 0.0],
        ];
        let mut q = [10.0; 5];
        low_flux.apply_source(&xs, &mut q);
        let expected = [10.0, 5010.0, 5010.0, 5010.0, 10.0];
        for (v, e) in q.iter().zip(expected.iter()) {
            assert!((v - e).abs() < 1e-12, "got {v}, expected {e}");
        }

        let high_flux = FluxLayer {
            axis: 0,
            side: Side::High,
            face: 1.0,
            depth: 0.2,
            flux: -200.0,
        };
        assert!(!high_flux.contains([0.79, 0.0, 0.0]));
        assert!(high_flux.contains([0.80, 0.0, 0.0]));
        assert!(high_flux.contains([1.00, 0.0, 0.0]));
        assert!(!high_flux.contains([1.01, 0.0, 0.0]));
        assert!((high_flux.volumetric_source() - (-1000.0)).abs() < 1e-12);
    }

    #[test]
    fn fixed_layer_mirror_cross_rank_ghost_partners_when_split_on_face() {
        // Simulate a rank that owns ONLY the low-side collar planes (x < 0.008)
        // while all interior mirror partners (x > 0.008) reside in the ghost
        // halo (indices >= nlocal), plus an extra ghost collar point that must
        // never be written by `apply`.
        let face = 0.008;
        let dx = 0.001;
        let locals = [
            [0.0055, 0.0005, 0.0005],
            [0.0065, 0.0005, 0.0005],
            [0.0075, 0.0005, 0.0005],
        ];
        let ghosts = [
            [0.0085, 0.0005, 0.0005], // mirror of 0.0075 -> idx 3
            [0.0095, 0.0005, 0.0005], // mirror of 0.0065 -> idx 4
            [0.0105, 0.0005, 0.0005], // mirror of 0.0055 -> idx 5
            [0.0075, 0.0015, 0.0005], // ghost collar point (must not be written) -> idx 6
        ];
        let nlocal = locals.len();
        let mut xs = Vec::new();
        xs.extend_from_slice(&locals);
        xs.extend_from_slice(&ghosts);

        let layer = FixedLayer::mirror(0, Side::Low, face, 3.0 * dx, 450.0);
        let table = FixedLayerTable::build_with_ghosts(&[layer], &xs, nlocal);

        assert_eq!(table.len(), nlocal);
        assert!(table.has_ghost_mirror(nlocal));
        assert_eq!(table.collar_idx, vec![0, 1, 2]);
        assert_eq!(table.mirror_idx, vec![5, 4, 3]);

        // Linear profile T(x) = 450.0 - 20000.0 * (x - face) on ghost interior points;
        // arbitrary garbage in local collar and ghost collar sentinel.
        let grad = -20_000.0;
        let ghost_collar_sentinel = -777.0;
        let mut t = vec![
            999.0,
            999.0,
            999.0,
            450.0 + grad * (ghosts[0][0] - face),
            450.0 + grad * (ghosts[1][0] - face),
            450.0 + grad * (ghosts[2][0] - face),
            ghost_collar_sentinel,
        ];
        table.apply(&mut t);

        for i in 0..nlocal {
            let expected = 450.0 + grad * (locals[i][0] - face);
            assert!(
                (t[i] - expected).abs() < 1e-12,
                "local collar {i}: got {}, expected {}",
                t[i],
                expected
            );
        }
        assert_eq!(
            t[6], ghost_collar_sentinel,
            "ghost collar entry must never be modified by FixedLayerTable::apply"
        );

        // A rank owning only interior points (no local collar points) has an
        // empty table and has_ghost_mirror == false even when ghost collar
        // points exist in its halo.
        let mut interior_rank_xs = Vec::new();
        interior_rank_xs.extend_from_slice(&ghosts[..3]); // locals on interior rank
        interior_rank_xs.extend_from_slice(&locals); // ghosts from collar rank
        let interior_table =
            FixedLayerTable::build_with_ghosts(&[layer], &interior_rank_xs, 3);
        assert!(interior_table.is_empty());
        assert!(!interior_table.has_ghost_mirror(3));
    }

    #[test]
    fn radial_fixed_layer_contains_and_constant_apply() {
        let inner = RadialFixedLayer::constant(2, [1.0, -0.5, 99.0], Side::Low, 0.5, 0.2, 300.0);
        let xs = [
            [1.0, -0.5, 0.0],   // r = 0.0 < 0.3 -> outside inner collar
            [1.3, -0.5, 2.0],   // r = 0.3 -> inside
            [1.4, -0.5, -1.0],  // r = 0.4 -> inside
            [1.0, 0.0, 0.5],    // r = 0.5 -> on boundary (inside)
            [1.6, -0.5, 0.0],   // r = 0.6 > 0.5 -> physical interior
        ];
        let expected = [false, true, true, true, false];
        for (x, &exp) in xs.iter().zip(expected.iter()) {
            assert_eq!(inner.contains(*x), exp, "point {:?}", x);
        }
        let mut t = [10.0, 20.0, 30.0, 40.0, 50.0];
        inner.apply(&xs, &mut t);
        let expected_t = [10.0, 300.0, 300.0, 300.0, 50.0];
        for (v, e) in t.iter().zip(expected_t.iter()) {
            assert!((v - e).abs() < 1e-12);
        }

        // Also check axis = 0 (transverse plane y-z) and Side::High.
        let outer_x = RadialFixedLayer::constant(0, [0.0, 0.0, 0.0], Side::High, 1.0, 0.25, 500.0);
        assert!(!outer_x.contains([5.0, 0.9, 0.0]));
        assert!(outer_x.contains([5.0, 1.0, 0.0]));
        assert!(outer_x.contains([5.0, 0.0, 1.25]));
        assert!(!outer_x.contains([5.0, 0.0, 1.3]));
    }

    #[test]
    fn radial_fixed_layer_mirror_linear_radial_exactness_polar_and_cartesian() {
        // 1. Concentric polar rings around z-axis: exact equidistant mirror -> w == 1.0.
        let r_core = 1.0;
        let r_outer = 2.0;
        let depth = 0.3;
        let t_in = 400.0;
        let t_out = 300.0;
        let grad = (t_out - t_in) / (r_outer - r_core);

        let radii = [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.75, 1.85, 1.95, 2.05, 2.15, 2.25];
        let mut xs_polar = Vec::new();
        for &r in &radii {
            for k in 0..8 {
                let theta = (k as f64) * std::f64::consts::FRAC_PI_4;
                xs_polar.push([r * theta.cos(), r * theta.sin(), 0.25]);
            }
        }
        let inner = RadialFixedLayer::mirror(2, [0.0, 0.0, 0.0], Side::Low, r_core, depth, t_in);
        let outer = RadialFixedLayer::mirror(2, [0.0, 0.0, 0.0], Side::High, r_outer, depth, t_out);
        let table = FixedLayerTable::build_radial(&[inner, outer], &xs_polar);
        assert_eq!(table.len(), 6 * 8);
        assert!(table.mirror_idx.iter().all(|&m| m != NO_MIRROR));
        for &w in &table.mirror_weight {
            assert!((w - 1.0).abs() < 1e-12, "equidistant polar mirror should have w=1.0, got {w}");
        }

        let mut t: Vec<f64> = xs_polar
            .iter()
            .map(|&x| {
                let r = inner.radius_of(x);
                if r <= r_core || r >= r_outer {
                    999.0
                } else {
                    t_in + grad * (r - r_core)
                }
            })
            .collect();
        table.apply(&mut t);
        for (i, &x) in xs_polar.iter().enumerate() {
            let r = inner.radius_of(x);
            let expected = t_in + grad * (r - r_core);
            assert!(
                (t[i] - expected).abs() < 1e-11,
                "polar point {i} (r={r}): got {}, expected {}",
                t[i],
                expected
            );
        }

        // 2. Non-conforming Cartesian lattice around r = R_core: distance-weighted
        // mirror still reproduces a linear radial profile T(r) = T_in + grad * (r - R_core)
        // exactly, with all weights bounded in (0, 2].
        let dx = 0.05;
        let mut xs_cart = Vec::new();
        for ix in -30..=30 {
            for iy in -30..=30 {
                let x = (ix as f64 + 0.5) * dx;
                let y = (iy as f64 + 0.5) * dx;
                let r = x.hypot(y);
                if (0.7..=1.5).contains(&r) {
                    xs_cart.push([x, y, 0.0]);
                }
            }
        }
        let inner_cart =
            RadialFixedLayer::mirror(2, [0.0, 0.0, 0.0], Side::Low, r_core, 0.2, t_in);
        let cart_table = FixedLayerTable::build_radial(&[inner_cart], &xs_cart);
        assert!(!cart_table.is_empty());
        for &w in &cart_table.mirror_weight {
            assert!(
                w > 0.0 && w <= MAX_RADIAL_MIRROR_WEIGHT + 1e-12,
                "radial mirror weight out of (0, 2]: {w}"
            );
        }
        let mut t_cart: Vec<f64> = xs_cart
            .iter()
            .map(|&x| {
                let r = inner_cart.radius_of(x);
                if r <= r_core {
                    -777.0
                } else {
                    t_in + grad * (r - r_core)
                }
            })
            .collect();
        cart_table.apply(&mut t_cart);
        for (i, &x) in xs_cart.iter().enumerate() {
            if inner_cart.contains(x) {
                let r = inner_cart.radius_of(x);
                let expected = t_in + grad * (r - r_core);
                assert!(
                    (t_cart[i] - expected).abs() < 1e-11,
                    "cartesian collar point {i} (r={r}): got {}, expected {}",
                    t_cart[i],
                    expected
                );
            }
        }
    }

    #[test]
    fn radial_fixed_layer_mirror_boundary_point_clamps_directly() {
        let r_core = 1.0;
        let xs = [
            [0.8, 0.0, 0.0],
            [0.9, 0.0, 0.0],
            [1.0, 0.0, 0.0], // directly on r = R_core
            [1.1, 0.0, 0.0],
            [1.2, 0.0, 0.0],
        ];
        let layer = RadialFixedLayer::mirror(2, [0.0, 0.0, 0.0], Side::Low, r_core, 0.25, 450.0);
        let table = FixedLayerTable::build_radial(&[layer], &xs);
        assert_eq!(table.len(), 3);
        assert_eq!(table.mirror_idx[0], 4);
        assert_eq!(table.mirror_idx[1], 3);
        assert_eq!(table.mirror_idx[2], NO_MIRROR);

        let mut t = [0.0, 0.0, 999.0, 420.0, 390.0];
        table.apply(&mut t);
        assert!((t[0] - (2.0 * 450.0 - 390.0)).abs() < 1e-12);
        assert!((t[1] - (2.0 * 450.0 - 420.0)).abs() < 1e-12);
        assert!((t[2] - 450.0).abs() < 1e-12);
        let t_once = t;
        table.apply(&mut t);
        assert_eq!(t, t_once);
    }

    #[test]
    fn radial_fixed_layer_mirror_cross_rank_ghost_partners() {
        // Rank owns only inner-collar points (r <= R_core = 1.0); all interior
        // mirror partners (r > 1.0) reside in the ghost halo (indices >= nlocal).
        let r_core = 1.0;
        let locals = [
            [0.0, 0.0, 0.0], // on-axis point (r = 0) -> reflects to [2.0, 0.0, 0.0]
            [0.8, 0.0, 0.0], // r = 0.8 -> reflects to [1.2, 0.0, 0.0]
            [0.9, 0.0, 0.0], // r = 0.9 -> reflects to [1.1, 0.0, 0.0]
        ];
        let ghosts = [
            [1.1, 0.0, 0.0], // idx 3
            [1.2, 0.0, 0.0], // idx 4
            [2.0, 0.0, 0.0], // idx 5
            [0.0, 0.9, 0.0], // ghost collar point (must never be modified) -> idx 6
        ];
        let nlocal = locals.len();
        let mut xs = Vec::new();
        xs.extend_from_slice(&locals);
        xs.extend_from_slice(&ghosts);

        let layer = RadialFixedLayer::mirror(2, [0.0, 0.0, 0.0], Side::Low, r_core, 1.0, 500.0);
        let table = FixedLayerTable::build_radial_with_ghosts(&[layer], &xs, nlocal);
        assert_eq!(table.len(), nlocal);
        assert!(table.has_ghost_mirror(nlocal));
        assert_eq!(table.collar_idx, vec![0, 1, 2]);
        assert_eq!(table.mirror_idx, vec![5, 4, 3]);

        let grad = -100.0;
        let sentinel = -999.0;
        let mut t = vec![
            123.0,
            123.0,
            123.0,
            500.0 + grad * (1.1 - r_core),
            500.0 + grad * (1.2 - r_core),
            500.0 + grad * (2.0 - r_core),
            sentinel,
        ];
        table.apply(&mut t);

        for i in 0..nlocal {
            let ri = layer.radius_of(locals[i]);
            let expected = 500.0 + grad * (ri - r_core);
            assert!(
                (t[i] - expected).abs() < 1e-12,
                "local collar {i} (r={ri}): got {}, expected {}",
                t[i],
                expected
            );
        }
        assert_eq!(t[6], sentinel, "ghost collar entry must never be modified");
    }

    #[test]
    fn radial_fixed_layer_serde_defaults_and_mirror() {
        let toml_default = r#"
axis = 2
side = "low"
radius = 0.05
depth = 0.01
value = 350.0
"#;
        let layer_default: RadialFixedLayer =
            toml::from_str(toml_default).expect("parse default radial layer");
        assert_eq!(layer_default.center, [0.0, 0.0, 0.0]);
        assert_eq!(layer_default.mode, FixedLayerMode::Constant);

        let toml_mirror = r#"
axis = 1
center = [0.2, 0.0, -0.3]
side = "high"
radius = 0.12
depth = 0.015
value = 600.0
mode = "mirror"
"#;
        let layer_mirror: RadialFixedLayer =
            toml::from_str(toml_mirror).expect("parse mirror radial layer");
        assert_eq!(layer_mirror.axis, 1);
        assert_eq!(layer_mirror.center, [0.2, 0.0, -0.3]);
        assert_eq!(layer_mirror.side, Side::High);
        assert_eq!(layer_mirror.mode, FixedLayerMode::Mirror);
    }

    #[test]
    fn convective_layer_membership_source_and_serde() {
        let low = ConvectiveLayer::new(1, Side::Low, 0.0, 0.01, 5000.0, 293.0);
        assert!(low.contains([0.0, 0.0, 0.0]));
        assert!(low.contains([0.5, 0.005, 0.2]));
        assert!(low.contains([0.0, 0.01, 0.0]));
        assert!(!low.contains([0.0, -1e-6, 0.0]));
        assert!(!low.contains([0.0, 0.011, 0.0]));

        let high = ConvectiveLayer::new(1, Side::High, 1.0, 0.02, 2000.0, 300.0);
        assert!(high.contains([0.0, 0.98, 0.0]));
        assert!(high.contains([0.0, 1.0, 0.0]));
        assert!(!high.contains([0.0, 0.979, 0.0]));
        assert!(!high.contains([0.0, 1.001, 0.0]));

        assert!((low.volumetric_rate_coeff() - 5.0e5).abs() < 1e-9);
        assert!((low.volumetric_source(693.0) - (-2.0e8)).abs() < 1e-6);
        assert!((low.volumetric_source(193.0) - 5.0e7).abs() < 1e-6);
        assert_eq!(low.volumetric_source(293.0), 0.0);

        let xs = [[0.0, 0.002, 0.0], [0.0, 0.05, 0.0]];
        let ts = [593.0, 593.0];
        let mut q = [10.0, 20.0];
        low.apply_source(&xs, &ts, &mut q);
        assert!((q[0] - (10.0 - 1.5e8)).abs() < 1e-6);
        assert_eq!(q[1], 20.0);

        let toml_str = r#"
axis = 1
side = "low"
face = 0.0
depth = 0.0005
heat_transfer_coeff = 50000.0
ambient_temperature = 293.15
"#;
        let parsed: ConvectiveLayer =
            toml::from_str(toml_str).expect("parse ConvectiveLayer TOML");
        assert_eq!(parsed.axis, 1);
        assert_eq!(parsed.side, Side::Low);
        assert_eq!(parsed.face, 0.0);
        assert_eq!(parsed.depth, 0.0005);
        assert_eq!(parsed.heat_transfer_coeff, 50000.0);
        assert_eq!(parsed.ambient_temperature, 293.15);
        assert_eq!(parsed.cell_size, 0.0);
    }

    #[test]
    fn convective_layer_cell_overlap_weights_are_conservative() {
        // Legacy rule is reproduced when depth is a whole number of planes.
        let dx = 0.1f64;
        let legacy = ConvectiveLayer::new(0, Side::Low, 0.0, dx, 10.0, 300.0);
        let weighted = legacy.with_cell_size(dx);
        for i in 0..6 {
            let x = [(i as f64 + 0.5) * dx, 0.0, 0.0];
            assert_eq!(legacy.weight(x), weighted.weight(x));
        }
        // For any depth, the weights sum to depth / dx (exact sink per face area),
        // on both sides of the domain.
        for &depth in &[0.1f64, 0.1333, 0.2, 0.25, 0.4, 0.437] {
            for side in [Side::Low, Side::High] {
                let face = if side == Side::Low { 0.0 } else { 2.0 };
                let layer = ConvectiveLayer::new(0, side, face, depth, 10.0, 300.0)
                    .with_cell_size(dx);
                let sum: f64 = (0..20)
                    .map(|i| layer.weight([(i as f64 + 0.5) * dx, 0.0, 0.0]))
                    .sum();
                assert!(
                    (sum * dx - depth).abs() < 1e-12,
                    "depth {depth} side {side:?}: sum*dx = {}",
                    sum * dx
                );
            }
        }
        let toml_str = r#"
axis = 1
side = "low"
face = 0.0
depth = 0.0004
heat_transfer_coeff = 50000.0
ambient_temperature = 293.15
cell_size = 0.0003
"#;
        let parsed: ConvectiveLayer =
            toml::from_str(toml_str).expect("parse ConvectiveLayer TOML with cell_size");
        assert_eq!(parsed.cell_size, 0.0003);
        assert_eq!(parsed.weight([0.0, 0.00015, 0.0]), 1.0);
        assert!((parsed.weight([0.0, 0.00045, 0.0]) - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(parsed.weight([0.0, 0.00075, 0.0]), 0.0);
    }
}
