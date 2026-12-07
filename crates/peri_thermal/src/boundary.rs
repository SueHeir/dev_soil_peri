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

/// Precomputed Structure-of-Arrays (SoA) lookup table for allocation-free
/// enforcement of one or more [`FixedLayer`] boundary conditions.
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

    /// Precomputes the flat SoA collar-to-mirror table for `layers` over the
    /// local reference point cloud `xs`.
    ///
    /// Equivalent to [`Self::build_with_ghosts`]`(layers, xs, xs.len())`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() >= u32::MAX as usize`.
    pub fn build(layers: &[FixedLayer], xs: &[[f64; 3]]) -> Self {
        Self::build_with_ghosts(layers, xs, xs.len())
    }

    /// Precomputes the flat SoA collar-to-mirror table for `layers` over a
    /// combined local + ghost reference point cloud `xs`, where `xs[..nlocal]`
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
        for layer in layers {
            if layer.axis >= 3 || layer.depth < 0.0 {
                continue;
            }
            match layer.mode {
                FixedLayerMode::Constant => {
                    for (i, &x) in xs[..nlocal].iter().enumerate() {
                        if layer.contains(x) {
                            table.collar_idx.push(i as u32);
                            table.mirror_idx.push(NO_MIRROR);
                            table.face_value.push(layer.value);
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
                            table.collar_idx.push(i as u32);
                            table.mirror_idx.push(NO_MIRROR);
                            table.face_value.push(layer.value);
                            continue;
                        }

                        let xm = layer.mirror_point(x);
                        let target = xm[axis];
                        let pos = interior.partition_point(|&(c, _)| c < target);

                        let mut best_dist_sq = f64::INFINITY;
                        let mut best_idx = NO_MIRROR;

                        // Scan upward from `pos`.
                        for &(c, j) in &interior[pos..] {
                            let da = c - target;
                            if da * da > best_dist_sq {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            if d2_sq < best_dist_sq || (d2_sq == best_dist_sq && j < best_idx) {
                                best_dist_sq = d2_sq;
                                best_idx = j;
                            }
                        }

                        // Scan downward below `pos`.
                        for &(c, j) in interior[..pos].iter().rev() {
                            let da = target - c;
                            if da * da > best_dist_sq {
                                break;
                            }
                            let xj = xs[j as usize];
                            let d0 = xj[0] - xm[0];
                            let d1 = xj[1] - xm[1];
                            let d2 = xj[2] - xm[2];
                            let d2_sq = d0 * d0 + d1 * d1 + d2 * d2;
                            if d2_sq < best_dist_sq || (d2_sq == best_dist_sq && j < best_idx) {
                                best_dist_sq = d2_sq;
                                best_idx = j;
                            }
                        }

                        table.collar_idx.push(i as u32);
                        table.mirror_idx.push(best_idx);
                        table.face_value.push(layer.value);
                    }
                }
            }
        }
        table
    }

    /// Applies all precomputed boundary-collar updates to `t` in a single
    /// allocation-free SoA pass.
    ///
    /// - When `mirror_idx[k] == NO_MIRROR`: `t[dst] = face_value[k]`
    /// - Otherwise: `t[dst] = 2.0 * face_value[k] - t[src]`
    ///
    /// For non-overlapping collars, reads (`src`) lie strictly inside the
    /// physical interior and writes (`dst`) lie inside the fictitious collar,
    /// so every entry is independent and race-free without atomics.
    pub fn apply(&self, t: &mut [f64]) {
        debug_assert_eq!(self.collar_idx.len(), self.mirror_idx.len());
        debug_assert_eq!(self.collar_idx.len(), self.face_value.len());
        for k in 0..self.collar_idx.len() {
            let dst = self.collar_idx[k] as usize;
            let src = self.mirror_idx[k];
            let val = self.face_value[k];
            t[dst] = if src == NO_MIRROR {
                val
            } else {
                2.0 * val - t[src as usize]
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
        for row in (col + 1)..3 {
            let v = aug[row][col].abs();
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
        let piv = aug[col][col];
        for row in (col + 1)..3 {
            let factor = aug[row][col] / piv;
            aug[row][col] = 0.0;
            for c in (col + 1)..4 {
                aug[row][c] -= factor * aug[col][c];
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
}
