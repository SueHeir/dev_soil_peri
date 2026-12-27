//! Reusable crack-spacing and crack-density topology diagnostic for peridynamics.
//!
//! Scans SoA point columns (`PeriAtom::ref_pos`, `PeriAtom::damage`,
//! `PeriAtom::volume`) along a configurable 1-D scan axis to measure:
//! - damaged point / volume fractions and peak/mean damage,
//! - 3-D bounding box of cracked points,
//! - distinct contiguous crack bands along the scan axis,
//! - linear crack density (`crack_count / scan_length`),
//! - center-to-center crack spacing (mean, min, max), and
//! - crack band width (mean, max).
//!
//! ## GPU-aware design
//!
//! The point scan operates directly over flat SoA slices using a caller-owned
//! [`CrackDiagWorkspace`] of reusable `u32` histogram bins (`bin_total`,
//! `bin_cracked`):
//! - **Zero heap allocations** in repeated calls once the workspace is sized.
//! - **No `HashMap` or per-point adjacency lists.**
//! - **No `f64` atomics required** on a future GPU path: slice classification
//!   depends only on `u32` bin counts (`atomicAdd(u32)`), while scalar totals
//!   and extents are standard parallel reductions.

use soil_peri_atom::PeriAtom;
use soil_core::{Atom, CommResource};

/// Configuration for the 1-D slice-based crack topology diagnostic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrackDiagConfig {
    /// Coordinate axis along which crack spacing and linear crack density are
    /// measured (`0 = x`, `1 = y`, `2 = z`).
    pub scan_axis: usize,
    /// Inclusive lower bound of the scan interval along `scan_axis` \[m\].
    pub scan_min: f64,
    /// Inclusive upper bound of the scan interval along `scan_axis` \[m\].
    pub scan_max: f64,
    /// Number of uniform bins partitioning `[scan_min, scan_max]`.
    pub n_bins: usize,
    /// Per-point damage threshold `damage >= crack_threshold` classifying a
    /// point as cracked.
    pub crack_threshold: f64,
    /// Minimum cracked-point fraction `bin_cracked / bin_total` in a bin
    /// (with `bin_cracked > 0`) for that bin to be marked as part of a crack
    /// band. Set to `0.0` to mark any bin containing at least one cracked
    /// point.
    pub slice_cracked_fraction: f64,
    /// Inclusive lower bounds of an optional 3-D region of interest `[x, y, z]`.
    /// Defaults to `[f64::NEG_INFINITY; 3]`.
    pub roi_min: [f64; 3],
    /// Inclusive upper bounds of an optional 3-D region of interest `[x, y, z]`.
    /// Defaults to `[f64::INFINITY; 3]`.
    pub roi_max: [f64; 3],
}

impl CrackDiagConfig {
    /// Constructs a crack-topology diagnostic configuration along `scan_axis`.
    ///
    /// # Panics
    ///
    /// Panics if `scan_axis >= 3`.
    #[inline]
    pub fn new(
        scan_axis: usize,
        scan_min: f64,
        scan_max: f64,
        n_bins: usize,
        crack_threshold: f64,
    ) -> Self {
        assert!(
            scan_axis < 3,
            "CrackDiagConfig::new: scan_axis must be 0, 1, or 2 (got {scan_axis})"
        );
        Self {
            scan_axis,
            scan_min,
            scan_max,
            n_bins,
            crack_threshold,
            slice_cracked_fraction: 0.0,
            roi_min: [f64::NEG_INFINITY; 3],
            roi_max: [f64::INFINITY; 3],
        }
    }

    /// Constructs a configuration choosing `n_bins` from a target slice width
    /// `bin_width` \[m\] (e.g. lattice spacing `dx`).
    ///
    /// # Panics
    ///
    /// Panics if `scan_axis >= 3`.
    #[inline]
    pub fn from_spacing(
        scan_axis: usize,
        scan_min: f64,
        scan_max: f64,
        bin_width: f64,
        crack_threshold: f64,
    ) -> Self {
        let n_bins = if scan_max > scan_min && bin_width > 0.0 {
            ((scan_max - scan_min) / bin_width).round().max(1.0) as usize
        } else {
            0
        };
        Self::new(scan_axis, scan_min, scan_max, n_bins, crack_threshold)
    }

    /// Sets the minimum cracked-point fraction per slice required to classify
    /// a bin as cracked.
    #[inline]
    pub fn with_slice_cracked_fraction(mut self, fraction: f64) -> Self {
        self.slice_cracked_fraction = fraction.clamp(0.0, 1.0);
        self
    }

    /// Restricts the analysis to points whose reference coordinates lie within
    /// `[roi_min[k], roi_max[k]]` for all `k ∈ {0, 1, 2}`.
    #[inline]
    pub fn with_roi(mut self, roi_min: [f64; 3], roi_max: [f64; 3]) -> Self {
        self.roi_min = roi_min;
        self.roi_max = roi_max;
        self
    }
}

/// Reusable scratch buffers for [`analyze_cracks`] and [`analyze_cracks_soa`].
///
/// Retains heap capacity across calls so repeated per-step diagnostics perform
/// zero heap allocations once sized.
#[derive(Clone, Debug, Default)]
pub struct CrackDiagWorkspace {
    bin_total: Vec<u32>,
    bin_cracked: Vec<u32>,
}

impl CrackDiagWorkspace {
    /// Creates an empty workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a workspace pre-allocated for `n_bins` slices.
    pub fn with_bins(n_bins: usize) -> Self {
        Self {
            bin_total: vec![0u32; n_bins],
            bin_cracked: vec![0u32; n_bins],
        }
    }

    /// Total analyzed points accumulated in each slice during the last scan.
    #[inline]
    pub fn bin_total(&self) -> &[u32] {
        &self.bin_total
    }

    /// Cracked points (`damage >= crack_threshold`) accumulated in each slice
    /// during the last scan.
    #[inline]
    pub fn bin_cracked(&self) -> &[u32] {
        &self.bin_cracked
    }

    #[inline]
    fn prepare(&mut self, n_bins: usize) {
        self.bin_total.resize(n_bins, 0);
        self.bin_cracked.resize(n_bins, 0);
        self.bin_total.fill(0);
        self.bin_cracked.fill(0);
    }
}

/// Summary of crack spacing, linear crack density, band width, and damage
/// volume statistics produced by [`analyze_cracks`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrackMetrics {
    /// Total number of analyzed points inside the scan interval and ROI.
    pub point_count: u64,
    /// Number of analyzed points with `damage >= crack_threshold`.
    pub damaged_point_count: u64,
    /// Fraction of analyzed points that are cracked (`0.0` if `point_count == 0`).
    pub damaged_fraction: f64,
    /// Mean damage across all analyzed points (`0.0` if `point_count == 0`).
    pub mean_damage: f64,
    /// Maximum damage across all analyzed points (`0.0` if `point_count == 0`).
    pub max_damage: f64,
    /// Total cell volume of analyzed points \[m³\].
    pub total_volume: f64,
    /// Total cell volume of cracked points \[m³\].
    pub damaged_volume: f64,
    /// Volume fraction of cracked points (`0.0` if `total_volume <= 0`).
    pub damaged_volume_fraction: f64,
    /// Number of distinct contiguous crack bands detected along `scan_axis`.
    pub crack_count: usize,
    /// Linear crack density `crack_count / (scan_max - scan_min)` [1/m].
    pub crack_density: f64,
    /// Mean center-to-center spacing between adjacent crack bands \[m\]
    /// (`0.0` if `crack_count < 2`).
    pub mean_crack_spacing: f64,
    /// Minimum center-to-center spacing between adjacent crack bands \[m\]
    /// (`0.0` if `crack_count < 2`).
    pub min_crack_spacing: f64,
    /// Maximum center-to-center spacing between adjacent crack bands \[m\]
    /// (`0.0` if `crack_count < 2`).
    pub max_crack_spacing: f64,
    /// Mean width of detected crack bands along `scan_axis` \[m\]
    /// (`0.0` if `crack_count == 0`).
    pub mean_crack_width: f64,
    /// Maximum width of detected crack bands along `scan_axis` \[m\]
    /// (`0.0` if `crack_count == 0`).
    pub max_crack_width: f64,
    /// Lower corner of the cracked-point reference-coordinate bounding box \[m\]
    /// (`[0.0; 3]` if `damaged_point_count == 0`).
    pub crack_extent_min: [f64; 3],
    /// Upper corner of the cracked-point reference-coordinate bounding box \[m\]
    /// (`[0.0; 3]` if `damaged_point_count == 0`).
    pub crack_extent_max: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct LocalScanAccum {
    point_count: u64,
    damaged_point_count: u64,
    sum_damage: f64,
    max_damage: f64,
    total_volume: f64,
    damaged_volume: f64,
    ext_min: [f64; 3],
    ext_max: [f64; 3],
}

impl Default for LocalScanAccum {
    fn default() -> Self {
        Self {
            point_count: 0,
            damaged_point_count: 0,
            sum_damage: 0.0,
            max_damage: 0.0,
            total_volume: 0.0,
            damaged_volume: 0.0,
            ext_min: [f64::MAX; 3],
            ext_max: [-f64::MAX; 3],
        }
    }
}

/// Pass 1: allocation-free SoA scan over `0..nlocal` accumulating scalar totals
/// and `u32` per-slice point counts into `ws`.
fn scan_points_soa(
    ref_pos: &[[f64; 3]],
    damage: &[f64],
    volume: &[f64],
    nlocal: usize,
    cfg: &CrackDiagConfig,
    ws: &mut CrackDiagWorkspace,
) -> LocalScanAccum {
    assert!(
        cfg.scan_axis < 3,
        "analyze_cracks_soa: scan_axis must be 0, 1, or 2 (got {})",
        cfg.scan_axis
    );
    ws.prepare(cfg.n_bins);
    let mut acc = LocalScanAccum::default();
    let span = cfg.scan_max - cfg.scan_min;
    if cfg.n_bins == 0 || span <= 0.0 {
        return acc;
    }

    let n = nlocal
        .min(ref_pos.len())
        .min(damage.len())
        .min(volume.len());
    let inv_bin = cfg.n_bins as f64 / span;
    let last_bin = cfg.n_bins - 1;
    let axis = cfg.scan_axis;

    for i in 0..n {
        let p = ref_pos[i];
        if p[0] < cfg.roi_min[0]
            || p[0] > cfg.roi_max[0]
            || p[1] < cfg.roi_min[1]
            || p[1] > cfg.roi_max[1]
            || p[2] < cfg.roi_min[2]
            || p[2] > cfg.roi_max[2]
        {
            continue;
        }
        let coord = p[axis];
        if coord < cfg.scan_min || coord > cfg.scan_max {
            continue;
        }
        let raw_bin = ((coord - cfg.scan_min) * inv_bin).floor() as isize;
        let bin = raw_bin.clamp(0, last_bin as isize) as usize;

        let d = damage[i];
        let v = volume[i];
        acc.point_count += 1;
        acc.sum_damage += d;
        if d > acc.max_damage {
            acc.max_damage = d;
        }
        acc.total_volume += v;
        ws.bin_total[bin] += 1;

        if d >= cfg.crack_threshold {
            acc.damaged_point_count += 1;
            acc.damaged_volume += v;
            ws.bin_cracked[bin] += 1;
            for (k, &pk) in p.iter().enumerate() {
                if pk < acc.ext_min[k] {
                    acc.ext_min[k] = pk;
                }
                if pk > acc.ext_max[k] {
                    acc.ext_max[k] = pk;
                }
            }
        }
    }

    acc
}

/// Pass 2: allocation-free 1-D scan over `0..n_bins` extracting contiguous
/// crack bands, crack spacing, linear crack density, and band width.
fn finalize_metrics(
    acc: LocalScanAccum,
    cfg: &CrackDiagConfig,
    bin_total: &[u32],
    bin_cracked: &[u32],
) -> CrackMetrics {
    let span = cfg.scan_max - cfg.scan_min;
    if cfg.n_bins == 0 || span <= 0.0 {
        return CrackMetrics::default();
    }

    let bin_width = span / cfg.n_bins as f64;
    let mut crack_count = 0usize;
    let mut prev_center: Option<f64> = None;
    let mut spacing_sum = 0.0f64;
    let mut min_spacing = f64::INFINITY;
    let mut max_spacing = 0.0f64;
    let mut width_sum = 0.0f64;
    let mut max_width = 0.0f64;

    let mut in_run = false;
    let mut run_start = 0usize;
    let mut run_weight_sum = 0.0f64;
    let mut run_pos_sum = 0.0f64;

    let mut close_run = |start: usize, end_inclusive: usize, w_sum: f64, p_sum: f64| {
        let width = (end_inclusive - start + 1) as f64 * bin_width;
        let center = if w_sum > 0.0 {
            p_sum / w_sum
        } else {
            cfg.scan_min + 0.5 * (start + end_inclusive + 1) as f64 * bin_width
        };
        crack_count += 1;
        width_sum += width;
        if width > max_width {
            max_width = width;
        }
        if let Some(prev) = prev_center {
            let spacing = center - prev;
            spacing_sum += spacing;
            if spacing < min_spacing {
                min_spacing = spacing;
            }
            if spacing > max_spacing {
                max_spacing = spacing;
            }
        }
        prev_center = Some(center);
    };

    for b in 0..cfg.n_bins {
        let tot = bin_total[b];
        let crk = bin_cracked[b];
        let is_cracked =
            tot > 0 && crk > 0 && (crk as f64 / tot as f64) >= cfg.slice_cracked_fraction;
        if is_cracked {
            let center_b = cfg.scan_min + (b as f64 + 0.5) * bin_width;
            if !in_run {
                in_run = true;
                run_start = b;
                run_weight_sum = crk as f64;
                run_pos_sum = crk as f64 * center_b;
            } else {
                run_weight_sum += crk as f64;
                run_pos_sum += crk as f64 * center_b;
            }
        } else if in_run {
            close_run(run_start, b - 1, run_weight_sum, run_pos_sum);
            in_run = false;
        }
    }
    if in_run {
        close_run(run_start, cfg.n_bins - 1, run_weight_sum, run_pos_sum);
    }

    let damaged_fraction = if acc.point_count > 0 {
        acc.damaged_point_count as f64 / acc.point_count as f64
    } else {
        0.0
    };
    let mean_damage = if acc.point_count > 0 {
        acc.sum_damage / acc.point_count as f64
    } else {
        0.0
    };
    let damaged_volume_fraction = if acc.total_volume > 0.0 {
        acc.damaged_volume / acc.total_volume
    } else {
        0.0
    };
    let crack_density = crack_count as f64 / span;
    let (mean_crack_spacing, min_crack_spacing, max_crack_spacing) = if crack_count >= 2 {
        (
            spacing_sum / (crack_count - 1) as f64,
            min_spacing,
            max_spacing,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let (mean_crack_width, max_crack_width) = if crack_count > 0 {
        (width_sum / crack_count as f64, max_width)
    } else {
        (0.0, 0.0)
    };
    let (crack_extent_min, crack_extent_max) = if acc.damaged_point_count > 0 {
        (acc.ext_min, acc.ext_max)
    } else {
        ([0.0; 3], [0.0; 3])
    };

    CrackMetrics {
        point_count: acc.point_count,
        damaged_point_count: acc.damaged_point_count,
        damaged_fraction,
        mean_damage,
        max_damage: acc.max_damage,
        total_volume: acc.total_volume,
        damaged_volume: acc.damaged_volume,
        damaged_volume_fraction,
        crack_count,
        crack_density,
        mean_crack_spacing,
        min_crack_spacing,
        max_crack_spacing,
        mean_crack_width,
        max_crack_width,
        crack_extent_min,
        crack_extent_max,
    }
}

/// Computes [`CrackMetrics`] directly from raw SoA point slices (`ref_pos`,
/// `damage`, `volume`) over `0..nlocal`.
///
/// Allocation-free once `ws` has capacity `>= cfg.n_bins`, with no `f64`
/// atomics.
pub fn analyze_cracks_soa(
    ref_pos: &[[f64; 3]],
    damage: &[f64],
    volume: &[f64],
    nlocal: usize,
    cfg: &CrackDiagConfig,
    ws: &mut CrackDiagWorkspace,
) -> CrackMetrics {
    let acc = scan_points_soa(ref_pos, damage, volume, nlocal, cfg, ws);
    finalize_metrics(acc, cfg, &ws.bin_total, &ws.bin_cracked)
}

/// Computes rank-local [`CrackMetrics`] from [`Atom`] and [`PeriAtom`] over
/// local points `0..atoms.nlocal()`.
pub fn analyze_cracks(
    atoms: &Atom,
    pd: &PeriAtom,
    cfg: &CrackDiagConfig,
    ws: &mut CrackDiagWorkspace,
) -> CrackMetrics {
    analyze_cracks_soa(
        &pd.ref_pos,
        &pd.damage,
        &pd.volume,
        atoms.nlocal() as usize,
        cfg,
        ws,
    )
}

/// Computes MPI-reduced [`CrackMetrics`] across all ranks in `comm`.
///
/// Reduces both scalar totals and per-slice `u32` histogram counts across
/// ranks before running the 1-D crack-band topology scan, making the reported
/// crack count, density, spacing, and widths invariant to domain decomposition.
pub fn analyze_cracks_mpi(
    atoms: &Atom,
    pd: &PeriAtom,
    cfg: &CrackDiagConfig,
    ws: &mut CrackDiagWorkspace,
    comm: &CommResource,
) -> CrackMetrics {
    let mut acc = scan_points_soa(
        &pd.ref_pos,
        &pd.damage,
        &pd.volume,
        atoms.nlocal() as usize,
        cfg,
        ws,
    );

    acc.point_count = comm.all_reduce_sum_f64(acc.point_count as f64) as u64;
    acc.damaged_point_count = comm.all_reduce_sum_f64(acc.damaged_point_count as f64) as u64;
    acc.sum_damage = comm.all_reduce_sum_f64(acc.sum_damage);
    acc.max_damage = -comm.all_reduce_min_f64(-acc.max_damage);
    acc.total_volume = comm.all_reduce_sum_f64(acc.total_volume);
    acc.damaged_volume = comm.all_reduce_sum_f64(acc.damaged_volume);
    for k in 0..3 {
        acc.ext_min[k] = comm.all_reduce_min_f64(acc.ext_min[k]);
        acc.ext_max[k] = -comm.all_reduce_min_f64(-acc.ext_max[k]);
    }
    for b in 0..cfg.n_bins {
        ws.bin_total[b] = comm.all_reduce_sum_f64(ws.bin_total[b] as f64) as u32;
        ws.bin_cracked[b] = comm.all_reduce_sum_f64(ws.bin_cracked[b] as f64) as u32;
    }

    finalize_metrics(acc, cfg, &ws.bin_total, &ws.bin_cracked)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a uniform 2-D-in-3-D slab of points: `nx` along x, `ny` along y,
    /// `nz = 1`, cell spacing `dx`.
    fn make_slab(nx: usize, ny: usize, dx: f64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>) {
        let mut pos = Vec::with_capacity(nx * ny);
        let mut dmg = Vec::with_capacity(nx * ny);
        let mut vol = Vec::with_capacity(nx * ny);
        let v = dx * dx * dx;
        for ix in 0..nx {
            for iy in 0..ny {
                pos.push([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.5 * dx]);
                dmg.push(0.0);
                vol.push(v);
            }
        }
        (pos, dmg, vol)
    }

    #[test]
    fn undamaged_field_reports_zero_cracks_and_zero_spacing() {
        let dx = 1.0e-3;
        let (pos, dmg, vol) = make_slab(10, 4, dx);
        let cfg = CrackDiagConfig::from_spacing(0, 0.0, 10.0 * dx, dx, 0.35);
        let mut ws = CrackDiagWorkspace::new();
        let m = analyze_cracks_soa(&pos, &dmg, &vol, pos.len(), &cfg, &mut ws);

        assert_eq!(m.point_count, 40);
        assert_eq!(m.damaged_point_count, 0);
        assert_eq!(m.damaged_fraction, 0.0);
        assert_eq!(m.mean_damage, 0.0);
        assert_eq!(m.max_damage, 0.0);
        assert_eq!(m.crack_count, 0);
        assert_eq!(m.crack_density, 0.0);
        assert_eq!(m.mean_crack_spacing, 0.0);
        assert_eq!(m.min_crack_spacing, 0.0);
        assert_eq!(m.max_crack_spacing, 0.0);
        assert_eq!(m.mean_crack_width, 0.0);
        assert_eq!(m.crack_extent_min, [0.0; 3]);
        assert_eq!(m.crack_extent_max, [0.0; 3]);
    }

    #[test]
    fn periodic_parallel_cracks_recover_exact_count_density_and_spacing() {
        let dx = 1.0e-3;
        let nx = 15;
        let ny = 4;
        let (pos, mut dmg, vol) = make_slab(nx, ny, dx);

        // Three vertical cracks at columns ix = 2, 7, 12 (spacing = 5 * dx = 5 mm).
        for (i, p) in pos.iter().enumerate() {
            let ix = (p[0] / dx).floor() as usize;
            if ix == 2 || ix == 7 || ix == 12 {
                dmg[i] = 0.6;
            }
        }

        let cfg = CrackDiagConfig::from_spacing(0, 0.0, nx as f64 * dx, dx, 0.35)
            .with_slice_cracked_fraction(0.5);
        let mut ws = CrackDiagWorkspace::with_bins(cfg.n_bins);
        let m = analyze_cracks_soa(&pos, &dmg, &vol, pos.len(), &cfg, &mut ws);

        assert_eq!(m.point_count, (nx * ny) as u64);
        assert_eq!(m.damaged_point_count, (3 * ny) as u64);
        assert!((m.damaged_fraction - 3.0 / 15.0).abs() < 1e-14);
        assert!((m.damaged_volume_fraction - 3.0 / 15.0).abs() < 1e-14);
        assert!((m.max_damage - 0.6).abs() < 1e-15);
        assert_eq!(m.crack_count, 3);
        assert!((m.crack_density - 3.0 / (nx as f64 * dx)).abs() < 1e-12);
        assert!((m.mean_crack_spacing - 5.0 * dx).abs() < 1e-15);
        assert!((m.min_crack_spacing - 5.0 * dx).abs() < 1e-15);
        assert!((m.max_crack_spacing - 5.0 * dx).abs() < 1e-15);
        assert!((m.mean_crack_width - dx).abs() < 1e-15);
        assert!((m.max_crack_width - dx).abs() < 1e-15);
        assert!((m.crack_extent_min[0] - 2.5 * dx).abs() < 1e-15);
        assert!((m.crack_extent_max[0] - 12.5 * dx).abs() < 1e-15);
    }

    #[test]
    fn nonuniform_spacing_multibin_width_and_slice_fraction_filter() {
        let dx = 1.0e-3;
        let nx = 14;
        let ny = 4;
        let (pos, mut dmg, vol) = make_slab(nx, ny, dx);

        // Crack 1: 2-bin wide at ix = 1, 2 (center = 2.0 * dx, width = 2 * dx).
        // Isolated single-point noise at ix = 4, iy = 0 (fraction = 1/4 = 0.25 < 0.5 -> ignored).
        // Crack 2: 1-bin wide at ix = 5 (center = 5.5 * dx, spacing1 = 3.5 * dx).
        // Crack 3: 1-bin wide at ix = 11 (center = 11.5 * dx, spacing2 = 6.0 * dx).
        for (i, p) in pos.iter().enumerate() {
            let ix = (p[0] / dx).floor() as usize;
            let iy = (p[1] / dx).floor() as usize;
            if ix == 1 || ix == 2 || ix == 5 || ix == 11 {
                dmg[i] = 0.5;
            } else if ix == 4 && iy == 0 {
                dmg[i] = 0.8;
            }
        }

        let cfg = CrackDiagConfig::from_spacing(0, 0.0, nx as f64 * dx, dx, 0.35)
            .with_slice_cracked_fraction(0.5);
        let mut ws = CrackDiagWorkspace::new();
        let m = analyze_cracks_soa(&pos, &dmg, &vol, pos.len(), &cfg, &mut ws);

        assert_eq!(m.crack_count, 3);
        assert!((m.min_crack_spacing - 3.5 * dx).abs() < 1e-15);
        assert!((m.max_crack_spacing - 6.0 * dx).abs() < 1e-15);
        assert!((m.mean_crack_spacing - 4.75 * dx).abs() < 1e-15);
        assert!((m.max_crack_width - 2.0 * dx).abs() < 1e-15);
        assert!((m.mean_crack_width - (4.0 / 3.0) * dx).abs() < 1e-15);
    }

    #[test]
    fn roi_filtering_and_workspace_reuse_without_reallocation() {
        let dx = 1.0e-3;
        let (pos, mut dmg, vol) = make_slab(10, 6, dx);
        // Crack at ix = 2 in lower half (iy < 3), crack at ix = 7 in upper half (iy >= 3).
        for (i, p) in pos.iter().enumerate() {
            let ix = (p[0] / dx).floor() as usize;
            let iy = (p[1] / dx).floor() as usize;
            if (ix == 2 && iy < 3) || (ix == 7 && iy >= 3) {
                dmg[i] = 0.7;
            }
        }

        let cfg = CrackDiagConfig::from_spacing(0, 0.0, 10.0 * dx, dx, 0.35)
            .with_roi([0.0, 3.0 * dx, 0.0], [10.0 * dx, 6.0 * dx, dx]);
        let mut ws = CrackDiagWorkspace::with_bins(cfg.n_bins);
        let ptr_tot = ws.bin_total().as_ptr();
        let ptr_crk = ws.bin_cracked().as_ptr();

        let m1 = analyze_cracks_soa(&pos, &dmg, &vol, pos.len(), &cfg, &mut ws);
        let m2 = analyze_cracks_soa(&pos, &dmg, &vol, pos.len(), &cfg, &mut ws);

        // Only the upper-half crack at ix = 7 is visible in the ROI.
        assert_eq!(m1.point_count, 30);
        assert_eq!(m1.crack_count, 1);
        assert_eq!(m1, m2);
        // Backing buffers were not reallocated.
        assert_eq!(ws.bin_total().as_ptr(), ptr_tot);
        assert_eq!(ws.bin_cracked().as_ptr(), ptr_crk);
    }

    #[test]
    fn analyze_cracks_wrapper_ignores_ghost_rows() {
        let dx = 1.0e-3;
        let mut atoms = Atom::new();
        let mut pd = PeriAtom::new();
        // 3 local points + 1 ghost point with high damage that must be ignored.
        let coords = [
            [0.5 * dx, 0.5 * dx, 0.5 * dx],
            [1.5 * dx, 0.5 * dx, 0.5 * dx],
            [2.5 * dx, 0.5 * dx, 0.5 * dx],
            [3.5 * dx, 0.5 * dx, 0.5 * dx],
        ];
        let damages = [0.0, 0.8, 0.0, 1.0];
        for i in 0..4 {
            // SAFETY: standalone unit-test fixture; layout installed below.
            unsafe { atoms.push_test_atom((i + 1) as u32, coords[i], 1.0, 1.0) };
            atoms.origin_index[i] = -1;
            atoms.is_ghost[i] = i == 3;
            pd.ref_pos.push(coords[i]);
            pd.displacement.push([f64::NAN; 3]);
            pd.damage.push(damages[i]);
            pd.volume.push(dx * dx * dx);
            pd.n0.push(1.0);
        }
        // SAFETY: nlocal = 3, nghost = 1, total = 4.
        unsafe { atoms.set_layout_unchecked(3, 1, 4) };

        let cfg = CrackDiagConfig::from_spacing(0, 0.0, 4.0 * dx, dx, 0.35);
        let mut ws = CrackDiagWorkspace::with_bins(cfg.n_bins);
        let m = analyze_cracks(&atoms, &pd, &cfg, &mut ws);
        assert_eq!(m.point_count, 3);
        assert_eq!(m.damaged_point_count, 1);
        assert_eq!(m.crack_count, 1);
        assert!((m.max_damage - 0.8).abs() < 1e-15);
    }
}
