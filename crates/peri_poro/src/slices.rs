//! Periodic slice/collar indexing and single-process ghost-synchronization
//! helpers for 1-D columns ([`ColumnSlices`]) and 2-D plane-strain slabs
//! ([`SlabSlices`]).
//!
//! All hot-path data structures use flat Structure-of-Arrays (SoA) / CSR
//! storage (`offsets` + `atom_indices` for slices, parallel index/offset
//! columns for [`PeriodicGhostMap`]) so inner loops are allocation-free and
//! straightforward to map onto future GPU device buffers.

#![allow(clippy::unnecessary_cast)]

use std::collections::BTreeMap;

use peri_atom::PeriAtom;
use peri_state::PeriStateAtom;
use soil_core::{Atom, Domain, Real};

use crate::plugin::PeriPoroAtom;

// ── Periodic ghost-to-local map (SoA) ─────────────────────────────────────────

/// Single-process periodic ghost-to-local mapping stored in SoA columns.
///
/// Each entry `k` maps ghost row `ghost_idx[k]` back to its owning local
/// particle `local_idx[k]` together with its initial periodic box shift
/// `(offset_x[k], offset_y[k], offset_z[k])`.
#[derive(Clone, Debug, Default)]
pub struct PeriodicGhostMap {
    /// Ghost atom row indices (`nlocal..ntotal`).
    pub ghost_idx: Vec<usize>,
    /// Owning local atom row indices (`0..nlocal`).
    pub local_idx: Vec<usize>,
    /// Periodic x-shift `pos[g][0] - pos[l][0]` at reference configuration.
    pub offset_x: Vec<f64>,
    /// Periodic y-shift `pos[g][1] - pos[l][1]` at reference configuration.
    pub offset_y: Vec<f64>,
    /// Periodic z-shift `pos[g][2] - pos[l][2]` at reference configuration.
    pub offset_z: Vec<f64>,
}

impl PeriodicGhostMap {
    /// Creates an empty ghost map (for non-periodic domains).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a periodic ghost map by matching ghost tags (`nlocal..ntotal`) to
    /// local atom tags (`0..nlocal`).
    pub fn from_atoms(atoms: &Atom) -> Self {
        let nlocal = atoms.nlocal() as usize;
        let ntotal = atoms.len();
        let cap = ntotal.saturating_sub(nlocal);
        if cap == 0 {
            return Self::empty();
        }

        let max_tag = atoms.tag.iter().copied().max().unwrap_or(0) as usize;
        let mut local_by_tag = vec![usize::MAX; max_tag + 1];
        for i in 0..nlocal {
            local_by_tag[atoms.tag[i] as usize] = i;
        }

        let mut ghost_idx = Vec::with_capacity(cap);
        let mut local_idx = Vec::with_capacity(cap);
        let mut offset_x = Vec::with_capacity(cap);
        let mut offset_y = Vec::with_capacity(cap);
        let mut offset_z = Vec::with_capacity(cap);

        for g in nlocal..ntotal {
            let l = local_by_tag[atoms.tag[g] as usize];
            if l != usize::MAX {
                ghost_idx.push(g);
                local_idx.push(l);
                offset_x.push(f64::from(atoms.pos[g][0]) - f64::from(atoms.pos[l][0]));
                offset_y.push(f64::from(atoms.pos[g][1]) - f64::from(atoms.pos[l][1]));
                offset_z.push(f64::from(atoms.pos[g][2]) - f64::from(atoms.pos[l][2]));
            }
        }

        Self {
            ghost_idx,
            local_idx,
            offset_x,
            offset_y,
            offset_z,
        }
    }

    /// Number of mapped periodic ghost rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.ghost_idx.len()
    }

    /// Returns `true` if there are no mapped ghost rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ghost_idx.is_empty()
    }

    /// Synchronizes periodic ghost positions from local positions using the
    /// unscaled periodic shifts (allocation-free).
    #[inline]
    pub fn sync_positions(&self, atoms: &mut Atom) {
        let n = self.ghost_idx.len();
        for k in 0..n {
            let g = self.ghost_idx[k];
            let l = self.local_idx[k];
            atoms.pos[g][0] = (f64::from(atoms.pos[l][0]) + self.offset_x[k]) as Real;
            atoms.pos[g][1] = (f64::from(atoms.pos[l][1]) + self.offset_y[k]) as Real;
            atoms.pos[g][2] = (f64::from(atoms.pos[l][2]) + self.offset_z[k]) as Real;
        }
    }

    /// Synchronizes periodic ghost positions from local positions with the
    /// periodic shift along `axis` scaled by `scale` (e.g. `1.0 + eps_zz` for
    /// uniform axial strain along `z`; allocation-free).
    #[inline]
    pub fn sync_positions_scaled_axis(&self, axis: usize, scale: f64, atoms: &mut Atom) {
        let sx = if axis == 0 { scale } else { 1.0 };
        let sy = if axis == 1 { scale } else { 1.0 };
        let sz = if axis == 2 { scale } else { 1.0 };
        let n = self.ghost_idx.len();
        for k in 0..n {
            let g = self.ghost_idx[k];
            let l = self.local_idx[k];
            atoms.pos[g][0] = (f64::from(atoms.pos[l][0]) + self.offset_x[k] * sx) as Real;
            atoms.pos[g][1] = (f64::from(atoms.pos[l][1]) + self.offset_y[k] * sy) as Real;
            atoms.pos[g][2] = (f64::from(atoms.pos[l][2]) + self.offset_z[k] * sz) as Real;
        }
    }

    /// Synchronizes periodic ghost dilatation `theta` from local rows
    /// (allocation-free).
    #[inline]
    pub fn sync_theta(&self, st: &mut PeriStateAtom) {
        let n = self.ghost_idx.len();
        for k in 0..n {
            st.theta[self.ghost_idx[k]] = st.theta[self.local_idx[k]];
        }
    }

    /// Synchronizes periodic ghost `pore_pressure` and `mobility` from local
    /// rows (allocation-free).
    #[inline]
    pub fn sync_poro(&self, poro: &mut PeriPoroAtom) {
        let n = self.ghost_idx.len();
        for k in 0..n {
            let g = self.ghost_idx[k];
            let l = self.local_idx[k];
            poro.pore_pressure[g] = poro.pore_pressure[l];
            poro.mobility[g] = poro.mobility[l];
        }
    }
}

/// Synchronizes periodic ghost positions from local positions via `ghosts`.
#[inline]
pub fn sync_ghost_positions(ghosts: &PeriodicGhostMap, atoms: &mut Atom) {
    ghosts.sync_positions(atoms);
}

/// Synchronizes periodic ghost positions with a scaled periodic shift along
/// `axis`.
#[inline]
pub fn sync_ghost_positions_scaled_axis(
    ghosts: &PeriodicGhostMap,
    axis: usize,
    scale: f64,
    atoms: &mut Atom,
) {
    ghosts.sync_positions_scaled_axis(axis, scale, atoms);
}

/// Synchronizes periodic ghost dilatation `theta` from local rows.
#[inline]
pub fn sync_ghost_theta(ghosts: &PeriodicGhostMap, st: &mut PeriStateAtom) {
    ghosts.sync_theta(st);
}

/// Synchronizes periodic ghost `pore_pressure` and `mobility` from local rows.
#[inline]
pub fn sync_ghost_poro(ghosts: &PeriodicGhostMap, poro: &mut PeriPoroAtom) {
    ghosts.sync_poro(poro);
}

// ── Flat CSR slice index (SoA) ────────────────────────────────────────────────

/// Flat CSR storage of local material points grouped into planar slices along
/// one coordinate axis.
///
/// Slice `s` consists of the contiguous slice
/// `&atom_indices[offsets[s]..offsets[s + 1]]` with reference coordinate
/// `coords[s]` and representative atom `representatives[s]`.
#[derive(Clone, Debug, Default)]
pub struct SliceTable {
    /// Reference coordinate of each slice along the grouping axis.
    pub coords: Vec<f64>,
    /// CSR offsets into [`Self::atom_indices`] (length `n_slices + 1`).
    pub offsets: Vec<usize>,
    /// Flat array of local atom indices grouped by slice.
    pub atom_indices: Vec<usize>,
    /// Representative local atom index for each slice (first atom for periodic
    /// slices, or centerline atom closest to the transverse midpoint for
    /// non-periodic columns).
    pub representatives: Vec<usize>,
}

impl SliceTable {
    /// Groups `0..nlocal` into slices sorted by ascending `pd.ref_pos[i][axis]`,
    /// merging points within `tol`. The representative of each slice is its
    /// first atom.
    pub fn from_sorted_axis(nlocal: usize, pd: &PeriAtom, axis: usize, tol: f64) -> Self {
        assert!(axis < 3, "axis must be 0, 1, or 2");
        let mut pts: Vec<(f64, usize)> = (0..nlocal).map(|i| (pd.ref_pos[i][axis], i)).collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut coords: Vec<f64> = Vec::new();
        let mut offsets: Vec<usize> = Vec::new();
        let mut atom_indices: Vec<usize> = Vec::with_capacity(nlocal);
        let mut representatives: Vec<usize> = Vec::new();

        for (c, idx) in pts {
            if let Some(&last_c) = coords.last() {
                if (c - last_c).abs() < tol {
                    atom_indices.push(idx);
                    continue;
                }
            }
            coords.push(c);
            offsets.push(atom_indices.len());
            representatives.push(idx);
            atom_indices.push(idx);
        }
        offsets.push(atom_indices.len());

        Self {
            coords,
            offsets,
            atom_indices,
            representatives,
        }
    }

    /// Groups `0..nlocal` into planes indexed by `(pd.ref_pos[i][axis] / dx).round()`,
    /// selecting for each plane the representative atom closest to the
    /// transverse bounding-box midpoint.
    pub fn from_rounded_axis_centerline(
        nlocal: usize,
        pd: &PeriAtom,
        axis: usize,
        dx: f64,
    ) -> Self {
        assert!(axis < 3, "axis must be 0, 1, or 2");
        let t0 = (axis + 1) % 3;
        let t1 = (axis + 2) % 3;

        let mut t0_min = f64::INFINITY;
        let mut t0_max = f64::NEG_INFINITY;
        let mut t1_min = f64::INFINITY;
        let mut t1_max = f64::NEG_INFINITY;
        for i in 0..nlocal {
            t0_min = t0_min.min(pd.ref_pos[i][t0]);
            t0_max = t0_max.max(pd.ref_pos[i][t0]);
            t1_min = t1_min.min(pd.ref_pos[i][t1]);
            t1_max = t1_max.max(pd.ref_pos[i][t1]);
        }
        let c0 = 0.5 * (t0_min + t0_max);
        let c1 = 0.5 * (t1_min + t1_max);

        let mut by_idx: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for i in 0..nlocal {
            let key = (pd.ref_pos[i][axis] / dx).round() as i64;
            by_idx.entry(key).or_default().push(i);
        }

        let n_slices = by_idx.len();
        let mut coords = Vec::with_capacity(n_slices);
        let mut offsets = Vec::with_capacity(n_slices + 1);
        let mut atom_indices = Vec::with_capacity(nlocal);
        let mut representatives = Vec::with_capacity(n_slices);

        for (_k, plane_atoms) in by_idx {
            let coord = pd.ref_pos[plane_atoms[0]][axis];
            let center = *plane_atoms
                .iter()
                .min_by(|&&a, &&b| {
                    let da = (pd.ref_pos[a][t0] - c0).powi(2) + (pd.ref_pos[a][t1] - c1).powi(2);
                    let db = (pd.ref_pos[b][t0] - c0).powi(2) + (pd.ref_pos[b][t1] - c1).powi(2);
                    da.total_cmp(&db)
                })
                .expect("plane cannot be empty");
            coords.push(coord);
            offsets.push(atom_indices.len());
            representatives.push(center);
            atom_indices.extend_from_slice(&plane_atoms);
        }
        offsets.push(atom_indices.len());

        Self {
            coords,
            offsets,
            atom_indices,
            representatives,
        }
    }

    /// Number of planar slices.
    #[inline]
    pub fn n_slices(&self) -> usize {
        self.coords.len()
    }

    /// Contiguous slice of local atom indices belonging to slice `s_idx`.
    #[inline]
    pub fn slice_atoms(&self, s_idx: usize) -> &[usize] {
        &self.atom_indices[self.offsets[s_idx]..self.offsets[s_idx + 1]]
    }

    /// Representative local atom index for slice `s_idx`.
    #[inline]
    pub fn representative(&self, s_idx: usize) -> usize {
        self.representatives[s_idx]
    }

    /// Arithmetic mean of a scalar per-atom `field` over slice `s_idx`.
    #[inline]
    pub fn slice_mean(&self, s_idx: usize, field: &[f64]) -> f64 {
        let indices = self.slice_atoms(s_idx);
        let mut sum = 0.0;
        for &i in indices {
            sum += field[i];
        }
        sum / (indices.len() as f64)
    }

    /// Writes `value` into `field[i]` for every atom `i` in slice `s_idx`.
    #[inline]
    pub fn fill_slice(&self, s_idx: usize, field: &mut [f64], value: f64) {
        for &i in self.slice_atoms(s_idx) {
            field[i] = value;
        }
    }
}

// ── 1-D ColumnSlices ──────────────────────────────────────────────────────────

/// Planar slice/collar indexing for a 1-D poroelastic column spanning
/// `[0, height]` along `axis` with optional top (`coord < 0`) and base
/// (`coord > height`) collars and single-process periodic ghost mapping.
#[derive(Clone, Debug, Default)]
pub struct ColumnSlices {
    /// Coordinate axis along the column (`0 = x`, `1 = y`, `2 = z`).
    pub axis: usize,
    /// Flat CSR slice table.
    pub table: SliceTable,
    /// Slice indices in the top collar (`coord < 0`).
    pub top_collar: Vec<usize>,
    /// Slice indices in the physical column interior (`0 <= coord <= height`).
    pub interior: Vec<usize>,
    /// `(base_collar_slice, interior_mirror_slice)` pairs for even reflection
    /// across `coord = height`.
    pub base_mirrors: Vec<(usize, usize)>,
    /// Slice index of the top physical surface (`coord ≈ 0`).
    pub top_surface_slice: usize,
    /// Slice index of the base physical surface (`coord ≈ height`).
    pub base_surface_slice: usize,
    /// Single-process periodic ghost-to-local map.
    pub ghosts: PeriodicGhostMap,
    /// Total transverse cross-sectional area [m^2].
    pub area: f64,
}

impl ColumnSlices {
    /// Builds [`ColumnSlices`] for a periodic-lateral 1-D column spanning
    /// `[0, height]` along `axis` (with top collar `coord < 0` and base collar
    /// `coord > height`).
    pub fn from_periodic_column(
        atoms: &Atom,
        pd: &PeriAtom,
        domain: &Domain,
        axis: usize,
        height: f64,
        dx: f64,
    ) -> Self {
        let nlocal = atoms.nlocal() as usize;
        let table = SliceTable::from_sorted_axis(nlocal, pd, axis, 0.25 * dx);

        let mut top_collar = Vec::new();
        let mut interior = Vec::new();
        let mut base_raw = Vec::new();
        let eps = 1.0e-9 * dx;

        for (s_idx, &c) in table.coords.iter().enumerate() {
            if c < -eps {
                top_collar.push(s_idx);
            } else if c <= height + eps {
                interior.push(s_idx);
            } else {
                base_raw.push(s_idx);
            }
        }

        let top_surface_slice = *interior.first().expect("interior slices must exist");
        let base_surface_slice = *interior.last().expect("interior slices must exist");

        let mut base_mirrors = Vec::with_capacity(base_raw.len());
        for s_idx in base_raw {
            let c_target = 2.0 * height - table.coords[s_idx];
            let mut best_mirror = base_surface_slice;
            let mut best_dist = f64::INFINITY;
            for &m_idx in &interior {
                let d = (table.coords[m_idx] - c_target).abs();
                if d < best_dist {
                    best_dist = d;
                    best_mirror = m_idx;
                }
            }
            base_mirrors.push((s_idx, best_mirror));
        }

        let ghosts = PeriodicGhostMap::from_atoms(atoms);
        let t0 = (axis + 1) % 3;
        let t1 = (axis + 2) % 3;
        let area = domain.size[t0] * domain.size[t1];

        Self {
            axis,
            table,
            top_collar,
            interior,
            base_mirrors,
            top_surface_slice,
            base_surface_slice,
            ghosts,
            area,
        }
    }

    /// Builds [`ColumnSlices`] for a non-periodic lateral-collar 1-D oedometer
    /// column along `axis`, identifying each plane's centerline representative
    /// atom and exact top (`coord ≈ 0`) and base (`coord ≈ height`) planes.
    pub fn from_centerline_column(
        nlocal: usize,
        pd: &PeriAtom,
        axis: usize,
        height: f64,
        dx: f64,
    ) -> Self {
        let table = SliceTable::from_rounded_axis_centerline(nlocal, pd, axis, dx);

        let top_surface_slice = table
            .coords
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(idx, _)| idx)
            .expect("column slices must exist");
        let base_surface_slice = table
            .coords
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - height).abs().total_cmp(&(*b - height).abs()))
            .map(|(idx, _)| idx)
            .expect("column slices must exist");

        let top_collar: Vec<usize> = (0..top_surface_slice).collect();
        let interior: Vec<usize> = (top_surface_slice..=base_surface_slice).collect();
        let n_slices = table.n_slices();
        let mut base_mirrors = Vec::with_capacity(n_slices.saturating_sub(base_surface_slice + 1));
        for k in 1..(n_slices - base_surface_slice) {
            base_mirrors.push((base_surface_slice + k, base_surface_slice.saturating_sub(k)));
        }

        Self {
            axis,
            table,
            top_collar,
            interior,
            base_mirrors,
            top_surface_slice,
            base_surface_slice,
            ghosts: PeriodicGhostMap::empty(),
            area: dx * dx,
        }
    }

    /// Number of planar slices.
    #[inline]
    pub fn n_slices(&self) -> usize {
        self.table.n_slices()
    }

    /// Reference coordinate array along [`Self::axis`].
    #[inline]
    pub fn coords(&self) -> &[f64] {
        &self.table.coords
    }

    /// Local atom indices belonging to slice `s_idx`.
    #[inline]
    pub fn slice_atoms(&self, s_idx: usize) -> &[usize] {
        self.table.slice_atoms(s_idx)
    }

    /// Representative local atom index for slice `s_idx`.
    #[inline]
    pub fn representative(&self, s_idx: usize) -> usize {
        self.table.representative(s_idx)
    }

    /// Average dilatation of slice `s_idx`.
    #[inline]
    pub fn slice_theta(&self, s_idx: usize, st: &PeriStateAtom) -> f64 {
        self.table.slice_mean(s_idx, &st.theta)
    }

    /// Average pore pressure of slice `s_idx`.
    #[inline]
    pub fn slice_pressure(&self, s_idx: usize, poro: &PeriPoroAtom) -> f64 {
        self.table.slice_mean(s_idx, &poro.pore_pressure)
    }

    /// Applies single-drained hydraulic BCs to `PeriPoroAtom`:
    /// - `p = 0`, `fixed_pressure = 1` in `top_collar`,
    /// - even reflection `p(H + s) = p(H - s)`, `fixed_pressure = 1` in `base_mirrors`,
    /// - periodic ghost synchronization via [`PeriodicGhostMap::sync_poro`].
    pub fn apply_single_drained_hydraulic_bcs(&self, poro: &mut PeriPoroAtom) {
        for &s_idx in &self.top_collar {
            for &i in self.slice_atoms(s_idx) {
                poro.pore_pressure[i] = 0.0;
                poro.fixed_pressure[i] = 1.0;
            }
        }
        for &(base_s, mirror_s) in &self.base_mirrors {
            let p_mirror = poro.pore_pressure[self.representative(mirror_s)];
            for &i in self.slice_atoms(base_s) {
                poro.pore_pressure[i] = p_mirror;
                poro.fixed_pressure[i] = 1.0;
            }
        }
        self.ghosts.sync_poro(poro);
    }

    /// Synchronizes periodic ghost positions from local positions.
    #[inline]
    pub fn sync_ghost_positions(&self, atoms: &mut Atom) {
        self.ghosts.sync_positions(atoms);
    }

    /// Synchronizes periodic ghost dilatation `theta` from local rows.
    #[inline]
    pub fn sync_ghost_theta(&self, st: &mut PeriStateAtom) {
        self.ghosts.sync_theta(st);
    }

    /// Synchronizes periodic ghost pore pressure and mobility from local rows.
    #[inline]
    pub fn sync_ghost_poro(&self, poro: &mut PeriPoroAtom) {
        self.ghosts.sync_poro(poro);
    }
}

// ── 2-D Plane-Strain SlabSlices ───────────────────────────────────────────────

/// Planar slice/collar indexing for a 2-D plane-strain periodic poroelastic
/// slab spanning `x in [-half_width, half_width]` with drained lateral collars
/// `|x| > half_width`, periodic `y`, and periodic `z` (initial box length `lz0`).
#[derive(Clone, Debug, Default)]
pub struct SlabSlices {
    /// Flat CSR slice table grouped along `x` (`axis = 0`).
    pub table: SliceTable,
    /// Slice indices inside the physical specimen `|x| <= half_width`.
    pub interior: Vec<usize>,
    /// Slice indices in the left and right drained collars `|x| > half_width`.
    pub drained_collars: Vec<usize>,
    /// Single-process periodic ghost-to-local map.
    pub ghosts: PeriodicGhostMap,
    /// Initial periodic z-box length `L_z0` [m].
    pub lz0: f64,
}

impl SlabSlices {
    /// Builds [`SlabSlices`] for a periodic slab spanning
    /// `x in [-half_width, half_width]` with drained collars `|x| > half_width`.
    pub fn from_periodic_slab(
        atoms: &Atom,
        pd: &PeriAtom,
        domain: &Domain,
        half_width: f64,
        dx: f64,
    ) -> Self {
        let nlocal = atoms.nlocal() as usize;
        let table = SliceTable::from_sorted_axis(nlocal, pd, 0, 0.25 * dx);

        let mut interior = Vec::new();
        let mut drained_collars = Vec::new();
        let eps = 1.0e-9 * dx;
        for (s_idx, &x) in table.coords.iter().enumerate() {
            if x.abs() <= half_width + eps {
                interior.push(s_idx);
            } else {
                drained_collars.push(s_idx);
            }
        }

        let ghosts = PeriodicGhostMap::from_atoms(atoms);
        Self {
            table,
            interior,
            drained_collars,
            ghosts,
            lz0: domain.size[2],
        }
    }

    /// Number of planar slices.
    #[inline]
    pub fn n_slices(&self) -> usize {
        self.table.n_slices()
    }

    /// Reference x-coordinate array of each slice.
    #[inline]
    pub fn x_coords(&self) -> &[f64] {
        &self.table.coords
    }

    /// Local atom indices belonging to slice `s_idx`.
    #[inline]
    pub fn slice_atoms(&self, s_idx: usize) -> &[usize] {
        self.table.slice_atoms(s_idx)
    }

    /// Representative local atom index for slice `s_idx`.
    #[inline]
    pub fn representative(&self, s_idx: usize) -> usize {
        self.table.representative(s_idx)
    }

    /// Returns the interior slice index closest to `x = 0`.
    pub fn center_slice(&self) -> usize {
        *self
            .interior
            .iter()
            .min_by(|&&a, &&b| {
                self.table.coords[a]
                    .abs()
                    .total_cmp(&self.table.coords[b].abs())
            })
            .expect("slab interior slices must exist")
    }

    /// Applies `p = 0`, `fixed_pressure = 1` in all drained collars and
    /// synchronizes periodic ghosts.
    pub fn apply_drained_collars(&self, poro: &mut PeriPoroAtom) {
        for &s_idx in &self.drained_collars {
            for &i in self.slice_atoms(s_idx) {
                poro.pore_pressure[i] = 0.0;
                poro.fixed_pressure[i] = 1.0;
            }
        }
        self.ghosts.sync_poro(poro);
    }

    /// Synchronizes periodic ghost positions with vertical strain `eps_zz`
    /// scaling the `z` periodic shift by `1.0 + eps_zz`.
    #[inline]
    pub fn sync_ghost_positions(&self, eps_zz: f64, atoms: &mut Atom) {
        self.ghosts
            .sync_positions_scaled_axis(2, 1.0 + eps_zz, atoms);
    }

    /// Synchronizes periodic ghost dilatation `theta` from local rows.
    #[inline]
    pub fn sync_ghost_theta(&self, st: &mut PeriStateAtom) {
        self.ghosts.sync_theta(st);
    }

    /// Synchronizes periodic ghost pore pressure and mobility from local rows.
    #[inline]
    pub fn sync_ghost_poro(&self, poro: &mut PeriPoroAtom) {
        self.ghosts.sync_poro(poro);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_centerline_pd(nz: usize, n_lat: usize, dx: f64, z_offset: f64) -> PeriAtom {
        let mut pd = PeriAtom::new();
        for iz in 0..nz {
            for ix in 0..n_lat {
                for iy in 0..n_lat {
                    pd.ref_pos
                        .push([ix as f64 * dx, iy as f64 * dx, (iz as f64) * dx + z_offset]);
                    pd.volume.push(dx * dx * dx);
                    pd.n0.push(0.0);
                    pd.damage.push(0.0);
                }
            }
        }
        pd
    }

    #[test]
    fn slice_table_csr_groups_sorted_and_computes_mean_and_fill() {
        let dx = 0.5;
        let pd = make_centerline_pd(4, 2, dx, 0.0);
        let nlocal = pd.ref_pos.len();
        let table = SliceTable::from_sorted_axis(nlocal, &pd, 2, 0.25 * dx);
        assert_eq!(table.n_slices(), 4);
        assert_eq!(table.offsets, vec![0, 4, 8, 12, 16]);
        let mut field = vec![0.0; nlocal];
        for s in 0..4 {
            table.fill_slice(s, &mut field, (s as f64 + 1.0) * 10.0);
            assert!((table.slice_mean(s, &field) - (s as f64 + 1.0) * 10.0).abs() < 1e-14);
        }
    }

    #[test]
    fn centerline_column_selects_transverse_center_atom_and_mirrors() {
        let dx = 0.5;
        let pd = make_centerline_pd(5, 3, dx, -dx);
        let nlocal = pd.ref_pos.len();
        let cols = ColumnSlices::from_centerline_column(nlocal, &pd, 2, 1.0, dx);
        assert_eq!(cols.n_slices(), 5);
        assert_eq!(cols.top_surface_slice, 1); // z = 0.0
        assert_eq!(cols.base_surface_slice, 3); // z = 1.0
        assert_eq!(cols.top_collar, vec![0]);
        assert_eq!(cols.interior, vec![1, 2, 3]);
        assert_eq!(cols.base_mirrors, vec![(4, 2)]);
        for s in 0..cols.n_slices() {
            let c = cols.representative(s);
            assert!((pd.ref_pos[c][0] - dx).abs() < 1e-14);
            assert!((pd.ref_pos[c][1] - dx).abs() < 1e-14);
        }
    }

    #[test]
    fn empty_ghost_map_is_noop() {
        let gmap = PeriodicGhostMap::empty();
        assert!(gmap.is_empty());
        assert_eq!(gmap.len(), 0);
        let mut atoms = Atom::new();
        let mut st = PeriStateAtom::new();
        let mut poro = PeriPoroAtom::new();
        sync_ghost_positions(&gmap, &mut atoms);
        sync_ghost_positions_scaled_axis(&gmap, 2, 0.99, &mut atoms);
        sync_ghost_theta(&gmap, &mut st);
        sync_ghost_poro(&gmap, &mut poro);
    }
}
