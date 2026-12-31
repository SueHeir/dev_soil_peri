//! Nonlocal pore-pressure collar boundary conditions for [`crate`].
//!
//! Provides two reusable GRASS boundary-condition plugins and their underlying
//! pure kernels for [`PeriPoroAtom`]:
//!
//! 1. **Planar Dirichlet collar BC** ([`PlanarDirichletCollarPlugin`]): marks
//!    every material point outside one or more planar faces (`ref_pos[axis] < face`
//!    or `ref_pos[axis] > face`) with `fixed_pressure = 1.0` and prescribes a
//!    constant collar pore pressure (plus optional uniform interior initial
//!    pressure).
//! 2. **Oterkus–Madenci–Agwai (2014) mirror-collar BC**
//!    ([`MirrorCollarPlugin`]): pairs every collar point outside an axis-aligned
//!    interior box with its reflected interior partner and enforces odd
//!    reflection (`p_collar = 2 p_b - p_mirror`) on Dirichlet faces and even
//!    reflection (`p_collar = +p_mirror`) on impermeable Neumann faces after
//!    every Darcy step (Oterkus, S., Madenci, E. & Agwai, A., 2014,
//!    "Peridynamic thermal diffusion", *J. Comput. Phys.* 265, 71-96,
//!    doi:10.1016/j.jcp.2014.01.027).

use std::collections::HashMap;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{cell_spacing_for_dim, PeriAtom};
use soil_peri_state::{tag_index_map, TagIndex};
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, CommResource, Config, ParticleSimScheduleSet, ScheduleSetupSet};

use crate::plugin::{PeriPoroAtom, PoroConfig};

// ── Planar Dirichlet collar BC ────────────────────────────────────────────────

/// Side of a planar boundary face on which a Dirichlet collar lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollarSide {
    /// Low-coordinate half-space (`ref_pos[axis] < face`).
    Low,
    /// High-coordinate half-space (`ref_pos[axis] > face`).
    High,
}

/// A planar nonlocal Dirichlet pore-pressure collar on one side of a coordinate
/// plane `x[axis] = face`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct PlanarDirichletCollar {
    /// Coordinate axis index (`0` = x, `1` = y, `2` = z).
    pub axis: usize,
    /// Side of `face` on which the Dirichlet collar lies.
    pub side: CollarSide,
    /// Coordinate of the planar boundary face along `axis` \[m\].
    pub face: f64,
    /// Prescribed constant pore pressure inside the collar \[Pa\].
    pub pressure: f64,
}

impl PlanarDirichletCollar {
    /// Returns `true` if `ref_pos` lies inside this collar half-space.
    ///
    /// Returns `false` if `self.axis >= 3`.
    #[inline]
    pub fn contains(&self, ref_pos: [f64; 3]) -> bool {
        if self.axis >= 3 {
            return false;
        }
        match self.side {
            CollarSide::Low => ref_pos[self.axis] < self.face,
            CollarSide::High => ref_pos[self.axis] > self.face,
        }
    }
}

/// Configuration for [`PlanarDirichletCollarPlugin`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct PlanarDirichletCollarConfig {
    /// Ordered list of planar Dirichlet collars. If a point lies in multiple
    /// collars, the first matching entry sets its pressure.
    #[serde(default)]
    pub collars: Vec<PlanarDirichletCollar>,
    /// Optional uniform initial pore pressure \[Pa\] applied to non-collar
    /// interior points during setup. When `None`, interior points retain the
    /// pressure initialized by [`crate::init_poro_fields`].
    #[serde(default)]
    pub interior_pressure: Option<f64>,
}

impl PlanarDirichletCollarConfig {
    /// Convenience constructor for a 1-D slab along `axis` (`0`, `1`, or `2`)
    /// with interior `[min, max]`, low-side collar pressure `p_low`, high-side
    /// collar pressure `p_high`, and optional uniform interior pressure.
    pub fn slab_1d(
        axis: usize,
        min: f64,
        max: f64,
        p_low: f64,
        p_high: f64,
        interior_pressure: Option<f64>,
    ) -> Self {
        assert!(axis < 3, "PlanarDirichletCollarConfig axis must be 0, 1, or 2");
        assert!(
            max > min,
            "PlanarDirichletCollarConfig slab max ({max}) must exceed min ({min})"
        );
        Self {
            collars: vec![
                PlanarDirichletCollar {
                    axis,
                    side: CollarSide::Low,
                    face: min,
                    pressure: p_low,
                },
                PlanarDirichletCollar {
                    axis,
                    side: CollarSide::High,
                    face: max,
                    pressure: p_high,
                },
            ],
            interior_pressure,
        }
    }
}

/// Pure kernel: applies [`PlanarDirichletCollarConfig`] to the first `nlocal`
/// points of `poro` using reference coordinates `pd.ref_pos`.
///
/// Points matching any collar receive `fixed_pressure = 1.0` and the first
/// matching collar's prescribed pressure. All other points receive
/// `fixed_pressure = 0.0` and, if `cfg.interior_pressure` is `Some(p0)`,
/// `pore_pressure = p0`.
pub fn apply_planar_dirichlet_collars(
    nlocal: usize,
    pd: &PeriAtom,
    poro: &mut PeriPoroAtom,
    cfg: &PlanarDirichletCollarConfig,
) {
    let count = nlocal
        .min(pd.ref_pos.len())
        .min(poro.pore_pressure.len())
        .min(poro.fixed_pressure.len());
    for i in 0..count {
        let r = pd.ref_pos[i];
        if let Some(collar) = cfg.collars.iter().find(|c| c.contains(r)) {
            poro.pore_pressure[i] = collar.pressure;
            poro.fixed_pressure[i] = 1.0;
        } else {
            if let Some(p0) = cfg.interior_pressure {
                poro.pore_pressure[i] = p0;
            }
            poro.fixed_pressure[i] = 0.0;
        }
        if i < poro.prev_pressure.len() {
            poro.prev_pressure[i] = poro.pore_pressure[i];
        }
    }
}

/// Setup system (`PostSetup`, `.after("peri_poro_init")`): applies
/// [`PlanarDirichletCollarConfig`] to `PeriPoroAtom`.
pub fn setup_planar_dirichlet_collars(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<PlanarDirichletCollarConfig>,
) {
    let pd = registry.expect::<PeriAtom>("setup_planar_dirichlet_collars");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("setup_planar_dirichlet_collars");
    apply_planar_dirichlet_collars(atoms.nlocal() as usize, &pd, &mut poro, &cfg);
}

#[derive(Clone, Debug)]
enum PlanarDirichletSource {
    Inline(PlanarDirichletCollarConfig),
    TomlSection(String),
}

/// GRASS plugin that installs planar Dirichlet pore-pressure collars on
/// [`PeriPoroAtom`] during [`ScheduleSetupSet::PostSetup`] (after
/// `"peri_poro_init"`).
///
/// Construct with [`Self::new`] for programmatic configuration or
/// [`Self::default`] / [`Self::from_toml`] to load from a TOML section
/// (default `[peri_poro_dirichlet_collar]`).
#[derive(Clone, Debug)]
pub struct PlanarDirichletCollarPlugin {
    source: PlanarDirichletSource,
}

impl Default for PlanarDirichletCollarPlugin {
    fn default() -> Self {
        Self::from_toml("peri_poro_dirichlet_collar")
    }
}

impl PlanarDirichletCollarPlugin {
    /// Creates a plugin with an explicit [`PlanarDirichletCollarConfig`].
    pub fn new(config: PlanarDirichletCollarConfig) -> Self {
        Self {
            source: PlanarDirichletSource::Inline(config),
        }
    }

    /// Creates a plugin that loads [`PlanarDirichletCollarConfig`] from the
    /// named TOML section via [`Config::load`].
    pub fn from_toml(section: impl Into<String>) -> Self {
        Self {
            source: PlanarDirichletSource::TomlSection(section.into()),
        }
    }
}

impl Plugin for PlanarDirichletCollarPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_poro_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_poro_dirichlet_collar"]
    }

    fn build(&self, app: &mut App) {
        match &self.source {
            PlanarDirichletSource::Inline(cfg) => {
                app.add_resource(cfg.clone());
            }
            PlanarDirichletSource::TomlSection(section) => {
                Config::load::<PlanarDirichletCollarConfig>(app, section);
            }
        }
        app.add_setup_system(
            setup_planar_dirichlet_collars
                .after("peri_poro_init")
                .label("peri_poro_dirichlet_collar"),
            ScheduleSetupSet::PostSetup,
        );
    }
}

// ── Oterkus–Madenci–Agwai (2014) mirror-collar BC ─────────────────────────────

/// Reflection boundary condition on a single face of an axis-aligned interior
/// box (Oterkus, S., Madenci, E. & Agwai, A., 2014, "Peridynamic thermal
/// diffusion", *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MirrorFaceBc {
    /// No mirror collar on this face (for example, a periodic axis).
    #[default]
    None,
    /// Impermeable / zero-normal-flux Neumann boundary (`dp/dn = 0`):
    /// even reflection `p_collar = +p_mirror`.
    Neumann,
    /// Prescribed pore-pressure Dirichlet boundary (`p = value` on the face):
    /// odd reflection `p_collar = 2 * value - p_mirror`.
    Dirichlet { value: f64 },
}

/// Configuration for [`MirrorCollarPlugin`]: axis-aligned interior box bounds
/// and per-face reflection rules.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct MirrorCollarConfig {
    /// Lower corner `[x_min, y_min, z_min]` of the interior domain \[m\].
    pub box_min: [f64; 3],
    /// Upper corner `[x_max, y_max, z_max]` of the interior domain \[m\].
    pub box_max: [f64; 3],
    /// Reflection BCs on the low faces `[x_min, y_min, z_min]`.
    #[serde(default)]
    pub low_faces: [MirrorFaceBc; 3],
    /// Reflection BCs on the high faces `[x_max, y_max, z_max]`.
    #[serde(default)]
    pub high_faces: [MirrorFaceBc; 3],
}

impl Default for MirrorCollarConfig {
    fn default() -> Self {
        Self {
            box_min: [0.0; 3],
            box_max: [1.0; 3],
            low_faces: [MirrorFaceBc::None; 3],
            high_faces: [MirrorFaceBc::None; 3],
        }
    }
}

/// Precomputed collar-to-interior reflection pair for [`MirrorCollarPlugin`].
///
/// Each step, the collar point's pore pressure is updated to:
/// `p_collar = offset + sign * p_mirror`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MirrorPair {
    /// Global atom tag of the collar point.
    pub collar_tag: u32,
    /// Global atom tag of the reflected interior partner.
    pub mirror_tag: u32,
    /// Reflection sign (`+1.0` for even/Neumann, `-1.0` for odd/Dirichlet).
    pub sign: f64,
    /// Affine reflection offset (`0.0` for Neumann or zero-Dirichlet,
    /// `2 * value` for a single Dirichlet face with `p = value`).
    pub offset: f64,
}

/// Runtime state resource owned by [`MirrorCollarPlugin`], storing the flat
/// list of precomputed mirror pairs so the per-step enforcement loop is
/// allocation-free and avoids hash-map lookups.
#[derive(Clone, Debug, Default)]
pub struct MirrorCollarState {
    /// Precomputed `(collar_tag, mirror_tag, sign, offset)` reflection pairs.
    pub pairs: Vec<MirrorPair>,
}

/// Pure kernel: identifies collar points outside `[cfg.box_min, cfg.box_max]`
/// on faces with non-[`MirrorFaceBc::None`] BCs, marks them
/// `fixed_pressure = 1.0`, builds their exact lattice mirror pairs, and applies
/// the initial reflection to `poro.pore_pressure` (assuming 3-D cell volumes
/// `V = dx^3`; use [`build_mirror_collar_pairs_for_dim`] on 1-D or 2-D
/// lattices where `V = dx^dim`).
///
/// Edge and corner collar points that lie outside multiple faces compose the
/// per-axis reflections sequentially (`r_m[a] = 2 * face - r[a]`,
/// `sign *= -1`, `offset = 2 * value - offset` for Dirichlet faces).
/// Each collar and its mirror must be on the same rank; a missing partner panics.
pub fn build_mirror_collar_pairs(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &mut PeriPoroAtom,
    cfg: &MirrorCollarConfig,
) -> Vec<MirrorPair> {
    build_mirror_collar_pairs_for_dim(atoms, pd, poro, cfg, 3)
}

/// Pure kernel: dimension-aware variant of [`build_mirror_collar_pairs`] that
/// recovers lattice spacing `dx = V^{1/dim}` for `dim` in `{1, 2, 3}` via
/// [`soil_peri_atom::cell_spacing_for_dim`].
/// Each collar and its mirror must be on the same rank; a missing partner panics.
pub fn build_mirror_collar_pairs_for_dim(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &mut PeriPoroAtom,
    cfg: &MirrorCollarConfig,
    dim: usize,
) -> Vec<MirrorPair> {
    let (pairs, missing) = local_mirror_pairs(atoms, pd, poro, cfg, dim);
    missing.check();
    pairs
}

struct MissingMirrors {
    count: u64,
    tag: u32,
}

impl MissingMirrors {
    fn check(&self) {
        assert!(
            self.count == 0,
            "{} unmatched mirror collar point(s); example tag {}: collar and mirror must be on the same rank",
            self.count, self.tag
        );
    }
}

fn local_mirror_pairs(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &mut PeriPoroAtom,
    cfg: &MirrorCollarConfig,
    dim: usize,
) -> (Vec<MirrorPair>, MissingMirrors) {
    let mut missing = MissingMirrors {
        count: 0,
        tag: u32::MAX,
    };
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || pd.ref_pos.is_empty() || pd.volume.is_empty() {
        return (Vec::new(), missing);
    }
    let dx = cell_spacing_for_dim(pd.volume[0], dim);
    if dx <= 0.0 {
        return (Vec::new(), missing);
    }

    // Anchor integer lattice keys on ref_pos[0] so both cell-centered and
    // node-centered uniform cubic lattices map to exact integers without
    // half-integer rounding ambiguity.
    let origin = pd.ref_pos[0];
    let cell_key = |r: [f64; 3]| -> (i64, i64, i64) {
        (
            ((r[0] - origin[0]) / dx).round() as i64,
            ((r[1] - origin[1]) / dx).round() as i64,
            ((r[2] - origin[2]) / dx).round() as i64,
        )
    };

    let mut grid: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nlocal);
    for (i, &r) in pd.ref_pos.iter().enumerate().take(nlocal) {
        grid.insert(cell_key(r), i);
    }

    let tol = 0.25 * dx;
    let mut pairs = Vec::new();
    for i in 0..nlocal {
        let r = pd.ref_pos[i];
        let mut r_m = r;
        let mut sign = 1.0_f64;
        let mut offset = 0.0_f64;
        let mut is_collar = false;

        for axis in 0..3 {
            if r[axis] < cfg.box_min[axis] {
                match cfg.low_faces[axis] {
                    MirrorFaceBc::None => {}
                    MirrorFaceBc::Neumann => {
                        r_m[axis] = 2.0 * cfg.box_min[axis] - r[axis];
                        is_collar = true;
                    }
                    MirrorFaceBc::Dirichlet { value } => {
                        r_m[axis] = 2.0 * cfg.box_min[axis] - r[axis];
                        sign = -sign;
                        offset = 2.0 * value - offset;
                        is_collar = true;
                    }
                }
            } else if r[axis] > cfg.box_max[axis] {
                match cfg.high_faces[axis] {
                    MirrorFaceBc::None => {}
                    MirrorFaceBc::Neumann => {
                        r_m[axis] = 2.0 * cfg.box_max[axis] - r[axis];
                        is_collar = true;
                    }
                    MirrorFaceBc::Dirichlet { value } => {
                        r_m[axis] = 2.0 * cfg.box_max[axis] - r[axis];
                        sign = -sign;
                        offset = 2.0 * value - offset;
                        is_collar = true;
                    }
                }
            }
        }

        if is_collar {
            let key = cell_key(r_m);
            if let Some(&mirror_i) = grid.get(&key) {
                let rm_actual = pd.ref_pos[mirror_i];
                if (rm_actual[0] - r_m[0]).abs() <= tol
                    && (rm_actual[1] - r_m[1]).abs() <= tol
                    && (rm_actual[2] - r_m[2]).abs() <= tol
                {
                    poro.fixed_pressure[i] = 1.0;
                    pairs.push(MirrorPair {
                        collar_tag: atoms.tag[i],
                        mirror_tag: atoms.tag[mirror_i],
                        sign,
                        offset,
                    });
                    poro.pore_pressure[i] = if offset == 0.0 {
                        sign * poro.pore_pressure[mirror_i]
                    } else {
                        offset + sign * poro.pore_pressure[mirror_i]
                    };
                    continue;
                }
            }
            missing.count += 1;
            missing.tag = missing.tag.min(atoms.tag[i]);
        }
    }

    (pairs, missing)
}

/// Pure kernel: enforces precomputed [`MirrorPair`] reflections on
/// `poro.pore_pressure` using a flat [`TagIndex`] lookup.
pub fn apply_mirror_collar_pairs(
    pairs: &[MirrorPair],
    map: &TagIndex,
    poro: &mut PeriPoroAtom,
) {
    for pair in pairs {
        if let (Some(ci), Some(mi)) = (map.get(pair.collar_tag), map.get(pair.mirror_tag)) {
            poro.pore_pressure[ci] = if pair.offset == 0.0 {
                pair.sign * poro.pore_pressure[mi]
            } else {
                pair.offset + pair.sign * poro.pore_pressure[mi]
            };
        }
    }
}

/// Setup system (`PostSetup`, `.after("peri_poro_init")`): builds mirror pairs
/// and initializes collar pressures and `fixed_pressure` flags.
pub fn setup_mirror_collar_bc(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<MirrorCollarConfig>,
    poro_cfg: Res<PoroConfig>,
    comm: Res<CommResource>,
    mut state: ResMut<MirrorCollarState>,
) {
    let pd = registry.expect::<PeriAtom>("setup_mirror_collar_bc");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("setup_mirror_collar_bc");
    let (pairs, mut missing) = local_mirror_pairs(&atoms, &pd, &mut poro, &cfg, poro_cfg.dim.n());
    // Empty ranks participate too; only the global count gates the tag reduction.
    missing.count = comm.all_reduce_sum_f64(missing.count as f64) as u64;
    if missing.count != 0 {
        missing.tag = comm.all_reduce_min_f64(f64::from(missing.tag)) as u32;
        missing.check();
    }
    state.pairs = pairs;
}

/// Update system (`PostForce`, `.after("peri_poro_darcy")`): refreshes mirror
/// collar pore pressures after each explicit Darcy diffusion step.
pub fn enforce_mirror_collar_bc(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    state: Res<MirrorCollarState>,
) {
    if state.pairs.is_empty() {
        return;
    }
    let mut poro = registry.expect_mut::<PeriPoroAtom>("enforce_mirror_collar_bc");
    let map = tag_index_map(&atoms);
    apply_mirror_collar_pairs(&state.pairs, &map, &mut poro);
}

#[derive(Clone, Debug)]
enum MirrorCollarSource {
    Inline(MirrorCollarConfig),
    TomlSection(String),
}

/// GRASS plugin that installs Oterkus–Madenci–Agwai (2014) odd/even reflection
/// mirror-collar pore-pressure boundary conditions on [`PeriPoroAtom`].
/// Each collar and its mirror must be on the same rank or setup stops on all ranks.
///
/// Schedules:
/// - [`setup_mirror_collar_bc`] in [`ScheduleSetupSet::PostSetup`] (after
///   `"peri_poro_init"`),
/// - [`enforce_mirror_collar_bc`] in [`ParticleSimScheduleSet::PostForce`]
///   (after `"peri_poro_darcy"`).
#[derive(Clone, Debug)]
pub struct MirrorCollarPlugin {
    source: MirrorCollarSource,
}

impl Default for MirrorCollarPlugin {
    fn default() -> Self {
        Self::from_toml("peri_poro_mirror_collar")
    }
}

impl MirrorCollarPlugin {
    /// Creates a plugin with an explicit [`MirrorCollarConfig`].
    pub fn new(config: MirrorCollarConfig) -> Self {
        Self {
            source: MirrorCollarSource::Inline(config),
        }
    }

    /// Creates a plugin that loads [`MirrorCollarConfig`] from the named TOML
    /// section via [`Config::load`].
    pub fn from_toml(section: impl Into<String>) -> Self {
        Self {
            source: MirrorCollarSource::TomlSection(section.into()),
        }
    }
}

impl Plugin for MirrorCollarPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_poro_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_poro_mirror_collar"]
    }

    fn build(&self, app: &mut App) {
        match &self.source {
            MirrorCollarSource::Inline(cfg) => {
                app.add_resource(*cfg);
            }
            MirrorCollarSource::TomlSection(section) => {
                Config::load::<MirrorCollarConfig>(app, section);
            }
        }
        app.add_resource(MirrorCollarState::default());
        app.add_setup_system(
            setup_mirror_collar_bc
                .after("peri_poro_init")
                .label("peri_poro_mirror_setup"),
            ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            enforce_mirror_collar_bc
                .after("peri_poro_darcy")
                .label("peri_poro_mirror_enforce"),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cubic_lattice(
        nx: usize,
        ny: usize,
        nz: usize,
        min: [f64; 3],
        dx: f64,
        p0: f64,
    ) -> (Atom, PeriAtom, PeriPoroAtom) {
        let mut atoms = Atom::new();
        let registry = AtomDataRegistry::new();
        let mut pd = PeriAtom::new();
        let mut poro = PeriPoroAtom::new();
        let vol = dx * dx * dx;
        let mut tag = 1u32;
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let r = [
                        min[0] + (ix as f64 + 0.5) * dx,
                        min[1] + (iy as f64 + 0.5) * dx,
                        min[2] + (iz as f64 + 0.5) * dx,
                    ];
                    soil_core::ParticleStore::new(&mut atoms, &registry)
                        .push_default_local(tag as u64)
                        .unwrap();
                    let idx = atoms.len() - 1;
                    atoms.tag[idx] = tag;
                    atoms.pos[idx] = [
                        r[0] as soil_core::Real,
                        r[1] as soil_core::Real,
                        r[2] as soil_core::Real,
                    ];
                    pd.ref_pos.push(r);
                    pd.volume.push(vol);
                    pd.n0.push(0.0);
                    pd.damage.push(0.0);
                    poro.pore_pressure.push(p0);
                    poro.storage.push(1.0e-8);
                    poro.mobility.push(1.0);
                    poro.pressure_rate.push(0.0);
                    poro.prev_theta.push(0.0);
                    poro.prev_pressure.push(p0);
                    poro.fixed_pressure.push(0.0);
                    poro.reference_moment.push(0.0);
                    tag += 1;
                }
            }
        }
        (atoms, pd, poro)
    }

    #[test]
    fn planar_dirichlet_collar_contains_and_apply() {
        let (_atoms, pd, mut poro) = make_cubic_lattice(6, 1, 1, [-0.2, 0.0, 0.0], 0.1, 50.0);
        // x coordinates: -0.15, -0.05, 0.05, 0.15, 0.25, 0.35
        let cfg = PlanarDirichletCollarConfig::slab_1d(0, 0.0, 0.2, 0.0, 100.0, Some(75.0));
        apply_planar_dirichlet_collars(6, &pd, &mut poro, &cfg);

        // Low collar: x < 0.0 -> indices 0, 1
        assert_eq!(poro.fixed_pressure[0], 1.0);
        assert_eq!(poro.fixed_pressure[1], 1.0);
        assert!((poro.pore_pressure[0] - 0.0).abs() < 1e-12);
        assert!((poro.pore_pressure[1] - 0.0).abs() < 1e-12);

        // Interior: 0.0 <= x <= 0.2 -> indices 2, 3
        assert_eq!(poro.fixed_pressure[2], 0.0);
        assert_eq!(poro.fixed_pressure[3], 0.0);
        assert!((poro.pore_pressure[2] - 75.0).abs() < 1e-12);
        assert!((poro.pore_pressure[3] - 75.0).abs() < 1e-12);

        // High collar: x > 0.2 -> indices 4, 5
        assert_eq!(poro.fixed_pressure[4], 1.0);
        assert_eq!(poro.fixed_pressure[5], 1.0);
        assert!((poro.pore_pressure[4] - 100.0).abs() < 1e-12);
        assert!((poro.pore_pressure[5] - 100.0).abs() < 1e-12);
    }

    #[test]
    fn planar_dirichlet_preserves_interior_when_none() {
        let (_atoms, pd, mut poro) = make_cubic_lattice(4, 1, 1, [-0.1, 0.0, 0.0], 0.1, 0.0);
        // x: -0.05, 0.05, 0.15, 0.25
        poro.pore_pressure[1] = 12.5;
        poro.pore_pressure[2] = 37.5;
        let cfg = PlanarDirichletCollarConfig::slab_1d(0, 0.0, 0.2, 5.0, 95.0, None);
        apply_planar_dirichlet_collars(4, &pd, &mut poro, &cfg);

        assert!((poro.pore_pressure[0] - 5.0).abs() < 1e-12);
        assert!((poro.pore_pressure[1] - 12.5).abs() < 1e-12);
        assert!((poro.pore_pressure[2] - 37.5).abs() < 1e-12);
        assert!((poro.pore_pressure[3] - 95.0).abs() < 1e-12);
        assert_eq!(poro.fixed_pressure, vec![1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn planar_dirichlet_invalid_axis_never_matches() {
        let c = PlanarDirichletCollar {
            axis: 3,
            side: CollarSide::Low,
            face: 1.0,
            pressure: 42.0,
        };
        assert!(!c.contains([0.0, 0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "1 unmatched mirror collar point(s); example tag 1")]
    fn missing_neumann_mirror_is_reported() {
        let (atoms, pd, mut poro) = make_cubic_lattice(1, 1, 1, [-1.0, 0.0, 0.0], 1.0, 7.0);
        let cfg = MirrorCollarConfig {
            box_min: [0.0; 3],
            box_max: [1.0; 3],
            low_faces: [MirrorFaceBc::Neumann; 3],
            high_faces: [MirrorFaceBc::None; 3],
        };
        build_mirror_collar_pairs(&atoms, &pd, &mut poro, &cfg);
        panic!(
            "sealed collar silently assigned pressure {}",
            poro.pore_pressure[0]
        );
    }

    #[test]
    fn mirror_collar_odd_dirichlet_and_even_neumann_reflections() {
        // Interior box: x in [0, 0.4], y in [0, 0.2], z in [0, 0.2], dx = 0.1
        // 2-cell collars on x, 1-cell collars on y and z -> 8 x 4 x 4 lattice
        let dx = 0.1;
        let (atoms, pd, mut poro) =
            make_cubic_lattice(8, 4, 4, [-0.2, -0.1, -0.1], dx, 0.0);

        // Assign distinct interior pressures so every reflection is uniquely testable.
        for i in 0..atoms.nlocal() as usize {
            let r = pd.ref_pos[i];
            if r[0] >= 0.0 && r[0] <= 0.4 && r[1] >= 0.0 && r[1] <= 0.2 && r[2] >= 0.0 && r[2] <= 0.2
            {
                poro.pore_pressure[i] = 100.0 * r[0] + 10.0 * r[1] + r[2] + 5.0;
            }
        }

        let cfg = MirrorCollarConfig {
            box_min: [0.0, 0.0, 0.0],
            box_max: [0.4, 0.2, 0.2],
            low_faces: [
                MirrorFaceBc::Dirichlet { value: 0.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::Neumann,
            ],
            high_faces: [
                MirrorFaceBc::Dirichlet { value: 10.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::Neumann,
            ],
        };

        let pairs = build_mirror_collar_pairs(&atoms, &pd, &mut poro, &cfg);
        assert!(!pairs.is_empty());

        let map = tag_index_map(&atoms);
        for pair in &pairs {
            let ci = map.get(pair.collar_tag).unwrap();
            let mi = map.get(pair.mirror_tag).unwrap();
            assert_eq!(poro.fixed_pressure[ci], 1.0);
            assert_eq!(poro.fixed_pressure[mi], 0.0);

            let rc = pd.ref_pos[ci];
            let rm = pd.ref_pos[mi];
            if rc[0] < 0.0 {
                // Odd reflection across x = 0 with value = 0: p_c = -p_m
                assert!((rc[0] + rm[0]).abs() < 1e-12);
                assert!((poro.pore_pressure[ci] + poro.pore_pressure[mi]).abs() < 1e-12);
            } else if rc[0] > 0.4 {
                // Odd reflection across x = 0.4 with value = 10: (p_c + p_m) / 2 = 10
                assert!(((rc[0] + rm[0]) * 0.5 - 0.4).abs() < 1e-12);
                assert!(
                    (0.5 * (poro.pore_pressure[ci] + poro.pore_pressure[mi]) - 10.0).abs() < 1e-12
                );
            } else {
                // Pure lateral Neumann collar: even reflection p_c = +p_m
                assert!((poro.pore_pressure[ci] - poro.pore_pressure[mi]).abs() < 1e-12);
            }
        }

        // Modify interior pressures and verify apply_mirror_collar_pairs updates collars.
        for i in 0..atoms.nlocal() as usize {
            if poro.fixed_pressure[i] == 0.0 {
                poro.pore_pressure[i] *= 2.0;
            }
        }
        apply_mirror_collar_pairs(&pairs, &map, &mut poro);
        for pair in &pairs {
            let ci = map.get(pair.collar_tag).unwrap();
            let mi = map.get(pair.mirror_tag).unwrap();
            let expected = pair.offset + pair.sign * poro.pore_pressure[mi];
            assert!((poro.pore_pressure[ci] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn mirror_collar_dim_aware_1d_2d_and_unchanged_3d() {
        let dx = 1.0e-3;

        // 1-D line: 8 points along x in [-2*dx, 6*dx], interior [0, 4*dx], V = dx = 1e-3.
        // Under old 3-D cell_spacing(V) = 0.1, all 8 points collapse onto key (0,0,0).
        let (atoms_1d, mut pd_1d, mut poro_1d) =
            make_cubic_lattice(8, 1, 1, [-2.0 * dx, 0.0, 0.0], dx, 0.0);
        pd_1d.volume.fill(dx);
        for i in 0..atoms_1d.nlocal() as usize {
            let x = pd_1d.ref_pos[i][0];
            if x >= 0.0 && x <= 4.0 * dx {
                poro_1d.pore_pressure[i] = 1.0e4 * x + 10.0;
            }
        }
        let cfg_1d = MirrorCollarConfig {
            box_min: [0.0, -1.0, -1.0],
            box_max: [4.0 * dx, 1.0, 1.0],
            low_faces: [
                MirrorFaceBc::Dirichlet { value: 0.0 },
                MirrorFaceBc::None,
                MirrorFaceBc::None,
            ],
            high_faces: [
                MirrorFaceBc::Dirichlet { value: 50.0 },
                MirrorFaceBc::None,
                MirrorFaceBc::None,
            ],
        };
        let pairs_1d = build_mirror_collar_pairs_for_dim(&atoms_1d, &pd_1d, &mut poro_1d, &cfg_1d, 1);
        assert_eq!(pairs_1d.len(), 4, "1-D line must pair all 4 collar points");
        let map_1d = tag_index_map(&atoms_1d);
        for pair in &pairs_1d {
            let ci = map_1d.get(pair.collar_tag).unwrap();
            let mi = map_1d.get(pair.mirror_tag).unwrap();
            let xc = pd_1d.ref_pos[ci][0];
            let xm = pd_1d.ref_pos[mi][0];
            if xc < 0.0 {
                assert!((xc + xm).abs() < 1e-12);
                assert!((poro_1d.pore_pressure[ci] + poro_1d.pore_pressure[mi]).abs() < 1e-12);
            } else {
                assert!((0.5 * (xc + xm) - 4.0 * dx).abs() < 1e-12);
                assert!(
                    (0.5 * (poro_1d.pore_pressure[ci] + poro_1d.pore_pressure[mi]) - 50.0).abs()
                        < 1e-12
                );
            }
        }

        // 2-D grid: 6 x 4 points, interior [0, 4*dx] x [0, 2*dx], V = dx^2 = 1e-6.
        let (atoms_2d, mut pd_2d, mut poro_2d) =
            make_cubic_lattice(6, 4, 1, [-dx, -dx, 0.0], dx, 0.0);
        pd_2d.volume.fill(dx * dx);
        for i in 0..atoms_2d.nlocal() as usize {
            let r = pd_2d.ref_pos[i];
            if r[0] >= 0.0 && r[0] <= 4.0 * dx && r[1] >= 0.0 && r[1] <= 2.0 * dx {
                poro_2d.pore_pressure[i] = 1.0e4 * r[0] + 1.0e3 * r[1] + 5.0;
            }
        }
        let cfg_2d = MirrorCollarConfig {
            box_min: [0.0, 0.0, -1.0],
            box_max: [4.0 * dx, 2.0 * dx, 1.0],
            low_faces: [
                MirrorFaceBc::Dirichlet { value: 0.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::None,
            ],
            high_faces: [
                MirrorFaceBc::Dirichlet { value: 20.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::None,
            ],
        };
        let pairs_2d = build_mirror_collar_pairs_for_dim(&atoms_2d, &pd_2d, &mut poro_2d, &cfg_2d, 2);
        // 6*4 = 24 total, 4*2 = 8 interior => 16 collar points, all must pair.
        assert_eq!(pairs_2d.len(), 16, "2-D grid must pair all 16 collar points");

        // 3-D compatibility: build_mirror_collar_pairs matches dim = 3 identically.
        let (atoms_3d, pd_3d, mut poro_3d_a) =
            make_cubic_lattice(6, 4, 4, [-dx, -dx, -dx], dx, 7.0);
        let (_, _, mut poro_3d_b) = make_cubic_lattice(6, 4, 4, [-dx, -dx, -dx], dx, 7.0);
        let cfg_3d = MirrorCollarConfig {
            box_min: [0.0, 0.0, 0.0],
            box_max: [4.0 * dx, 2.0 * dx, 2.0 * dx],
            low_faces: [
                MirrorFaceBc::Dirichlet { value: 0.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::Neumann,
            ],
            high_faces: [
                MirrorFaceBc::Dirichlet { value: 10.0 },
                MirrorFaceBc::Neumann,
                MirrorFaceBc::Neumann,
            ],
        };
        let pairs_a = build_mirror_collar_pairs(&atoms_3d, &pd_3d, &mut poro_3d_a, &cfg_3d);
        let pairs_b =
            build_mirror_collar_pairs_for_dim(&atoms_3d, &pd_3d, &mut poro_3d_b, &cfg_3d, 3);
        assert_eq!(pairs_a, pairs_b);
        assert_eq!(poro_3d_a.pore_pressure, poro_3d_b.pore_pressure);
    }
}
