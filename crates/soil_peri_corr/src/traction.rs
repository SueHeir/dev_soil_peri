//! Volumetric planar surface-traction boundary condition (`TractionLayer`) and
//! GRASS plugin (`TractionLayerPlugin`) for peridynamics.
//!
//! # Method
//!
//! Because peridynamic equations of motion are integro-differential, a
//! classical surface traction vector `t` [Pa = N/m^2] (force per unit reference
//! area) cannot be applied to a zero-measure boundary plane. Instead, it is
//! distributed as an equivalent volumetric body-force density
//!
//! ```text
//! b = t / depth   [N/m^3]
//! ```
//!
//! over a finite interior boundary layer of thickness `depth > 0` adjacent to a
//! planar reference face `X[axis] = face` (Silling, S. A. & Askari, E., 2005,
//! "A meshfree method based on the peridynamic model of solid mechanics",
//! *Comput. Struct.* 83(17–18), 1526–1535, doi:10.1016/j.compstruc.2004.11.026;
//! Madenci, E. & Oterkus, E., 2014, *Peridynamic Theory and Its Applications*,
//! Springer, Ch. 6, doi:10.1007/978-1-4614-8465-3).
//!
//! Each local point `i` inside the layer receives the nodal force increment
//! `F_i += (scale * t / depth) * V_i` \[N\]. When `depth` spans an integer number
//! of uniform lattice planes (`depth = n_planes * dx`, `V_i = dx^3`), the
//! summed nodal force `sum_{i in layer} F_i` equals `scale * t * A` identically.
//!
//! # Layout and future GPU path
//!
//! [`apply_traction_layer`] and [`apply_traction_layers`] operate in a single
//! i-centric pass over contiguous SoA slices (`&mut [[Real; 3]]`,
//! `&[[f64; 3]]`, `&[f64]`) with zero heap allocations and no `f64` atomics:
//! each thread/point writes only to its own `force[i]`.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::PeriAtom;
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, Config, ParticleSimScheduleSet, Real};

/// Schedule label for [`apply_traction_layers_system`].
pub const TRACTION_LAYER_APPLY_LABEL: &str = "peri_corr_traction_layer";

/// Default TOML section name read by [`TractionLayerPlugin::default`] and
/// [`TractionLayerPlugin::from_toml`].
pub const DEFAULT_TRACTION_TOML_SECTION: &str = "peri_corr_traction";

fn default_enabled() -> bool {
    true
}

fn default_scale() -> f64 {
    1.0
}

/// Side of a coordinate axis on which a planar boundary face lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TractionSide {
    /// Low-coordinate face of the body; the interior traction layer extends
    /// inward over `face <= X[axis] <= face + depth`.
    Low,
    /// High-coordinate face of the body; the interior traction layer extends
    /// inward over `face - depth <= X[axis] <= face`.
    High,
}

/// Volumetric planar boundary layer prescribing a nominal surface traction
/// vector `traction` [Pa = N/m^2] over an interior region of thickness `depth`
/// adjacent to the reference plane `X[axis] = face`.
///
/// Membership criterion (evaluated on reference coordinates `PeriAtom::ref_pos`):
/// - [`TractionSide::Low`]: `face <= X[axis] <= face + depth`
/// - [`TractionSide::High`]: `face - depth <= X[axis] <= face`
///
/// The traction vector is expressed in global Cartesian coordinates
/// `[t_x, t_y, t_z]` \[Pa\] so both normal (tensile/compressive) and tangential
/// (shear) surface loads are represented uniformly.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct TractionLayer {
    /// Coordinate axis index normal to the planar face (`0` = x, `1` = y, `2` = z).
    pub axis: usize,
    /// Side of the body on which the planar boundary face lies.
    pub side: TractionSide,
    /// Reference-configuration coordinate of the planar face along `axis` \[m\].
    pub face: f64,
    /// Thickness of the interior volumetric traction layer \[m\] (must be `> 0`).
    pub depth: f64,
    /// Prescribed nominal surface traction vector `[t_x, t_y, t_z]` [Pa = N/m^2].
    pub traction: [f64; 3],
}

impl TractionLayer {
    /// Constructs and validates a [`TractionLayer`].
    pub fn new(
        axis: usize,
        side: TractionSide,
        face: f64,
        depth: f64,
        traction: [f64; 3],
    ) -> Self {
        let layer = Self {
            axis,
            side,
            face,
            depth,
            traction,
        };
        layer.validate();
        layer
    }

    /// Convenience constructor for a normal surface pressure `pressure` \[Pa\]
    /// acting **inward** on the face (positive = compression, negative = tension).
    ///
    /// - On [`TractionSide::Low`], applies `+pressure` along `axis`.
    /// - On [`TractionSide::High`], applies `-pressure` along `axis`.
    pub fn normal_pressure(
        axis: usize,
        side: TractionSide,
        face: f64,
        depth: f64,
        pressure: f64,
    ) -> Self {
        assert!(axis < 3, "TractionLayer: axis must be 0, 1, or 2 (got {axis})");
        let mut traction = [0.0; 3];
        traction[axis] = match side {
            TractionSide::Low => pressure,
            TractionSide::High => -pressure,
        };
        Self::new(axis, side, face, depth, traction)
    }

    /// Validates geometric and numerical invariants.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= 3`, `face` is non-finite, `depth <= 0.0` or
    /// non-finite, or any component of `traction` is non-finite.
    pub fn validate(&self) {
        assert!(
            self.axis < 3,
            "TractionLayer: axis must be 0, 1, or 2 (got {})",
            self.axis
        );
        assert!(
            self.face.is_finite(),
            "TractionLayer: face must be finite (got {})",
            self.face
        );
        assert!(
            self.depth > 0.0 && self.depth.is_finite(),
            "TractionLayer: depth must be positive and finite (got {})",
            self.depth
        );
        assert!(
            self.traction.iter().all(|t| t.is_finite()),
            "TractionLayer: traction components must be finite (got {:?})",
            self.traction
        );
    }

    /// Returns `true` if reference coordinate `ref_pos` lies inside this
    /// interior traction layer.
    ///
    /// Returns `false` if `self.axis >= 3` or `self.depth <= 0.0`.
    #[inline]
    pub fn contains(&self, ref_pos: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth <= 0.0 {
            return false;
        }
        let coord = ref_pos[self.axis];
        match self.side {
            TractionSide::Low => coord >= self.face && coord <= self.face + self.depth,
            TractionSide::High => coord >= self.face - self.depth && coord <= self.face,
        }
    }

    /// Returns the equivalent volumetric body-force density `traction / depth`
    /// [N/m^3].
    ///
    /// # Panics
    ///
    /// Panics if `self.depth <= 0.0` or non-finite, or if any traction
    /// component is non-finite.
    #[inline]
    pub fn body_force_density(&self) -> [f64; 3] {
        assert!(
            self.depth > 0.0 && self.depth.is_finite(),
            "TractionLayer: depth must be positive and finite (got {})",
            self.depth
        );
        assert!(
            self.traction.iter().all(|t| t.is_finite()),
            "TractionLayer: traction components must be finite (got {:?})",
            self.traction
        );
        let inv_depth = 1.0 / self.depth;
        [
            self.traction[0] * inv_depth,
            self.traction[1] * inv_depth,
            self.traction[2] * inv_depth,
        ]
    }
}

/// Configuration for [`TractionLayerPlugin`].
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct TractionLayerConfig {
    /// Planar volumetric traction layers to apply each step.
    #[serde(default)]
    pub layers: Vec<TractionLayer>,
    /// Initial global load multiplier copied into [`TractionLayerState::scale`]
    /// (defaults to `1.0`).
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// Initial enabled flag copied into [`TractionLayerState::enabled`]
    /// (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl Default for TractionLayerConfig {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            scale: 1.0,
            enabled: true,
        }
    }
}

impl TractionLayerConfig {
    /// Creates a configuration from an explicit list of layers.
    pub fn new(layers: Vec<TractionLayer>) -> Self {
        let cfg = Self {
            layers,
            scale: 1.0,
            enabled: true,
        };
        cfg.validate();
        cfg
    }

    /// Convenience constructor for a single planar traction layer.
    pub fn single(layer: TractionLayer) -> Self {
        Self::new(vec![layer])
    }

    /// Convenience constructor for a self-equilibrated pair of opposing
    /// traction layers on the `Low` (`face = min`) and `High` (`face = max`)
    /// faces along `axis`: applies `+traction_high` on the `High` face and
    /// `-traction_high` on the `Low` face.
    pub fn uniaxial_pair(
        axis: usize,
        min: f64,
        max: f64,
        depth: f64,
        traction_high: [f64; 3],
    ) -> Self {
        assert!(
            max > min,
            "TractionLayerConfig::uniaxial_pair: max ({max}) must exceed min ({min})"
        );
        let traction_low = [-traction_high[0], -traction_high[1], -traction_high[2]];
        Self::new(vec![
            TractionLayer::new(axis, TractionSide::Low, min, depth, traction_low),
            TractionLayer::new(axis, TractionSide::High, max, depth, traction_high),
        ])
    }

    /// Builder helper to set the initial load multiplier [`Self::scale`].
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Builder helper to set the initial [`Self::enabled`] flag.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Validates all layers and the global load scale.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is non-finite or any layer fails validation.
    pub fn validate(&self) {
        assert!(
            self.scale.is_finite(),
            "TractionLayerConfig: scale must be finite (got {})",
            self.scale
        );
        for layer in &self.layers {
            layer.validate();
        }
    }
}

/// Runtime state and force readout for [`TractionLayerPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct TractionLayerState {
    /// Whether traction layers are currently applied (defaults to `true`).
    pub enabled: bool,
    /// Active global load multiplier (defaults to `1.0`). Mutating `scale`
    /// between steps supports quasi-static load ramping without recreating the
    /// plugin.
    pub scale: f64,
    /// Rank-local count of `(point, layer)` applications on the most recent
    /// force evaluation.
    pub last_applied_points: usize,
    /// Rank-local net force `[Fx, Fy, Fz]` \[N\] added by all traction layers on
    /// the most recent force evaluation.
    pub last_net_force: [f64; 3],
}

impl Default for TractionLayerState {
    fn default() -> Self {
        Self {
            enabled: true,
            scale: 1.0,
            last_applied_points: 0,
            last_net_force: [0.0; 3],
        }
    }
}

impl TractionLayerState {
    /// Creates a state initialized from a [`TractionLayerConfig`].
    pub fn from_config(cfg: &TractionLayerConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            scale: cfg.scale,
            last_applied_points: 0,
            last_net_force: [0.0; 3],
        }
    }
}

/// Allocation-free SoA kernel: adds the volumetric traction force from a single
/// [`TractionLayer`] (scaled by `scale`) to `force[..nlocal]`.
///
/// Ghost rows (`i >= nlocal`) are untouched. Returns `(n_applied, net_force)`
/// where `n_applied` is the number of local points inside the layer and
/// `net_force` is the rank-local sum of forces added \[N\].
///
/// # Panics
///
/// Panics if `scale` is non-finite, `layer` has invalid `depth`/`traction`, or
/// any slice is shorter than `nlocal`.
#[inline]
pub fn apply_traction_layer(
    force: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    volume: &[f64],
    nlocal: usize,
    layer: &TractionLayer,
    scale: f64,
) -> (usize, [f64; 3]) {
    assert!(
        scale.is_finite(),
        "apply_traction_layer: scale must be finite (got {scale})"
    );
    assert!(
        force.len() >= nlocal && ref_pos.len() >= nlocal && volume.len() >= nlocal,
        "apply_traction_layer: slice length shorter than nlocal ({nlocal})"
    );
    let b = layer.body_force_density();
    let bx = b[0] * scale;
    let by = b[1] * scale;
    let bz = b[2] * scale;

    let mut applied = 0usize;
    let mut net = [0.0f64; 3];
    for i in 0..nlocal {
        if layer.contains(ref_pos[i]) {
            let v = volume[i];
            let fx = bx * v;
            let fy = by * v;
            let fz = bz * v;
            force[i][0] += fx as Real;
            force[i][1] += fy as Real;
            force[i][2] += fz as Real;
            net[0] += fx;
            net[1] += fy;
            net[2] += fz;
            applied += 1;
        }
    }
    (applied, net)
}

/// Allocation-free, single-pass i-centric SoA kernel: adds volumetric traction
/// forces from all `layers` (scaled by `scale`) to `force[..nlocal]`.
///
/// Each local point `i < nlocal` accumulates contributions from all matching
/// layers and writes once to `force[i]` with zero heap allocations and no `f64`
/// atomics. Ghost rows (`i >= nlocal`) are untouched.
///
/// Returns `(n_applications, net_force)` where `n_applications` counts every
/// `(point, layer)` match and `net_force` is the rank-local sum of forces
/// added \[N\].
///
/// # Panics
///
/// Panics if `scale` is non-finite, any layer has invalid `depth`/`traction`,
/// or any slice is shorter than `nlocal`.
#[inline]
pub fn apply_traction_layers(
    force: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    volume: &[f64],
    nlocal: usize,
    layers: &[TractionLayer],
    scale: f64,
) -> (usize, [f64; 3]) {
    assert!(
        scale.is_finite(),
        "apply_traction_layers: scale must be finite (got {scale})"
    );
    assert!(
        force.len() >= nlocal && ref_pos.len() >= nlocal && volume.len() >= nlocal,
        "apply_traction_layers: slice length shorter than nlocal ({nlocal})"
    );
    if layers.is_empty() || nlocal == 0 {
        return (0, [0.0; 3]);
    }
    for layer in layers {
        layer.validate();
    }

    let mut applied = 0usize;
    let mut net = [0.0f64; 3];
    for i in 0..nlocal {
        let r = ref_pos[i];
        let mut bx = 0.0f64;
        let mut by = 0.0f64;
        let mut bz = 0.0f64;
        let mut hit = 0usize;
        for layer in layers {
            if layer.contains(r) {
                let inv_d = scale / layer.depth;
                bx += layer.traction[0] * inv_d;
                by += layer.traction[1] * inv_d;
                bz += layer.traction[2] * inv_d;
                hit += 1;
            }
        }
        applied += hit;
        if hit > 0 && scale != 0.0 {
            let v = volume[i];
            let fx = bx * v;
            let fy = by * v;
            let fz = bz * v;
            force[i][0] += fx as Real;
            force[i][1] += fy as Real;
            force[i][2] += fz as Real;
            net[0] += fx;
            net[1] += fy;
            net[2] += fz;
        }
    }
    (applied, net)
}

/// Update system scheduled in [`ParticleSimScheduleSet::Force`] that adds
/// volumetric surface-traction forces from [`TractionLayerConfig`] to
/// `Atom::force` on all local points.
pub fn apply_traction_layers_system(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<TractionLayerConfig>,
    mut state: ResMut<TractionLayerState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !state.enabled || cfg.layers.is_empty() {
        state.last_applied_points = 0;
        state.last_net_force = [0.0; 3];
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_traction_layers_system");
    let atoms_ref = &mut *atoms;
    let (applied, net) = apply_traction_layers(
        atoms_ref.force.iter_mut().into_slice(),
        &pd.ref_pos,
        &pd.volume,
        nlocal,
        &cfg.layers,
        state.scale,
    );
    state.last_applied_points = applied;
    state.last_net_force = net;
}

#[derive(Clone, Debug)]
enum TractionConfigSource {
    Inline(TractionLayerConfig),
    Resource,
    TomlSection(String),
}

/// GRASS plugin that registers volumetric planar surface-traction boundary
/// conditions ([`apply_traction_layers_system`]) in
/// [`ParticleSimScheduleSet::Force`].
///
/// Construct with:
/// - [`Self::new`] — validates and inserts an explicit [`TractionLayerConfig`].
/// - [`Self::from_resource`] — uses an existing [`TractionLayerConfig`]
///   resource inserted by the caller.
/// - [`Self::default`] / [`Self::from_toml`] — loads [`TractionLayerConfig`]
///   from a TOML section (default `[peri_corr_traction]`) via [`Config::load`].
#[derive(Clone, Debug)]
pub struct TractionLayerPlugin {
    source: TractionConfigSource,
}

impl Default for TractionLayerPlugin {
    fn default() -> Self {
        Self::from_toml(DEFAULT_TRACTION_TOML_SECTION)
    }
}

impl TractionLayerPlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: TractionLayerConfig) -> Self {
        config.validate();
        Self {
            source: TractionConfigSource::Inline(config),
        }
    }

    /// Creates a plugin that reads an existing [`TractionLayerConfig`] resource.
    pub fn from_resource() -> Self {
        Self {
            source: TractionConfigSource::Resource,
        }
    }

    /// Creates a plugin that loads [`TractionLayerConfig`] from the named TOML
    /// section via [`Config::load`].
    pub fn from_toml(section: impl Into<String>) -> Self {
        Self {
            source: TractionConfigSource::TomlSection(section.into()),
        }
    }
}

impl Plugin for TractionLayerPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["peri_corr_traction_layer"]
    }

    fn build(&self, app: &mut App) {
        let state_init = match &self.source {
            TractionConfigSource::Inline(cfg) => {
                cfg.validate();
                let st = TractionLayerState::from_config(cfg);
                app.add_resource(cfg.clone());
                st
            }
            TractionConfigSource::Resource => {
                if let Some(cfg) = app.get_resource_ref::<TractionLayerConfig>() {
                    cfg.validate();
                    TractionLayerState::from_config(&cfg)
                } else {
                    TractionLayerState::default()
                }
            }
            TractionConfigSource::TomlSection(section) => {
                Config::load::<TractionLayerConfig>(app, section);
                if let Some(cfg) = app.get_resource_ref::<TractionLayerConfig>() {
                    cfg.validate();
                    TractionLayerState::from_config(&cfg)
                } else {
                    TractionLayerState::default()
                }
            }
        };

        if app.get_resource_ref::<TractionLayerState>().is_none() {
            app.add_resource(state_init);
        }

        app.add_update_system(
            apply_traction_layers_system.label(TRACTION_LAYER_APPLY_LABEL),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_respects_side_axis_and_bounds() {
        let low = TractionLayer::new(0, TractionSide::Low, 0.0, 0.002, [1.0e5, 0.0, 0.0]);
        assert!(low.contains([0.0, 0.0, 0.0]));
        assert!(low.contains([0.001, 5.0, -3.0]));
        assert!(low.contains([0.002, 0.0, 0.0]));
        assert!(!low.contains([-1e-9, 0.0, 0.0]));
        assert!(!low.contains([0.002 + 1e-9, 0.0, 0.0]));

        let high = TractionLayer::new(2, TractionSide::High, 0.010, 0.002, [0.0, 0.0, -2.0e5]);
        assert!(high.contains([0.0, 0.0, 0.010]));
        assert!(high.contains([1.0, 2.0, 0.009]));
        assert!(high.contains([0.0, 0.0, 0.008]));
        assert!(!high.contains([0.0, 0.0, 0.008 - 1e-9]));
        assert!(!high.contains([0.0, 0.0, 0.010 + 1e-9]));

        let bad_axis = TractionLayer {
            axis: 3,
            side: TractionSide::Low,
            face: 0.0,
            depth: 1.0,
            traction: [1.0, 0.0, 0.0],
        };
        assert!(!bad_axis.contains([0.5, 0.0, 0.0]));
    }

    #[test]
    fn normal_pressure_points_inward_on_both_sides() {
        let low = TractionLayer::normal_pressure(1, TractionSide::Low, 0.0, 0.002, 5.0e4);
        assert_eq!(low.traction, [0.0, 5.0e4, 0.0]);

        let high = TractionLayer::normal_pressure(1, TractionSide::High, 0.01, 0.002, 5.0e4);
        assert_eq!(high.traction, [0.0, -5.0e4, 0.0]);
    }

    #[test]
    fn total_force_equals_traction_times_area_on_uniform_lattice() {
        // Uniform cubic lattice: nx = 6, ny = 4, nz = 4, dx = 0.001,
        // cell centers at (i + 0.5)*dx in [0, 0.006] x [0, 0.004] x [0, 0.004].
        let dx = 0.001f64;
        let nx = 6usize;
        let ny = 4usize;
        let nz = 4usize;
        let area = (ny as f64 * dx) * (nz as f64 * dx);
        let vol = dx * dx * dx;

        let mut ref_pos = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    ref_pos.push([
                        (ix as f64 + 0.5) * dx,
                        (iy as f64 + 0.5) * dx,
                        (iz as f64 + 0.5) * dx,
                    ]);
                }
            }
        }
        let nlocal = ref_pos.len();
        // Append one ghost point inside the high traction layer to ensure it is untouched.
        ref_pos.push([(nx as f64 - 0.5) * dx, 0.5 * dx, 0.5 * dx]);
        let volume = vec![vol; nlocal + 1];
        let mut force: Vec<[Real; 3]> = vec![[0.0; 3]; nlocal + 1];

        // 2-plane traction layer on High x-face with both normal and shear traction.
        let traction = [-1.0e6, 2.5e5, -4.0e5];
        let layer = TractionLayer::new(0, TractionSide::High, nx as f64 * dx, 2.0 * dx, traction);
        let scale = 0.75;
        let (applied, net) =
            apply_traction_layer(&mut force, &ref_pos, &volume, nlocal, &layer, scale);

        assert_eq!(applied, 2 * ny * nz);
        for c in 0..3 {
            let expected = scale * traction[c] * area;
            assert!(
                (net[c] - expected).abs() < 1e-12 * expected.abs().max(1.0),
                "component {c}: expected {expected}, got {}",
                net[c]
            );
        }
        // Ghost row must remain zero.
        assert_eq!(force[nlocal], [0.0; 3]);
    }

    #[test]
    fn uniaxial_pair_is_self_equilibrated_and_single_pass_matches() {
        let dx = 0.002f64;
        let nx = 5usize;
        let ny = 3usize;
        let nz = 3usize;
        let vol = dx * dx * dx;

        let mut ref_pos = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    ref_pos.push([
                        (ix as f64 + 0.5) * dx,
                        (iy as f64 + 0.5) * dx,
                        (iz as f64 + 0.5) * dx,
                    ]);
                }
            }
        }
        let nlocal = ref_pos.len();
        let volume = vec![vol; nlocal];
        let mut force: Vec<[Real; 3]> = vec![[0.0; 3]; nlocal];

        let cfg = TractionLayerConfig::uniaxial_pair(
            0,
            0.0,
            nx as f64 * dx,
            dx,
            [5.0e6, 1.0e6, 0.0],
        );
        let (applied, net) =
            apply_traction_layers(&mut force, &ref_pos, &volume, nlocal, &cfg.layers, 1.0);

        assert_eq!(applied, 2 * ny * nz);
        for (c, &val) in net.iter().enumerate() {
            assert!(
                val.abs() < 1e-12,
                "self-equilibrated pair net force[{c}] = {val} != 0",
            );
        }
    }

    #[test]
    fn toml_deserialization_works() {
        let cfg: TractionLayerConfig = toml::from_str(
            r#"
            scale = 0.5
            enabled = true

            [[layers]]
            axis = 0
            side = "low"
            face = 0.0
            depth = 0.002
            traction = [-1.0e6, 0.0, 0.0]

            [[layers]]
            axis = 0
            side = "high"
            face = 0.020
            depth = 0.002
            traction = [1.0e6, 0.0, 0.0]
            "#,
        )
        .expect("parse TractionLayerConfig");
        cfg.validate();
        assert_eq!(cfg.layers.len(), 2);
        assert_eq!(cfg.layers[0].side, TractionSide::Low);
        assert_eq!(cfg.layers[1].side, TractionSide::High);
        assert!((cfg.scale - 0.5).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "depth must be positive")]
    fn zero_depth_panics() {
        let _ = TractionLayer::new(0, TractionSide::Low, 0.0, 0.0, [1.0, 0.0, 0.0]);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::*;

    // The local point lies in both layers; the second matching point is a ghost.
    fn evaluate(force: &mut [[Real; 3]; 2], scale: f64) -> (usize, [f64; 3]) {
        let layers = [
            TractionLayer::new(0, TractionSide::Low, 0.0, 1.0, [4.0, 0.0, 0.0]),
            TractionLayer::new(1, TractionSide::Low, 0.0, 1.0, [0.0, -8.0, 0.0]),
        ];
        apply_traction_layers(force, &[[0.5; 3]; 2], &[0.5; 2], 1, &layers, scale)
    }

    #[test]
    fn ramp_to_zero_preserves_matches_without_adding_force() {
        let mut force = [[0.0; 3]; 2];
        evaluate(&mut force, 1.0);
        let before = force;
        let (matches, net) = evaluate(&mut force, 0.0);
        assert_eq!(force, before);
        assert_eq!(net, [0.0; 3]);
        assert_eq!(matches, 2);
    }

    #[test]
    fn nonzero_scale_counts_both_layers_and_skips_ghost() {
        let mut force = [[0.0; 3]; 2];
        let (matches, net) = evaluate(&mut force, 0.5);
        assert_eq!(matches, 2);
        assert_eq!(net, [1.0, -2.0, 0.0]);
        assert_eq!(force, [[1.0, -2.0, 0.0], [0.0; 3]]);
    }

    #[test]
    fn system_distinguishes_zero_scale_from_disabled_at_high_face_boundaries() {
        let mut atoms = Atom::new();
        let mut registry = AtomDataRegistry::new();
        registry.register_for_atoms(PeriAtom::new(), &atoms).unwrap();
        // High layer [1, 2] includes both endpoints, but neither exterior point.
        for (i, x) in [0.5, 1.0, 2.0, 2.5].into_iter().enumerate() {
            soil_core::ParticleStore::new(&mut atoms, &registry)
                .push_default_local((i + 1) as u64)
                .unwrap();
            let mut pd = registry.expect_mut::<PeriAtom>("traction test");
            pd.ref_pos[i] = [x, 0.0, 0.0];
            pd.volume[i] = 0.5;
            atoms.force[i] = [3.0; 3];
        }
        let cfg = TractionLayerConfig::single(TractionLayer::normal_pressure(
            0, TractionSide::High, 2.0, 1.0, 4.0,
        ));
        let mut app = App::new();
        app.add_resource(atoms);
        app.add_resource(registry);
        app.add_plugins(TractionLayerPlugin::new(cfg));
        app.organize_systems();
        for (enabled, scale, count, net) in [
            (true, 1.0, 2, -4.0),
            (false, 1.0, 0, 0.0),
            (true, 0.0, 2, 0.0),
        ] {
            {
                let mut resource = app
                    .get_mut_resource(std::any::TypeId::of::<TractionLayerState>())
                    .unwrap()
                    .borrow_mut();
                let state = resource.downcast_mut::<TractionLayerState>().unwrap();
                state.enabled = enabled;
                state.scale = scale;
            }
            app.run();
            let state = app.get_resource_ref::<TractionLayerState>().unwrap();
            assert_eq!(
                state.last_applied_points, count,
                "enabled={enabled}, scale={scale}"
            );
            assert_eq!(state.last_net_force, [net, 0.0, 0.0]);
            let atoms = app.get_resource_ref::<Atom>().unwrap();
            for (i, fx) in [3.0, 1.0, 1.0, 3.0].into_iter().enumerate() {
                assert_eq!(atoms.force[i], [fx, 3.0, 3.0]);
            }
        }
    }
}
