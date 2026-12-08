//! 3-D orthotropic bond-based peridynamic heat conduction.
//!
//! Extends the isotropic `1 / |xi|` bond-based thermal diffusion kernel in
//! [`crate::kernel`] to three-dimensional orthotropic media with positive
//! principal thermal conductivities `k = [k_1, k_2, k_3]` along either the
//! global Cartesian axes `(x, y, z)` or an arbitrary per-point right-handed
//! orthonormal material frame [`OrthoFrame`] built from `(d1, d2)`.
//! Optional per-axis temperature-dependent conductivity laws
//! ([`OrthotropicConductivityLaw`], wrapping `[ConductivityLaw; 3]`) evaluate
//! `k_a(T)` independently along each principal material axis.
//!
//! # Directional micro-conductivity
//!
//! For a bond vector `xi = x_j - x_i` with unit direction `n = xi / |xi|` and
//! horizon `delta > 0`, the strictly positive ellipsoidal directional
//! micro-conductivity is
//!
//! ```text
//! kappa(n; k, delta) = (6 / (pi * delta^4 * sqrt(k_x * k_y * k_z)))
//!                    * (n_x^2 / k_x + n_y^2 / k_y + n_z^2 / k_z)^(-5/2)
//! ```
//!
//! Integrating `kappa(n) * (xi_a^2 / |xi|)` over the spherical 3-D horizon
//! `H_delta = { |xi| <= delta }` yields `2 * k_a` for every axis `a in {0, 1, 2}`
//! and zero for all cross-derivatives `xi_a * xi_b` (`a != b`), reproducing the
//! classical orthotropic conduction operator
//!
//! ```text
//! div(K grad T) = k_x * d^2T/dx^2 + k_y * d^2T/dy^2 + k_z * d^2T/dz^2
//! ```
//!
//! for arbitrary positive anisotropy ratios without ever producing negative
//! bond micro-conductivities. In the isotropic limit `k_x = k_y = k_z = k`,
//! `kappa(n)` reduces identically to [`crate::kernel::micro_conductivity`]
//! (`6 * k / (pi * delta^4)`).
//!
//! # Pairwise symmetry and surface correction
//!
//! For spatially varying orthotropic conductivities `k_i` and `k_j`, the
//! pairwise bond micro-conductivity uses the harmonic mean of the endpoint
//! directional values ([`ortho_pair_micro_conductivity`]), preserving exact
//! pairwise flux antisymmetry (`V_i q_ij = -V_j q_ji`) and discrete thermal
//! energy conservation. Axis-wise surface correction
//! ([`ortho_correction_factors`]) evaluates the quadratic probes `T(x) = x_a^2`
//! with the directional kernel and pairs endpoint factors symmetrically via
//! [`crate::boundary::bond_correction`].
//!
//! Primary sources: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
//! thermal diffusion", *J. Comput. Phys.* 265, 71-96,
//! doi:10.1016/j.jcp.2014.01.027; Bobaru, F. & Duangpanya, M. (2010), "The
//! peridynamic formulation for transient heat conduction", *Int. J. Heat Mass
//! Transf.* 53(19-20), 4047-4059, doi:10.1016/j.ijheatmasstransfer.2010.05.024;
//! Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and Its Applications*,
//! Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3; Patankar, S. V. (1980),
//! *Numerical Heat Transfer and Fluid Flow*, Hemisphere/McGraw-Hill,
//! Section 4.2-3 (harmonic mean).

use std::f64::consts::PI;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use crate::boundary::{bond_correction, solve_moment_correction_factors};
use crate::kernel::{harmonic_conductivity, pair_rate, ConductivityLaw};

/// Principal 3-D orthotropic thermal conductivities `[k_x, k_y, k_z]` [W/(m*K)]
/// aligned with the Cartesian coordinate axes `(x, y, z)`.
///
/// Deserializes from TOML either as a 3-element array (`conductivity_ortho = [4.0, 2.0, 1.0]`)
/// or as a table (`[peri_thermal.conductivity_ortho]` with `kx`, `ky`, `kz` fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthotropicConductivity {
    /// Principal thermal conductivity along the x-axis `k_x > 0` [W/(m*K)].
    pub kx: f64,
    /// Principal thermal conductivity along the y-axis `k_y > 0` [W/(m*K)].
    pub ky: f64,
    /// Principal thermal conductivity along the z-axis `k_z > 0` [W/(m*K)].
    pub kz: f64,
}

impl OrthotropicConductivity {
    /// Constructs a validated [`OrthotropicConductivity`] with strictly
    /// positive, finite principal conductivities.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn new(kx: f64, ky: f64, kz: f64) -> Self {
        let val = Self { kx, ky, kz };
        val.validate();
        val
    }

    /// Constructs a validated [`OrthotropicConductivity`] from `[kx, ky, kz]`.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn from_array(k: [f64; 3]) -> Self {
        Self::new(k[0], k[1], k[2])
    }

    /// Returns the principal conductivities as `[kx, ky, kz]`.
    #[inline]
    pub const fn as_array(self) -> [f64; 3] {
        [self.kx, self.ky, self.kz]
    }

    /// Returns the arithmetic mean `(kx + ky + kz) / 3`.
    #[inline]
    pub fn mean(self) -> f64 {
        (self.kx + self.ky + self.kz) / 3.0
    }

    /// Validates that all three principal conductivities are strictly positive
    /// and finite.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn validate(self) {
        validate_ortho_k([self.kx, self.ky, self.kz]);
    }
}

impl<'de> Deserialize<'de> for OrthotropicConductivity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrthoVisitor;

        impl<'de> Visitor<'de> for OrthoVisitor {
            type Value = OrthotropicConductivity;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a 3-element array [kx, ky, kz] or table { kx, ky, kz }")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let kx: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let ky: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let kz: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(4, &self));
                }
                if !(kx > 0.0 && kx.is_finite() && ky > 0.0 && ky.is_finite() && kz > 0.0 && kz.is_finite()) {
                    return Err(de::Error::custom(format!(
                        "orthotropic conductivities must be strictly positive and finite, got [{kx}, {ky}, {kz}]"
                    )));
                }
                Ok(OrthotropicConductivity { kx, ky, kz })
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut kx = None;
                let mut ky = None;
                let mut kz = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "kx" => {
                            if kx.is_some() {
                                return Err(de::Error::duplicate_field("kx"));
                            }
                            kx = Some(map.next_value::<f64>()?);
                        }
                        "ky" => {
                            if ky.is_some() {
                                return Err(de::Error::duplicate_field("ky"));
                            }
                            ky = Some(map.next_value::<f64>()?);
                        }
                        "kz" => {
                            if kz.is_some() {
                                return Err(de::Error::duplicate_field("kz"));
                            }
                            kz = Some(map.next_value::<f64>()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(other, &["kx", "ky", "kz"]));
                        }
                    }
                }
                let kx = kx.ok_or_else(|| de::Error::missing_field("kx"))?;
                let ky = ky.ok_or_else(|| de::Error::missing_field("ky"))?;
                let kz = kz.ok_or_else(|| de::Error::missing_field("kz"))?;
                if !(kx > 0.0 && kx.is_finite() && ky > 0.0 && ky.is_finite() && kz > 0.0 && kz.is_finite()) {
                    return Err(de::Error::custom(format!(
                        "orthotropic conductivities must be strictly positive and finite, got [{kx}, {ky}, {kz}]"
                    )));
                }
                Ok(OrthotropicConductivity { kx, ky, kz })
            }
        }

        deserializer.deserialize_any(OrthoVisitor)
    }
}

/// Validates that all three orthotropic principal conductivities are strictly
/// positive and finite.
#[inline]
pub(crate) fn validate_ortho_k(k: [f64; 3]) {
    for (axis, &ka) in k.iter().enumerate() {
        assert!(
            ka > 0.0 && ka.is_finite(),
            "orthotropic conductivity k[{axis}] must be strictly positive and finite, got {ka}"
        );
    }
}

/// Per-axis temperature-dependent orthotropic thermal conductivity laws
/// `[k_1(T), k_2(T), k_3(T)]` [W/(m*K)] along the three principal material axes.
///
/// Deserializes from TOML either as a 3-element array of [`ConductivityLaw`]
/// entries (`[[peri_thermal.conductivity_ortho_law]]` or inline array) or as a
/// table with named axis subtables `{ kx, ky, kz }` or `{ k1, k2, k3 }`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrthotropicConductivityLaw {
    /// Temperature-dependent conductivity laws `[k_1(T), k_2(T), k_3(T)]`
    /// along the three principal material axes.
    pub laws: [ConductivityLaw; 3],
}

impl OrthotropicConductivityLaw {
    /// Constructs an [`OrthotropicConductivityLaw`] from three per-axis laws.
    pub fn new(laws: [ConductivityLaw; 3]) -> Self {
        Self { laws }
    }

    /// Returns the underlying `[ConductivityLaw; 3]` slice reference.
    #[inline]
    pub fn as_array(&self) -> &[ConductivityLaw; 3] {
        &self.laws
    }

    /// Evaluates `[k_1(temp), k_2(temp), k_3(temp)]` [W/(m*K)] at temperature
    /// `temp` \[K\], validating that all three principal conductivities are
    /// strictly positive and finite.
    ///
    /// # Panics
    ///
    /// Panics if `temp` is non-finite, any underlying [`ConductivityLaw`] is
    /// invalid, or any evaluated principal conductivity is `<= 0.0` or
    /// non-finite.
    #[inline]
    pub fn eval(&self, temp: f64) -> [f64; 3] {
        let k = [
            self.laws[0].eval(temp),
            self.laws[1].eval(temp),
            self.laws[2].eval(temp),
        ];
        validate_ortho_k(k);
        k
    }
}

impl<'de> Deserialize<'de> for OrthotropicConductivityLaw {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrthoLawVisitor;

        impl<'de> Visitor<'de> for OrthoLawVisitor {
            type Value = OrthotropicConductivityLaw;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str(
                    "a 3-element array [law1, law2, law3] or table { kx, ky, kz } / { k1, k2, k3 }",
                )
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let l0: ConductivityLaw = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let l1: ConductivityLaw = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let l2: ConductivityLaw = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(4, &self));
                }
                Ok(OrthotropicConductivityLaw { laws: [l0, l1, l2] })
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut l0: Option<ConductivityLaw> = None;
                let mut l1: Option<ConductivityLaw> = None;
                let mut l2: Option<ConductivityLaw> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "kx" | "k1" => {
                            if l0.is_some() {
                                return Err(de::Error::duplicate_field("kx/k1"));
                            }
                            l0 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        "ky" | "k2" => {
                            if l1.is_some() {
                                return Err(de::Error::duplicate_field("ky/k2"));
                            }
                            l1 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        "kz" | "k3" => {
                            if l2.is_some() {
                                return Err(de::Error::duplicate_field("kz/k3"));
                            }
                            l2 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(
                                other,
                                &["kx", "ky", "kz", "k1", "k2", "k3"],
                            ));
                        }
                    }
                }
                let l0 = l0.ok_or_else(|| de::Error::missing_field("kx/k1"))?;
                let l1 = l1.ok_or_else(|| de::Error::missing_field("ky/k2"))?;
                let l2 = l2.ok_or_else(|| de::Error::missing_field("kz/k3"))?;
                Ok(OrthotropicConductivityLaw { laws: [l0, l1, l2] })
            }
        }

        deserializer.deserialize_any(OrthoLawVisitor)
    }
}

/// Updates per-point orthotropic principal conductivities
/// `conductivities_ortho[0..nlocal]` in place from `temperatures[0..nlocal]`
/// using per-axis conductivity laws `laws = [k_1(T), k_2(T), k_3(T)]`.
///
/// Uses a flat, allocation-free SoA loop suitable for future GPU porting.
pub fn update_ortho_conductivity_from_temperature(
    temperatures: &[f64],
    conductivities_ortho: &mut [[f64; 3]],
    nlocal: usize,
    laws: &[ConductivityLaw; 3],
) {
    assert!(
        temperatures.len() >= nlocal && conductivities_ortho.len() >= nlocal,
        "slice lengths ({}, {}) must be >= nlocal ({nlocal})",
        temperatures.len(),
        conductivities_ortho.len()
    );
    for i in 0..nlocal {
        let t = temperatures[i];
        let k = [laws[0].eval(t), laws[1].eval(t), laws[2].eval(t)];
        validate_ortho_k(k);
        conductivities_ortho[i] = k;
    }
}

/// Updates per-point orthotropic principal conductivities
/// `conductivities_ortho[0..nlocal]` in place from `temperatures[0..nlocal]`
/// using per-material orthotropic conductivity laws indexed by `atom_types[i]`,
/// falling back to `fallback` when `atom_types[i]` is out of range of `laws`.
///
/// Points whose resolved material entry is `None` are left untouched,
/// preserving manually initialized heterogeneous orthotropic conductivities.
///
/// Uses a flat, allocation-free SoA loop suitable for future GPU porting.
pub fn update_ortho_conductivity_from_temperature_by_type(
    atom_types: &[u32],
    temperatures: &[f64],
    conductivities_ortho: &mut [[f64; 3]],
    nlocal: usize,
    laws: &[Option<OrthotropicConductivityLaw>],
    fallback: Option<&OrthotropicConductivityLaw>,
) {
    assert!(
        atom_types.len() >= nlocal
            && temperatures.len() >= nlocal
            && conductivities_ortho.len() >= nlocal,
        "slice lengths ({}, {}, {}) must be >= nlocal ({nlocal})",
        atom_types.len(),
        temperatures.len(),
        conductivities_ortho.len()
    );
    for i in 0..nlocal {
        let mat_idx = atom_types[i] as usize;
        let law_opt = if mat_idx < laws.len() {
            laws[mat_idx].as_ref()
        } else {
            fallback
        };
        if let Some(law) = law_opt {
            conductivities_ortho[i] = law.eval(temperatures[i]);
        }
    }
}

/// Right-handed 3-D orthonormal material frame `[e1, e2, e3]` constructed from
/// two non-collinear direction vectors `(d1, d2)`.
///
/// A vector `v_global` in Cartesian coordinates transforms to local material
/// coordinates via `v_local = [v . e1, v . e2, v . e3]` ([`Self::to_local`]),
/// and the global symmetric conductivity tensor is
/// `K = k_1 * (e1 x e1) + k_2 * (e2 x e2) + k_3 * (e3 x e3)`
/// ([`Self::conductivity_tensor`]).
///
/// Deserializes from TOML as a table `{ d1 = [..], d2 = [..] }` and
/// orthonormalizes `(d1, d2)` via Gram-Schmidt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthoFrame {
    /// First orthonormal principal material axis `e1` (unit vector).
    pub e1: [f64; 3],
    /// Second orthonormal principal material axis `e2` (unit vector, orthogonal to `e1`).
    pub e2: [f64; 3],
    /// Third orthonormal principal material axis `e3 = e1 x e2` (right-handed unit vector).
    pub e3: [f64; 3],
}

impl Default for OrthoFrame {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl OrthoFrame {
    /// Canonical Cartesian material frame (`e1 = x`, `e2 = y`, `e3 = z`).
    pub const IDENTITY: Self = Self {
        e1: [1.0, 0.0, 0.0],
        e2: [0.0, 1.0, 0.0],
        e3: [0.0, 0.0, 1.0],
    };

    /// Constructs a right-handed orthonormal material frame from two finite,
    /// non-collinear direction vectors `(d1, d2)` via Gram-Schmidt
    /// orthonormalization, returning `Err` if either vector is zero,
    /// non-finite, or collinear.
    pub fn try_from_axes(d1: [f64; 3], d2: [f64; 3]) -> Result<Self, String> {
        for (name, v) in [("d1", d1), ("d2", d2)] {
            if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
                return Err(format!("material frame axis {name} must be finite, got {v:?}"));
            }
        }
        let n1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
        if !(n1_sq > 0.0 && n1_sq.is_finite()) {
            return Err(format!("material frame axis d1 must be non-zero, got {d1:?}"));
        }
        let inv_n1 = 1.0 / n1_sq.sqrt();
        let e1 = [d1[0] * inv_n1, d1[1] * inv_n1, d1[2] * inv_n1];

        let n2_sq = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
        if !(n2_sq > 0.0 && n2_sq.is_finite()) {
            return Err(format!("material frame axis d2 must be non-zero, got {d2:?}"));
        }
        let dot12 = d2[0] * e1[0] + d2[1] * e1[1] + d2[2] * e1[2];
        let u2 = [
            d2[0] - dot12 * e1[0],
            d2[1] - dot12 * e1[1],
            d2[2] - dot12 * e1[2],
        ];
        let u2_sq = u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2];
        if !(u2_sq > 1e-24 * n2_sq && u2_sq.is_finite()) {
            return Err(format!(
                "material frame axes d1={d1:?} and d2={d2:?} must be non-collinear"
            ));
        }
        let inv_u2 = 1.0 / u2_sq.sqrt();
        let e2 = [u2[0] * inv_u2, u2[1] * inv_u2, u2[2] * inv_u2];
        let e3 = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        Ok(Self { e1, e2, e3 })
    }

    /// Constructs a right-handed orthonormal material frame from two finite,
    /// non-collinear direction vectors `(d1, d2)`.
    ///
    /// # Panics
    ///
    /// Panics if either vector is zero, non-finite, or collinear.
    #[inline]
    pub fn from_axes(d1: [f64; 3], d2: [f64; 3]) -> Self {
        Self::try_from_axes(d1, d2).unwrap_or_else(|msg| panic!("{msg}"))
    }

    /// Constructs a frame rotated by `angle_rad` \[rad\] counterclockwise
    /// about the global `z`-axis.
    #[inline]
    pub fn from_z_rotation(angle_rad: f64) -> Self {
        assert!(
            angle_rad.is_finite(),
            "rotation angle must be finite, got {angle_rad}"
        );
        let (s, c) = angle_rad.sin_cos();
        Self {
            e1: [c, s, 0.0],
            e2: [-s, c, 0.0],
            e3: [0.0, 0.0, 1.0],
        }
    }

    /// Constructs a frame by rotating the canonical Cartesian basis by
    /// `angle_rad` \[rad\] about the non-zero axis vector `axis` via Rodrigues'
    /// rotation formula.
    ///
    /// # Panics
    ///
    /// Panics if `axis` is zero or non-finite, or if `angle_rad` is non-finite.
    pub fn from_axis_angle(axis: [f64; 3], angle_rad: f64) -> Self {
        assert!(
            angle_rad.is_finite(),
            "rotation angle must be finite, got {angle_rad}"
        );
        let norm_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        assert!(
            norm_sq > 0.0 && norm_sq.is_finite(),
            "rotation axis must have positive finite norm, got {axis:?}"
        );
        let inv_n = 1.0 / norm_sq.sqrt();
        let u = [axis[0] * inv_n, axis[1] * inv_n, axis[2] * inv_n];
        let (s, c) = angle_rad.sin_cos();
        let omc = 1.0 - c;
        let rot = |v: [f64; 3]| -> [f64; 3] {
            let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            [
                v[0] * c + cross[0] * s + u[0] * dot * omc,
                v[1] * c + cross[1] * s + u[1] * dot * omc,
                v[2] * c + cross[2] * s + u[2] * dot * omc,
            ]
        };
        Self::from_axes(rot([1.0, 0.0, 0.0]), rot([0.0, 1.0, 0.0]))
    }

    /// Returns the stored orthonormal pair `(e1, e2)`.
    #[inline]
    pub const fn d1_d2(&self) -> ([f64; 3], [f64; 3]) {
        (self.e1, self.e2)
    }

    /// Transforms a global Cartesian vector `v` into the local material frame:
    /// `v_local = [v . e1, v . e2, v . e3]`.
    #[inline]
    pub fn to_local(&self, v: [f64; 3]) -> [f64; 3] {
        [
            v[0] * self.e1[0] + v[1] * self.e1[1] + v[2] * self.e1[2],
            v[0] * self.e2[0] + v[1] * self.e2[1] + v[2] * self.e2[2],
            v[0] * self.e3[0] + v[1] * self.e3[1] + v[2] * self.e3[2],
        ]
    }

    /// Transforms a local material-frame vector `v_loc` into global Cartesian
    /// coordinates: `v_global = v_loc[0] * e1 + v_loc[1] * e2 + v_loc[2] * e3`.
    #[inline]
    pub fn to_global(&self, v_loc: [f64; 3]) -> [f64; 3] {
        [
            v_loc[0] * self.e1[0] + v_loc[1] * self.e2[0] + v_loc[2] * self.e3[0],
            v_loc[0] * self.e1[1] + v_loc[1] * self.e2[1] + v_loc[2] * self.e3[1],
            v_loc[0] * self.e1[2] + v_loc[1] * self.e2[2] + v_loc[2] * self.e3[2],
        ]
    }

    /// Returns the symmetric global 3x3 thermal conductivity tensor
    /// `K = R * diag(k_1, k_2, k_3) * R^T` [W/(m*K)].
    pub fn conductivity_tensor(&self, k: [f64; 3]) -> [[f64; 3]; 3] {
        validate_ortho_k(k);
        let axes = [self.e1, self.e2, self.e3];
        let mut tensor = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let mut sum = 0.0_f64;
                for m in 0..3 {
                    sum += k[m] * axes[m][a] * axes[m][b];
                }
                tensor[a][b] = sum;
            }
        }
        tensor
    }
}

impl<'de> Deserialize<'de> for OrthoFrame {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawFrame {
            d1: [f64; 3],
            d2: [f64; 3],
        }
        let raw = RawFrame::deserialize(deserializer)?;
        OrthoFrame::try_from_axes(raw.d1, raw.d2).map_err(de::Error::custom)
    }
}

/// Computes the 3-D orthotropic directional bond micro-conductivity
/// `kappa(xi; k, delta)` for bond vector `xi` and principal conductivities
/// `k = [k_x, k_y, k_z]`.
///
/// Formula (with unit bond direction `n = xi / |xi|`):
///
/// ```text
/// kappa(n; k, delta) = (6 / (pi * delta^4 * sqrt(k_x * k_y * k_z)))
///                    * (n_x^2 / k_x + n_y^2 / k_y + n_z^2 / k_z)^(-5/2)
/// ```
///
/// Properties:
/// - Strictly positive for all `k_a > 0` and any non-zero `xi`.
/// - Even in bond direction: `kappa(-xi) = kappa(xi)`.
/// - Homogeneous of degree 1 in `k`: `kappa(s * k, delta, xi) = s * kappa(k, delta, xi)`.
/// - Reduces identically to `6 * k0 / (pi * delta^4)` when `k = [k0, k0, k0]`.
/// - Continuous spherical horizon integral of `kappa(xi) * xi_a^2 / |xi|` equals
///   `2 * k_a` for every axis `a in {0, 1, 2}` and zero for all cross terms.
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `!delta.is_finite()`, any `k[a] <= 0.0` or
/// non-finite, or `xi` has zero or non-finite norm.
#[inline]
pub fn ortho_micro_conductivity(k: [f64; 3], delta: f64, xi: [f64; 3]) -> f64 {
    assert!(
        delta > 0.0 && delta.is_finite(),
        "horizon delta must be positive and finite, got {delta}"
    );
    validate_ortho_k(k);

    let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    assert!(
        norm_sq > 0.0 && norm_sq.is_finite(),
        "bond vector xi must have positive finite norm, got {xi:?}"
    );

    // Normalize k by k_scale = max(kx, ky, kz) to prevent intermediate
    // overflow/underflow while preserving exact degree-1 homogeneity in k.
    let k_scale = k[0].max(k[1]).max(k[2]);
    let rx = k[0] / k_scale;
    let ry = k[1] / k_scale;
    let rz = k[2] / k_scale;

    let inv_norm_sq = 1.0 / norm_sq;
    let nx2 = xi[0] * xi[0] * inv_norm_sq;
    let ny2 = xi[1] * xi[1] * inv_norm_sq;
    let nz2 = xi[2] * xi[2] * inv_norm_sq;

    let q = nx2 / rx + ny2 / ry + nz2 / rz;
    let q_inv = 1.0 / q;
    let q_inv_5_2 = q_inv * q_inv * q_inv.sqrt();
    let det_r_sqrt = (rx * ry * rz).sqrt();

    let d2 = delta * delta;
    let pref = (6.0 * k_scale) / (PI * d2 * d2 * det_r_sqrt);
    pref * q_inv_5_2
}

/// Computes the symmetric pairwise 3-D orthotropic bond micro-conductivity
/// between points `i` and `j` via the harmonic mean of their directional
/// micro-conductivities.
///
/// Formula:
///
/// ```text
/// kappa_ij = harmonic_conductivity(
///     ortho_micro_conductivity(k_i, delta, xi),
///     ortho_micro_conductivity(k_j, delta, xi),
/// )
/// ```
///
/// Symmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`, preserving exact
/// pairwise heat-flux antisymmetry and discrete thermal energy conservation.
#[inline]
pub fn ortho_pair_micro_conductivity(
    k_i: [f64; 3],
    k_j: [f64; 3],
    delta: f64,
    xi: [f64; 3],
) -> f64 {
    let kappa_i = ortho_micro_conductivity(k_i, delta, xi);
    let kappa_j = ortho_micro_conductivity(k_j, delta, xi);
    harmonic_conductivity(kappa_i, kappa_j)
}

/// Computes axis-wise orthotropic surface correction factors `[f_x, f_y, f_z]`
/// for a point's reference family.
///
/// Each entry in `family` is `(xi, vol_j)`, where `xi = x_j - x_i` is the bond
/// vector and `vol_j` is the neighbor volume.
///
/// For each axis `a in {0, 1, 2}`, the quadratic test field `T(x) = x_a^2` has
/// classical orthotropic conduction rate `div(K grad T) = 2 * k[a]`. Because
/// [`crate::boundary::bond_correction`] scales each bond by the directional
/// quadratic form `g(xi) = sum_b (xi[b]^2 / |xi|^2) * f[b]`, the discrete
/// nonlocal rate along axis `a` couples all three correction factors through
/// the symmetric 3x3 fourth-moment matrix:
///
/// ```text
/// sum_{b=0..3} M[a][b] * f[b] = 2 * k[a]
/// M[a][b] = sum_{(xi, vol_j) in family, |xi| > 0}
///     ortho_micro_conductivity(k, delta, xi) * (xi[a]^2 * xi[b]^2 / |xi|^3) * vol_j
/// ```
///
/// Solving this coupled 3x3 system recovers exact principal conductivities
/// `[k_x, k_y, k_z]` on interior cubic lattices even at low horizon ratios
/// (e.g. `m = 2.015`) where uncoupled `2 * k[a] / rate[a]` exhibits cross-axis
/// quadrature bias. Because `ortho_micro_conductivity` is homogeneous of degree
/// 1 in `k`, the factors depend only on the conductivity ratios `k_x : k_y : k_z`
/// and the family geometry, and reduce identically to
/// [`crate::boundary::correction_factors`] in the isotropic limit `k_x = k_y = k_z`.
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `!delta.is_finite()`, or any `k[a] <= 0.0` or
/// non-finite.
pub fn ortho_correction_factors(
    k: [f64; 3],
    delta: f64,
    family: &[([f64; 3], f64)],
) -> [f64; 3] {
    ortho_correction_factors_in_frame(k, &OrthoFrame::IDENTITY, delta, family)
}

/// Evaluates the pairwise 3-D orthotropic heat flow density `[W/m^6]` between
/// points `i` and `j`.
///
/// Formula:
///
/// ```text
/// f_h(i, j) = kappa_eff * (t_j - t_i) / |xi|
/// ```
///
/// where `kappa_eff = ortho_pair_micro_conductivity(k_i, k_j, delta, xi)`
/// multiplied by [`bond_correction`]`(f_i, f_j, xi)` when `surface_correction`
/// is `true`. Antisymmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ortho_bond_heat_rate(
    t_i: f64,
    t_j: f64,
    k_i: [f64; 3],
    k_j: [f64; 3],
    f_i: [f64; 3],
    f_j: [f64; 3],
    delta: f64,
    xi: [f64; 3],
    surface_correction: bool,
) -> f64 {
    let xi_len = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
    let mut kappa_eff = ortho_pair_micro_conductivity(k_i, k_j, delta, xi);
    if surface_correction {
        kappa_eff *= bond_correction(f_i, f_j, xi);
    }
    pair_rate(kappa_eff, t_i, t_j, xi_len)
}

/// Neighbor bond data for standalone evaluation of [`ortho_heat_rate_density`]
/// and [`ortho_stable_dt`].
#[derive(Clone, Copy, Debug)]
pub struct OrthoNeighbor {
    /// Neighbor temperature `T_j` \[K\].
    pub t_j: f64,
    /// Neighbor principal orthotropic conductivities `[k_x, k_y, k_z]` [W/(m*K)].
    pub k_j: [f64; 3],
    /// Neighbor axis-wise surface correction factors `[f_x, f_y, f_z]`.
    pub f_j: [f64; 3],
    /// Bond vector `xi = x_j - x_i` \[m\].
    pub xi: [f64; 3],
    /// Neighbor volume `V_j` \[m^3\].
    pub vol_j: f64,
}

/// Evaluates the 3-D orthotropic volumetric heat rate density `[W/m^3]` at
/// point `i` by summing pairwise orthotropic bond heat exchanges over `family`.
pub fn ortho_heat_rate_density(
    t_i: f64,
    k_i: [f64; 3],
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoNeighbor],
) -> f64 {
    let mut sum = 0.0_f64;
    for nb in family {
        sum += ortho_bond_heat_rate(
            t_i,
            nb.t_j,
            k_i,
            nb.k_j,
            f_i,
            nb.f_j,
            delta,
            nb.xi,
            surface_correction,
        ) * nb.vol_j;
    }
    sum
}

/// Computes the explicit forward-Euler stable time-step bound `[s]` at a point
/// for 3-D orthotropic heat conduction.
///
/// Formula:
///
/// ```text
/// dt_max = rho_c / sum_j (kappa_eff(i, j) * vol_j / |xi_ij|)
/// ```
///
/// Returns `f64::INFINITY` if `family` is empty.
///
/// # Panics
///
/// Panics if `rho_c <= 0.0`, `!rho_c.is_finite()`, or any neighbor volume is
/// negative or non-finite.
pub fn ortho_stable_dt(
    rho_c: f64,
    k_i: [f64; 3],
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoNeighbor],
) -> f64 {
    assert!(
        rho_c > 0.0 && rho_c.is_finite(),
        "volumetric heat capacity rho_c must be positive and finite, got {rho_c}"
    );
    let mut denom = 0.0_f64;
    for nb in family {
        assert!(
            nb.vol_j >= 0.0 && nb.vol_j.is_finite(),
            "neighbor volume must be non-negative and finite, got {}",
            nb.vol_j
        );
        let xi_len = (nb.xi[0] * nb.xi[0] + nb.xi[1] * nb.xi[1] + nb.xi[2] * nb.xi[2]).sqrt();
        let mut kappa_eff = ortho_pair_micro_conductivity(k_i, nb.k_j, delta, nb.xi);
        if surface_correction {
            kappa_eff *= bond_correction(f_i, nb.f_j, nb.xi);
        }
        denom += kappa_eff * nb.vol_j / xi_len;
    }
    if denom == 0.0 {
        f64::INFINITY
    } else {
        rho_c / denom
    }
}

/// Probes the discrete realized principal conductivities `[k_x_eff, k_y_eff, k_z_eff]`
/// of a uniform orthotropic family by evaluating the quadratic fields `T(x) = x_a^2`
/// (`a = 0, 1, 2`) and dividing each resulting heat rate by `2`.
pub fn ortho_effective_conductivity(
    k: [f64; 3],
    delta: f64,
    f_i: [f64; 3],
    surface_correction: bool,
    family: &[([f64; 3], f64)],
) -> [f64; 3] {
    let mut rates = [0.0_f64; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let mut kappa = ortho_micro_conductivity(k, delta, xi);
        if surface_correction {
            kappa *= bond_correction(f_i, f_i, xi);
        }
        let coeff = kappa * vol / dist;
        for a in 0..3 {
            rates[a] += coeff * xi[a] * xi[a];
        }
    }
    [0.5 * rates[0], 0.5 * rates[1], 0.5 * rates[2]]
}

/// Computes the 3-D orthotropic directional bond micro-conductivity
/// `kappa(xi; k, frame, delta)` for a bond vector `xi` in global Cartesian
/// coordinates and principal conductivities `k = [k_1, k_2, k_3]` aligned with
/// the local orthonormal material frame `frame = [e1, e2, e3]`.
///
/// Transforms `xi` into the material frame (`xi_loc = frame.to_local(xi)`) and
/// evaluates [`ortho_micro_conductivity`]`(k, delta, xi_loc)`. Reduces
/// identically to [`ortho_micro_conductivity`] when `frame == OrthoFrame::IDENTITY`.
#[inline]
pub fn ortho_micro_conductivity_in_frame(
    k: [f64; 3],
    frame: &OrthoFrame,
    delta: f64,
    xi: [f64; 3],
) -> f64 {
    ortho_micro_conductivity(k, delta, frame.to_local(xi))
}

/// Computes the symmetric pairwise 3-D orthotropic bond micro-conductivity
/// between points `i` and `j` with per-point principal conductivities
/// `(k_i, k_j)` and per-point orthonormal material frames `(frame_i, frame_j)`.
///
/// Uses the harmonic mean of the endpoint directional micro-conductivities:
///
/// ```text
/// kappa_ij = harmonic_conductivity(
///     ortho_micro_conductivity_in_frame(k_i, frame_i, delta, xi),
///     ortho_micro_conductivity_in_frame(k_j, frame_j, delta, xi),
/// )
/// ```
///
/// Symmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`, preserving exact
/// pairwise heat-flux antisymmetry and discrete thermal energy conservation
/// even when both `k` and the material frame vary from point to point.
#[inline]
pub fn ortho_pair_micro_conductivity_in_frame(
    k_i: [f64; 3],
    frame_i: &OrthoFrame,
    k_j: [f64; 3],
    frame_j: &OrthoFrame,
    delta: f64,
    xi: [f64; 3],
) -> f64 {
    let kappa_i = ortho_micro_conductivity_in_frame(k_i, frame_i, delta, xi);
    let kappa_j = ortho_micro_conductivity_in_frame(k_j, frame_j, delta, xi);
    harmonic_conductivity(kappa_i, kappa_j)
}

/// Computes local-principal-axis orthotropic surface correction factors
/// `[f_1, f_2, f_3]` for a point with principal conductivities `k` and
/// orthonormal material frame `frame`.
///
/// For each local principal axis `a in {0, 1, 2}`, evaluates the coupled 3x3
/// fourth-moment linear system arising from the quadratic probes
/// `T(x) = (x . e_a)^2` (exact classical rate `div(K grad T) = 2 * k[a]`)
/// paired with the directional bond correction
/// `g(xi) = sum_b ((xi . e_b)^2 / |xi|^2) * f[b]` in
/// [`ortho_bond_correction_in_frame`]:
///
/// ```text
/// sum_{b=0..3} M[a][b] * f[b] = 2 * k[a]
/// M[a][b] = sum_{(xi, vol_j) in family, |xi| > 0}
///     ortho_micro_conductivity_in_frame(k, frame, delta, xi)
///     * ((xi . e_a)^2 * (xi . e_b)^2 / |xi|^3) * vol_j
/// ```
///
/// Inactive axes (zero nonlocal rate) return `1.0`. If the 3x3 system is
/// singular or produces a non-positive component (e.g. extreme anisotropy in
/// an oblique rotated frame on a coarse lattice), falls back to the strictly
/// positive uncoupled diagonal ratio `(2.0 * k[a]) / rate[a]`. Reduces
/// identically to [`ortho_correction_factors`] when
/// `frame == OrthoFrame::IDENTITY`.
pub fn ortho_correction_factors_in_frame(
    k: [f64; 3],
    frame: &OrthoFrame,
    delta: f64,
    family: &[([f64; 3], f64)],
) -> [f64; 3] {
    assert!(
        delta > 0.0 && delta.is_finite(),
        "horizon delta must be positive and finite, got {delta}"
    );
    validate_ortho_k(k);

    let mut rates = [0.0_f64; 3];
    let mut moment = [[0.0_f64; 3]; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let xi_loc = frame.to_local(xi);
        let kappa = ortho_micro_conductivity(k, delta, xi_loc);
        let coeff = kappa * vol / dist;
        let inv_norm_sq = 1.0 / norm_sq;
        let x2 = [
            xi_loc[0] * xi_loc[0],
            xi_loc[1] * xi_loc[1],
            xi_loc[2] * xi_loc[2],
        ];
        for a in 0..3 {
            let ca = coeff * x2[a];
            rates[a] += ca;
            let ca_n = ca * inv_norm_sq;
            for b in 0..3 {
                moment[a][b] += ca_n * x2[b];
            }
        }
    }

    solve_moment_correction_factors(moment, [2.0 * k[0], 2.0 * k[1], 2.0 * k[2]], rates)
}

/// Computes the symmetric pair-averaged directional surface correction factor
/// for a bond `xi = x_j - x_i` between endpoints with local-frame correction
/// factors `(f_i, f_j)` and orthonormal material frames `(frame_i, frame_j)`.
///
/// Formula (with unit bond direction `n = xi / |xi|`):
///
/// ```text
/// g_i = sum_a (n . e_{i,a})^2 * f_i[a]
/// g_j = sum_a (n . e_{j,a})^2 * f_j[a]
/// g_ij = 0.5 * (g_i + g_j)
/// ```
///
/// Symmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`, and reduces to
/// [`crate::boundary::bond_correction`] when both frames are
/// [`OrthoFrame::IDENTITY`].
#[inline]
pub fn ortho_bond_correction_in_frame(
    f_i: [f64; 3],
    frame_i: &OrthoFrame,
    f_j: [f64; 3],
    frame_j: &OrthoFrame,
    xi: [f64; 3],
) -> f64 {
    let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    if norm_sq == 0.0 {
        return 1.0;
    }
    let inv_norm_sq = 1.0 / norm_sq;
    let li = frame_i.to_local(xi);
    let lj = frame_j.to_local(xi);
    let g_i =
        (li[0] * li[0] * f_i[0] + li[1] * li[1] * f_i[1] + li[2] * li[2] * f_i[2]) * inv_norm_sq;
    let g_j =
        (lj[0] * lj[0] * f_j[0] + lj[1] * lj[1] * f_j[1] + lj[2] * lj[2] * f_j[2]) * inv_norm_sq;
    0.5 * (g_i + g_j)
}

/// Evaluates the pairwise 3-D rotated-frame orthotropic heat flow density
/// `[W/m^6]` between points `i` and `j`.
///
/// Antisymmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ortho_bond_heat_rate_in_frame(
    t_i: f64,
    t_j: f64,
    k_i: [f64; 3],
    frame_i: &OrthoFrame,
    k_j: [f64; 3],
    frame_j: &OrthoFrame,
    f_i: [f64; 3],
    f_j: [f64; 3],
    delta: f64,
    xi: [f64; 3],
    surface_correction: bool,
) -> f64 {
    let xi_len = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
    let mut kappa_eff =
        ortho_pair_micro_conductivity_in_frame(k_i, frame_i, k_j, frame_j, delta, xi);
    if surface_correction {
        kappa_eff *= ortho_bond_correction_in_frame(f_i, frame_i, f_j, frame_j, xi);
    }
    pair_rate(kappa_eff, t_i, t_j, xi_len)
}

/// Neighbor bond data for standalone evaluation of
/// [`ortho_heat_rate_density_in_frame`] and [`ortho_stable_dt_in_frame`].
#[derive(Clone, Copy, Debug)]
pub struct OrthoFrameNeighbor {
    /// Neighbor temperature `T_j` \[K\].
    pub t_j: f64,
    /// Neighbor principal orthotropic conductivities `[k_1, k_2, k_3]` [W/(m*K)].
    pub k_j: [f64; 3],
    /// Neighbor orthonormal material frame.
    pub frame_j: OrthoFrame,
    /// Neighbor local-frame surface correction factors `[f_1, f_2, f_3]`.
    pub f_j: [f64; 3],
    /// Global bond vector `xi = x_j - x_i` \[m\].
    pub xi: [f64; 3],
    /// Neighbor volume `V_j` \[m^3\].
    pub vol_j: f64,
}

/// Evaluates the 3-D rotated-frame orthotropic volumetric heat rate density
/// `[W/m^3]` at point `i` by summing pairwise orthotropic bond heat exchanges
/// over `family`.
pub fn ortho_heat_rate_density_in_frame(
    t_i: f64,
    k_i: [f64; 3],
    frame_i: &OrthoFrame,
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoFrameNeighbor],
) -> f64 {
    let mut sum = 0.0_f64;
    for nb in family {
        sum += ortho_bond_heat_rate_in_frame(
            t_i,
            nb.t_j,
            k_i,
            frame_i,
            nb.k_j,
            &nb.frame_j,
            f_i,
            nb.f_j,
            delta,
            nb.xi,
            surface_correction,
        ) * nb.vol_j;
    }
    sum
}

/// Computes the explicit forward-Euler stable time-step bound `[s]` at a point
/// for 3-D rotated-frame orthotropic heat conduction.
///
/// Returns `f64::INFINITY` if `family` is empty.
///
/// # Panics
///
/// Panics if `rho_c <= 0.0`, `!rho_c.is_finite()`, or any neighbor volume is
/// negative or non-finite.
pub fn ortho_stable_dt_in_frame(
    rho_c: f64,
    k_i: [f64; 3],
    frame_i: &OrthoFrame,
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoFrameNeighbor],
) -> f64 {
    assert!(
        rho_c > 0.0 && rho_c.is_finite(),
        "volumetric heat capacity rho_c must be positive and finite, got {rho_c}"
    );
    let mut denom = 0.0_f64;
    for nb in family {
        assert!(
            nb.vol_j >= 0.0 && nb.vol_j.is_finite(),
            "neighbor volume must be non-negative and finite, got {}",
            nb.vol_j
        );
        let xi_len = (nb.xi[0] * nb.xi[0] + nb.xi[1] * nb.xi[1] + nb.xi[2] * nb.xi[2]).sqrt();
        let mut kappa_eff =
            ortho_pair_micro_conductivity_in_frame(k_i, frame_i, nb.k_j, &nb.frame_j, delta, nb.xi);
        if surface_correction {
            kappa_eff *= ortho_bond_correction_in_frame(f_i, frame_i, nb.f_j, &nb.frame_j, nb.xi);
        }
        denom += kappa_eff * nb.vol_j / xi_len;
    }
    if denom == 0.0 {
        f64::INFINITY
    } else {
        rho_c / denom
    }
}

/// Probes the full 3x3 global effective thermal conductivity tensor
/// `K_eff[a][b] = 0.5 * sum_j kappa_eff(xi) * (xi_a * xi_b / |xi|) * vol_j`
/// of a uniform rotated orthotropic family, including off-diagonal components.
pub fn ortho_effective_conductivity_tensor(
    k: [f64; 3],
    frame: &OrthoFrame,
    delta: f64,
    f_i: [f64; 3],
    surface_correction: bool,
    family: &[([f64; 3], f64)],
) -> [[f64; 3]; 3] {
    let mut tensor = [[0.0_f64; 3]; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let mut kappa = ortho_micro_conductivity_in_frame(k, frame, delta, xi);
        if surface_correction {
            kappa *= ortho_bond_correction_in_frame(f_i, frame, f_i, frame, xi);
        }
        let coeff = 0.5 * kappa * vol / dist;
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b] += coeff * xi[a] * xi[b];
            }
        }
    }
    tensor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::correction_factors;
    use crate::kernel::{micro_conductivity, Dim};

    fn cubic_family_geom(dx: f64, m: i32) -> Vec<([f64; 3], f64)> {
        let delta = (m as f64) * dx;
        let vol = dx * dx * dx;
        let mut family = Vec::new();
        for ix in -m..=m {
            for iy in -m..=m {
                for iz in -m..=m {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                    if r <= delta + 1e-12 * dx {
                        family.push((xi, vol));
                    }
                }
            }
        }
        family
    }

    #[test]
    fn isotropic_limit_matches_kernel_micro_conductivity_and_correction() {
        let k0 = 3.7;
        let delta = 0.04;
        let expected_kappa = micro_conductivity(k0, delta, Dim::Three);

        let dirs = [
            [1.0, 0.0, 0.0],
            [0.0, -2.5, 0.0],
            [0.0, 0.0, 0.3],
            [1.0, 2.0, -3.0],
            [-0.4, 0.7, 0.9],
        ];
        for xi in dirs {
            let kap = ortho_micro_conductivity([k0, k0, k0], delta, xi);
            assert!(
                (kap - expected_kappa).abs() / expected_kappa < 1e-14,
                "isotropic ortho kappa {kap} != {expected_kappa} for xi={xi:?}"
            );
        }

        let family = cubic_family_geom(0.01, 3);
        let f_iso = correction_factors(k0, expected_kappa, &family);
        let f_ortho = ortho_correction_factors([k0, k0, k0], delta, &family);
        for a in 0..3 {
            assert!(
                (f_ortho[a] - f_iso[a]).abs() < 1e-14,
                "axis {a}: ortho={:?} vs iso={:?}",
                f_ortho,
                f_iso
            );
        }
    }

    #[test]
    fn ortho_micro_conductivity_symmetry_positivity_and_homogeneity() {
        let k = [12.0, 3.5, 0.8];
        let delta = 0.05;
        let xi = [0.02, -0.015, 0.03];
        let neg_xi = [-xi[0], -xi[1], -xi[2]];

        let kap = ortho_micro_conductivity(k, delta, xi);
        let kap_neg = ortho_micro_conductivity(k, delta, neg_xi);
        assert!(kap > 0.0 && kap.is_finite());
        assert!((kap - kap_neg).abs() / kap < 1e-15);

        // Degree-1 homogeneity in k.
        let s = 4.25;
        let kap_scaled = ortho_micro_conductivity([s * k[0], s * k[1], s * k[2]], delta, xi);
        assert!((kap_scaled - s * kap).abs() / (s * kap) < 1e-14);

        // Pairwise harmonic symmetry.
        let k2 = [2.0, 9.0, 1.5];
        let p_ij = ortho_pair_micro_conductivity(k, k2, delta, xi);
        let p_ji = ortho_pair_micro_conductivity(k2, k, delta, neg_xi);
        assert!((p_ij - p_ji).abs() / p_ij < 1e-15);
    }

    #[test]
    fn quadratic_and_cross_derivative_field_matches_classical_orthotropic_operator() {
        // For T(x, y, z) = c_x x^2 + c_y y^2 + c_z z^2 + c_xy x y + c_xz x z + c_yz y z,
        // the exact classical orthotropic operator div(K grad T) = 2*(k_x*c_x + k_y*c_y + k_z*c_z),
        // with zero contribution from all mixed cross terms.
        let dx = 0.01;
        let m = 20;
        let delta = (m as f64) * dx;
        let geom = cubic_family_geom(dx, m);
        let x0 = [0.25, -0.4, 0.15];
        let (cx, cy, cz) = (1.7, -0.9, 2.3);
        let (cxy, cxz, cyz) = (5.0, -3.5, 4.2);
        let field = |x: f64, y: f64, z: f64| {
            cx * x * x + cy * y * y + cz * z * z + cxy * x * y + cxz * x * z + cyz * y * z
        };
        let t_i = field(x0[0], x0[1], x0[2]);

        for k in [[4.0, 2.0, 1.0], [8.0, 8.0, 1.0], [10.0, 1.0, 1.0]] {
            let expected = 2.0 * (k[0] * cx + k[1] * cy + k[2] * cz);
            let family: Vec<OrthoNeighbor> = geom
                .iter()
                .map(|&(xi, vol_j)| OrthoNeighbor {
                    t_j: field(x0[0] + xi[0], x0[1] + xi[1], x0[2] + xi[2]),
                    k_j: k,
                    f_j: [1.0; 3],
                    xi,
                    vol_j,
                })
                .collect();
            let rate = ortho_heat_rate_density(t_i, k, [1.0; 3], delta, false, &family);
            let rel_err = (rate - expected).abs() / expected.abs();
            assert!(
                rel_err < 0.04,
                "k={k:?}: rate={rate}, expected={expected}, rel_err={rel_err:.4}"
            );

            // Pure cross-term field T = x*y + x*z + y*z must give zero heat rate.
            let cross_field = |x: f64, y: f64, z: f64| x * y + x * z + y * z;
            let t_cross_i = cross_field(x0[0], x0[1], x0[2]);
            let cross_family: Vec<OrthoNeighbor> = geom
                .iter()
                .map(|&(xi, vol_j)| OrthoNeighbor {
                    t_j: cross_field(x0[0] + xi[0], x0[1] + xi[1], x0[2] + xi[2]),
                    k_j: k,
                    f_j: [1.0; 3],
                    xi,
                    vol_j,
                })
                .collect();
            let cross_rate =
                ortho_heat_rate_density(t_cross_i, k, [1.0; 3], delta, false, &cross_family);
            assert!(
                cross_rate.abs() < 1e-11,
                "k={k:?}: cross-derivative rate should vanish, got {cross_rate:.3e}"
            );
        }
    }

    #[test]
    fn half_space_ortho_surface_correction_compensates_truncated_axis() {
        let dx = 0.01;
        let m = 4;
        let delta = (m as f64) * dx;
        let full = cubic_family_geom(dx, m);
        let k = [4.0, 2.0, 1.0];

        let f_full = ortho_correction_factors(k, delta, &full);
        let half_x: Vec<([f64; 3], f64)> = full
            .iter()
            .copied()
            .filter(|&(xi, _)| xi[0] >= 0.0)
            .collect();
        let f_half_x = ortho_correction_factors(k, delta, &half_x);

        // Truncating the x < 0 half-space removes half of the x-axis bonds,
        // requiring a strongly elevated x-axis correction factor while the
        // coupled 3x3 fourth-moment solve simultaneously recovers exact
        // principal conductivities along all three axes on both full and
        // half-space families.
        let ratio_x = f_half_x[0] / f_full[0];
        assert!(
            ratio_x > 1.8 && ratio_x < 2.5,
            "expected elevated x half-space correction ratio near 2, got {ratio_x}"
        );
        // Scale invariance: scaling k by 7.5 leaves correction factors unchanged.
        let f_scaled = ortho_correction_factors([7.5 * k[0], 7.5 * k[1], 7.5 * k[2]], delta, &half_x);
        for a in 0..3 {
            assert!((f_scaled[a] - f_half_x[a]).abs() < 1e-14);
        }

        // Realized effective conductivity with coupled surface correction
        // recovers exact k to machine precision on both full and half-space families.
        for (label, fam, f) in [("full", &full, f_full), ("half_x", &half_x, f_half_x)] {
            let keff = ortho_effective_conductivity(k, delta, f, true, fam);
            for a in 0..3 {
                let rel = (keff[a] - k[a]).abs() / k[a];
                assert!(
                    rel < 1e-12,
                    "{label} axis {a}: keff={} vs k={} (rel={rel:.3e})",
                    keff[a],
                    k[a]
                );
            }
        }
    }

    #[test]
    fn coupled_ortho_correction_recovers_exact_principal_k_across_low_m() {
        // Verify that solving the coupled 3x3 fourth-moment system eliminates
        // cross-axis quadrature coupling between ortho_correction_factors and
        // directional bond_correction across low horizon ratios m in
        // {2.015, 3.015, 4.015} and broad anisotropy ratios (including
        // k = [2, 2, 1], where uncoupled factors produced -5.36% k_z bias at
        // m = 2.015 and +3.45% at m = 3.015).
        let dx = 0.001_f64;
        let vol = dx * dx * dx;
        let m_values = [2.015_f64, 3.015, 4.015];
        let k_cases = [
            [2.0_f64, 2.0, 1.0],
            [4.0, 2.0, 1.0],
            [6.0, 2.5, 1.0],
            [10.0, 10.0, 1.0],
            [100.0, 100.0, 1.0],
        ];

        for m in m_values {
            let delta = m * dx;
            let r_max = m.ceil() as i32;
            let mut family = Vec::new();
            for ix in -r_max..=r_max {
                for iy in -r_max..=r_max {
                    for iz in -r_max..=r_max {
                        if ix == 0 && iy == 0 && iz == 0 {
                            continue;
                        }
                        let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                        let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                        if r <= delta {
                            family.push((xi, vol));
                        }
                    }
                }
            }

            for k in k_cases {
                let f = ortho_correction_factors(k, delta, &family);
                for a in 0..3 {
                    assert!(
                        f[a] > 0.0 && f[a].is_finite(),
                        "m={m}, k={k:?}: non-positive factor f[{a}]={}",
                        f[a]
                    );
                }
                let keff = ortho_effective_conductivity(k, delta, f, true, &family);
                for a in 0..3 {
                    let rel = (keff[a] - k[a]).abs() / k[a];
                    assert!(
                        rel < 1e-12,
                        "m={m}, k={k:?}, axis {a}: keff={} vs k={} (rel={rel:.3e})",
                        keff[a],
                        k[a]
                    );
                }
            }
        }
    }

    #[test]
    fn oblique_extreme_anisotropy_fallback_stays_strictly_positive() {
        // For extreme anisotropy in an oblique rotated frame on a coarse
        // lattice, an unconstrained 3x3 solve can yield a negative component;
        // ortho_correction_factors_in_frame must fall back cleanly to strictly
        // positive factors so bond micro-conductivities never turn negative.
        let dx = 0.01_f64;
        let delta = 2.015 * dx;
        let vol = dx * dx * dx;
        let mut family = Vec::new();
        for ix in -2..=2 {
            for iy in -2..=2 {
                for iz in -2..=2 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                    if r <= delta {
                        family.push((xi, vol));
                    }
                }
            }
        }
        let frame = OrthoFrame::from_z_rotation(PI / 6.0);
        let f = ortho_correction_factors_in_frame([100.0, 1.0, 1.0], &frame, delta, &family);
        for a in 0..3 {
            assert!(
                f[a] > 0.0 && f[a].is_finite(),
                "expected strictly positive fallback factor f[{a}], got {}",
                f[a]
            );
        }
    }

    #[test]
    fn pairwise_antisymmetry_conserves_total_power_for_heterogeneous_ortho() {
        let delta = 1.5;
        let coords: [[f64; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, -0.1],
            [-0.3, 0.5, 0.2],
            [0.6, -0.4, 0.3],
            [-0.5, -0.3, -0.4],
            [0.1, 0.1, 0.8],
        ];
        let vols = [0.12, 0.08, 0.15, 0.10, 0.20, 0.09];
        let temps = [300.0, 325.0, 285.0, 355.0, 270.0, 310.0];
        let ks = [
            [4.0, 2.0, 1.0],
            [8.0, 3.0, 1.5],
            [2.5, 6.0, 0.9],
            [5.0, 5.0, 1.2],
            [3.0, 1.5, 4.5],
            [6.0, 2.0, 2.0],
        ];
        let fs = [
            [1.1, 1.2, 1.0],
            [1.5, 1.0, 1.3],
            [1.2, 1.4, 1.1],
            [1.0, 1.1, 1.6],
            [1.3, 1.2, 1.2],
            [1.4, 1.1, 1.5],
        ];

        let n = coords.len();
        let mut total_power = 0.0;
        let mut power_scale = 0.0;
        for i in 0..n {
            let mut family = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let xi = [
                    coords[j][0] - coords[i][0],
                    coords[j][1] - coords[i][1],
                    coords[j][2] - coords[i][2],
                ];
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                if r <= delta {
                    family.push(OrthoNeighbor {
                        t_j: temps[j],
                        k_j: ks[j],
                        f_j: fs[j],
                        xi,
                        vol_j: vols[j],
                    });
                }
            }
            let rate_i = ortho_heat_rate_density(temps[i], ks[i], fs[i], delta, true, &family);
            let power_i = rate_i * vols[i];
            total_power += power_i;
            power_scale += power_i.abs();
        }
        assert!(power_scale > 0.0);
        assert!(
            total_power.abs() / power_scale < 1e-13,
            "total power not conserved: total={total_power:.3e}, scale={power_scale:.3e}"
        );
    }

    #[test]
    fn orthotropic_conductivity_deserializes_from_array_and_table() {
        #[derive(Deserialize)]
        struct Wrapper {
            conductivity_ortho: OrthotropicConductivity,
        }
        let from_arr: Wrapper =
            toml::from_str("conductivity_ortho = [5.0, 2.5, 1.0]").expect("array form");
        assert_eq!(
            from_arr.conductivity_ortho,
            OrthotropicConductivity::new(5.0, 2.5, 1.0)
        );

        let from_tbl: Wrapper = toml::from_str(
            "[conductivity_ortho]\nkx = 5.0\nky = 2.5\nkz = 1.0\n",
        )
        .expect("table form");
        assert_eq!(
            from_tbl.conductivity_ortho,
            OrthotropicConductivity::new(5.0, 2.5, 1.0)
        );

        // Non-positive values must fail deserialization cleanly.
        assert!(toml::from_str::<Wrapper>("conductivity_ortho = [5.0, 0.0, 1.0]").is_err());
        assert!(toml::from_str::<Wrapper>("conductivity_ortho = [5.0, -1.0, 1.0]").is_err());
    }

    #[test]
    fn ortho_frame_orthonormalization_and_validation() {
        // Non-orthogonal, unnormalized input vectors are Gram-Schmidt orthonormalized.
        let frame = OrthoFrame::from_axes([2.0, 2.0, 0.0], [1.0, 5.0, 0.0]);
        let axes = [frame.e1, frame.e2, frame.e3];
        for a in 0..3 {
            for b in 0..3 {
                let dot = axes[a][0] * axes[b][0]
                    + axes[a][1] * axes[b][1]
                    + axes[a][2] * axes[b][2];
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-14,
                    "axes[{a}] . axes[{b}] = {dot}, expected {expected}"
                );
            }
        }
        // Right-handed determinant = +1.
        let det = frame.e1[0] * (frame.e2[1] * frame.e3[2] - frame.e2[2] * frame.e3[1])
            - frame.e1[1] * (frame.e2[0] * frame.e3[2] - frame.e2[2] * frame.e3[0])
            + frame.e1[2] * (frame.e2[0] * frame.e3[1] - frame.e2[1] * frame.e3[0]);
        assert!((det - 1.0).abs() < 1e-14, "expected det=+1, got {det}");

        // Round-trip to_local / to_global.
        let v = [1.3, -2.7, 0.9];
        let v_rt = frame.to_global(frame.to_local(v));
        for a in 0..3 {
            assert!((v_rt[a] - v[a]).abs() < 1e-14);
        }

        // Degenerate / collinear / non-finite vectors fail cleanly.
        assert!(OrthoFrame::try_from_axes([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).is_err());
        assert!(OrthoFrame::try_from_axes([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]).is_err());
        assert!(OrthoFrame::try_from_axes([f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]).is_err());

        // TOML deserialization of OrthoFrame.
        #[derive(Deserialize)]
        struct FrameWrap {
            ortho_frame: OrthoFrame,
        }
        let parsed: FrameWrap = toml::from_str(
            "[ortho_frame]\nd1 = [1.0, 1.0, 0.0]\nd2 = [-1.0, 1.0, 0.0]\n",
        )
        .expect("parse ortho_frame");
        let expected = OrthoFrame::from_z_rotation(PI / 4.0);
        for a in 0..3 {
            assert!((parsed.ortho_frame.e1[a] - expected.e1[a]).abs() < 1e-14);
            assert!((parsed.ortho_frame.e2[a] - expected.e2[a]).abs() < 1e-14);
            assert!((parsed.ortho_frame.e3[a] - expected.e3[a]).abs() < 1e-14);
        }
        assert!(toml::from_str::<FrameWrap>(
            "[ortho_frame]\nd1 = [1.0, 0.0, 0.0]\nd2 = [-3.0, 0.0, 0.0]\n"
        )
        .is_err());
    }

    #[test]
    fn ortho_frame_identity_limit_and_rotational_equivariance() {
        let k = [9.0, 3.0, 1.0];
        let delta = 0.04;
        let xi = [0.015, -0.02, 0.01];

        // Identity frame matches axis-aligned kernel bit-for-bit.
        let k_axis = ortho_micro_conductivity(k, delta, xi);
        let k_id = ortho_micro_conductivity_in_frame(k, &OrthoFrame::IDENTITY, delta, xi);
        assert_eq!(k_axis, k_id);

        // Rotating both xi and frame by the same SO(3) rotation preserves kappa.
        let rot = OrthoFrame::from_axis_angle([1.0, -2.0, 1.5], 0.73);
        let xi_rot = rot.to_global(xi);
        let k_rot = ortho_micro_conductivity_in_frame(k, &rot, delta, xi_rot);
        assert!((k_rot - k_axis).abs() / k_axis < 1e-14);

        // Pairwise symmetry for distinct frames and conductivities.
        let f1 = OrthoFrame::from_z_rotation(0.4);
        let f2 = OrthoFrame::from_axis_angle([0.5, 1.0, -0.3], 1.1);
        let k2 = [2.0, 7.0, 1.5];
        let neg_xi = [-xi[0], -xi[1], -xi[2]];
        let p_ij = ortho_pair_micro_conductivity_in_frame(k, &f1, k2, &f2, delta, xi);
        let p_ji = ortho_pair_micro_conductivity_in_frame(k2, &f2, k, &f1, delta, neg_xi);
        assert!((p_ij - p_ji).abs() / p_ij < 1e-15);

        let corr_ij = ortho_bond_correction_in_frame([1.1, 1.2, 1.3], &f1, [1.4, 0.9, 1.1], &f2, xi);
        let corr_ji =
            ortho_bond_correction_in_frame([1.4, 0.9, 1.1], &f2, [1.1, 1.2, 1.3], &f1, neg_xi);
        assert!((corr_ij - corr_ji).abs() < 1e-15);
    }

    #[test]
    fn rotated_quadratic_and_cross_derivative_field_matches_full_tensor_operator() {
        let dx = 0.01;
        let m = 20;
        let delta = (m as f64) * dx;
        let geom = cubic_family_geom(dx, m);
        let x0 = [0.1, -0.2, 0.15];
        let k = [6.0, 2.0, 0.8];

        let frames = [
            OrthoFrame::from_z_rotation(PI / 6.0),
            OrthoFrame::from_axis_angle([1.0, 1.0, 1.0], 0.65),
        ];

        for frame in frames {
            let kt = frame.conductivity_tensor(k);
            // Pure cross-term field T(x) = x*y has exact div(K grad T) = 2 * K_xy.
            let cross_field = |x: f64, y: f64, _z: f64| x * y;
            let expected_cross = 2.0 * kt[0][1];
            assert!(
                expected_cross.abs() > 0.1,
                "test frame must produce significant off-diagonal K_xy"
            );
            let t_i = cross_field(x0[0], x0[1], x0[2]);
            let family: Vec<OrthoFrameNeighbor> = geom
                .iter()
                .map(|&(xi, vol_j)| OrthoFrameNeighbor {
                    t_j: cross_field(x0[0] + xi[0], x0[1] + xi[1], x0[2] + xi[2]),
                    k_j: k,
                    frame_j: frame,
                    f_j: [1.0; 3],
                    xi,
                    vol_j,
                })
                .collect();
            let rate = ortho_heat_rate_density_in_frame(
                t_i,
                k,
                &frame,
                [1.0; 3],
                delta,
                false,
                &family,
            );
            let rel_err = (rate - expected_cross).abs() / expected_cross.abs();
            assert!(
                rel_err < 0.04,
                "cross-term rate={rate}, expected={expected_cross}, rel_err={rel_err:.4}"
            );

            // Effective conductivity tensor with local-frame surface correction
            // recovers all 6 independent components of K = R diag(k) R^T.
            let f_loc = ortho_correction_factors_in_frame(k, &frame, delta, &geom);
            let keff = ortho_effective_conductivity_tensor(k, &frame, delta, f_loc, true, &geom);
            let k_scale = k[0].max(k[1]).max(k[2]);
            for a in 0..3 {
                for b in 0..3 {
                    let err = (keff[a][b] - kt[a][b]).abs() / k_scale;
                    assert!(
                        err < 0.015,
                        "K_eff[{a}][{b}]={} vs K[{a}][{b}]={} (err={err:.4})",
                        keff[a][b],
                        kt[a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn heterogeneous_rotated_frames_conserve_total_power() {
        let delta = 1.5;
        let coords: [[f64; 3]; 5] = [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, -0.1],
            [-0.3, 0.5, 0.2],
            [0.6, -0.4, 0.3],
            [-0.2, -0.3, 0.5],
        ];
        let vols = [0.12, 0.08, 0.15, 0.10, 0.14];
        let temps = [300.0, 340.0, 275.0, 360.0, 290.0];
        let ks = [
            [6.0, 2.0, 1.0],
            [8.0, 3.0, 1.5],
            [2.5, 6.0, 0.9],
            [5.0, 1.5, 4.0],
            [3.0, 7.0, 1.2],
        ];
        let frames = [
            OrthoFrame::from_z_rotation(0.3),
            OrthoFrame::from_axis_angle([1.0, 0.5, -0.2], 0.8),
            OrthoFrame::from_axis_angle([0.2, -1.0, 0.7], 1.2),
            OrthoFrame::from_z_rotation(-0.9),
            OrthoFrame::from_axis_angle([-0.4, 0.3, 1.0], 0.5),
        ];
        let fs = [
            [1.1, 1.2, 1.0],
            [1.5, 1.0, 1.3],
            [1.2, 1.4, 1.1],
            [1.0, 1.1, 1.6],
            [1.3, 1.2, 1.2],
        ];

        let n = coords.len();
        let mut total_power = 0.0;
        let mut power_scale = 0.0;
        for i in 0..n {
            let mut family = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let xi = [
                    coords[j][0] - coords[i][0],
                    coords[j][1] - coords[i][1],
                    coords[j][2] - coords[i][2],
                ];
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                if r <= delta {
                    family.push(OrthoFrameNeighbor {
                        t_j: temps[j],
                        k_j: ks[j],
                        frame_j: frames[j],
                        f_j: fs[j],
                        xi,
                        vol_j: vols[j],
                    });
                }
            }
            let rate_i = ortho_heat_rate_density_in_frame(
                temps[i],
                ks[i],
                &frames[i],
                fs[i],
                delta,
                true,
                &family,
            );
            let power_i = rate_i * vols[i];
            total_power += power_i;
            power_scale += power_i.abs();
        }
        assert!(power_scale > 0.0);
        assert!(
            total_power.abs() / power_scale < 1e-13,
            "rotated heterogeneous power not conserved: total={total_power:.3e}, scale={power_scale:.3e}"
        );
    }

    #[test]
    fn orthotropic_conductivity_law_deserializes_and_evaluates() {
        #[derive(Deserialize)]
        struct Wrap {
            conductivity_ortho_law: OrthotropicConductivityLaw,
        }
        let from_arr: Wrap = toml::from_str(
            r#"
[[conductivity_ortho_law]]
law = "linear"
k0 = 6.0
b = 0.002
t_ref = 300.0

[[conductivity_ortho_law]]
law = "constant"
k0 = 2.5

[[conductivity_ortho_law]]
law = "tabulated"
temperatures = [200.0, 400.0]
conductivities = [1.0, 2.0]
"#,
        )
        .expect("array form");
        let k400 = from_arr.conductivity_ortho_law.eval(400.0);
        assert!((k400[0] - 7.2).abs() < 1e-13);
        assert!((k400[1] - 2.5).abs() < 1e-13);
        assert!((k400[2] - 2.0).abs() < 1e-13);

        let from_tbl: Wrap = toml::from_str(
            r#"
[conductivity_ortho_law.k1]
law = "linear"
k0 = 6.0
b = 0.002
t_ref = 300.0

[conductivity_ortho_law.k2]
law = "constant"
k0 = 2.5

[conductivity_ortho_law.k3]
law = "tabulated"
temperatures = [200.0, 400.0]
conductivities = [1.0, 2.0]
"#,
        )
        .expect("table form");
        assert_eq!(from_arr.conductivity_ortho_law, from_tbl.conductivity_ortho_law);

        // SoA update helper.
        let temps = [300.0, 400.0];
        let mut ks = [[0.0; 3]; 2];
        update_ortho_conductivity_from_temperature(
            &temps,
            &mut ks,
            2,
            from_arr.conductivity_ortho_law.as_array(),
        );
        assert!((ks[0][0] - 6.0).abs() < 1e-13);
        assert!((ks[0][2] - 1.5).abs() < 1e-13);
        assert!((ks[1][0] - 7.2).abs() < 1e-13);
        assert!((ks[1][2] - 2.0).abs() < 1e-13);
    }
}
