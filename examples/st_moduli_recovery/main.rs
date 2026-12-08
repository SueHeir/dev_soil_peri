//! Homogeneous-deformation patch test for the ordinary state-based (LPS) model.
//!
//! A cubic block of material points is deformed **affinely** — every point,
//! interior and surface alike, is moved to `x + ε x` for a prescribed small
//! strain `ε`. For each load case the example reports, in full precision:
//!
//! * the dilatation `θ` of the point cloud, whose classical value is `tr ε`;
//! * the geometric deviatoric response `(1/m) Σ ω (e^d)² w V`, from which the
//!   shear modulus is recovered;
//! * the residual force on *interior* points, which must vanish — a linear
//!   patch test of the `t_ij + t_ji` force assembly, not of the energy;
//! * the same quantities restricted to interior points, taken over all points,
//!   and taken over all points after applying the surface-correction factors,
//!   so the surface treatment can be judged on its own.
//!
//! Because the LPS geometric response is independent of Poisson's ratio (ν
//! enters only through the multipliers `K` and `μ`), one run is enough to
//! recover the moduli at every ν; the companion `verify.py` does that for
//! ν = 0.0, 0.1, 0.25 and 0.35 and gates the results.
//!
//! ```bash
//! cargo run --release --example st_moduli_recovery --no-default-features \
//!   --features precision-double -- examples/st_moduli_recovery/config.toml
//! ```

use soil_peri_core::prelude::*;

/// Applied strain magnitude, overridable with the `PATCH_EPS` environment
/// variable.
///
/// The default 1e-6 keeps the geometric nonlinearity of `e = |ξ+η| − |ξ|` at
/// `O(ε²) ≈ 1e-12` relative, which is what the energy checks want. It does
/// **not** keep the *force* assembly far above f64 cancellation: the bond
/// extension is a difference of two lengths of size `|ξ|`, so its relative
/// error is `ε_mach/ε ≈ 2.2e-10` at ε = 1e-6. The patch-test residual is
/// therefore floor-limited at that level, and `verify.py` establishes it is
/// floating point rather than a model error by sweeping ε and checking the
/// residual falls as `1/ε`.
fn applied_eps() -> f64 {
    match std::env::var("PATCH_EPS") {
        Ok(v) => v.trim().parse::<f64>().unwrap_or_else(|e| {
            panic!("PATCH_EPS = '{v}' is not a float: {e}")
        }),
        Err(_) => 1.0e-6,
    }
}

/// Points whose discrete weighted volume is within this relative slack of the
/// maximum count as "family complete" (interior).
const INTERIOR_SLACK: f64 = 1.0e-9;

#[derive(Default)]
struct Done(bool);

/// A homogeneous small-strain tensor and its classical energy decomposition.
struct LoadCase {
    name: &'static str,
    strain: [[f64; 3]; 3],
}

fn load_cases() -> Vec<LoadCase> {
    let e = applied_eps();
    vec![
        // Hydrostatic: tr ε = 3ε, deviator zero.
        LoadCase {
            name: "hydrostatic",
            strain: [[e, 0.0, 0.0], [0.0, e, 0.0], [0.0, 0.0, e]],
        },
        // Simple shear in xy with engineering shear γ = 2ε: tr ε = 0.
        LoadCase {
            name: "shear_xy",
            strain: [[0.0, e, 0.0], [e, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
        // Uniaxial strain (confined): tr ε = ε, deviator non-zero.
        LoadCase {
            name: "uniaxial_x",
            strain: [[e, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    ]
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin);
    app.add_resource(Done::default());
    app.add_update_system(measure, ParticleSimScheduleSet::PostForce);
    app.start();
}

fn measure(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<StateConfig>,
    comm: Res<CommResource>,
    mut done: ResMut<Done>,
) {
    if done.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        // The family and weighted volume must already exist; otherwise the
        // neighbour pass has not run yet and we retry next step.
        let st = registry.expect::<PeriStateAtom>("measure");
        if !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            return;
        }
    }
    done.0 = true;

    // This gate is single-process by construction: it writes ghost rows' own
    // positions from `ref_pos`, which is not a forwarded column.
    assert_eq!(
        atoms.len(),
        nlocal,
        "st_moduli_recovery is a single-process gate with no ghost rows: run with --no-default-features"
    );
    assert_eq!(comm.size(), 1, "st_moduli_recovery expects one rank");

    let delta = table.horizon;
    let mat = table.materials[0].clone();
    let dx = {
        let pd = registry.expect::<PeriAtom>("measure");
        cell_spacing(pd.volume[0])
    };

    // Interior mask from the reference family: a complete family has the
    // largest discrete weighted volume on a uniform lattice.
    let (interior, m_max, gdil_range, gdev_range, gdil_int, gdev_int) = {
        let st = registry.expect::<PeriStateAtom>("measure");
        let mut m_max = 0.0f64;
        for &wv in &st.weighted_volume[..nlocal] {
            m_max = m_max.max(wv);
        }
        // With `weighted_volume = "analytic"` every m is identical, so the
        // discrete family size is recovered from the surface factor instead.
        let use_surface = cfg.weighted_volume == WeightedVolumeMode::Analytic
            && cfg.surface_correction == SurfaceCorrection::Energy;
        let mut interior = vec![false; nlocal];
        for (i, is_int) in interior.iter_mut().enumerate() {
            *is_int = if use_surface {
                (st.surface_deviatoric[i] - 1.0).abs() <= 1.0e-9
            } else {
                st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max
            };
        }
        let mut gdil = (f64::INFINITY, f64::NEG_INFINITY);
        let mut gdev = (f64::INFINITY, f64::NEG_INFINITY);
        let mut gdil_i = (f64::INFINITY, f64::NEG_INFINITY);
        let mut gdev_i = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, &is_int) in interior.iter().enumerate() {
            gdil.0 = gdil.0.min(st.surface_dilatation[i]);
            gdil.1 = gdil.1.max(st.surface_dilatation[i]);
            gdev.0 = gdev.0.min(st.surface_deviatoric[i]);
            gdev.1 = gdev.1.max(st.surface_deviatoric[i]);
            if is_int {
                gdil_i.0 = gdil_i.0.min(st.surface_dilatation[i]);
                gdil_i.1 = gdil_i.1.max(st.surface_dilatation[i]);
                gdev_i.0 = gdev_i.0.min(st.surface_deviatoric[i]);
                gdev_i.1 = gdev_i.1.max(st.surface_deviatoric[i]);
            }
        }
        (interior, m_max, gdil, gdev, gdil_i, gdev_i)
    };
    let n_interior = interior.iter().filter(|&&b| b).count();

    // Deep interior: family-complete *and* every family member is itself
    // family-complete. Only here is the linear patch test actually a statement
    // about the bulk operator. A family-complete point one horizon from a free
    // surface still has surface-corrected neighbours, and the pair-averaged
    // correction factor (g_i + g_j)/2 is then asymmetric across the point, so
    // the t_ij + t_ji sum does not cancel. That is a property of the
    // strain-energy surface correction, not a bookkeeping error, and the two
    // scopes are reported separately so it is visible instead of hidden.
    let deep = {
        let bond_store = registry.expect::<BondStore>("measure");
        let map = TagIndex::build(&atoms);
        let mut deep = vec![false; nlocal];
        for i in 0..nlocal {
            if !interior[i] {
                continue;
            }
            deep[i] = bond_store.bonds[i].iter().all(|b| {
                map.get(b.partner_tag)
                    .map(|j| j >= nlocal || interior[j])
                    .unwrap_or(true)
            });
        }
        deep
    };
    let n_deep = deep.iter().filter(|&&b| b).count();

    println!("CONFIG influence={:?} partial_volume={:?} weighted_volume={:?} surface_correction={:?}",
        cfg.influence, cfg.partial_volume, cfg.weighted_volume, cfg.surface_correction);
    println!(
        "MESH npoints={nlocal} n_interior={n_interior} n_deep={n_deep} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} m_max={m_max:.17e}",
        delta / dx
    );
    println!(
        "MATERIAL E={:.17e} nu={:.17e} K={:.17e} mu={:.17e}",
        mat.youngs_mod, mat.poisson_ratio, mat.bulk_modulus, mat.shear_modulus
    );
    println!("STRAIN eps={:.17e}", applied_eps());
    println!(
        "SURFACE gdil_min={:.17e} gdil_max={:.17e} gdev_min={:.17e} gdev_max={:.17e} \
gdil_int_min={:.17e} gdil_int_max={:.17e} gdev_int_min={:.17e} gdev_int_max={:.17e}",
        gdil_range.0, gdil_range.1, gdev_range.0, gdev_range.1,
        gdil_int.0, gdil_int.1, gdev_int.0, gdev_int.1
    );

    // Snapshot the reference configuration before deforming it.
    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    for case in load_cases() {
        // Affine deformation of every row.
        for (pos, &x) in atoms.pos.iter_mut().zip(ref_pos.iter()) {
            for (p_d, (strain_d, &x_d)) in pos.iter_mut().zip(case.strain.iter().zip(x.iter())) {
                let u: f64 = strain_d.iter().zip(x.iter()).map(|(&s, &xk)| s * xk).sum();
                *p_d = (x_d + u) as Real;
            }
        }

        let map = TagIndex::build(&atoms);
        let (geom, forces) = {
            let bond_store = registry.expect::<BondStore>("measure");
            let pd = registry.expect::<PeriAtom>("measure");
            let mut st = registry.expect_mut::<PeriStateAtom>("measure");
            compute_dilatation(&atoms, &pd, &mut st, &bond_store, &table, &cfg, &map);
            let geom =
                compute_geometric_response(&atoms, &pd, &st, &bond_store, &table, &cfg, &map);
            let forces: Vec<[f64; 3]> = (0..nlocal)
                .map(|i| {
                    state_force_on_point(i, &atoms, &pd, &st, &bond_store, &table, &cfg, &map)
                })
                .collect();
            (geom, forces)
        };

        let st = registry.expect::<PeriStateAtom>("measure");
        // 0 = interior, 1 = all, 2 = all (surface-corrected), 3 = deep interior
        let mut acc = [Acc::default(); 4];
        let mut f_interior_max = 0.0f64;
        let mut f_deep_max = 0.0f64;
        let mut f_all_max = 0.0f64;
        for i in 0..nlocal {
            let theta = geom[i][0];
            let dev = geom[i][1];
            let fmag = (forces[i][0] * forces[i][0]
                + forces[i][1] * forces[i][1]
                + forces[i][2] * forces[i][2])
                .sqrt();
            f_all_max = f_all_max.max(fmag);
            if interior[i] {
                acc[0].add(theta, dev);
                f_interior_max = f_interior_max.max(fmag);
            }
            if deep[i] {
                f_deep_max = f_deep_max.max(fmag);
            }
            acc[1].add(theta, dev);
            // The surface factors scale the constitutive coefficients, so they
            // scale the energies linearly; θ itself is scaled by sqrt(g_dil).
            acc[2].add(
                theta * st.surface_dilatation[i].sqrt(),
                dev * st.surface_deviatoric[i],
            );
            if deep[i] {
                acc[3].add(theta, dev);
            }
        }

        for (scope, a) in ["interior", "all", "all_corrected", "deep"]
            .iter()
            .zip(acc.iter())
        {
            println!(
                "LOADCASE name={} scope={} npoints={} theta={:.17e} dev={:.17e}",
                case.name,
                scope,
                a.n,
                a.mean_theta(),
                a.mean_dev()
            );
        }
        // Force scale for the patch-test tolerance: the largest single-bond
        // force magnitude a point sees, so the residual is judged against the
        // cancellation it comes from, not against zero in absolute units.
        let scale = force_scale(&mat, &st, &atoms, &registry, delta, &cfg, &map, applied_eps());
        println!(
            "PATCHTEST name={} f_deep_max={:.17e} f_interior_max={:.17e} f_all_max={:.17e} f_scale={:.17e}",
            case.name, f_deep_max, f_interior_max, f_all_max, scale
        );
    }

    // Restore the reference configuration.
    for (pos, &rp) in atoms.pos.iter_mut().zip(ref_pos.iter()) {
        *pos = [rp[0] as Real, rp[1] as Real, rp[2] as Real];
    }
    println!("MODULI_RECOVERY_DONE");
}

/// Sum of |single-bond force contribution| over an interior point's family.
///
/// The patch-test residual is the floating-point remainder of a cancellation of
/// terms of this size, so it is the right denominator for a relative tolerance.
#[allow(clippy::too_many_arguments)]
fn force_scale(
    mat: &PeriMaterial,
    st: &PeriStateAtom,
    atoms: &Atom,
    registry: &AtomDataRegistry,
    delta: f64,
    cfg: &StateConfig,
    map: &TagIndex,
    eps: f64,
) -> f64 {
    let bond_store = registry.expect::<BondStore>("force_scale");
    let pd = registry.expect::<PeriAtom>("force_scale");
    let nlocal = atoms.nlocal() as usize;
    let mut best = 0.0f64;
    for i in 0..nlocal {
        let m = st.weighted_volume[i];
        if m <= 0.0 {
            continue;
        }
        let mut sum = 0.0f64;
        for bond in &bond_store.bonds[i] {
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let r0 = bond.r0;
            let vj = pd.volume[j];
            let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
            if frac <= 0.0 {
                continue;
            }
            let w = cfg.influence.omega(r0, delta);
            // Magnitude of one endpoint's force state under a strain of size eps.
            let t = w * (3.0 * mat.bulk_modulus + 15.0 * mat.shear_modulus) * eps * r0 / m;
            sum += 2.0 * t * pd.volume[i] * frac * vj;
        }
        best = best.max(sum);
    }
    best
}

/// Running mean of the two geometric response components over a scope.
#[derive(Default, Clone, Copy)]
struct Acc {
    n: usize,
    theta: f64,
    dev: f64,
}

impl Acc {
    fn add(&mut self, theta: f64, dev: f64) {
        self.n += 1;
        self.theta += theta;
        self.dev += dev;
    }
    fn mean_theta(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.theta / self.n as f64
        }
    }
    fn mean_dev(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.dev / self.n as f64
        }
    }
}
