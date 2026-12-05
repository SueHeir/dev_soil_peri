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

use peri_core::prelude::*;

/// Applied strain magnitude. Small enough that the geometric nonlinearity of
/// `e = |ξ+η| − |ξ|` is `O(ε²) ≈ 1e-12` relative, large enough to stay far
/// above f64 cancellation on the bond extensions.
const EPS: f64 = 1.0e-6;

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
    let e = EPS;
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
    let (interior, m_max, gdil_range, gdev_range) = {
        let st = registry.expect::<PeriStateAtom>("measure");
        let mut m_max = 0.0f64;
        for i in 0..nlocal {
            m_max = m_max.max(st.weighted_volume[i]);
        }
        // With `weighted_volume = "analytic"` every m is identical, so the
        // discrete family size is recovered from the surface factor instead.
        let use_surface = cfg.weighted_volume == WeightedVolumeMode::Analytic
            && cfg.surface_correction == SurfaceCorrection::Energy;
        let mut interior = vec![false; nlocal];
        for i in 0..nlocal {
            interior[i] = if use_surface {
                (st.surface_deviatoric[i] - 1.0).abs() <= 1.0e-9
            } else {
                st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max
            };
        }
        let mut gdil = (f64::INFINITY, f64::NEG_INFINITY);
        let mut gdev = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..nlocal {
            gdil.0 = gdil.0.min(st.surface_dilatation[i]);
            gdil.1 = gdil.1.max(st.surface_dilatation[i]);
            gdev.0 = gdev.0.min(st.surface_deviatoric[i]);
            gdev.1 = gdev.1.max(st.surface_deviatoric[i]);
        }
        (interior, m_max, gdil, gdev)
    };
    let n_interior = interior.iter().filter(|&&b| b).count();

    println!("CONFIG influence={:?} partial_volume={:?} weighted_volume={:?} surface_correction={:?}",
        cfg.influence, cfg.partial_volume, cfg.weighted_volume, cfg.surface_correction);
    println!(
        "MESH npoints={nlocal} n_interior={n_interior} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} m_max={m_max:.17e}",
        delta / dx
    );
    println!(
        "MATERIAL E={:.17e} nu={:.17e} K={:.17e} mu={:.17e}",
        mat.youngs_mod, mat.poisson_ratio, mat.bulk_modulus, mat.shear_modulus
    );
    println!("STRAIN eps={EPS:.17e}");
    println!(
        "SURFACE gdil_min={:.17e} gdil_max={:.17e} gdev_min={:.17e} gdev_max={:.17e}",
        gdil_range.0, gdil_range.1, gdev_range.0, gdev_range.1
    );

    // Snapshot the reference configuration before deforming it.
    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    for case in load_cases() {
        // Affine deformation of every row.
        for i in 0..atoms.len() {
            let x = ref_pos[i];
            for d in 0..3 {
                let u: f64 = (0..3).map(|k| case.strain[d][k] * x[k]).sum();
                atoms.pos[i][d] = (x[d] + u) as Real;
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
        let mut acc = [Acc::default(); 3]; // 0 = interior, 1 = all, 2 = all, surface-corrected
        let mut f_interior_max = 0.0f64;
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
            acc[1].add(theta, dev);
            // The surface factors scale the constitutive coefficients, so they
            // scale the energies linearly; θ itself is scaled by sqrt(g_dil).
            acc[2].add(
                theta * st.surface_dilatation[i].sqrt(),
                dev * st.surface_deviatoric[i],
            );
        }

        for (scope, a) in ["interior", "all", "all_corrected"].iter().zip(acc.iter()) {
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
        let scale = force_scale(&mat, &st, &atoms, &registry, delta, &cfg, &map, EPS);
        println!(
            "PATCHTEST name={} f_interior_max={:.17e} f_all_max={:.17e} f_scale={:.17e}",
            case.name, f_interior_max, f_all_max, scale
        );
    }

    // Restore the reference configuration.
    for i in 0..atoms.len() {
        atoms.pos[i] = [
            ref_pos[i][0] as Real,
            ref_pos[i][1] as Real,
            ref_pos[i][2] as Real,
        ];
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
