# soil_peri_bond

Bond-based peridynamics for [dev_soil_peri](../../README.md).

Each material point bonds, once in the reference configuration, to every point
inside the horizon δ. Bonds are stored in SOIL's `BondStore` (partner addressed
by global tag). Every step each point sums the pairwise bond force on itself:

```text
F_i = V_i · Σ_j  c · s · (y_j − y_i)/|y_j − y_i| · w_j · V_j
```

with stretch `s = (|y| − r₀)/r₀`, constant micromodulus `c`, and optional
horizon partial-volume weight `w_j` configured via `[peri_bond] partial_volume`
(`"none"`, default, or `"linear"`, Seleson 2014). A bond breaks irreversibly
once `s` exceeds `PeriMaterialTable::critical_stretch_ij(ti, tj)` (which honours
optional per-pair interface overrides including `f64::INFINITY`); the fraction
of a point's broken bonds is its **damage**, and a crack is the locus where
damage → 1.

Each point applies the force only to itself (a bond is evaluated by both
endpoints), so the force loop needs no Newton's-third-law reverse communication
or `f64` atomics. When a coupled force plugin such as
`soil_peri_thermal::PeriBondThermoMechPlugin` registers `BondForceCoupledOverride`,
`bond_based_force` yields so the coupled plugin evaluates both pairwise force
and critical-stretch breakage on mechanical stretch `s_mech = s - s_inel` in a
single pass.

**Status:** family construction walks SOIL's binned neighbour/halo data in the
reference configuration. Families may include cross-rank partners, addressed by
global tag, while bond topology stays in SOIL's migrating/restartable
`BondStore`.
