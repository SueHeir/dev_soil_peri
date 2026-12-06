//! Nonlocal peridynamic poroelasticity for `dev_soil_peri`.
//!
//! This crate models nonlocal pore-pressure diffusion (Darcy flow) coupled to
//! ordinary state-based peridynamic mechanics through Biot effective stress:
//!
//! - **Darcy diffusion** (`darcy`): nonlocal fluid mass balance driven by
//!   pairwise pore-pressure differences over a horizon neighborhood
//!   (Katiyar, A., Foster, J. T., Ouchi, H. & Sharma, M. M., 2014, "A
//!   peridynamic formulation of pressure driven convective fluid transport in
//!   porous media", *J. Comput. Phys.* 261, 209-229,
//!   doi:10.1016/j.jcp.2013.12.039; Oterkus, S., Madenci, E. & Oterkus, E.,
//!   2017, "Fully coupled poroelastic peridynamic formulation for fluid-filled
//!   fractures", *Eng. Geol.* 225, 19-28, doi:10.1016/j.enggeo.2017.02.001).
//! - **Biot effective stress** (`effective_stress`): hydro-mechanical coupling
//!   relating total stress, effective stress, Biot coefficient `alpha`, and
//!   pore pressure `p`, `sigma = sigma' - alpha * p * I`
//!   (Biot, M. A., 1941, "General Theory of Three-Dimensional Consolidation",
//!   *J. Appl. Phys.* 12(2), 155-164, doi:10.1063/1.1712886; nonlocal
//!   state-based formulation: Oterkus, S., Madenci, E. & Oterkus, E., 2017,
//!   *Eng. Geol.* 225, 19-28, doi:10.1016/j.enggeo.2017.02.001).
//! - **Permeability** (`permeability`): isotropic and deformation-dependent
//!   permeability models for porous media (Carman, P. C., 1937, *Trans. Inst.
//!   Chem. Eng.* 15, 150-166, reprint doi:10.1016/S0263-8762(97)80003-2;
//!   Coussy, O., 2004, *Poromechanics*, Wiley, doi:10.1002/0470092718;
//!   David, C., Wong, T.-F., Zhu, W. & Zhang, J., 1994, *Pure Appl. Geophys.*
//!   143(1-3), 425-456, doi:10.1007/BF00874337).

#![forbid(unsafe_code)]

pub mod darcy;
pub mod effective_stress;
pub mod permeability;
