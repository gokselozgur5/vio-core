#![no_std]
#![forbid(unsafe_code)]

mod chol;
pub use chol::Cholesky;
mod elementary;
mod error;
mod linalg;
mod logr;
mod matrix;
mod ortho_fix;
pub use error::VioError;
pub use linalg::NormalEquations;
pub use matrix::{Matrix, Vec3};
mod scalar;
pub use scalar::{checked_atan2, checked_sin_cos, checked_sqrt, EstimatorScalar, Scalar};
mod qr;
pub use qr::{solve_least_squares, solve_least_squares_ranked, RankedSolution};
mod adjpose;
mod adjrot;
mod frame_cov;
mod so3;
pub use so3::So3;
mod se3;
pub use se3::Se3;
mod sim3;
pub use sim3::Sim3;
mod sim_align;
pub use sim_align::estimate_similarity;
