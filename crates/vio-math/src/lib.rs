#![no_std]
#![forbid(unsafe_code)]

mod error;
mod linalg;
mod matrix;
pub use error::VioError;
pub use linalg::NormalEquations;
pub use matrix::{Matrix, Vec3};
