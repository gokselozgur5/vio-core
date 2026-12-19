#![no_std]
#![forbid(unsafe_code)]

mod error;
mod matrix;
pub use error::VioError;
pub use matrix::{Matrix, Vec3};
