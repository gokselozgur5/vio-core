#![no_std]
#![forbid(unsafe_code)]

mod interval;

pub use interval::{integrate_angular_interval, AngularSample};
