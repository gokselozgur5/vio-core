#![no_std]
#![forbid(unsafe_code)]

mod interval;

pub use interval::{integrate_angular_interval, AngularSample};

mod motion;

pub use motion::{MotionDelta, MotionIntegrator, MotionSample};

mod cov;

pub use cov::{ImuNoise, MotionCovariance};

mod gap;
pub use gap::GapOutcome;

mod boundary;
pub use boundary::ImageSpan;
mod saturation;
pub use saturation::{SaturationFlags, SaturationMonitor};

mod merge;
pub use merge::{MergeError, Preintegrated};
