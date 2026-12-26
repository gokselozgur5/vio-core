//! Midpoint triangulation of two calibrated bearing rays.

use vio_math::{So3, Vec3, VioError};

/// Bearings of one point, each in its own camera frame. Lengths are ignored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayPair<T> {
    pub first: Vec3<T>,
    pub second: Vec3<T>,
}

/// A point in the first camera frame and its distance along each unit ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangulation<T> {
    pub point: Vec3<T>,
    pub first_depth: T,
    pub second_depth: T,
}

