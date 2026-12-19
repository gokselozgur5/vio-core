use vio_math::Se3;

/// Body-to-world pose in meters at a timestamp in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPose {
    pub timestamp_ns: i64,
    pub pose: Se3<f64>,
}
