use crate::TimedPose;

/// Why drift over a traveled distance could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftError {
    InvalidDistance,
    NoSegments,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

/// Drift of every segment that covers the requested distance.
#[derive(Debug, Clone, PartialEq)]
pub struct DriftReport {
    /// Requested segment length in meters.
    pub distance_m: f64,
    /// Translation drift of each segment in meters, in start order.
    pub segment_drift_m: Vec<f64>,
    /// Mean drift divided by the mean traveled reference length.
    pub drift_ratio: f64,
}
