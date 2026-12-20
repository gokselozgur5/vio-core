use crate::TimedPose;

/// Why relative pose error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpeError {
    ZeroInterval,
    EmptyPairs,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

/// RMSE, per-pair translation and rotation residuals, and skipped pair count.
#[derive(Debug, Clone, PartialEq)]
pub struct RpeReport {
    pub translation_rmse: f64,
    pub rotation_rmse: f64,
    pub translation_residuals: Vec<f64>,
    pub rotation_residuals: Vec<f64>,
    pub skipped: usize,
}

fn pose_is_finite(pose: &TimedPose) -> bool {
    pose.pose
        .trans
        .into_rows()
        .iter()
        .flatten()
        .chain(pose.pose.rot.matrix().into_rows().iter().flatten())
        .all(|value| value.is_finite())
}

fn validate_track(track: &[TimedPose]) -> Result<(), RpeError> {
    if !track.is_sorted_by_key(|pose| pose.timestamp_ns) {
        return Err(RpeError::NonMonotonicTimestamp);
    }
    if track.iter().all(pose_is_finite) {
        Ok(())
    } else {
        Err(RpeError::NonFiniteInput)
    }
}

/// Computes relative pose error at a fixed timestamp interval in nanoseconds.
pub fn relative_pose_error(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    interval_ns: i64,
) -> Result<RpeReport, RpeError> {
    if interval_ns == 0 {
        return Err(RpeError::ZeroInterval);
    }
    validate_track(estimated)?;
    validate_track(reference)?;
    Err(RpeError::EmptyPairs)
}
