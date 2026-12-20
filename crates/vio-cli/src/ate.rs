use crate::TimedPose;

/// Why absolute trajectory error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AteError {
    EmptyMatch,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

/// RMSE, per-pose translation residuals, and unmatched sample count.
#[derive(Debug, Clone, PartialEq)]
pub struct AteReport {
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub discarded: usize,
}

fn translation(pose: &TimedPose) -> Result<[f64; 3], AteError> {
    let [[x], [y], [z]] = pose.pose.trans.into_rows();
    if [x, y, z].into_iter().all(f64::is_finite) {
        Ok([x, y, z])
    } else {
        Err(AteError::NonFiniteInput)
    }
}

fn validate_track(track: &[TimedPose]) -> Result<(), AteError> {
    if !track.is_sorted_by_key(|pose| pose.timestamp_ns) {
        return Err(AteError::NonMonotonicTimestamp);
    }
    for pose in track {
        translation(pose)?;
    }
    Ok(())
}
