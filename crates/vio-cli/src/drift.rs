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

fn validate_track(track: &[TimedPose]) -> Result<(), DriftError> {
    if !track.is_sorted_by_key(|sample| sample.timestamp_ns) {
        return Err(DriftError::NonMonotonicTimestamp);
    }
    let finite = track.iter().all(|sample| {
        let rotation = sample.pose.rot.matrix().into_rows();
        let translation = sample.pose.trans.into_rows();
        let mut values = rotation
            .iter()
            .flatten()
            .chain(translation.iter().flatten());
        values.all(|value| value.is_finite())
    });
    if finite {
        Ok(())
    } else {
        Err(DriftError::NonFiniteInput)
    }
}

/// Returns `(estimated, reference)` poses that share a timestamp.
fn match_tracks<'a>(
    estimated: &'a [TimedPose],
    reference: &'a [TimedPose],
) -> Vec<(&'a TimedPose, &'a TimedPose)> {
    let (mut i, mut j) = (0, 0);
    let mut pairs = Vec::new();
    while i < estimated.len() && j < reference.len() {
        match estimated[i].timestamp_ns.cmp(&reference[j].timestamp_ns) {
            core::cmp::Ordering::Equal => {
                pairs.push((&estimated[i], &reference[j]));
                i += 1;
                j += 1;
            }
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
    pairs
}
