use crate::TimedPose;
use vio_math::{Se3, VioError};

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

fn norm(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

/// First end index whose path length from the first pose reaches `distance_m`.
fn segment_end(pairs: &[(&TimedPose, &TimedPose)], distance_m: f64) -> Option<(usize, f64)> {
    let mut length = 0.0;
    for (index, step) in pairs.windows(2).enumerate() {
        let [[ax], [ay], [az]] = step[0].1.pose.trans.into_rows();
        let [[bx], [by], [bz]] = step[1].1.pose.trans.into_rows();
        length += norm(bx - ax, by - ay, bz - az);
        if length >= distance_m {
            return Some((index + 1, length));
        }
    }
    None
}

fn relative_motion(from: &Se3<f64>, to: &Se3<f64>) -> Result<Se3<f64>, DriftError> {
    from.inverse()
        .and_then(|inverse| inverse.compose(to))
        .map_err(|_: VioError| DriftError::NonFiniteInput)
}

/// Computes translation drift over every segment of `distance_m` meters.
///
/// Poses are paired by equal timestamp. A segment starts at each pair and ends
/// at the first pair where the reference path length reaches `distance_m`.
pub fn distance_drift(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    distance_m: f64,
) -> Result<DriftReport, DriftError> {
    if !(distance_m.is_finite() && distance_m > 0.0) {
        return Err(DriftError::InvalidDistance);
    }
    validate_track(estimated)?;
    validate_track(reference)?;
    let pairs = match_tracks(estimated, reference);
    let mut segment_drift_m = Vec::new();
    let mut traveled_m = 0.0;
    for (start, (est_from, ref_from)) in pairs.iter().enumerate() {
        let Some((end, length)) = segment_end(&pairs[start..], distance_m) else {
            continue;
        };
        let (est_to, ref_to) = pairs[start + end];
        let estimated = relative_motion(&est_from.pose, &est_to.pose)?;
        let reference = relative_motion(&ref_from.pose, &ref_to.pose)?;
        let [[x], [y], [z]] = relative_motion(&reference, &estimated)?.trans.into_rows();
        segment_drift_m.push(norm(x, y, z));
        traveled_m += length;
    }
    if segment_drift_m.is_empty() {
        return Err(DriftError::NoSegments);
    }
    // Both sums cover the same segments, so this is mean drift over mean length.
    let drift_ratio = segment_drift_m.iter().sum::<f64>() / traveled_m;
    if !(traveled_m.is_finite() && drift_ratio.is_finite()) {
        return Err(DriftError::NonFiniteInput);
    }
    Ok(DriftReport {
        distance_m,
        segment_drift_m,
        drift_ratio,
    })
}
