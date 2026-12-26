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
    /// Samples of both tracks without a partner at the same timestamp.
    pub discarded: usize,
    /// Matched starts whose reference path to the last matched pair is shorter
    /// than `distance_m`. A pair followed by a zero reference step starts no
    /// segment and is not counted.
    pub skipped: usize,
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

/// Returns `(estimated, reference, step_m)` for poses that share a timestamp.
/// `step_m` is the reference path length since the previous pair.
fn match_tracks<'a>(
    estimated: &'a [TimedPose],
    reference: &'a [TimedPose],
) -> Vec<(&'a TimedPose, &'a TimedPose, f64)> {
    let (mut i, mut j) = (0, 0);
    let mut pairs = Vec::new();
    let mut step_m = 0.0;
    let step_to = |j: usize| match j {
        0 => 0.0,
        _ => distance(&reference[j - 1], &reference[j]),
    };
    while i < estimated.len() && j < reference.len() {
        match estimated[i].timestamp_ns.cmp(&reference[j].timestamp_ns) {
            core::cmp::Ordering::Equal => {
                step_m += step_to(j);
                pairs.push((&estimated[i], &reference[j], step_m));
                step_m = 0.0;
                i += 1;
                j += 1;
            }
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => {
                step_m += step_to(j);
                j += 1;
            }
        }
    }
    pairs
}

fn norm(x: f64, y: f64, z: f64) -> f64 {
    x.hypot(y).hypot(z)
}

fn distance(from: &TimedPose, to: &TimedPose) -> f64 {
    let [[ax], [ay], [az]] = from.pose.trans.into_rows();
    let [[bx], [by], [bz]] = to.pose.trans.into_rows();
    norm(bx - ax, by - ay, bz - az)
}

/// Rounding allowance of a segment length, relative to the cumulative length.
const LENGTH_TOLERANCE: f64 = 1e-12;

/// Reference path length from the first pair to each pair.
fn cumulative_lengths(pairs: &[(&TimedPose, &TimedPose, f64)]) -> Vec<f64> {
    let mut length = 0.0;
    let steps = pairs.iter().enumerate();
    steps
        .map(|(index, &(_, _, step_m))| {
            // The first step leads up to the first pair and is not part of it.
            if index > 0 {
                length += step_m;
            }
            length
        })
        .collect()
}

fn relative_motion(from: &Se3<f64>, to: &Se3<f64>) -> Result<Se3<f64>, DriftError> {
    from.inverse()
        .and_then(|inverse| inverse.compose(to))
        .map_err(|_: VioError| DriftError::NonFiniteInput)
}

/// Computes translation drift over every segment of `distance_m` meters.
///
/// Poses are paired by equal timestamp. A segment starts at each pair and ends
/// at the first pair where the reference path length reaches `distance_m`,
/// less a rounding allowance of 1e-12 of the path length up to that pair.
/// A pair whose reference step to the next pair is zero starts no segment, so
/// only the last pose of a standstill is a start. Position noise during a
/// standstill is not removed: any nonzero reference step counts as motion.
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
    let lengths = cumulative_lengths(&pairs);
    if lengths.last().is_some_and(|length| !length.is_finite()) {
        return Err(DriftError::NonFiniteInput);
    }
    let stands_still = |start: usize| pairs.get(start + 1).is_some_and(|next| next.2 == 0.0);
    // Only moves forward: a later start never ends before an earlier one.
    let mut end = 0;
    let mut segment_drift_m = Vec::new();
    let mut traveled_m = 0.0;
    let mut skipped = 0;
    for (start, (est_from, ref_from, _)) in pairs.iter().enumerate() {
        if stands_still(start) {
            continue;
        }
        end = end.max(start + 1);
        while lengths
            .get(end)
            .is_some_and(|&to| to - lengths[start] < distance_m - to * LENGTH_TOLERANCE)
        {
            end += 1;
        }
        let Some(&(est_to, ref_to, _)) = pairs.get(end) else {
            // No later start reaches the distance either.
            skipped = (start..pairs.len()).filter(|&s| !stands_still(s)).count();
            break;
        };
        let estimated = relative_motion(&est_from.pose, &est_to.pose)?;
        let reference = relative_motion(&ref_from.pose, &ref_to.pose)?;
        let [[x], [y], [z]] = relative_motion(&reference, &estimated)?.trans.into_rows();
        segment_drift_m.push(norm(x, y, z));
        traveled_m += lengths[end] - lengths[start];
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
        discarded: estimated.len() + reference.len() - 2 * pairs.len(),
        skipped,
    })
}
