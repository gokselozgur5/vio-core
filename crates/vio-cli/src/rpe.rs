use crate::truth_mask::island_of;
use crate::TimedPose;
use std::fmt;
use vio_math::{Se3, VioError};

/// Why relative pose error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpeError {
    /// The interval is not positive: a pair must run forward in time.
    ZeroInterval,
    EmptyPairs,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

impl fmt::Display for RpeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroInterval => f.write_str("the interval is not positive"),
            Self::EmptyPairs => f.write_str("no pose pairs at the interval"),
            Self::NonFiniteInput => f.write_str("non-finite input"),
            Self::NonMonotonicTimestamp => f.write_str("timestamps do not increase"),
        }
    }
}

impl std::error::Error for RpeError {}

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

fn match_tracks<'a>(
    estimated: &'a [TimedPose],
    reference: &'a [TimedPose],
) -> (Vec<&'a TimedPose>, Vec<&'a TimedPose>) {
    let mut i = 0;
    let mut j = 0;
    let mut est_matched = Vec::new();
    let mut ref_matched = Vec::new();
    while i < estimated.len() && j < reference.len() {
        match estimated[i].timestamp_ns.cmp(&reference[j].timestamp_ns) {
            core::cmp::Ordering::Equal => {
                est_matched.push(&estimated[i]);
                ref_matched.push(&reference[j]);
                i += 1;
                j += 1;
            }
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
    (est_matched, ref_matched)
}

fn pose_at<'a>(track: &[&'a TimedPose], timestamp_ns: i64) -> Option<&'a TimedPose> {
    track
        .binary_search_by_key(&timestamp_ns, |pose| pose.timestamp_ns)
        .ok()
        .map(|index| track[index])
}

fn collect_pairs<'a>(
    estimated: &[&'a TimedPose],
    reference: &[&'a TimedPose],
    interval_ns: i64,
) -> (
    Vec<(&'a TimedPose, &'a TimedPose, &'a TimedPose, &'a TimedPose)>,
    usize,
) {
    let mut pairs = Vec::new();
    let mut skipped = 0;
    for (est_from, ref_from) in estimated.iter().zip(reference) {
        let Some(end_ns) = est_from.timestamp_ns.checked_add(interval_ns) else {
            skipped += 1;
            continue;
        };
        match (pose_at(estimated, end_ns), pose_at(reference, end_ns)) {
            (Some(est_to), Some(ref_to)) => {
                pairs.push((*est_from, est_to, *ref_from, ref_to));
            }
            _ => skipped += 1,
        }
    }
    (pairs, skipped)
}

fn relative_motion(from: &Se3<f64>, to: &Se3<f64>) -> Result<Se3<f64>, RpeError> {
    from.inverse()
        .and_then(|inverse| inverse.compose(to))
        .map_err(|_: VioError| RpeError::NonFiniteInput)
}

fn pair_residuals(
    estimated_from: &TimedPose,
    estimated_to: &TimedPose,
    reference_from: &TimedPose,
    reference_to: &TimedPose,
) -> Result<(f64, f64), RpeError> {
    let estimated = relative_motion(&estimated_from.pose, &estimated_to.pose)?;
    let reference = relative_motion(&reference_from.pose, &reference_to.pose)?;
    let error = relative_motion(&reference, &estimated)?;
    let [[x], [y], [z]] = error.trans.into_rows();
    let translation = (x * x + y * y + z * z).sqrt();
    let [[rx], [ry], [rz]] = error.rot.log().into_rows();
    let rotation = (rx * rx + ry * ry + rz * rz).sqrt();
    if translation.is_finite() && rotation.is_finite() {
        Ok((translation, rotation))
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
    masked_pose_error(estimated, reference, interval_ns, None)
}

/// Like [`relative_pose_error`], but skips pairs whose ends are not in the same
/// ground truth island, splitting the reference wherever neighboring stamps are
/// more than `max_spacing_ns` apart.
pub fn relative_pose_error_within_islands(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    interval_ns: i64,
    max_spacing_ns: u64,
) -> Result<RpeReport, RpeError> {
    masked_pose_error(estimated, reference, interval_ns, Some(max_spacing_ns))
}

fn masked_pose_error(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    interval_ns: i64,
    max_spacing_ns: Option<u64>,
) -> Result<RpeReport, RpeError> {
    if interval_ns <= 0 {
        return Err(RpeError::ZeroInterval);
    }
    validate_track(estimated)?;
    validate_track(reference)?;
    let (est_matched, ref_matched) = match_tracks(estimated, reference);
    let (mut pairs, mut skipped) = collect_pairs(&est_matched, &ref_matched, interval_ns);
    if let Some(max_spacing_ns) = max_spacing_ns {
        let reference_ns: Vec<i64> = reference.iter().map(|pose| pose.timestamp_ns).collect();
        let matched_ns: Vec<i64> = est_matched.iter().map(|pose| pose.timestamp_ns).collect();
        let islands = island_of(&reference_ns, &matched_ns, max_spacing_ns);
        let island_at = |pose: &TimedPose| {
            let index = matched_ns.binary_search(&pose.timestamp_ns).ok()?;
            islands[index]
        };
        let found = pairs.len();
        pairs.retain(|(from, to, _, _)| island_at(from) == island_at(to));
        skipped += found - pairs.len();
    }
    if pairs.is_empty() {
        return Err(RpeError::EmptyPairs);
    }
    let mut translation_residuals = Vec::with_capacity(pairs.len());
    let mut rotation_residuals = Vec::with_capacity(pairs.len());
    for (estimated_from, estimated_to, reference_from, reference_to) in pairs {
        let (translation, rotation) =
            pair_residuals(estimated_from, estimated_to, reference_from, reference_to)?;
        translation_residuals.push(translation);
        rotation_residuals.push(rotation);
    }
    let translation_rmse = rmse(&translation_residuals)?;
    let rotation_rmse = rmse(&rotation_residuals)?;
    Ok(RpeReport {
        translation_rmse,
        rotation_rmse,
        translation_residuals,
        rotation_residuals,
        skipped,
    })
}

fn rmse(residuals: &[f64]) -> Result<f64, RpeError> {
    let mean_square =
        residuals.iter().map(|value| value * value).sum::<f64>() / residuals.len() as f64;
    let value = mean_square.sqrt();
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RpeError::NonFiniteInput)
    }
}
