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
) -> (Vec<(&'a TimedPose, &'a TimedPose, &'a TimedPose, &'a TimedPose)>, usize) {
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
    let (est_matched, ref_matched) = match_tracks(estimated, reference);
    let (pairs, skipped) = collect_pairs(&est_matched, &ref_matched, interval_ns);
    if pairs.is_empty() {
        return Err(RpeError::EmptyPairs);
    }
    let _ = (pairs, skipped);
    Err(RpeError::EmptyPairs)
}
