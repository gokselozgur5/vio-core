use crate::{align_heading, align_rigid, align_similarity, AlignError, TimedPose};
use std::fmt;
use vio_math::{Sim3, Vec3};

/// Why absolute trajectory error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AteError {
    EmptyMatch,
    NonFiniteInput,
    NonMonotonicTimestamp,
    /// The matched positions do not determine the requested alignment.
    Alignment(AlignError),
}

impl fmt::Display for AteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMatch => f.write_str("no timestamps match"),
            Self::NonFiniteInput => f.write_str("non-finite input"),
            Self::NonMonotonicTimestamp => f.write_str("timestamps do not increase"),
            Self::Alignment(error) => write!(f, "alignment failed: {error}"),
        }
    }
}

impl std::error::Error for AteError {}

/// How the estimate is moved into the reference frame before the residuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AteAlignment {
    /// Compares positions as given.
    /// Meaningful only when both tracks are already expressed in one frame.
    Unaligned,
    /// Fits a rotation and a translation.
    Rigid,
    /// Fits a rotation, a translation and a scale.
    Similarity,
    /// Fits an angle about z, the gravity axis of both tracks, and a translation.
    /// The choice for a visual-inertial estimate.
    Heading,
}

/// RMSE, per-pose translation residuals, and unmatched sample count.
#[derive(Debug, Clone, PartialEq)]
pub struct AteReport {
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub discarded: usize,
    pub alignment: AteAlignment,
    /// Maps estimated positions into the reference frame, including the scale.
    pub transform: Sim3<f64>,
}

/// Translation residual percentiles in the same units as the input positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtePercentiles {
    pub median: f64,
    pub p95: f64,
    pub max: f64,
}

impl AteReport {
    /// Summarizes matched residuals without changing their timestamp order.
    ///
    /// Uses zero-based rank `(n - 1) * p` with linear interpolation between
    /// adjacent ranks. A single match supplies all three values. Returns
    /// `None` for empty, negative, or non-finite residuals.
    pub fn percentiles(&self) -> Option<AtePercentiles> {
        if self
            .residuals
            .iter()
            .any(|&value| !value.is_finite() || value < 0.0)
        {
            return None;
        }
        let mut sorted = self.residuals.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let max = *sorted.last()?;
        Some(AtePercentiles {
            median: interpolated_percentile(&sorted, 0.5),
            p95: interpolated_percentile(&sorted, 0.95),
            max,
        })
    }
}

fn interpolated_percentile(sorted: &[f64], probability: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * probability;
    let lower = sorted[rank.floor() as usize];
    let upper = sorted[rank.ceil() as usize];
    lower + (upper - lower) * rank.fract()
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

fn match_tracks<'a>(
    estimated: &'a [TimedPose],
    reference: &'a [TimedPose],
) -> Result<(Vec<&'a TimedPose>, Vec<&'a TimedPose>, usize), AteError> {
    validate_track(estimated)?;
    validate_track(reference)?;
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
    if est_matched.is_empty() {
        return Err(AteError::EmptyMatch);
    }
    let discarded = estimated.len() + reference.len() - 2 * est_matched.len();
    Ok((est_matched, ref_matched, discarded))
}

fn fit(
    estimated: &[&TimedPose],
    reference: &[&TimedPose],
    alignment: AteAlignment,
) -> Result<Sim3<f64>, AteError> {
    let owned =
        |track: &[&TimedPose]| -> Vec<TimedPose> { track.iter().map(|&&pose| pose).collect() };
    match alignment {
        AteAlignment::Unaligned => Ok(Sim3::identity()),
        AteAlignment::Rigid => {
            let fitted =
                align_rigid(&owned(estimated), &owned(reference)).map_err(AteError::Alignment)?;
            Ok(Sim3 {
                scale: 1.0,
                rot: fitted.rot,
                trans: fitted.trans,
            })
        }
        AteAlignment::Similarity => {
            align_similarity(&owned(estimated), &owned(reference)).map_err(AteError::Alignment)
        }
        AteAlignment::Heading => {
            let fitted =
                align_heading(&owned(estimated), &owned(reference)).map_err(AteError::Alignment)?;
            Ok(Sim3 {
                scale: 1.0,
                rot: fitted.rot,
                trans: fitted.trans,
            })
        }
    }
}

fn residual(
    estimated: &TimedPose,
    reference: &TimedPose,
    transform: &Sim3<f64>,
) -> Result<f64, AteError> {
    let point = Vec3::from_rows(translation(estimated)?.map(|value| [value]));
    let [[x], [y], [z]] = transform
        .act(&point)
        .map_err(|_| AteError::NonFiniteInput)?
        .into_rows();
    let source = [x, y, z];
    let target = translation(reference)?;
    let squared = source
        .iter()
        .zip(target)
        .map(|(left, right)| (left - right).powi(2))
        .sum::<f64>();
    let value = squared.sqrt();
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AteError::NonFiniteInput)
    }
}

/// Computes translation ATE on poses that share timestamps.
///
/// Unmatched samples from either track are discarded. An empty match is rejected.
/// The alignment is fitted on the matched positions and applied to the estimate.
pub fn absolute_trajectory_error(
    estimated: &[TimedPose],
    reference: &[TimedPose],
    alignment: AteAlignment,
) -> Result<AteReport, AteError> {
    let (est_matched, ref_matched, discarded) = match_tracks(estimated, reference)?;
    let transform = fit(&est_matched, &ref_matched, alignment)?;
    let residuals = est_matched
        .iter()
        .zip(ref_matched)
        .map(|(estimated, reference)| residual(estimated, reference, &transform))
        .collect::<Result<Vec<_>, _>>()?;
    let mean_square =
        residuals.iter().map(|value| value * value).sum::<f64>() / residuals.len() as f64;
    let rmse = mean_square.sqrt();
    if !rmse.is_finite() {
        return Err(AteError::NonFiniteInput);
    }
    Ok(AteReport {
        rmse,
        residuals,
        discarded,
        alignment,
        transform,
    })
}
