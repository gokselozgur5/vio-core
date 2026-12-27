use crate::{
    absolute_trajectory_error, relative_pose_error, validate_metrics, Alignment, AteAlignment,
    AteError, MetricsError, RpeError, SequenceMetrics, TimedPose,
};
use vio_math::Vec3;

/// Why two tracks could not be summarized in one record.
#[derive(Debug)]
pub enum EvaluateError {
    Ate(AteError),
    Rpe(RpeError),
    Metrics(MetricsError),
}

impl From<AteError> for EvaluateError {
    fn from(error: AteError) -> Self {
        Self::Ate(error)
    }
}

impl From<RpeError> for EvaluateError {
    fn from(error: RpeError) -> Self {
        Self::Rpe(error)
    }
}

impl From<MetricsError> for EvaluateError {
    fn from(error: MetricsError) -> Self {
        Self::Metrics(error)
    }
}

/// Builds one record from a single pair of tracks, alignment and fitted scale.
///
/// The scale of a similarity fit is applied to the estimated positions before
/// the relative pose error, so every number describes the same estimate.
pub fn evaluate_tracks(
    sequence: &str,
    estimated: &[TimedPose],
    reference: &[TimedPose],
    alignment: Alignment,
    rpe_interval_ns: i64,
) -> Result<SequenceMetrics, EvaluateError> {
    let fitted = match alignment {
        Alignment::Se3 => AteAlignment::Rigid,
        Alignment::Sim3 => AteAlignment::Similarity,
    };
    let ate = absolute_trajectory_error(estimated, reference, fitted)?;
    let scale = ate.transform.scale;
    let mut scaled = estimated.to_vec();
    for sample in &mut scaled {
        let rows = sample.pose.trans.into_rows();
        sample.pose.trans = Vec3::from_rows(rows.map(|[value]| [scale * value]));
    }
    let rpe = relative_pose_error(&scaled, reference, rpe_interval_ns)?;
    let record = SequenceMetrics {
        sequence: sequence.to_string(),
        matched: ate.residuals.len(),
        discarded: ate.discarded,
        skipped: rpe.skipped,
        alignment,
        scale,
        ate_rmse_m: ate.rmse,
        rpe_translation_rmse_m: rpe.translation_rmse,
        rpe_rotation_rmse_rad: rpe.rotation_rmse,
        rpe_interval_ns,
    };
    validate_metrics(&record)?;
    Ok(record)
}
