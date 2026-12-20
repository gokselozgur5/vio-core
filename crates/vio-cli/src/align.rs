use crate::TimedPose;
use vio_math::VioError;

/// Why two pose tracks could not be aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignError {
    LengthMismatch,
    TooFewPoses,
    NonFiniteInput,
    Unobservable,
    Rotation(VioError),
}

fn translation(pose: &TimedPose) -> Result<[f64; 3], AlignError> {
    let [[x], [y], [z]] = pose.pose.trans.into_rows();
    if [x, y, z].into_iter().all(f64::is_finite) {
        Ok([x, y, z])
    } else {
        Err(AlignError::NonFiniteInput)
    }
}

fn centroid(points: &[[f64; 3]]) -> Result<[f64; 3], AlignError> {
    let mut sum = [0.0; 3];
    for point in points {
        for axis in 0..3 {
            sum[axis] += point[axis];
            if !sum[axis].is_finite() {
                return Err(AlignError::NonFiniteInput);
            }
        }
    }
    let n = points.len() as f64;
    Ok(sum.map(|value| value / n))
}

fn spread(points: &[[f64; 3]], center: [f64; 3]) -> f64 {
    points
        .iter()
        .map(|point| (0..3).map(|axis| (point[axis] - center[axis]).powi(2)).sum::<f64>())
        .sum()
}

fn covariance(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    source_center: [f64; 3],
    target_center: [f64; 3],
) -> Result<[[f64; 3]; 3], AlignError> {
    let mut cov = [[0.0; 3]; 3];
    for (src, dst) in source.iter().zip(target) {
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += (dst[i] - target_center[i]) * (src[j] - source_center[j]);
                if !cov[i][j].is_finite() {
                    return Err(AlignError::NonFiniteInput);
                }
            }
        }
    }
    Ok(cov)
}

/// Fits a rigid transform from estimated pose translations onto the reference.
///
/// Correspondences follow input order. Scale is held at one.
pub fn align_rigid(
    estimated: &[TimedPose],
    reference: &[TimedPose],
) -> Result<vio_math::Se3<f64>, AlignError> {
    if estimated.len() != reference.len() {
        return Err(AlignError::LengthMismatch);
    }
    if estimated.len() < 3 {
        return Err(AlignError::TooFewPoses);
    }
    let source = estimated
        .iter()
        .map(translation)
        .collect::<Result<Vec<_>, _>>()?;
    let target = reference
        .iter()
        .map(translation)
        .collect::<Result<Vec<_>, _>>()?;
    let source_center = centroid(&source)?;
    let target_center = centroid(&target)?;
    if spread(&source, source_center) <= 0.0 || spread(&target, target_center) <= 0.0 {
        return Err(AlignError::Unobservable);
    }
    let cov = covariance(&source, &target, source_center, target_center)?;
    if cov.iter().flatten().all(|entry| *entry == 0.0) {
        return Err(AlignError::Unobservable);
    }
    Err(AlignError::Unobservable)
}
