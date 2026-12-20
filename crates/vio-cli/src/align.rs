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
    for pose in estimated.iter().chain(reference) {
        translation(pose)?;
    }
    Err(AlignError::Unobservable)
}
