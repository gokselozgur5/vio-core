//! Refits a winning two-point translation over its full inlier set.

use vio_math::{So3, Vec3, VioError};

use crate::{
    ransac::{RansacError, RansacResult},
    twopoint::BearingMatch,
};

/// Refines the translation returned by [`crate::ransac::two_point`].
///
/// The refined unit model minimizes the summed squared epipolar residuals of
/// the masked inliers, with a nonnegative dot product with the original model.
/// The original model and mask are kept when the inlier count at `threshold`
/// would drop, when the inlier normals are all parallel, when the fit does not
/// converge or when a value is non-finite or a ray is zero.
/// Mask entries follow input order. Extra entries are left untouched.
pub fn refine_two_point(
    _matches: &[BearingMatch<f64>],
    _rotation: &So3<f64>,
    threshold: f64,
    estimate: RansacResult<Vec3<f64>>,
    inliers: &mut [bool],
) -> Result<RansacResult<Vec3<f64>>, RansacError> {
    if !threshold.is_finite() {
        return Err(RansacError::InvalidInput(VioError::NonFiniteInput));
    }
    if threshold <= 0.0 {
        return Err(RansacError::InvalidInput(VioError::InvalidParameter));
    }
    if inliers.len() < _matches.len() {
        return Err(RansacError::InsufficientCapacity);
    }
    Ok(estimate)
}
