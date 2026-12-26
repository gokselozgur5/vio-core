use vio_math::VioError;

/// First-order uncertainty of a rectified stereo depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthUncertainty {
    pub depth_m: f64,
    /// `(depth_m * disparity_ratio)^2`, linearized in the disparity noise.
    pub variance_m2: f64,
    /// Disparity standard deviation over disparity. The first-order variance
    /// is trustworthy only while this is much smaller than one.
    pub disparity_ratio: f64,
}

/// Propagates disparity noise through `depth = focal * baseline / disparity`.
///
/// Poor conditioning is not rejected: check `disparity_ratio` before use.
///
/// # Errors
///
/// `NonFiniteInput` for a nonfinite input or a variance outside the normal
/// `f64` range, `InvalidParameter` for a zero or negative input.
pub fn stereo_depth_uncertainty(
    focal_px: f64,
    baseline_m: f64,
    disparity_px: f64,
    disparity_std_px: f64,
) -> Result<DepthUncertainty, VioError> {
    let inputs = [focal_px, baseline_m, disparity_px, disparity_std_px];
    if !inputs.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    if inputs.iter().any(|&value| value <= 0.0) {
        return Err(VioError::InvalidParameter);
    }
    let depth_m = focal_px / disparity_px * baseline_m;
    let disparity_ratio = disparity_std_px / disparity_px;
    let depth_std = depth_m * disparity_ratio;
    let variance_m2 = depth_std * depth_std;
    if ![depth_m, variance_m2, disparity_ratio]
        .iter()
        .all(|value| value.is_normal())
    {
        return Err(VioError::NonFiniteInput);
    }
    Ok(DepthUncertainty {
        depth_m,
        variance_m2,
        disparity_ratio,
    })
}
