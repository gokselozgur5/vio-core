use vio_math::{Vec3, VioError};

/// A landmark anchored in the host keyframe's camera coordinates.
///
/// The host point is `[x, y, 1] / inverse_depth`. The caller supplies the
/// camera-to-world pose of that same host keyframe when evaluating the landmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseDepthLandmark {
    pub(crate) ray: Vec3<f64>,
    pub(crate) inverse_depth: f64,
}

impl InverseDepthLandmark {
    /// Constructs a landmark from normalized host coordinates and positive inverse Z.
    pub fn new([x, y]: [f64; 2], inverse_depth: f64) -> Result<Self, VioError> {
        if ![x, y, inverse_depth].into_iter().all(f64::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if inverse_depth <= 0.0 {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            ray: Vec3::from_rows([[x], [y], [1.0]]),
            inverse_depth,
        })
    }

    /// Returns a landmark with the same ray and `increment` added to the inverse depth.
    ///
    /// Returns `VioError::NonFiniteInput` when the increment or the sum is not finite,
    /// and `VioError::InvalidParameter` when the sum is not above zero.
    pub fn retract(&self, increment: f64) -> Result<Self, VioError> {
        let inverse_depth = self.inverse_depth + increment;
        if !increment.is_finite() || !inverse_depth.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if inverse_depth <= 0.0 {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            ray: self.ray,
            inverse_depth,
        })
    }
}
