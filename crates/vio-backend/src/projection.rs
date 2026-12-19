use vio_math::{Se3, Vec3, VioError};

use crate::InverseDepthLandmark;

impl InverseDepthLandmark {
    pub(crate) fn target_point(&self, relative: &Se3<f64>) -> Result<Vec3<f64>, VioError> {
        // Multiply the target-frame point by inverse depth before projection.
        let ray = relative.rot.act(&self.ray)?.into_rows();
        let translation = relative.trans.into_rows();
        let point = core::array::from_fn(|i| [ray[i][0] + self.inverse_depth * translation[i][0]]);
        if !point.iter().flatten().all(|value| value.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if point[2][0] <= 0.0 {
            return Err(VioError::InvalidProjection);
        }
        Ok(Vec3::from_rows(point))
    }
}
