use vio_camera::CameraModel;
use vio_math::{Se3, VioError};

use crate::InverseDepthLandmark;

impl InverseDepthLandmark {
    /// Returns predicted minus observed pixels for a central camera model.
    /// Both poses map camera coordinates into world coordinates.
    pub fn residual(
        &self,
        camera: &impl CameraModel<f64>,
        host: &Se3<f64>,
        target: &Se3<f64>,
        observed: [f64; 2],
    ) -> Result<[f64; 2], VioError> {
        let relative = target.inverse()?.compose(host)?;
        pixel_residual(camera.project(&self.target_point(&relative)?)?, observed)
    }
}

pub(crate) fn pixel_residual(pixel: [f64; 2], observed: [f64; 2]) -> Result<[f64; 2], VioError> {
    let residual = core::array::from_fn(|i| pixel[i] - observed[i]);
    if residual.into_iter().all(f64::is_finite) {
        Ok(residual)
    } else {
        Err(VioError::NonFiniteInput)
    }
}
