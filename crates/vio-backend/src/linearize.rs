use crate::{visual::pixel_residual, InverseDepthLandmark};
use vio_camera::CameraModel;
use vio_math::{Matrix, Se3, VioError};

/// Pixel residual and derivatives. Pose columns use right tangents with translation first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReprojectionLinearization {
    pub residual: [f64; 2],
    pub host: Matrix<f64, 2, 6>,
    pub target: Matrix<f64, 2, 6>,
    pub inverse_depth: Matrix<f64, 2, 1>,
}

impl InverseDepthLandmark {
    /// Linearizes a central camera reprojection residual using camera-to-world poses.
    pub fn linearize(
        &self,
        camera: &impl CameraModel<f64>,
        host: &Se3<f64>,
        target: &Se3<f64>,
        observed: [f64; 2],
    ) -> Result<ReprojectionLinearization, VioError> {
        let relative = target.inverse()?.compose(host)?;
        let point = self.target_point(&relative)?;
        let (pixel, projection) = camera.project_with_jacobian(&point)?;
        let rho = self.inverse_depth;
        // Differentiate q = R b + rho t under each pose's right update.
        let host_tangent =
            pose_blocks(rho, self.ray.skew()?.into_rows().map(|row| row.map(|x| -x)));
        let target_tangent = pose_blocks(-rho, point.skew()?.into_rows());
        let host_projection = projection.checked_mul(&relative.rot.matrix())?;
        Ok(ReprojectionLinearization {
            residual: pixel_residual(pixel, observed)?,
            host: host_projection.checked_mul(&host_tangent)?,
            target: projection.checked_mul(&target_tangent)?,
            inverse_depth: projection.checked_mul(&relative.trans)?,
        })
    }
}

fn pose_blocks(scale: f64, rotation: [[f64; 3]; 3]) -> Matrix<f64, 3, 6> {
    Matrix::from_rows(core::array::from_fn(|i| {
        let [x, y, z] = rotation[i];
        let mut row = [0.0, 0.0, 0.0, x, y, z];
        row[i] = scale;
        row
    }))
}
