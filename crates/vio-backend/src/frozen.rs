use vio_camera::CameraModel;
use vio_math::Se3;

use crate::{
    FrameHandle, InverseDepthLandmark, KeyframeWindow, ReprojectionLinearization, WindowError,
};

/// Reprojection factor with right-tangent Jacobians fixed at frame insertion.
#[derive(Debug, Clone)]
pub struct FrozenReprojection {
    frames: [FrameHandle; 2],
    poses: [Se3<f64>; 2],
    initial: ReprojectionLinearization,
}

impl FrozenReprojection {
    /// Samples Jacobians at the first estimates of the host and target frames.
    pub fn new<const N: usize>(
        window: &KeyframeWindow<N, f64>,
        frames: [FrameHandle; 2],
        camera: impl CameraModel<f64>,
        landmark: InverseDepthLandmark,
        observed: [f64; 2],
    ) -> Result<Self, WindowError> {
        let [host, target] = frames;
        let host = window.first_estimate(host)?.pose;
        let target = window.first_estimate(target)?.pose;
        let initial = landmark
            .linearize(&camera, &host, &target, observed)
            .map_err(WindowError::Numerical)?;
        Ok(Self {
            frames,
            poses: [host, target],
            initial,
        })
    }

    /// Returns the original frame identities and their first camera poses.
    pub fn anchors(&self) -> [(FrameHandle, Se3<f64>); 2] {
        core::array::from_fn(|i| (self.frames[i], self.poses[i]))
    }

    /// Returns the residual and Jacobians sampled at the first estimates.
    pub fn initial_linearization(&self) -> ReprojectionLinearization {
        self.initial
    }
}
