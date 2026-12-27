use core::ops::{Add, Div, Mul, Neg, Sub};

use vio_math::{Matrix, Scalar, Se3, Vec3, VioError};

use crate::state::{ACCEL_BIAS_OFFSET, GYRO_BIAS_OFFSET, KEYFRAME_STATE_DIM, VELOCITY_OFFSET};
use crate::{FrameHandle, KeyframeWindow, NavigationState, WindowError};

impl<T> NavigationState<T>
where
    T: Scalar
        + From<f32>
        + From<u8>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    /// Applies a right pose update and additive velocity and bias updates.
    ///
    /// The tangent contains translation, rotation, world velocity, gyroscope
    /// bias, and accelerometer bias, each in XYZ order. A numerical error
    /// leaves the original state intact.
    pub fn apply_increment(&mut self, delta: &[T; KEYFRAME_STATE_DIM]) -> Result<(), VioError> {
        let pose_delta = Matrix::from_rows(core::array::from_fn(|i| [delta[i]]));
        let updated = Self {
            pose: self.pose.compose(&Se3::exp(&pose_delta)?)?,
            velocity: add_increment(self.velocity, &delta[VELOCITY_OFFSET..GYRO_BIAS_OFFSET])?,
            gyro_bias: add_increment(self.gyro_bias, &delta[GYRO_BIAS_OFFSET..ACCEL_BIAS_OFFSET])?,
            accel_bias: add_increment(
                self.accel_bias,
                &delta[ACCEL_BIAS_OFFSET..KEYFRAME_STATE_DIM],
            )?,
        };
        *self = updated;
        Ok(())
    }
}

fn add_increment<T: Scalar + Add<Output = T>>(
    vector: Vec3<T>,
    delta: &[T],
) -> Result<Vec3<T>, VioError> {
    let mut rows = vector.into_rows();
    for (entry, &increment) in rows.iter_mut().zip(delta) {
        entry[0] = entry[0] + increment;
        if !entry[0].is_finite() {
            return Err(VioError::NonFiniteInput);
        }
    }
    Ok(Vec3::from_rows(rows))
}

impl<const N: usize, T> KeyframeWindow<N, T>
where
    T: Scalar
        + From<f32>
        + From<u8>
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    /// Updates a live frame in place, preserving it on numerical failure.
    pub fn apply_increment(
        &mut self,
        handle: FrameHandle,
        delta: &[T; KEYFRAME_STATE_DIM],
    ) -> Result<(), WindowError> {
        self.get_mut(handle)?
            .apply_increment(delta)
            .map_err(WindowError::Numerical)
    }
}
