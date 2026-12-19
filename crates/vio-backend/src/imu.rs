use core::ops::{Add, Mul, Sub};

use vio_imu::MotionDelta;
use vio_math::{Scalar, Vec3, VioError};

use crate::NavigationState;

pub(crate) fn relative_motion<T>(
    start: &NavigationState<T>,
    end: &NavigationState<T>,
    gravity: Vec3<T>,
    dt: T,
) -> Result<MotionDelta<T>, VioError>
where
    T: Scalar + From<f32> + Add<Output = T> + Mul<Output = T> + Sub<Output = T>,
{
    let world_to_start = start.pose.rot.inverse();
    let gravity = gravity.into_rows();
    let start_velocity = start.velocity.into_rows();
    let velocity_change = difference(end.velocity, start.velocity).into_rows();
    let displacement = difference(end.pose.trans, start.pose.trans).into_rows();
    let velocity = world_to_start.act(&Vec3::from_rows(core::array::from_fn(|i| {
        [velocity_change[i][0] - gravity[i][0] * dt]
    })))?;
    let position = world_to_start.act(&Vec3::from_rows(core::array::from_fn(|i| {
        let gravity_velocity = gravity[i][0] * dt;
        [displacement[i][0] - (start_velocity[i][0] + T::from(0.5) * gravity_velocity) * dt]
    })))?;
    Ok(MotionDelta {
        rotation: world_to_start.compose(&end.pose.rot)?,
        velocity,
        position,
    })
}

pub(crate) fn difference<T: Scalar + Sub<Output = T>>(lhs: Vec3<T>, rhs: Vec3<T>) -> Vec3<T> {
    let lhs = lhs.into_rows();
    let rhs = rhs.into_rows();
    Vec3::from_rows(core::array::from_fn(|i| [lhs[i][0] - rhs[i][0]]))
}
