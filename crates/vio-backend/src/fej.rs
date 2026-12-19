use crate::NavigationState;
use vio_math::VioError;

// Coordinates in the same chart as the right update at the reference state.
pub(crate) fn reference_delta(
    reference: &NavigationState<f64>,
    state: &NavigationState<f64>,
) -> Result<[f64; 15], VioError> {
    let pose = reference.pose.inverse()?.compose(&state.pose)?.log()?;
    let mut delta = [0.0; 15];
    for (entry, [value]) in delta[..6].iter_mut().zip(pose.into_rows()) {
        *entry = value;
    }
    let vectors = [
        (state.velocity, reference.velocity),
        (state.gyro_bias, reference.gyro_bias),
        (state.accel_bias, reference.accel_bias),
    ];
    for (block, (value, origin)) in delta[6..].as_chunks_mut::<3>().0.iter_mut().zip(vectors) {
        for ((entry, [value]), [origin]) in block
            .iter_mut()
            .zip(value.into_rows())
            .zip(origin.into_rows())
        {
            *entry = value - origin;
        }
    }
    if delta.iter().all(|x| x.is_finite()) {
        Ok(delta)
    } else {
        Err(VioError::NonFiniteInput)
    }
}
