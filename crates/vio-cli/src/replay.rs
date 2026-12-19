use vio_math::Se3;

/// Body-to-world pose in meters at a timestamp in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPose {
    pub timestamp_ns: i64,
    pub pose: Se3<f64>,
}

/// Emits one body-to-world pose per frame using zero initial velocity and biases
/// and gravity of -9.81 m/s² along world Z. The first IMU timestamp is the origin.
/// IMU boundaries precede tied frames. Tied frames retain their input order.
/// Images determine output times, while motion comes from the IMU.
pub fn replay(
    imu: &[vio_imu::MotionSample<f64>],
    frames: &[crate::Frame<'_>],
) -> Result<Vec<TimedPose>, crate::ReplayError> {
    use vio_imu::MotionIntegrator;
    use vio_math::Vec3;

    crate::validate_timeline(imu, frames)?;
    let mut motion = MotionIntegrator::<f64>::new(Vec3::zeros(), Vec3::zeros())?;
    let mut pending = frames.iter().peekable();
    let mut poses = Vec::with_capacity(frames.len());
    for pair in imu.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let mut at_end = motion.clone();
        at_end.integrate(pair)?;
        while let Some(frame) = pending.next_if(|frame| frame.timestamp_ns <= end.timestamp_ns) {
            let timestamp_ns = frame.timestamp_ns;
            let delta = match timestamp_ns {
                time if time == end.timestamp_ns => at_end.delta(),
                time if time == start.timestamp_ns => motion.delta(),
                _ => {
                    let mut partial = motion.clone();
                    let mut boundary = end;
                    boundary.timestamp_ns = timestamp_ns;
                    partial.integrate(&[start, boundary])?;
                    partial.delta()
                }
            };
            let seconds = (timestamp_ns - imu[0].timestamp_ns) as f64 * 1e-9;
            let mut position = delta.position.into_rows();
            position[2][0] -= 0.5 * 9.81 * seconds * seconds;
            let pose = Se3 {
                rot: delta.rotation,
                trans: Vec3::from_rows(position),
            };
            poses.push(TimedPose { timestamp_ns, pose });
        }
        motion = at_end;
    }
    // The integrator only consumes the leading measurement of each interval.
    // Check the terminal measurement in isolation without extending replay.
    if let Some(&last) = imu.last() {
        motion.reset();
        let start = vio_imu::MotionSample {
            timestamp_ns: 0,
            ..last
        };
        let end = vio_imu::MotionSample {
            timestamp_ns: 1,
            ..last
        };
        motion.integrate(&[start, end])?;
    }
    Ok(poses)
}
