use vio_math::Se3;

/// Body-to-world pose in meters at a timestamp in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPose {
    pub timestamp_ns: i64,
    pub pose: Se3<f64>,
}

pub(crate) fn delta_at_time(
    motion: &vio_imu::MotionIntegrator<f64>,
    at_end: &vio_imu::MotionIntegrator<f64>,
    start: vio_imu::MotionSample<f64>,
    end: vio_imu::MotionSample<f64>,
    timestamp_ns: i64,
) -> Result<vio_imu::MotionDelta<f64>, vio_math::VioError> {
    Ok(match timestamp_ns {
        time if time == end.timestamp_ns => at_end.delta(),
        time if time == start.timestamp_ns => motion.delta(),
        _ => {
            let mut partial = motion.clone();
            let boundary = interpolated(start, end, timestamp_ns);
            partial.integrate(&[start, boundary])?;
            partial.delta()
        }
    })
}

// The measurement at a time inside an interval, on the line between its ends.
fn interpolated(
    start: vio_imu::MotionSample<f64>,
    end: vio_imu::MotionSample<f64>,
    timestamp_ns: i64,
) -> vio_imu::MotionSample<f64> {
    let part = (timestamp_ns - start.timestamp_ns) as f64;
    let weight = part / (end.timestamp_ns - start.timestamp_ns) as f64;
    let mix = |from: vio_math::Vec3<f64>, to: vio_math::Vec3<f64>| {
        let (from, to) = (from.into_rows(), to.into_rows());
        vio_math::Vec3::from_rows(core::array::from_fn(|i| {
            // The weighted sum can round a held reading past a sensor limit.
            if from[i][0] == to[i][0] {
                [from[i][0]]
            } else {
                let (from, to) = (from[i][0], to[i][0]);
                let value = (1.0 - weight) * from + weight * to;
                let (low, high) = if from <= to { (from, to) } else { (to, from) };
                // The sum rounds twice and can leave the interval.
                // Plain comparisons let a NaN through to integrate.
                [if value > high {
                    high
                } else if value < low {
                    low
                } else {
                    value
                }]
            }
        }))
    };
    vio_imu::MotionSample {
        timestamp_ns,
        angular_velocity: mix(start.angular_velocity, end.angular_velocity),
        acceleration: mix(start.acceleration, end.acceleration),
    }
}

pub(crate) fn pose_from_delta(
    origin_ns: i64,
    timestamp_ns: i64,
    delta: vio_imu::MotionDelta<f64>,
) -> TimedPose {
    let seconds = (timestamp_ns - origin_ns) as f64 * 1e-9;
    let mut position = delta.position.into_rows();
    position[2][0] -= 0.5 * 9.81 * seconds * seconds;
    TimedPose {
        timestamp_ns,
        pose: Se3 {
            rot: delta.rotation,
            trans: vio_math::Vec3::from_rows(position),
        },
    }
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
            let delta = delta_at_time(&motion, &at_end, start, end, timestamp_ns)?;
            poses.push(pose_from_delta(imu[0].timestamp_ns, timestamp_ns, delta));
        }
        motion = at_end;
    }
    Ok(poses)
}
