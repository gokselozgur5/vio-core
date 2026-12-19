use vio_imu::MotionDelta;
use vio_math::{Vec3, VioError};

/// A preintegrated interval between consecutive calibrated visual positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicInterval {
    /// Start and end timestamps in nanoseconds on the visual clock.
    pub span_ns: [i64; 2],
    /// Bias-corrected increments expressed in the starting body frame.
    pub delta: MotionDelta<f64>,
}

/// Metric alignment in the visual world frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicEstimate {
    /// Meters per visual position unit.
    pub scale: f64,
    /// Gravitational acceleration in meters per second squared.
    pub gravity: Vec3<f64>,
}

/// Why a trajectory could not be aligned to the inertial measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicError {
    /// Position, interval, and output counts do not agree.
    LengthMismatch,
    /// Intervals must have positive, representable durations and be contiguous.
    InvalidSpan,
    /// A measurement or derived quantity is non-finite.
    NonFiniteMeasurement,
    /// The trajectory cannot separate metric scale from gravity.
    Unobservable,
    /// The fitted metric scale is zero or negative.
    NonPositiveScale,
    /// A rotation operation failed.
    Rotation(VioError),
}

/// Estimates metric scale, gravity, and one world-frame velocity per position.
///
/// Positions are calibrated body origins in the visual world frame, in
/// arbitrary common units. The initial rotation maps the first body frame
/// into that world frame. Subsequent rotations use the inertial increments.
/// At least four positions are needed to distinguish scale from gravity.
/// Velocities are in meters per second and are written only on success.
pub fn initialize_dynamic(
    positions: &[Vec3<f64>],
    intervals: &[DynamicInterval],
    initial_rotation: vio_math::So3<f64>,
    velocities: &mut [Vec3<f64>],
) -> Result<DynamicEstimate, DynamicError> {
    if positions.len().checked_sub(1) != Some(intervals.len())
        || velocities.len() != positions.len()
    {
        return Err(DynamicError::LengthMismatch);
    }
    if intervals.len() < 3 {
        return Err(DynamicError::Unobservable);
    }
    if intervals
        .windows(2)
        .any(|p| p[0].span_ns[1] != p[1].span_ns[0])
    {
        return Err(DynamicError::InvalidSpan);
    }

    let replay = || crate::alignment::aligned(positions, intervals, initial_rotation);
    let mut aligned = replay();
    let mut previous = aligned.next().ok_or(DynamicError::Unobservable)??;
    let mut fit = crate::scale::ScaleFit::default();
    for interval in aligned {
        let interval = interval?;
        let (visual, inertial, roundoff) = previous.accelerations(&interval);
        fit.push(visual, inertial, roundoff);
        previous = interval;
    }
    let estimate = fit.solve()?;
    crate::velocity::recover_velocities(replay, estimate, velocities)?;
    Ok(estimate)
}
