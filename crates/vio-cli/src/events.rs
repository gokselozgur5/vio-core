use vio_frontend::pyramid::GrayImage;
use vio_imu::MotionSample;
use vio_math::VioError;
/// A grayscale frame captured at an integer nanosecond timestamp.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    pub timestamp_ns: i64,
    pub image: GrayImage<'a>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayError {
    Imu(VioError),
    NoFrames,
    InconsistentImageSize,
    FrameOrder,
    FrameOutsideImuSpan,
}
/// Validates stream order, image dimensions, and timestamp coverage.
pub fn validate_timeline(
    imu: &[MotionSample<f64>],
    frames: &[Frame<'_>],
) -> Result<(), ReplayError> {
    let [first, .., last] = imu else {
        return Err(ReplayError::Imu(VioError::InvalidImuSample));
    };
    if !imu.is_sorted_by(|a, b| a.timestamp_ns < b.timestamp_ns) {
        return Err(ReplayError::Imu(VioError::NonMonotonicTimestamp));
    }
    let span = first.timestamp_ns..=last.timestamp_ns;
    if last.timestamp_ns.checked_sub(first.timestamp_ns).is_none() {
        return Err(ReplayError::Imu(VioError::InvalidParameter));
    }
    let size = frames.first().ok_or(ReplayError::NoFrames)?.image.size();
    if !frames.is_sorted_by_key(|frame| frame.timestamp_ns) {
        return Err(ReplayError::FrameOrder);
    }
    for frame in frames {
        if frame.image.size() != size {
            return Err(ReplayError::InconsistentImageSize);
        }
        if !span.contains(&frame.timestamp_ns) {
            return Err(ReplayError::FrameOutsideImuSpan);
        }
    }
    Ok(())
}

impl From<VioError> for ReplayError {
    fn from(error: VioError) -> Self {
        Self::Imu(error)
    }
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Imu(error) => write!(f, "IMU replay failed: {error:?}"),
            Self::NoFrames => f.write_str("at least one frame is required"),
            Self::InconsistentImageSize => f.write_str("frame dimensions differ"),
            Self::FrameOrder => f.write_str("frame timestamps must be nondecreasing"),
            Self::FrameOutsideImuSpan => f.write_str("frame timestamp is outside the IMU span"),
        }
    }
}

impl std::error::Error for ReplayError {}
