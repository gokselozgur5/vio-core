use super::{ReplayError, StreamError};
use vio_imu::MotionSample;

pub(super) struct StreamState {
    limit: usize,
    resident: usize,
    pub(super) peak_resident: usize,
    last_imu_ns: Option<i64>,
    last_frame_ns: Option<i64>,
}

impl StreamState {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            resident: 0,
            peak_resident: 0,
            last_imu_ns: None,
            last_frame_ns: None,
        }
    }

    pub(super) fn retain(&mut self) -> Result<(), StreamError> {
        self.resident += 1;
        self.peak_resident = self.peak_resident.max(self.resident);
        if self.resident > self.limit {
            Err(StreamError::ResidentLimit { limit: self.limit })
        } else {
            Ok(())
        }
    }

    pub(super) fn release(&mut self) {
        self.resident = self.resident.saturating_sub(1);
    }

    pub(super) fn push_imu(&mut self, sample: MotionSample<f64>) -> Result<(), StreamError> {
        if self
            .last_imu_ns
            .is_some_and(|previous| sample.timestamp_ns <= previous)
        {
            return Err(ReplayError::Imu(vio_math::VioError::NonMonotonicTimestamp).into());
        }
        self.last_imu_ns = Some(sample.timestamp_ns);
        self.release();
        Ok(())
    }

    pub(super) fn push_frame(&mut self, timestamp_ns: i64) -> Result<(), StreamError> {
        if self
            .last_frame_ns
            .is_some_and(|previous| timestamp_ns < previous)
        {
            return Err(ReplayError::FrameOrder.into());
        }
        self.last_frame_ns = Some(timestamp_ns);
        self.release();
        Ok(())
    }
}
