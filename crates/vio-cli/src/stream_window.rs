use super::{FrameRecord, ReplayError, StreamError, StreamReplay, TimedPose};
use crate::replay::{delta_at_time, pose_from_delta};
use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

pub(super) struct StreamState {
    limit: usize,
    resident: usize,
    pub(super) peak_resident: usize,
    origin_ns: Option<i64>,
    imu: Vec<MotionSample<f64>>,
    start: Option<MotionSample<f64>>,
    end: Option<MotionSample<f64>>,
    motion: Option<MotionIntegrator<f64>>,
    at_end: Option<MotionIntegrator<f64>>,
    imu_seen: usize,
    last_imu_ns: Option<i64>,
    last_frame_ns: Option<i64>,
    image_size: Option<(usize, usize)>,
    saw_frame: bool,
    pending: Vec<FrameRecord>,
    poses: Vec<TimedPose>,
}

impl StreamState {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            resident: 0,
            peak_resident: 0,
            origin_ns: None,
            imu: Vec::new(),
            start: None,
            end: None,
            motion: None,
            at_end: None,
            imu_seen: 0,
            last_imu_ns: None,
            last_frame_ns: None,
            image_size: None,
            saw_frame: false,
            pending: Vec::new(),
            poses: Vec::new(),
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
        if let Some(origin) = self.origin_ns {
            if sample.timestamp_ns.checked_sub(origin).is_none() {
                return Err(ReplayError::Imu(vio_math::VioError::InvalidParameter).into());
            }
        } else {
            self.origin_ns = Some(sample.timestamp_ns);
            self.motion = Some(MotionIntegrator::<f64>::new(Vec3::zeros(), Vec3::zeros())?);
        }
        self.last_imu_ns = Some(sample.timestamp_ns);
        self.imu_seen += 1;
        self.imu.push(sample);
        if self.start.is_none() {
            self.start = Some(sample);
            self.emit_ready()?;
            return Ok(());
        }
        if self.end.is_none() {
            self.end = Some(sample);
            self.integrate_window()?;
        }
        self.emit_ready()
    }

    fn advance_window(&mut self) -> Result<(), StreamError> {
        self.motion = self.at_end.clone();
        self.imu.remove(0);
        self.start = self.imu.first().copied();
        self.end = self.imu.get(1).copied();
        self.at_end = None;
        self.release();
        if self.end.is_some() {
            self.integrate_window()?;
        }
        Ok(())
    }

    fn integrate_window(&mut self) -> Result<(), StreamError> {
        if self.at_end.is_some() {
            return Ok(());
        }
        let start = self.start.expect("window start");
        let end = self.end.expect("window end");
        let mut at_end = self.motion.clone().expect("integrator");
        at_end.integrate(&[start, end])?;
        self.at_end = Some(at_end);
        Ok(())
    }

    pub(super) fn push_frame(&mut self, record: FrameRecord) -> Result<(), StreamError> {
        let frame = record.as_frame().expect("frame layout checked at parse");
        if self
            .last_frame_ns
            .is_some_and(|previous| frame.timestamp_ns < previous)
        {
            return Err(ReplayError::FrameOrder.into());
        }
        match self.image_size {
            Some(size) if frame.image.size() != size => {
                return Err(ReplayError::InconsistentImageSize.into());
            }
            None => self.image_size = Some(frame.image.size()),
            Some(_) => {}
        }
        self.last_frame_ns = Some(frame.timestamp_ns);
        self.saw_frame = true;
        self.pending.push(record);
        self.emit_ready()
    }

    fn emit_ready(&mut self) -> Result<(), StreamError> {
        let Some(origin) = self.origin_ns else {
            return Ok(());
        };
        if self.pending.iter().any(|record| {
            record
                .as_frame()
                .is_ok_and(|frame| frame.timestamp_ns < origin)
        }) {
            return Err(ReplayError::FrameOutsideImuSpan.into());
        }
        let (Some(start), Some(end), Some(motion), Some(at_end)) = (
            self.start,
            self.end,
            self.motion.clone(),
            self.at_end.clone(),
        ) else {
            return Ok(());
        };
        while self.pending.first().is_some_and(|record| {
            record
                .as_frame()
                .is_ok_and(|frame| frame.timestamp_ns <= end.timestamp_ns)
        }) {
            let record = self.pending.remove(0);
            let frame = record.as_frame().expect("frame layout checked at parse");
            if frame.timestamp_ns < start.timestamp_ns {
                return Err(ReplayError::FrameOrder.into());
            }
            let delta = delta_at_time(&motion, &at_end, start, end, frame.timestamp_ns)?;
            self.poses
                .push(pose_from_delta(origin, frame.timestamp_ns, delta));
            self.release();
        }
        if self.end.is_some_and(|end| {
            self.last_frame_ns
                .is_some_and(|timestamp_ns| timestamp_ns > end.timestamp_ns)
        }) {
            self.advance_window()?;
            return self.emit_ready();
        }
        Ok(())
    }
}

impl StreamState {
    pub(super) fn finish(mut self) -> Result<StreamReplay, StreamError> {
        if self.origin_ns.is_none() || self.imu_seen < 2 {
            return Err(ReplayError::Imu(vio_math::VioError::InvalidImuSample).into());
        }
        if !self.saw_frame {
            return Err(ReplayError::NoFrames.into());
        }
        self.emit_ready()?;
        if !self.pending.is_empty() {
            return Err(ReplayError::FrameOutsideImuSpan.into());
        }
        while self.imu.len() > 2 {
            self.advance_window()?;
        }
        if let Some(&last) = self.imu.last() {
            let mut motion = self
                .at_end
                .clone()
                .or(self.motion.clone())
                .expect("integrator");
            motion.reset();
            let start = MotionSample {
                timestamp_ns: 0,
                ..last
            };
            let end = MotionSample {
                timestamp_ns: 1,
                ..last
            };
            motion.integrate(&[start, end])?;
        }
        Ok(StreamReplay {
            poses: self.poses,
            peak_resident: self.peak_resident,
        })
    }
}
