use crate::stream_window::StreamState as WindowState;
use crate::{parse_frame, parse_imu, FrameRecord, RecordError, ReplayError, TimedPose};
use vio_imu::MotionSample;

/// Poses from a streamed replay and the peak retained input samples.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamReplay {
    pub poses: Vec<TimedPose>,
    pub peak_resident: usize,
}

/// Why a bounded replay stream could not finish.
#[derive(Debug)]
pub enum StreamError {
    Io(std::io::Error),
    Record { line: usize, error: RecordError },
    Replay(ReplayError),
    ZeroLimit,
    ResidentLimit { limit: usize },
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Record { line, error } => write!(f, "input line {line}: {error:?}"),
            Self::Replay(error) => write!(f, "{error}"),
            Self::ZeroLimit => f.write_str("resident sample limit must be positive"),
            Self::ResidentLimit { limit } => {
                write!(f, "resident samples exceeded the limit of {limit}")
            }
        }
    }
}

impl std::error::Error for StreamError {}

impl From<ReplayError> for StreamError {
    fn from(error: ReplayError) -> Self {
        Self::Replay(error)
    }
}

impl From<vio_math::VioError> for StreamError {
    fn from(error: vio_math::VioError) -> Self {
        Self::Replay(error.into())
    }
}

impl From<std::io::Error> for StreamError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

fn parse_line(line: &str, index: usize) -> Result<Option<Record>, StreamError> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    let (tag, payload) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let record = match tag {
        "imu" => Record::Imu(
            parse_imu(payload).map_err(|error| StreamError::Record { line: index, error })?,
        ),
        "frame" => {
            let record =
                parse_frame(payload).map_err(|error| StreamError::Record { line: index, error })?;
            record
                .as_frame()
                .map_err(|error| StreamError::Record { line: index, error })?;
            Record::Frame(record)
        }
        _ => {
            return Err(StreamError::Record {
                line: index,
                error: RecordError::UnknownRecord,
            })
        }
    };
    Ok(Some(record))
}

enum Record {
    Imu(MotionSample<f64>),
    Frame(FrameRecord),
}

struct StreamState {
    limit: usize,
    resident: usize,
    peak_resident: usize,
    last_imu_ns: Option<i64>,
    last_frame_ns: Option<i64>,
    imu: Vec<MotionSample<f64>>,
    frames: Vec<FrameRecord>,
}

impl StreamState {
    fn retain(&mut self) -> Result<(), StreamError> {
        self.resident += 1;
        self.peak_resident = self.peak_resident.max(self.resident);
        if self.resident > self.limit {
            Err(StreamError::ResidentLimit { limit: self.limit })
        } else {
            Ok(())
        }
    }

    fn release(&mut self) {
        self.resident = self.resident.saturating_sub(1);
    }
}

/// Replays timestamped records while retaining at most `max_resident` samples.
pub fn replay_stream(
    input: impl std::io::BufRead,
    max_resident: usize,
) -> Result<StreamReplay, StreamError> {
    if max_resident == 0 {
        return Err(StreamError::ZeroLimit);
    }
    let mut window = WindowState::new(max_resident);
    let mut state = StreamState {
        limit: max_resident,
        resident: 0,
        peak_resident: 0,
        last_imu_ns: None,
        last_frame_ns: None,
        imu: Vec::new(),
        frames: Vec::new(),
    };
    for (offset, line) in input.lines().enumerate() {
        match parse_line(&line?, offset + 1)? {
            Some(Record::Imu(sample)) => {
                state.retain()?;
                window.retain()?;
                window.push_imu(sample)?;
                if state
                    .last_imu_ns
                    .is_some_and(|previous| sample.timestamp_ns <= previous)
                {
                    return Err(ReplayError::Imu(vio_math::VioError::NonMonotonicTimestamp).into());
                }
                state.last_imu_ns = Some(sample.timestamp_ns);
                state.imu.push(sample);
                state.release();
            }
            Some(Record::Frame(record)) => {
                state.retain()?;
                window.retain()?;
                let frame = record.as_frame().expect("frame layout checked at parse");
                window.push_frame(frame.timestamp_ns)?;
                if state
                    .last_frame_ns
                    .is_some_and(|previous| frame.timestamp_ns < previous)
                {
                    return Err(ReplayError::FrameOrder.into());
                }
                state.last_frame_ns = Some(frame.timestamp_ns);
                state.frames.push(record);
                state.release();
            }
            None => {}
        }
    }
    let frames = state
        .frames
        .iter()
        .map(|record| record.as_frame().expect("frame layout checked at parse"))
        .collect::<Vec<_>>();
    let poses = crate::replay(&state.imu, &frames)?;
    let finished = window.finish()?;
    Ok(StreamReplay {
        poses,
        peak_resident: finished.peak_resident,
    })
}
