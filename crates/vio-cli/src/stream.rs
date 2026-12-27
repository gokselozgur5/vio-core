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

/// Replays timestamped records while retaining at most `max_resident` samples.
///
/// One byte order mark at the start of the input is ignored.
pub fn replay_stream(
    input: impl std::io::BufRead,
    max_resident: usize,
) -> Result<StreamReplay, StreamError> {
    if max_resident == 0 {
        return Err(StreamError::ZeroLimit);
    }
    let mut state = WindowState::new(max_resident);
    for (offset, line) in input.lines().enumerate() {
        let line = line?;
        let marked = line.strip_prefix('\u{feff}').filter(|_| offset == 0);
        let Some(record) = parse_line(marked.unwrap_or(&line), offset + 1)? else {
            continue;
        };
        state.retain()?;
        match record {
            Record::Imu(sample) => state.push_imu(sample)?,
            Record::Frame(frame) => state.push_frame(frame)?,
        }
    }
    state.finish()
}
