use crate::{RecordError, ReplayError, TimedPose};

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

/// Replays timestamped records while retaining at most `max_resident` samples.
pub fn replay_stream(
    _input: impl std::io::BufRead,
    _max_resident: usize,
) -> Result<StreamReplay, StreamError> {
    Err(StreamError::ZeroLimit)
}
