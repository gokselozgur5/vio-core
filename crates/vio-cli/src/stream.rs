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
