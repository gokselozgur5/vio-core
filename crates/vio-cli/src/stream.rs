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
