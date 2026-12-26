use vio_math::VioError;

/// A typed failure while reading a trajectory file. Lines are numbered from 1.
#[derive(Debug)]
pub enum TrajectoryError {
    Io(std::io::Error),
    InvalidHeader,
    InvalidRecord { line: usize },
    InvalidPose { line: usize, error: VioError },
}

impl std::fmt::Display for TrajectoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(source) => write!(f, "{source}"),
            Self::InvalidHeader => write!(f, "line 1: invalid header"),
            Self::InvalidRecord { line } => write!(f, "line {line}: invalid record"),
            Self::InvalidPose { line, error } => write!(f, "line {line}: {error:?}"),
        }
    }
}

impl std::error::Error for TrajectoryError {}
