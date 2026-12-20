use std::path::PathBuf;
use vio_math::VioError;

/// A typed failure while reading an EuRoC directory.
#[derive(Debug)]
pub enum EurocError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    MissingFile {
        path: PathBuf,
    },
    InvalidRecord {
        path: PathBuf,
        line: usize,
    },
    InvalidNumber {
        path: PathBuf,
        line: usize,
        error: VioError,
    },
    UnorderedImu {
        path: PathBuf,
        line: usize,
    },
    UnpairedView {
        path: PathBuf,
        line: usize,
        timestamp_ns: i64,
    },
    InvalidCalibration {
        path: PathBuf,
        error: VioError,
    },
}

impl std::fmt::Display for EurocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::MissingFile { path } => write!(f, "missing file {}", path.display()),
            Self::InvalidRecord { path, line } => {
                write!(f, "{}:{line}: invalid record", path.display())
            }
            Self::InvalidNumber { path, line, error } => {
                write!(f, "{}:{line}: {error:?}", path.display())
            }
            Self::UnorderedImu { path, line } => {
                write!(f, "{}:{line}: unordered inertial sample", path.display())
            }
            Self::UnpairedView {
                path,
                line,
                timestamp_ns,
            } => write!(
                f,
                "{}:{line}: unpaired camera view at {timestamp_ns}",
                path.display()
            ),
            Self::InvalidCalibration { path, error } => {
                write!(f, "{}: {error:?}", path.display())
            }
        }
    }
}

impl std::error::Error for EurocError {}
