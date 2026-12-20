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
