use std::path::PathBuf;
use vio_math::VioError;

/// A typed failure while reading a TUM VI sequence directory.
#[derive(Debug)]
pub enum TumViError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    InvalidCalibration {
        path: PathBuf,
        error: VioError,
    },
}

impl std::fmt::Display for TumViError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::InvalidCalibration { path, error } => {
                write!(f, "{}: {error:?}", path.display())
            }
        }
    }
}

impl std::error::Error for TumViError {}

/// Kannala-Brandt (equidistant) fisheye calibration of one TUM VI camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisheyeCalibration {
    pub resolution: [usize; 2],
    /// `[fx, fy, cx, cy]` in pixels.
    pub intrinsics: [f64; 4],
    /// Angular polynomial coefficients `[k1, k2, k3, k4]`.
    pub coefficients: [f64; 4],
}
