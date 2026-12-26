use std::path::{Path, PathBuf};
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
    /// Row-major transform mapping IMU coordinates into camera coordinates.
    pub t_cam_imu: [[f64; 4]; 4],
}

/// Records loaded from a TUM VI sequence directory.
#[derive(Debug, Clone)]
pub struct TumViSequence {
    pub camera: FisheyeCalibration,
}

fn read(path: &Path) -> Result<Vec<u8>, TumViError> {
    std::fs::read(path).map_err(|source| TumViError::Io {
        path: path.to_path_buf(),
        source,
    })
}

// Reads the `index`th bracketed list after `key`. Lists may span lines.
fn list<const N: usize>(block: &str, key: &str, index: usize) -> Result<[f64; N], VioError> {
    let (_, rest) = block.split_once(key).ok_or(VioError::InvalidParameter)?;
    let (body, _) = rest
        .split('[')
        .nth(index + 1)
        .and_then(|body| body.split_once(']'))
        .ok_or(VioError::InvalidParameter)?;
    let values = body
        .split(',')
        .map(|field| field.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| VioError::InvalidParameter)?;
    if !values.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    values.try_into().map_err(|_| VioError::InvalidParameter)
}

fn parse_camchain(text: &str) -> Result<FisheyeCalibration, VioError> {
    let (_, rest) = text.split_once("cam0:").ok_or(VioError::InvalidParameter)?;
    let block = rest.split("\ncam1:").next().unwrap_or(rest);
    let has = |entry: &str| block.lines().any(|line| line.trim() == entry);
    let resolution = list::<2>(block, "resolution:", 0)?;
    let intrinsics = list::<4>(block, "intrinsics:", 0)?;
    if !has("camera_model: pinhole")
        || !has("distortion_model: equidistant")
        || resolution.iter().any(|v| *v < 1.0 || v.fract() != 0.0)
        || intrinsics[0] <= 0.0
        || intrinsics[1] <= 0.0
    {
        return Err(VioError::InvalidParameter);
    }
    let row = |index| list::<4>(block, "T_cam_imu:", index);
    Ok(FisheyeCalibration {
        resolution: resolution.map(|v| v as usize),
        intrinsics,
        coefficients: list(block, "distortion_coeffs:", 0)?,
        t_cam_imu: [row(0)?, row(1)?, row(2)?, row(3)?],
    })
}

/// Loads a TUM VI sequence from the directory holding `mav0` and `dso`.
pub fn load_tum_vi(root: impl AsRef<Path>) -> Result<TumViSequence, TumViError> {
    let path = root.as_ref().join("dso/camchain.yaml");
    let text = String::from_utf8_lossy(&read(&path)?).into_owned();
    let camera =
        parse_camchain(&text).map_err(|error| TumViError::InvalidCalibration { path, error })?;
    Ok(TumViSequence { camera })
}
