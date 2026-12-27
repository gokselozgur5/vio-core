use std::path::{Path, PathBuf};
use vio_imu::MotionSample;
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

/// Pinhole calibration and body-to-camera extrinsics from one EuRoC camera.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraCalibration {
    pub resolution: [usize; 2],
    pub intrinsics: [f64; 4],
    pub distortion: [f64; 4],
    pub t_bs: [[f64; 4]; 4],
}

/// One camera image record with integer nanosecond timestamp and file bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRecord {
    pub timestamp_ns: i64,
    pub filename: String,
    pub bytes: Vec<u8>,
}

/// Paired left and right camera views that share a timestamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StereoView {
    pub timestamp_ns: i64,
    pub cam0: ImageRecord,
    pub cam1: ImageRecord,
}

/// Image, calibration and inertial records loaded from an EuRoC directory.
#[derive(Debug, Clone)]
pub struct EurocSequence {
    pub imu: Vec<MotionSample<f64>>,
    pub views: Vec<StereoView>,
    pub cam0: CameraCalibration,
    pub cam1: CameraCalibration,
    pub imu_t_bs: [[f64; 4]; 4],
}

fn io_error(path: &Path, source: std::io::Error) -> EurocError {
    if source.kind() == std::io::ErrorKind::NotFound {
        EurocError::MissingFile {
            path: path.to_path_buf(),
        }
    } else {
        EurocError::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

fn csv_rows(path: &Path) -> Result<Vec<(usize, String)>, EurocError> {
    let text = std::fs::read_to_string(path).map_err(|source| io_error(path, source))?;
    // A byte order mark would keep a `#` header from being read as a comment.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    Ok(text
        .lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let line = line.trim();
            (!line.is_empty() && !line.starts_with('#')).then(|| (index + 1, line.to_string()))
        })
        .collect())
}

fn parse_i64(path: &Path, line: usize, field: &str) -> Result<i64, EurocError> {
    field.parse().map_err(|_| EurocError::InvalidRecord {
        path: path.to_path_buf(),
        line,
    })
}

fn parse_f64(path: &Path, line: usize, field: &str) -> Result<f64, EurocError> {
    let value: f64 = field.parse().map_err(|_| EurocError::InvalidRecord {
        path: path.to_path_buf(),
        line,
    })?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EurocError::InvalidNumber {
            path: path.to_path_buf(),
            line,
            error: VioError::NonFiniteInput,
        })
    }
}

fn load_imu(path: &Path) -> Result<Vec<MotionSample<f64>>, EurocError> {
    let mut samples = Vec::new();
    for (line, row) in csv_rows(path)? {
        let fields: Vec<_> = row.split(',').map(str::trim).collect();
        if fields.len() != 7 {
            return Err(EurocError::InvalidRecord {
                path: path.to_path_buf(),
                line,
            });
        }
        let timestamp_ns = parse_i64(path, line, fields[0])?;
        if samples
            .last()
            .is_some_and(|prev: &MotionSample<f64>| timestamp_ns <= prev.timestamp_ns)
        {
            return Err(EurocError::UnorderedImu {
                path: path.to_path_buf(),
                line,
            });
        }
        samples.push(MotionSample {
            timestamp_ns,
            angular_velocity: vio_math::Vec3::from_rows([
                [parse_f64(path, line, fields[1])?],
                [parse_f64(path, line, fields[2])?],
                [parse_f64(path, line, fields[3])?],
            ]),
            acceleration: vio_math::Vec3::from_rows([
                [parse_f64(path, line, fields[4])?],
                [parse_f64(path, line, fields[5])?],
                [parse_f64(path, line, fields[6])?],
            ]),
        });
    }
    Ok(samples)
}

fn load_camera_csv(path: &Path) -> Result<Vec<(usize, i64, String)>, EurocError> {
    let mut rows = Vec::new();
    for (line, row) in csv_rows(path)? {
        let (stamp, filename) = row.split_once(',').ok_or(EurocError::InvalidRecord {
            path: path.to_path_buf(),
            line,
        })?;
        let timestamp_ns = parse_i64(path, line, stamp.trim())?;
        let filename = filename.trim();
        if filename.is_empty() || filename.contains('/') || filename.contains('\\') {
            return Err(EurocError::InvalidRecord {
                path: path.to_path_buf(),
                line,
            });
        }
        if rows
            .last()
            .is_some_and(|prev: &(usize, i64, String)| timestamp_ns <= prev.1)
        {
            return Err(EurocError::InvalidRecord {
                path: path.to_path_buf(),
                line,
            });
        }
        rows.push((line, timestamp_ns, filename.to_string()));
    }
    Ok(rows)
}

fn read_image(dir: &Path, filename: &str) -> Result<Vec<u8>, EurocError> {
    let path = dir.join(filename);
    std::fs::read(&path).map_err(|source| io_error(&path, source))
}

fn yaml_text(path: &Path) -> Result<String, EurocError> {
    let text = std::fs::read_to_string(path).map_err(|source| io_error(path, source))?;
    // A byte order mark is not white space, so it would stay before the first key.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    Ok(text.lines().map(uncommented).collect::<Vec<_>>().join("\n"))
}

// A `#` at the start of a line or after whitespace starts a comment.
fn uncommented(line: &str) -> &str {
    let end = line
        .match_indices('#')
        .map(|(index, _)| index)
        .find(|&index| {
            let before = line[..index].chars().next_back();
            before.is_none_or(char::is_whitespace)
        });
    &line[..end.unwrap_or(line.len())]
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

// The value of the only `key` at `indent`, up to the next key at that depth or above.
fn yaml_value<'a>(text: &'a str, indent: usize, key: &str) -> Option<&'a str> {
    let mut found = None;
    let mut end = text.len();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let entry = line.trim_start();
        let value = entry
            .strip_prefix(key)
            .and_then(|rest| rest.trim_start().strip_prefix(':'))
            .filter(|_| indent_of(line) == indent);
        if found.is_some() && indent_of(line) <= indent && entry.contains(':') {
            end = end.min(offset);
        }
        if let Some(value) = value {
            if found.is_some() {
                return None;
            }
            found = Some(offset + line.len() - value.len());
        }
        offset += line.len();
    }
    found.map(|start| &text[start..end])
}

fn yaml_numbers(path: &Path, value: Option<&str>, count: usize) -> Result<Vec<f64>, EurocError> {
    let rest = value.ok_or(EurocError::InvalidCalibration {
        path: path.to_path_buf(),
        error: VioError::InvalidParameter,
    })?;
    // The list must stand directly after its key, not under a nested key.
    let rest = rest.trim_start();
    let end =
        rest.find(']')
            .filter(|_| rest.starts_with('['))
            .ok_or(EurocError::InvalidCalibration {
                path: path.to_path_buf(),
                error: VioError::InvalidParameter,
            })?;
    let body = &rest[1..end];
    let mut values = Vec::new();
    for field in body.split(',') {
        let field = field.trim();
        if field.is_empty() {
            continue;
        }
        let value: f64 = field.parse().map_err(|_| EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        })?;
        if !value.is_finite() {
            return Err(EurocError::InvalidCalibration {
                path: path.to_path_buf(),
                error: VioError::NonFiniteInput,
            });
        }
        values.push(value);
    }
    if values.len() != count {
        return Err(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        });
    }
    Ok(values)
}

fn yaml_token<'a>(path: &Path, text: &'a str, key: &str) -> Result<&'a str, EurocError> {
    yaml_value(text, 0, key)
        .and_then(|value| value.lines().next())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        })
}

fn matrix4(values: &[f64]) -> [[f64; 4]; 4] {
    [
        [values[0], values[1], values[2], values[3]],
        [values[4], values[5], values[6], values[7]],
        [values[8], values[9], values[10], values[11]],
        [values[12], values[13], values[14], values[15]],
    ]
}

// Every entry of R*R^T - I and |det(R) - 1| is at most 1e-5.
fn is_rotation(rows: &[[f64; 4]; 4]) -> bool {
    let [a, b, c] = [0, 1, 2].map(|i| [rows[i][0], rows[i][1], rows[i][2]]);
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let det = dot(
        a,
        [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ],
    );
    let gram = [(a, a), (b, b), (c, c), (a, b), (a, c), (b, c)];
    let ideal = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let close = |value: f64, target: f64| (value - target).abs() <= 1e-5;
    close(det, 1.0)
        && gram
            .iter()
            .zip(ideal)
            .all(|(&(u, v), t)| close(dot(u, v), t))
}

fn load_t_bs(path: &Path, text: &str) -> Result<[[f64; 4]; 4], EurocError> {
    // `data` belongs to T_BS only when it is one of the lines indented under it.
    let data = yaml_value(text, 0, "T_BS")
        .and_then(|section| section.split_once('\n'))
        .and_then(|(_, children)| {
            let first = children.lines().find(|line| !line.trim().is_empty())?;
            let indent = indent_of(first);
            yaml_value(children, indent, "data").filter(|_| indent > 0)
        });
    let t_bs = matrix4(&yaml_numbers(path, data, 16)?);
    if t_bs[3] != [0.0, 0.0, 0.0, 1.0] || !is_rotation(&t_bs) {
        return Err(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        });
    }
    Ok(t_bs)
}

fn load_camera_calibration(path: &Path) -> Result<CameraCalibration, EurocError> {
    let text = yaml_text(path)?;
    if yaml_token(path, &text, "camera_model")? != "pinhole"
        || yaml_token(path, &text, "distortion_model")? != "radial-tangential"
    {
        return Err(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        });
    }
    let resolution = yaml_numbers(path, yaml_value(&text, 0, "resolution"), 2)?;
    if resolution
        .iter()
        .any(|value| *value < 1.0 || value.fract() != 0.0)
    {
        return Err(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        });
    }
    let intrinsics = yaml_numbers(path, yaml_value(&text, 0, "intrinsics"), 4)?;
    if intrinsics[0] <= 0.0 || intrinsics[1] <= 0.0 {
        return Err(EurocError::InvalidCalibration {
            path: path.to_path_buf(),
            error: VioError::InvalidParameter,
        });
    }
    let distortion = yaml_numbers(path, yaml_value(&text, 0, "distortion_coefficients"), 4)?;
    Ok(CameraCalibration {
        resolution: [resolution[0] as usize, resolution[1] as usize],
        intrinsics: [intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]],
        distortion: [distortion[0], distortion[1], distortion[2], distortion[3]],
        t_bs: load_t_bs(path, &text)?,
    })
}

fn mav0_root(root: &Path) -> PathBuf {
    let nested = root.join("mav0");
    if nested.is_dir() {
        nested
    } else {
        root.to_path_buf()
    }
}

fn load_views(mav0: &Path) -> Result<Vec<StereoView>, EurocError> {
    let cam0_csv = mav0.join("cam0/data.csv");
    let cam1_csv = mav0.join("cam1/data.csv");
    let left = load_camera_csv(&cam0_csv)?;
    let right = load_camera_csv(&cam1_csv)?;
    if left.len() != right.len() {
        return Err(EurocError::UnpairedView {
            path: cam1_csv,
            line: 0,
            timestamp_ns: 0,
        });
    }
    let mut views = Vec::with_capacity(left.len());
    for ((line, timestamp_ns, left_name), (_, right_stamp, right_name)) in
        left.into_iter().zip(right)
    {
        if timestamp_ns != right_stamp {
            return Err(EurocError::UnpairedView {
                path: cam1_csv.clone(),
                line,
                timestamp_ns,
            });
        }
        views.push(StereoView {
            timestamp_ns,
            cam0: ImageRecord {
                timestamp_ns,
                bytes: read_image(&mav0.join("cam0/data"), &left_name)?,
                filename: left_name,
            },
            cam1: ImageRecord {
                timestamp_ns: right_stamp,
                bytes: read_image(&mav0.join("cam1/data"), &right_name)?,
                filename: right_name,
            },
        });
    }
    Ok(views)
}

/// Loads EuRoC image, calibration and inertial records from a sequence directory.
pub fn load_euroc(root: impl AsRef<Path>) -> Result<EurocSequence, EurocError> {
    let mav0 = mav0_root(root.as_ref());
    let imu_csv = mav0.join("imu0/data.csv");
    let imu_yaml = mav0.join("imu0/sensor.yaml");
    Ok(EurocSequence {
        imu: load_imu(&imu_csv)?,
        views: load_views(&mav0)?,
        cam0: load_camera_calibration(&mav0.join("cam0/sensor.yaml"))?,
        cam1: load_camera_calibration(&mav0.join("cam1/sensor.yaml"))?,
        imu_t_bs: {
            let text = yaml_text(&imu_yaml)?;
            load_t_bs(&imu_yaml, &text)?
        },
    })
}
