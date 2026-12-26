use crate::TimedPose;
use std::io::BufRead;
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

const POSE_COLUMNS: &str = "x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";

/// Largest accepted deviation of a loaded rotation's row dot products from the
/// identity. Wide enough for rotations written with nine decimals or composed
/// without renormalization.
const ROTATION_TOLERANCE: f64 = 1e-6;

/// A typed failure while reading a trajectory file. Lines are numbered from 1.
#[derive(Debug)]
pub enum TrajectoryError {
    Io(std::io::Error),
    InvalidHeader,
    /// The time column is `timestamp`, without a unit.
    AmbiguousTimestampUnit,
    TimestampOverflow {
        line: usize,
    },
    InvalidRecord {
        line: usize,
    },
    InvalidPose {
        line: usize,
        error: VioError,
    },
    DecreasingTimestamp {
        line: usize,
    },
}

impl std::fmt::Display for TrajectoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(source) => write!(f, "{source}"),
            Self::InvalidHeader => write!(f, "line 1: invalid header"),
            Self::AmbiguousTimestampUnit => write!(f, "line 1: timestamp has no unit"),
            Self::TimestampOverflow { line } => write!(f, "line {line}: timestamp overflow"),
            Self::InvalidRecord { line } => write!(f, "line {line}: invalid record"),
            Self::InvalidPose { line, error } => write!(f, "line {line}: {error:?}"),
            Self::DecreasingTimestamp { line } => {
                write!(f, "line {line}: timestamp earlier than the previous row")
            }
        }
    }
}

impl std::error::Error for TrajectoryError {}

/// Scales a decimal number by `10^places` using integer arithmetic only.
/// Digits finer than one nanosecond must be zero, so nothing is rounded.
fn parse_timestamp(line: usize, field: &str, places: usize) -> Result<i64, TrajectoryError> {
    let invalid = || TrajectoryError::InvalidRecord { line };
    let overflow = || TrajectoryError::TimestampOverflow { line };
    let unsigned = field.strip_prefix('-').unwrap_or(field);
    let (whole, fraction) = match unsigned.split_once('.') {
        Some((whole, fraction)) if places > 0 && !fraction.is_empty() => (whole, fraction),
        Some(_) => return Err(invalid()),
        None => (unsigned, ""),
    };
    let mut digits = whole.bytes().chain(fraction.bytes());
    let finer = fraction.bytes().skip(places).any(|digit| digit != b'0');
    if whole.is_empty() || finer || !digits.all(|digit| digit.is_ascii_digit()) {
        return Err(invalid());
    }
    let padded = fraction.bytes().chain(std::iter::repeat(b'0')).take(places);
    let mut value = 0_i128;
    for digit in whole.bytes().chain(padded) {
        let next = value.checked_mul(10).ok_or_else(overflow)?;
        value = next
            .checked_add(i128::from(digit - b'0'))
            .ok_or_else(overflow)?;
    }
    let sign = if field.starts_with('-') { -1 } else { 1 };
    i64::try_from(sign * value).map_err(|_| overflow())
}

/// Projects a nearly orthonormal matrix back onto a rotation.
fn load_rotation(rows: [[f64; 3]; 3]) -> Result<So3<f64>, VioError> {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let near = (0..3).all(|i| {
        (0..=i).all(|j| {
            let expected = if i == j { 1.0 } else { 0.0 };
            (dot(rows[i], rows[j]) - expected).abs() <= ROTATION_TOLERANCE
        })
    });
    let [a, b, c] = rows;
    let cross = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    // A reflection is orthonormal too, so the determinant sign is checked.
    if !near || dot(a, cross) <= 0.0 {
        return Err(VioError::InvalidParameter);
    }
    So3::normalize(Matrix::from_rows(rows))
}

fn parse_row(line: usize, row: &str, places: usize) -> Result<TimedPose, TrajectoryError> {
    let invalid = || TrajectoryError::InvalidRecord { line };
    let rejected = |error| TrajectoryError::InvalidPose { line, error };
    let (stamp, rest) = row.split_once(',').ok_or_else(invalid)?;
    let timestamp_ns = parse_timestamp(line, stamp, places)?;
    let mut fields = rest.split(',');
    let mut v = [0.0_f64; 12];
    for value in &mut v {
        let field = fields.next().ok_or_else(invalid)?;
        *value = field.parse().map_err(|_| invalid())?;
        if !value.is_finite() {
            return Err(rejected(VioError::NonFiniteInput));
        }
    }
    if fields.next().is_some() {
        return Err(invalid());
    }
    let rows = [[v[3], v[4], v[5]], [v[6], v[7], v[8]], [v[9], v[10], v[11]]];
    let rot = load_rotation(rows).map_err(rejected)?;
    let trans = Vec3::from_rows([[v[0]], [v[1]], [v[2]]]);
    let pose = Se3 { rot, trans };
    Ok(TimedPose { timestamp_ns, pose })
}

/// Reads poses in the column layout of [`crate::write_poses`].
///
/// The first column declares the time unit: `timestamp_ns` holds integer
/// nanoseconds and `timestamp_s` holds decimal seconds.
///
/// A rotation is accepted when every dot product of its rows is within `1e-6`
/// of the identity and its determinant is positive. It is then projected onto
/// the nearest rotation. Other matrices return [`TrajectoryError::InvalidPose`].
///
/// A row earlier than the one before it returns [`TrajectoryError::DecreasingTimestamp`];
/// equal timestamps are accepted, so a file with two rows at the same timestamp
/// loads. [`crate::interpolate_ground_truth`] requires strictly increasing
/// timestamps in its reference and refuses such poses.
pub fn read_poses(input: impl BufRead) -> Result<Vec<TimedPose>, TrajectoryError> {
    let mut lines = input.lines();
    let header = lines.next().ok_or(TrajectoryError::InvalidHeader)?;
    let header = header.map_err(TrajectoryError::Io)?;
    let places = match header.split_once(',') {
        Some(("timestamp_ns", POSE_COLUMNS)) => 0,
        Some(("timestamp_s", POSE_COLUMNS)) => 9,
        Some(("timestamp", POSE_COLUMNS)) => return Err(TrajectoryError::AmbiguousTimestampUnit),
        _ => return Err(TrajectoryError::InvalidHeader),
    };
    let mut poses: Vec<TimedPose> = Vec::new();
    for (row, line) in lines.zip(2..) {
        let pose = parse_row(line, &row.map_err(TrajectoryError::Io)?, places)?;
        if matches!(poses.last(), Some(last) if pose.timestamp_ns < last.timestamp_ns) {
            return Err(TrajectoryError::DecreasingTimestamp { line });
        }
        poses.push(pose);
    }
    Ok(poses)
}
