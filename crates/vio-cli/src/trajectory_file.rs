use crate::TimedPose;
use std::io::BufRead;
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

const POSE_COLUMNS: &str = "x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";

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

fn parse_row(line: usize, row: &str) -> Result<TimedPose, TrajectoryError> {
    let invalid = || TrajectoryError::InvalidRecord { line };
    let rejected = |error| TrajectoryError::InvalidPose { line, error };
    let (stamp, rest) = row.split_once(',').ok_or_else(invalid)?;
    let timestamp_ns = stamp.parse().map_err(|_| invalid())?;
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
    let rot = So3::from_matrix(Matrix::from_rows(rows)).map_err(rejected)?;
    let trans = Vec3::from_rows([[v[0]], [v[1]], [v[2]]]);
    let pose = Se3 { rot, trans };
    Ok(TimedPose { timestamp_ns, pose })
}

/// Reads poses in the column layout of [`crate::write_poses`].
pub fn read_poses(input: impl BufRead) -> Result<Vec<TimedPose>, TrajectoryError> {
    let mut lines = input.lines();
    let header = lines.next().ok_or(TrajectoryError::InvalidHeader)?;
    let header = header.map_err(TrajectoryError::Io)?;
    if header.split_once(',') != Some(("timestamp_ns", POSE_COLUMNS)) {
        return Err(TrajectoryError::InvalidHeader);
    }
    lines
        .zip(2..)
        .map(|(row, line)| parse_row(line, &row.map_err(TrajectoryError::Io)?))
        .collect()
}
