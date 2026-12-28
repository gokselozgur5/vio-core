use crate::TimedPose;
use std::fmt;
use vio_math::{estimate_similarity, Se3, Sim3, So3, Vec3, VioError};

/// Why two pose tracks could not be aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignError {
    LengthMismatch,
    TooFewPoses,
    NonFiniteInput,
    Unobservable,
    Rotation(VioError),
}

impl fmt::Display for AlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => f.write_str("the tracks differ in length"),
            Self::TooFewPoses => f.write_str("too few poses to align"),
            Self::NonFiniteInput => f.write_str("non-finite input"),
            Self::Unobservable => f.write_str("the alignment is not observable"),
            Self::Rotation(error) => write!(f, "rotation failed: {error:?}"),
        }
    }
}

impl std::error::Error for AlignError {}

impl From<VioError> for AlignError {
    fn from(error: VioError) -> Self {
        match error {
            VioError::NonFiniteInput => Self::NonFiniteInput,
            other => Self::Rotation(other),
        }
    }
}

fn translation(pose: &TimedPose) -> Result<[f64; 3], AlignError> {
    let [[x], [y], [z]] = pose.pose.trans.into_rows();
    if [x, y, z].into_iter().all(f64::is_finite) {
        Ok([x, y, z])
    } else {
        Err(AlignError::NonFiniteInput)
    }
}

fn centroid(points: &[[f64; 3]]) -> Result<[f64; 3], AlignError> {
    let mut sum = [0.0; 3];
    for point in points {
        for (total, value) in sum.iter_mut().zip(point) {
            *total += *value;
            if !total.is_finite() {
                return Err(AlignError::NonFiniteInput);
            }
        }
    }
    let n = points.len() as f64;
    Ok(sum.map(|value| value / n))
}

fn spread(points: &[[f64; 3]], center: [f64; 3]) -> f64 {
    points
        .iter()
        .map(|point| {
            point
                .iter()
                .zip(center)
                .map(|(value, origin)| (value - origin).powi(2))
                .sum::<f64>()
        })
        .sum()
}

type Points = Vec<[f64; 3]>;

/// Translations of two tracks, checked for length, count and finiteness.
fn correspondences(
    estimated: &[TimedPose],
    reference: &[TimedPose],
) -> Result<(Points, Points), AlignError> {
    if estimated.len() != reference.len() {
        return Err(AlignError::LengthMismatch);
    }
    if estimated.len() < 3 {
        return Err(AlignError::TooFewPoses);
    }
    let source = estimated
        .iter()
        .map(translation)
        .collect::<Result<Vec<_>, _>>()?;
    let target = reference
        .iter()
        .map(translation)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((source, target))
}

/// Completes `rot` with the translation that maps one centroid onto the other.
fn transform_from_centroids(
    rot: So3<f64>,
    source_center: [f64; 3],
    target_center: [f64; 3],
) -> Result<Se3<f64>, AlignError> {
    let origin = rot.act(&Vec3::from_rows(source_center.map(|value| [value])))?;
    let [[x], [y], [z]] = origin.into_rows();
    let trans = Vec3::from_rows([
        [target_center[0] - x],
        [target_center[1] - y],
        [target_center[2] - z],
    ]);
    if trans
        .into_rows()
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        Ok(Se3 { rot, trans })
    } else {
        Err(AlignError::NonFiniteInput)
    }
}

/// Fits a rigid transform from estimated pose translations onto the reference.
///
/// Correspondences follow input order. Scale is held at one.
pub fn align_rigid(
    estimated: &[TimedPose],
    reference: &[TimedPose],
) -> Result<Se3<f64>, AlignError> {
    let (source, target) = correspondences(estimated, reference)?;
    let source_center = centroid(&source)?;
    let target_center = centroid(&target)?;
    if spread(&source, source_center) <= 0.0 || spread(&target, target_center) <= 0.0 {
        return Err(AlignError::Unobservable);
    }
    let rot = align_similarity(estimated, reference)?.rot;
    transform_from_centroids(rot, source_center, target_center)
}

/// Fits a heading and a translation from estimated pose translations onto the reference.
///
/// z is the gravity axis of both tracks. Only the angle about z is fitted, so a
/// tilt of the estimate against gravity stays in the error. This is the choice
/// for a visual-inertial estimate. Correspondences follow input order, at least
/// three poses are needed, and scale is held at one.
pub fn align_heading(
    estimated: &[TimedPose],
    reference: &[TimedPose],
) -> Result<Se3<f64>, AlignError> {
    let (source, target) = correspondences(estimated, reference)?;
    let source_center = centroid(&source)?;
    let target_center = centroid(&target)?;
    let (mut a, mut b, mut p, mut q) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (from, to) in source.iter().zip(&target) {
        let e = [from[0] - source_center[0], from[1] - source_center[1]];
        let r = [to[0] - target_center[0], to[1] - target_center[1]];
        a += e[0] * r[0] + e[1] * r[1];
        b += e[0] * r[1] - e[1] * r[0];
        p += e[0] * e[0] + e[1] * e[1];
        q += r[0] * r[0] + r[1] * r[1];
    }
    if ![a, b, p, q].into_iter().all(f64::is_finite) {
        return Err(AlignError::NonFiniteInput);
    }
    // A horizontal extent at the rounding level of the centroid is no heading.
    let n = source.len() as f64;
    let flat = |points: &[[f64; 3]], sum: f64| {
        let m = points.iter().fold(0.0_f64, |m, point| {
            m.max(point[0].abs()).max(point[1].abs())
        });
        sum <= 2.0 * n * (n * f64::EPSILON * m).powi(2)
    };
    if flat(&source, p) || flat(&target, q) {
        return Err(AlignError::Unobservable);
    }
    // Below the rounding level of the two sums the angle is noise.
    if a.hypot(b) <= f64::EPSILON * source.len() as f64 * (p + q) {
        return Err(AlignError::Unobservable);
    }
    let rot = So3::exp(&Vec3::from_rows([[0.0], [0.0], [b.atan2(a)]]))?;
    transform_from_centroids(rot, source_center, target_center)
}

/// Fits a similarity transform from estimated pose translations onto the reference.
///
/// Correspondences follow input order. Unlike [`align_rigid`], scale is fitted.
/// Point sets without a unique rotation are reported as `Unobservable`.
pub fn align_similarity(
    estimated: &[TimedPose],
    reference: &[TimedPose],
) -> Result<Sim3<f64>, AlignError> {
    let (source, target) = correspondences(estimated, reference)?;
    let vectors = |points: Vec<[f64; 3]>| -> Vec<Vec3<f64>> {
        points
            .into_iter()
            .map(|point| Vec3::from_rows(point.map(|value| [value])))
            .collect()
    };
    let weights = vec![1.0; source.len()];
    estimate_similarity(&vectors(source), &vectors(target), &weights).map_err(|error| match error {
        VioError::SingularMatrix => AlignError::Unobservable,
        other => other.into(),
    })
}
