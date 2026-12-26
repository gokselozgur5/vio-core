use crate::TimedPose;
use vio_math::{estimate_similarity, Se3, Sim3, Vec3, VioError};

/// Why two pose tracks could not be aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignError {
    LengthMismatch,
    TooFewPoses,
    NonFiniteInput,
    Unobservable,
    Rotation(VioError),
}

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

fn jacobi_eigen(mut gram: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut vectors: [[f64; 3]; 3] =
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    for _ in 0..32 {
        let (p, q) = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .max_by(|&(i, j), &(k, l)| gram[i][j].abs().total_cmp(&gram[k][l].abs()))
            .unwrap();
        if gram[p][q].abs() < 1e-18 {
            break;
        }
        let (app, aqq, apq) = (gram[p][p], gram[q][q], gram[p][q]);
        let tau = (aqq - app) / (2.0 * apq);
        let step = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let cosine = 1.0 / (1.0 + step * step).sqrt();
        let sine = step * cosine;
        for k in 0..3 {
            if k != p && k != q {
                let (aik, akq) = (gram[k][p], gram[k][q]);
                gram[k][p] = cosine * aik - sine * akq;
                gram[p][k] = gram[k][p];
                gram[k][q] = sine * aik + cosine * akq;
                gram[q][k] = gram[k][q];
            }
            let (vkp, vkq) = (vectors[k][p], vectors[k][q]);
            vectors[k][p] = cosine * vkp - sine * vkq;
            vectors[k][q] = sine * vkp + cosine * vkq;
        }
        gram[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
        gram[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
        gram[p][q] = 0.0;
        gram[q][p] = 0.0;
    }
    let values = [gram[0][0], gram[1][1], gram[2][2]];
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
    let sorted = core::array::from_fn(|r| core::array::from_fn(|c| vectors[r][order[c]]));
    (sorted, order.map(|i| values[i].max(0.0)))
}

fn det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    core::array::from_fn(|i| core::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    core::array::from_fn(|i| core::array::from_fn(|j| m[j][i]))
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
