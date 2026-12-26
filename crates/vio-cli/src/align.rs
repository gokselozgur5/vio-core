use crate::TimedPose;
use vio_math::{estimate_similarity, Matrix, Se3, Sim3, So3, Vec3, VioError};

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

fn covariance(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    source_center: [f64; 3],
    target_center: [f64; 3],
) -> Result<[[f64; 3]; 3], AlignError> {
    let mut cov = [[0.0; 3]; 3];
    for (src, dst) in source.iter().zip(target) {
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += (dst[i] - target_center[i]) * (src[j] - source_center[j]);
                if !cov[i][j].is_finite() {
                    return Err(AlignError::NonFiniteInput);
                }
            }
        }
    }
    Ok(cov)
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

fn proper_rotation(cov: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], AlignError> {
    let gram = mul(transpose(cov), cov);
    let (vectors, values) = jacobi_eigen(gram);
    let mut left = [[0.0; 3]; 3];
    for (col, sigma) in values.iter().map(|value| value.sqrt()).enumerate() {
        for row in 0..3 {
            let mapped = (0..3).map(|k| cov[row][k] * vectors[k][col]).sum::<f64>();
            left[row][col] = if sigma > 1e-15 { mapped / sigma } else { 0.0 };
        }
    }
    for col in 0..2 {
        if col == 1 {
            let dot = (0..3).map(|row| left[row][1] * left[row][0]).sum::<f64>();
            for axis in &mut left {
                axis[1] -= dot * axis[0];
            }
        }
        let norm = left
            .iter()
            .map(|row| row[col] * row[col])
            .sum::<f64>()
            .sqrt();
        if norm <= 1e-12 {
            return Err(AlignError::Unobservable);
        }
        for row in &mut left {
            row[col] /= norm;
        }
    }
    let a = [left[0][0], left[1][0], left[2][0]];
    let b = [left[0][1], left[1][1], left[2][1]];
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let axis = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if axis <= 1e-12 {
        return Err(AlignError::Unobservable);
    }
    for (row, value) in left.iter_mut().zip(cross) {
        row[2] = value / axis;
    }
    let mut rotation = mul(left, transpose(vectors));
    if det(rotation) < 0.0 {
        for row in &mut left {
            row[2] = -row[2];
        }
        rotation = mul(left, transpose(vectors));
    }
    rotation
        .iter()
        .flatten()
        .all(|entry| entry.is_finite())
        .then_some(rotation)
        .ok_or(AlignError::NonFiniteInput)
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
    let cov = covariance(&source, &target, source_center, target_center)?;
    if cov.iter().flatten().all(|entry| *entry == 0.0) {
        return Err(AlignError::Unobservable);
    }
    if !det(mul(cov, transpose(cov))).is_finite() {
        return Err(AlignError::NonFiniteInput);
    }
    let gram = core::array::from_fn(|i| {
        core::array::from_fn(|j| (0..3).map(|k| cov[k][i] * cov[k][j]).sum::<f64>())
    });
    let (_vectors, values) = jacobi_eigen(gram);
    if values[1] <= 1e-24 * values[0].max(1.0) {
        return Err(AlignError::Unobservable);
    }
    let rotation = proper_rotation(cov)?;
    if det(rotation) <= 0.0 {
        return Err(AlignError::Unobservable);
    }
    let rot = So3::from_matrix(Matrix::from_rows(rotation))?;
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
