//! Refits a winning two-point translation over its full inlier set.

use vio_math::{Cholesky, Matrix, Scalar, So3, Vec3, VioError};

use crate::{
    ransac::{RansacError, RansacResult},
    twopoint::BearingMatch,
};

/// Refines the translation returned by [`crate::ransac::two_point`].
///
/// The refined unit model minimizes the summed squared epipolar residuals of
/// the masked inliers, with a nonnegative dot product with the original model.
/// The original model and mask are kept when the inlier count at `threshold`
/// would drop, when the inlier normals are all parallel, when the fit does not
/// converge or when a value is non-finite or a ray is zero.
/// Mask entries follow input order. Extra entries are left untouched.
pub fn refine_two_point(
    matches: &[BearingMatch<f64>],
    rotation: &So3<f64>,
    threshold: f64,
    estimate: RansacResult<Vec3<f64>>,
    inliers: &mut [bool],
) -> Result<RansacResult<Vec3<f64>>, RansacError> {
    if !threshold.is_finite() {
        return Err(RansacError::InvalidInput(VioError::NonFiniteInput));
    }
    if threshold <= 0.0 {
        return Err(RansacError::InvalidInput(VioError::InvalidParameter));
    }
    if inliers.len() < matches.len() {
        return Err(RansacError::InsufficientCapacity);
    }
    let Ok(mut model) = fit(matches, rotation, inliers) else {
        return Ok(estimate);
    };
    let original = estimate.model.into_rows();
    let fitted = model.into_rows();
    let dot: f64 = (0..3).map(|i| fitted[i][0] * original[i][0]).sum();
    if !dot.is_finite() {
        return Ok(estimate);
    }
    if dot < 0.0 {
        model = Vec3::from_rows(fitted.map(|[v]| [-v]));
    }
    let is_inlier = |pair: &BearingMatch<f64>| {
        let residual = pair.epipolar_residual(rotation, &model);
        residual.map(|value| value.abs() <= threshold)
    };
    let count = matches.iter().try_fold(0, |count, pair| {
        is_inlier(pair).map(|inlier| count + usize::from(inlier))
    });
    let inlier_count = match count {
        Ok(count) if count >= estimate.inlier_count => count,
        _ => return Ok(estimate),
    };
    for (slot, pair) in inliers.iter_mut().zip(matches) {
        *slot = is_inlier(pair).map_err(RansacError::InvalidInput)?;
    }
    Ok(RansacResult {
        model,
        inlier_count,
        ..estimate
    })
}

/// Smallest eigenvector of the summed outer products of the inlier normals,
/// found by inverse iteration on a slightly shifted Cholesky factor.
fn fit(
    matches: &[BearingMatch<f64>],
    rotation: &So3<f64>,
    inliers: &[bool],
) -> Result<Vec3<f64>, VioError> {
    let mut sum = [[0.0; 3]; 3];
    let mut first: Option<Vec3<f64>> = None;
    let mut independent = false;
    for (pair, _) in matches.iter().zip(inliers).filter(|(_, &used)| used) {
        let normal = pair.epipolar_normal(rotation)?;
        let length = normal.checked_norm()?;
        if length * length > f64::EPSILON {
            match first {
                Some(reference) => {
                    let sine = reference.cross(&normal)?.checked_norm()?
                        / (reference.checked_norm()? * length);
                    independent |= sine * sine > f64::EPSILON;
                }
                None => first = Some(normal),
            }
        }
        let n = normal.into_rows().map(|[v]| v);
        for (row, a) in sum.iter_mut().zip(n) {
            row.iter_mut().zip(n).for_each(|(entry, b)| *entry += a * b);
        }
    }
    if !independent {
        return Err(VioError::SingularMatrix);
    }
    let shift = (sum[0][0] + sum[1][1] + sum[2][2]) * 1e-12;
    let factor = Cholesky::factor(&Matrix::from_rows(sum), shift)?;
    // The longest inverse column has a large share of the wanted direction.
    let mut inverse = Matrix::<f64, 3, 3>::zeros();
    factor.inverse_columns([0, 1, 2], &mut inverse)?;
    let mut start = Vec3::zeros();
    let mut longest = 0.0;
    for column in inverse.transpose().into_rows() {
        let column = Vec3::from_rows(column.map(|v| [v]));
        let length = column.checked_norm()?;
        if length > longest {
            (start, longest) = (column, length);
        }
    }
    let mut direction = normalized(start)?;
    for _ in 0..100 {
        let next = normalized(factor.solve(&direction)?)?;
        let (a, b) = (next.into_rows(), direction.into_rows());
        let change: f64 = (0..3).map(|i| Scalar::abs(a[i][0] - b[i][0])).sum();
        direction = next;
        if change <= 1e-10 {
            return Ok(direction);
        }
    }
    Err(VioError::ConvergenceFailure)
}

fn normalized(vector: Vec3<f64>) -> Result<Vec3<f64>, VioError> {
    let length = vector.checked_norm()?;
    if length == 0.0 {
        return Err(VioError::SingularMatrix);
    }
    Ok(Vec3::from_rows(vector.into_rows().map(|[v]| [v / length])))
}
