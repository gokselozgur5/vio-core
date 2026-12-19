//! Essential matrix estimation from five calibrated bearing matches.

use vio_math::{Scalar, Vec3, VioError};

use crate::{elimination::reduce, twopoint::BearingMatch};

type EpipolarRows = [[f64; 9]; 5];

fn unit(ray: Vec3<f64>) -> Result<[f64; 3], VioError> {
    let values = ray.into_rows().map(|[v]| v);
    if !values.iter().all(|v| v.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let scale = values.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
    if scale == 0.0 {
        return Err(VioError::InvalidParameter);
    }
    let [x, y, z] = values.map(|v| v / scale);
    let norm = Scalar::sqrt(x * x + y * y + z * z);
    Ok([x / norm, y / norm, z / norm])
}

fn epipolar_rows(matches: &[BearingMatch<f64>; 5]) -> Result<EpipolarRows, VioError> {
    let mut rows = [[0.0; 9]; 5];
    for (row, pair) in rows.iter_mut().zip(matches) {
        let source = unit(pair.source)?;
        let destination = unit(pair.destination)?;
        *row = core::array::from_fn(|i| destination[i / 3] * source[i % 3]);
    }
    Ok(rows)
}

fn null_space(mut rows: EpipolarRows) -> Result<[[f64; 9]; 4], VioError> {
    let columns = reduce(&mut rows, 5, Some(9), 1e-10)?;
    Ok(core::array::from_fn(|free| {
        let mut vector = [0.0; 9];
        vector[columns[5 + free]] = 1.0;
        for (row, &pivot) in rows.iter().zip(&columns) {
            vector[pivot] = -row[5 + free];
        }
        vector
    }))
}

fn visit_candidates(
    matches: &[BearingMatch<f64>; 5],
    mut accept: impl FnMut([f64; 9]),
) -> Result<(), VioError> {
    use crate::{
        elimination::{action, characteristic, coordinates},
        essential::{constraints, validate},
        polynomial::real_roots,
    };

    let rows = epipolar_rows(matches)?;
    let basis = null_space(rows)?;
    let mut eliminated = false;
    for chart in 0..4 {
        // Cycle the four homogeneous coordinates so each can serve as w.
        let e = core::array::from_fn(|row| {
            core::array::from_fn(|col| {
                core::array::from_fn(|k| basis[(chart + k) % 4][3 * row + col])
            })
        });
        let Ok(matrix) = action(constraints(&e)) else {
            continue;
        };
        eliminated = true;
        let (roots, count) = real_roots(&characteristic(matrix));
        for root in roots[..count].iter().copied() {
            if let Some(weights) = coordinates(matrix, root) {
                let flat = core::array::from_fn(|i| {
                    e[i / 3][i % 3]
                        .iter()
                        .zip(weights)
                        .map(|(a, b)| a * b)
                        .sum()
                });
                if let Some(candidate) = validate(flat, &rows) {
                    accept(candidate);
                }
            }
        }
    }
    if eliminated {
        Ok(())
    } else {
        Err(VioError::SingularMatrix)
    }
}

/// Fixed-capacity collection of real, distinct essential matrix candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct EssentialCandidates {
    matrices: [vio_math::Matrix<f64, 3, 3>; 10],
    count: usize,
}

impl EssentialCandidates {
    /// Returns the candidates in deterministic discovery order.
    pub fn as_slice(&self) -> &[vio_math::Matrix<f64, 3, 3>] {
        &self.matrices[..self.count]
    }
}

/// Estimates essential matrices for the pose that maps source points to
/// destination points as `R * p + t`. Each candidate represents `[t]x * R`
/// up to scale and has unit Frobenius norm.
///
/// Zero rays return `InvalidParameter`. Nonfinite rays return `NonFiniteInput`.
/// Rank-deficient constraints return `SingularMatrix`. If no numerical root
/// satisfies the geometric checks, returns `ConvergenceFailure`. Roots near
/// multiplicity or with ill-conditioned eigenvectors may be omitted.
pub fn essential_candidates(
    matches: &[BearingMatch<f64>; 5],
) -> Result<EssentialCandidates, VioError> {
    use vio_math::Matrix;

    let mut result = EssentialCandidates {
        matrices: [Matrix::from_rows([[0.0; 3]; 3]); 10],
        count: 0,
    };
    visit_candidates(matches, |flat| {
        let rows = core::array::from_fn(|r| core::array::from_fn(|c| flat[r * 3 + c]));
        let duplicate = result.as_slice().iter().any(|matrix| {
            let previous = matrix.into_rows();
            [1.0, -1.0].into_iter().any(|sign| {
                previous
                    .iter()
                    .flatten()
                    .zip(flat)
                    .all(|(a, b)| (a - sign * b).abs() <= 1e-6)
            })
        });
        if !duplicate && result.count < result.matrices.len() {
            result.matrices[result.count] = Matrix::from_rows(rows);
            result.count += 1;
        }
    })?;
    if result.count == 0 {
        return Err(VioError::ConvergenceFailure);
    }
    Ok(result)
}
