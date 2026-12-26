use crate::{Scalar, Vec3, VioError};
use core::ops::{Add, Div, Mul, Sub};

/// Cyclic Jacobi sweeps: eigenvalues on the diagonal, eigenvectors in columns.
fn jacobi<T>(mut a: [[T; 4]; 4]) -> ([T; 4], [[T; 4]; 4])
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let mut v: [[T; 4]; 4] =
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { T::ONE } else { T::ZERO }));
    for _ in 0..16 {
        for (p, q) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            if a[p][q].abs() <= T::EPSILON * T::EPSILON {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (a[p][q] + a[p][q]);
            let step = T::ONE / (tau.abs() + (T::ONE + tau * tau).sqrt());
            let t = if tau < T::ZERO { T::ZERO - step } else { step };
            let c = T::ONE / (T::ONE + t * t).sqrt();
            let s = t * c;
            for row in a.iter_mut().chain(v.iter_mut()) {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            let (upper, lower) = (a[p], a[q]);
            a[p] = core::array::from_fn(|k| c * upper[k] - s * lower[k]);
            a[q] = core::array::from_fn(|k| s * upper[k] + c * lower[k]);
        }
    }
    (core::array::from_fn(|i| a[i][i]), v)
}

/// Rejects unusable input and returns the largest weight.
fn check<T: Scalar>(source: &[Vec3<T>], target: &[Vec3<T>], weights: &[T]) -> Result<T, VioError> {
    if source.len() != weights.len() || target.len() != weights.len() {
        return Err(VioError::InvalidParameter);
    }
    let points = source.iter().chain(target).flat_map(|p| p.into_rows());
    if !points
        .map(|[v]| v)
        .chain(weights.iter().copied())
        .all(T::is_finite)
    {
        return Err(VioError::NonFiniteInput);
    }
    let largest = weights
        .iter()
        .fold(T::ZERO, |m, &w| if w > m { w } else { m });
    if largest == T::ZERO || weights.iter().any(|&w| w < T::ZERO) {
        return Err(VioError::InvalidParameter);
    }
    Ok(largest)
}

/// Weighted centroids, source-to-target cross covariance and source variance.
struct Moments<T> {
    source: [T; 3],
    target: [T; 3],
    cross: [[T; 3]; 3],
    variance: T,
}

fn moments<T>(source: &[Vec3<T>], target: &[Vec3<T>], weights: &[T]) -> Result<Moments<T>, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let largest = check(source, target, weights)?;
    // Dividing by the largest weight keeps the weight sum from overflowing.
    let total = weights.iter().fold(T::ZERO, |sum, &w| sum + w / largest);
    let share = |w: T| w / largest / total;
    let mut m = Moments {
        source: [T::ZERO; 3],
        target: [T::ZERO; 3],
        cross: [[T::ZERO; 3]; 3],
        variance: T::ZERO,
    };
    for ((p, q), &w) in source.iter().zip(target).zip(weights) {
        let (p, q) = (p.into_rows(), q.into_rows());
        m.source = core::array::from_fn(|i| m.source[i] + share(w) * p[i][0]);
        m.target = core::array::from_fn(|i| m.target[i] + share(w) * q[i][0]);
    }
    for ((p, q), &w) in source.iter().zip(target).zip(weights) {
        let (p, q) = (p.into_rows(), q.into_rows());
        let p: [T; 3] = core::array::from_fn(|i| p[i][0] - m.source[i]);
        let q: [T; 3] = core::array::from_fn(|i| q[i][0] - m.target[i]);
        for (row, &a) in m.cross.iter_mut().zip(&p) {
            *row = core::array::from_fn(|j| row[j] + share(w) * a * q[j]);
        }
        m.variance = m.variance + share(w) * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    }
    Ok(m)
}
