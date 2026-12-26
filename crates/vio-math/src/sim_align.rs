use crate::Scalar;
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
