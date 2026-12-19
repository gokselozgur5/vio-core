use crate::{Matrix, Scalar, VioError};
use core::ops::{Add, Div, Mul, Sub};

pub fn solve_least_squares<T, const M: usize, const N: usize>(
    matrix: &Matrix<T, M, N>,
    rhs: &Matrix<T, M, 1>,
) -> Result<Matrix<T, N, 1>, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    if M < N || N == 0 {
        return Err(VioError::InvalidParameter);
    }
    let mut upper = matrix.into_rows();
    let mut transformed = rhs.into_rows();
    for col in 0..N {
        let (top, lower) = upper.split_at_mut(col + 1);
        let (fixed, trailing) = transformed.split_at_mut(col + 1);
        let pivot = &mut top[col];
        for (row, rhs_row) in lower.iter_mut().zip(trailing) {
            let (a, b) = (pivot[col], row[col]);
            if b == T::ZERO {
                continue;
            }
            let scale = if a.abs() > b.abs() { a.abs() } else { b.abs() };
            let (a, b) = (a / scale, b / scale);
            let norm = (a * a + b * b).sqrt();
            let (c, s) = (a / norm, b / norm);
            let left = pivot[col..].iter_mut().chain(&mut fixed[col]);
            let right = row[col..].iter_mut().chain(rhs_row);
            for (x, y) in left.zip(right) {
                (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
            }
        }
    }
    let mut solution = [[T::ZERO]; N];
    for (i, row) in upper[..N].iter().enumerate().rev() {
        let value = row[i + 1..]
            .iter()
            .zip(&solution[i + 1..])
            .fold(transformed[i][0], |value, (&a, &[x])| value - a * x);
        if row[i] == T::ZERO {
            return Err(VioError::SingularMatrix);
        }
        solution[i][0] = value / row[i];
    }
    Ok(Matrix::from_rows(solution))
}
