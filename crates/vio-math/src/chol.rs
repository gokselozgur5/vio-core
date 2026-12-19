use crate::{checked_sqrt, Matrix, Scalar, VioError};
use core::ops::{Div, Mul, Sub};

/// A lower-triangular Cholesky factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cholesky<T, const N: usize>(Matrix<T, N, N>);

impl<T, const N: usize> Cholesky<T, N>
where
    T: Scalar + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Factors a positive-definite matrix from its lower triangle.
    pub fn factor(matrix: &Matrix<T, N, N>) -> Result<Self, VioError> {
        let mut lower = [[T::ZERO; N]; N];
        for (i, row) in matrix.into_rows().iter().enumerate() {
            let (previous, remaining) = lower.split_at_mut(i);
            let current = &mut remaining[0];
            for (j, prior) in previous.iter().enumerate() {
                let mut value = row[j];
                for (&left, &right) in current[..j].iter().zip(prior) {
                    value = value - left * right;
                }
                current[j] = finite(value / prior[j])?;
            }
            let mut pivot = row[i];
            for &entry in &current[..i] {
                pivot = pivot - entry * entry;
            }
            if finite(pivot)? <= T::ZERO {
                return Err(VioError::SingularMatrix);
            }
            current[i] = checked_sqrt(pivot)?;
        }
        Ok(Self(Matrix::from_rows(lower)))
    }

    /// Returns the lower-triangular factor.
    pub fn lower(&self) -> &Matrix<T, N, N> {
        &self.0
    }
}

fn finite<T: Scalar>(value: T) -> Result<T, VioError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(VioError::NonFiniteInput)
}
