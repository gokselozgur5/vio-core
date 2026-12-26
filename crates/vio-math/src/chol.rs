use crate::{checked_sqrt, Matrix, Scalar, VioError};
use core::ops::{Add, Div, Mul, Sub};

/// A lower-triangular Cholesky factor of a diagonally shifted matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cholesky<T, const N: usize>(Matrix<T, N, N>);

impl<T, const N: usize> Cholesky<T, N>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Factors `matrix + damping * I` for an exactly symmetric matrix.
    ///
    /// Returns `InvalidParameter` for asymmetry or negative damping,
    /// `NonFiniteInput` for non-finite inputs or arithmetic, and
    /// `SingularMatrix` for a pivot at or below twice machine epsilon
    /// times the magnitude of its shifted diagonal entry.
    pub fn factor(matrix: &Matrix<T, N, N>, damping: T) -> Result<Self, VioError> {
        let rows = matrix.into_rows();
        if !damping.is_finite() || !rows.iter().flatten().all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        if damping < T::ZERO || *matrix != matrix.transpose() {
            return Err(VioError::InvalidParameter);
        }

        let mut lower = [[T::ZERO; N]; N];
        for (i, row) in rows.iter().enumerate() {
            let (previous, remaining) = lower.split_at_mut(i);
            let current = &mut remaining[0];
            for (j, prior) in previous.iter().enumerate() {
                let mut value = row[j];
                for (&left, &right) in current[..j].iter().zip(prior) {
                    value = value - left * right;
                }
                current[j] = finite(value / prior[j])?;
            }
            let shifted_diagonal = finite(row[i] + damping)?;
            let mut pivot = shifted_diagonal;
            for &entry in &current[..i] {
                pivot = pivot - entry * entry;
            }
            // Rounding in the factor entries and their squares can leave a
            // small positive residual after cancellation at a singular pivot.
            let roundoff = (T::EPSILON + T::EPSILON) * shifted_diagonal.abs();
            if finite(pivot)? <= roundoff {
                return Err(VioError::SingularMatrix);
            }
            current[i] = checked_sqrt(pivot)?;
        }
        Ok(Self(Matrix::from_rows(lower)))
    }

    /// Whitens residual or Jacobian columns by solving `L X = rhs`.
    ///
    /// Use the same factor for both inputs. For an undamped covariance
    /// factor, the squared norm of the whitened residual is its Mahalanobis
    /// cost. Non-finite inputs or arithmetic return `NonFiniteInput`.
    pub fn whiten<const C: usize>(
        &self,
        rhs: &Matrix<T, N, C>,
    ) -> Result<Matrix<T, N, C>, VioError> {
        let lower = self.0.into_rows();
        let mut solution = rhs.into_rows();
        for (i, row) in lower.iter().enumerate() {
            let (previous, remaining) = solution.split_at_mut(i);
            for (column, entry) in remaining[0].iter_mut().enumerate() {
                let mut value = finite(*entry)?;
                for (&coefficient, solved) in row.iter().zip(previous.iter()) {
                    value = value - coefficient * solved[column];
                }
                *entry = finite(value / row[i])?;
            }
        }
        Ok(Matrix::from_rows(solution))
    }

    /// Solves `L L^T x = rhs` using this factor.
    ///
    /// For a least-squares update, pass the negative gradient as `rhs`.
    /// Returns `NonFiniteInput` for a non-finite right-hand side or arithmetic.
    pub fn solve(&self, rhs: &Matrix<T, N, 1>) -> Result<Matrix<T, N, 1>, VioError> {
        let lower = self.0.into_rows();
        let mut solution = self.whiten(rhs)?.into_rows();
        for (i, row) in lower.iter().enumerate().rev() {
            let mut value = solution[i][0];
            for (later, &[solved]) in lower[i + 1..].iter().zip(&solution[i + 1..]) {
                value = value - later[i] * solved;
            }
            solution[i][0] = finite(value / row[i])?;
        }
        Ok(Matrix::from_rows(solution))
    }

    /// Writes the requested columns of `(L L^T)^-1` into `out`, in order.
    ///
    /// Each column is solved separately, so the full inverse is never formed.
    /// An out-of-range index returns `InvalidParameter`, and non-finite
    /// arithmetic returns `NonFiniteInput`. `out` is unchanged on error.
    pub fn inverse_columns<const K: usize>(
        &self,
        columns: [usize; K],
        out: &mut Matrix<T, N, K>,
    ) -> Result<(), VioError> {
        if columns.iter().any(|&column| column >= N) {
            return Err(VioError::InvalidParameter);
        }
        let mut selected = [[T::ZERO; K]; N];
        for (target, &column) in columns.iter().enumerate() {
            let mut unit = [[T::ZERO]; N];
            unit[column][0] = T::ONE;
            let solved = self.solve(&Matrix::from_rows(unit))?.into_rows();
            for (row, &[value]) in selected.iter_mut().zip(&solved) {
                row[target] = value;
            }
        }
        *out = Matrix::from_rows(selected);
        Ok(())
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
