/// A fixed-size matrix backed by nested row arrays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix<T, const R: usize, const C: usize> {
    rows: [[T; C]; R],
}

/// A three-component column vector.
pub type Vec3<T> = Matrix<T, 3, 1>;

impl<T, const R: usize, const C: usize> Matrix<T, R, C> {
    /// Constructs a matrix from its rows.
    pub const fn from_rows(rows: [[T; C]; R]) -> Self {
        Self { rows }
    }

    /// Returns the underlying rows.
    pub fn into_rows(self) -> [[T; C]; R] {
        self.rows
    }
}

impl<T: Copy, const R: usize, const C: usize> Matrix<T, R, C> {
    /// Exchanges the row and column dimensions.
    pub fn transpose(&self) -> Matrix<T, C, R> {
        Matrix::from_rows(core::array::from_fn(|col| {
            core::array::from_fn(|row| self.rows[row][col])
        }))
    }
}

impl<T: Copy + From<u8>, const R: usize, const C: usize> Matrix<T, R, C> {
    /// Constructs a matrix filled with zero.
    pub fn zeros() -> Self {
        Self::from_rows([[T::from(0); C]; R])
    }
}

impl<T: Copy + From<u8>, const N: usize> Matrix<T, N, N> {
    /// Constructs a square matrix with ones on the diagonal.
    pub fn identity() -> Self {
        let mut matrix = Self::zeros();
        let one = T::from(1);
        for (index, row) in matrix.rows.iter_mut().enumerate() {
            row[index] = one;
        }
        matrix
    }
}
