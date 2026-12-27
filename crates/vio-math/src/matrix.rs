use crate::{Scalar, VioError};
use core::ops::{Add, Div, Index, IndexMut, Mul};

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

impl<T, const R: usize, const C: usize> Index<(usize, usize)> for Matrix<T, R, C> {
    type Output = T;

    /// Returns the entry at `(row, column)`; panics when out of range.
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.rows[row][column]
    }
}

impl<T, const R: usize, const C: usize> IndexMut<(usize, usize)> for Matrix<T, R, C> {
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        &mut self.rows[row][column]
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

macro_rules! impl_checked_mul {
    ($scalar:ty) => {
        impl<const R: usize, const C: usize> Matrix<$scalar, R, C> {
            /// Multiplies two matrices with matching inner dimensions.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for non-finite operands
            /// or non-finite intermediate results, including overflow.
            ///
            /// ```
            /// use vio_math::Matrix;
            ///
            #[doc = concat!("let lhs = Matrix::<", stringify!($scalar), ", 1, 2>::from_rows([[2.0, 3.0]]);")]
            /// let rhs = Matrix::from_rows([[4.0], [5.0]]);
            /// assert_eq!(lhs.checked_mul(&rhs).unwrap().into_rows(), [[23.0]]);
            /// ```
            ///
            /// ```compile_fail,E0308
            /// use vio_math::Matrix;
            ///
            #[doc = concat!("let lhs = Matrix::<", stringify!($scalar), ", 1, 2>::from_rows([[2.0, 3.0]]);")]
            /// let rhs = Matrix::from_rows([[4.0]]);
            /// let _ = lhs.checked_mul(&rhs);
            /// ```
            pub fn checked_mul<const K: usize>(
                &self,
                rhs: &Matrix<$scalar, C, K>,
            ) -> Result<Matrix<$scalar, R, K>, crate::VioError> {
                let mut inputs = self.rows.iter().flatten().chain(rhs.rows.iter().flatten());
                if !inputs.all(|value| value.is_finite()) {
                    return Err(crate::VioError::NonFiniteInput);
                }

                let mut product = Matrix::<$scalar, R, K>::zeros();
                for (left_row, output_row) in self.rows.iter().zip(&mut product.rows) {
                    for (column, entry) in output_row.iter_mut().enumerate() {
                        for (left, right_row) in left_row.iter().zip(&rhs.rows) {
                            *entry += *left * right_row[column];
                            if !entry.is_finite() {
                                return Err(crate::VioError::NonFiniteInput);
                            }
                        }
                    }
                }
                Ok(product)
            }
        }
    };
}

impl_checked_mul!(f32);
impl_checked_mul!(f64);

macro_rules! impl_checked_elementwise {
    ($scalar:ty) => {
        impl<const R: usize, const C: usize> Matrix<$scalar, R, C> {
            /// Adds two matrices of the same shape.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for a non-finite
            /// operand or result, including overflow.
            pub fn checked_add(&self, rhs: &Self) -> Result<Self, crate::VioError> {
                self.checked_zip(rhs, |left, right| left + right)
            }

            /// Subtracts `rhs` from a matrix of the same shape.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for a non-finite
            /// operand or result, including overflow.
            pub fn checked_sub(&self, rhs: &Self) -> Result<Self, crate::VioError> {
                self.checked_zip(rhs, |left, right| left - right)
            }

            /// Multiplies every entry by `factor`.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for a non-finite
            /// operand, factor or result, including overflow.
            pub fn checked_scale(&self, factor: $scalar) -> Result<Self, crate::VioError> {
                self.checked_zip(self, |entry, _| entry * factor)
            }

            fn checked_zip(
                &self,
                rhs: &Self,
                operation: impl Fn($scalar, $scalar) -> $scalar,
            ) -> Result<Self, crate::VioError> {
                let mut output = *self;
                let pairs = output.rows.iter_mut().flatten();
                for (entry, &other) in pairs.zip(rhs.rows.iter().flatten()) {
                    let value = operation(*entry, other);
                    // A non-finite operand or factor always gives a non-finite value.
                    if !value.is_finite() {
                        return Err(crate::VioError::NonFiniteInput);
                    }
                    *entry = value;
                }
                Ok(output)
            }
        }
    };
}

impl_checked_elementwise!(f32);
impl_checked_elementwise!(f64);

impl<T, const R: usize> Matrix<T, R, 1>
where
    T: Scalar + Add<Output = T> + Div<Output = T> + Mul<Output = T>,
{
    /// Returns the Euclidean norm after scaling by the largest magnitude.
    ///
    /// Returns zero for the zero vector, and [`VioError::NonFiniteInput`]
    /// if a component or the computed norm after rescaling is non-finite.
    /// Rounding in the scaled sum and rescaling can affect the outcome near
    /// the largest finite norm.
    pub fn checked_norm(&self) -> Result<T, VioError> {
        let mut scale = T::ZERO;
        for &[value] in &self.rows {
            if !value.is_finite() {
                return Err(VioError::NonFiniteInput);
            }
            let magnitude = value.abs();
            if magnitude > scale {
                scale = magnitude;
            }
        }
        if scale == T::ZERO {
            return Ok(T::ZERO);
        }

        let squares = self.rows.iter().fold(T::ZERO, |sum, &[value]| {
            let scaled = value / scale;
            sum + scaled * scaled
        });
        let norm = scale * squares.sqrt();
        if !norm.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        Ok(norm)
    }
}

macro_rules! impl_vec3_operations {
    ($scalar:ty) => {
        impl Vec3<$scalar> {
            /// Returns the skew matrix `[a]x` with action `[a]x b = a.cross(b)`.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for a non-finite vector.
            pub fn skew(&self) -> Result<Matrix<$scalar, 3, 3>, crate::VioError> {
                let [[x], [y], [z]] = self.rows;
                if ![x, y, z].into_iter().all(<$scalar>::is_finite) {
                    return Err(crate::VioError::NonFiniteInput);
                }
                Ok(Matrix::from_rows([
                    [0.0, -z, y],
                    [z, 0.0, -x],
                    [-y, x, 0.0],
                ]))
            }

            /// Returns the right-handed cross product of two column vectors.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for non-finite operands
            /// or non-finite intermediate results, including overflow.
            pub fn cross(&self, rhs: &Self) -> Result<Self, crate::VioError> {
                self.skew()?.checked_mul(rhs)
            }

            /// Returns the vector of length one with the same direction.
            ///
            /// Scales by the largest magnitude first, so subnormal and very
            /// large vectors work. Returns [`crate::VioError::NonFiniteInput`]
            /// for a non-finite entry and
            /// [`crate::VioError::InvalidParameter`] for the zero vector.
            pub fn checked_unit(&self) -> Result<Self, crate::VioError> {
                let [[x], [y], [z]] = self.rows;
                if ![x, y, z].into_iter().all(<$scalar>::is_finite) {
                    return Err(crate::VioError::NonFiniteInput);
                }
                let largest = x.abs().max(y.abs()).max(z.abs());
                if largest == 0.0 {
                    return Err(crate::VioError::InvalidParameter);
                }
                let scaled = Self::from_rows([[x / largest], [y / largest], [z / largest]]);
                let norm = scaled.checked_norm()?;
                Ok(Self::from_rows(scaled.rows.map(|[value]| [value / norm])))
            }

            /// Returns the dot product of two column vectors.
            ///
            /// Returns [`crate::VioError::NonFiniteInput`] for a non-finite
            /// operand, product or sum, including overflow.
            pub fn checked_dot(&self, rhs: &Self) -> Result<$scalar, crate::VioError> {
                let pairs = self.rows.iter().zip(&rhs.rows);
                let dot = pairs.fold(0.0, |sum, (&[left], &[right])| sum + left * right);
                // A non-finite operand or product keeps the sum non-finite.
                if !dot.is_finite() {
                    return Err(crate::VioError::NonFiniteInput);
                }
                Ok(dot)
            }
        }
    };
}

impl_vec3_operations!(f32);
impl_vec3_operations!(f64);
