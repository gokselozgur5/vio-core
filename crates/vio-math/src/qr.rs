use crate::{Matrix, Scalar, VioError};
use core::ops::{Add, Div, Mul, Sub};

/// Minimizes `||A x - b||₂` for a tall or square matrix using Givens rotations.
///
/// For a right-tangent Jacobian, pass the negative prediction-minus-observation
/// residual as `b` and apply the returned increment with a right update.
///
/// Returns `InvalidParameter` for a wide matrix or zero columns,
/// `NonFiniteInput` for non-finite input or arithmetic, and `SingularMatrix`
/// when a triangular pivot relative to the largest input entry is at or below
/// the row count times machine epsilon.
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
    let mut matrix_scale = T::ZERO;
    for &entry in upper.iter().flatten() {
        if !entry.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if entry.abs() > matrix_scale {
            matrix_scale = entry.abs();
        }
    }
    if !transformed.iter().all(|[entry]| entry.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    if matrix_scale == T::ZERO {
        return Err(VioError::SingularMatrix);
    }
    let tolerance = (0..M).fold(T::ZERO, |sum, _| sum + T::EPSILON);
    for col in 0..N {
        rotate_below(&mut upper, &mut transformed, col)?;
        if upper[col][col].abs() / matrix_scale <= tolerance {
            return Err(VioError::SingularMatrix);
        }
    }
    let solution = back_substitute(&upper, &transformed, N)?;
    Ok(Matrix::from_rows(solution))
}

/// A least-squares solution with the column pivoting that produced it.
#[derive(Clone, Copy, Debug)]
pub struct RankedSolution<T: Scalar, const N: usize> {
    /// Unknowns in the column order of the input matrix.
    pub solution: Matrix<T, N, 1>,
    /// Input column factored at each step.
    pub column_order: [usize; N],
    /// Number of pivots accepted as numerically nonzero.
    pub rank: usize,
}

/// Solves `||A x - b||₂` with column pivoting and estimates the numerical rank.
///
/// A pivot counts while its ratio to the first (largest) pivot is above
/// `relative_tolerance`, which must be in `[0, 1)`. A rank-deficient system
/// yields the basic solution: unknowns of the rejected columns are zero.
///
/// Returns `InvalidParameter` for a wide matrix, zero columns or a tolerance
/// outside that range, and `NonFiniteInput` for non-finite input or arithmetic.
pub fn solve_least_squares_ranked<T, const M: usize, const N: usize>(
    matrix: &Matrix<T, M, N>,
    rhs: &Matrix<T, M, 1>,
    relative_tolerance: T,
) -> Result<RankedSolution<T, N>, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    if M < N || N == 0 || !(T::ZERO..T::ONE).contains(&relative_tolerance) {
        return Err(VioError::InvalidParameter);
    }
    let mut upper = matrix.into_rows();
    let mut transformed = rhs.into_rows();
    let mut entries = upper.iter().flatten().chain(transformed.iter().flatten());
    if !entries.all(|entry| entry.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let mut column_order = core::array::from_fn(|col| col);
    let (mut rank, mut first) = (0, T::ZERO);
    for col in 0..N {
        let (mut pivot, mut largest) = (col, T::ZERO);
        for candidate in col..N {
            let norm = column_norm(&upper[col..], candidate)?;
            if norm > largest {
                (pivot, largest) = (candidate, norm);
            }
        }
        if col == 0 {
            first = largest;
        }
        if largest == T::ZERO || largest / first <= relative_tolerance {
            break;
        }
        column_order.swap(col, pivot);
        upper.iter_mut().for_each(|row| row.swap(col, pivot));
        rotate_below(&mut upper, &mut transformed, col)?;
        rank += 1;
    }
    let pivoted = back_substitute(&upper, &transformed, rank)?;
    let mut solution = [[T::ZERO]; N];
    for (value, &col) in pivoted.iter().zip(&column_order) {
        solution[col] = *value;
    }
    Ok(RankedSolution {
        solution: Matrix::from_rows(solution),
        column_order,
        rank,
    })
}

/// Euclidean norm of one column, scaled so that squaring cannot overflow.
fn column_norm<T, const N: usize>(rows: &[[T; N]], col: usize) -> Result<T, VioError>
where
    T: Scalar + Add<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let scale = rows.iter().fold(T::ZERO, |scale, row| {
        if row[col].abs() > scale {
            row[col].abs()
        } else {
            scale
        }
    });
    if scale == T::ZERO {
        return Ok(T::ZERO);
    }
    let sum = rows.iter().fold(T::ZERO, |sum, row| {
        let value = row[col] / scale;
        sum + value * value
    });
    let norm = scale * sum.sqrt();
    if !norm.is_finite() {
        return Err(VioError::NonFiniteInput);
    }
    Ok(norm)
}

/// Eliminates the entries below the diagonal of column `col`.
fn rotate_below<T, const M: usize, const N: usize>(
    upper: &mut [[T; N]; M],
    transformed: &mut [[T; 1]; M],
    col: usize,
) -> Result<(), VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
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
            if !x.is_finite() || !y.is_finite() {
                return Err(VioError::NonFiniteInput);
            }
        }
    }
    Ok(())
}

/// Solves the leading `rank` triangle and leaves the other unknowns at zero.
fn back_substitute<T, const M: usize, const N: usize>(
    upper: &[[T; N]; M],
    transformed: &[[T; 1]; M],
    rank: usize,
) -> Result<[[T; 1]; N], VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let mut solution = [[T::ZERO]; N];
    for (i, row) in upper[..rank].iter().enumerate().rev() {
        let value = row[i + 1..rank]
            .iter()
            .zip(&solution[i + 1..rank])
            .fold(transformed[i][0], |value, (&a, &[x])| value - a * x);
        let x = value / row[i];
        if !x.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        solution[i][0] = x;
    }
    Ok(solution)
}
