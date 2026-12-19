use vio_math::VioError;

/// Reduces the leading columns using partial pivoting and configurable rank tolerance.
pub(super) fn reduce<const R: usize, const C: usize>(
    rows: &mut [[f64; C]; R],
    pivots: usize,
    column_limit: Option<usize>,
    tolerance: f64,
) -> Result<[usize; C], VioError> {
    let mut permutation = core::array::from_fn(|index| index);
    for col in 0..pivots {
        let pivot_columns = column_limit.unwrap_or(col + 1);
        let mut best = (col, col);
        for (index, row) in rows.iter().enumerate().skip(col + 1) {
            for (column, value) in row.iter().enumerate().take(pivot_columns).skip(col) {
                if value.abs() > rows[best.0][best.1].abs() {
                    best = (index, column);
                }
            }
        }
        for (column, value) in rows[col].iter().enumerate().take(pivot_columns).skip(col) {
            if value.abs() > rows[best.0][best.1].abs() {
                best = (col, column);
            }
        }
        rows.swap(col, best.0);
        permutation.swap(col, best.1);
        for row in rows.iter_mut() {
            row.swap(col, best.1);
        }
        let pivot = rows[col][col];
        if pivot.abs() <= tolerance || !pivot.is_finite() {
            return Err(VioError::SingularMatrix);
        }
        for value in &mut rows[col][col..] {
            *value /= pivot;
        }
        let normalized = rows[col];
        for (index, row) in rows.iter_mut().enumerate() {
            if index != col {
                let factor = row[col];
                for (value, coefficient) in row[col..].iter_mut().zip(&normalized[col..]) {
                    *value -= factor * coefficient;
                }
            }
        }
    }
    Ok(permutation)
}
