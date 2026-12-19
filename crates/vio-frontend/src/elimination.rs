use vio_math::VioError;

/// Reduces the leading columns using partial pivoting and configurable rank tolerance.
pub(super) fn reduce<const R: usize, const C: usize>(
    rows: &mut [[f64; C]; R],
    pivots: usize,
    tolerance: f64,
) -> Result<(), VioError> {
    for col in 0..pivots {
        let mut best = col;
        for (index, row) in rows.iter().enumerate().skip(col + 1) {
            if row[col].abs() > rows[best][col].abs() {
                best = index;
            }
        }
        rows.swap(col, best);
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
    Ok(())
}
