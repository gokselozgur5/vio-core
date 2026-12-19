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

pub(super) type Action = [[f64; 10]; 10];

/// Builds the multiplication-by-z matrix acting on the column of basis monomials.
pub(super) fn action(mut equations: [[f64; 20]; 10]) -> Result<Action, VioError> {
    for row in &mut equations {
        let scale = row.iter().fold(0.0_f64, |max, value| max.max(value.abs()));
        if scale == 0.0 || !scale.is_finite() {
            return Err(VioError::SingularMatrix);
        }
        for value in row {
            *value /= scale;
        }
    }
    reduce(&mut equations, 10, None, 1e-12)?;
    let mut action = [[0.0; 10]; 10];
    for (row, monomial) in action.iter_mut().zip([4, 5, 6, 7, 8, 9, 13, 14, 15, 18]) {
        if monomial < 10 {
            for (entry, coefficient) in row.iter_mut().zip(&equations[monomial][10..]) {
                *entry = -coefficient;
            }
        } else {
            row[monomial - 10] = 1.0;
        }
    }
    Ok(action)
}
