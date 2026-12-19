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

/// Reduces by similarity to upper Hessenberg form, preserving the eigenvalues.
fn hessenberg(mut matrix: Action) -> Action {
    for col in 0..8 {
        let next = col + 1;
        let mut pivot = next;
        for row in next + 1..10 {
            if matrix[row][col].abs() > matrix[pivot][col].abs() {
                pivot = row;
            }
        }
        if matrix[pivot][col] == 0.0 {
            continue;
        }
        matrix.swap(next, pivot);
        for row in &mut matrix {
            row.swap(next, pivot);
        }
        for index in next + 1..10 {
            let factor = matrix[index][col] / matrix[next][col];
            matrix[index][col] = 0.0;
            let source = matrix[next];
            for (value, coefficient) in matrix[index][next..].iter_mut().zip(&source[next..]) {
                *value -= factor * coefficient;
            }
            for row in &mut matrix {
                row[next] += factor * row[index];
            }
        }
    }
    matrix
}

/// Returns det(z I - action) in ascending coefficient order.
pub(super) fn characteristic(action: Action) -> [f64; 11] {
    let matrix = hessenberg(action);
    let mut principal = [[0.0; 11]; 11];
    principal[0][0] = 1.0;
    for (i, row) in matrix.iter().enumerate() {
        for degree in 0..=i {
            principal[i + 1][degree + 1] += principal[i][degree];
            principal[i + 1][degree] -= row[i] * principal[i][degree];
        }
        let mut subdiagonal = 1.0;
        for j in (0..i).rev() {
            subdiagonal *= matrix[j + 1][j];
            for degree in 0..=j {
                principal[i + 1][degree] -= matrix[j][i] * subdiagonal * principal[j][degree];
            }
        }
    }
    principal[10]
}

/// Recovers the affine coordinates from the eigenvector with constant entry one.
pub(super) fn coordinates(mut action: Action, z: f64) -> Option<[f64; 4]> {
    for (i, row) in action.iter_mut().enumerate() {
        row[i] -= z;
        let scale = row.iter().fold(0.0_f64, |max, value| max.max(value.abs()));
        if scale > 0.0 {
            for value in row {
                *value /= scale;
            }
        }
    }
    let permutation = reduce(&mut action, 9, Some(9), 1e-12).ok()?;
    let mut basis = [0.0; 9];
    for (&index, row) in permutation[..9].iter().zip(action) {
        basis[index] = -row[9];
    }
    let [x, y] = [basis[6], basis[7]];
    (x.abs() <= 1.01 && y.abs() <= 1.01).then_some([x, y, z, 1.0])
}
