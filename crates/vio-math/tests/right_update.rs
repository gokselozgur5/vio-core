use vio_math::{Matrix, Vec3};

const TOLERANCE: f64 = 1e-6;
const POINT: [f64; 3] = [1.0, 2.0, 3.0];

fn rotate_about_axis([x, y, z]: [f64; 3], axis: usize, angle: f64) -> [f64; 3] {
    let (sin, cos) = angle.sin_cos();
    match axis {
        0 => [x, cos * y - sin * z, sin * y + cos * z],
        1 => [cos * x + sin * z, y, -sin * x + cos * z],
        2 => [cos * x - sin * y, sin * x + cos * y, z],
        _ => unreachable!("axis must be in 0..3"),
    }
}

fn quarter_turn_z([x, y, z]: [f64; 3]) -> [f64; 3] {
    [-y, x, z]
}

fn central_difference(evaluate: impl Fn(usize, f64) -> [f64; 3]) -> [[f64; 3]; 3] {
    const H: f64 = 1e-7;
    let mut jacobian = [[0.0; 3]; 3];
    for axis in 0..3 {
        let plus = evaluate(axis, H);
        let minus = evaluate(axis, -H);
        for (row, (plus, minus)) in jacobian.iter_mut().zip(plus.into_iter().zip(minus)) {
            row[axis] = (plus - minus) / (2.0 * H);
        }
    }
    jacobian
}

fn right_difference() -> [[f64; 3]; 3] {
    central_difference(|axis, angle| quarter_turn_z(rotate_about_axis(POINT, axis, angle)))
}

#[test]
fn right_perturbation_x_column() {
    let x_column = right_difference().map(|row| row[0]);
    for (actual, expected) in x_column.into_iter().zip([3.0, 0.0, 2.0]) {
        assert!((actual - expected).abs() < TOLERANCE, "{x_column:?}");
    }
}

fn right_jacobian() -> Matrix<f64, 3, 3> {
    let rotation =
        Matrix::<f64, 3, 3>::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    let skew = Vec3::from_rows(POINT.map(|value| [value])).skew().unwrap();
    let product = rotation.checked_mul(&skew).unwrap();
    Matrix::from_rows(product.into_rows().map(|row| row.map(|value| -value)))
}

fn max_absolute_row_sum_error(actual: [[f64; 3]; 3], expected: [[f64; 3]; 3]) -> f64 {
    actual
        .into_iter()
        .zip(expected)
        .map(|(actual, expected)| {
            let row_sum: f64 = actual
                .into_iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(row_sum.is_finite());
            row_sum
        })
        .fold(0.0, f64::max)
}

#[test]
fn right_jacobian_matches_central_difference() {
    let error = max_absolute_row_sum_error(right_jacobian().into_rows(), right_difference());
    assert!(error < TOLERANCE, "Jacobian error {error:e}");
}

#[test]
fn central_difference_rejects_reversed_sign() {
    let reversed = right_jacobian()
        .into_rows()
        .map(|row| row.map(|value| -value));
    let error = max_absolute_row_sum_error(reversed, right_difference());
    assert!(error > TOLERANCE, "reversed-sign error {error:e}");
}

#[test]
fn analytical_jacobian_rejects_left_perturbation() {
    let left =
        central_difference(|axis, angle| rotate_about_axis(quarter_turn_z(POINT), axis, angle));
    let error = max_absolute_row_sum_error(right_jacobian().into_rows(), left);
    assert!(error > TOLERANCE, "left-perturbation error {error:e}");
}

#[test]
fn right_jacobian_normal_equations_match_component_sums() {
    let residual = [2.0, -1.0, 4.0];
    let normal = right_jacobian()
        .normal_equations(&Vec3::from_rows(residual.map(|value| [value])))
        .unwrap();

    let difference = right_difference();
    let expected_hessian = std::array::from_fn(|i| {
        std::array::from_fn(|j| difference.iter().map(|row| row[i] * row[j]).sum())
    });
    let expected_gradient: [f64; 3] = std::array::from_fn(|i| {
        difference
            .iter()
            .zip(residual)
            .map(|(row, r)| row[i] * r)
            .sum()
    });

    let error = max_absolute_row_sum_error(normal.hessian.into_rows(), expected_hessian);
    assert!(error < TOLERANCE, "Hessian error {error:e}");
    for (i, ([actual], expected)) in normal
        .gradient
        .into_rows()
        .into_iter()
        .zip(expected_gradient)
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < TOLERANCE,
            "gradient component {i}: {actual} versus {expected}"
        );
    }
}
