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
