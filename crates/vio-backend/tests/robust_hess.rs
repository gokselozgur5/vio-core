const RESIDUAL: [f64; 2] = [3.0, 4.0];

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

fn norm(residual: [f64; 2]) -> f64 {
    (residual[0] * residual[0] + residual[1] * residual[1]).sqrt()
}

fn rotate(residual: [f64; 2]) -> [f64; 2] {
    let cosine = 4.0 / 5.0;
    let sine = 3.0 / 5.0;
    [
        cosine * residual[0] - sine * residual[1],
        sine * residual[0] + cosine * residual[1],
    ]
}

#[test]
fn rotation_preserves_two_component_residual_norm() {
    let rotated = rotate(RESIDUAL);
    close(norm(RESIDUAL), 5.0);
    close(norm(rotated), 5.0);
    close(rotated[0], 0.0);
    close(rotated[1], 5.0);
}
