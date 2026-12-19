#![forbid(unsafe_code)]

use vio_math::{So3, Vec3, VioError};

const TOLERANCE: f64 = 1e-6;

fn difference<const C: usize, const R: usize>(
    input: [f64; C],
    step: f64,
    evaluate: impl Fn([f64; C]) -> [f64; R],
) -> [[f64; C]; R] {
    let columns: [[f64; R]; C] = std::array::from_fn(|column| {
        let (mut plus, mut minus) = (input, input);
        plus[column] += step;
        minus[column] -= step;
        let (plus, minus) = (evaluate(plus), evaluate(minus));
        std::array::from_fn(|row| (plus[row] - minus[row]) / (2.0 * step))
    });
    std::array::from_fn(|row| std::array::from_fn(|column| columns[column][row]))
}

fn row_error<const C: usize, const R: usize>(a: [[f64; C]; R], b: [[f64; C]; R]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(a, b)| a.into_iter().zip(b).map(|(a, b)| (a - b).abs()).sum())
        .fold(0.0, |max, row: f64| {
            if row.is_finite() {
                max.max(row)
            } else {
                f64::INFINITY
            }
        })
}

fn point(xyz: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(xyz.map(|value| [value]))
}

#[test]
fn rotation_jacobian_at_identity() -> Result<(), VioError> {
    let analytic = So3::right_jacobian(&point([0.0; 3]))?.into_rows();
    let reference = difference([0.0; 3], 1e-7, |v| v);
    let error = row_error(analytic, reference);
    assert!(
        error < TOLERANCE,
        "identity right Jacobian max row error {error:e}"
    );
    Ok(())
}

fn cross([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 3] {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

fn quaternion(vector: [f64; 3]) -> (f64, [f64; 3]) {
    let half = vector.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.0;
    let (sin, cos) = half.sin_cos();
    let scale = if half == 0.0 { 0.5 } else { sin / (2.0 * half) };
    (cos, vector.map(|x| x * scale))
}

fn rotation_difference(phi: [f64; 3], right: bool) -> [[f64; 3]; 3] {
    let (w, v) = quaternion(phi);
    difference(phi, 1e-7, |perturbed| {
        let (s, u) = quaternion(perturbed);
        let cross = cross(v, u);
        let sign = if right { -1.0 } else { 1.0 };
        // Twice the vector part of the relative quaternion is a local tangent
        // coordinate to first order, including when the base angle is pi.
        std::array::from_fn(|i| 2.0 * (w * u[i] - s * v[i] + sign * cross[i]))
    })
}

#[test]
fn rotation_comparison_rejects_swapped_convention() -> Result<(), VioError> {
    let angle = std::f64::consts::PI - 1e-9;
    let phi = [angle / 3.0, 2.0 * angle / 3.0, 2.0 * angle / 3.0];
    let analytic = So3::right_jacobian(&point(phi))?.into_rows();
    let correct = row_error(analytic, rotation_difference(phi, true));
    let swapped = row_error(analytic, rotation_difference(phi, false));
    assert!(
        correct < TOLERANCE && swapped.is_finite() && swapped >= TOLERANCE,
        "rotation {phi:?}: right max row error {correct:e}, swapped max row error {swapped:e}"
    );
    Ok(())
}
