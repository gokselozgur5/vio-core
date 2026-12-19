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
