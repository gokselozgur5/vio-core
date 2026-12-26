use vio_math::{So3, Vec3};

const CHAIN: usize = 100_000;
const STEPS: [[f64; 3]; 2] = [[0.01, -0.02, 0.03], [-0.025, 0.015, 0.005]];

fn rotation(vector: [f64; 3]) -> So3<f64> {
    So3::exp(&Vec3::from_rows(vector.map(|x| [x]))).unwrap()
}

/// Composes `CHAIN` increments on the right, cycling through `steps`.
fn chain(steps: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let steps: Vec<_> = steps.iter().map(|&step| rotation(step)).collect();
    let mut total = So3::identity();
    for step in steps.iter().cycle().take(CHAIN) {
        total = total.compose(step).unwrap();
    }
    total.matrix().into_rows()
}

/// Frobenius norm of `R^T R - I` and the distance of `det(R)` from one.
fn residuals(r: [[f64; 3]; 3]) -> (f64, f64) {
    let mut sum = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
            sum += (dot - f64::from(u8::from(i == j))).powi(2);
        }
    }
    let [[a, b, c], [d, e, f], [g, h, i]] = r;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    (sum.sqrt(), (det - 1.0).abs())
}

#[test]
fn chained_composition_stays_orthonormal() {
    for steps in [&STEPS[..1], &STEPS[..]] {
        let (gram, det) = residuals(chain(steps));
        assert!(gram < 1e-12, "{} steps: gram {gram:e}", steps.len());
        assert!(det < 1e-12, "{} steps: det {det:e}", steps.len());
    }
}

fn assert_close(actual: [[f64; 3]; 3], expected: [[f64; 3]; 3]) {
    let pairs = actual.iter().flatten().zip(expected.iter().flatten());
    for (a, e) in pairs {
        assert!((a - e).abs() < 1e-9, "{a} differs from {e}");
    }
}

#[test]
fn repeated_increment_matches_the_scaled_exponential() {
    let expected = rotation(STEPS[0].map(|x| x * CHAIN as f64));
    assert_close(chain(&STEPS[..1]), expected.matrix().into_rows());
}
