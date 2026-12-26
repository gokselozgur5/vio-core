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

/// Hamilton product of `[w, x, y, z]` quaternions, rescaled to unit length.
fn product([a, b, c, d]: [f64; 4], [e, f, g, h]: [f64; 4]) -> [f64; 4] {
    let q = [
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    ];
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / norm)
}

#[test]
fn repeated_increment_matches_the_scaled_exponential() {
    let expected = rotation(STEPS[0].map(|x| x * CHAIN as f64));
    assert_close(chain(&STEPS[..1]), expected.matrix().into_rows());
}

#[test]
fn alternating_increments_match_a_quaternion_chain() {
    let steps = STEPS.map(|[x, y, z]| {
        let angle = (x * x + y * y + z * z).sqrt();
        let s = (angle / 2.0).sin() / angle;
        [(angle / 2.0).cos(), s * x, s * y, s * z]
    });
    let [w, x, y, z] = steps
        .iter()
        .cycle()
        .take(CHAIN)
        .fold([1.0, 0.0, 0.0, 0.0], |q, &step| product(q, step));
    let expected = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    assert_close(chain(&STEPS), expected);
}

#[test]
fn single_precision_chain_stays_near_orthonormal() {
    let step = So3::exp(&Vec3::from_rows(STEPS[0].map(|x| [x as f32]))).unwrap();
    let mut total = So3::identity();
    for _ in 0..CHAIN {
        total = total.compose(&step).unwrap();
    }
    let (gram, det) = residuals(total.matrix().into_rows().map(|row| row.map(f64::from)));
    assert!(gram < 1e-6 && det < 1e-6, "gram {gram:e}, det {det:e}");
}
