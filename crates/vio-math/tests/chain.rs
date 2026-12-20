use vio_math::{Matrix, So3, Vec3};

fn gram_error(r: [[f64; 3]; 3]) -> f64 {
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| {
            let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let delta = dot - if i == j { 1.0 } else { 0.0 };
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

fn determinant(r: [[f64; 3]; 3]) -> f64 {
    let [[a, b, c], [d, e, f], [g, h, i]] = r;
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

#[test]
fn chained_high_rate_updates_stay_within_bound() {
    let mut rotation = So3::<f64>::identity();
    for step in 0..100_000 {
        let t = step as f64;
        let increment = Vec3::from_rows([
            [0.002 * (0.7 * t).sin()],
            [0.0015 * (0.3 * t).cos()],
            [0.001 * (0.5 * t).sin()],
        ]);
        rotation = rotation.compose(&So3::exp(&increment).unwrap()).unwrap();
        let mut rows = rotation.matrix().into_rows();
        if gram_error(rows) > 1e-9 || (determinant(rows) - 1.0).abs() > 1e-9 {
            rotation = So3::normalize(Matrix::from_rows(rows)).unwrap();
            rows = rotation.matrix().into_rows();
        }
        let gram = gram_error(rows);
        let det = determinant(rows);
        assert!(
            gram < 1e-12 && (det - 1.0).abs() < 1e-12 && det > 0.0,
            "step {step} increment {:?} gram {gram:e} det {det}",
            increment.into_rows()
        );
    }
}

fn frobenius_delta(actual: [[f64; 3]; 3], expected: [[f64; 3]; 3]) -> f64 {
    actual
        .into_iter()
        .flatten()
        .zip(expected.into_iter().flatten())
        .map(|(a, e)| {
            let delta = a - e;
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn drifting_matrix_correction_preserves_orientation() {
    let intended = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut drifted = intended;
    drifted[0][1] += 2e-8;
    drifted[1][2] -= 3e-8;
    drifted[2][0] += 1e-8;
    let drift = gram_error(drifted);
    assert!(
        drift > 1e-9,
        "known drift gram {drift:e} did not exceed 1e-9"
    );
    let restored = So3::normalize(Matrix::from_rows(drifted)).unwrap();
    let rows = restored.matrix().into_rows();
    let gram = gram_error(rows);
    let det = determinant(rows);
    let orientation = frobenius_delta(rows, intended);
    assert!(
        gram < 1e-12 && (det - 1.0).abs() < 1e-12 && det > 0.0,
        "corrected gram {gram:e} det {det}"
    );
    assert!(
        orientation < 1e-7,
        "correction changed intended orientation by {orientation:e}"
    );
}
