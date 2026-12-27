use vio_math::{Matrix, So3, Vec3, VioError};

fn frobenius_gram_error(rows: [[f64; 3]; 3]) -> f64 {
    let matrix = Matrix::from_rows(rows);
    let gram = matrix.transpose().checked_mul(&matrix).unwrap().into_rows();
    let identity = Matrix::<f64, 3, 3>::identity().into_rows();
    gram.into_iter()
        .flatten()
        .zip(identity.into_iter().flatten())
        .map(|(actual, expected)| {
            let delta = actual - expected;
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

fn determinant(rows: [[f64; 3]; 3]) -> f64 {
    let [[a, b, c], [d, e, f], [g, h, i]] = rows;
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

#[test]
fn polar_projection_restores_drifted_rotation() {
    let rotation = So3::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let mut drifted = rotation.matrix().into_rows();
    drifted[0][1] += 2e-8;
    drifted[1][2] -= 3e-8;
    drifted[2][0] += 1e-8;
    assert!(frobenius_gram_error(drifted) > 1e-9);

    let restored = So3::normalize(Matrix::from_rows(drifted)).unwrap();
    let rows = restored.matrix().into_rows();
    assert!(determinant(rows) > 0.0);
    assert!(frobenius_gram_error(rows) < 1e-12);
}

#[test]
fn nearly_singular_matrix_returns_typed_failure() {
    let singular = Matrix::from_rows([[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]);
    assert_eq!(So3::normalize(singular), Err(VioError::SingularMatrix));
}

#[test]
fn polar_projection_recovers_one_micro_drift() {
    let rotation = So3::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let mut drifted = rotation.matrix().into_rows();
    drifted[0][1] += 1e-6;
    assert!(frobenius_gram_error(drifted) > 1e-9);
    let restored = So3::normalize(Matrix::from_rows(drifted)).unwrap();
    let rows = restored.matrix().into_rows();
    assert!(determinant(rows) > 0.0);
    assert!(frobenius_gram_error(rows) < 1e-12);
}

#[test]
fn polar_projection_recovers_mid_band_drift() {
    let rotation = So3::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let mut drifted = rotation.matrix().into_rows();
    drifted[0][1] += 5e-10;
    let gram = frobenius_gram_error(drifted);
    assert!(gram > 1e-12 && gram < 1e-9);
    let restored = So3::normalize(Matrix::from_rows(drifted)).unwrap();
    let rows = restored.matrix().into_rows();
    assert!(determinant(rows) > 0.0);
    assert!(frobenius_gram_error(rows) < 1e-12);
}

#[test]
fn f32_normalize_accepts_exponential_rotation() {
    let rotation = So3::<f32>::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let restored = So3::normalize(rotation.matrix()).unwrap();
    So3::from_matrix(restored.matrix()).unwrap();
}

#[test]
fn reflection_is_rejected_instead_of_flipped() {
    let diagonal = Matrix::from_rows([[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
    assert_eq!(So3::normalize(diagonal), Err(VioError::InvalidParameter));

    let rotation = So3::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let mut mirrored = rotation.matrix().into_rows();
    for row in &mut mirrored {
        row[0] = -row[0];
    }
    let mirrored = Matrix::from_rows(mirrored);
    assert_eq!(So3::normalize(mirrored), Err(VioError::InvalidParameter));
}

#[test]
fn polar_projection_recovers_one_milli_drift() {
    let rotation = So3::exp(&Vec3::from_rows([[0.3], [-0.5], [0.7]])).unwrap();
    let mut drifted = rotation.matrix().into_rows();
    drifted[0][1] += 1e-3;
    let restored = So3::normalize(Matrix::from_rows(drifted)).unwrap();
    let rows = restored.matrix().into_rows();
    assert!(determinant(rows) > 0.0);
    assert!(frobenius_gram_error(rows) < 1e-12);
}
