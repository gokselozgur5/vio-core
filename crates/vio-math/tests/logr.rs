use vio_math::{Matrix, So3, Vec3, VioError};

macro_rules! round_trip {
    ($name:ident, $scalar:ident, $pi:expr) => {
        #[test]
        fn $name() {
            let pi = $pi;
            let tolerance = 16.0 * $scalar::EPSILON;
            for axis in [[-2.0, 3.0, -6.0], [6.0, 2.0, -3.0], [3.0, -6.0, 2.0]] {
                let axis = axis.map(|x| x / 7.0);
                let exp =
                    |angle: $scalar| So3::exp(&Vec3::from_rows(axis.map(|x| [x * angle]))).unwrap();
                for (base, update) in [(0.0, 0.0), (0.0, 1e-9), (0.8, 0.0), (pi, -1e-5), (pi, 1e-5)]
                {
                    let matrix = exp(base)
                        .matrix()
                        .checked_mul(&exp(update).matrix())
                        .unwrap();
                    let recovered = So3::from_matrix(matrix).unwrap().log();
                    let expected_angle = if base + update > pi {
                        update - pi
                    } else {
                        base + update
                    };
                    for ([actual], component) in recovered.into_rows().into_iter().zip(axis) {
                        assert!((actual - component * expected_angle).abs() <= tolerance);
                    }
                    let rebuilt = So3::exp(&recovered).unwrap().matrix().into_rows();
                    for (actual, expected) in rebuilt
                        .iter()
                        .flatten()
                        .zip(matrix.into_rows().iter().flatten())
                    {
                        assert!((actual - expected).abs() <= tolerance);
                    }
                }
            }
        }
    };
}

round_trip!(round_trip_f32, f32, core::f32::consts::PI);
round_trip!(round_trip_f64, f64, core::f64::consts::PI);

#[test]
fn exact_pi_uses_first_dominant_coordinate() {
    let matrix = Matrix::from_rows([[0.0_f64, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]);
    let vector = So3::from_matrix(matrix).unwrap().log();
    let [[x], [y], [z]] = vector.into_rows();
    let component = core::f64::consts::PI / 2.0_f64.sqrt();
    assert!((x - component).abs() <= 4.0 * f64::EPSILON);
    assert!((y + component).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(z, 0.0);
}

#[test]
fn rejects_invalid_rotation_matrices() {
    for (rows, error) in [
        (
            [[-1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            VioError::InvalidParameter,
        ),
        (
            [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            VioError::InvalidParameter,
        ),
        (
            [[f64::MAX, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            VioError::InvalidParameter,
        ),
        (
            [[1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 1.0]],
            VioError::NonFiniteInput,
        ),
    ] {
        assert_eq!(So3::from_matrix(Matrix::from_rows(rows)), Err(error));
    }
}
