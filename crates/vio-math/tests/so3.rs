use vio_math::{Matrix, So3, Vec3};

#[test]
fn identity_and_positive_basis_quarter_turns() {
    let identity = So3::exp(&Vec3::<f64>::zeros()).unwrap();
    assert_eq!(identity.matrix(), Matrix::identity());

    let expected = [
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ];
    for (axis, expected) in expected.into_iter().enumerate() {
        let mut vector = [[0.0]; 3];
        vector[axis][0] = core::f64::consts::FRAC_PI_2;
        let rotation = Vec3::from_rows(vector);
        let double = So3::exp(&rotation).unwrap().matrix().into_rows();
        let single = So3::exp(&Vec3::from_rows(vector.map(|[x]| [x as f32])))
            .unwrap()
            .matrix()
            .into_rows();
        for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
            assert!((double[i][j] - expected[i][j]).abs() < 1e-14);
            assert!((f64::from(single[i][j]) - expected[i][j]).abs() < 2e-7);
        }
    }
}

fn assert_proper_rotation(rows: [[f64; 3]; 3], tolerance: f64) {
    let matrix = Matrix::from_rows(rows);
    let gram = matrix.transpose().checked_mul(&matrix).unwrap().into_rows();
    let identity = Matrix::<f64, 3, 3>::identity().into_rows();
    for (actual, expected) in gram
        .into_iter()
        .flatten()
        .zip(identity.into_iter().flatten())
    {
        assert!((actual - expected).abs() < tolerance);
    }

    let [[a, b, c], [d, e, f], [g, h, i]] = rows;
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    assert!((determinant - 1.0).abs() < tolerance);
}

#[test]
fn rotation_is_continuous_across_the_series_threshold() {
    for step in -16..=16 {
        let angle = 1e-7 * (1.0 + f64::from(step) / 128.0);
        let vector = [[0.6 * angle], [0.8 * angle], [0.0]];
        let double = So3::exp(&Vec3::from_rows(vector))
            .unwrap()
            .matrix()
            .into_rows();
        let single = So3::exp(&Vec3::from_rows(vector.map(|[x]| [x as f32])))
            .unwrap()
            .matrix()
            .into_rows()
            .map(|row| row.map(f64::from));

        // The same smooth reference applies on both sides of the cutoff.
        // The symmetric entry also detects cancellation in the quadratic term.
        let linear = 0.8 * angle.sin();
        let quadratic = 0.96 * (angle / 2.0).sin().powi(2);
        for (rows, tolerance) in [(double, 1e-14), (single, 5e-7)] {
            assert_proper_rotation(rows, tolerance);
            assert!((rows[0][2] / linear - 1.0).abs() < tolerance);
            assert!((rows[0][1] / quadratic - 1.0).abs() < tolerance);
        }
    }
}

macro_rules! numerical_edges {
    ($name:ident, $float:ty, $tolerance:expr) => {
        #[test]
        fn $name() {
            for invalid in [<$float>::NAN, <$float>::INFINITY, <$float>::NEG_INFINITY] {
                for axis in 0..3 {
                    let mut vector = [[0.0]; 3];
                    vector[axis][0] = invalid;
                    assert_eq!(
                        So3::exp(&Vec3::from_rows(vector)),
                        Err(vio_math::VioError::NonFiniteInput)
                    );
                }
            }

            let vector = Vec3::from_rows([[<$float>::MAX]; 3]);
            assert_eq!(So3::exp(&vector), Err(vio_math::VioError::NonFiniteInput));

            let large = <$float>::MAX / 4.0;
            let vector = Vec3::from_rows([[large], [-large], [large]]);
            let rows = So3::exp(&vector).unwrap().matrix().into_rows();
            assert_proper_rotation(rows.map(|row| row.map(f64::from)), $tolerance);

            let tiny = <$float>::from_bits(1);
            let vector = Vec3::from_rows([[0.0], [0.0], [tiny]]);
            let rows = So3::exp(&vector).unwrap().matrix().into_rows();
            assert_eq!(rows[1][0], tiny);
            assert_eq!(rows[0][1], -tiny);
        }
    };
}

numerical_edges!(single_precision_numerical_edges, f32, 5e-7);
numerical_edges!(double_precision_numerical_edges, f64, 1e-14);
