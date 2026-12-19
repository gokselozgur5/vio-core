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
