use vio_camera::KannalaBrandt;

#[test]
fn angular_bearing_jacobian_accepts_closed_calibration_limit() {
    // Reconstructing theta from sin(theta) and cos(theta) may round above the limit.
    for i in 1..300 {
        let limit = f64::from(i) / 100.0;
        let camera = KannalaBrandt::new([1.0, 1.0, 0.0, 0.0], [0.0; 4], limit).unwrap();
        let pixel = [limit, 0.0];
        let bearing = camera.unproject(&pixel).unwrap();
        let result = camera.unproject_with_jacobians(&pixel).unwrap();
        assert_eq!(result.bearing, bearing);
        let (sin, cos) = limit.sin_cos();
        let expected = [[cos, 0.0], [0.0, sin / limit], [-sin, 0.0]];
        for (actual, expected) in result.pixel.into_rows().into_iter().zip(expected) {
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

fn check_columns<const INPUT: usize, const OUTPUT: usize>(
    input: [f64; INPUT],
    jacobian: [[f64; INPUT]; OUTPUT],
    evaluate: impl Fn([f64; INPUT]) -> [f64; OUTPUT],
) {
    // Wide-angle inverse rays are sensitive to calibration perturbations.
    // Use a larger step elsewhere to limit roundoff, especially in pixel outputs.
    let step = if INPUT == 8 && OUTPUT == 3 {
        1e-7
    } else {
        1e-5
    };
    for column in 0..INPUT {
        let centered_difference = |step: f64| {
            let (mut plus, mut minus) = (input, input);
            plus[column] += step;
            minus[column] -= step;
            let (plus, minus) = (evaluate(plus), evaluate(minus));
            std::array::from_fn::<_, OUTPUT, _>(|row| (plus[row] - minus[row]) / (2.0 * step))
        };
        let coarse = centered_difference(step);
        let fine = centered_difference(step / 2.0);
        for (row, entries) in jacobian.iter().enumerate() {
            // Richardson extrapolation cancels the leading second-order error.
            let numerical = (4.0 * fine[row] - coarse[row]) / 3.0;
            let analytic = entries[column];
            assert!(
                (analytic - numerical).abs() < 1e-6,
                "input {input:?}, row {row}, column {column}: {analytic} versus {numerical}"
            );
        }
    }
}

fn point([x, y, z]: [f64; 3]) -> vio_math::Vec3<f64> {
    vio_math::Vec3::from_rows([[x], [y], [z]])
}
