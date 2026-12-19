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

#[test]
fn angular_projection_and_bearing_derivatives() {
    let parameters = [320.0, 290.0, 280.0, 240.0, 0.02, -0.003, 0.0004, -0.00002];
    let model = |[fx, fy, cx, cy, k1, k2, k3, k4]: [f64; 8]| {
        KannalaBrandt::new([fx, fy, cx, cy], [k1, k2, k3, k4], 2.2).unwrap()
    };
    let camera = model(parameters);
    for sample in [[0.0, 0.0, 2.0], [0.3, -0.2, 1.5], [0.9, -0.4, -0.6]] {
        let projection = camera.project_with_intrinsics(&point(sample)).unwrap();
        let pixel = camera.project(&point(sample)).unwrap();
        assert_eq!(projection.pixel, pixel);
        check_columns(sample, projection.point.into_rows(), |xyz| {
            camera.project(&point(xyz)).unwrap()
        });
        check_columns(parameters, projection.intrinsics.into_rows(), |params| {
            model(params).project(&point(sample)).unwrap()
        });

        let inverse = camera.unproject_with_jacobians(&pixel).unwrap();
        assert_eq!(inverse.bearing, camera.unproject(&pixel).unwrap());
        check_columns(pixel, inverse.pixel.into_rows(), |uv| {
            camera.unproject(&uv).unwrap().into_rows().map(|[v]| v)
        });
        check_columns(parameters, inverse.intrinsics.into_rows(), |params| {
            model(params)
                .unproject(&pixel)
                .unwrap()
                .into_rows()
                .map(|[v]| v)
        });
    }
}

#[test]
fn distorted_pinhole_projection_and_bearing_derivatives() {
    use vio_camera::{Pinhole, RadTan};

    let parameters = [320.0, 290.0, 280.0, 240.0, -0.12, 0.035, 0.004, -0.007];
    let model = |[fx, fy, cx, cy, k1, k2, p1, p2]: [f64; 8]| {
        (
            Pinhole::new(fx, fy, cx, cy).unwrap(),
            RadTan::new([k1, k2, p1, p2]).unwrap(),
        )
    };
    let (camera, lens) = model(parameters);
    for sample in [[0.0, 0.0, 2.0], [0.3, -0.2, 1.5], [0.9, -0.7, 1.0]] {
        let projection = lens
            .project_with_intrinsics(&camera, &point(sample))
            .unwrap();
        let pixel = lens.project(&camera, &point(sample)).unwrap();
        assert_eq!(projection.pixel, pixel);
        check_columns(sample, projection.point.into_rows(), |xyz| {
            lens.project(&camera, &point(xyz)).unwrap()
        });
        check_columns(parameters, projection.intrinsics.into_rows(), |params| {
            let (camera, lens) = model(params);
            lens.project(&camera, &point(sample)).unwrap()
        });

        let inverse = lens.unproject_with_jacobians(&camera, &pixel).unwrap();
        let [x, y, z] = sample;
        let norm = (x * x + y * y + z * z).sqrt();
        for ([actual], original) in inverse.bearing.into_rows().into_iter().zip(sample) {
            assert!((actual - original / norm).abs() < 1e-12);
        }
        check_columns(pixel, inverse.pixel.into_rows(), |uv| {
            lens.unproject(&camera, &uv)
                .unwrap()
                .into_rows()
                .map(|[v]| v)
        });
        check_columns(parameters, inverse.intrinsics.into_rows(), |params| {
            let (camera, lens) = model(params);
            lens.unproject(&camera, &pixel)
                .unwrap()
                .into_rows()
                .map(|[v]| v)
        });
    }
}

#[test]
fn camera_derivatives_reject_invalid_inputs_and_singular_distortion() {
    use vio_camera::{Pinhole, RadTan};
    use vio_math::VioError;

    let angular = KannalaBrandt::new([1.0; 4], [0.0; 4], 1.0).unwrap();
    assert_eq!(
        angular.project_with_intrinsics(&point([0.0; 3])),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        angular.unproject_with_jacobians(&[3.0, 1.0]),
        Err(VioError::InvalidProjection)
    );

    let pinhole = Pinhole::new(1.0, 1.0, 0.0, 0.0).unwrap();
    let lens = RadTan::new([-1.0 / 3.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(
        lens.project_with_intrinsics(&pinhole, &point([0.0, 0.0, -1.0])),
        Err(VioError::InvalidProjection)
    );
    assert_eq!(
        lens.project_with_intrinsics(&pinhole, &point([f64::NAN, 0.0, 1.0])),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        lens.unproject_with_jacobians(&pinhole, &[1.0, 0.0]),
        Err(VioError::SingularMatrix)
    );
}
