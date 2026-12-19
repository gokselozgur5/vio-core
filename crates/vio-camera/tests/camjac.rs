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
