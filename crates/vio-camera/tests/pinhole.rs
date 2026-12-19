use vio_camera::{CameraModel, Pinhole};
use vio_math::{Vec3, VioError};

#[test]
fn optical_center_recovers_principal_axis_at_shallow_depth() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let center = [32.0, 24.0];
    let axis = CameraModel::unproject(&camera, &center).unwrap();
    assert_eq!(axis.into_rows(), [[0.0], [0.0], [1.0]]);
    let shallow_point = Vec3::from_rows([[0.0], [0.0], [f64::MIN_POSITIVE]]);
    assert_eq!(CameraModel::project(&camera, &shallow_point), Ok(center));
}

#[test]
fn off_axis_ray_round_trips_in_f64() {
    let camera = Pinhole::<f64>::new(121.5, 95.25, 32.5, 24.25).unwrap();
    let point = Vec3::from_rows([[0.7], [-0.4], [2.3]]);
    let pixel = camera.project(&point).unwrap();
    let ray = camera.unproject(&pixel).unwrap();
    let [[x], [y], [z]] = ray.into_rows();
    assert!((x - 0.7 / 2.3).abs() < 1e-12);
    assert!((y + 0.4 / 2.3).abs() < 1e-12);
    assert_eq!(z, 1.0);
    for (actual, expected) in camera.project(&ray).unwrap().into_iter().zip(pixel) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn off_axis_ray_round_trips_in_f32() {
    let camera = Pinhole::<f32>::new(128.0, 96.0, 32.0, 24.0).unwrap();
    let point = Vec3::from_rows([[1.0], [-2.0], [4.0]]);
    let pixel = camera.project(&point).unwrap();
    assert_eq!(pixel, [64.0, -24.0]);
    let ray = camera.unproject(&pixel).unwrap();
    assert_eq!(ray.into_rows(), [[0.25], [-0.5], [1.0]]);
    assert_eq!(camera.project(&ray), Ok(pixel));
}

#[test]
fn rejects_invalid_intrinsics() {
    for [fx, fy] in [[0.0, 95.0], [120.0, -1.0]] {
        assert_eq!(
            Pinhole::<f64>::new(fx, fy, 32.0, 24.0),
            Err(VioError::InvalidParameter)
        );
    }
    for [fx, fy, cx, cy] in [
        [f64::INFINITY, 95.0, 32.0, 24.0],
        [120.0, f64::NAN, 32.0, 24.0],
        [120.0, 95.0, f64::NAN, 24.0],
        [120.0, 95.0, 32.0, f64::NEG_INFINITY],
    ] {
        assert_eq!(Pinhole::new(fx, fy, cx, cy), Err(VioError::NonFiniteInput));
    }
}

#[test]
fn rejects_invalid_points_and_pixels() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    for depth in [0.0, -0.0, -1.0] {
        let point = Vec3::from_rows([[0.0], [0.0], [depth]]);
        assert_eq!(camera.project(&point), Err(VioError::InvalidProjection));
        assert_eq!(
            camera.project_with_jacobian(&point),
            Err(VioError::InvalidProjection)
        );
    }
    for point in [
        Vec3::from_rows([[f64::NAN], [0.0], [1.0]]),
        Vec3::from_rows([[0.0], [0.0], [f64::INFINITY]]),
    ] {
        assert_eq!(camera.project(&point), Err(VioError::NonFiniteInput));
    }
    for pixel in [[f64::NAN, 24.0], [32.0, f64::NEG_INFINITY]] {
        assert_eq!(camera.unproject(&pixel), Err(VioError::NonFiniteInput));
    }
}

#[test]
fn rejects_nonfinite_results_from_finite_inputs() {
    let camera = Pinhole::<f64>::new(f64::MAX, 1.0, 0.0, 0.0).unwrap();
    let off_axis = Vec3::from_rows([[2.0], [0.0], [1.0]]);
    assert_eq!(camera.project(&off_axis), Err(VioError::NonFiniteInput));

    let shallow_axis = Vec3::from_rows([[0.0], [0.0], [0.5]]);
    assert_eq!(camera.project(&shallow_axis), Ok([0.0, 0.0]));
    assert_eq!(
        camera.project_with_jacobian(&shallow_axis),
        Err(VioError::NonFiniteInput)
    );

    let camera = Pinhole::<f32>::new(0.5, 1.0, 0.0, -f32::MAX).unwrap();
    for pixel in [[f32::MAX, 0.0], [0.0, f32::MAX]] {
        assert_eq!(camera.unproject(&pixel), Err(VioError::NonFiniteInput));
    }
}

#[test]
fn analytic_jacobian_matches_f64_central_differences() {
    let camera = Pinhole::<f64>::new(120.0, 95.0, 32.0, 24.0).unwrap();
    let coordinates = [[0.7], [-0.4], [2.3]];
    let point = Vec3::from_rows(coordinates);
    let (pixel, jacobian) = camera.project_with_jacobian(&point).unwrap();
    assert_eq!(Ok(pixel), camera.project(&point));
    let rows = jacobian.into_rows();
    let step = 1e-7;
    for column in 0..3 {
        let mut plus = coordinates;
        let mut minus = coordinates;
        plus[column][0] += step;
        minus[column][0] -= step;
        let plus = camera.project(&Vec3::from_rows(plus)).unwrap();
        let minus = camera.project(&Vec3::from_rows(minus)).unwrap();
        for row in 0..2 {
            let difference = (plus[row] - minus[row]) / (2.0 * step);
            assert!((rows[row][column] - difference).abs() < 1e-6);
        }
    }
}

#[test]
fn analytic_jacobian_matches_f32_central_differences() {
    let camera = Pinhole::<f32>::new(128.0, 96.0, 32.0, 24.0).unwrap();
    let coordinates = [[1.0], [-2.0], [4.0]];
    let point = Vec3::from_rows(coordinates);
    let (pixel, jacobian) = camera.project_with_jacobian(&point).unwrap();
    assert_eq!(Ok(pixel), camera.project(&point));
    let rows = jacobian.into_rows();
    let step = 1e-2;
    for column in 0..3 {
        let mut plus = coordinates;
        let mut minus = coordinates;
        plus[column][0] += step;
        minus[column][0] -= step;
        let plus = camera.project(&Vec3::from_rows(plus)).unwrap();
        let minus = camera.project(&Vec3::from_rows(minus)).unwrap();
        for row in 0..2 {
            let difference = (plus[row] - minus[row]) / (2.0 * step);
            assert!((rows[row][column] - difference).abs() < 1e-3);
        }
    }
}
