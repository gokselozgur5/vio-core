use vio_backend::{DepthNormalBlock, InverseDepthLandmark};
use vio_camera::Pinhole;
use vio_math::{Matrix, Se3, Vec3, VioError};

const RAY: [f64; 2] = [0.18, -0.12];

fn pose(tangent: [f64; 6]) -> Se3<f64> {
    Se3::exp(&Matrix::from_rows(tangent.map(|value| [value]))).unwrap()
}

fn camera() -> Pinhole<f64> {
    Pinhole::new(400.0, 370.0, 320.0, 240.0).unwrap()
}

#[test]
fn same_landmark_has_zero_residual_at_two_camera_poses() {
    let camera = camera();
    let host = pose([0.3, -0.2, 0.1, 0.04, -0.07, 0.03]);
    let target = pose([-0.2, 0.4, 0.3, -0.1, 0.05, 0.02]);
    let depth = 4.0;
    let landmark = InverseDepthLandmark::new(RAY, 1.0 / depth).unwrap();
    let host_point = Vec3::from_rows([[RAY[0] * depth], [RAY[1] * depth], [depth]]);
    let world_point = host.act(&host_point).unwrap();

    for view in [host, target] {
        let point = view.inverse().unwrap().act(&world_point).unwrap();
        let observed = camera.project(&point).unwrap();
        let residual = landmark.residual(&camera, &host, &view, observed).unwrap();
        assert!(residual.into_iter().all(|value| value.abs() < 1e-10));
    }
}

#[test]
fn right_tangent_and_depth_jacobians_match_central_differences() {
    let camera = camera();
    let host = pose([0.3, -0.2, 0.1, 0.04, -0.07, 0.03]);
    let target = pose([-0.2, 0.4, 0.3, -0.1, 0.05, 0.02]);
    let observed = [398.0, 172.0];
    let step = 1e-6;
    for rho in [0.25, 1e-4] {
        let residual = |host: &Se3<f64>, target: &Se3<f64>, rho| {
            InverseDepthLandmark::new(RAY, rho)
                .unwrap()
                .residual(&camera, host, target, observed)
                .unwrap()
        };
        let jacobians = InverseDepthLandmark::new(RAY, rho)
            .unwrap()
            .linearize(&camera, &host, &target, observed)
            .unwrap();
        assert_eq!(jacobians.residual, residual(&host, &target, rho));
        let host_rows = jacobians.host.into_rows();
        let target_rows = jacobians.target.into_rows();
        for column in 0..6 {
            let perturb = |view: &Se3<f64>, signed_step| {
                let mut tangent = [0.0; 6];
                tangent[column] = signed_step;
                view.compose(&pose(tangent)).unwrap()
            };
            let host_plus = residual(&perturb(&host, step), &target, rho);
            let host_minus = residual(&perturb(&host, -step), &target, rho);
            let target_plus = residual(&host, &perturb(&target, step), rho);
            let target_minus = residual(&host, &perturb(&target, -step), rho);
            for row in 0..2 {
                let host_fd = (host_plus[row] - host_minus[row]) / (2.0 * step);
                let target_fd = (target_plus[row] - target_minus[row]) / (2.0 * step);
                assert!((host_rows[row][column] - host_fd).abs() < 1e-6);
                assert!((target_rows[row][column] - target_fd).abs() < 1e-6);
            }
        }
        let depth_plus = residual(&host, &target, rho + step);
        let depth_minus = residual(&host, &target, rho - step);
        for (row, [derivative]) in jacobians.inverse_depth.into_rows().into_iter().enumerate() {
            let depth_fd = (depth_plus[row] - depth_minus[row]) / (2.0 * step);
            assert!((derivative - depth_fd).abs() < 1e-6);
        }
    }
}

#[test]
fn rejects_nonpositive_depth_and_nonfinite_landmark_inputs() {
    for depth in [0.0, -1.0] {
        assert_eq!(
            InverseDepthLandmark::new(RAY, depth),
            Err(VioError::InvalidParameter)
        );
    }
    assert_eq!(
        InverseDepthLandmark::new(RAY, f64::INFINITY),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        InverseDepthLandmark::new([f64::NAN, 0.0], 1.0),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn rejects_points_on_or_behind_the_target_camera_plane() {
    let landmark = InverseDepthLandmark::new(RAY, 1.0).unwrap();
    let host = Se3::identity();
    for target_z in [1.0, 2.0] {
        let target = pose([0.0, 0.0, target_z, 0.0, 0.0, 0.0]);
        assert_eq!(
            landmark.residual(&camera(), &host, &target, [0.0; 2]),
            Err(VioError::InvalidProjection)
        );
        assert_eq!(
            landmark.linearize(&camera(), &host, &target, [0.0; 2]),
            Err(VioError::InvalidProjection)
        );
    }
}

#[test]
fn rejects_nonfinite_observations_and_pose_translations() {
    let landmark = InverseDepthLandmark::new(RAY, 1.0).unwrap();
    let host = Se3::identity();
    let mut target = host;
    target.trans = Vec3::from_rows([[f64::INFINITY], [0.0], [0.0]]);
    assert_eq!(
        landmark.residual(&camera(), &host, &target, [0.0; 2]),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(
        landmark.linearize(&camera(), &host, &host, [f64::NAN, 0.0]),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn retract_moves_the_inverse_depth_and_keeps_the_ray() {
    let landmark = InverseDepthLandmark::new(RAY, 0.25).unwrap();
    let moved = landmark.retract(0.125).unwrap();
    assert_eq!(moved.bearing_and_inverse_depth(), (RAY, 0.375));
    assert_eq!(moved.retract(-0.125), Ok(landmark));
    for step in [-0.25, -0.3] {
        assert_eq!(landmark.retract(step), Err(VioError::InvalidParameter));
    }
    assert_eq!(landmark.bearing_and_inverse_depth(), (RAY, 0.25));
    for step in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(landmark.retract(step), Err(VioError::NonFiniteInput));
    }
    let largest = InverseDepthLandmark::new(RAY, f64::MAX).unwrap();
    assert_eq!(largest.retract(f64::MAX), Err(VioError::NonFiniteInput));
}

#[test]
fn recovered_increment_lowers_the_cost_through_retract() {
    let camera = camera();
    let host = Se3::identity();
    let mut target = host;
    target.trans = Vec3::from_rows([[0.5], [0.0], [0.0]]);
    let observed = [342.0, 195.6];
    let start = InverseDepthLandmark::new(RAY, 0.5).unwrap();
    let linear = start.linearize(&camera, &host, &target, observed).unwrap();
    let [x, y] = linear.residual;
    assert!((x + 50.0).abs() < 1e-9 && y.abs() < 1e-9);
    let [[u], [v]] = linear.inverse_depth.into_rows();
    let block = DepthNormalBlock::<6> {
        diagonal: u * u + v * v,
        gradient: u * x + v * y,
        coupling: [0.0; 6],
    };
    let increment = block.recover(&[0.0; 6]).unwrap();
    assert!((increment + 0.25).abs() < 1e-12);
    let solved = start.retract(increment).unwrap();
    let residual = solved.residual(&camera, &host, &target, observed).unwrap();
    assert!(residual.iter().map(|value| value * value).sum::<f64>() < 1e-12);
}
