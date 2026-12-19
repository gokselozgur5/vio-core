use vio_backend::InverseDepthLandmark;
use vio_camera::Pinhole;
use vio_math::{Matrix, Se3, Vec3};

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
