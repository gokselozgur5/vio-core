use vio_backend::{reanchor, InverseDepthLandmark, Reanchor};
use vio_camera::Pinhole;
use vio_math::{Se3, So3, Vec3};

const WORLD: [f64; 3] = [0.5, 0.2, 4.0];

fn vector([x, y, z]: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

fn pose(yaw: f64, trans: [f64; 3]) -> Se3<f64> {
    Se3 {
        rot: So3::exp(&vector([0.0, yaw, 0.0])).unwrap(),
        trans: vector(trans),
    }
}

fn old_landmark() -> InverseDepthLandmark {
    InverseDepthLandmark::new([0.125, 0.05], 0.25).unwrap()
}

#[test]
fn moved_anchor_preserves_world_point_and_projection() {
    let new_host = pose(0.3, [1.0, 0.0, 0.0]);
    let outcome = reanchor(&old_landmark(), &Se3::identity(), &[new_host]).unwrap();
    let Reanchor::Moved { host: 0, landmark } = outcome else {
        panic!("expected a move to the only host, got {outcome:?}");
    };
    let ([x, y], rho) = landmark.bearing_and_inverse_depth();
    let z = -0.5 * 0.3_f64.sin() + 4.0 * 0.3_f64.cos();
    assert!((rho - 1.0 / z).abs() < 1e-12);
    assert!((rho - 0.272214).abs() < 1e-6);
    let rebuilt = new_host.act(&vector([x / rho, y / rho, 1.0 / rho]));
    for ([actual], expected) in rebuilt.unwrap().into_rows().into_iter().zip(WORLD) {
        assert!((actual - expected).abs() < 1e-12);
    }
    let camera = Pinhole::new(1.0, 1.0, 0.0, 0.0).unwrap();
    let third = pose(-0.2, [-0.4, 0.3, 0.5]);
    let in_third = third.inverse().unwrap().act(&vector(WORLD)).unwrap();
    let observed = camera.project(&in_third).unwrap();
    let residual = landmark.residual(&camera, &new_host, &third, observed);
    assert!(residual.unwrap().into_iter().all(|v| v.abs() < 1e-12));
}
