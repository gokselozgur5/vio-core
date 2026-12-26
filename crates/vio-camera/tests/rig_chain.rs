use core::f64::consts::FRAC_PI_2;
use vio_camera::{relative_extrinsic, CameraExtrinsic};
use vio_math::{Se3, So3, Vec3, VioError};

fn camera(id: u32, rot: [f64; 3], trans: [f64; 3]) -> CameraExtrinsic<f64> {
    let body_from_camera = Se3 {
        rot: So3::exp(&Vec3::from_rows(rot.map(|v| [v]))).unwrap(),
        trans: Vec3::from_rows(trans.map(|v| [v])),
    };
    CameraExtrinsic {
        id,
        body_from_camera,
    }
}

fn close(pose: &Se3<f64>, point: [f64; 3], expected: [f64; 3]) {
    let moved = pose.act(&Vec3::from_rows(point.map(|v| [v]))).unwrap();
    for ([actual], expected) in moved.into_rows().into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

fn rig() -> [CameraExtrinsic<f64>; 3] {
    [
        camera(0, [0.0, 0.0, FRAC_PI_2], [1.0, 0.0, 0.0]),
        camera(1, [FRAC_PI_2, 0.0, 0.0], [0.0, 2.0, 0.0]),
        camera(2, [0.3, -0.7, 0.2], [-0.5, 0.4, 1.5]),
    ]
}

#[test]
fn noncommuting_pair_recovers_each_baseline() {
    let [c0, c1, _] = rig();
    let forward = relative_extrinsic(&c0, &c1).unwrap();
    close(&forward, [0.0; 3], [2.0, 1.0, 0.0]);
    // Camera 1's x axis is body x, which is camera 0's negative y axis.
    close(&forward, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
    let backward = relative_extrinsic(&c1, &c0).unwrap();
    close(&backward, [0.0; 3], [1.0, 0.0, 2.0]);
}
