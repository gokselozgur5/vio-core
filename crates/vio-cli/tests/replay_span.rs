#![forbid(unsafe_code)]

use vio_cli::{replay, Frame, TimedPose};
use vio_frontend::pyramid::GrayImage;
use vio_imu::{ImageSpan, MotionIntegrator, MotionSample};
use vio_math::{Se3, Vec3};

#[test]
fn every_pose_integrates_the_part_of_the_span_before_the_image() {
    let sample = |timestamp_ns, rate: [f64; 3], accel: [f64; 3]| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows(rate.map(|value| [value])),
        acceleration: Vec3::from_rows(accel.map(|value| [value])),
    };
    let imu = [
        sample(0, [0.1, -0.2, 0.3], [0.5, -0.4, 9.0]),
        sample(10_000_000, [0.4, 0.1, -0.2], [-0.3, 0.6, 10.2]),
        sample(20_000_000, [-0.1, 0.3, 0.2], [0.2, 0.1, 9.6]),
    ];
    let image = GrayImage::new(&[0], (1, 1), 1).unwrap();
    let times = [0, 2_500_000, 7_000_000, 10_000_000, 13_000_000, 20_000_000];
    let frames = times.map(|timestamp_ns| Frame {
        timestamp_ns,
        image,
    });
    let poses = replay(&imu, &frames).unwrap();
    let expected = times.map(|timestamp_ns| {
        let mut motion = MotionIntegrator::<f64>::new(Vec3::zeros(), Vec3::zeros()).unwrap();
        let span = ImageSpan::new(&imu).unwrap();
        let (before, _) = span.split_at(timestamp_ns).unwrap();
        before.integrate(&mut motion).unwrap();
        let delta = motion.delta();
        let seconds = (timestamp_ns - imu[0].timestamp_ns) as f64 * 1e-9;
        let mut position = delta.position.into_rows();
        position[2][0] -= 0.5 * 9.81 * seconds * seconds;
        TimedPose {
            timestamp_ns,
            pose: Se3 {
                rot: delta.rotation,
                trans: Vec3::from_rows(position),
            },
        }
    });
    assert_eq!(poses, expected);
}
