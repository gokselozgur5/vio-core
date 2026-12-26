#![forbid(unsafe_code)]

use vio_cli::{read_poses, replay, write_poses, Frame};
use vio_frontend::pyramid::GrayImage;
use vio_imu::MotionSample;
use vio_math::Vec3;

#[test]
fn ten_seconds_of_replay_output_loads() {
    let image = GrayImage::new(&[0], (1, 1), 1).unwrap();
    let imu: Vec<_> = (0..=2000)
        .map(|i| MotionSample {
            timestamp_ns: i * 5_000_000,
            angular_velocity: Vec3::from_rows([[0.3], [-0.2], [0.5]]),
            acceleration: Vec3::from_rows([[0.1], [0.0], [9.81]]),
        })
        .collect();
    let frames: Vec<_> = imu
        .iter()
        .map(|sample| Frame {
            timestamp_ns: sample.timestamp_ns,
            image,
        })
        .collect();
    let poses = replay(&imu, &frames).unwrap();
    let mut bytes = Vec::new();
    write_poses(&mut bytes, &poses).unwrap();
    let loaded = read_poses(bytes.as_slice()).unwrap();
    assert_eq!(loaded.len(), poses.len());
    for (read, wrote) in loaded.iter().zip(&poses) {
        assert_eq!(read.timestamp_ns, wrote.timestamp_ns);
        assert_eq!(read.pose.trans, wrote.pose.trans);
        let read = read.pose.rot.matrix().into_rows();
        let wrote = wrote.pose.rot.matrix().into_rows();
        for (a, b) in read.iter().flatten().zip(wrote.iter().flatten()) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }
}
