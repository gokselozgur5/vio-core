#![forbid(unsafe_code)]

use vio_cli::{read_poses, replay, write_poses, Frame, TrajectoryError};
use vio_frontend::pyramid::GrayImage;
use vio_imu::MotionSample;
use vio_math::{Vec3, VioError};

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

#[test]
fn rotations_written_with_nine_decimals_load_as_rotations() {
    let text = "timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22\n\
        1,0,0,0,0.273847282,-0.669742618,0.690255382,\
        0.908945866,0.414806339,0.041870197,\
        -0.314364563,0.615938736,0.722353373\n";
    let poses = read_poses(text.as_bytes()).unwrap();
    let rows = poses[0].pose.rot.matrix().into_rows();
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows.iter().enumerate() {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-14, "{i} {j} {dot}");
        }
    }
}

#[test]
fn rotation_tolerance_ends_at_one_part_in_a_million() {
    // The first diagonal entry d gives a row residual of about twice (d - 1);
    // the off-diagonal entry is its own residual.
    for (r00, r01, r22, accepted) in [
        ("1.000000499", "0", "1", true),
        ("1.000000501", "0", "1", false),
        ("1", "0.000000999", "1", true),
        ("1", "0.000001001", "1", false),
        ("1", "0", "-1", false),
    ] {
        let text = format!(
            "timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22\n\
             1,0,0,0,{r00},{r01},0,0,1,0,0,0,{r22}\n"
        );
        match read_poses(text.as_bytes()) {
            Ok(_) => assert!(accepted, "{r00} {r01} {r22}"),
            Err(TrajectoryError::InvalidPose { line: 2, error }) => {
                assert!(!accepted, "{r00} {r01} {r22}");
                assert_eq!(error, VioError::InvalidParameter);
            }
            Err(other) => panic!("{other:?}"),
        }
    }
}
