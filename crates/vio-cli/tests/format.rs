#![forbid(unsafe_code)]

use vio_cli::{read_poses, write_poses, TimedPose, TrajectoryError};
use vio_math::{Se3, So3, Vec3, VioError};

const COLUMNS: &str = "x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";
const POSE: &str = "1.5,-2,0.25,0,-1,0,1,0,0,0,0,1";

fn load(unit: &str, stamp: &str, pose: &str) -> Result<Vec<TimedPose>, TrajectoryError> {
    read_poses(format!("{unit},{COLUMNS}\n{stamp},{pose}\n").as_bytes())
}

#[test]
fn written_poses_load_unchanged() {
    let pose = Se3 {
        rot: So3::exp(&Vec3::from_rows([[0.1], [-0.2], [0.3]])).unwrap(),
        trans: Vec3::from_rows([[0.1], [-2.5], [1e-12]]),
    };
    let poses = [TimedPose {
        timestamp_ns: 1403636579763555584,
        pose,
    }];
    let mut bytes = Vec::new();
    write_poses(&mut bytes, &poses).unwrap();
    assert_eq!(read_poses(bytes.as_slice()).unwrap(), poses);
}

#[test]
fn non_finite_and_non_rotation_poses_are_rejected() {
    for (pose, expected) in [
        (POSE.replace("1.5", "NaN"), VioError::NonFiniteInput),
        (POSE.replace("0,0,1", "0,0,inf"), VioError::NonFiniteInput),
        (POSE.replace("0,0,1", "0,0,2"), VioError::InvalidParameter),
    ] {
        match load("timestamp_ns", "1", &pose) {
            Err(TrajectoryError::InvalidPose { line: 2, error }) => assert_eq!(error, expected),
            other => panic!("{pose}: {other:?}"),
        }
    }
}

#[test]
fn rows_with_the_wrong_field_count_are_rejected() {
    for pose in [POSE.to_string() + ",0", POSE[..POSE.len() - 2].to_string()] {
        let result = load("timestamp_ns", "1", &pose);
        assert!(matches!(
            result,
            Err(TrajectoryError::InvalidRecord { line: 2 })
        ));
    }
}
