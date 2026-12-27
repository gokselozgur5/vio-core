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

#[test]
fn decimal_seconds_match_integer_nanoseconds_exactly() {
    let nanos = load("timestamp_ns", "1403636579763555584", POSE).unwrap();
    let seconds = load("timestamp_s", "1403636579.763555584", POSE).unwrap();
    assert_eq!(seconds[0].timestamp_ns, 1403636579763555584);
    assert_eq!(seconds, nanos);
}

#[test]
fn timestamp_without_a_unit_is_ambiguous() {
    for stamp in ["1403636579763555584", "1403636579.763555584"] {
        let result = load("timestamp", stamp, POSE);
        assert!(matches!(
            result,
            Err(TrajectoryError::AmbiguousTimestampUnit)
        ));
    }
}

#[test]
fn timestamps_cover_exactly_the_i64_range() {
    for (stamp, expected) in [
        ("9223372036.854775807", i64::MAX),
        ("-9223372036.854775808", i64::MIN),
        ("-0.5", -500_000_000),
        ("2", 2_000_000_000),
        ("2.0000000010", 2_000_000_001),
    ] {
        let poses = load("timestamp_s", stamp, POSE).unwrap();
        assert_eq!(poses[0].timestamp_ns, expected, "{stamp}");
    }
    for (unit, stamp) in [
        ("timestamp_s", "9223372036.854775808"),
        ("timestamp_s", "-9223372036.854775809"),
        ("timestamp_s", "999999999999999999999999999999999999999"),
        ("timestamp_ns", "9223372036854775808"),
    ] {
        let result = load(unit, stamp, POSE);
        assert!(
            matches!(result, Err(TrajectoryError::TimestampOverflow { line: 2 })),
            "{stamp}: {result:?}"
        );
    }
}

#[test]
fn inexact_or_malformed_timestamps_are_rejected() {
    for (unit, stamp) in [
        ("timestamp_s", "1.0000000001"),
        ("timestamp_s", "1."),
        ("timestamp_s", ".5"),
        ("timestamp_s", "1e9"),
        ("timestamp_s", "-"),
        ("timestamp_ns", "1.5"),
    ] {
        let result = load(unit, stamp, POSE);
        assert!(
            matches!(result, Err(TrajectoryError::InvalidRecord { line: 2 })),
            "{stamp}: {result:?}"
        );
    }
}

#[test]
fn non_finite_translations_are_not_written() {
    for (value, name) in [(f64::NAN, "NaN"), (f64::INFINITY, "inf")] {
        let poses = [TimedPose {
            timestamp_ns: 1,
            pose: Se3 {
                rot: So3::exp(&Vec3::from_rows([[0.0]; 3])).unwrap(),
                trans: Vec3::from_rows([[value], [0.0], [0.0]]),
            },
        }];
        let mut bytes = Vec::new();
        let error = write_poses(&mut bytes, &poses).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains(name), "{error}");
        assert!(bytes.is_empty());
    }
}

#[test]
fn one_leading_byte_order_mark_is_ignored() {
    let file = format!("timestamp_ns,{COLUMNS}\n1,0,0,0,1,0,0,0,1,0,0,0,1\n");
    let marked = format!("\u{feff}{file}");
    let poses = read_poses(marked.as_bytes()).unwrap();
    assert_eq!(poses, read_poses(file.as_bytes()).unwrap());
    assert_eq!((poses.len(), poses[0].timestamp_ns), (1, 1));

    let twice = read_poses(format!("\u{feff}{marked}").as_bytes());
    assert!(matches!(twice, Err(TrajectoryError::InvalidHeader)));

    let later = read_poses(marked.replace("\n1,", "\n\u{feff}1,").as_bytes());
    assert!(matches!(
        later,
        Err(TrajectoryError::InvalidRecord { line: 2 })
    ));
}
