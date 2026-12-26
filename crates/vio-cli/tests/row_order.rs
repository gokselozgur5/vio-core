use vio_cli::{read_poses, TimedPose, TrajectoryError};

const COLUMNS: &str = "x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";
const POSE: &str = "1.5,-2,0.25,0,-1,0,1,0,0,0,0,1";

fn load(unit: &str, stamps: &[&str]) -> Result<Vec<TimedPose>, TrajectoryError> {
    let mut text = format!("{unit},{COLUMNS}\n");
    for stamp in stamps {
        text.push_str(&format!("{stamp},{POSE}\n"));
    }
    read_poses(text.as_bytes())
}

fn decreasing_line(unit: &str, stamps: &[&str]) -> usize {
    match load(unit, stamps) {
        Err(TrajectoryError::DecreasingTimestamp { line }) => line,
        Err(other) => panic!("unexpected error: {other}"),
        Ok(poses) => panic!("loaded {} poses", poses.len()),
    }
}

#[test]
fn a_decreasing_timestamp_names_its_line() {
    assert_eq!(decreasing_line("timestamp_ns", &["2", "1"]), 3);
}

#[test]
fn equal_timestamps_load_in_input_order() {
    let poses = load("timestamp_ns", &["5", "5"]).unwrap();
    let stamps: Vec<i64> = poses.iter().map(|pose| pose.timestamp_ns).collect();
    assert_eq!(stamps, [5, 5]);
}

#[test]
fn each_row_is_compared_with_the_previous_one() {
    assert_eq!(decreasing_line("timestamp_ns", &["1", "3", "2"]), 4);
}

#[test]
fn timestamps_are_compared_with_their_sign() {
    assert_eq!(decreasing_line("timestamp_ns", &["-1", "-2"]), 3);
}

#[test]
fn seconds_are_compared_to_the_nanosecond() {
    assert_eq!(decreasing_line("timestamp_s", &["1.0", "0.999999999"]), 3);
}

#[test]
fn a_malformed_decreasing_row_is_an_invalid_record() {
    let long_row = format!("1,{POSE},0");
    let text = format!("timestamp_ns,{COLUMNS}\n2,{POSE}\n{long_row}\n");
    let result = read_poses(text.as_bytes());
    assert!(matches!(
        result,
        Err(TrajectoryError::InvalidRecord { line: 3 })
    ));
}
