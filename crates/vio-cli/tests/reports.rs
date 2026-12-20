#![forbid(unsafe_code)]

use vio_cli::{parse_frame, parse_imu, replay, TimedPose};

const RECORDING: &str = "imu 0 0 0 0 0 0 9.81\nframe 0 1 1 0\nimu 500000000 0 0 0 0 0 9.81\nframe 500000000 1 1 1\nimu 1000000000 0.5 0 0 0 0 9.81\nframe 1000000000 1 1 2\nimu 1500000000 0 0 0 0 0 9.81\nframe 1500000000 1 1 3\nimu 2000000000 0 0 0 0 0 9.81\nframe 2000000000 1 1 4";

fn replay_once() -> Vec<TimedPose> {
    let mut imu = Vec::new();
    let mut records = Vec::new();
    for line in RECORDING.lines() {
        let (tag, payload) = line.split_once(' ').unwrap();
        match tag {
            "imu" => imu.push(parse_imu(payload).unwrap()),
            "frame" => records.push(parse_frame(payload).unwrap()),
            other => panic!("first failing input: {other}"),
        }
    }
    let frames: Vec<_> = records.iter().map(|r| r.as_frame().unwrap()).collect();
    replay(&imu, &frames).unwrap()
}

#[test]
fn repeated_replay_keeps_sample_timestamps() {
    let (first, second) = (replay_once(), replay_once());
    assert_eq!(first.len(), second.len());
    for (index, (left, right)) in first.iter().zip(&second).enumerate() {
        assert_eq!(
            left.timestamp_ns, right.timestamp_ns,
            "first failing input: {index}"
        );
    }
}
