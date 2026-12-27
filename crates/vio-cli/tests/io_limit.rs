#![forbid(unsafe_code)]

use std::io::Cursor;
use vio_cli::{
    parse_frame, parse_imu, replay, replay_stream, FrameRecord, ReplayError, StreamError, TimedPose,
};
use vio_imu::MotionSample;

fn generated_trace(samples: usize) -> String {
    let mut trace = String::new();
    for index in 0..samples {
        let timestamp_ns = index as i64 * 1_000_000;
        trace.push_str(&format!("imu {timestamp_ns} 0 0 0 0 0 9.81\n"));
        trace.push_str(&format!("frame {timestamp_ns} 1 1 0\n"));
    }
    trace
}

fn in_memory(trace: &str) -> Vec<TimedPose> {
    let mut imu = Vec::<MotionSample<f64>>::new();
    let mut records = Vec::<FrameRecord>::new();
    for line in trace.lines() {
        let (tag, payload) = line.split_once(' ').unwrap();
        match tag {
            "imu" => imu.push(parse_imu(payload).unwrap()),
            "frame" => records.push(parse_frame(payload).unwrap()),
            _ => panic!("unexpected tag"),
        }
    }
    let frames: Vec<_> = records
        .iter()
        .map(|record| record.as_frame().unwrap())
        .collect();
    replay(&imu, &frames).unwrap()
}

#[test]
fn matches_long_trace_with_bounded_resident_records() {
    let trace = generated_trace(64);
    let streamed = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap();
    assert_eq!(streamed.poses, in_memory(&trace));
    assert!(streamed.peak_resident <= 8);
    assert!(streamed.peak_resident < 128);
}

#[test]
fn measures_peak_resident_and_returns_first_order_error() {
    let trace = generated_trace(32);
    let streamed = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap();
    assert!(streamed.peak_resident >= 2);
    assert!(streamed.peak_resident <= 8);

    let disordered = "\
imu 0 0 0 0 0 0 9.81
imu 2000000 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
imu 3000000 0 0 0 0 0 9.81
frame 0 1 1 0
";
    let error = replay_stream(Cursor::new(disordered.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("NonMonotonicTimestamp"), "{text}");
}

#[test]
fn matches_batch_when_imu_arrives_before_frames() {
    let trace = "\
imu 0 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
imu 2000000 0 0 0 0 0 9.81
frame 0 1 1 0
frame 1000000 1 1 0
frame 2000000 1 1 0
";
    let streamed = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap();
    assert_eq!(streamed.poses, in_memory(trace));
}

#[test]
fn rejects_invalid_terminal_imu_after_earlier_frames() {
    let trace = "\
imu 0 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
imu 2000000 0 0 0 0 0 161
frame 0 1 1 0
frame 1000000 1 1 0
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("InvalidImuSample"), "{text}");
}

#[test]
fn rejects_a_single_imu_sample() {
    let trace = "imu 0 0 0 0 0 0 9.81\nframe 0 1 1 0\n";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("InvalidImuSample"), "{text}");
}

#[test]
fn rejects_invalid_imu_after_the_last_frame() {
    let trace = "\
imu 0 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
frame 0 1 1 0
frame 1000000 1 1 0
imu 2000000 0 0 0 0 0 161
imu 3000000 0 0 0 0 0 9.81
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("InvalidImuSample"), "{text}");
}

#[test]
fn rejects_nonfinite_imu_after_the_last_frame() {
    let trace = "\
imu 0 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
frame 0 1 1 0
frame 1000000 1 1 0
imu 2000000 0 0 0 0 0 NaN
imu 3000000 0 0 0 0 0 9.81
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("NonFiniteInput"), "{text}");
}

#[test]
fn rejects_overrate_gyro_after_the_last_frame() {
    let trace = "\
imu 0 0 0 0 0 0 9.81
imu 1000000 0 0 0 0 0 9.81
frame 0 1 1 0
frame 1000000 1 1 0
imu 2000000 40 0 0 0 0 9.81
imu 3000000 0 0 0 0 0 9.81
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("InvalidImuSample"), "{text}");
}

#[test]
fn rejects_a_frame_before_the_first_imu_sample() {
    let trace = "\
frame 0 1 1 0
imu 1000000 0 0 0 0 0 9.81
imu 2000000 0 0 0 0 0 9.81
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    assert!(
        matches!(error, StreamError::Replay(ReplayError::FrameOutsideImuSpan)),
        "{error}"
    );
}

#[test]
fn rejects_an_early_frame_behind_a_later_frame() {
    let trace = "\
frame 0 1 1 0
frame 1500000 1 1 0
imu 1000000 0 0 0 0 0 9.81
imu 2000000 0 0 0 0 0 9.81
";
    let error = replay_stream(Cursor::new(trace.as_bytes()), 8).unwrap_err();
    assert!(
        matches!(error, StreamError::Replay(ReplayError::FrameOutsideImuSpan)),
        "{error}"
    );
}

#[test]
fn matches_batch_with_many_frames_buffered_ahead_of_imu() {
    let mut trace = String::from("imu 0 0 0 0 0 0 9.81\n");
    for timestamp_ns in 1..=2_000 {
        trace.push_str(&format!("frame {timestamp_ns} 1 1 0\n"));
    }
    trace.push_str("imu 5000000 0 0 0 0 0 9.81\n");
    let streamed = replay_stream(Cursor::new(trace.as_bytes()), 4_096).unwrap();
    assert_eq!(streamed.poses, in_memory(&trace));
}
