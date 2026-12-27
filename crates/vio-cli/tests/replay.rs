#![forbid(unsafe_code)]

use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vio-cli"))
        .arg("replay")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn rejects_inconsistent_images_without_emitting_csv() {
    let output = run("imu 0 0 0 0 0 0 9.81\nframe 0 1 1 0\nframe 1 2 1 0 1\nimu 1 0 0 0 0 0 9.81");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("frame dimensions differ"));
}

#[test]
fn replays_interleaved_frames_with_nonzero_motion() {
    let input = "\
frame 0 1 1 0
imu 0 0 0 1.5707963267948966 2 0 9.81
frame 500000000 1 1 1
frame 1000000000 1 1 2
imu 1000000000 0 0 1.5707963267948966 3 0 9.81
frame 1000000000 1 1 3
frame 2000000000 1 1 4
imu 2000000000 1 0 -1.5707963267948966 0 0 9.81";
    let output = run(input);
    assert!(output.status.success(), "{:?}", output.stderr);
    assert_eq!(output.stdout, run(input).stdout);
    let csv = std::str::from_utf8(&output.stdout).unwrap();
    let rows: Vec<Vec<&str>> = csv
        .lines()
        .skip(1)
        .map(|line| line.split(',').collect())
        .collect();
    let times: Vec<_> = rows.iter().map(|row| row[0]).collect();
    assert_eq!(
        times,
        ["0", "500000000", "1000000000", "1000000000", "2000000000"]
    );
    assert_eq!(rows[2], rows[3]);
    let close = |row: usize, col: usize, expected: f64| {
        let actual: f64 = rows[row][col].parse().unwrap();
        assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
    };
    // Each interval averages the world-frame forces at its two boundaries.
    let (sin, cos) = 0.5_f64.sin_cos();
    close(1, 1, (2.0 + 2.5 * std::f64::consts::FRAC_1_SQRT_2) / 16.0);
    close(2, 1, 0.5);
    close(4, 1, 1.5 + 9.81 * sin / 4.0);
    close(4, 2, 3.0);
    close(4, 3, 9.81 * (cos - 1.0) / 4.0);
    close(4, 6, 0.5_f64.sin());
}

#[test]
fn rejects_invalid_records_and_spans_without_emitting_csv() {
    let cases = [
        (
            "frame 0 1 1 0 1\nimu 0 0 0 0 0 0 0\nimu 1 0 0 0 0 0 0",
            "PixelCount",
        ),
        ("imu 0 0 0 0 0 0\nframe 0 1 1 0", "MissingField"),
        (
            "imu 0 0 0 0 0 0 0\nimu 0 0 0 0 0 0 0\nframe 0 1 1 0",
            "NonMonotonicTimestamp",
        ),
        (
            "imu 0 0 0 0 0 0 0\nimu 1 0 0 0 0 0 0\nframe 2 1 1 0",
            "outside the IMU span",
        ),
        (
            "imu 0 0 0 0 0 0 0\nimu 1 0 0 0 0 0 0\nframe 1 1 1 0\nframe 0 1 1 0",
            "nondecreasing",
        ),
        (
            "imu 0 0 0 0 0 0 0\nimu 1 0 0 0 0 0 NaN\nframe 0 1 1 0",
            "NonFiniteInput",
        ),
        (
            "imu 0 0 0 0 0 0 0\nimu 1 0 0 0 0 0 161\nframe 0 1 1 0",
            "InvalidImuSample",
        ),
    ];
    for (input, diagnostic) in cases {
        let output = run(input);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{input}");
        assert!(output.stdout.is_empty(), "{input}");
        assert!(stderr.contains(diagnostic), "{stderr}");
    }
}

#[test]
fn a_reading_held_at_the_limit_replays_between_samples() {
    let cases = [
        ("0 0 35 0 0 0", 2_000),
        ("0 0 0 0 0 160", 1_000),
        ("0 0 35 0 0 0", 2_500_000),
        ("0 0 35 0 0 0", 5_000_000),
    ];
    for (reading, frame_ns) in cases {
        let first = format!("0 {reading}");
        let last = format!("5000000 {reading}");
        let frame = format!("{frame_ns} 1 1 0");
        let imu = [&first, &last].map(|line| vio_cli::parse_imu(line).unwrap());
        let record = vio_cli::parse_frame(&frame).unwrap();
        let poses = vio_cli::replay(&imu, &[record.as_frame().unwrap()]);
        assert_eq!(poses.map(|poses| poses.len()).ok(), Some(1), "{frame}");
        let trace = format!("imu {first}\nframe {frame}\nimu {last}");
        let streamed = vio_cli::replay_stream(trace.as_bytes(), 8);
        assert_eq!(streamed.map(|s| s.poses.len()).ok(), Some(1), "{frame}");
    }
}

#[test]
fn nearly_equal_readings_at_the_limit_replay_between_samples() {
    let cases = [
        ("0 0 35 0 0 0", "0 0 34.99999999999999 0 0 0", 2_000),
        ("0 0 0 0 0 160", "0 0 0 0 0 159.99999999999997", 1_000),
    ];
    for (limit, below, frame_ns) in cases {
        for (from, to) in [(limit, below), (below, limit)] {
            let first = format!("0 {from}");
            let last = format!("5000000 {to}");
            let frame = format!("{frame_ns} 1 1 0");
            let imu = [&first, &last].map(|line| vio_cli::parse_imu(line).unwrap());
            let record = vio_cli::parse_frame(&frame).unwrap();
            let poses = vio_cli::replay(&imu, &[record.as_frame().unwrap()]);
            assert_eq!(poses.map(|poses| poses.len()).ok(), Some(1), "{first}");
            let trace = format!("imu {first}\nframe {frame}\nimu {last}");
            let streamed = vio_cli::replay_stream(trace.as_bytes(), 8);
            assert_eq!(streamed.map(|s| s.poses.len()).ok(), Some(1), "{first}");
        }
    }
}

const MARKED_VALID: &str =
    "imu 0 0 0 0 0 0 9.81\nframe 0 1 1 0\nimu 1000000 0 0 0 0 0 9.81\nframe 1000000 1 1 1";

#[test]
fn replay_accepts_one_leading_byte_order_mark() {
    let marked = run(&format!("\u{feff}{MARKED_VALID}"));
    assert!(marked.status.success(), "{:?}", marked.stderr);
    assert_eq!(marked.stdout, run(MARKED_VALID).stdout);
}

#[test]
fn replay_stream_accepts_one_leading_byte_order_mark() {
    let marked = format!("\u{feff}{MARKED_VALID}");
    let marked = vio_cli::replay_stream(marked.as_bytes(), 8).map_err(|e| e.to_string());
    let plain = vio_cli::replay_stream(MARKED_VALID.as_bytes(), 8).map_err(|e| e.to_string());
    assert!(plain.is_ok(), "{plain:?}");
    assert_eq!(marked, plain);
}

#[test]
fn other_byte_order_marks_are_unknown_records() {
    let cases = [
        (format!("\u{feff}\u{feff}{MARKED_VALID}"), 1),
        (MARKED_VALID.replacen("frame", "\u{feff}frame", 1), 2),
    ];
    for (input, line) in cases {
        let expected = format!("input line {line}: UnknownRecord");
        let output = run(&input);
        assert!(!output.status.success(), "{input}");
        assert!(output.stdout.is_empty(), "{input}");
        assert_eq!(String::from_utf8_lossy(&output.stderr).trim_end(), expected);
        let streamed = vio_cli::replay_stream(input.as_bytes(), 8).map_err(|e| e.to_string());
        assert_eq!(streamed.map(|s| s.peak_resident), Err(expected));
    }
}
