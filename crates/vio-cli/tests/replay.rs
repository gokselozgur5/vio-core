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
