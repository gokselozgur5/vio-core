#![forbid(unsafe_code)]

use std::fmt::Write;

const STEP_NS: i64 = 5_000_000;
const LEADING: i64 = 20_000;

#[test]
fn a_late_camera_replays_on_a_small_stack() {
    let mut trace = String::new();
    let mut imu = Vec::new();
    for index in 0..LEADING + 8 {
        // Varying readings make a stale window or integrator change the poses.
        let rate = (index % 7) as f64 * 0.01;
        let force = (index % 5) as f64 * 0.1;
        let line = format!("{} 0 0 {rate} {force} 0 9.81", index * STEP_NS);
        imu.push(vio_cli::parse_imu(&line).unwrap());
        writeln!(trace, "imu {line}").unwrap();
    }
    let mut records = Vec::new();
    for half_steps in [1, 2, 3, 8, 13] {
        let timestamp_ns = (LEADING - 1) * STEP_NS + half_steps * STEP_NS / 2;
        let line = format!("{timestamp_ns} 1 1 0");
        records.push(vio_cli::parse_frame(&line).unwrap());
        writeln!(trace, "frame {line}").unwrap();
    }
    let frames: Vec<_> = records.iter().map(|r| r.as_frame().unwrap()).collect();
    let expected = vio_cli::replay(&imu, &frames).unwrap();
    let limit = imu.len() + frames.len();
    let streamed = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || vio_cli::replay_stream(trace.as_bytes(), limit).map(|s| s.poses))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(streamed.unwrap(), expected);
}
