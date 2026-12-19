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
