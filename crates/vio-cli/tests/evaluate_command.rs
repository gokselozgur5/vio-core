#![forbid(unsafe_code)]
use std::{fs, path::PathBuf, process::Command, process::Output};

const HEADER: &str = "timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";

/// A fixture file that is removed when the test drops it, also on panic.
struct TempTrack(PathBuf);

impl Drop for TempTrack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn track(name: &str, scale: f64) -> TempTrack {
    let path = std::env::temp_dir().join(format!("vio-692-{}-{name}.csv", std::process::id()));
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]];
    let mut text = format!("{HEADER}\n");
    for (time, point) in points.iter().enumerate() {
        let [x, y, z] = point.map(|value: f64| value * scale);
        text += &format!("{time},{x},{y},{z},1,0,0,0,1,0,0,0,1\n");
    }
    let file = TempTrack(path);
    fs::write(&file.0, text).unwrap();
    file
}

fn evaluate(estimate: &PathBuf, reference: &PathBuf, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vio-cli"))
        .arg("evaluate")
        .args([estimate, reference])
        .args(["sim3", "1"])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn the_first_file_is_the_estimate() {
    let (est, reference) = (track("est", 1.), track("ref", 2.));
    let output = evaluate(&est.0, &reference.0, &[]);
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines().map(|line| line.split(','));
    let (names, values) = (lines.next().unwrap(), lines.next().unwrap());
    let row: std::collections::HashMap<_, _> = names.zip(values).collect();
    let number = |name: &str| row[name].parse::<f64>().unwrap();
    assert_eq!(row["matched"], "4");
    assert!((number("scale") - 2.).abs() < 1e-9);
    assert!(number("ate_rmse_m") < 1e-9);
    assert!(number("rpe_translation_rmse_m") < 1e-9);
}

#[test]
fn json_is_written_on_request() {
    let (est, reference) = (track("json-est", 1.), track("json-ref", 2.));
    let output = evaluate(&est.0, &reference.0, &["--json"]);
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.trim_start().starts_with('['), "{text}");
}

#[test]
fn a_missing_file_fails_and_is_named() {
    let est = track("lonely", 1.);
    let missing = est.0.with_extension("absent");
    let output = evaluate(&est.0, &missing, &[]);
    assert!(!output.status.success());
    let text = String::from_utf8(output.stderr).unwrap();
    assert!(text.contains(missing.to_str().unwrap()), "{text}");
}

#[test]
fn a_fixture_is_removed_when_a_test_panics() {
    let mut path = PathBuf::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let file = track("panic", 1.);
        path.clone_from(&file.0);
        panic!("an assertion failed");
    }));
    assert!(result.is_err());
    assert!(!path.as_os_str().is_empty(), "no fixture was created");
    assert!(!path.exists(), "{} was left behind", path.display());
}

#[test]
fn the_usage_text_keeps_the_record_formats_with_replay() {
    let output = Command::new(env!("CARGO_BIN_EXE_vio-cli"))
        .output()
        .unwrap();
    let text = String::from_utf8(output.stderr).unwrap();
    let position = |needle: &str| text.find(needle).unwrap_or_else(|| panic!("{text}"));
    assert!(position("imu ") < position("vio-cli evaluate"), "{text}");
    assert!(
        text.contains("ESTIMATE and REFERENCE are CSV files as written by replay"),
        "{text}"
    );
}
