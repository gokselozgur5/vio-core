#![forbid(unsafe_code)]
use std::{fs, path::Path, path::PathBuf, process::Command, process::Output};

const HEADER: &str = "sequence,matched,discarded,skipped,alignment,scale,translation_unit,rotation_unit,ate_rmse_m,rpe_translation_rmse_m,rpe_rotation_rmse_rad,rpe_interval_ns";

/// A fixture file that is removed when the test drops it, also on panic.
struct TempReport(PathBuf);

impl Drop for TempReport {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn report(name: &str, sequence: &str, ate: f64) -> TempReport {
    let path = std::env::temp_dir().join(format!("vio-692c-{}-{name}.csv", std::process::id()));
    let file = TempReport(path);
    let row = format!("{sequence},4,0,0,se3,1,m,rad,{ate},0.5,0.5,1");
    fs::write(&file.0, format!("{HEADER}\n{row}\n")).unwrap();
    file
}

fn compare(baseline: &Path, candidate: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vio-cli"))
        .arg("compare")
        .args([baseline, candidate])
        .output()
        .unwrap()
}

fn printed(baseline: &Path, candidate: &Path) -> String {
    let output = compare(baseline, candidate);
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn a_change_is_candidate_minus_baseline() {
    let (old, new) = (report("old", "s", 0.5), report("new", "s", 0.75));
    let line = |ate: &str| {
        format!("\"s\" ate_rmse_m={ate} rpe_translation_rmse_m=0 rpe_rotation_rmse_rad=0\n")
    };
    assert_eq!(printed(&old.0, &new.0), line("0.25"));
    assert_eq!(printed(&new.0, &old.0), line("-0.25"));
}
