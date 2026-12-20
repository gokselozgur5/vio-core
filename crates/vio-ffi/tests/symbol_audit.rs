#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Reviewed public C entry points from the current header.
const ALLOWLIST: [&str; 6] = [
    "vio_estimator_create",
    "vio_estimator_destroy",
    "vio_estimator_initialize",
    "vio_estimator_reset",
    "vio_gray_image_read",
    "vio_imu_read",
];

fn allowlist() -> BTreeSet<String> {
    ALLOWLIST.iter().copied().map(str::to_owned).collect()
}

fn audit(exported: &BTreeSet<String>) -> Result<(), String> {
    let expected = allowlist();
    if let Some(name) = exported.difference(&expected).next() {
        return Err(format!("unexpected export: {name}"));
    }
    if let Some(name) = expected.difference(exported).next() {
        return Err(format!("missing export: {name}"));
    }
    Ok(())
}

fn exported_names(library: &Path) -> BTreeSet<String> {
    let mut command = Command::new("nm");
    if cfg!(target_os = "macos") {
        command.args(["-gU"]);
    } else {
        command.args(["-D", "--defined-only"]);
    }
    let output = command.arg(library).output().expect("run nm");
    assert!(
        output.status.success(),
        "nm failed for {}: {}",
        library.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("nm output is utf-8")
        .lines()
        .filter_map(parse_global_name)
        .collect()
}

fn library_name() -> String {
    format!("libvio_ffi{}", env::consts::DLL_SUFFIX)
}

fn target_dir() -> PathBuf {
    env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target"))
}

fn release_library() -> PathBuf {
    let target = env::temp_dir().join(format!("vio-ffi-symbols-{}-release", std::process::id()));
    let _ = fs::remove_dir_all(&target);
    fs::create_dir(&target).expect("create release target");
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let status = Command::new(cargo)
        .current_dir(workspace)
        .env("CARGO_TARGET_DIR", &target)
        .env("CARGO_BUILD_JOBS", "1")
        .args(["build", "--locked", "-p", "vio-ffi", "--release"])
        .status()
        .expect("build release library");
    assert!(status.success(), "release build failed");
    target.join("release").join(library_name())
}

fn parse_global_name(line: &str) -> Option<String> {
    let columns: Vec<&str> = line.split_whitespace().collect();
    if columns.len() < 2 {
        return None;
    }
    let kind = columns[columns.len() - 2];
    if kind.len() != 1 || !kind.chars().all(|ch| ch.is_ascii_uppercase()) {
        return None;
    }
    let name = columns[columns.len() - 1];
    Some(name.strip_prefix('_').unwrap_or(name).to_owned())
}

#[test]
fn passing_fixture_matches_reviewed_allowlist() {
    audit(&allowlist()).expect("reviewed allowlist is a passing fixture");
}

#[test]
fn rejects_accidental_internal_export() {
    let mut exported = allowlist();
    exported.insert("vio_internal_guard".to_owned());
    let error = audit(&exported).expect_err("internal export must fail");
    assert_eq!(error, "unexpected export: vio_internal_guard");
}

#[test]
fn rejects_missing_entry_after_dead_code_elimination() {
    let mut exported = allowlist();
    exported.remove("vio_estimator_reset");
    let error = audit(&exported).expect_err("missing entry must fail");
    assert_eq!(error, "missing export: vio_estimator_reset");
}

#[test]
fn parses_macho_and_elf_export_lines() {
    assert_eq!(
        parse_global_name("000000000000474c T _vio_estimator_create").as_deref(),
        Some("vio_estimator_create")
    );
    assert_eq!(
        parse_global_name("000000000000aa58 T vio_estimator_create").as_deref(),
        Some("vio_estimator_create")
    );
    assert_eq!(
        parse_global_name("000000000002a204 t _rust_eh_personality"),
        None
    );
}

#[test]
fn debug_artifact_matches_reviewed_allowlist() {
    let library = target_dir().join("debug").join(library_name());
    assert!(
        library.is_file(),
        "missing debug library: {}",
        library.display()
    );
    audit(&exported_names(&library)).expect("debug exports must match the allowlist");
}

#[test]
fn optimized_artifact_matches_reviewed_allowlist() {
    let library = release_library();
    assert!(
        library.is_file(),
        "missing release library: {}",
        library.display()
    );
    audit(&exported_names(&library)).expect("optimized exports must match the allowlist");
    let _ = fs::remove_dir_all(library.parent().unwrap().parent().unwrap());
}
