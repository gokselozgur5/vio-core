#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

use std::collections::BTreeSet;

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
