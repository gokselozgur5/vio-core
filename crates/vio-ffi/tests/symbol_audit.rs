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
