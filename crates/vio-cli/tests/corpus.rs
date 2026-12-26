#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

/// Feeds each fixture named by the manifest to `parse_imu`, stopping at the first failure.
fn replay(_manifest: &str, _load: impl Fn(&str) -> String) -> Result<(), String> {
    Err("replay is not implemented".to_string())
}

fn corpus() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus")
}

fn committed(name: &str) -> String {
    fs::read_to_string(corpus().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn committed_cases_are_rejected_as_the_manifest_expects() {
    assert_eq!(replay(&committed("manifest.txt"), committed), Ok(()));
}

#[test]
fn every_committed_fixture_is_in_the_manifest() {
    let manifest = committed("manifest.txt");
    let listed: Vec<&str> = manifest
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    let mut files: Vec<String> = fs::read_dir(corpus())
        .expect("corpus directory")
        .map(|entry| entry.expect("corpus entry").file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| name != "manifest.txt")
        .collect();
    files.sort();
    assert_eq!(listed, files);
}
