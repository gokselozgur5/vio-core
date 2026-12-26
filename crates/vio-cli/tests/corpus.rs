#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use vio_cli::parse_imu;

/// Feeds each fixture named by the manifest to `parse_imu`, stopping at the first failure.
/// Lines read `name ExpectedError` and names must be in strictly ascending order.
fn replay(manifest: &str, load: impl Fn(&str) -> String) -> Result<(), String> {
    let mut previous = "";
    for line in manifest.lines() {
        let line = line.trim();
        let (name, expected) = line
            .split_once(' ')
            .ok_or_else(|| format!("{line}: no expectation"))?;
        if name <= previous {
            return Err(format!("{name}: out of manifest order"));
        }
        previous = name;
        match parse_imu(&load(name)) {
            Ok(_) => return Err(format!("{name}: unexpected success, expected {expected}")),
            Err(error) if format!("{error:?}") != expected => {
                return Err(format!("{name}: got {error:?}, expected {expected}"));
            }
            Err(_) => {}
        }
    }
    Ok(())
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

fn parsable_or_short(name: &str) -> String {
    match name {
        "a_parses.txt" | "b_parses.txt" => "0 0 0 0 0 0 9.81".to_string(),
        _ => "0 0 0 0 0 9.81".to_string(),
    }
}

#[test]
fn failing_controls_report_the_first_bad_fixture() {
    for (manifest, report) in [
        ("c_short.txt", "c_short.txt: no expectation"),
        (
            "a_parses.txt MissingField",
            "a_parses.txt: unexpected success, expected MissingField",
        ),
        (
            "a_parses.txt MissingField\nb_parses.txt MissingField",
            "a_parses.txt: unexpected success, expected MissingField",
        ),
        (
            "c_short.txt ExtraField",
            "c_short.txt: got MissingField, expected ExtraField",
        ),
        (
            "d_short.txt MissingField\nc_short.txt MissingField",
            "c_short.txt: out of manifest order",
        ),
    ] {
        let result = replay(manifest, parsable_or_short);
        assert_eq!(result, Err(report.to_string()), "{manifest}");
    }
}
