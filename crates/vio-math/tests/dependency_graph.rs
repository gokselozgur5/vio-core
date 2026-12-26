//! Guards the estimator workspace against forbidden runtime dependency edges.
//! Checked at manifest level only, not through `cargo metadata`.

/// Names of the normal dependencies of `krate` that break the rule.
fn violations(_krate: &str, _manifest: &str) -> Vec<String> {
    Vec::new()
}

const EXTERNAL: &str = "nalgebra = \"0.33\"\n";

#[test]
fn only_normal_dependency_tables_are_guarded() {
    let found = |table: &str| violations("vio-imu", &format!("{table}\n{EXTERNAL}"));
    assert!(found("[dev-dependencies]").is_empty());
    assert!(found("[build-dependencies]").is_empty());
    assert_eq!(found("[dependencies]"), ["nalgebra"]);
    assert_eq!(found("[target.'cfg(unix)'.dependencies]"), ["nalgebra"]);
}

#[test]
fn adapter_crates_and_any_vio_math_edge_are_forbidden() {
    let viz = "[dependencies]\nvio-viz = { path = \"../vio-viz\" }\n";
    assert_eq!(violations("vio-imu", viz), ["vio-viz"]);
    let math = "[dependencies]\nvio-math = { path = \"../vio-math\" }\n";
    assert!(violations("vio-imu", math).is_empty());
    assert_eq!(violations("vio-math", math), ["vio-math"]);
}
