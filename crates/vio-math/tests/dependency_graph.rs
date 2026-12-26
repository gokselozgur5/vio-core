//! Guards the estimator workspace against forbidden runtime dependency edges.
//! Checked at manifest level only, not through `cargo metadata`.

/// Whether `krate` may have a normal dependency on `dep`.
fn allowed(krate: &str, dep: &str) -> bool {
    let adapter = dep == "vio-ffi" || dep == "vio-cli" || dep.contains("viz");
    krate != "vio-math" && dep.starts_with("vio-") && !adapter
}

/// Names of the normal dependencies of `krate` that break the rule.
fn violations(krate: &str, manifest: &str) -> Vec<String> {
    let mut table = String::new();
    let mut found = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if let Some(header) = line.strip_prefix('[') {
            table = header.trim_end_matches(']').to_string();
        } else if let Some((key, _)) = line.split_once('=') {
            let target = table.starts_with("target.") && table.ends_with(".dependencies");
            let dep = key.trim();
            if (table == "dependencies" || target) && !allowed(krate, dep) {
                found.push(dep.to_string());
            }
        }
    }
    found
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

const ESTIMATION: [&str; 6] = [
    "vio-math",
    "vio-camera",
    "vio-imu",
    "vio-frontend",
    "vio-backend",
    "vio-loop",
];

#[test]
fn estimation_manifests_have_no_forbidden_runtime_edge() {
    for krate in ESTIMATION {
        let path = format!("{}/../{krate}/Cargo.toml", env!("CARGO_MANIFEST_DIR"));
        let manifest = std::fs::read_to_string(&path).expect(krate);
        let found = violations(krate, &manifest);
        assert!(
            found.is_empty(),
            "{krate} forbidden dependencies: {found:?}"
        );
    }
}

#[test]
fn other_toml_spellings_of_an_edge_are_seen() {
    for manifest in [
        "[dependencies.nalgebra]\nversion = \"0.33\"\n",
        "[target.'cfg(unix)'.dependencies.nalgebra] # linear algebra\n",
        "[dependencies]\nnalgebra.workspace = true\n",
        "[dependencies]\nvio-la = { package = \"nalgebra\", version = \"0.33\" }\n",
        "[dependencies.vio-la]\npackage = \"nalgebra\"\n",
    ] {
        assert_eq!(violations("vio-imu", manifest), ["nalgebra"], "{manifest}");
    }
}
