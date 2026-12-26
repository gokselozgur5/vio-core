//! Guards the estimator workspace against forbidden runtime dependency edges.
//! Checked at manifest level only, not through `cargo metadata`.

/// Whether `krate` may have a normal dependency on `dep`.
fn allowed(krate: &str, dep: &str) -> bool {
    let adapter = dep == "vio-ffi" || dep == "vio-cli" || dep.contains("viz");
    krate != "vio-math" && dep.starts_with("vio-") && !adapter
}

/// Matches `wanted` outside TOML quotes, for `str::find` and `str::split`.
fn unquoted(wanted: char) -> impl FnMut(char) -> bool {
    let mut quote = None;
    move |c| {
        if quote == Some(c) {
            quote = None;
        } else if quote.is_none() && (c == '"' || c == '\'') {
            quote = Some(c);
        }
        quote.is_none() && c == wanted
    }
}

/// `line` without its trailing TOML comment.
fn uncommented(line: &str) -> &str {
    line[..line.find(unquoted('#')).unwrap_or(line.len())].trim()
}

/// Segments of a dotted TOML key or table header, without quotes.
fn segments(key: &str) -> Vec<String> {
    let bare = |s: &str| s.trim().trim_matches(['"', '\'']).to_string();
    key.split(unquoted('.')).map(bare).collect()
}

/// The crate a `package = "..."` rename inside `text` points at.
fn renamed(text: &str) -> Option<&str> {
    text.split("package").skip(1).find_map(|rest| {
        let rest = rest.trim_start_matches(['"', '\'']).trim_start();
        let value = rest.strip_prefix('=')?.trim_start();
        let quote = value.chars().next().filter(|c| "\"'".contains(*c))?;
        value[1..].split(quote).next()
    })
}

/// Names of the normal dependencies of `krate` that break the rule.
fn violations(krate: &str, manifest: &str) -> Vec<String> {
    let (mut table, mut found) = (Vec::new(), Vec::new());
    for line in manifest.lines().map(uncommented) {
        let mut path: Vec<String>;
        if let Some(header) = line.strip_prefix('[') {
            table = segments(header.rsplit_once(']').map_or(header, |h| h.0));
            path = table.clone();
        } else if let Some(end) = line.find(unquoted('=')) {
            path = [table.clone(), segments(&line[..end])].concat();
        } else {
            continue;
        }
        if path.len() > 2 && path[0] == "target" {
            path.drain(..2);
        } else if path[0] == "target" && !line.starts_with('[') {
            // An inline target table can hide a dependency list.
            path = vec!["dependencies".to_string()];
        }
        // A bare `[dependencies]` header names no crate.
        if path[0] != "dependencies" || (path.len() < 2 && line.starts_with('[')) {
            continue;
        }
        let name = path.get(1).map_or(INLINE_TABLE, String::as_str);
        for dep in [Some(name), renamed(line)].into_iter().flatten() {
            if !allowed(krate, dep) && !found.iter().any(|f| f == dep) {
                found.push(dep.to_string());
            }
        }
    }
    found
}

const EXTERNAL: &str = "nalgebra = \"0.33\"\n";
const INLINE_TABLE: &str = "inline dependencies table, use a [dependencies] table";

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
fn an_unlisted_workspace_crate_is_forbidden() {
    let map = "[dependencies]\nvio-map = { path = \"../vio-map\" }\n";
    assert_eq!(violations("vio-backend", map), ["vio-map"]);
}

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
        "[dependencies] # see [REQ-019]\nnalgebra = \"0.33\"\n",
        "[dependencies]\nvio-la = { package = 'nalgebra', version = '0.33' }\n",
        "[dependencies]\nvio-la = { path = \"../package/la\", package = \"nalgebra\" }\n",
        "[target]\n'cfg(target_os = \"linux\")'.dependencies.nalgebra = \"0.33\"\n",
    ] {
        assert_eq!(violations("vio-imu", manifest), ["nalgebra"], "{manifest}");
    }
}

#[test]
fn comments_are_not_dependencies() {
    for manifest in [
        "[dependencies]\n# nalgebra = \"0.33\"\n",
        "[dependencies]\nvio-math = { path = \"../vio-math\" } # package = \"nalgebra\"\n",
    ] {
        assert!(violations("vio-imu", manifest).is_empty(), "{manifest}");
    }
}

#[test]
fn inline_dependency_tables_are_rejected() {
    for manifest in [
        "dependencies = { nalgebra = \"0.33\" }\n",
        "[target.'cfg(unix)']\ndependencies = { nalgebra = \"0.33\" }\n",
        "[target]\n'cfg(unix)' = { dependencies = { nalgebra = \"0.33\" } }\n",
        "target = { 'cfg(unix)' = { dependencies = { nalgebra = \"0.33\" } } }\n",
    ] {
        let found = violations("vio-imu", manifest);
        assert_eq!(found, [INLINE_TABLE], "{manifest}");
    }
}
