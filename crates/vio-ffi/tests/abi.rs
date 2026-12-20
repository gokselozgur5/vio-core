#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

use std::{env, fs, mem::size_of, path::PathBuf, process::Command};
use vio_ffi::VioStatus;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn c_layout_matches_rust_definitions() {
    compare_layout(&compile_and_run("layout", LAYOUT_PROBE));
}

fn compile_and_run(case: &str, source: &str) -> String {
    let directory = env::temp_dir().join(format!("vio-ffi-abi-{}-{case}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let scratch = Scratch(directory);
    let source_path = scratch.0.join("caller.c");
    let executable = scratch.0.join("caller");
    fs::write(&source_path, source).unwrap();
    let library = built_library();
    let library_dir = library.parent().unwrap();
    let built = Command::new("cc")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
        .args(["-std=c11", "-I", "."])
        .arg(&source_path)
        .arg(&library)
        .args(["-Xlinker", "-rpath", "-Xlinker"])
        .arg(library_dir)
        .arg("-o")
        .arg(&executable)
        .status()
        .unwrap();
    assert!(built.success());
    let output = Command::new(&executable).output().unwrap();
    assert!(
        output.status.success(),
        "first failing input: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn built_library() -> PathBuf {
    let executable = env::current_exe().unwrap();
    let output = executable.parent().unwrap();
    let name = format!("libvio_ffi{}", env::consts::DLL_SUFFIX);
    let is_file = |path: &PathBuf| fs::symlink_metadata(path).is_ok_and(|m| m.is_file());
    if output.ends_with("deps") {
        let library = output.join(name);
        assert!(is_file(&library), "missing built library: {library:?}");
        return library;
    }
    let package = output.parent().and_then(std::path::Path::parent).unwrap();
    assert!(output.ends_with("out") && package.ends_with("build/vio-ffi"));
    let libraries: Vec<_> = fs::read_dir(package)
        .unwrap()
        .map(|entry| entry.unwrap().path().join("out").join(&name))
        .filter(is_file)
        .collect();
    assert_eq!(libraries.len(), 1, "expected one built library: {libraries:?}");
    libraries.into_iter().next().unwrap()
}

fn compare_layout(stdout: &str) {
    let expected = format!("VioStatus.size {}\n", size_of::<VioStatus>());
    assert_eq!(stdout, expected, "first failing layout input: VioStatus.size");
}

const LAYOUT_PROBE: &str = r#"
#include "vio.h"
#include <stdio.h>
int main(void) {
    printf("VioStatus.size %zu\n", sizeof(VioStatus));
    return 0;
}
"#;
