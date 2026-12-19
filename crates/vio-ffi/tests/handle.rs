#![forbid(unsafe_code)]

use std::{env, fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn c11_estimator_lifecycle() {
    let directory = env::temp_dir().join(format!("vio-ffi-c11-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let scratch = Scratch(directory);
    let source = scratch.0.join("caller.c");
    let executable = scratch.0.join("caller");
    fs::write(&source, CALLER).unwrap();

    let test_binary = env::current_exe().unwrap();
    let deps = test_binary.parent().unwrap();
    let built = Command::new("cc")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
        .args(["-std=c11", "-I", "."])
        .arg(source)
        .args(["-L", deps.to_str().unwrap()])
        .arg("-lvio_ffi")
        .args(["-Xlinker", "-rpath", "-Xlinker"])
        .arg(deps)
        .arg("-o")
        .arg(&executable)
        .status()
        .unwrap();
    assert!(built.success());
    assert!(Command::new(executable).status().unwrap().success());
}

const CALLER: &str = r#"
#include "vio.h"
int main(void) {
    VioEstimator *handle;
    const VioInitOptions options = {.rotation = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    if (vio_estimator_create(&handle) != VIO_OK) return 1;
    if (vio_estimator_initialize(handle, &options) != VIO_OK) return 2;
    if (vio_estimator_reset(handle) != VIO_OK) return 3;
    return vio_estimator_destroy(handle) == VIO_OK ? 0 : 4;
}
"#;
