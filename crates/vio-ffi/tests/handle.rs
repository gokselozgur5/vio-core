#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

mod support;

use std::{env, fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn c11_estimator_lifecycle() {
    run_caller("lifecycle", LIFECYCLE);
}

#[test]
fn c11_rejects_invalid_initialization() {
    run_caller("invalid", INVALID);
}

fn run_caller(case: &str, caller: &str) {
    let directory = env::temp_dir().join(format!("vio-ffi-c11-{}-{case}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let scratch = Scratch(directory);
    let source = scratch.0.join("caller.c");
    let executable = scratch.0.join("caller");
    fs::write(&source, caller).unwrap();

    let library = built_library();
    let library_dir = library.parent().unwrap();
    let built = Command::new("cc")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
        .args(["-std=c11", "-I", "."])
        .arg(source)
        .arg(&library)
        .args(["-Xlinker", "-rpath", "-Xlinker"])
        .arg(library_dir)
        .arg("-o")
        .arg(&executable)
        .status()
        .unwrap();
    assert!(built.success());
    assert!(Command::new(executable).status().unwrap().success());
}

fn built_library() -> PathBuf {
    let executable = env::current_exe().unwrap();
    let output = executable.parent().unwrap();
    let name = format!("libvio_ffi{}", env::consts::DLL_SUFFIX);
    let is_library =
        |path: &PathBuf| fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_file());

    if output.ends_with("deps") {
        let library = output.join(name);
        assert!(is_library(&library), "missing built library: {library:?}");
        return library;
    }

    let package = output.parent().and_then(std::path::Path::parent).unwrap();
    assert!(
        output.ends_with("out") && package.ends_with("build/vio-ffi"),
        "unexpected Cargo test output directory: {output:?}"
    );

    let mut libraries = Vec::new();
    for entry in fs::read_dir(package).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            let sibling_output = entry.path().join("out");
            let library = sibling_output.join(&name);
            if fs::symlink_metadata(sibling_output).is_ok_and(|metadata| metadata.is_dir())
                && is_library(&library)
                && support::has_panic_hook(&library) == cfg!(feature = "panic-injection")
            {
                libraries.push(library);
            }
        }
    }
    assert_eq!(
        libraries.len(),
        1,
        "expected one built library in {package:?}: {libraries:?}"
    );
    libraries.pop().unwrap()
}

const LIFECYCLE: &str = r#"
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

const INVALID: &str = r#"
#include "vio.h"
#include <math.h>
#include <stddef.h>

_Static_assert(sizeof(VioStatus) == 4, "status width");
_Static_assert(sizeof(VioInitOptions) == 21 * sizeof(double), "options size");
_Static_assert(_Alignof(VioInitOptions) == _Alignof(double), "options alignment");
_Static_assert(offsetof(VioInitOptions, rotation) == 0, "rotation offset");
_Static_assert(offsetof(VioInitOptions, position) == 9 * sizeof(double), "position offset");
_Static_assert(offsetof(VioInitOptions, velocity) == 12 * sizeof(double), "velocity offset");
_Static_assert(offsetof(VioInitOptions, gyro_bias) == 15 * sizeof(double), "gyro bias offset");
_Static_assert(offsetof(VioInitOptions, accel_bias) == 18 * sizeof(double), "accel bias offset");

int main(void) {
    VioEstimator *handle;
    VioInitOptions options = {.rotation = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    if (vio_estimator_create(&handle) != VIO_OK) return 1;
    if (vio_estimator_initialize(handle, NULL) != VIO_NULL_POINTER) return 2;
    options.gyro_bias[0] = NAN;
    if (vio_estimator_initialize(handle, &options) != VIO_NON_FINITE_INPUT) return 3;
    options.gyro_bias[0] = 0;
    options.rotation[0][0] = -1;
    if (vio_estimator_initialize(handle, &options) != VIO_INVALID_PARAMETER) return 4;
    return vio_estimator_destroy(handle) == VIO_OK ? 0 : 5;
}
"#;
