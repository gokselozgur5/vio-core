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
fn c11_sensor_views() {
    run_caller("header", "#include \"vio.h\"");
}

#[test]
fn c11_independent_sensor_layouts() {
    run_caller("independent", DECLARATIONS);
}

fn run_caller(case: &str, declarations: &str) {
    let directory = env::temp_dir().join(format!("vio-ffi-buffers-{}-{case}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let scratch = Scratch(directory);
    let source = scratch.0.join("caller.c");
    let executable = scratch.0.join("caller");
    fs::write(&source, format!("{declarations}\n{CALLER}")).unwrap();

    let library = built_library();
    let library_dir = library.parent().unwrap();
    let status = Command::new("cc")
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
    assert!(status.success());
    let status = Command::new(executable).status().unwrap();
    assert!(status.success(), "C caller failed: {status}");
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

    // With a separate Cargo build directory, the library can be in a sibling out directory.
    let package = output.parent().and_then(std::path::Path::parent).unwrap();
    assert!(output.ends_with("out") && package.ends_with("build/vio-ffi"));
    let libraries: Vec<_> = fs::read_dir(package)
        .unwrap()
        .map(|entry| entry.unwrap().path().join("out").join(&name))
        .filter(|path| {
            is_file(path) && support::has_panic_hook(path) == cfg!(feature = "panic-injection")
        })
        .collect();
    assert_eq!(
        libraries.len(),
        1,
        "expected one built library: {libraries:?}"
    );
    libraries.into_iter().next().unwrap()
}

const CALLER: &str = r#"
int main(void) {
    const uint8_t pixels[] = {10, 20, 0, 30, 40};
    VioGrayImageView view = {pixels, sizeof pixels, 2, 2, 3};
    uint8_t pixel = 0;
    if (vio_gray_image_read(&view, 1, 1, &pixel) != VIO_OK || pixel != 40) return 1;
    --view.len_bytes;
    if (vio_gray_image_read(&view, 0, 0, &pixel) != VIO_INVALID_PARAMETER || pixel != 40) return 2;

    struct Pair {
        VioImuSample first;
        VioImuSample gap;
        VioImuSample last;
    } samples = {
        .first = {1250000000, {1, 2, 3}, {4, 5, 6}},
        .last = {4500000000, {7, 8, 9}, {10, 11, 12}}
    };
    VioImuView imu = {
        (const VioImuSample *)&samples, offsetof(struct Pair, last) + sizeof samples.last,
        2, offsetof(struct Pair, last)
    };
    VioImuSample sample;
    if (vio_imu_read(&imu, 0, &sample) != VIO_OK || sample.timestamp_ns != 1250000000) return 3;
    samples.first.timestamp_ns = INT64_C(1403636580838555648);
    if (vio_imu_read(&imu, 0, &sample) != VIO_OK ||
        sample.timestamp_ns != INT64_C(1403636580838555648)) return 9;
    samples.first.timestamp_ns = INT64_C(1403636580838555649);
    if (vio_imu_read(&imu, 0, &sample) != VIO_OK ||
        sample.timestamp_ns != INT64_C(1403636580838555649)) return 10;
    if (vio_imu_read(&imu, 1, &sample) != VIO_OK || sample.timestamp_ns != 4500000000) return 4;
    for (size_t i = 0; i < 3; ++i) {
        if (sample.gyro_rad_per_sec[i] != samples.last.gyro_rad_per_sec[i]) return 5;
        if (sample.accel_m_per_sec2[i] != samples.last.accel_m_per_sec2[i]) return 6;
    }
    --imu.len_bytes;
    if (vio_imu_read(&imu, 0, &sample) != VIO_INVALID_PARAMETER) return 7;
    return sample.timestamp_ns == 4500000000 ? 0 : 8;
}
"#;

const DECLARATIONS: &str = r#"
#include <stddef.h>
#include <stdint.h>

enum { VIO_OK = 0, VIO_INVALID_PARAMETER = 4 };

typedef struct {
    const uint8_t *data;
    size_t len_bytes, width, height, row_stride_bytes;
} VioGrayImageView;

typedef struct {
    int64_t timestamp_ns;
    double gyro_rad_per_sec[3], accel_m_per_sec2[3];
} VioImuSample;

typedef struct {
    const VioImuSample *data;
    size_t len_bytes, count, sample_stride_bytes;
} VioImuView;

int32_t vio_gray_image_read(const VioGrayImageView *, size_t, size_t, uint8_t *);
int32_t vio_imu_read(const VioImuView *, size_t, VioImuSample *);
"#;
