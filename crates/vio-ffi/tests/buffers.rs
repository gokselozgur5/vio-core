#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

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

    let test_binary = env::current_exe().unwrap();
    let library_dir = test_binary.parent().unwrap();
    let library = library_dir.join(format!("libvio_ffi{}", env::consts::DLL_SUFFIX));
    let status = Command::new("cc")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))
        .args(["-std=c11", "-I", "."])
        .arg(source)
        .arg(library)
        .args(["-Xlinker", "-rpath", "-Xlinker"])
        .arg(library_dir)
        .arg("-o")
        .arg(&executable)
        .status()
        .unwrap();
    assert!(status.success());
    assert!(Command::new(executable).status().unwrap().success());
}

const CALLER: &str = r#"
int main(void) {
    const uint8_t pixels[] = {10, 20, 0, 30, 40};
    const VioGrayImageView view = {pixels, sizeof pixels, 2, 2, 3};
    uint8_t pixel = 0;
    return vio_gray_image_read(&view, 1, 1, &pixel) == VIO_OK && pixel == 40 ? 0 : 1;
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
    double timestamp_seconds, gyro_rad_per_sec[3], accel_m_per_sec2[3];
} VioImuSample;

typedef struct {
    const VioImuSample *data;
    size_t len_bytes, count, sample_stride_bytes;
} VioImuView;

int32_t vio_gray_image_read(const VioGrayImageView *, size_t, size_t, uint8_t *);
int32_t vio_imu_read(const VioImuView *, size_t, VioImuSample *);
"#;
