#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

mod support;

use std::{
    env, fs,
    mem::{align_of, offset_of, size_of},
    path::PathBuf,
    process::Command,
};
use vio_ffi::{VioGrayImageView, VioImuSample, VioImuView, VioInitOptions, VioStatus};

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

#[test]
fn c_lifecycle_and_boundary_errors() {
    compile_and_run("lifecycle", LIFECYCLE);
}

#[test]
fn c_host_checks_version_without_an_estimator() {
    compile_and_run(
        "version",
        r#"
#include "vio.h"

int main(void) {
    uint32_t revision = vio_abi_version();
    if (revision != 1 || revision != VIO_ABI_VERSION) return 1;
    if (vio_abi_check_version(revision) != VIO_OK) return 2;
    VioStatus mismatch = vio_abi_check_version(UINT32_MAX);
    if (mismatch != VIO_INVALID_PARAMETER || mismatch != 4) return 3;
    return 0;
}
"#,
    );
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

fn compare_layout(stdout: &str) {
    let mut lines = stdout.lines();
    for (name, rust) in layout_cases() {
        let line = lines.next().unwrap_or("");
        assert_eq!(
            line,
            format!("{name} {rust}"),
            "first failing layout input: {name}"
        );
    }
    assert!(
        lines.next().is_none(),
        "first failing layout input: extra C probe output"
    );
}

fn layout_cases() -> [(&'static str, usize); 27] {
    [
        ("VioStatus.size", size_of::<VioStatus>()),
        ("VioStatus.align", align_of::<VioStatus>()),
        ("VioInitOptions.size", size_of::<VioInitOptions>()),
        ("VioInitOptions.align", align_of::<VioInitOptions>()),
        (
            "VioInitOptions.rotation",
            offset_of!(VioInitOptions, rotation),
        ),
        (
            "VioInitOptions.position",
            offset_of!(VioInitOptions, position),
        ),
        (
            "VioInitOptions.velocity",
            offset_of!(VioInitOptions, velocity),
        ),
        (
            "VioInitOptions.gyro_bias",
            offset_of!(VioInitOptions, gyro_bias),
        ),
        (
            "VioInitOptions.accel_bias",
            offset_of!(VioInitOptions, accel_bias),
        ),
        ("VioGrayImageView.size", size_of::<VioGrayImageView>()),
        ("VioGrayImageView.align", align_of::<VioGrayImageView>()),
        ("VioGrayImageView.data", offset_of!(VioGrayImageView, data)),
        (
            "VioGrayImageView.len_bytes",
            offset_of!(VioGrayImageView, len_bytes),
        ),
        (
            "VioGrayImageView.width",
            offset_of!(VioGrayImageView, width),
        ),
        (
            "VioGrayImageView.height",
            offset_of!(VioGrayImageView, height),
        ),
        (
            "VioGrayImageView.row_stride_bytes",
            offset_of!(VioGrayImageView, row_stride_bytes),
        ),
        ("VioImuSample.size", size_of::<VioImuSample>()),
        ("VioImuSample.align", align_of::<VioImuSample>()),
        (
            "VioImuSample.timestamp_seconds",
            offset_of!(VioImuSample, timestamp_seconds),
        ),
        (
            "VioImuSample.gyro_rad_per_sec",
            offset_of!(VioImuSample, gyro_rad_per_sec),
        ),
        (
            "VioImuSample.accel_m_per_sec2",
            offset_of!(VioImuSample, accel_m_per_sec2),
        ),
        ("VioImuView.size", size_of::<VioImuView>()),
        ("VioImuView.align", align_of::<VioImuView>()),
        ("VioImuView.data", offset_of!(VioImuView, data)),
        ("VioImuView.len_bytes", offset_of!(VioImuView, len_bytes)),
        ("VioImuView.count", offset_of!(VioImuView, count)),
        (
            "VioImuView.sample_stride_bytes",
            offset_of!(VioImuView, sample_stride_bytes),
        ),
    ]
}

const LAYOUT_PROBE: &str = r#"
#include "vio.h"
#include <stdio.h>
#define ROW(name, expr) printf("%s %zu\n", name, (size_t)(expr))
int main(void) {
    ROW("VioStatus.size", sizeof(VioStatus));
    ROW("VioStatus.align", _Alignof(VioStatus));
    ROW("VioInitOptions.size", sizeof(VioInitOptions));
    ROW("VioInitOptions.align", _Alignof(VioInitOptions));
    ROW("VioInitOptions.rotation", offsetof(VioInitOptions, rotation));
    ROW("VioInitOptions.position", offsetof(VioInitOptions, position));
    ROW("VioInitOptions.velocity", offsetof(VioInitOptions, velocity));
    ROW("VioInitOptions.gyro_bias", offsetof(VioInitOptions, gyro_bias));
    ROW("VioInitOptions.accel_bias", offsetof(VioInitOptions, accel_bias));
    ROW("VioGrayImageView.size", sizeof(VioGrayImageView));
    ROW("VioGrayImageView.align", _Alignof(VioGrayImageView));
    ROW("VioGrayImageView.data", offsetof(VioGrayImageView, data));
    ROW("VioGrayImageView.len_bytes", offsetof(VioGrayImageView, len_bytes));
    ROW("VioGrayImageView.width", offsetof(VioGrayImageView, width));
    ROW("VioGrayImageView.height", offsetof(VioGrayImageView, height));
    ROW("VioGrayImageView.row_stride_bytes", offsetof(VioGrayImageView, row_stride_bytes));
    ROW("VioImuSample.size", sizeof(VioImuSample));
    ROW("VioImuSample.align", _Alignof(VioImuSample));
    ROW("VioImuSample.timestamp_seconds", offsetof(VioImuSample, timestamp_seconds));
    ROW("VioImuSample.gyro_rad_per_sec", offsetof(VioImuSample, gyro_rad_per_sec));
    ROW("VioImuSample.accel_m_per_sec2", offsetof(VioImuSample, accel_m_per_sec2));
    ROW("VioImuView.size", sizeof(VioImuView));
    ROW("VioImuView.align", _Alignof(VioImuView));
    ROW("VioImuView.data", offsetof(VioImuView, data));
    ROW("VioImuView.len_bytes", offsetof(VioImuView, len_bytes));
    ROW("VioImuView.count", offsetof(VioImuView, count));
    ROW("VioImuView.sample_stride_bytes", offsetof(VioImuView, sample_stride_bytes));
    return 0;
}
"#;

const LIFECYCLE: &str = r#"
#include "vio.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *input) {
    fprintf(stderr, "%s\n", input);
    return 1;
}

int main(void) {
    VioEstimator *handle = NULL;
    VioInitOptions options = {.rotation = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    _Alignas(16) unsigned char raw[sizeof(void *) + 1];
    memset(raw, 0xA5, sizeof raw);
    if (vio_estimator_create(NULL) != VIO_NULL_POINTER) return fail("create null");
    if (vio_estimator_create((VioEstimator **)(raw + 1)) != VIO_MISALIGNED_POINTER)
        return fail("create misaligned");
    for (size_t i = 0; i < sizeof raw; ++i)
        if (raw[i] != 0xA5) return fail("create misaligned output");
    if (vio_estimator_reset(NULL) != VIO_NULL_POINTER) return fail("reset null");
    if (vio_estimator_destroy(NULL) != VIO_NULL_POINTER) return fail("destroy null");
    if (vio_estimator_initialize(NULL, &options) != VIO_NULL_POINTER)
        return fail("initialize null handle");
    if (vio_estimator_create(&handle) != VIO_OK || handle == NULL) return fail("create");
    if (vio_estimator_reset((VioEstimator *)(raw + 1)) != VIO_MISALIGNED_POINTER)
        return fail("reset misaligned");
    if (vio_estimator_destroy((VioEstimator *)(raw + 1)) != VIO_MISALIGNED_POINTER)
        return fail("destroy misaligned");
    if (vio_estimator_initialize((VioEstimator *)(raw + 1), &options) != VIO_MISALIGNED_POINTER)
        return fail("initialize misaligned handle");
    if (vio_estimator_initialize(handle, NULL) != VIO_NULL_POINTER)
        return fail("initialize null options");
    if (vio_estimator_initialize(handle, (const VioInitOptions *)(raw + 1)) !=
        VIO_MISALIGNED_POINTER)
        return fail("initialize misaligned options");
    if (vio_estimator_reset(handle) != VIO_OK) return fail("reset empty");
    if (vio_estimator_initialize(handle, &options) != VIO_OK) return fail("initialize");
    options.gyro_bias[0] = NAN;
    if (vio_estimator_initialize(handle, &options) != VIO_NON_FINITE_INPUT)
        return fail("initialize nan");
    options.gyro_bias[0] = 0;
    options.velocity[1] = INFINITY;
    if (vio_estimator_initialize(handle, &options) != VIO_NON_FINITE_INPUT)
        return fail("initialize inf");
    options.velocity[1] = 0;
    options.rotation[0][0] = -1;
    if (vio_estimator_initialize(handle, &options) != VIO_INVALID_PARAMETER)
        return fail("initialize reflection");
    options.rotation[0][0] = 1;
    if (vio_estimator_initialize(handle, &options) != VIO_OK) return fail("initialize after error");
    if (vio_estimator_reset(handle) != VIO_OK) return fail("reset");
    if (vio_estimator_initialize(handle, &options) != VIO_OK) return fail("reinitialize");
    if (vio_estimator_destroy(handle) != VIO_OK) return fail("destroy");
    const uint8_t pixels[] = {10, 20, 0, 30, 40};
    VioGrayImageView view = {pixels, sizeof pixels, 2, 2, 3};
    uint8_t pixel = 99;
    if (vio_gray_image_read(&view, 1, 1, &pixel) != VIO_OK || pixel != 40)
        return fail("image read");
    if (vio_gray_image_read(NULL, 0, 0, &pixel) != VIO_NULL_POINTER || pixel != 40)
        return fail("image null view");
    if (vio_gray_image_read(&view, 0, 0, NULL) != VIO_NULL_POINTER) return fail("image null out");
    if (vio_gray_image_read((const VioGrayImageView *)(raw + 1), 0, 0, &pixel) !=
            VIO_MISALIGNED_POINTER ||
        pixel != 40)
        return fail("image misaligned view");
    view.data = NULL;
    if (vio_gray_image_read(&view, 0, 0, &pixel) != VIO_NULL_POINTER || pixel != 40)
        return fail("image null data");
    view.data = pixels;
    if (vio_gray_image_read(&view, 2, 0, &pixel) != VIO_INVALID_PARAMETER || pixel != 40)
        return fail("image x range");
    if (vio_gray_image_read(&view, 0, 2, &pixel) != VIO_INVALID_PARAMETER || pixel != 40)
        return fail("image y range");
    view.row_stride_bytes = 1;
    if (vio_gray_image_read(&view, 0, 0, &pixel) != VIO_INVALID_PARAMETER || pixel != 40)
        return fail("image stride");
    view.row_stride_bytes = 3;
    view.len_bytes = 4;
    if (vio_gray_image_read(&view, 0, 0, &pixel) != VIO_INVALID_PARAMETER || pixel != 40)
        return fail("image span");
    view.len_bytes = sizeof pixels;
    view.row_stride_bytes = (size_t)-1;
    if (vio_gray_image_read(&view, 0, 0, &pixel) != VIO_INVALID_PARAMETER || pixel != 40)
        return fail("image overflow");
    VioImuSample sample = {1.25, {1, 2, 3}, {4, 5, 6}};
    VioImuSample out = {9, {9, 9, 9}, {9, 9, 9}};
    VioImuView imu = {&sample, sizeof sample, 1, sizeof sample};
    if (vio_imu_read(&imu, 0, &out) != VIO_OK || out.timestamp_seconds != 1.25)
        return fail("imu read");
    if (vio_imu_read(NULL, 0, &out) != VIO_NULL_POINTER || out.timestamp_seconds != 1.25)
        return fail("imu null view");
    if (vio_imu_read(&imu, 0, NULL) != VIO_NULL_POINTER) return fail("imu null out");
    if (vio_imu_read((const VioImuView *)(raw + 1), 0, &out) != VIO_MISALIGNED_POINTER ||
        out.timestamp_seconds != 1.25)
        return fail("imu misaligned view");
    if (vio_imu_read(&imu, 0, (VioImuSample *)(raw + 1)) != VIO_MISALIGNED_POINTER)
        return fail("imu misaligned out");
    imu.data = NULL;
    if (vio_imu_read(&imu, 0, &out) != VIO_NULL_POINTER || out.timestamp_seconds != 1.25)
        return fail("imu null data");
    imu.data = (const VioImuSample *)(raw + 1);
    if (vio_imu_read(&imu, 0, &out) != VIO_MISALIGNED_POINTER || out.timestamp_seconds != 1.25)
        return fail("imu misaligned data");
    imu.data = &sample;
    if (vio_imu_read(&imu, 1, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu index");
    imu.count = 0;
    if (vio_imu_read(&imu, 0, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu empty");
    imu.count = 1;
    imu.sample_stride_bytes = sizeof sample - 1;
    if (vio_imu_read(&imu, 0, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu short stride");
    imu.sample_stride_bytes = sizeof sample + 1;
    if (vio_imu_read(&imu, 0, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu unaligned stride");
    imu.sample_stride_bytes = sizeof sample;
    imu.len_bytes = sizeof sample - 1;
    if (vio_imu_read(&imu, 0, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu span");
    imu.len_bytes = sizeof sample;
    sample.accel_m_per_sec2[2] = NAN;
    if (vio_imu_read(&imu, 0, &out) != VIO_NON_FINITE_INPUT || out.timestamp_seconds != 1.25)
        return fail("imu nan");
    sample.accel_m_per_sec2[2] = INFINITY;
    if (vio_imu_read(&imu, 0, &out) != VIO_NON_FINITE_INPUT || out.timestamp_seconds != 1.25)
        return fail("imu inf");
    sample.accel_m_per_sec2[2] = 6;
    imu.count = (size_t)-1;
    imu.len_bytes = (size_t)-1;
    imu.sample_stride_bytes = sizeof sample;
    if (vio_imu_read(&imu, 0, &out) != VIO_INVALID_PARAMETER || out.timestamp_seconds != 1.25)
        return fail("imu overflow");
    return 0;
}
"#;
