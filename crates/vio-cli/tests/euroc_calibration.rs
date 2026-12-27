#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use vio_cli::{load_euroc, EurocError};

const CAM: &str = "camera_model: pinhole\ndistortion_model: radial-tangential\nresolution: [4, 3]\nintrinsics: [100.0, 110.0, 2.0, 1.5]\ndistortion_coefficients: [0.01, 0.02, 0.0, 0.0]\nT_BS:\n  data: [1, 0, 0, 0.1, 0, 1, 0, 0.2, 0, 0, 1, 0.3, 0, 0, 0, 1]\n";

fn write(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn fixture(tag: &str, cam0: &str) -> PathBuf {
    let name = format!("vio-euroc-calibration-{}-{tag}", std::process::id());
    let root = std::env::temp_dir().join(name);
    let mav0 = root.join("mav0");
    write(&mav0.join("cam0/sensor.yaml"), cam0);
    write(&mav0.join("cam1/sensor.yaml"), CAM);
    let imu = "T_BS:\n  data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n";
    write(&mav0.join("imu0/sensor.yaml"), imu);
    for file in ["imu0/data.csv", "cam0/data.csv", "cam1/data.csv"] {
        write(&mav0.join(file), "#t\n");
    }
    root
}

#[test]
fn loads_the_unchanged_fixture() {
    let root = fixture("unchanged", CAM);
    let camera = load_euroc(&root).unwrap().cam0;
    assert_eq!(camera.resolution, [4, 3]);
    assert_eq!(camera.intrinsics, [100.0, 110.0, 2.0, 1.5]);
    assert_eq!(camera.distortion, [0.01, 0.02, 0.0, 0.0]);
    assert_eq!(camera.t_bs[2], [0.0, 0.0, 1.0, 0.3]);
    let _ = fs::remove_dir_all(root);
}
