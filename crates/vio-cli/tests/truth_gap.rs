#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use vio_cli::{load_tum_vi, TimedPose};

const CAMCHAIN: &str = "cam0:
  T_cam_imu:
  - [1.0, 0.0, 0.0, 0.0]
  - [0.0, 1.0, 0.0, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.01, 0.002, -0.003, 0.0004]
  distortion_model: equidistant
  intrinsics: [190.0, 191.0, 254.0, 256.0]
  resolution: [512, 512]
";

fn write(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

// Loads one image at 10 ms between truth rows at 0 ns and `end_ns`.
fn truth_at_image(tag: &str, end_ns: i64) -> Option<TimedPose> {
    let root = std::env::temp_dir().join(format!("vio-gap-{}-{tag}", std::process::id()));
    let mav0 = root.join("mav0");
    write(&mav0.join("cam0/data.csv"), "10000000,a.png\n");
    write(&mav0.join("cam0/data/a.png"), "a");
    let imu = "0,0,0,0,0,0,9.81\n30000000,0,0,0,0,0,9.81\n";
    write(&mav0.join("imu0/data.csv"), imu);
    let truth = format!("0,0,0,0,1,0,0,0\n{end_ns},1,0,0,1,0,0,0\n");
    write(&mav0.join("mocap0/data.csv"), &truth);
    write(&root.join("dso/camchain.yaml"), CAMCHAIN);
    let sequence = load_tum_vi(&root).unwrap();
    let _ = fs::remove_dir_all(root);
    sequence.images[0].truth
}

#[test]
fn interpolates_across_a_spacing_of_exactly_20_ms() {
    let truth = truth_at_image("at-limit", 20_000_000).expect("20 ms is not a gap");
    assert!((truth.pose.trans.into_rows()[0][0] - 0.5).abs() < 1e-12);
}

#[test]
fn treats_a_spacing_one_nanosecond_over_20_ms_as_a_gap() {
    assert!(truth_at_image("over-limit", 20_000_001).is_none());
}
