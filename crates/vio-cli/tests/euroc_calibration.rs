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

fn assert_rejected(tag: &str, cam0: &str) {
    let root = fixture(tag, cam0);
    match load_euroc(&root) {
        Err(EurocError::InvalidCalibration { path, .. }) => {
            assert_eq!(path, root.join("mav0/cam0/sensor.yaml"));
        }
        other => panic!("{tag}: {other:?}"),
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn reads_each_value_from_its_own_key() {
    let commented = format!("# intrinsics: [1, 1, 1, 1]\n{CAM}");
    let other = format!("other:\n  data: [9]\n{CAM}");
    for (tag, cam0) in [("comment", commented), ("other", other)] {
        let root = fixture(tag, &cam0);
        let camera = load_euroc(&root).unwrap().cam0;
        assert_eq!(camera.intrinsics, [100.0, 110.0, 2.0, 1.5]);
        assert_eq!(camera.t_bs[0], [1.0, 0.0, 0.0, 0.1]);
        let _ = fs::remove_dir_all(root);
    }
}

#[test]
fn rejects_a_repeated_key_and_a_non_rigid_transform() {
    let twice = format!("{CAM}intrinsics: [1, 1, 1, 1]\n");
    assert_rejected("twice", &twice);
    let reflection = CAM.replace("data: [1,", "data: [-1,");
    assert_rejected("reflection", &reflection);
    let start = CAM.find("data:").unwrap();
    let zeros = format!("{}data: [{}9, 9, 9, 9]\n", &CAM[..start], "0, ".repeat(12));
    assert_rejected("zeros", &zeros);
    let last_row = CAM.replace("0, 0, 0, 1]", "0, 0, 0, 9]");
    assert_ne!(last_row, CAM);
    assert_rejected("last-row", &last_row);
}

#[test]
fn accepts_a_rotation_within_the_gram_tolerance() {
    // Gram error 8e-6 is inside 1e-5, while det - 1 = 1.2e-5 is not.
    let scaled = CAM.replace(
        "data: [1, 0, 0, 0.1, 0, 1, 0, 0.2, 0, 0, 1,",
        "data: [1.000004, 0, 0, 0.1, 0, 1.000004, 0, 0.2, 0, 0, 1.000004,",
    );
    assert_ne!(scaled, CAM);
    let root = fixture("scaled", &scaled);
    let camera = load_euroc(&root).unwrap().cam0;
    assert_eq!(camera.t_bs[0], [1.000004, 0.0, 0.0, 0.1]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_a_rotation_past_the_gram_tolerance() {
    // Gram error 2e-5 is just outside 1e-5.
    let scaled = CAM.replace(
        "data: [1, 0, 0, 0.1, 0, 1, 0, 0.2, 0, 0, 1,",
        "data: [1.00001, 0, 0, 0.1, 0, 1.00001, 0, 0.2, 0, 0, 1.00001,",
    );
    assert_ne!(scaled, CAM);
    assert_rejected("past-tolerance", &scaled);
}

#[test]
fn rejects_a_list_that_belongs_to_a_nested_key() {
    let nested = CAM.replace("intrinsics: [", "intrinsics:\n  bad: [");
    assert_ne!(nested, CAM);
    assert_rejected("nested", &nested);
}

#[test]
fn accepts_a_byte_order_mark_before_the_first_key() {
    let root = fixture("bom", &format!("\u{feff}{CAM}"));
    let camera = load_euroc(&root).unwrap().cam0;
    assert_eq!(camera.intrinsics, [100.0, 110.0, 2.0, 1.5]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn accepts_a_byte_order_mark_before_a_data_header() {
    let root = fixture("bom-csv", CAM);
    for file in ["imu0/data.csv", "cam0/data.csv"] {
        write(&root.join("mav0").join(file), "\u{feff}#t\n");
    }
    load_euroc(&root).unwrap();
    let _ = fs::remove_dir_all(root);
}

#[test]
fn loads_a_list_on_the_next_line_and_over_several_lines() {
    let split = "intrinsics:\n  [100.0, 110.0,\n   2.0, 1.5]";
    let cam0 = CAM.replace("intrinsics: [100.0, 110.0, 2.0, 1.5]", split);
    assert_ne!(cam0, CAM);
    let root = fixture("split", &cam0);
    let camera = load_euroc(&root).unwrap().cam0;
    assert_eq!(camera.intrinsics, [100.0, 110.0, 2.0, 1.5]);
    let _ = fs::remove_dir_all(root);
}
