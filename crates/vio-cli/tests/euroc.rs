#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use vio_cli::load_euroc;

fn write(path: &Path, contents: impl AsRef<[u8]>) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn miniature(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("vio-euroc-{}-{tag}", std::process::id()));
    let mav0 = root.join("mav0");
    let cam = "camera_model: pinhole\ndistortion_model: radial-tangential\nresolution: [4, 3]\nintrinsics: [100.0, 110.0, 2.0, 1.5]\ndistortion_coefficients: [0.01, 0.02, 0.0, 0.0]\nT_BS:\n  data: [1, 0, 0, 0.1, 0, 1, 0, 0.2, 0, 0, 1, 0.3, 0, 0, 0, 1]\n";
    write(&mav0.join("cam0/sensor.yaml"), cam);
    write(&mav0.join("cam1/sensor.yaml"), cam);
    write(
        &mav0.join("imu0/sensor.yaml"),
        "T_BS:\n  data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n",
    );
    write(
        &mav0.join("cam0/data.csv"),
        "#t,f\n1403636579763555584,left0.png\n1403636579813555456,left1.png\n",
    );
    write(
        &mav0.join("cam1/data.csv"),
        "#t,f\n1403636579763555584,right0.png\n1403636579813555456,right1.png\n",
    );
    write(&mav0.join("cam0/data/left0.png"), b"L0");
    write(&mav0.join("cam0/data/left1.png"), b"L1");
    write(&mav0.join("cam1/data/right0.png"), b"R0");
    write(&mav0.join("cam1/data/right1.png"), b"R1");
    write(&mav0.join("imu0/data.csv"), "#t,w,a\n1403636579758555392,0.1,0.2,0.3,0.0,0.0,9.81\n1403636579763555584,0.0,0.0,0.1,0.1,0.0,9.81\n1403636579813555456,0.0,0.0,0.0,0.0,0.0,9.81\n");
    root
}

#[test]
fn imports_miniature_directory_with_paired_nanosecond_views() {
    let root = miniature("import");
    let sequence = load_euroc(&root).unwrap();
    assert_eq!(sequence.imu[0].timestamp_ns, 1_403_636_579_758_555_392);
    assert_eq!(sequence.views.len(), 2);
    assert_eq!(sequence.views[0].timestamp_ns, 1_403_636_579_763_555_584);
    assert_eq!(sequence.views[0].cam0.bytes, b"L0");
    assert_eq!(sequence.views[0].cam1.bytes, b"R0");
    assert_eq!(sequence.views[1].cam0.filename, "left1.png");
    assert_eq!(sequence.cam0.intrinsics, [100.0, 110.0, 2.0, 1.5]);
    assert_eq!(sequence.cam0.resolution, [4, 3]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn reports_missing_files_and_unordered_imu_with_source_locations() {
    let root = miniature("errors");
    let missing = root.join("mav0/cam0/data/left1.png");
    fs::remove_file(&missing).unwrap();
    let error = load_euroc(&root).unwrap_err().to_string();
    assert!(error.contains("missing file"), "{error}");
    assert!(error.contains("left1.png"), "{error}");
    write(
        &root.join("mav0/imu0/data.csv"),
        "#t,w,a\n1403636579758555392,0.1,0.2,0.3,0.0,0.0,9.81\n1403636579813555456,0.0,0.0,0.1,0.1,0.0,9.81\n1403636579763555584,0.0,0.0,0.0,0.0,0.0,9.81\n",
    );
    write(&missing, b"L1");
    let error = load_euroc(&root).unwrap_err().to_string();
    assert!(error.contains("unordered inertial sample"), "{error}");
    assert!(error.contains("imu0/data.csv:"), "{error}");
    let _ = fs::remove_dir_all(root);
}
