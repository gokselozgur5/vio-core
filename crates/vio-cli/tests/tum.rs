#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use vio_cli::{load_tum_vi, TumViError, TumViSequence};
use vio_math::VioError;

// Layout and columns follow the published TUM VI "Euroc/DSO" export
// (https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), as read from
// dataset-room1_512_16.tar: mav0/{cam0,imu0,mocap0}/data.csv and
// dso/camchain.yaml. Ground truth quaternions are scalar first.
const CAMCHAIN: &str = "cam0:
  T_cam_imu:
  - [0.0, -1.0, 0.0, 0.1]
  - [1.0, 0.0, 0.0, 0.2]
  - [0.0, 0.0, 1.0, 0.3]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.01, 0.002, -0.003,
    0.0004]
  distortion_model: equidistant
  intrinsics: [190.0, 191.0, 254.0, 256.0]
  resolution: [512, 512]
cam1:
  camera_model: pinhole
";

fn write(path: &Path, contents: impl AsRef<[u8]>) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn ms(value: i64) -> i64 {
    value * 1_000_000
}

fn fixture(tag: &str, truth_ms: &[i64]) -> PathBuf {
    let root = std::env::temp_dir().join(format!("vio-tum-{}-{tag}", std::process::id()));
    let mav0 = root.join("mav0");
    let mut camera = String::from("#timestamp [ns],filename\n");
    for stamp in [100, 150, 200, 250, 300].map(ms) {
        camera += &format!("{stamp},{stamp}.png\n");
        write(
            &mav0.join(format!("cam0/data/{stamp}.png")),
            stamp.to_string(),
        );
    }
    write(&mav0.join("cam0/data.csv"), camera);
    let mut imu = String::from("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n");
    for stamp in [150, 200, 250, 300, 350].map(ms) {
        imu += &format!("{stamp},0.1,-0.2,0.3,-0.35,0.01,9.92\n");
    }
    write(&mav0.join("imu0/data.csv"), imu);
    let mut truth = String::from("#timestamp [ns],p_x,p_y,p_z,q_w,q_x,q_y,q_z\n");
    for &stamp in truth_ms {
        truth += &format!("{},{stamp},2.0,3.0,0.5,0.5,0.5,0.5\n", ms(stamp));
    }
    write(&mav0.join("mocap0/data.csv"), truth);
    write(&root.join("dso/camchain.yaml"), CAMCHAIN);
    root
}

#[test]
fn aligns_images_to_imu_coverage_and_keeps_truth_gaps() {
    let root = fixture("align", &[150, 200, 300]);
    let sequence = load_tum_vi(&root).unwrap();
    let stamps: Vec<_> = sequence.images.iter().map(|i| i.timestamp_ns).collect();
    assert_eq!(stamps, [150, 200, 250, 300].map(ms));
    let truth: Vec<_> = sequence
        .images
        .iter()
        .map(|i| i.truth.map(|t| t.pose.trans.into_rows()[0][0]))
        .collect();
    assert_eq!(truth, [Some(150.0), Some(200.0), None, Some(300.0)]);
    assert_eq!(sequence.images[0].bytes, b"150000000");
    assert_eq!(sequence.imu.len(), 5);
    let sample = sequence.imu[0];
    assert_eq!(sample.angular_velocity.into_rows(), [[0.1], [-0.2], [0.3]]);
    assert_eq!(sample.acceleration.into_rows(), [[-0.35], [0.01], [9.92]]);
    // Quaternion (w, x, y, z) = (0.5, 0.5, 0.5, 0.5) cycles the axes.
    let rows = sequence.images[0]
        .truth
        .unwrap()
        .pose
        .rot
        .matrix()
        .into_rows();
    assert!((rows[0][2] - 1.0).abs() < 1e-12 && (rows[1][0] - 1.0).abs() < 1e-12);
    assert_eq!(sequence.camera.intrinsics, [190.0, 191.0, 254.0, 256.0]);
    assert_eq!(sequence.camera.coefficients, [0.01, 0.002, -0.003, 0.0004]);
    assert_eq!(sequence.camera.resolution, [512, 512]);
    assert_eq!(sequence.camera.t_cam_imu[1], [1.0, 0.0, 0.0, 0.2]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn interpolates_truth_only_between_closely_spaced_measurements() {
    let root = fixture("dense", &[145, 155, 300]);
    let sequence = load_tum_vi(&root).unwrap();
    let first = sequence.images[0].truth.unwrap();
    assert!((first.pose.trans.into_rows()[0][0] - 150.0).abs() < 1e-9);
    assert!(sequence.images[1].truth.is_none());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_invalid_fisheye_calibration_with_typed_errors() {
    let root = fixture("calibration", &[150]);
    for (from, to, expected) in [
        ("190.0,", "0.0,", VioError::InvalidParameter),
        ("191.0,", "-191.0,", VioError::InvalidParameter),
        ("0.002,", "nan,", VioError::NonFiniteInput),
        ("254.0,", "inf,", VioError::NonFiniteInput),
        ("equidistant", "radtan", VioError::InvalidParameter),
    ] {
        write(&root.join("dso/camchain.yaml"), CAMCHAIN.replace(from, to));
        let result = load_tum_vi(&root);
        assert!(
            matches!(result, Err(TumViError::InvalidCalibration { error, .. }) if error == expected),
            "{from} -> {to}"
        );
    }
    let _ = fs::remove_dir_all(root);
}

const COEFFICIENTS: &str = "[0.01, 0.002, -0.003,\n    0.0004]";
const LAST_ROW: &str = "  - [0.0, 0.0, 0.0, 1.0]\n";

fn load_edited(root: &Path, from: &str, to: &str) -> Result<TumViSequence, TumViError> {
    assert!(CAMCHAIN.contains(from), "{from}");
    write(&root.join("dso/camchain.yaml"), CAMCHAIN.replace(from, to));
    load_tum_vi(root)
}

// A value that is not where its key says must not be taken from another key.
fn assert_rejected(tag: &str, edits: &[(&str, &str)]) {
    let root = fixture(tag, &[150]);
    for &(from, to) in edits {
        let result = load_edited(&root, from, to);
        assert!(
            matches!(
                result,
                Err(TumViError::InvalidCalibration { error, .. })
                    if error == VioError::InvalidParameter
            ),
            "{from} -> {to}: {result:?}"
        );
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_distortion_coefficients_that_are_not_an_inline_list() {
    let block = "\n  - 0.01\n  - .nan\n  - -0.003\n  - 0.0004";
    assert_rejected("inline", &[(COEFFICIENTS, ""), (COEFFICIENTS, block)]);
}

#[test]
fn rejects_an_extrinsic_matrix_with_three_rows() {
    assert_rejected("three-rows", &[(LAST_ROW, "")]);
}

#[test]
fn ignores_a_key_named_in_a_comment() {
    let root = fixture("comment", &[150]);
    let commented = "  # intrinsics: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    let camera = load_edited(&root, "  intrinsics:", commented)
        .unwrap()
        .camera;
    assert_eq!(camera.intrinsics, [190.0, 191.0, 254.0, 256.0]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_an_extrinsic_matrix_that_is_not_a_homogeneous_transform() {
    let scaled = "  - [0.0, 0.0, 0.0, 2.0]\n";
    let projective = "  - [0.0, 0.0, 0.1, 1.0]\n";
    assert_rejected("last-row", &[(LAST_ROW, scaled), (LAST_ROW, projective)]);
}

#[test]
fn rejects_an_extrinsic_matrix_with_a_fifth_row() {
    let fifth = "  - [0.0, 0.0, 0.0, 1.0]\n  - [9.0, 9.0, 9.0, 9.0]\n";
    let commented = "  - [0.0, 0.0, 0.0, 1.0]\n  # extra\n  - [9.0, 9.0, 9.0, 9.0]\n";
    assert_rejected("fifth-row", &[(LAST_ROW, fifth), (LAST_ROW, commented)]);
}

#[test]
fn rejects_an_extrinsic_matrix_whose_rotation_is_not_a_rotation() {
    let first = "  - [0.0, -1.0, 0.0, 0.1]\n";
    let third = "  - [0.0, 0.0, 1.0, 0.3]\n";
    let zero = "  - [0.0, 0.0, 0.0, 0.1]\n";
    let reflection = "  - [0.0, 0.0, -1.0, 0.3]\n";
    let shear = "  - [1.0, 0.0, 1.0, 0.3]\n";
    let edits = [(first, zero), (third, reflection), (third, shear)];
    assert_rejected("rotation", &edits);
}

#[test]
fn accepts_an_extrinsic_rotation_written_with_six_decimals() {
    let exact = "  - [0.0, -1.0, 0.0, 0.1]\n  - [1.0, 0.0, 0.0, 0.2]\n";
    let rounded = "  - [0.955336, -0.295520, 0.0, 0.1]\n  - [0.295520, 0.955336, 0.0, 0.2]\n";
    let root = fixture("six-decimals", &[150]);
    let camera = load_edited(&root, exact, rounded).unwrap().camera;
    assert_eq!(camera.t_cam_imu[0], [0.955336, -0.295520, 0.0, 0.1]);
    let _ = fs::remove_dir_all(root);
}

// Key order of the camera block in the Kalibr "yaml formats" example.
const KALIBR_ORDER: &str = "cam0:
  camera_model: pinhole
  intrinsics: [190.0, 191.0, 254.0, 256.0]
  distortion_model: equidistant
  distortion_coeffs: [0.01, 0.002, -0.003, 0.0004]
  T_cam_imu:
  - [0.0,-1.0,0.0,0.1]
  - [1.0, 0.0, 0.0, 0.2]
  - [0.0, 0.0, 1.0, 0.3]
  - [0.0, 0.0, 0.0, 1.0]
  cam_overlaps: [1]
  timeshift_cam_imu: 0.0
  rostopic: /cam0/image_raw
  resolution: [512, 512]
";

#[test]
fn loads_calibration_keys_in_any_order_and_with_either_line_ending() {
    let root = fixture("key-order", &[150]);
    let expected = load_tum_vi(&root).unwrap().camera;
    for text in [KALIBR_ORDER.to_string(), CAMCHAIN.replace('\n', "\r\n")] {
        write(&root.join("dso/camchain.yaml"), &text);
        assert_eq!(load_tum_vi(&root).unwrap().camera, expected, "{text}");
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_a_key_found_only_after_the_cam0_block() {
    let from = "  intrinsics: [190.0, 191.0, 254.0, 256.0]\n  resolution: [512, 512]\n";
    let to = "  resolution: [512, 512]\ncam2:\n  intrinsics: [7.0, 7.0, 7.0, 7.0]\n";
    assert_rejected("next-block", &[(from, to)]);
}

#[test]
fn keeps_the_cam0_block_across_comments_and_blank_lines() {
    let root = fixture("block-comment", &[150]);
    let spaced = "\n# unindented\n\n  intrinsics:";
    let camera = load_edited(&root, "  intrinsics:", spaced).unwrap().camera;
    assert_eq!(camera.intrinsics, [190.0, 191.0, 254.0, 256.0]);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_a_duplicate_calibration_key() {
    let intrinsics = "  intrinsics: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    let model = "  camera_model: omni\n  camera_model:";
    let distortion = "  distortion_model: radtan\n  distortion_model:";
    assert_rejected(
        "duplicate",
        &[
            ("  intrinsics:", intrinsics),
            ("  camera_model:", model),
            ("  distortion_model:", distortion),
        ],
    );
}

#[test]
fn rejects_text_after_a_calibration_list() {
    let resolution = "resolution: [512, 512]";
    let coefficients = "0.0004]";
    assert_rejected(
        "trailing",
        &[
            (resolution, "resolution: [512, 512] 999"),
            (coefficients, "0.0004] 999"),
            (LAST_ROW, "  - [0.0, 0.0, 0.0, 1.0] 999\n"),
        ],
    );
}

#[test]
fn accepts_a_comment_after_a_calibration_list() {
    let root = fixture("trailing-comment", &[150]);
    let from = "resolution: [512, 512]";
    let to = "resolution: [512, 512] # comment";
    let camera = load_edited(&root, from, to).unwrap().camera;
    assert_eq!(camera.resolution, [512, 512]);
    let _ = fs::remove_dir_all(root);
}

fn indented(text: &str) -> String {
    text.lines().map(|line| format!("  {line}\n")).collect()
}

fn assert_loads(tag: &str, texts: &[String]) {
    let root = fixture(tag, &[150]);
    let expected = load_tum_vi(&root).unwrap().camera;
    for text in texts {
        let camera = load_edited(&root, CAMCHAIN, text).unwrap().camera;
        assert_eq!(camera, expected, "{text}");
    }
    let _ = fs::remove_dir_all(root);
}

#[test]
fn loads_an_indented_or_nested_cam0_block() {
    let text = indented(CAMCHAIN);
    assert_loads("indented", &[format!("cameras:\n{text}"), text]);
}

#[test]
fn ignores_cam0_named_in_a_header_comment() {
    let text = format!("# cam0: left, cam1: right\n{CAMCHAIN}");
    assert_loads("header", &[text]);
}

#[test]
fn rejects_a_key_found_only_after_an_indented_cam0_block() {
    let key = "  intrinsics: [190.0, 191.0, 254.0, 256.0]\n";
    let other = "cam2:\n  intrinsics: [7.0, 7.0, 7.0, 7.0]\n";
    let next = "cam1:\n  camera_model: pinhole\n";
    let moved = indented(&CAMCHAIN.replace(key, "").replace(next, other));
    assert_rejected("indented-next", &[(CAMCHAIN, &moved)]);
}

#[test]
fn loads_a_file_with_a_byte_order_mark() {
    assert_loads("bom", &[format!("\u{feff}{CAMCHAIN}")]);
}

#[test]
fn loads_a_data_csv_with_a_byte_order_mark() {
    for (tag, file) in [
        ("bom-imu", "mav0/imu0/data.csv"),
        ("bom-cam", "mav0/cam0/data.csv"),
        ("bom-truth", "mav0/mocap0/data.csv"),
    ] {
        let root = fixture(tag, &[0, 100, 200, 300]);
        let plain = load_tum_vi(&root).unwrap();
        let text = fs::read_to_string(root.join(file)).unwrap();
        write(&root.join(file), format!("\u{feff}{text}"));
        let marked = load_tum_vi(&root).unwrap_or_else(|e| panic!("{file}: {e:?}"));
        assert_eq!(marked.imu.len(), 5, "{file}");
        assert_eq!(format!("{marked:?}"), format!("{plain:?}"), "{file}");
        let _ = fs::remove_dir_all(root);
    }
}

#[test]
fn rejects_a_duplicate_key_with_a_blank_before_the_colon() {
    let spaced = "  intrinsics : [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    let tabbed = "  intrinsics\t: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    assert_rejected(
        "spaced-duplicate",
        &[("  intrinsics:", spaced), ("  intrinsics:", tabbed)],
    );
}

#[test]
fn rejects_a_duplicate_key_written_in_quotes() {
    let double = "  \"intrinsics\": [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    let single = "  'intrinsics' \t: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    assert_rejected(
        "quoted-duplicate",
        &[("  intrinsics:", double), ("  intrinsics:", single)],
    );
}

#[test]
fn does_not_take_a_longer_or_mismatched_quoted_key() {
    let longer = "  \"intrinsics_extra\": [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    let mismatched = "  \"intrinsics': [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    assert_loads(
        "quoted-other-key",
        &[longer, mismatched].map(|to| CAMCHAIN.replace("  intrinsics:", to)),
    );
}

#[test]
fn does_not_take_a_longer_key_for_a_calibration_key() {
    let longer = "  intrinsics_extra: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    assert_loads("longer-key", &[CAMCHAIN.replace("  intrinsics:", longer)]);
}

#[test]
fn rejects_a_calibration_key_found_only_in_a_nested_mapping() {
    let nested = "  other:\n    intrinsics:";
    assert_rejected("nested-only", &[("  intrinsics:", nested)]);
}

#[test]
fn ignores_a_calibration_key_of_a_nested_mapping() {
    let nested = "  other:\n    intrinsics: [1.0, 1.0, 1.0, 1.0]\n  intrinsics:";
    assert_loads("nested-extra", &[CAMCHAIN.replace("  intrinsics:", nested)]);
}

#[test]
fn rejects_a_model_found_only_in_a_nested_mapping() {
    let camera = "  other:\n    camera_model: pinhole\n  camera_model: omni\n  distortion_coeffs";
    let lens = "  other:\n    distortion_model: equidistant\n  distortion_model: radtan";
    let edits = [
        ("  camera_model: pinhole\n  distortion_coeffs", camera),
        ("  distortion_model: equidistant", lens),
    ];
    assert_rejected("nested-model", &edits);
}

#[test]
fn accepts_a_comment_after_a_model_name() {
    let camera = CAMCHAIN.replace("model: pinhole\n", "model: pinhole # c\n");
    let lens = CAMCHAIN.replace("model: equidistant", "model: equidistant\t# c");
    assert_loads("model-comment", &[camera, lens]);
}

#[test]
fn rejects_a_hash_that_touches_the_model_name() {
    let camera = ("model: pinhole\n", "model: pinhole#c\n");
    let lens = ("model: equidistant", "model: equidistant#c");
    assert_rejected("model-hash", &[camera, lens]);
}

#[test]
fn accepts_comments_between_extrinsic_matrix_rows() {
    let row = "  - [1.0, 0.0, 0.0, 0.2]\n";
    let texts = [
        format!("  # c\n{row}"),
        format!("# c\n{row}"),
        format!("\n  # c\n\n  # d\n{row}"),
        row.replace('\n', " # c\n"),
    ];
    assert_loads("row-comment", &texts.map(|to| CAMCHAIN.replace(row, &to)));
}

#[test]
fn rejects_a_second_cam0_block() {
    let block = CAMCHAIN.split("cam1:").next().unwrap();
    let second = block.replace("190.0", "999.0");
    let appended = format!("{CAMCHAIN}{second}");
    let nested = indented(CAMCHAIN) + &indented(&second);
    assert_rejected("second-cam0", &[(CAMCHAIN, &appended), (CAMCHAIN, &nested)]);
}

#[test]
fn does_not_take_a_comment_or_a_deeper_key_for_a_second_cam0_block() {
    let comment = format!("{CAMCHAIN}# cam0: old\n");
    let deeper = format!("{CAMCHAIN}cam1:\n  cam0:\n    camera_model: omni\n");
    assert_loads("other-cam0", &[comment, deeper]);
}

#[test]
fn rejects_a_cam0_block_that_follows_a_nested_one() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let first = block.replace("190.0", "7.0");
    let text = format!("rig:\n{}{CAMCHAIN}", indented(&first));
    assert_rejected("shallower-cam0", &[(CAMCHAIN, &text)]);
}

// The `cam0` block of CAMCHAIN with its key line and `fx` replaced.
fn cam0_block(key: &str, fx: &str) -> String {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    block.replace("cam0:", key).replace("190.0", fx)
}

const OTHER_SPELLINGS: [&str; 3] = ["\"cam0\":", "'cam0':", "cam0 :"];

#[test]
fn rejects_a_second_cam0_block_under_a_quoted_or_spaced_key() {
    let texts: Vec<_> = OTHER_SPELLINGS
        .iter()
        .flat_map(|&other| [[other, "cam0:"], ["cam0:", other]])
        .map(|[first, second]| cam0_block(first, "190.0") + &cam0_block(second, "7.0"))
        .collect();
    let edits: Vec<_> = texts.iter().map(|to| (CAMCHAIN, to.as_str())).collect();
    assert_rejected("spelled-cam0", &edits);
}

#[test]
fn loads_a_quoted_or_spaced_cam0_key() {
    let texts = OTHER_SPELLINGS.map(|key| CAMCHAIN.replace("cam0:", key));
    assert_loads("spelled-key", &texts);
}

#[test]
fn does_not_take_a_mismatched_quoted_key_for_cam0() {
    let mismatched = cam0_block("\"cam0':", "7.0");
    assert_loads("mismatched-extra", &[format!("{CAMCHAIN}{mismatched}")]);
    let renamed = CAMCHAIN.replace("cam0:", "\"cam0':");
    assert_rejected("mismatched-only", &[(CAMCHAIN, &renamed)]);
}

#[test]
fn rejects_an_indented_line_after_a_calibration_list() {
    let resolution = "resolution: [512, 512]";
    let coefficients = "0.0004]";
    assert_rejected(
        "continuation",
        &[
            (resolution, "resolution: [512, 512]\n    999"),
            (coefficients, "0.0004]\n    999"),
            (resolution, "resolution: [512, 512]\n\n  # note\n    999"),
            (resolution, "resolution: [512, 512]\n    -999"),
            (resolution, "resolution: [512, 512]\n    - 999"),
            (coefficients, "0.0004]\n    - 999"),
            (LAST_ROW, "  - [0.0, 0.0, 0.0, 1.0]\n    999\n"),
            (resolution, "resolution: [512, 512]\n    12:30"),
            (resolution, "resolution: [512, 512]\n      extra: 1"),
            (LAST_ROW, "  - [0.0, 0.0, 0.0, 1.0]\n      extra: 1\n"),
            (resolution, "resolution: [512, 512]\n extra: 1"),
        ],
    );
}

#[test]
fn accepts_an_indented_comment_after_a_calibration_list() {
    let from = "resolution: [512, 512]";
    let to = "resolution: [512, 512]\n    # note";
    assert_loads("indented-comment", &[CAMCHAIN.replace(from, to)]);
}

#[test]
fn accepts_a_key_with_a_hash_after_a_calibration_list() {
    let from = "resolution: [512, 512]";
    let to = "resolution: [512, 512]\n  a#b: 1";
    assert_loads("hash-key", &[CAMCHAIN.replace(from, to)]);
}

#[test]
fn accepts_a_quoted_key_with_a_hash_after_a_calibration_list() {
    let from = "resolution: [512, 512]";
    let keys = [r#""a #b""#, "'a #b'", r#""a \" #b""#, "'a'' #b'"];
    let changed = keys.map(|key| CAMCHAIN.replace(from, &format!("{from}\n  {key}: 1")));
    assert_loads("quoted-hash-key", &changed);
}

#[test]
fn rejects_a_quoted_value_with_a_colon_in_its_comment() {
    let from = "resolution: [512, 512]";
    let to = "resolution: [512, 512]\n    \"999\" # a: b";
    assert_rejected("quoted-comment", &[(from, to)]);
}

#[test]
fn rejects_a_quoted_value_with_a_colon_inside_the_quotes() {
    let from = "resolution: [512, 512]";
    for value in [r#""a #b: c""#, "'a #b: c'", r#""a: b""#] {
        let to = format!("{from}\n  {value}");
        assert_rejected("quoted-colon", &[(from, to.as_str())]);
    }
}

#[test]
fn accepts_a_key_or_nested_mapping_after_a_calibration_list() {
    let from = "resolution: [512, 512]";
    let key = "resolution: [512, 512]\n  rostopic: /cam0";
    let nested = "resolution: [512, 512]\n  other:\n    a: 1";
    assert_loads(
        "next-key",
        &[key, nested].map(|to| CAMCHAIN.replace(from, to)),
    );
}

#[test]
fn rejects_an_indented_line_after_a_model_name() {
    let camera = "camera_model: pinhole\n  distortion_coeffs";
    let longer = "camera_model: pinhole\n    999\n  distortion_coeffs";
    let lens = "distortion_model: equidistant";
    assert_rejected(
        "model-continuation",
        &[
            (camera, longer),
            (lens, "distortion_model: equidistant\n    999"),
            (
                camera,
                "camera_model: pinhole\n    a: 1\n  distortion_coeffs",
            ),
            (lens, "distortion_model: equidistant\n    a: 1"),
            (lens, "distortion_model: equidistant\n a: 1"),
        ],
    );
}

#[test]
fn accepts_an_indented_comment_after_a_model_name() {
    let from = "camera_model: pinhole\n  distortion_coeffs";
    let to = "camera_model: pinhole\n    # note\n  distortion_coeffs";
    assert_loads("model-note", &[CAMCHAIN.replace(from, to)]);
}

#[test]
fn accepts_a_sibling_key_after_a_model_name() {
    let from = "camera_model: pinhole\n  distortion_coeffs";
    let to = "camera_model: pinhole\n  rostopic: /cam0\n  distortion_coeffs";
    assert_loads("model-sibling", &[CAMCHAIN.replace(from, to)]);
}

#[test]
fn rejects_text_between_a_quoted_key_and_its_colon() {
    let from = "resolution: [512, 512]";
    for line in [r#""a" b: 1"#, r#""a #b" c: 1"#, "'a' b: 1"] {
        let to = format!("{from}\n  {line}");
        assert_rejected("quoted-tail", &[(from, to.as_str())]);
    }
}

#[test]
fn accepts_a_blank_between_a_quoted_key_and_its_colon() {
    let from = "resolution: [512, 512]";
    let to = format!("{from}\n  \"a\" : 1");
    assert_loads("quoted-blank", &[CAMCHAIN.replace(from, &to)]);
}

#[test]
fn rejects_a_stray_line_that_ends_the_cam0_block() {
    let from = "resolution: [512, 512]";
    let flat = CAMCHAIN.replace(from, &format!("{from}\n999"));
    let nested = format!("cameras:\n{}", indented(&flat));
    assert_rejected("stray-line", &[(CAMCHAIN, &flat), (CAMCHAIN, &nested)]);
}

#[test]
fn accepts_the_end_of_a_document_after_the_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let ends = ["", "...\n", "---\n", "... # end\n"];
    assert_loads("document-end", &ends.map(|end| format!("{block}{end}")));
}

#[test]
fn accepts_blanks_at_the_end_of_a_nested_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = format!("cameras:\n{}", indented(block));
    let ends = [" ", "  ", "\t", "\n  "];
    assert_loads("trailing-blanks", &ends.map(|end| format!("{nested}{end}")));
}

#[test]
fn rejects_a_stray_line_with_a_colon_that_ends_the_cam0_block() {
    let from = "resolution: [512, 512]";
    for line in ["999 # a: b", "12:30", r#""a: b""#] {
        let flat = CAMCHAIN.replace(from, &format!("{from}\n{line}"));
        let nested = format!("cameras:\n{}", indented(&flat));
        assert_rejected("stray-colon", &[(CAMCHAIN, &flat), (CAMCHAIN, &nested)]);
    }
}

#[test]
fn rejects_a_quoted_key_whose_colon_has_no_blank_after_it() {
    let from = "resolution: [512, 512]";
    let to = format!("{from}\n  \"a\" :b: 1");
    assert_rejected("quoted-colon-tail", &[(from, to.as_str())]);
}

#[test]
fn rejects_a_sequence_entry_beside_the_cam0_block() {
    let from = "resolution: [512, 512]";
    let flat = CAMCHAIN.replace(from, &format!("{from}\n- a: b"));
    let nested = format!("cameras:\n{}", indented(&flat));
    assert_rejected("beside", &[(CAMCHAIN, &flat), (CAMCHAIN, &nested)]);
}

#[test]
fn accepts_a_sequence_entry_shallower_than_the_cam0_block() {
    let rig = format!("rigs:\n- name: a\n{}", indented(CAMCHAIN));
    let rig = rig.split("  cam1:").next().unwrap();
    assert_loads(
        "shallower",
        &["- b", "- name: b"].map(|end| format!("{rig}{end}\n")),
    );
}

#[test]
fn rejects_a_sequence_entry_that_continues_no_enclosing_sequence() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = format!("cameras:\n{}", indented(block));
    let deep = indented(&indented(block));
    let texts = [
        format!("{nested}- b\n"),
        format!("{nested}- a: b\n"),
        format!("rigs:\n- name: a\n{nested}- b\n"),
        format!("rigs:\n  - name: a\n{deep}   - b\n"),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("enclosing", &edits);
}

#[test]
fn accepts_a_bare_sequence_entry_shallower_than_the_cam0_block() {
    let rig = format!("rigs:\n- name: a\n{}", indented(CAMCHAIN));
    let rig = rig.split("  cam1:").next().unwrap();
    let ends = ["-", "-\n  name: b"];
    assert_loads("bare", &ends.map(|end| format!("{rig}{end}\n")));
    let from = "resolution: [512, 512]";
    assert_rejected("bare-beside", &[(from, &format!("{from}\n-"))]);
}

#[test]
fn rejects_a_flow_collection_that_ends_the_cam0_block() {
    let from = "resolution: [512, 512]";
    for line in ["{a: b}", "[a: b]"] {
        let flat = CAMCHAIN.replace(from, &format!("{from}\n{line}"));
        let nested = format!("cameras:\n{}", indented(&flat));
        assert_rejected("flow", &[(CAMCHAIN, &flat), (CAMCHAIN, &nested)]);
    }
    let inside = format!("{from}\n  {{a: b}}");
    assert_rejected("flow-inside", &[(from, inside.as_str())]);
}

#[test]
fn accepts_a_flow_collection_as_the_value_of_a_key_after_the_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let ends = ["cam2: {a: 1}", "cam2: [a, b]"];
    assert_loads("flow-value", &ends.map(|end| format!("{block}{end}\n")));
}

#[test]
fn accepts_an_entry_of_a_compact_nested_sequence_after_the_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = [
        format!("- - name: a\n{deep}  - b\n"),
        format!("- - name: a\n{deep}- b\n"),
        format!("rigs:\n- - name: a\n{deep}  - b\n"),
    ];
    assert_loads("compact", &texts);
    let stray = format!("- - name: a\n{deep} - b\n");
    assert_rejected("compact-stray", &[(CAMCHAIN, stray.as_str())]);
}

#[test]
fn rejects_a_key_after_the_cam0_block_in_no_enclosing_column() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = [
        format!("cameras:\n{deep}  cam2: 1\n"),
        format!("rigs:\n  - name: a\n{deep}  cam2: 1\n"),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("column", &edits);
}

#[test]
fn accepts_a_key_after_the_cam0_block_in_an_enclosing_column() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = [
        format!("rigs:\n- name: a\n{}cam2: 1\n", indented(block)),
        format!("- outer:\n{deep}  cam2: 1\n"),
        format!("a:\n  b:\n{deep}  cam2: 1\n"),
        format!("a:\n  b:\n{deep}cam2: 1\n"),
    ];
    assert_loads("enclosing-key", &texts);
}

#[test]
fn rejects_a_key_after_the_cam0_block_beside_a_bare_dash_or_a_document_start() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("-\n{nested}cam2: 1\n"),
        format!("---\n{nested}cam2: 1\n"),
        format!("rigs:\n  -\n{}  cam2: 1\n", indented(&nested)),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("bare-dash-key", &edits);
}

#[test]
fn rejects_a_key_after_the_cam0_block_beside_a_nested_bare_dash_or_a_document_end() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("- -\n{}  cam2: 1\n", indented(&nested)),
        format!("rigs:\n- -\n{}  cam2: 1\n", indented(&nested)),
        format!("x: 1\n...\n{nested}cam2: 1\n"),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("nested-bare-dash-key", &edits);
}

#[test]
fn accepts_a_key_after_the_cam0_block_of_a_bare_dash_in_an_enclosing_mapping() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("rigs:\n-\n{nested}cam2: 1\n"),
        format!("---\nrigs:\n-\n{nested}cam2: 1\n"),
        format!("---\n{block}cam2: 1\n"),
    ];
    assert_loads("bare-dash-enclosed", &texts);
}

#[test]
fn rejects_an_inertial_row_with_a_nan_value() {
    let root = fixture("imu-nan", &[150]);
    let path = root.join("mav0/imu0/data.csv");
    let text = fs::read_to_string(&path).unwrap();
    let row = "250000000,0.1,-0.2,0.3,-0.35,0.01,9.92";
    assert!(text.contains(row));
    write(&path, text.replace(row, &row.replace("9.92", "NaN")));
    let result = load_tum_vi(&root);
    assert!(
        matches!(result, Err(TumViError::InvalidRecord { line: 4, .. })),
        "{result:?}"
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rejects_a_key_after_the_cam0_block_beside_a_dash_with_a_colon_in_its_comment() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = [
        format!("- # note: x\n{deep}  cam2: 1\n"),
        format!("- - # note: x\n{}    cam2: 1\n", indented(&deep)),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("comment-dash-key", &edits);
}

#[test]
fn rejects_a_cam0_block_under_a_key_that_has_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("b: 1\n{nested}"),
        format!("- a: 1\n{}", indented(&nested)),
        format!("\"b\": 1\n{nested}"),
        format!("b: |\n{nested}"),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("scalar-parent", &edits);
}

#[test]
fn accepts_a_cam0_block_under_a_key_with_a_comment_an_anchor_or_a_tag() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = [
        "a: # n: x",
        "a: &x",
        "a: !t",
        "\"a\": # n",
        "- a: 1",
        "a:\n  b: 1",
    ];
    assert_loads(
        "open-parent",
        &heads.map(|head| format!("{head}\n{nested}")),
    );
}

#[test]
fn accepts_a_cam0_block_under_a_key_with_a_tab_before_its_comment() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = ["a:\t# n: x", "\"a\":\t# n: x", "a:\t&x # n: y"];
    assert_loads(
        "tab-comment",
        &heads.map(|head| format!("{head}\n{nested}")),
    );
}

#[test]
fn accepts_a_cam0_block_under_a_quoted_key_after_an_anchor_or_a_tag() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = ["&x \"a: b\":", "!t 'a: b':", "!t &x 'a: b':"];
    let mut texts = heads.map(|head| format!("{head}\n{nested}")).to_vec();
    texts.push(format!("- &x \"a: b\":\n{}", indented(&nested)));
    assert_loads("anchored-key", &texts);
}

#[test]
fn accepts_a_cam0_key_beside_a_key_after_an_explicit_key_marker() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("? k\n: x: 1\n{nested}"),
        format!("? x: 1\n{nested}"),
        format!("- ? x: 1\n{}", indented(&nested)),
    ];
    assert_loads("explicit-key", &texts);
}

#[test]
fn rejects_a_cam0_block_under_an_anchored_key_that_has_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = ["&x \"a: b\": 1", "&x a: 1"].map(|head| format!("{head}\n{nested}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("anchored-value", &edits);
}

#[test]
fn rejects_a_cam0_block_under_an_explicit_key_that_has_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let texts = [
        format!("? k\n: 1\n{nested}"),
        format!("? x: 1\n{}", indented(&nested)),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("explicit-value", &edits);
}

#[test]
fn rejects_a_cam0_block_under_a_sequence_entry_that_is_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = ["- a", "- \"a\"", "- {}", "- |"].map(|head| format!("{head}\n{deep}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("scalar-entry", &edits);
}

#[test]
fn accepts_a_cam0_block_under_a_sequence_entry_without_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let heads = ["-", "- # n", "- &x", "- !t"];
    assert_loads("open-entry", &heads.map(|head| format!("{head}\n{deep}")));
}

#[test]
fn accepts_a_cam0_block_under_an_explicit_key_marker_in_a_sequence_entry() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let heads = ["- ?", "- ? # n", "- ? &x", "- ? !t"];
    assert_loads("entry-marker", &heads.map(|head| format!("{head}\n{deep}")));
}

#[test]
fn rejects_a_cam0_block_under_an_explicit_key_in_a_sequence_entry() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = ["- ? a", "- ?a"].map(|head| format!("{head}\n{deep}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("entry-explicit-value", &edits);
}

#[test]
fn rejects_a_cam0_block_under_a_sequence_entry_with_text_after_a_tab() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let texts = ["-\ta", "-\t{}", "-\ta:"].map(|head| format!("{head}\n{deep}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("tab-entry", &edits);
}

#[test]
fn accepts_a_cam0_block_under_a_sequence_entry_without_text_after_a_tab() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep = indented(&indented(block));
    let heads = ["-\t", "-\t# n", "-\t&x", "-\t!t"];
    assert_loads("tab-open", &heads.map(|head| format!("{head}\n{deep}")));
}

#[test]
fn rejects_a_cam0_block_left_of_the_text_of_a_sequence_entry() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let left: String = block.lines().map(|line| format!(" {line}\n")).collect();
    let heads = ["- a", "- a:", "- a: 1", "- {}", "- &x a", "- ? a", "- - a"];
    let texts = heads.map(|head| format!("{head}\n{left}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("entry-left", &edits);
}

#[test]
fn accepts_a_cam0_block_one_blank_below_an_entry_without_text() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let left: String = block.lines().map(|line| format!(" {line}\n")).collect();
    let heads = ["-", "- # n", "- &x", "- !t # n"];
    assert_loads(
        "entry-left-open",
        &heads.map(|head| format!("{head}\n{left}")),
    );
}

#[test]
fn rejects_a_cam0_block_at_or_left_of_a_nested_dash() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let left: String = block.lines().map(|line| format!(" {line}\n")).collect();
    let below = indented(block);
    let heads = ["- - # n", "- - &x", "- - !t"];
    let texts = heads.map(|head| [format!("{head}\n{left}"), format!("{head}\n{below}")]);
    let mut texts = texts.concat();
    texts.push(format!("- -\n{below}"));
    let edits: Vec<_> = texts.iter().map(|text| (CAMCHAIN, text.as_str())).collect();
    assert_rejected("nested-dash", &edits);
}

#[test]
fn accepts_a_cam0_block_right_of_a_nested_dash() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let deep: String = block.lines().map(|line| format!("   {line}\n")).collect();
    let heads = ["- -", "- - # n", "- - &x", "- - !t"];
    assert_loads(
        "nested-dash-open",
        &heads.map(|head| format!("{head}\n{deep}")),
    );
}

#[test]
fn rejects_a_cam0_block_beside_the_value_of_a_sequence_entry() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let heads = ["- a", "- 'a'", "- *x", "- &x a"];
    let texts = heads.map(|head| format!("{head}\n{below}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("beside-value", &edits);
}

#[test]
fn accepts_a_cam0_block_beside_the_key_of_a_sequence_entry() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let heads = ["- a: 1", "- a:", "- 'a': 1", "- &x", "- ? a", "- {} : 1"];
    assert_loads("beside-key", &heads.map(|head| format!("{head}\n{below}")));
}

#[test]
fn rejects_a_cam0_block_in_the_column_of_entries_without_a_key() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let texts = [
        format!("- a\n{block}"),
        format!("---\n- a\n{block}"),
        format!("r:\n  - a\n{below}"),
    ];
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("no-owner", &edits);
}

#[test]
fn accepts_a_cam0_block_in_the_column_of_entries_of_a_key() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let texts = [
        format!("r:\n- a\n{block}"),
        format!("r:\n- a: 1\n  b: 2\n- c\n{block}"),
        format!("- r:\n  - a\n{below}"),
        format!("? r:\n  - a\n{below}"),
        format!("?\n- a\n{block}"),
    ];
    assert_loads("owner", &texts);
}

#[test]
fn accepts_a_cam0_block_beside_a_quoted_key_after_an_anchor_or_a_tag() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let heads = ["- &x 'a # b': 1", "- !t \"a # b\": 1", "- &x !t 'a # b':"];
    assert_loads(
        "beside-anchored-key",
        &heads.map(|head| format!("{head}\n{below}")),
    );
}

#[test]
fn accepts_an_explicit_key_after_the_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let below = indented(block);
    let texts = [
        format!("{block}? k\n"),
        format!("{block}?\n: v\n"),
        format!("r:\n{below}  ? k\n  : v\n"),
        format!("r:\n{below}? k\n"),
    ];
    assert_loads("explicit-after", &texts);
}

#[test]
fn rejects_an_explicit_key_after_the_cam0_block_in_no_enclosing_column() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let text = format!("r:\n{}  ? k\n", indented(&indented(block)));
    assert_rejected("explicit-stray", &[(CAMCHAIN, &text)]);
}

#[test]
fn rejects_a_cam0_block_in_the_column_of_entries_below_no_open_key() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let heads = ["a", "r: 1", "r: 1\n..."];
    let texts = heads.map(|head| format!("{head}\n- b\n{block}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("no-open-key", &edits);
}

#[test]
fn accepts_a_cam0_block_in_the_column_of_entries_below_an_open_key() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let heads = ["r: # n", "r: &x", "&x r:", "'r # s':", "[a]:"];
    assert_loads(
        "open-key",
        &heads.map(|head| format!("{head}\n- b\n{block}")),
    );
}

#[test]
fn rejects_a_cam0_block_beside_entries_below_a_key_after_a_document_marker() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let heads = ["--- r:", "---\tr:", "... r:"];
    let texts = heads.map(|head| format!("{head}\n- b\n{block}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("document-key", &edits);
}

#[test]
fn accepts_a_cam0_block_beside_entries_below_a_key_that_starts_with_dashes() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    assert_loads("dashes-key", &[format!("---r:\n- b\n{block}")]);
}

#[test]
fn accepts_an_explicit_key_that_ends_the_keys_of_the_cam0_block() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let texts = [
        format!("{block}  ? k\n"),
        format!("{block}  ? k\n  : v\n"),
        format!("{block}  ?\n  : v\ncam1:\n"),
    ];
    assert_loads("explicit-inside", &texts);
}

#[test]
fn rejects_a_second_calibration_key_after_an_explicit_key_marker() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let keys = [
        "? resolution\n  : [640, 480]",
        "k: 1\n  ? 'intrinsics' # n\n  : [1.0, 1.0, 1.0, 1.0]",
        "?\t\"camera_model\"\n  : pinhole",
        "k: 1\n  ? resolution\n  : [640, 480]",
    ];
    let texts = keys.map(|key| format!("{block}  {key}\n"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("explicit-key-twice", &edits);
}

#[test]
fn rejects_a_second_calibration_key_after_an_anchor_or_a_tag() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let keys = [
        "&x resolution: [640, 480]",
        "k: 1\n  !!str resolution: [640, 480]",
        "&x !!str 'intrinsics': [1.0, 1.0, 1.0, 1.0]",
        "? &x resolution\n  : [640, 480]",
        "? !!str \"camera_model\"\n  : pinhole",
    ];
    let texts = keys.map(|key| format!("{block}  {key}\n"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("anchored-key-twice", &edits);
}

#[test]
fn rejects_a_second_calibration_key_on_the_line_below_an_explicit_key_marker() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let keys = [
        "?\n    resolution\n  : [640, 480]",
        "? # n\n\n    # n\n    'intrinsics' # n\n  : [1.0, 1.0, 1.0, 1.0]",
    ];
    let texts = keys.map(|key| format!("{block}  {key}\n"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("explicit-key-below", &edits);
    assert_loads(
        "explicit-key-below-other",
        &[format!("{block}  ?\n    k\n  : v\n")],
    );
}

#[test]
fn matches_a_cam0_key_after_an_anchor_or_a_tag() {
    let twice = ["&x cam0:\n", "!!str cam0:\n", "&x !!str 'cam0':\n"]
        .map(|key| format!("{CAMCHAIN}{key}  resolution: [640, 480]\n"));
    let edits = twice.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("anchored-cam0-twice", &edits);
    let single = ["&x cam0:", "!!str cam0:"].map(|key| CAMCHAIN.replace("cam0:", key));
    assert_loads("anchored-cam0", &single);
}

#[test]
fn rejects_a_cam0_block_under_a_line_that_is_only_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = ["a", "\"a: b\"", "&x \"a: b\"", "!t 'a: b'", "{}"];
    let texts = heads.map(|head| format!("{head}\n{nested}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("scalar-line", &edits);
}

#[test]
fn accepts_an_indented_cam0_block_under_a_line_without_a_value() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = [
        "---",
        "--- # n",
        "%YAML 1.1\n---",
        "&x",
        "!t &x # n",
        "?",
        "-",
    ];
    assert_loads("open-line", &heads.map(|head| format!("{head}\n{nested}")));
}

#[test]
fn accepts_an_indented_cam0_block_under_a_flow_collection_key() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = ["[a]:", "{} :", "{a: b}: # n", "[a]: # ]", "&x [a]: !t &y"];
    assert_loads("flow-key", &heads.map(|head| format!("{head}\n{nested}")));
    let texts = ["{} : 1", "[a]: b", "[a: 1]"].map(|head| format!("{head}\n{nested}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("flow-value", &edits);
}

#[test]
fn rejects_a_cam0_block_under_a_value_after_a_document_start() {
    let (block, _) = CAMCHAIN.split_once("cam1:").unwrap();
    let nested = indented(block);
    let heads = ["--- a", "--- {}", "--- |", "--- a:", "--- &x a"];
    let texts = heads.map(|head| format!("{head}\n{nested}"));
    let edits = texts.each_ref().map(|text| (CAMCHAIN, text.as_str()));
    assert_rejected("document-value", &edits);
    let heads = ["--- &x", "--- !t # n", "---\t# n", " --- a:"];
    assert_loads(
        "document-open",
        &heads.map(|head| format!("{head}\n{}", indented(&nested))),
    );
}
