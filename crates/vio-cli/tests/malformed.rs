#![forbid(unsafe_code)]

use std::fmt::Debug;
use std::panic::catch_unwind;
use vio_cli::{parse_frame, parse_imu, read_poses, RecordError, TrajectoryError};
use vio_frontend::pyramid::PyramidError;

/// Runs one named input and reports it if the parser panics or answers differently.
fn check<T: PartialEq + Debug>(
    name: &str,
    expected: T,
    run: impl Fn() -> T + std::panic::UnwindSafe,
) {
    let actual = catch_unwind(run).unwrap_or_else(|_| panic!("{name}: panicked"));
    assert_eq!(actual, expected, "{name}");
}

#[test]
fn malformed_imu_records_return_typed_errors() {
    use RecordError::{ExtraField, InvalidNumber, MissingField, NonFiniteInput};
    for (name, payload, error) in [
        ("empty record", "", MissingField),
        ("cut after the timestamp", "0 ", MissingField),
        ("cut after the last separator", "0 0 0 0 0 0 ", MissingField),
        ("one field too few", "0 0 0 0 0 9.81", MissingField),
        ("one field too many", "0 0 0 0 0 0 9.81 0", ExtraField),
        ("nonfinite timestamp", "NaN 0 0 0 0 0 9.81", InvalidNumber),
        ("comma separators", "0,0,0,0,0,0,9.81", InvalidNumber),
        (
            "letter in the last field",
            "0 0 0 0 0 0 9.8l",
            InvalidNumber,
        ),
        ("NaN in the last field", "0 0 0 0 0 0 NaN", NonFiniteInput),
        (
            "NaN in the first rate",
            "0 NaN 0 0 0 0 9.81",
            NonFiniteInput,
        ),
        ("infinite rate", "0 0 inf 0 0 0 9.81", NonFiniteInput),
        (
            "negative infinite force",
            "0 0 0 0 -inf 0 9.81",
            NonFiniteInput,
        ),
        (
            "force too large for f64",
            "0 0 0 0 0 0 1e999",
            NonFiniteInput,
        ),
    ] {
        check(name, Some(error), || parse_imu(payload).err());
    }
}

#[test]
fn malformed_frame_records_return_typed_errors() {
    use PyramidError::{InputTooShort, InvalidDimensions, SizeOverflow};
    use RecordError::{Image, InvalidNumber, MissingField, PixelCount};
    let overflowing = format!("0 2 {} 7", usize::MAX);
    for (name, payload, error) in [
        ("cut inside the header", "0 1 ", MissingField),
        (
            "cut after the last separator",
            "0 1 1 ",
            Image(InputTooShort),
        ),
        ("one pixel too few", "0 2 1 7", Image(InputTooShort)),
        ("one pixel too many", "0 1 1 7 7", PixelCount),
        ("zero width", "0 0 1", Image(InvalidDimensions)),
        ("overflowing size", &overflowing, Image(SizeOverflow)),
        ("negative width", "0 -1 1 7", InvalidNumber),
        ("nonfinite pixel", "0 1 1 NaN", InvalidNumber),
        ("pixel above a byte", "0 1 1 256", InvalidNumber),
    ] {
        check(name, Some(error), || {
            parse_frame(payload)
                .and_then(|record| record.as_frame().map(drop))
                .err()
        });
    }
}

#[test]
fn malformed_pose_files_return_typed_errors() {
    let header = "timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22";
    let row = "1,0,0,0,1,0,0,0,1,0,0,0,1";
    let file = |rows: &str| format!("{header}\n{rows}\n").into_bytes();
    let cut = &row[..row.len() - 1];
    let cut_header = &header[..header.len() - "r22".len()];
    let record = "InvalidRecord { line: 2 }";
    let improper = "InvalidPose { line: 2, error: InvalidParameter }";
    for (name, input, error) in [
        ("empty input", Vec::new(), "InvalidHeader"),
        ("cut header", cut_header.into(), "InvalidHeader"),
        (
            "extra header column",
            format!("{header},r23").into_bytes(),
            "InvalidHeader",
        ),
        ("row cut after the last separator", file(cut), record),
        ("row cut after the timestamp", file("1,"), record),
        ("blank row", file(""), record),
        (
            "cut second row",
            file(&format!("{row}\n{cut}")),
            "InvalidRecord { line: 3 }",
        ),
        (
            "reflected rotation",
            file("1,0,0,0,1,0,0,0,1,0,0,0,-1"),
            improper,
        ),
        (
            "rotation scaled by two",
            file("1,0,0,0,2,0,0,0,2,0,0,0,2"),
            improper,
        ),
    ] {
        check(name, Some(error.to_string()), || {
            read_poses(input.as_slice()).err().map(|e| format!("{e:?}"))
        });
    }
}

#[test]
fn non_utf8_pose_row_is_an_io_error() {
    let mut input = b"timestamp_ns,x_m,y_m,z_m,r00,r01,r02,r10,r11,r12,r20,r21,r22\n".to_vec();
    input.push(0xff);
    check("non-UTF-8 row", true, || {
        matches!(read_poses(input.as_slice()), Err(TrajectoryError::Io(_)))
    });
}
