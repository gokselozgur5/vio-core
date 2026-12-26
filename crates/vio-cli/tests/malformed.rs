#![forbid(unsafe_code)]

use std::fmt::Debug;
use std::panic::catch_unwind;
use vio_cli::{parse_imu, RecordError};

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
    use RecordError::{ExtraField, InvalidNumber, MissingField};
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
    ] {
        check(name, Some(error), || parse_imu(payload).err());
    }
}
