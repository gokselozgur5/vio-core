#![forbid(unsafe_code)]

use vio_cli::AlignError;
use vio_math::VioError;

#[test]
fn align_error_messages_are_exact() {
    let cases = [
        (AlignError::LengthMismatch, "the tracks differ in length"),
        (AlignError::TooFewPoses, "too few poses to align"),
        (AlignError::NonFiniteInput, "non-finite input"),
        (AlignError::Unobservable, "the alignment is not observable"),
        (
            AlignError::Rotation(VioError::SingularMatrix),
            "rotation failed: SingularMatrix",
        ),
    ];
    for (error, message) in cases {
        assert_eq!(
            Box::<dyn std::error::Error>::from(error).to_string(),
            message
        );
    }
}
