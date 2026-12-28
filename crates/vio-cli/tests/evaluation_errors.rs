#![forbid(unsafe_code)]

use vio_cli::{AlignError, AteError, RpeError};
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

#[test]
fn ate_error_messages_are_exact() {
    let cases = [
        (AteError::EmptyMatch, "no timestamps match"),
        (AteError::NonFiniteInput, "non-finite input"),
        (
            AteError::NonMonotonicTimestamp,
            "timestamps do not increase",
        ),
        (
            AteError::Alignment(AlignError::TooFewPoses),
            "alignment failed: too few poses to align",
        ),
    ];
    for (error, message) in cases {
        assert_eq!(
            Box::<dyn std::error::Error>::from(error).to_string(),
            message
        );
    }
}

#[test]
fn rpe_error_messages_are_exact() {
    let cases = [
        (RpeError::ZeroInterval, "the interval is not positive"),
        (RpeError::EmptyPairs, "no pose pairs at the interval"),
        (RpeError::NonFiniteInput, "non-finite input"),
        (
            RpeError::NonMonotonicTimestamp,
            "timestamps do not increase",
        ),
    ];
    for (error, message) in cases {
        assert_eq!(
            Box::<dyn std::error::Error>::from(error).to_string(),
            message
        );
    }
}
