use vio_math::VioError;

fn classify(error: VioError) -> &'static str {
    match error {
        VioError::NonFiniteInput => "non-finite input",
        VioError::SingularMatrix => "singular matrix",
        VioError::InvalidParameter => "invalid parameter",
        VioError::InvalidProjection => "invalid projection",
        VioError::InvalidImuSample => "invalid IMU sample",
        VioError::NonMonotonicTimestamp => "non-monotonic timestamp",
        VioError::ConvergenceFailure => "convergence failure",
    }
}

#[test]
fn distinguishes_all_public_error_categories() {
    let cases = [
        (VioError::NonFiniteInput, "non-finite input"),
        (VioError::SingularMatrix, "singular matrix"),
        (VioError::InvalidParameter, "invalid parameter"),
        (VioError::InvalidProjection, "invalid projection"),
        (VioError::InvalidImuSample, "invalid IMU sample"),
        (VioError::NonMonotonicTimestamp, "non-monotonic timestamp"),
        (VioError::ConvergenceFailure, "convergence failure"),
    ];
    for (error, category) in cases {
        assert_eq!(classify(error), category);
    }
}
