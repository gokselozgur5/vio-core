#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VioError {
    NonFiniteInput,
    SingularMatrix,
    InvalidParameter,
    InvalidProjection,
    InvalidImuSample,
    NonMonotonicTimestamp,
    ConvergenceFailure,
}
