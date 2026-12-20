/// Why absolute trajectory error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AteError {
    EmptyMatch,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

/// RMSE, per-pose translation residuals, and unmatched sample count.
#[derive(Debug, Clone, PartialEq)]
pub struct AteReport {
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub discarded: usize,
}
