/// Why relative pose error could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpeError {
    ZeroInterval,
    EmptyPairs,
    NonFiniteInput,
    NonMonotonicTimestamp,
}

/// RMSE, per-pair translation and rotation residuals, and skipped pair count.
#[derive(Debug, Clone, PartialEq)]
pub struct RpeReport {
    pub translation_rmse: f64,
    pub rotation_rmse: f64,
    pub translation_residuals: Vec<f64>,
    pub rotation_residuals: Vec<f64>,
    pub skipped: usize,
}
