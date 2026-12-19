//! Deterministic robust estimation from ordered, calibrated bearing matches.

pub use crate::sampling::{XorShift64, DEFAULT_SEED};
use vio_math::VioError;

/// Bounds the search and sets the inclusive absolute residual threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    pub iterations: usize,
    pub threshold: f64,
}

/// Failure to estimate a model or accommodate its inlier mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RansacError {
    InvalidInput(VioError),
    InsufficientMatches,
    InsufficientCapacity,
    NoConsensus,
}

/// Highest-consensus model and its position in the deterministic search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacResult<M> {
    pub model: M,
    pub inlier_count: usize,
    /// Zero-based draw index, including degenerate draws.
    pub iteration: usize,
    /// Zero-based index in the minimal solver's candidate order.
    pub candidate: usize,
}
