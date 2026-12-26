/// Why the ground truth mask could not be computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruthMaskError {
    NonMonotonicTimestamp,
}

/// Consecutive estimate pairs backed by ground truth, with coverage counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruthMaskReport {
    /// Pairs of consecutive estimate indices inside one reference island.
    pub pairs: Vec<(usize, usize)>,
    /// Estimates inside any island.
    pub covered_estimates: usize,
    pub total_estimates: usize,
}

