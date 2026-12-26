//! Temporal consistency gate for loop candidates.
//!
//! A candidate is confirmed only after nearby queries keep naming nearby
//! keyframes. The score is ignored. One candidate is tracked at a time.

use crate::retrieve::Candidate;
use vio_math::VioError;

#[derive(Debug, Clone, Copy)]
struct Evidence {
    query: u64,
    frame: u64,
    count: u32,
}

/// Fixed-size state of the gate.
#[derive(Debug, Clone, Copy)]
pub struct TemporalGate {
    required: u32,
    max_query_gap: u64,
    tolerance: u64,
    last_query: u64,
    evidence: Option<Evidence>,
}

impl TemporalGate {
    /// `required` observations confirm a candidate; zero is `InvalidParameter`.
    /// Successive observations may be at most `max_query_gap` query frame ids
    /// and `tolerance` candidate frame ids apart.
    pub fn new(required: u32, max_query_gap: u64, tolerance: u64) -> Result<Self, VioError> {
        if required == 0 {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            required,
            max_query_gap,
            tolerance,
            last_query: 0,
            evidence: None,
        })
    }
}
