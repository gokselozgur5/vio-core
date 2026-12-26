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

    /// Adds one query and returns the candidate frame once it is confirmed.
    ///
    /// A candidate too far from the previous one, in query or candidate frame
    /// ids, restarts the count at 1. A query without a candidate returns `None`
    /// and adds no evidence. A query frame id lower than the previous one is
    /// `InvalidParameter` and leaves the state unchanged; a repeated id is
    /// counted as another observation.
    pub fn observe(
        &mut self,
        query_frame: u64,
        candidate: Option<Candidate>,
    ) -> Result<Option<u64>, VioError> {
        if query_frame < self.last_query {
            return Err(VioError::InvalidParameter);
        }
        self.last_query = query_frame;
        let Some(Candidate { frame, .. }) = candidate else {
            return Ok(None);
        };
        let count = match self.evidence {
            Some(e)
                if query_frame - e.query <= self.max_query_gap
                    && frame.abs_diff(e.frame) <= self.tolerance =>
            {
                e.count.saturating_add(1)
            }
            _ => 1,
        };
        self.evidence = Some(Evidence {
            query: query_frame,
            frame,
            count,
        });
        Ok((count >= self.required).then_some(frame))
    }
}
