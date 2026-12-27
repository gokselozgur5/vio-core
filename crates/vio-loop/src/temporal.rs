//! Temporal consistency gate for loop candidates.
//!
//! A candidate is confirmed only after nearby queries keep naming nearby
//! keyframes. The score is ignored. Two candidates are tracked at a time, so one
//! unrelated candidate does not discard a persistent one.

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
    last_query: Option<u64>,
    evidence: [Option<Evidence>; 2],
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
            last_query: None,
            evidence: [None; 2],
        })
    }

    /// Adds one query and returns the candidate frame once it is confirmed.
    ///
    /// Evidence more than `max_query_gap` queries old is dropped. A candidate
    /// within `tolerance` of a remaining one advances its count, the higher one
    /// when both match. Any other candidate starts at 1 in a free slot, or
    /// replaces the lower count, the older query on a tie.
    /// A query without a candidate returns `None`
    /// and adds no evidence. A query frame id that is not higher than the
    /// previous one, with or without a candidate, is `InvalidParameter` and
    /// leaves the state unchanged.
    pub fn observe(
        &mut self,
        query_frame: u64,
        candidate: Option<Candidate>,
    ) -> Result<Option<u64>, VioError> {
        if self.last_query.is_some_and(|last| query_frame <= last) {
            return Err(VioError::InvalidParameter);
        }
        self.last_query = Some(query_frame);
        let Some(Candidate { frame, .. }) = candidate else {
            return Ok(None);
        };
        for slot in &mut self.evidence {
            slot.take_if(|e| query_frame - e.query > self.max_query_gap);
        }
        let slot = self.slot_for(frame);
        let count = match self.evidence[slot] {
            Some(e) if frame.abs_diff(e.frame) <= self.tolerance => e.count.saturating_add(1),
            _ => 1,
        };
        self.evidence[slot] = Some(Evidence {
            query: query_frame,
            frame,
            count,
        });
        Ok((count >= self.required).then_some(frame))
    }

    /// The matching slot with the higher count, else the slot to overwrite: an
    /// empty one, or the lower count with the older query on a tie.
    fn slot_for(&self, frame: u64) -> usize {
        let matching = (0..self.evidence.len())
            .filter_map(|i| self.evidence[i].map(|e| (i, e)))
            .filter(|(_, e)| frame.abs_diff(e.frame) <= self.tolerance)
            .max_by_key(|(_, e)| (e.count, e.query));
        if let Some((i, _)) = matching {
            return i;
        }
        // `None` orders before any `Some`, so an empty slot is taken first.
        let rank = |i: usize| self.evidence[i].map(|e| (e.count, e.query));
        usize::from(rank(1) < rank(0))
    }
}
