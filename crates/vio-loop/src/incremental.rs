//! A fixed-capacity posting list of visual words, updated one keyframe at a
//! time. [`Index::rank`] gives the result of `retrieve::rank` over the live
//! keyframes.

use crate::retrieve::{self, Candidate};
use vio_math::VioError;

/// Keyframes of `WORDS`-word histograms in at most `SLOTS` slots.
#[derive(Debug, Clone)]
pub struct Index<const WORDS: usize, const SLOTS: usize> {
    frames: [Option<u64>; SLOTS],
    /// Per word, the weight in each slot. A nonzero weight is a posting.
    postings: [[f32; SLOTS]; WORDS],
}

impl<const WORDS: usize, const SLOTS: usize> Default for Index<WORDS, SLOTS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const WORDS: usize, const SLOTS: usize> Index<WORDS, SLOTS> {
    pub const fn new() -> Self {
        Self {
            frames: [None; SLOTS],
            postings: [[0.0; SLOTS]; WORDS],
        }
    }

    /// Adds a keyframe. A live frame id, a full index or a length other than
    /// `WORDS` is `InvalidParameter`; weights are checked as `retrieve::rank`
    /// checks them. An error leaves the index unchanged.
    pub fn insert(&mut self, frame: u64, histogram: &[f32]) -> Result<(), VioError> {
        retrieve::rank(frame, histogram, &[], 0, &mut [])?;
        if histogram.len() != WORDS || self.slot(Some(frame)).is_some() {
            return Err(VioError::InvalidParameter);
        }
        let slot = self.slot(None).ok_or(VioError::InvalidParameter)?;
        self.frames[slot] = Some(frame);
        for (posting, &weight) in self.postings.iter_mut().zip(histogram) {
            posting[slot] = weight;
        }
        Ok(())
    }

    /// Removes a keyframe and its postings. A frame id that is not live is
    /// `InvalidParameter`.
    pub fn remove(&mut self, frame: u64) -> Result<(), VioError> {
        let slot = self.slot(Some(frame));
        let slot = slot.ok_or(VioError::InvalidParameter)?;
        self.frames[slot] = None;
        for posting in &mut self.postings {
            posting[slot] = 0.0;
        }
        Ok(())
    }

    /// `retrieve::rank` over the live keyframes, with the same arguments,
    /// errors, ordering and tie rule. Keyframes that share no word with the
    /// query are ranked too. The stack it needs does not grow with `WORDS`.
    pub fn rank(
        &self,
        query_frame: u64,
        query: &[f32],
        exclusion: u64,
        out: &mut [Candidate],
    ) -> Result<usize, VioError> {
        let query_sum = retrieve::total(query)?;
        if query.len() != WORDS && self.frames.iter().any(Option::is_some) {
            return Err(VioError::InvalidParameter);
        }
        // Both walks take the words in ascending order, as `retrieve::rank` does.
        let mut sums = [0.0; SLOTS];
        for posting in &self.postings {
            for (sum, &weight) in sums.iter_mut().zip(posting) {
                *sum += weight;
            }
        }
        let mut apart = [0.0; SLOTS];
        for (posting, &wanted) in self.postings.iter().zip(query) {
            for ((apart, &weight), &sum) in apart.iter_mut().zip(posting).zip(&sums) {
                *apart += retrieve::term(wanted, query_sum, weight, sum);
            }
        }
        let mut len = 0;
        for ((&frame, &sum), &apart) in self.frames.iter().zip(&sums).zip(&apart) {
            let Some(frame) = frame else { continue };
            if frame.abs_diff(query_frame) > exclusion {
                let score = retrieve::score(query_sum, sum, apart);
                len = retrieve::place(out, len, Candidate { frame, score });
            }
        }
        Ok(len)
    }

    fn slot(&self, frame: Option<u64>) -> Option<usize> {
        self.frames.iter().position(|&held| held == frame)
    }
}
