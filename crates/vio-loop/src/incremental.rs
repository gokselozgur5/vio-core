//! A fixed-capacity posting list of visual words, updated one keyframe at a
//! time. [`Index::rank`] gives the result of `retrieve::rank` over the live
//! keyframes.

use crate::retrieve::{self, Candidate, Keyframe};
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
    /// query are ranked too. The live histograms are gathered on the stack.
    pub fn rank(
        &self,
        query_frame: u64,
        query: &[f32],
        exclusion: u64,
        out: &mut [Candidate],
    ) -> Result<usize, VioError> {
        let mut histograms = [[0.0; WORDS]; SLOTS];
        for (word, posting) in self.postings.iter().enumerate() {
            for (histogram, &weight) in histograms.iter_mut().zip(posting) {
                histogram[word] = weight;
            }
        }
        let mut live = [Keyframe {
            frame: 0,
            histogram: &[],
        }; SLOTS];
        let mut len = 0;
        for (&frame, histogram) in self.frames.iter().zip(&histograms) {
            if let Some(frame) = frame {
                live[len] = Keyframe { frame, histogram };
                len += 1;
            }
        }
        retrieve::rank(query_frame, query, &live[..len], exclusion, out)
    }

    fn slot(&self, frame: Option<u64>) -> Option<usize> {
        self.frames.iter().position(|&held| held == frame)
    }
}
