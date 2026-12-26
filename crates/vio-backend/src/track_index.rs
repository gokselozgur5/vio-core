use crate::{FrameHandle, LandmarkHandle};

/// Errors from fixed-capacity track index operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackError {
    Full,
    StaleHandle,
}

#[derive(Clone, Copy)]
struct Row<const M: usize> {
    generation: Option<u64>,
    landmarks: [Option<LandmarkHandle>; M],
}

/// Landmarks observed from each of `N` frame slots, at most `M` per frame.
#[derive(Clone)]
pub struct TrackIndex<const N: usize, const M: usize> {
    rows: [Row<M>; N],
}

impl<const N: usize, const M: usize> TrackIndex<N, M> {
    /// Creates an empty index.
    pub const fn new() -> Self {
        let row = Row {
            generation: Some(0),
            landmarks: [None; M],
        };
        Self { rows: [row; N] }
    }

    /// Returns the number of stored observations.
    pub fn len(&self) -> usize {
        let entries = self.rows.iter().flat_map(|row| &row.landmarks);
        entries.flatten().count()
    }

    /// Returns true when no observation is stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<const N: usize, const M: usize> Default for TrackIndex<N, M> {
    fn default() -> Self {
        Self::new()
    }
}
