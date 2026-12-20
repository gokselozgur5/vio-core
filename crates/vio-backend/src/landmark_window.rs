use crate::InverseDepthLandmark;

/// Errors from fixed-capacity landmark window operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LandmarkError {
    Full,
    StaleHandle,
}

/// Identifies a landmark in the window that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LandmarkHandle {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
}

/// An allocation-free landmark window with explicit insertion and removal.
#[derive(Clone)]
pub struct LandmarkWindow<const N: usize> {
    landmarks: [Option<InverseDepthLandmark>; N],
    generations: [Option<u64>; N],
}

impl<const N: usize> LandmarkWindow<N> {
    /// Creates an empty landmark window.
    pub const fn new() -> Self {
        Self {
            landmarks: [None; N],
            generations: [Some(0); N],
        }
    }
}

impl<const N: usize> Default for LandmarkWindow<N> {
    fn default() -> Self {
        Self::new()
    }
}
