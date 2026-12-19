use vio_math::{EstimatorScalar, Scalar};

use crate::{FrameHandle, NavigationState};

/// Errors from fixed-capacity window operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    Full,
}

/// An allocation-free window with explicit insertion and removal.
pub struct KeyframeWindow<const N: usize, T: Scalar = EstimatorScalar> {
    states: [Option<NavigationState<T>>; N],
    generations: [Option<u64>; N],
}

impl<const N: usize, T: Scalar> KeyframeWindow<N, T> {
    /// Creates an empty window.
    pub const fn new() -> Self {
        Self {
            states: [None; N],
            generations: [Some(0); N],
        }
    }

    /// Inserts a frame into a vacant slot or returns an error at capacity.
    pub fn insert(&mut self, state: NavigationState<T>) -> Result<FrameHandle, WindowError> {
        for (slot, (entry, generation)) in self.states.iter_mut().zip(self.generations).enumerate()
        {
            if let (None, Some(generation)) = (&*entry, generation) {
                *entry = Some(state);
                return Ok(FrameHandle { slot, generation });
            }
        }
        Err(WindowError::Full)
    }
}
