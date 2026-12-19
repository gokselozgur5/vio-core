use vio_math::{EstimatorScalar, Scalar, VioError};

use crate::{FrameHandle, NavigationState};

/// Errors from fixed-capacity window operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    Full,
    StaleHandle,
    Numerical(VioError),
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

    /// Inserts a finite state into a vacant slot or returns an error.
    pub fn insert(&mut self, state: NavigationState<T>) -> Result<FrameHandle, WindowError> {
        state.validate().map_err(WindowError::Numerical)?;
        for (slot, (entry, generation)) in self
            .states
            .iter_mut()
            .zip(self.generations.iter().copied())
            .enumerate()
        {
            if let (None, Some(generation)) = (&*entry, generation) {
                *entry = Some(state);
                return Ok(FrameHandle { slot, generation });
            }
        }
        Err(WindowError::Full)
    }

    /// Returns the resident state identified by a live handle.
    pub fn get(&self, handle: FrameHandle) -> Result<&NavigationState<T>, WindowError> {
        self.live_slot(handle)?;
        self.states[handle.slot]
            .as_ref()
            .ok_or(WindowError::StaleHandle)
    }

    /// Removes a frame and invalidates its handle. Exhausted slots are retired.
    pub fn remove(&mut self, handle: FrameHandle) -> Result<NavigationState<T>, WindowError> {
        self.live_slot(handle)?;
        let state = self.states[handle.slot]
            .take()
            .ok_or(WindowError::StaleHandle)?;
        self.generations[handle.slot] = handle.generation.checked_add(1);
        Ok(state)
    }

    pub(crate) fn get_mut(
        &mut self,
        handle: FrameHandle,
    ) -> Result<&mut NavigationState<T>, WindowError> {
        self.live_slot(handle)?;
        self.states[handle.slot]
            .as_mut()
            .ok_or(WindowError::StaleHandle)
    }

    fn live_slot(&self, handle: FrameHandle) -> Result<(), WindowError> {
        if self.generations.get(handle.slot) == Some(&Some(handle.generation)) {
            Ok(())
        } else {
            Err(WindowError::StaleHandle)
        }
    }
}

impl<const N: usize, T: Scalar> Default for KeyframeWindow<N, T> {
    fn default() -> Self {
        Self::new()
    }
}
