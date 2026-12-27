use vio_math::{EstimatorScalar, Scalar, VioError};

use crate::{state::KEYFRAME_STATE_DIM, FrameHandle, NavigationState};

/// Errors from fixed-capacity window operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    Full,
    StaleHandle,
    Numerical(VioError),
}

/// An allocation-free window with explicit insertion and removal.
#[derive(Clone)]
pub struct KeyframeWindow<const N: usize, T: Scalar = EstimatorScalar> {
    states: [Option<NavigationState<T>>; N],
    generations: [Option<u64>; N],
    first_estimates: [Option<NavigationState<T>>; N],
}

impl<const N: usize, T: Scalar> KeyframeWindow<N, T> {
    /// Creates an empty window.
    pub const fn new() -> Self {
        Self {
            states: [None; N],
            generations: [Some(0); N],
            first_estimates: [None; N],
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
                self.first_estimates[slot] = Some(state);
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

    /// Returns the immutable insertion estimate of a live frame.
    pub fn first_estimate(&self, handle: FrameHandle) -> Result<&NavigationState<T>, WindowError> {
        self.live_slot(handle)?;
        self.first_estimates[handle.slot]
            .as_ref()
            .ok_or(WindowError::StaleHandle)
    }

    /// Removes a frame and invalidates its handle. Exhausted slots are retired.
    pub fn remove(&mut self, handle: FrameHandle) -> Result<NavigationState<T>, WindowError> {
        self.live_slot(handle)?;
        let state = self.states[handle.slot]
            .take()
            .ok_or(WindowError::StaleHandle)?;
        self.first_estimates[handle.slot] = None;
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

impl<const N: usize> KeyframeWindow<N, f64> {
    pub(crate) fn validate_selection(
        &self,
        frames: &[FrameHandle],
        dimension: usize,
    ) -> Result<(), WindowError> {
        if frames.is_empty() || frames.len().checked_mul(KEYFRAME_STATE_DIM) != Some(dimension) {
            return Err(WindowError::Numerical(VioError::InvalidParameter));
        }
        for (index, &frame) in frames.iter().enumerate() {
            self.get(frame)?;
            if frames[..index].contains(&frame) {
                return Err(WindowError::Numerical(VioError::InvalidParameter));
            }
        }
        Ok(())
    }

    pub(crate) fn candidate(
        &self,
        frames: &[FrameHandle],
        delta: &[f64],
    ) -> Result<Self, WindowError> {
        let mut candidate = self.clone();
        for (&frame, increment) in frames.iter().zip(delta.as_chunks::<KEYFRAME_STATE_DIM>().0) {
            candidate.apply_increment(frame, increment)?;
        }
        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use vio_math::{Se3, Vec3};

    use super::*;

    #[test]
    fn exhausted_generation_retires_only_its_slot() {
        let state = NavigationState {
            pose: Se3::identity(),
            velocity: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            accel_bias: Vec3::zeros(),
        };
        let mut window = KeyframeWindow::<2>::new();
        window.generations[0] = Some(u64::MAX);
        let exhausted = window.insert(state).unwrap();
        let resident = window.insert(state).unwrap();

        assert_eq!(window.remove(exhausted), Ok(state));
        assert_eq!(window.get(exhausted), Err(WindowError::StaleHandle));
        assert_eq!(window.insert(state), Err(WindowError::Full));
        assert_eq!(window.get(resident), Ok(&state));
        assert_eq!(window.remove(resident), Ok(state));
        let reused = window.insert(state).unwrap();
        assert_eq!(window.get(reused), Ok(&state));
        assert_eq!(window.get(exhausted), Err(WindowError::StaleHandle));
    }
}
