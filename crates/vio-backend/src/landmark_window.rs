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

    /// Inserts a landmark into a vacant slot or returns an error.
    pub fn insert(
        &mut self,
        landmark: InverseDepthLandmark,
    ) -> Result<LandmarkHandle, LandmarkError> {
        for (slot, (entry, generation)) in self
            .landmarks
            .iter_mut()
            .zip(self.generations.iter().copied())
            .enumerate()
        {
            if let (None, Some(generation)) = (&*entry, generation) {
                *entry = Some(landmark);
                return Ok(LandmarkHandle { slot, generation });
            }
        }
        Err(LandmarkError::Full)
    }

    /// Returns the resident landmark identified by a live handle.
    pub fn get(&self, handle: LandmarkHandle) -> Result<&InverseDepthLandmark, LandmarkError> {
        self.live_slot(handle)?;
        self.landmarks[handle.slot]
            .as_ref()
            .ok_or(LandmarkError::StaleHandle)
    }

    /// Removes a landmark and invalidates its handle. Exhausted slots are retired.
    pub fn remove(
        &mut self,
        handle: LandmarkHandle,
    ) -> Result<InverseDepthLandmark, LandmarkError> {
        self.live_slot(handle)?;
        let landmark = self.landmarks[handle.slot]
            .take()
            .ok_or(LandmarkError::StaleHandle)?;
        self.generations[handle.slot] = handle.generation.checked_add(1);
        Ok(landmark)
    }

    fn live_slot(&self, handle: LandmarkHandle) -> Result<(), LandmarkError> {
        if self.generations.get(handle.slot) == Some(&Some(handle.generation)) {
            Ok(())
        } else {
            Err(LandmarkError::StaleHandle)
        }
    }
}

impl<const N: usize> Default for LandmarkWindow<N> {
    fn default() -> Self {
        Self::new()
    }
}
