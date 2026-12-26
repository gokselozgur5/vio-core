use crate::{FrameHandle, LandmarkHandle};

/// Errors from fixed-capacity track index operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackError {
    /// The frame slot or the per-frame observation capacity is exceeded.
    Full,
    StaleHandle,
    Duplicate,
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

    /// Records that a frame observes a landmark.
    ///
    /// A newer handle for the same slot replaces the previous frame and drops its observations.
    pub fn insert(
        &mut self,
        frame: FrameHandle,
        landmark: LandmarkHandle,
    ) -> Result<(), TrackError> {
        let row = self.rows.get_mut(frame.slot).ok_or(TrackError::Full)?;
        let current = row.generation.filter(|&known| known <= frame.generation);
        if current.ok_or(TrackError::StaleHandle)? < frame.generation {
            row.generation = Some(frame.generation);
            row.landmarks = [None; M];
        }
        if row.landmarks.contains(&Some(landmark)) {
            return Err(TrackError::Duplicate);
        }
        let vacant = row.landmarks.iter_mut().find(|entry| entry.is_none());
        *vacant.ok_or(TrackError::Full)? = Some(landmark);
        Ok(())
    }

    /// Lists the landmarks of a frame in insertion order.
    pub fn observations(
        &self,
        frame: FrameHandle,
    ) -> Result<impl Iterator<Item = LandmarkHandle> + '_, TrackError> {
        let row = self.rows.get(frame.slot).ok_or(TrackError::Full)?;
        let current = row.generation.filter(|&known| known <= frame.generation);
        let same = current.ok_or(TrackError::StaleHandle)? == frame.generation;
        let resident = if same { M } else { 0 };
        Ok(row.landmarks[..resident].iter().flatten().copied())
    }

    /// Drops the observations of a removed frame and rejects its handle afterwards.
    pub fn remove_frame(&mut self, frame: FrameHandle) -> Result<(), TrackError> {
        let row = self.rows.get_mut(frame.slot).ok_or(TrackError::Full)?;
        let current = row.generation.filter(|&known| known <= frame.generation);
        current.ok_or(TrackError::StaleHandle)?;
        row.generation = frame.generation.checked_add(1);
        row.landmarks = [None; M];
        Ok(())
    }

    /// Drops every observation of a removed landmark and returns how many were cleared.
    ///
    /// The remaining observations of each frame keep their insertion order.
    pub fn remove_landmark(&mut self, landmark: LandmarkHandle) -> usize {
        let mut removed = 0;
        for row in &mut self.rows {
            let mut entries = row.landmarks.iter();
            if let Some(position) = entries.position(|&entry| entry == Some(landmark)) {
                row.landmarks[position] = None;
                row.landmarks[position..].rotate_left(1);
                removed += 1;
            }
        }
        removed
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
