//! Fixed-capacity track bookkeeping with identities that outlive slot reuse.

/// Identity of one track, never issued twice by the same table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackId(u64);

impl TrackId {
    pub fn value(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Track {
    id: TrackId,
    age: u32,
    position: (f64, f64),
}

impl Track {
    pub fn id(&self) -> TrackId {
        self.id
    }

    /// Number of frame advances since the track was inserted.
    pub fn age(&self) -> u32 {
        self.age
    }

    pub fn position(&self) -> (f64, f64) {
        self.position
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackTableError {
    Full,
    NonFinitePosition,
    IdentifiersExhausted,
    /// The track was removed or was never issued by this table.
    UnknownTrack(TrackId),
}

fn finite(position: (f64, f64)) -> Result<(f64, f64), TrackTableError> {
    if position.0.is_finite() && position.1.is_finite() {
        Ok(position)
    } else {
        Err(TrackTableError::NonFinitePosition)
    }
}

/// Up to `N` live tracks. A freed slot is reused, its identity is not.
#[derive(Debug, Clone)]
pub struct TrackTable<const N: usize> {
    slots: [Option<Track>; N],
    next_id: u64,
}

impl<const N: usize> Default for TrackTable<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> TrackTable<N> {
    pub fn new() -> Self {
        Self {
            slots: [None; N],
            next_id: 0,
        }
    }

    /// Starts a track of age zero in the first free slot.
    pub fn insert(&mut self, position: (f64, f64)) -> Result<TrackId, TrackTableError> {
        let position = finite(position)?;
        let slot = self.slots.iter_mut().find(|slot| slot.is_none());
        let slot = slot.ok_or(TrackTableError::Full)?;
        let next_id = self.next_id.checked_add(1);
        let next_id = next_id.ok_or(TrackTableError::IdentifiersExhausted)?;
        let id = TrackId(self.next_id);
        *slot = Some(Track {
            id,
            age: 0,
            position,
        });
        self.next_id = next_id;
        Ok(id)
    }

    /// Live tracks in slot order, which is not identity order after reuse.
    pub fn tracks(&self) -> impl Iterator<Item = &Track> {
        self.slots.iter().flatten()
    }

    /// Moves to the next frame and ages every live track by one, including
    /// tracks inserted since the previous advance. Ages saturate.
    pub fn advance(&mut self) {
        for track in self.slots.iter_mut().flatten() {
            track.age = track.age.saturating_add(1);
        }
    }

    pub fn remove(&mut self, id: TrackId) -> Result<(), TrackTableError> {
        let slot = self
            .slots
            .iter_mut()
            .find(|slot| slot.is_some_and(|track| track.id == id));
        *slot.ok_or(TrackTableError::UnknownTrack(id))? = None;
        Ok(())
    }

    pub fn get(&self, id: TrackId) -> Option<&Track> {
        self.tracks().find(|track| track.id == id)
    }

    /// Records where a live track was seen. Errors leave the table untouched.
    pub fn observe(&mut self, id: TrackId, position: (f64, f64)) -> Result<(), TrackTableError> {
        let mut tracks = self.slots.iter_mut().flatten();
        let track = tracks.find(|track| track.id == id);
        let track = track.ok_or(TrackTableError::UnknownTrack(id))?;
        track.position = finite(position)?;
        Ok(())
    }
}
