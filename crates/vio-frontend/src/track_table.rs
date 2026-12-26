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

    pub fn position(&self) -> (f64, f64) {
        self.position
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackTableError {
    Full,
    NonFinitePosition,
    IdentifiersExhausted,
}
