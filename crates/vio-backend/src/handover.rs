use crate::{DynamicEstimate, StationaryEstimate};

/// A successful visual-inertial initialization selected from an observation history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitializationEvent {
    Stationary(StationaryEstimate),
    Dynamic(DynamicEstimate),
}

/// Remembers the first valid initialization mode.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InitializationHandover {
    event: Option<InitializationEvent>,
}

impl InitializationHandover {
    pub const fn new() -> Self {
        Self { event: None }
    }

    /// Returns the selected initialization, if one has already been accepted.
    pub const fn event(&self) -> Option<InitializationEvent> {
        self.event
    }
}
