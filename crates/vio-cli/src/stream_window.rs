use super::StreamError;

pub(super) struct StreamState {
    limit: usize,
    resident: usize,
    pub(super) peak_resident: usize,
}

impl StreamState {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            resident: 0,
            peak_resident: 0,
        }
    }

    pub(super) fn retain(&mut self) -> Result<(), StreamError> {
        self.resident += 1;
        self.peak_resident = self.peak_resident.max(self.resident);
        if self.resident > self.limit {
            Err(StreamError::ResidentLimit { limit: self.limit })
        } else {
            Ok(())
        }
    }

    pub(super) fn release(&mut self) {
        self.resident = self.resident.saturating_sub(1);
    }
}
