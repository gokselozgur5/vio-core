//! Explicit random state for reproducible sample selection.

/// Default seed for deterministic front-end replay.
pub const DEFAULT_SEED: u64 = 0x5649_4F5F_434F_5245;

/// XorShift64 with shifts (13, 7, 17).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XorShift64(u64);

impl XorShift64 {
    /// Initializes the generator. Zero selects the default nonzero seed.
    pub const fn new(seed: u64) -> Self {
        Self(if seed == 0 { DEFAULT_SEED } else { seed })
    }

    /// Advances the state and returns the next word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

impl Default for XorShift64 {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}
