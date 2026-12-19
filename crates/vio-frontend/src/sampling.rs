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

/// Draws distinct indices in ascending order using exactly N random words.
///
/// The caller must ensure that the population contains at least N items.
pub(super) fn sample<const N: usize>(rng: &mut XorShift64, population: usize) -> [usize; N] {
    let mut indices = [0; N];
    for used in 0..N {
        // Select a rank among the remaining indices, then skip occupied slots.
        let remaining = (population - used) as u128;
        let mut index = ((u128::from(rng.next_u64()) * remaining) >> 64) as usize;
        for &occupied in &indices[..used] {
            if occupied > index {
                break;
            }
            index += 1;
        }
        let position = indices[..used].partition_point(|&occupied| occupied < index);
        indices.copy_within(position..used, position + 1);
        indices[position] = index;
    }
    indices
}
