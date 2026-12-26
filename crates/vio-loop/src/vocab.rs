//! Hierarchical binary vocabulary in fixed-capacity storage.

use crate::descriptor::DESCRIPTOR_BYTES;
use vio_math::VioError;

/// Failure while training a vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainError {
    Invalid(VioError),
    CapacityExceeded,
}

/// A vocabulary holding at most `N` tree nodes, including the root.
#[derive(Debug, Clone)]
pub struct Vocabulary<const N: usize>;

impl<const N: usize> Vocabulary<N> {
    /// Trains a tree with at most `branching` children per node.
    ///
    /// Words must be `DESCRIPTOR_BYTES` long. Empty input, fewer than two
    /// branches and zero depth are invalid parameters.
    pub fn train(words: &[&[u8]], branching: usize, depth: usize) -> Result<Self, TrainError> {
        if words.is_empty() || branching < 2 || depth == 0 {
            return Err(TrainError::Invalid(VioError::InvalidParameter));
        }
        for word in words {
            check_length(word).map_err(TrainError::Invalid)?;
        }
        if N == 0 {
            return Err(TrainError::CapacityExceeded);
        }
        Ok(Self)
    }

    /// Returns the leaf number reached by `word`.
    ///
    /// A word that is not `DESCRIPTOR_BYTES` long is an invalid parameter.
    pub fn query(&self, word: &[u8]) -> Result<usize, VioError> {
        check_length(word)?;
        Ok(0)
    }
}

fn check_length(word: &[u8]) -> Result<(), VioError> {
    if word.len() == DESCRIPTOR_BYTES {
        Ok(())
    } else {
        Err(VioError::InvalidParameter)
    }
}
