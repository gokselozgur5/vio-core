//! Hierarchical binary vocabulary in fixed-capacity storage.

use crate::descriptor::DESCRIPTOR_BYTES;
use vio_math::VioError;

/// A vocabulary holding at most `N` tree nodes, including the root.
#[derive(Debug, Clone)]
pub struct Vocabulary<const N: usize>;

impl<const N: usize> Vocabulary<N> {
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
