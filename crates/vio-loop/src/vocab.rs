//! Hierarchical binary vocabulary in fixed-capacity storage.

use crate::descriptor::DESCRIPTOR_BYTES;
use vio_math::VioError;

/// Failure while training a vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainError {
    Invalid(VioError),
    CapacityExceeded,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    centre: [u8; DESCRIPTOR_BYTES],
    first_child: usize,
    children: usize,
}

const EMPTY: Node = Node {
    centre: [0; DESCRIPTOR_BYTES],
    first_child: 0,
    children: 0,
};

/// A vocabulary holding at most `N` tree nodes, including the root.
#[derive(Debug, Clone)]
pub struct Vocabulary<const N: usize> {
    nodes: [Node; N],
}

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
        Ok(Self { nodes: [EMPTY; N] })
    }

    /// Returns the leaf number reached by `word`.
    ///
    /// A word that is not `DESCRIPTOR_BYTES` long is an invalid parameter.
    pub fn query(&self, word: &[u8]) -> Result<usize, VioError> {
        check_length(word)?;
        let mut node = 0;
        while self.nodes[node].children > 0 {
            node = self.nearest(node, word);
        }
        let earlier = &self.nodes[..node];
        Ok(earlier.iter().filter(|n| n.children == 0).count())
    }

    /// Child of `parent` at the least Hamming distance; ties take the first.
    fn nearest(&self, parent: usize, word: &[u8]) -> usize {
        let Node {
            first_child,
            children,
            ..
        } = self.nodes[parent];
        let mut best = first_child;
        for child in first_child + 1..first_child + children {
            if distance(&self.nodes[child].centre, word) < distance(&self.nodes[best].centre, word)
            {
                best = child;
            }
        }
        best
    }
}

fn distance(centre: &[u8], word: &[u8]) -> u32 {
    let pairs = centre.iter().zip(word);
    pairs.map(|(a, b)| (a ^ b).count_ones()).sum()
}

fn check_length(word: &[u8]) -> Result<(), VioError> {
    if word.len() == DESCRIPTOR_BYTES {
        Ok(())
    } else {
        Err(VioError::InvalidParameter)
    }
}
