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
    level: usize,
    first_child: usize,
    children: usize,
}

const EMPTY: Node = Node {
    centre: [0; DESCRIPTOR_BYTES],
    level: 0,
    first_child: 0,
    children: 0,
};

/// A vocabulary holding at most `N` tree nodes, including the root.
#[derive(Debug, Clone)]
pub struct Vocabulary<const N: usize> {
    nodes: [Node; N],
    len: usize,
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
        let mut tree = Self {
            nodes: [EMPTY; N],
            len: 1,
        };
        // Children are appended, so this visits the tree breadth first.
        let mut parent = 0;
        while parent < tree.len {
            if tree.nodes[parent].level < depth {
                tree.split(parent, words, branching)?;
            }
            parent += 1;
        }
        Ok(tree)
    }

    /// Adds one child per distinct word, up to `branching`, in input order.
    fn split(
        &mut self,
        parent: usize,
        words: &[&[u8]],
        branching: usize,
    ) -> Result<(), TrainError> {
        let mut members = words.iter().filter(|word| self.reaches(parent, word));
        let first = members.next();
        // A single distinct word cannot be divided, so the node stays a leaf.
        if members.all(|word| Some(word) == first) {
            return Ok(());
        }
        let first_child = self.len;
        let level = self.nodes[parent].level + 1;
        for word in words {
            if !self.reaches(parent, word) {
                continue;
            }
            let known = self.nodes[first_child..self.len]
                .iter()
                .any(|node| node.centre == **word);
            if known || self.len - first_child == branching {
                continue;
            }
            let node = self.nodes.get_mut(self.len);
            let node = node.ok_or(TrainError::CapacityExceeded)?;
            node.centre.copy_from_slice(word);
            node.level = level;
            self.len += 1;
        }
        self.nodes[parent].first_child = first_child;
        self.nodes[parent].children = self.len - first_child;
        Ok(())
    }

    fn reaches(&self, target: usize, word: &[u8]) -> bool {
        let mut node = 0;
        while node != target && self.nodes[node].children > 0 {
            node = self.nearest(node, word);
        }
        node == target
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
