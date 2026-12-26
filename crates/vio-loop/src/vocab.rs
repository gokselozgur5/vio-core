//! Hierarchical binary vocabulary in fixed-capacity storage.

use crate::descriptor::DESCRIPTOR_BYTES;
use vio_math::VioError;

/// Failure while training, writing or reading a vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainError {
    /// A bad parameter or malformed bytes.
    Invalid(VioError),
    /// More than `N` nodes, or an output slice that is too short.
    CapacityExceeded,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    centre: [u8; DESCRIPTOR_BYTES],
    level: usize,
    first_child: usize,
    children: usize,
    next: [u8; DESCRIPTOR_BYTES],
}

const EMPTY: Node = Node {
    centre: [0; DESCRIPTOR_BYTES],
    level: 0,
    first_child: 0,
    children: 0,
    next: [0; DESCRIPTOR_BYTES],
};

// Version 1 layout, integers little-endian u32: magic, version, descriptor
// width, node count, then centre, level, first child and child count per node.
const MAGIC: [u8; 4] = *b"VIOV";
const VERSION: u32 = 1;
const HEADER: usize = 16;
const STRIDE: usize = DESCRIPTOR_BYTES + 12;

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

    /// Writes the version 1 byte layout into `out` and returns its length.
    ///
    /// A shorter `out` is left untouched and reports `CapacityExceeded`.
    pub fn write(&self, out: &mut [u8]) -> Result<usize, TrainError> {
        let size = HEADER + self.len * STRIDE;
        let out = out.get_mut(..size).ok_or(TrainError::CapacityExceeded)?;
        let (header, body) = out.split_at_mut(HEADER);
        header[..4].copy_from_slice(&MAGIC);
        let width = DESCRIPTOR_BYTES as u32;
        put(&mut header[4..], &[VERSION, width, self.len as u32]);
        let records = body.as_chunks_mut::<STRIDE>().0;
        for (node, record) in self.nodes.iter().zip(records) {
            let (centre, fields) = record.split_at_mut(DESCRIPTOR_BYTES);
            centre.copy_from_slice(&node.centre);
            let values = [node.level, node.first_child, node.children];
            put(fields, &values.map(|value| value as u32));
        }
        Ok(size)
    }

    /// Reads a buffer holding exactly one version 1 vocabulary.
    ///
    /// A malformed buffer is an invalid parameter, and more than `N` nodes
    /// reports `CapacityExceeded`. The nodes must form one tree stored breadth
    /// first, so `query` on the result stays in bounds and terminates.
    pub fn read(bytes: &[u8]) -> Result<Self, TrainError> {
        let invalid = TrainError::Invalid(VioError::InvalidParameter);
        let width = DESCRIPTOR_BYTES as u32;
        if bytes.len() < HEADER
            || bytes[..4] != MAGIC
            || get(bytes, 4) != VERSION
            || get(bytes, 8) != width
        {
            return Err(invalid);
        }
        let len = get(bytes, 12) as usize;
        if len > N {
            return Err(TrainError::CapacityExceeded);
        }
        let body = &bytes[HEADER..];
        if len == 0 || len.checked_mul(STRIDE) != Some(body.len()) {
            return Err(invalid);
        }
        let mut tree = Self {
            nodes: [EMPTY; N],
            len,
        };
        // `train` appends children breadth first, so the child ranges follow
        // one another and `next` is where the following one must start.
        // Every node needs a parent before it is reached, so the loop can only
        // finish with `next == len`.
        let mut next = 1;
        for (index, record) in body.as_chunks::<STRIDE>().0.iter().enumerate() {
            let node = &mut tree.nodes[index];
            node.centre.copy_from_slice(&record[..DESCRIPTOR_BYTES]);
            let level = get(record, DESCRIPTOR_BYTES) as usize;
            node.first_child = get(record, DESCRIPTOR_BYTES + 4) as usize;
            node.children = get(record, DESCRIPTOR_BYTES + 8) as usize;
            let start = if node.children > 0 { next } else { 0 };
            // The parent has already stored the expected level in the node.
            if index >= next
                || level != node.level
                || node.first_child != start
                || node.children > len - next
            {
                return Err(invalid);
            }
            let end = next + node.children;
            for child in &mut tree.nodes[next..end] {
                child.level = level + 1;
            }
            next = end;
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
        while self.update_centres(parent, words) {}
        Ok(())
    }

    /// Runs one Lloyd iteration and reports whether any centre moved.
    ///
    /// The loop ends: a move lowers the total distance, or keeps it equal
    /// while clearing tied bits. A cluster without words keeps its centre.
    fn update_centres(&mut self, parent: usize, words: &[&[u8]]) -> bool {
        let first = self.nodes[parent].first_child;
        let end = first + self.nodes[parent].children;
        // Every new centre is computed before any old centre is replaced.
        for child in first..end {
            self.nodes[child].next = self.majority(parent, child, words);
        }
        let mut moved = false;
        for node in &mut self.nodes[first..end] {
            moved |= node.centre != node.next;
            node.centre = node.next;
        }
        moved
    }

    /// Bitwise majority of the words assigned to `child`; a tie clears the bit.
    fn majority(&self, parent: usize, child: usize, words: &[&[u8]]) -> [u8; DESCRIPTOR_BYTES] {
        let mut ones = [[0_usize; 8]; DESCRIPTOR_BYTES];
        let mut members = 0;
        for word in words.iter().filter(|word| self.reaches(parent, word)) {
            if self.nearest(parent, word) != child {
                continue;
            }
            members += 1;
            for (counts, byte) in ones.iter_mut().zip(word.iter()) {
                for (bit, count) in counts.iter_mut().enumerate() {
                    *count += usize::from((byte >> bit) & 1);
                }
            }
        }
        if members == 0 {
            return self.nodes[child].centre;
        }
        ones.map(|counts| {
            let set = |bit: &usize| counts[*bit] > members - counts[*bit];
            (0..8).filter(set).fold(0, |byte, bit| byte | (1 << bit))
        })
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

fn put(out: &mut [u8], values: &[u32]) {
    for (field, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        field.copy_from_slice(&value.to_le_bytes());
    }
}

fn get(bytes: &[u8], at: usize) -> u32 {
    let mut field = [0; 4];
    field.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(field)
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
