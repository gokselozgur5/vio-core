use crate::DepthNormalBlock;
use vio_math::VioError;

/// Pose entries that eliminating up to `L` inverse depths couples together.
///
/// The pattern is structural and excludes the pose-pose Hessian itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElimAdjacency<const N: usize, const L: usize> {
    supports: [[bool; N]; L],
    landmarks: usize,
    fill: [[bool; N]; N],
}

// A zero pivot is skipped by elimination, so it couples nothing.
fn support<const N: usize>(block: &DepthNormalBlock<N>) -> [bool; N] {
    block.coupling.map(|v| block.diagonal != 0.0 && v != 0.0)
}

impl<const N: usize, const L: usize> ElimAdjacency<N, L> {
    /// Rejects more than `L` blocks as `InvalidParameter`, and any invalid block.
    pub fn build(blocks: &[DepthNormalBlock<N>]) -> Result<Self, VioError> {
        if blocks.len() > L {
            return Err(VioError::InvalidParameter);
        }
        let mut supports = [[false; N]; L];
        let mut fill = [[false; N]; N];
        for (mask, block) in supports.iter_mut().zip(blocks) {
            block.validate()?;
            *mask = support(block);
            for (row, &a) in fill.iter_mut().zip(mask.iter()) {
                for (entry, &b) in row.iter_mut().zip(mask.iter()) {
                    *entry |= a && b;
                }
            }
        }
        Ok(Self {
            supports,
            landmarks: blocks.len(),
            fill,
        })
    }

    /// Returns `false` for indices outside `N`.
    pub fn populated(&self, i: usize, j: usize) -> bool {
        self.fill.get(i).and_then(|row| row.get(j)) == Some(&true)
    }

    /// Whether the landmark count and every coupling support are unchanged.
    ///
    /// Numeric values are not compared or validated.
    pub fn is_current(&self, blocks: &[DepthNormalBlock<N>]) -> bool {
        let mut pairs = self.supports.iter().zip(blocks);
        blocks.len() == self.landmarks && pairs.all(|(mask, block)| *mask == support(block))
    }
}
