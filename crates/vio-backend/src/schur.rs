use crate::{DepthNormalBlock, NormalEquations};
use vio_math::{checked_sqrt, VioError};

impl<const N: usize> NormalEquations<N> {
    /// Eliminates independent inverse depths from the pose equations (H delta = -g).
    ///
    /// The input contains the full pose-pose Hessian and pose gradient, including
    /// contributions from observations of the depths. The cost remains the
    /// objective value at the linearization point. Pose increments remain in the
    /// right tangent. Use each original depth block to recover its increment.
    pub fn eliminate_depths(&self, depths: &[DepthNormalBlock<N>]) -> Result<Self, VioError> {
        let mut reduced = self.clone();
        for depth in depths {
            depth.validate()?;
            if depth.diagonal == 0.0 {
                continue;
            }
            // Scale both factors before multiplying to avoid squaring tiny couplings.
            let scale = checked_sqrt(depth.diagonal)?;
            let coupling = depth.coupling.map(|entry| entry / scale);
            let gradient = depth.gradient / scale;
            for ((row, entry), factor) in reduced
                .hessian
                .iter_mut()
                .zip(&mut reduced.gradient)
                .zip(coupling)
            {
                if factor == 0.0 {
                    continue;
                }
                *entry -= factor * gradient;
                for (value, column) in row.iter_mut().zip(coupling) {
                    *value -= factor * column;
                }
            }
        }
        let mut entries = reduced
            .gradient
            .iter()
            .chain(reduced.hessian.iter().flatten());
        if !reduced.cost.is_finite() || !entries.all(|entry| entry.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(reduced)
    }
}
