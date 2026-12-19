use crate::KeyframeWindow as Window;
use crate::{fej::reference_delta, FrameHandle, NavigationState, NormalEquations, WindowError};

/// A dense quadratic on `K` retained frames with `N = 15 * K` coordinates.
/// Frame order and first-estimate references stay fixed for its lifetime.
#[derive(Debug, Clone)]
pub struct DensePrior<const N: usize, const K: usize> {
    frames: [FrameHandle; K],
    references: [NavigationState<f64>; K],
    quadratic: NormalEquations<N>,
}

impl<const N: usize, const K: usize> DensePrior<N, K> {
    /// Retained handles in quadratic column order.
    pub fn frames(&self) -> &[FrameHandle; K] {
        &self.frames
    }

    /// Evaluates the prior at the live states in the window that issued its handles.
    pub fn cost<const W: usize>(&self, window: &Window<W, f64>) -> Result<f64, WindowError> {
        self.quadratic
            .quadratic_cost(&self.offset(window)?)
            .map_err(WindowError::Numerical)
    }

    fn offset<const W: usize>(&self, window: &Window<W, f64>) -> Result<[f64; N], WindowError> {
        let mut delta = [0.0; N];
        for ((block, &frame), reference) in delta
            .as_chunks_mut::<15>()
            .0
            .iter_mut()
            .zip(&self.frames)
            .zip(&self.references)
        {
            *block =
                reference_delta(reference, window.get(frame)?).map_err(WindowError::Numerical)?;
        }
        Ok(delta)
    }
}
