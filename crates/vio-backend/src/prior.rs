use crate::state::KEYFRAME_STATE_DIM;
use crate::KeyframeWindow as Window;
use crate::{fej::reference_delta, FrameHandle, NavigationState, NormalEquations, WindowError};
use vio_math::VioError;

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
            .as_chunks_mut::<KEYFRAME_STATE_DIM>()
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

impl<const W: usize> Window<W, f64> {
    /// Eliminates and removes a live frame, retaining the other selected frames
    /// in their original column order. Errors leave the window unchanged.
    ///
    /// Supply the quadratic of factors being removed and any previous prior,
    /// assembled at the selected frames' first estimates. Each frame occupies
    /// 15 columns in right-update order. Eliminate independent depths first.
    /// The evicted block must be positive definite. The returned constant
    /// includes the cost reduction from minimizing over the evicted frame.
    /// A negative constant within roundoff of zero is set to zero. A larger
    /// negative constant returns `WindowError::Numerical(VioError::InvalidParameter)`.
    /// Conditioning retains the gradient in the positive eigenspace of the
    /// reduced Hessian.
    pub fn marginalize_frame<const B: usize, const N: usize, const K: usize>(
        &mut self,
        frames: &[FrameHandle],
        evicted: FrameHandle,
        batch: &NormalEquations<B>,
    ) -> Result<DensePrior<N, K>, WindowError> {
        self.validate_selection(frames, B)?;
        let origin = *self.first_estimate(evicted)?;
        let invalid = WindowError::Numerical(VioError::InvalidParameter);
        let start = frames
            .iter()
            .position(|&frame| frame == evicted)
            .ok_or(invalid)?;
        if K.checked_mul(KEYFRAME_STATE_DIM) != Some(N)
            || N.checked_add(KEYFRAME_STATE_DIM) != Some(B)
        {
            return Err(invalid);
        }

        let mut prior = DensePrior {
            frames: [evicted; K],
            references: [origin; K],
            quadratic: crate::marginalize::eliminate(batch, start * KEYFRAME_STATE_DIM)
                .map_err(WindowError::Numerical)?,
        };
        for (i, &frame) in frames.iter().filter(|&&frame| frame != evicted).enumerate() {
            prior.frames[i] = frame;
            prior.references[i] = *self.first_estimate(frame)?;
        }
        crate::conditioning::clamp_spectrum(&mut prior.quadratic)
            .map_err(WindowError::Numerical)?;
        self.remove(evicted)?;
        Ok(prior)
    }
}

impl<const N: usize, const K: usize> DensePrior<N, K> {
    /// Quadratic coefficients at the retained frames' first estimates.
    pub fn quadratic(&self) -> &NormalEquations<N> {
        &self.quadratic
    }

    /// The stored quadratic expressed about the tangent origin `shift`, so its
    /// value at `d - shift` equals the stored value at `d`. The curvature is
    /// unchanged, and so is the prior with its first-estimate data.
    /// A non-finite input or result returns `VioError::NonFiniteInput`.
    pub fn recentered(&self, shift: &[f64; N]) -> Result<NormalEquations<N>, VioError> {
        let mut local = self.quadratic.clone();
        local.cost = self.quadratic.quadratic_cost(shift)?;
        for (gradient, row) in local.gradient.iter_mut().zip(&local.hessian) {
            *gradient += row.iter().zip(shift).map(|(&h, &d)| h * d).sum::<f64>();
        }
        local.validate_finite()?;
        Ok(local)
    }

    /// Evaluates cost and shifts the gradient to the live states, keeping the
    /// first-estimate Jacobians fixed. Columns follow the prior's frame order.
    /// Away from the reference, the result uses the frozen chart derivative
    /// as a local approximation under right updates.
    pub fn linearize<const W: usize>(
        &self,
        window: &Window<W, f64>,
    ) -> Result<NormalEquations<N>, WindowError> {
        self.recentered(&self.offset(window)?)
            .map_err(WindowError::Numerical)
    }
}

impl<const N: usize, const K: usize> DensePrior<N, K> {
    /// Adds this prior to a batch assembled at the frames' first estimates.
    /// Each retained handle must appear in `frames`. Errors leave the batch intact.
    pub fn add_at_first_estimates<const W: usize, const B: usize>(
        &self,
        window: &Window<W, f64>,
        frames: &[FrameHandle],
        batch: &mut NormalEquations<B>,
    ) -> Result<(), WindowError> {
        self.accumulate(window, frames, batch, &self.quadratic)
    }

    fn accumulate<const W: usize, const B: usize>(
        &self,
        window: &Window<W, f64>,
        frames: &[FrameHandle],
        batch: &mut NormalEquations<B>,
        local: &NormalEquations<N>,
    ) -> Result<(), WindowError> {
        window.validate_selection(frames, B)?;
        let mut offsets = [0; K];
        for (offset, frame) in offsets.iter_mut().zip(self.frames) {
            window.get(frame)?;
            let index = frames
                .iter()
                .position(|&handle| handle == frame)
                .ok_or(WindowError::Numerical(VioError::InvalidParameter))?;
            *offset = index * KEYFRAME_STATE_DIM;
        }
        let column = |i: usize| offsets[i / KEYFRAME_STATE_DIM] + i % KEYFRAME_STATE_DIM;
        let mut next = batch.clone();
        next.cost += local.cost;
        for (i, row) in local.hessian.iter().enumerate() {
            next.gradient[column(i)] += local.gradient[i];
            for (j, &entry) in row.iter().enumerate() {
                next.hessian[column(i)][column(j)] += entry;
            }
        }
        next.validate_finite().map_err(WindowError::Numerical)?;
        *batch = next;
        Ok(())
    }
}

impl<const N: usize, const K: usize> DensePrior<N, K> {
    /// Adds the prior at the live states to the optimizer's normal equations.
    /// Each retained handle must appear in `frames`. Errors leave the equations intact.
    pub fn add_to<const W: usize, const B: usize>(
        &self,
        window: &Window<W, f64>,
        frames: &[FrameHandle],
        equations: &mut NormalEquations<B>,
    ) -> Result<(), WindowError> {
        self.accumulate(window, frames, equations, &self.linearize(window)?)
    }
}
