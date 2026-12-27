use crate::{state::KEYFRAME_STATE_DIM, NormalEquations};
use vio_math::{checked_sqrt, VioError};

// Eliminate successive pivots of the frame block by symmetric rank-one updates.
pub(crate) fn eliminate<const N: usize, const R: usize>(
    batch: &NormalEquations<N>,
    start: usize,
) -> Result<NormalEquations<R>, VioError> {
    batch.validate_lm()?;
    let mut work = batch.clone();
    for pivot in start..start + KEYFRAME_STATE_DIM {
        let diagonal = work.hessian[pivot][pivot];
        if diagonal <= 2.0 * f64::EPSILON * batch.hessian[pivot][pivot].abs() {
            return Err(VioError::SingularMatrix);
        }
        let root = checked_sqrt(diagonal)?;
        let gradient = work.gradient[pivot] / root;
        let column: [f64; N] =
            core::array::from_fn(|i| work.hessian[i.min(pivot)][i.max(pivot)] / root);
        let active = |i| i < start || i > pivot;
        work.cost -= (0.5 * gradient) * gradient;
        for (i, &left) in column.iter().enumerate().filter(|&(i, _)| active(i)) {
            work.gradient[i] -= left * gradient;
            for (j, &right) in column
                .iter()
                .enumerate()
                .skip(i)
                .filter(|&(j, _)| active(j))
            {
                work.hessian[i][j] -= left * right;
            }
        }
        work.validate_finite()?;
    }
    if work.cost < 0.0 {
        // Each of the frame pivots computes and subtracts a nonnegative cost
        // reduction. Allow a few rounding units per pivot at the input cost
        // scale. Compare a ratio so the tolerance cannot underflow.
        const RELATIVE_COST_TOLERANCE: f64 = 64.0 * f64::EPSILON;
        if batch.cost == 0.0 || -work.cost / batch.cost > RELATIVE_COST_TOLERANCE {
            return Err(VioError::InvalidParameter);
        }
        work.cost = 0.0;
    }
    let index = |i| if i < start { i } else { i + KEYFRAME_STATE_DIM };
    Ok(NormalEquations {
        cost: work.cost,
        gradient: core::array::from_fn(|i| work.gradient[index(i)]),
        hessian: core::array::from_fn(|i| {
            core::array::from_fn(|j| work.hessian[index(i.min(j))][index(i.max(j))])
        }),
    })
}
