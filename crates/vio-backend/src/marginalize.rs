use crate::NormalEquations;
use vio_math::{checked_sqrt, VioError};

// Eliminate successive pivots of the frame block by symmetric rank-one updates.
pub(crate) fn eliminate<const N: usize, const R: usize>(
    batch: &NormalEquations<N>,
    start: usize,
) -> Result<NormalEquations<R>, VioError> {
    batch.validate_finite()?;
    let mut work = batch.clone();
    for (i, row) in work.hessian.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate().skip(i + 1) {
            let a = batch.hessian[i][j];
            let b = batch.hessian[j][i];
            *entry = if a == b { a } else { 0.5 * a + 0.5 * b };
        }
    }
    for pivot in start..start + 15 {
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
    let index = |i| if i < start { i } else { i + 15 };
    Ok(NormalEquations {
        cost: work.cost,
        gradient: core::array::from_fn(|i| work.gradient[index(i)]),
        hessian: core::array::from_fn(|i| {
            core::array::from_fn(|j| work.hessian[index(i.min(j))][index(i.max(j))])
        }),
    })
}
