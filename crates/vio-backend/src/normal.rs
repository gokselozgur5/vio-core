use crate::{robustify, RobustLoss};
use vio_math::VioError;

/// Fixed-size robust Gauss-Newton equations with gradient `g` in `H delta = -g`.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalEquations<const N: usize> {
    pub cost: f64,
    pub gradient: [f64; N],
    pub hessian: [[f64; N]; N],
}

impl<const N: usize> Default for NormalEquations<N> {
    fn default() -> Self {
        Self {
            cost: 0.0,
            gradient: [0.0; N],
            hessian: [[0.0; N]; N],
        }
    }
}

impl<const N: usize> NormalEquations<N> {
    /// Adds one whitened block with right-tangent Jacobians.
    /// Any numerical error leaves the equations intact.
    /// It copies and scans the whole system, so its cost grows with the square
    /// of `N`.
    pub fn add_block<const M: usize>(
        &mut self,
        loss: RobustLoss,
        residual: &[f64; M],
        jacobian: &[[f64; N]; M],
    ) -> Result<(), VioError> {
        let (cost, residual, jacobian) = robustify(loss, residual, jacobian)?;
        let mut next = self.clone();
        next.cost += cost;
        for (r, row) in residual.into_iter().zip(jacobian) {
            for ((g, h), a) in next.gradient.iter_mut().zip(&mut next.hessian).zip(row) {
                *g += a * r;
                for (entry, b) in h.iter_mut().zip(row) {
                    *entry += a * b;
                }
            }
        }
        let mut entries = next.gradient.iter().chain(next.hessian.iter().flatten());
        if !next.cost.is_finite() || !entries.all(|x| x.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        *self = next;
        Ok(())
    }

    /// Adds one block that touches only the state `columns`, where
    /// `jacobian[m][k]` belongs to column `columns[k]`. Only those entries are
    /// read and written, and any error leaves the equations intact.
    pub fn add_block_at<const M: usize, const K: usize>(
        &mut self,
        loss: RobustLoss,
        residual: &[f64; M],
        columns: &[usize; K],
        jacobian: &[[f64; K]; M],
    ) -> Result<(), VioError> {
        for (k, &column) in columns.iter().enumerate() {
            if column >= N || columns[..k].contains(&column) {
                return Err(VioError::InvalidParameter);
            }
        }
        let (cost, residual, jacobian) = robustify(loss, residual, jacobian)?;
        let cost = self.cost + cost;
        let mut gradient = columns.map(|i| self.gradient[i]);
        let mut hessian = columns.map(|i| columns.map(|j| self.hessian[i][j]));
        for (r, row) in residual.into_iter().zip(jacobian) {
            for ((g, h), a) in gradient.iter_mut().zip(&mut hessian).zip(row) {
                *g += a * r;
                for (entry, b) in h.iter_mut().zip(row) {
                    *entry += a * b;
                }
            }
        }
        let mut entries = gradient.iter().chain(hessian.iter().flatten());
        if !cost.is_finite() || !entries.all(|x| x.is_finite()) {
            return Err(VioError::NonFiniteInput);
        }
        self.cost = cost;
        for ((&i, g), row) in columns.iter().zip(gradient).zip(hessian) {
            self.gradient[i] = g;
            for (&j, entry) in columns.iter().zip(row) {
                self.hessian[i][j] = entry;
            }
        }
        Ok(())
    }
}
impl<const N: usize> NormalEquations<N> {
    pub(crate) fn validate_finite(&self) -> Result<(), VioError> {
        if self.cost.is_finite()
            && self
                .gradient
                .iter()
                .chain(self.hessian.iter().flatten())
                .all(|x| x.is_finite())
        {
            Ok(())
        } else {
            Err(VioError::NonFiniteInput)
        }
    }

    /// Evaluates the local quadratic with gradient in the convention
    /// `H delta = -g`.
    pub fn quadratic_cost(&self, delta: &[f64; N]) -> Result<f64, VioError> {
        self.validate_finite()?;
        let mut cost = self.cost;
        for ((row, &gradient), &increment) in self.hessian.iter().zip(&self.gradient).zip(delta) {
            let product: f64 = row.iter().zip(delta).map(|(&h, &d)| h * d).sum();
            cost += increment * (gradient + 0.5 * product);
        }
        if cost.is_finite() {
            Ok(cost)
        } else {
            Err(VioError::NonFiniteInput)
        }
    }
}
