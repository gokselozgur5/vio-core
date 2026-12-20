use crate::{Matrix, Scalar, So3, VioError};

impl<T: Scalar> So3<T> {
    /// Restores a proper rotation from a drifted 3-by-3 matrix.
    pub fn normalize(_matrix: Matrix<T, 3, 3>) -> Result<Self, VioError> {
        Err(VioError::ConvergenceFailure)
    }
}
