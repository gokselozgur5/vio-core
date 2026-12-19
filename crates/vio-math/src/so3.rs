use crate::{Matrix, Scalar};

/// A three-dimensional rotation acting on column vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct So3<T: Scalar> {
    mat: Matrix<T, 3, 3>,
}

impl<T: Scalar> So3<T> {
    /// Returns the rotation matrix.
    pub fn matrix(&self) -> Matrix<T, 3, 3> {
        self.mat
    }
}

impl<T: Scalar + From<u8>> So3<T> {
    /// Returns the identity rotation.
    pub fn identity() -> Self {
        Self {
            mat: Matrix::identity(),
        }
    }
}
