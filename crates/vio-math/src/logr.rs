use crate::{Matrix, Scalar, So3, Vec3};
use core::ops::{Add, Div, Mul, Sub};

impl<T> So3<T>
where
    T: Scalar + From<f32> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Returns the principal rotation vector in radians.
    /// At pi, the largest-magnitude axis component is positive, with ties
    /// resolved in coordinate order. Uses the same convention as `So3::exp`.
    pub fn log(&self) -> Vec3<T> {
        let r = self.matrix().into_rows();
        let half = T::from(0.5);
        let skew = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]].map(|x| x * half);
        let dot = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let sin = dot(skew, skew).sqrt();
        let diag = [r[0][0], r[1][1], r[2][2]];
        let cos = (diag[0] + diag[1] + diag[2] - T::ONE) * half;
        let angle = sin.atan2(cos);
        let vector = if cos < T::ZERO - half {
            // The symmetric part gives the axis outer product after removing cos(angle) I.
            let pivot = (1..3).fold(0, |i, j| if diag[j] > diag[i] { j } else { i });
            let diagonal = diag[pivot] - cos;
            let axis = core::array::from_fn(|i| {
                if i == pivot {
                    diagonal
                } else {
                    (r[i][pivot] + r[pivot][i]) * half
                }
            });
            let signed_angle = if sin > T::from(2.0) * T::EPSILON && dot(axis, skew) < T::ZERO {
                T::ZERO - angle
            } else {
                angle
            };
            let scale = signed_angle / dot(axis, axis).sqrt();
            axis.map(|x| x * scale)
        } else {
            let scale = if angle < T::ONE / T::from(10_000_000.0) {
                let q = dot(skew, skew);
                T::ONE + q * (T::ONE / T::from(6.0) + q * T::from(3.0) / T::from(40.0))
            } else {
                angle / sin
            };
            skew.map(|x| x * scale)
        };
        Matrix::from_rows(vector.map(|x| [x]))
    }
}
