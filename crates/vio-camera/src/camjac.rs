use vio_math::{Matrix, Scalar, Vec3};

/// Projection value and derivatives with respect to the camera-frame point
/// and the eight calibration parameters in model order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionJacobian<T: Scalar> {
    pub pixel: [T; 2],
    pub point: Matrix<T, 2, 3>,
    pub intrinsics: Matrix<T, 2, 8>,
}

/// Unit camera-frame direction and derivatives with respect to the pixel
/// and the eight calibration parameters in model order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BearingJacobian<T: Scalar> {
    pub bearing: Vec3<T>,
    pub pixel: Matrix<T, 3, 2>,
    pub intrinsics: Matrix<T, 3, 8>,
}

pub(crate) fn bearing_pixel_jacobian<T>(
    bearing: Vec3<T>,
    point: Matrix<T, 2, 3>,
) -> Result<Matrix<T, 3, 2>, vio_math::VioError>
where
    T: Scalar
        + core::ops::Add<Output = T>
        + core::ops::Sub<Output = T>
        + core::ops::Mul<Output = T>
        + core::ops::Div<Output = T>,
{
    use vio_math::VioError;

    let [[x], [y], [z]] = bearing.into_rows();
    let cross =
        |[a, b, c]: [T; 3], [d, e, f]: [T; 3]| [b * f - c * e, c * d - a * f, a * e - b * d];
    let [u, v] = point.into_rows();
    let scale = |row: [T; 3]| {
        row.map(Scalar::abs)
            .into_iter()
            .fold(T::ZERO, |a, b| if a > b { a } else { b })
    };
    let (su, sv) = (scale(u), scale(v));
    if su == T::ZERO || sv == T::ZERO {
        return Err(VioError::SingularMatrix);
    }
    let (u, v) = (u.map(|a| a / su), v.map(|a| a / sv));
    let n = [x, y, z];
    let [a, b, c] = cross(u, v);
    let det = a * x + b * y + c * z;
    if det.abs() <= T::EPSILON {
        return Err(VioError::SingularMatrix);
    }
    // Solve the two projection equations subject to n dot d_bearing = 0.
    let du = cross(v, n).map(|a| (a / det) / su);
    let dv = cross(n, u).map(|a| (a / det) / sv);
    let pixel = core::array::from_fn(|i| [du[i], dv[i]]);
    if !pixel.iter().flatten().copied().all(Scalar::is_finite) {
        return Err(VioError::NonFiniteInput);
    }
    Ok(Matrix::from_rows(pixel))
}

impl<T> BearingJacobian<T>
where
    T: Scalar
        + core::ops::Add<Output = T>
        + core::ops::Sub<Output = T>
        + core::ops::Mul<Output = T>
        + core::ops::Div<Output = T>,
{
    /// Returns the bearing covariance `J Sigma J^T`, with `J` the `pixel`
    /// derivative and `Sigma` a covariance in square pixels.
    ///
    /// The result is exactly symmetric and linearised at this pixel, so it has
    /// no variance along the unit bearing to first order. Calibration parameter
    /// uncertainty is not included.
    ///
    /// Returns `NonFiniteInput` for a non-finite covariance, `pixel` derivative,
    /// or arithmetic, and `InvalidParameter` for an asymmetric covariance.
    /// Positive semidefiniteness is not checked.
    pub fn bearing_covariance(
        &self,
        pixel_covariance: &Matrix<T, 2, 2>,
    ) -> Result<Matrix<T, 3, 3>, vio_math::VioError> {
        let [[a, b], [c, d]] = pixel_covariance.into_rows();
        if ![a, b, c, d].into_iter().all(Scalar::is_finite) {
            return Err(vio_math::VioError::NonFiniteInput);
        }
        if b != c {
            return Err(vio_math::VioError::InvalidParameter);
        }
        let jacobian = self.pixel.into_rows();
        let left = jacobian.map(|[du, dv]| [du * a + dv * c, du * b + dv * d]);
        let covariance = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                // One product per index pair keeps the result exactly symmetric.
                let (row, column) = (i.min(j), i.max(j));
                left[row][0] * jacobian[column][0] + left[row][1] * jacobian[column][1]
            })
        });
        if !covariance.iter().flatten().copied().all(Scalar::is_finite) {
            return Err(vio_math::VioError::NonFiniteInput);
        }
        Ok(Matrix::from_rows(covariance))
    }

    pub(crate) fn from_projection(
        bearing: Vec3<T>,
        projection: ProjectionJacobian<T>,
    ) -> Result<Self, vio_math::VioError> {
        let pixel = bearing_pixel_jacobian(bearing, projection.point)?;
        let [pu, pv] = projection.intrinsics.into_rows();
        let intrinsics = pixel
            .into_rows()
            .map(|[du, dv]| core::array::from_fn(|j| T::ZERO - (du * pu[j] + dv * pv[j])));
        if !intrinsics.into_iter().flatten().all(Scalar::is_finite) {
            return Err(vio_math::VioError::NonFiniteInput);
        }
        Ok(Self {
            bearing,
            pixel,
            intrinsics: Matrix::from_rows(intrinsics),
        })
    }
}
