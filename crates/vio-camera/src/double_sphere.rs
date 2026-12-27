use core::ops::{Add, Div, Mul, Sub};

use vio_math::{checked_sqrt, Matrix, Scalar, Vec3, VioError};

use crate::{CameraModel, Pinhole};

/// Omnidirectional camera with double-sphere parameters `xi` and `alpha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleSphere<T: Scalar> {
    intrinsics: Pinhole<T>,
    xi: T,
    alpha: T,
    w2: T,
}

impl<T> DoubleSphere<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Constructs a camera from finite `[fx, fy, cx, cy]`, `xi`, and `alpha` in `[0, 1]`.
    pub fn new(intrinsics: [T; 4], xi: T, alpha: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !xi.is_finite() || !alpha.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if alpha < T::ZERO || alpha > T::ONE {
            return Err(VioError::InvalidParameter);
        }
        let two = T::ONE + T::ONE;
        let w1 = if alpha + alpha <= T::ONE {
            alpha / (T::ONE - alpha)
        } else {
            (T::ONE - alpha) / alpha
        };
        let w2 = (w1 + xi) / checked_sqrt(two * w1 * xi + xi * xi + T::ONE)?;
        if !w1.is_finite() || !w2.is_finite() {
            return Err(VioError::InvalidParameter);
        }
        Ok(Self {
            intrinsics,
            xi,
            alpha,
            w2,
        })
    }

    /// Unified model: `alpha` is zero and the field of view ends where that model folds.
    pub(crate) fn unified(intrinsics: [T; 4], xi: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !xi.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if xi < T::ZERO {
            return Err(VioError::InvalidParameter);
        }
        // For `xi > 1` the image folds back at `z = -d / xi`.
        let w2 = if xi <= T::ONE { xi } else { T::ONE / xi };
        Ok(Self {
            intrinsics,
            xi,
            alpha: T::ZERO,
            w2,
        })
    }

    fn geometry(&self, point: &Vec3<T>) -> Result<(T, T, T, T, T), VioError> {
        let [[x], [y], [z]] = point.into_rows();
        if ![x, y, z].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let squared = x * x + y * y + z * z;
        let d1 = checked_sqrt(squared)?;
        if squared * T::EPSILON == T::ZERO || z <= (T::ZERO - self.w2) * d1 {
            return Err(VioError::InvalidProjection);
        }
        let k = self.xi * d1 + z;
        // With a zero `alpha` the second norm has no weight and could overflow.
        let (d2, denom) = if self.alpha == T::ZERO {
            (T::ONE, k)
        } else {
            let d2 = checked_sqrt(x * x + y * y + k * k)?;
            (d2, self.alpha * d2 + (T::ONE - self.alpha) * k)
        };
        if !denom.is_finite() {
            return Err(VioError::NonFiniteInput);
        }
        if denom == T::ZERO {
            return Err(VioError::SingularMatrix);
        }
        if denom < T::ZERO {
            return Err(VioError::InvalidProjection);
        }
        Ok((x, y, d1, d2, denom))
    }

    /// Projects a finite point inside the double-sphere field of view.
    pub fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        let (x, y, _, _, denom) = self.geometry(point)?;
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let pixel = [fx * (x / denom) + cx, fy * (y / denom) + cy];
        if !pixel.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(pixel)
    }

    /// Recovers a unit camera-frame ray from a pixel in the invertible domain.
    pub fn unproject(&self, &[u, v]: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let [mx, my] = [(u - cx) / fx, (v - cy) / fy];
        if ![mx, my].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let r2 = mx * mx + my * my;
        let root = checked_sqrt(T::ONE - (self.alpha + self.alpha - T::ONE) * r2)?;
        let mz_denom = self.alpha * root + (T::ONE - self.alpha);
        if mz_denom == T::ZERO {
            return Err(VioError::SingularMatrix);
        }
        let mz = (T::ONE - self.alpha * self.alpha * r2) / mz_denom;
        let second = mz * mz + (T::ONE - self.xi * self.xi) * r2;
        let scale_denom = mz * mz + r2;
        if scale_denom == T::ZERO {
            return Err(VioError::SingularMatrix);
        }
        let scale = (mz * self.xi + checked_sqrt(second)?) / scale_denom;
        let ray = [scale * mx, scale * my, scale * mz - self.xi];
        let norm = checked_sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2])?;
        if norm == T::ZERO {
            return Err(VioError::InvalidProjection);
        }
        let unit = ray.map(|value| value / norm);
        if !unit.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Vec3::from_rows(unit.map(|value| [value])))
    }

    /// Returns pixels and their camera-frame derivative.
    pub fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        Ok((self.project(point)?, self.point_jacobian(point)?))
    }

    fn point_jacobian(&self, point: &Vec3<T>) -> Result<Matrix<T, 2, 3>, VioError> {
        let (x, y, d1, d2, denom) = self.geometry(point)?;
        let z = point.into_rows()[2][0];
        let k = self.xi * d1 + z;
        let dd1 = [x / d1, y / d1, z / d1];
        let dk = [
            self.xi * dd1[0],
            self.xi * dd1[1],
            self.xi * dd1[2] + T::ONE,
        ];
        let ddenom = if self.alpha == T::ZERO {
            dk
        } else {
            let dd2 = [(x + k * dk[0]) / d2, (y + k * dk[1]) / d2, (k * dk[2]) / d2];
            let rest = T::ONE - self.alpha;
            [
                self.alpha * dd2[0] + rest * dk[0],
                self.alpha * dd2[1] + rest * dk[1],
                self.alpha * dd2[2] + rest * dk[2],
            ]
        };
        let denom2 = denom * denom;
        let [fx, fy, _, _] = self.intrinsics.intrinsics();
        // The square can overflow while `denom` is finite, so then divide twice.
        let scaled = |focal: T, value: T| {
            if denom2.is_finite() {
                focal * value / denom2
            } else {
                focal * (value / denom) / denom
            }
        };
        let rows = [
            [
                denom - x * ddenom[0],
                T::ZERO - x * ddenom[1],
                T::ZERO - x * ddenom[2],
            ]
            .map(|value| scaled(fx, value)),
            [
                T::ZERO - y * ddenom[0],
                denom - y * ddenom[1],
                T::ZERO - y * ddenom[2],
            ]
            .map(|value| scaled(fy, value)),
        ];
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Matrix::from_rows(rows))
    }
}

impl<T> CameraModel<T> for DoubleSphere<T>
where
    T: Scalar + Send + Sync + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        DoubleSphere::project(self, point)
    }

    fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        DoubleSphere::project_with_jacobian(self, point)
    }

    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        DoubleSphere::unproject(self, pixel)
    }
}
