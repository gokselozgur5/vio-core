use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::{BearingJacobian, Pinhole, ProjectionJacobian};
use vio_math::{Matrix, Scalar, Vec3, VioError};

/// Angular camera with radial map `theta * (1 + k1*theta^2 + k2*theta^4
/// + k3*theta^6 + k4*theta^8)` on the closed interval `[0, max_theta]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KannalaBrandt<T: Scalar> {
    intrinsics: Pinhole<T>,
    coefficients: [T; 4],
    max_theta: T,
}

impl<T> KannalaBrandt<T>
where
    T: Scalar
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    /// Constructs a camera with a certified positive radial derivative.
    pub fn new(intrinsics: [T; 4], coefficients: [T; 4], max_theta: T) -> Result<Self, VioError> {
        let [fx, fy, cx, cy] = intrinsics;
        let intrinsics = Pinhole::new(fx, fy, cx, cy)?;
        if !max_theta.is_finite() || !coefficients.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let two = T::ONE + T::ONE;
        let mut order = T::ONE;
        let derivative = coefficients.map(|k| {
            order = order + two;
            order * k
        });
        let square = max_theta * max_theta;
        if max_theta <= T::ZERO
            || max_theta >= T::ZERO.atan2(-T::ONE)
            || !derivative.into_iter().all(Scalar::is_finite)
            || !Self::positive_derivative(derivative, T::ZERO, square + square * T::EPSILON, 16)
        {
            return Err(VioError::InvalidParameter);
        }
        let camera = Self {
            intrinsics,
            coefficients,
            max_theta,
        };
        if !camera.radius(max_theta).is_finite() {
            return Err(VioError::InvalidParameter);
        }
        Ok(camera)
    }

    // Bound the derivative by interval Horner evaluation in theta squared.
    // Subdivide only where the lower bound is inconclusive.
    fn positive_derivative(coefficients: [T; 4], lo: T, hi: T, depth: u8) -> bool {
        let lower = coefficients.into_iter().rev().fold(T::ZERO, |bound, k| {
            let sum = bound + k;
            let sum = sum - (sum.abs() + k.abs()) * (T::EPSILON + T::EPSILON);
            let product = sum * if sum < T::ZERO { hi } else { lo };
            product - (product.abs() + T::ONE) * T::EPSILON
        });
        if !lower.is_finite() || depth == 0 {
            return false;
        }
        if T::ONE + lower > T::EPSILON {
            return true;
        }
        let middle = lo + (hi - lo) / (T::ONE + T::ONE);
        middle > lo
            && middle < hi
            && Self::positive_derivative(coefficients, lo, middle, depth - 1)
            && Self::positive_derivative(coefficients, middle, hi, depth - 1)
    }

    fn radius(&self, theta: T) -> T {
        let square = theta * theta;
        let [k1, k2, k3, k4] = self.coefficients;
        theta * (T::ONE + square * (k1 + square * (k2 + square * (k3 + square * k4))))
    }

    fn polar(x: T, y: T) -> (T, [T; 2], T) {
        let scale = if x.abs() > y.abs() { x.abs() } else { y.abs() };
        if scale == T::ZERO {
            return (scale, [T::ZERO; 2], T::ONE);
        }
        let [x, y] = [x / scale, y / scale];
        let norm = (x * x + y * y).sqrt();
        (scale, [x / norm, y / norm], norm)
    }

    fn projection_polar(&self, point: &Vec3<T>) -> Result<(T, [T; 2]), VioError> {
        let [[x], [y], [z]] = point.into_rows();
        if ![x, y, z].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let (xy, [a, b], norm) = Self::polar(x, y);
        let scale = if xy > z.abs() { xy } else { z.abs() };
        if scale == T::ZERO || (xy == T::ZERO && z < T::ZERO) {
            return Err(VioError::InvalidProjection);
        }
        let theta = ((xy / scale) * norm).atan2(z / scale);
        Ok((theta, [a, b]))
    }

    /// Projects a point inside the calibrated angular interval.
    pub fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        let (theta, [a, b]) = self.projection_polar(point)?;
        if theta > self.max_theta {
            return Err(VioError::InvalidProjection);
        }
        let radius = self.radius(theta);
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let pixel = [fx * (radius * a) + cx, fy * (radius * b) + cy];
        if !pixel.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(pixel)
    }

    /// Returns projection derivatives in calibration order
    /// `[fx, fy, cx, cy, k1, k2, k3, k4]`. Distortion columns vanish on axis.
    pub fn project_with_intrinsics(
        &self,
        point: &Vec3<T>,
    ) -> Result<ProjectionJacobian<T>, VioError> {
        let (pixel, point_jacobian) = self.project_with_jacobian(point)?;
        let (theta, [a, b]) = self.projection_polar(point)?;
        Ok(ProjectionJacobian {
            pixel,
            point: point_jacobian,
            intrinsics: self.calibration_jacobian(theta, [a, b])?,
        })
    }

    fn calibration_jacobian(&self, theta: T, [a, b]: [T; 2]) -> Result<Matrix<T, 2, 8>, VioError> {
        let radius = self.radius(theta);
        let square = theta * theta;
        let [fx, fy, _, _] = self.intrinsics.intrinsics();
        let mut rows = [[T::ZERO; 8]; 2];
        rows[0][0] = radius * a;
        rows[1][1] = radius * b;
        rows[0][2] = T::ONE;
        rows[1][3] = T::ONE;
        let mut power = theta * square;
        for column in 4..8 {
            rows[0][column] = fx * (a * power);
            rows[1][column] = fy * (b * power);
            power = power * square;
        }
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Matrix::from_rows(rows))
    }

    /// Recovers a unit camera-frame ray from a pixel in the calibrated domain.
    pub fn unproject(&self, &[u, v]: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let [fx, fy, cx, cy] = self.intrinsics.intrinsics();
        let [x, y] = [(u - cx) / fx, (v - cy) / fy];
        if ![x, y].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        let (scale, [a, b], norm) = Self::polar(x, y);
        let theta = self.invert_radius(scale * norm)?;
        let (sin, cos) = theta.sin_cos();
        Ok(Vec3::from_rows([[a * sin], [b * sin], [cos]]))
    }

    /// Returns the unit bearing and its pixel and calibration derivatives.
    /// On axis the pixel derivative has transverse entries `1/fx` and `1/fy`.
    /// At the angular limit the derivatives are the interior limits.
    pub fn unproject_with_jacobians(&self, pixel: &[T; 2]) -> Result<BearingJacobian<T>, VioError> {
        let bearing = self.unproject(pixel)?;
        // The inverse already validated the pixel against the closed angular domain.
        let (theta, direction) = self.projection_polar(&bearing)?;
        BearingJacobian::from_projection(
            bearing,
            ProjectionJacobian {
                pixel: *pixel,
                point: self.point_jacobian(&bearing)?,
                intrinsics: self.calibration_jacobian(theta, direction)?,
            },
        )
    }

    fn invert_radius(&self, radius: T) -> Result<T, VioError> {
        let limit = self.radius(self.max_theta);
        if radius > limit {
            return Err(VioError::InvalidProjection);
        }
        if radius == T::ZERO {
            return Ok(T::ZERO);
        }
        if radius == limit {
            return Ok(self.max_theta);
        }
        let (mut lo, mut hi) = (T::ZERO, self.max_theta);
        // Allow bisection down to adjacent values even in the subnormal range.
        for _ in 0..1100 {
            let mid = lo + (hi - lo) / (T::ONE + T::ONE);
            let value = self.radius(mid);
            if value == radius || mid == lo || mid == hi {
                return Ok(mid);
            }
            if value < radius {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Err(VioError::ConvergenceFailure)
    }

    /// Returns pixels and their camera-frame derivative.
    pub fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        Ok((self.project(point)?, self.point_jacobian(point)?))
    }

    fn point_jacobian(&self, point: &Vec3<T>) -> Result<Matrix<T, 2, 3>, VioError> {
        let [[x], [y], [z]] = point.into_rows();
        let (xy, direction, norm) = Self::polar(x, y);
        let [a, b] = if xy == T::ZERO {
            [T::ONE, T::ZERO]
        } else {
            direction
        };
        let scale = if xy > z.abs() { xy } else { z.abs() };
        let r = (xy / scale) * norm;
        let z = z / scale;
        let theta = r.atan2(z);
        let square = theta * theta;
        let two = T::ONE + T::ONE;
        let mut order = T::ONE;
        let derivative = self.coefficients.map(|k| {
            order = order + two;
            order * k
        });
        let slope = derivative
            .into_iter()
            .rev()
            .fold(T::ZERO, |sum, k| square * (sum + k))
            + T::ONE;
        let angular = slope / (r * r + z * z);
        let radial = angular * z;
        let tangent = if z > T::ZERO && r <= T::EPSILON * z {
            T::ONE / z
        } else {
            self.radius(theta) / r
        };
        let cross = (radial - tangent) * a * b;
        let [fx, fy, _, _] = self.intrinsics.intrinsics();
        let rows = [
            [radial * a * a + tangent * b * b, cross, -angular * r * a].map(|v| fx * v / scale),
            [cross, radial * b * b + tangent * a * a, -angular * r * b].map(|v| fy * v / scale),
        ];
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Matrix::from_rows(rows))
    }
}

impl<T> crate::CameraModel<T> for KannalaBrandt<T>
where
    T: Scalar
        + Send
        + Sync
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    fn project(&self, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        KannalaBrandt::project(self, point)
    }

    fn project_with_jacobian(
        &self,
        point: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        KannalaBrandt::project_with_jacobian(self, point)
    }

    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        KannalaBrandt::unproject(self, pixel)
    }
}
