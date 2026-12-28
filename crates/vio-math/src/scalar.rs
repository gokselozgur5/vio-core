use core::ops::{Add, Div, Mul, Neg, Sub};

mod private {
    pub trait Sealed {
        fn widen(self) -> f64;
        fn narrow(value: f64) -> Self;
    }
}

/// An IEEE-754 scalar supported by the math primitives.
///
/// An external type cannot implement this trait even if it supplies every item.
///
/// ```compile_fail,E0277
/// use vio_math::Scalar;
///
/// #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
/// struct External(f64);
///
/// impl core::ops::Add for External {
///     type Output = Self;
///     fn add(self, rhs: Self) -> Self { Self(self.0 + rhs.0) }
/// }
/// impl core::ops::Sub for External {
///     type Output = Self;
///     fn sub(self, rhs: Self) -> Self { Self(self.0 - rhs.0) }
/// }
/// impl core::ops::Mul for External {
///     type Output = Self;
///     fn mul(self, rhs: Self) -> Self { Self(self.0 * rhs.0) }
/// }
/// impl core::ops::Div for External {
///     type Output = Self;
///     fn div(self, rhs: Self) -> Self { Self(self.0 / rhs.0) }
/// }
/// impl core::ops::Neg for External {
///     type Output = Self;
///     fn neg(self) -> Self { Self(-self.0) }
/// }
/// impl Scalar for External {
///     const ZERO: Self = Self(0.0);
///     const ONE: Self = Self(1.0);
///     const EPSILON: Self = Self(f64::EPSILON);
///     fn sqrt(self) -> Self { Self(self.0.sqrt()) }
///     fn sin_cos(self) -> (Self, Self) {
///         let (sin, cos) = self.0.sin_cos();
///         (Self(sin), Self(cos))
///     }
///     fn atan2(self, x: Self) -> Self { Self(self.0.atan2(x.0)) }
///     fn abs(self) -> Self { Self(self.0.abs()) }
///     fn is_finite(self) -> bool { self.0.is_finite() }
/// }
/// ```
pub trait Scalar:
    private::Sealed
    + Copy
    + PartialOrd
    + core::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: Self;

    fn sqrt(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, x: Self) -> Self;
    fn abs(self) -> Self;
    fn is_finite(self) -> bool;
}

/// Default floating-point precision for estimation.
pub type EstimatorScalar = f64;

macro_rules! impl_scalar {
    ($scalar:ty) => {
        impl private::Sealed for $scalar {
            fn widen(self) -> f64 {
                f64::from(self)
            }

            fn narrow(value: f64) -> Self {
                value as Self
            }
        }

        impl Scalar for $scalar {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const EPSILON: Self = <$scalar>::EPSILON;

            fn sqrt(self) -> Self {
                crate::elementary::sqrt(f64::from(self)) as Self
            }

            fn sin_cos(self) -> (Self, Self) {
                let (sin, cos) = crate::elementary::sin_cos(f64::from(self));
                (sin as Self, cos as Self)
            }

            fn atan2(self, x: Self) -> Self {
                crate::elementary::atan2(f64::from(self), f64::from(x)) as Self
            }

            fn abs(self) -> Self {
                <$scalar>::abs(self)
            }

            fn is_finite(self) -> bool {
                <$scalar>::is_finite(self)
            }
        }
    };
}

impl_scalar!(f32);
impl_scalar!(f64);

/// Returns a finite value unchanged, rejecting NaN and infinity.
pub(crate) fn finite<T: Scalar>(value: T) -> Result<T, crate::VioError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(crate::VioError::NonFiniteInput)
}

/// Computes a square root, rejecting non-finite input and negative radicands.
pub fn checked_sqrt<T: Scalar>(value: T) -> Result<T, crate::VioError> {
    if !value.is_finite() {
        return Err(crate::VioError::NonFiniteInput);
    }
    if value < T::ZERO {
        return Err(crate::VioError::InvalidParameter);
    }
    Ok(value.sqrt())
}

/// Computes the sine and cosine of a finite angle in radians.
pub fn checked_sin_cos<T: Scalar>(angle: T) -> Result<(T, T), crate::VioError> {
    if !angle.is_finite() {
        return Err(crate::VioError::NonFiniteInput);
    }
    Ok(angle.sin_cos())
}

/// Computes the angle of a finite, nonzero vector in radians.
pub fn checked_atan2<T: Scalar>(y: T, x: T) -> Result<T, crate::VioError> {
    if !y.is_finite() || !x.is_finite() {
        return Err(crate::VioError::NonFiniteInput);
    }
    if y == T::ZERO && x == T::ZERO {
        return Err(crate::VioError::InvalidParameter);
    }
    Ok(y.atan2(x))
}

#[cfg(test)]
mod tests {
    use super::Scalar;

    fn expression<T: Scalar>(a: T, b: T, c: T, d: T) -> T {
        -(a + b) * c / d
    }

    #[test]
    fn scalar_bound_alone_offers_closed_arithmetic() {
        assert_eq!(expression(1.0_f32, 2.0, 4.0, 8.0), -1.5);
        assert_eq!(expression(1.0_f64, 2.0, 4.0, 8.0), -1.5);
    }
}
