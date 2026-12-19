mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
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
/// impl Scalar for External {
///     const ZERO: Self = Self(0.0);
///     const ONE: Self = Self(1.0);
///     const EPSILON: Self = Self(f64::EPSILON);
///     const SMALL_ANGLE: Self = Self(1e-8);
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
pub trait Scalar: private::Sealed + Copy + PartialOrd + core::fmt::Debug + 'static {
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: Self;
    /// Threshold for switching to small-angle approximations.
    const SMALL_ANGLE: Self;

    fn sqrt(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, x: Self) -> Self;
    fn abs(self) -> Self;
    fn is_finite(self) -> bool;
}

/// Default floating-point precision for estimation.
pub type EstimatorScalar = f64;

macro_rules! impl_scalar {
    ($scalar:ty, $small_angle:expr) => {
        impl Scalar for $scalar {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const EPSILON: Self = <$scalar>::EPSILON;
            const SMALL_ANGLE: Self = $small_angle;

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

impl_scalar!(f32, 3.452_669_8e-4);
impl_scalar!(f64, 1.490_116_119_384_765_6e-8);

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
