mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// An IEEE-754 scalar supported by the math primitives.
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
