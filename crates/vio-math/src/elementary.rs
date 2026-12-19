//! Software elementary functions for targets without the standard library.

/// Computes a square root with a bounded Newton iteration.
pub(crate) fn sqrt(value: f64) -> f64 {
    if value == 0.0 || value == f64::INFINITY {
        return value;
    }
    if value < 0.0 || value.is_nan() {
        return f64::NAN;
    }

    // Normalize subnormals with an even power of two so the root scales exactly.
    let (value, scale) = if value < f64::MIN_POSITIVE {
        (value * 18_014_398_509_481_984.0, 1.0 / 134_217_728.0)
    } else {
        (value, 1.0)
    };
    let mut root = f64::from_bits((value.to_bits() >> 1) + (0x3ff0_0000_0000_0000 >> 1));
    for _ in 0..6 {
        root = 0.5 * (root + value / root);
    }
    root * scale
}

/// Computes the principal angle, including IEEE signed-zero and infinity cases.
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let (y_abs, x_abs) = (y.abs(), x.abs());
    let angle = if y_abs == 0.0 {
        0.0
    } else if y_abs == x_abs {
        FRAC_PI_4
    } else if y_abs > x_abs {
        FRAC_PI_2 - atan_unit(x_abs / y_abs)
    } else {
        atan_unit(y_abs / x_abs)
    };
    let angle = if x.is_sign_negative() {
        PI - angle
    } else {
        angle
    };
    angle.copysign(y)
}

fn atan_unit(ratio: f64) -> f64 {
    use core::f64::consts::FRAC_PI_4;

    // Translate toward pi/4 so the series argument stays within sqrt(2) - 1.
    let (offset, argument) = if ratio > 0.414_213_562_373_095 {
        (FRAC_PI_4, (ratio - 1.0) / (ratio + 1.0))
    } else {
        (0.0, ratio)
    };
    let square = -argument * argument;
    let mut polynomial = 0.0;
    for n in (1..=23).rev() {
        polynomial = square * (1.0 / f64::from(2 * n + 1) + polynomial);
    }
    offset + (argument + argument * polynomial)
}
