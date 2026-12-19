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
