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
    for _ in 0..4 {
        root = 0.5 * (root + value / root);
    }
    round_root(value, root) * scale
}

// Settles the last place exactly. A midpoint square has too many bits to equal
// a double, so there is no tie and the result is the nearest one.
fn round_root(value: f64, mut root: f64) -> f64 {
    while !midpoint_above_exceeds(root, value) {
        root = f64::from_bits(root.to_bits() + 1);
    }
    loop {
        let below = f64::from_bits(root.to_bits() - 1);
        if !midpoint_above_exceeds(below, value) {
            return root;
        }
        root = below;
    }
}

// Whether the square of the midpoint between a positive normal `root` and the
// next double exceeds the positive normal `value`, in integer arithmetic.
// Precondition: `root` is within a few units of the true root. The difference of
// the two sides then fits in `i64`, so their low 64 bits give its exact sign.
fn midpoint_above_exceeds(root: f64, value: f64) -> bool {
    let split = |x: f64| {
        let bits = x.to_bits();
        let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
        (mantissa, (bits >> 52) as i32 - 1075)
    };
    let (root, root_exponent) = split(root);
    let (value, value_exponent) = split(value);
    let midpoint = 2 * root + 1;
    // The shift is below 64 and drops high bits of `value` on purpose.
    let scaled = value << (value_exponent - 2 * root_exponent + 2);
    (midpoint.wrapping_mul(midpoint).wrapping_sub(scaled) as i64) > 0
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

// Least-significant limb first, storing floor((2 / pi) * 2^1344).
const TWO_OVER_PI: [u64; 21] = [
    0xa9e3_9161_5ee6_1b08,
    0xf0cf_bc20_9af4_361d,
    0x5603_3046_fc7b_6bab,
    0x6bfb_5fb1_1f8d_5d08,
    0x3d07_39f7_8a52_92ea,
    0x7527_bac7_ebe5_f17b,
    0x4f46_3f66_9e5f_ea2d,
    0x6d36_7ecf_27cb_09b7,
    0xef2f_118b_5a0a_6d1f,
    0x1ff8_97ff_de05_980f,
    0x9c84_5f8b_bdf9_283b,
    0x3991_d639_8353_39f4,
    0xe99c_7026_b45f_7e41,
    0xe882_35f5_2ebb_4484,
    0xfe1d_eb1c_b129_a73e,
    0x0649_2eea_09d1_921c,
    0xb724_6e3a_424d_d2e0,
    0xfe51_63ab_debb_c561,
    0xdb62_9599_3c43_9041,
    0xfc27_57d1_f534_ddc0,
    0xa2f9_836e_4e44_1529,
];

// Takes a positive finite input above pi/4 and returns the nearest quadrant
// and a remainder in [-pi/4, pi/4]. The quotient never needs to fit an integer.
fn reduce_angle(value: f64) -> (u64, f64) {
    let bits = value.to_bits();
    let exponent = (bits >> 52) as usize;
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let shift = 64 * TWO_OVER_PI.len() + 52 + 1023 - exponent;
    let mut product = [0_u64; TWO_OVER_PI.len() + 1];
    let mut carry = 0;
    for (out, limb) in product.iter_mut().zip(TWO_OVER_PI) {
        let partial = u128::from(limb) * u128::from(significand) + carry;
        *out = partial as u64;
        carry = partial >> 64;
    }
    product[TWO_OVER_PI.len()] = carry as u64;

    let bit = |index: usize| (product[index / 64] >> (index % 64)) & 1;
    let round_up = bit(shift - 1);
    let quadrant = (bit(shift) + 2 * bit(shift + 1) + round_up) % 4;

    // Negate before conversion when rounding up to avoid subtracting two
    // nearly equal floating-point values near a quadrant boundary.
    if round_up != 0 {
        let mut carry = true;
        for limb in &mut product {
            (*limb, carry) = (!*limb).overflowing_add(u64::from(carry));
        }
    }
    let top = (shift - 1) / 64;
    let width = shift - 64 * top;
    product[top] &= u64::MAX >> (64 - width);
    const LIMB_SCALE: f64 = 1.0 / 18_446_744_073_709_551_616.0;
    let mut fraction = 0.0;
    for limb in &product[..top] {
        fraction = (fraction + *limb as f64) * LIMB_SCALE;
    }
    let scale = f64::from_bits((1023 - width as u64) << 52);
    let remainder = (fraction + product[top] as f64) * scale * core::f64::consts::FRAC_PI_2;
    (quadrant, if round_up == 0 { remainder } else { -remainder })
}

pub(crate) fn sin_cos(value: f64) -> (f64, f64) {
    use core::f64::consts::FRAC_PI_4;

    if !value.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if value == 0.0 {
        return (value, 1.0);
    }
    let magnitude = value.abs();
    let (quadrant, angle) = if magnitude <= FRAC_PI_4 {
        (0, magnitude)
    } else {
        reduce_angle(magnitude)
    };

    // Evaluate the Taylor polynomials on the reduced interval.
    let square = -angle * angle;
    let (mut sin_factor, mut cos) = (1.0, 1.0);
    for n in (1..=9).rev() {
        let even = f64::from(2 * n);
        sin_factor = 1.0 + square * sin_factor / (even * (even + 1.0));
        cos = 1.0 + square * cos / (even * (even - 1.0));
    }
    let sin = angle * sin_factor;
    let (sin, cos) = match quadrant {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    };
    (if value.is_sign_negative() { -sin } else { sin }, cos)
}

fn nearest_i32(value: f64) -> i32 {
    if value >= 0.0 {
        (value + 0.5) as i32
    } else {
        (value - 0.5) as i32
    }
}

fn times_pow2(value: f64, exponent: i32) -> f64 {
    let power = |shift: i32| f64::from_bits(((shift + 1023) as u64) << 52);
    if exponent > 1023 {
        value * power(1023) * power(exponent - 1023)
    } else if exponent < -1022 {
        value * power(-1022) * power(exponent + 1022)
    } else {
        value * power(exponent)
    }
}

/// Computes e^value, overflowing to infinity and underflowing to zero.
pub(crate) fn exp(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if value > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if value < -745.133_219_101_941_1 {
        return 0.0;
    }
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let n = nearest_i32(value / core::f64::consts::LN_2);
    let remainder = (value - f64::from(n) * LN2_HI) - f64::from(n) * LN2_LO;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1;
    while k <= 18 {
        term *= remainder / f64::from(k);
        sum += term;
        k += 1;
    }
    times_pow2(sum, n)
}

/// Computes e^value - 1 without cancellation near zero.
pub(crate) fn expm1(value: f64) -> f64 {
    if !value.is_finite() {
        return if value.is_nan() {
            f64::NAN
        } else if value.is_sign_positive() {
            f64::INFINITY
        } else {
            -1.0
        };
    }
    if value.abs() < 0.5 {
        let mut term = value;
        let mut sum = value;
        let mut k = 2;
        while k <= 20 {
            term *= value / f64::from(k);
            sum += term;
            k += 1;
        }
        return sum;
    }
    exp(value) - 1.0
}

/// Computes the natural logarithm of a positive value.
pub(crate) fn ln(value: f64) -> f64 {
    if value.is_nan() || value < 0.0 {
        return f64::NAN;
    }
    if value == 0.0 {
        return f64::NEG_INFINITY;
    }
    if value == f64::INFINITY {
        return f64::INFINITY;
    }

    let mut bits = value.to_bits();
    let mut exponent_adjust = 0_i32;
    if value < f64::MIN_POSITIVE {
        bits = (value * 18_014_398_509_481_984.0).to_bits();
        exponent_adjust = -54;
    }
    let mut exponent = ((bits >> 52) as i32) - 1023 + exponent_adjust;
    let mut mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if mantissa > core::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let scaled = (mantissa - 1.0) / (mantissa + 1.0);
    let square = scaled * scaled;
    let mut term = scaled;
    let mut sum = scaled;
    let mut denom = 3;
    while denom <= 25 {
        term *= square;
        sum += term / f64::from(denom);
        denom += 2;
    }
    (sum + sum) + f64::from(exponent) * core::f64::consts::LN_2
}
