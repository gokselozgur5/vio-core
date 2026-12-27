//! The software square root is correctly rounded.

#![forbid(unsafe_code)]

use vio_math::Scalar;

fn check(value: f64) {
    let actual = Scalar::sqrt(value);
    let expected = f64::sqrt(value);
    assert_eq!(actual.to_bits(), expected.to_bits(), "sqrt({value:e})");
}

#[test]
fn matches_the_standard_library_at_the_edges() {
    let smallest = f64::from_bits(1);
    let below_four = 3.999_999_999_999_999_6;
    for value in [2.0, below_four, smallest, f64::MIN_POSITIVE, f64::MAX] {
        check(value);
    }
}

#[test]
fn matches_the_standard_library_on_seeded_values() {
    // SplitMix64 over all positive finite bit patterns, subnormals included.
    let mut state = 681_u64;
    for _ in 0..2_000_000 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let value = f64::from_bits((mixed ^ (mixed >> 31)) >> 1);
        if value.is_finite() {
            check(value);
        }
    }
}

#[test]
fn matches_the_standard_library_at_every_exponent_boundary() {
    // The first and last 200 bit patterns of every finite exponent field.
    for exponent in 0..2047_u64 {
        for offset in 0..200 {
            check(f64::from_bits((exponent << 52) + offset));
            check(f64::from_bits(((exponent + 1) << 52) - 1 - offset));
        }
    }
}
