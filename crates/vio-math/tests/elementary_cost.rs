//! Cost of the software `sqrt`, `sin_cos` and `atan2` against the `std` functions.

#![forbid(unsafe_code)]

use vio_math::{checked_atan2, checked_sin_cos, Scalar};

/// Arguments `(a, b)` in one turn; `atan2` takes them shifted into all four quadrants.
fn inputs() -> Vec<(f64, f64)> {
    let at = |k: u32| (f64::from(k) + 0.5) * 1e-4;
    Vec::from_iter((0..65_536).map(|k| (at(k), at(k * 7919 % 65_536))))
}

fn our_sqrt(a: f64, _: f64) -> f64 {
    Scalar::sqrt(a)
}

fn our_sin_cos(a: f64, _: f64) -> f64 {
    let (sin, cos) = checked_sin_cos(a).unwrap();
    sin + cos
}

fn our_atan2(a: f64, b: f64) -> f64 {
    checked_atan2(a - 3.0, b - 3.0).unwrap()
}

fn std_sqrt(a: f64, _: f64) -> f64 {
    a.sqrt()
}

fn std_sin_cos(a: f64, _: f64) -> f64 {
    let (sin, cos) = a.sin_cos();
    sin + cos
}

fn std_atan2(a: f64, b: f64) -> f64 {
    (a - 3.0).atan2(b - 3.0)
}

#[test]
fn software_functions_agree_with_std() {
    for (a, b) in inputs() {
        for (ours, theirs) in [
            (our_sqrt(a, b), std_sqrt(a, b)),
            (our_sin_cos(a, b), std_sin_cos(a, b)),
            (our_atan2(a, b), std_atan2(a, b)),
        ] {
            assert!((ours - theirs).abs() < 1e-12, "{ours} {theirs} at {a} {b}");
        }
    }
}
