//! Cost of the software `sqrt`, `sin_cos` and `atan2` against the `std` functions.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;
use vio_math::{checked_atan2, checked_sin_cos, Scalar};

const CALLS: usize = 1_000_000;
const ROUNDS: usize = 7;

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

/// Nanoseconds per call of `f` on independent inputs, summed, best of `ROUNDS`.
fn time(inputs: &[(f64, f64)], f: impl Fn(f64, f64) -> f64) -> f64 {
    (0..ROUNDS)
        .map(|_| {
            let inputs = black_box(inputs);
            let mut sum = 0.0;
            let clock = Instant::now();
            for &(a, b) in inputs.iter().cycle().take(CALLS) {
                sum += f(a, b);
            }
            black_box(sum);
            clock.elapsed().as_secs_f64() * 1e9 / CALLS as f64
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "timing measurement; run in release with --ignored --nocapture"]
fn elementary_cost_against_std() {
    let inputs = inputs();
    for (name, ours, theirs) in [
        ("sqrt", time(&inputs, our_sqrt), time(&inputs, std_sqrt)),
        (
            "sin_cos",
            time(&inputs, our_sin_cos),
            time(&inputs, std_sin_cos),
        ),
        ("atan2", time(&inputs, our_atan2), time(&inputs, std_atan2)),
    ] {
        let ratio = ours / theirs;
        println!("{name}: vio-math {ours:.2} ns, std {theirs:.2} ns, ratio {ratio:.2}");
    }
}
