//! Cost of `So3::compose` against a plain 3x3 product without the correction step.

use core::ops::{Add, Div, Mul, Neg, Sub};
use std::hint::black_box;
use std::time::Instant;
use vio_math::{Matrix, Scalar, So3, Vec3};

const CALLS: usize = 1_000_000;
const ROUNDS: usize = 7;

/// The textbook product `a * b`, with no finiteness check and no correction.
fn plain_product<T>(a: &[[T; 3]; 3], b: &[[T; 3]; 3]) -> [[T; 3]; 3]
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{
    core::array::from_fn(|i| {
        core::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

fn rotation(vector: [f64; 3]) -> So3<f64> {
    So3::exp(&Vec3::from_rows(vector.map(|x| [x]))).unwrap()
}

#[test]
fn plain_product_agrees_with_compose() {
    let a = rotation([0.3, 0.0, 0.0]);
    let b = rotation([0.0, 0.4, 0.0]);
    let plain = plain_product(&a.matrix().into_rows(), &b.matrix().into_rows());
    let composed: Matrix<f64, 3, 3> = a.compose(&b).unwrap().matrix();
    for (p, c) in plain
        .iter()
        .flatten()
        .zip(composed.into_rows().iter().flatten())
    {
        assert!((p - c).abs() < 1e-12, "plain {p} compose {c}");
    }
}

/// Nanoseconds per call of `step` chained over `inputs`, best of `ROUNDS`, and the last result.
fn time<A: Copy>(start: A, inputs: &[A], step: impl Fn(&A, &A) -> A) -> (f64, A) {
    let round = || {
        let inputs = black_box(inputs);
        let mut acc = black_box(start);
        let clock = Instant::now();
        for input in inputs.iter().cycle().take(CALLS) {
            acc = step(&acc, input);
        }
        let acc = black_box(acc);
        (clock.elapsed().as_secs_f64() * 1e9 / CALLS as f64, acc)
    };
    (1..ROUNDS).map(|_| round()).fold(
        round(),
        |best, next| {
            if next.0 < best.0 {
                next
            } else {
                best
            }
        },
    )
}

fn report<T>(label: &str, tolerance: f64)
where
    T: Scalar + From<f32> + From<u8> + Into<f64>,
    T: Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
    T: Div<Output = T> + Neg<Output = T>,
{
    let chain: Vec<So3<T>> = (1..=64u8)
        .map(|k| {
            let k = f32::from(k);
            let vector = [0.01 * k, -0.007 * k, 0.3];
            So3::exp(&Vec3::from_rows(vector.map(|x| [T::from(x)]))).unwrap()
        })
        .collect();
    let rows: Vec<[[T; 3]; 3]> = chain.iter().map(|r| r.matrix().into_rows()).collect();
    let identity = So3::<T>::identity();
    let (composed, rotation) = time(identity, &chain, |a, b| a.compose(b).unwrap());
    let (plain, product) = time(identity.matrix().into_rows(), &rows, plain_product);
    for (c, p) in rotation
        .matrix()
        .into_rows()
        .iter()
        .flatten()
        .zip(product.iter().flatten())
    {
        let (c, p): (f64, f64) = ((*c).into(), (*p).into());
        assert!((c - p).abs() < tolerance, "{label}: compose {c} plain {p}");
    }
    let ratio = composed / plain;
    println!("{label}: compose {composed:.2} ns, plain {plain:.2} ns, ratio {ratio:.2}");
}

#[test]
#[ignore = "timing measurement; run in release with --ignored --nocapture"]
fn compose_cost_against_plain_product() {
    report::<f32>("f32", 1e-2);
    report::<f64>("f64", 1e-9);
}
