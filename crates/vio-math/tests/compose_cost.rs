//! Cost of `So3::compose` against a plain 3x3 product without the correction step.

use core::ops::{Add, Mul};
use vio_math::{Matrix, So3, Vec3};

/// The textbook product `a * b`, with no finiteness check and no correction.
#[inline(never)]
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
