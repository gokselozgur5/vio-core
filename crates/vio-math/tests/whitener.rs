use vio_math::{Cholesky, Matrix, VioError};

#[test]
fn whitens_correlated_residual_and_jacobian() {
    let covariance = Matrix::from_rows([[4.0_f64, 2.0], [2.0, 2.0]]);
    let residual = Matrix::from_rows([[2.0], [3.0]]);
    let jacobian = Matrix::from_rows([[4.0, 2.0], [5.0, -1.0]]);
    let factor = Cholesky::factor(&covariance, 0.0).unwrap();

    let [[x], [y]] = factor.whiten(&residual).unwrap().into_rows();
    assert_eq!([x, y], [1.0, 2.0]);
    assert_eq!(
        factor.whiten(&jacobian).unwrap().into_rows(),
        [[2.0, 1.0], [3.0, -2.0]]
    );

    // The analytic inverse covariance is [[0.5, -0.5], [-0.5, 1.0]].
    let [[r], [s]] = residual.into_rows();
    let mahalanobis = 0.5 * r * r - r * s + s * s;
    assert_eq!(x * x + y * y, mahalanobis);
}

#[test]
fn rejects_nonpositive_pivots_without_changing_inputs() {
    let residual = Matrix::from_rows([[2.0_f32], [3.0]]);
    let jacobian = Matrix::from_rows([[4.0_f32, 2.0], [5.0, -1.0]]);
    for diagonal in [1.0, 0.5] {
        let covariance = Matrix::from_rows([[4.0_f32, 2.0], [2.0, diagonal]]);
        let whitened = Cholesky::factor(&covariance, 0.0)
            .and_then(|factor| Ok((factor.whiten(&residual)?, factor.whiten(&jacobian)?)));
        assert_eq!(whitened, Err(VioError::SingularMatrix));
        assert_eq!(residual.into_rows(), [[2.0], [3.0]]);
        assert_eq!(jacobian.into_rows(), [[4.0, 2.0], [5.0, -1.0]]);
    }
}
