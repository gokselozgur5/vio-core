use vio_math::{Matrix, Scalar, Vec3, VioError};

use crate::twopoint::BearingMatch;

pub(super) fn unit(ray: Vec3<f64>) -> Result<[f64; 3], VioError> {
    let values = ray.into_rows().map(|[value]| value);
    if !values.iter().all(|value| value.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let [x, y, z] = values.map(f64::abs);
    let scale = x.max(y).max(z);
    if scale == 0.0 {
        return Err(VioError::InvalidParameter);
    }
    let scaled = values.map(|value| value / scale);
    let [x, y, z] = scaled;
    let length = Scalar::sqrt(x * x + y * y + z * z);
    Ok(scaled.map(|value| value / length))
}

pub(super) fn essential_residual(
    model: &Matrix<f64, 3, 3>,
    pair: &BearingMatch<f64>,
) -> Result<f64, VioError> {
    let source = unit(pair.source)?;
    let destination = unit(pair.destination)?;
    Ok(model
        .into_rows()
        .into_iter()
        .zip(destination)
        .map(|(row, ray)| ray * row.into_iter().zip(source).map(|(a, b)| a * b).sum::<f64>())
        .sum())
}
