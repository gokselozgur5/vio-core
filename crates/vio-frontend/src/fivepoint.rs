//! Essential matrix estimation from five calibrated bearing matches.

use vio_math::{Scalar, Vec3, VioError};

use crate::{elimination::reduce, twopoint::BearingMatch};

type EpipolarRows = [[f64; 9]; 5];

fn unit(ray: Vec3<f64>) -> Result<[f64; 3], VioError> {
    let values = ray.into_rows().map(|[v]| v);
    if !values.iter().all(|v| v.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let scale = values.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
    if scale == 0.0 {
        return Err(VioError::InvalidParameter);
    }
    let [x, y, z] = values.map(|v| v / scale);
    let norm = Scalar::sqrt(x * x + y * y + z * z);
    Ok([x / norm, y / norm, z / norm])
}

fn epipolar_rows(matches: &[BearingMatch<f64>; 5]) -> Result<EpipolarRows, VioError> {
    let mut rows = [[0.0; 9]; 5];
    for (row, pair) in rows.iter_mut().zip(matches) {
        let source = unit(pair.source)?;
        let destination = unit(pair.destination)?;
        *row = core::array::from_fn(|i| destination[i / 3] * source[i % 3]);
    }
    Ok(rows)
}

fn null_space(mut rows: EpipolarRows) -> Result<[[f64; 9]; 4], VioError> {
    let columns = reduce(&mut rows, 5, Some(9), 1e-10)?;
    Ok(core::array::from_fn(|free| {
        let mut vector = [0.0; 9];
        vector[columns[5 + free]] = 1.0;
        for (row, &pivot) in rows.iter().zip(&columns) {
            vector[pivot] = -row[5 + free];
        }
        vector
    }))
}
