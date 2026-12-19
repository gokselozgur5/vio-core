use crate::polynomial::{add_product, Cubic, Linear};

/// Expands det(E) and the nine entries of 2 E E^T E - trace(E E^T) E.
pub(super) fn constraints(e: &[[Linear; 3]; 3]) -> [Cubic; 10] {
    let mut equations = [[0.0; 20]; 10];
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        add_product(&mut equations[9], 1.0, e[0][i], e[1][j], e[2][k]);
        add_product(&mut equations[9], -1.0, e[0][i], e[1][k], e[2][j]);
    }
    for (index, equation) in equations[..9].iter_mut().enumerate() {
        let (row, col) = (index / 3, index % 3);
        for other in e {
            for (k, &entry) in other.iter().enumerate() {
                add_product(equation, 2.0, e[row][k], entry, other[col]);
                add_product(equation, -1.0, entry, entry, e[row][col]);
            }
        }
    }
    equations
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Checks the essential variety and all five epipolar equations at unit scale.
pub(super) fn validate(mut flat: [f64; 9], rays: &[[f64; 9]; 5]) -> Option<[f64; 9]> {
    const TOLERANCE: f64 = 1e-7;
    let mut largest = 0;
    for (i, value) in flat.iter().enumerate() {
        if value.abs() > flat[largest].abs() {
            largest = i;
        }
    }
    let norm = vio_math::Scalar::sqrt(dot(&flat, &flat));
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    let scale = norm.copysign(flat[largest]);
    flat = flat.map(|v| v / scale);
    if rays.iter().any(|row| dot(row, &flat).abs() > TOLERANCE) {
        return None;
    }

    let e = [
        [flat[0], flat[1], flat[2]],
        [flat[3], flat[4], flat[5]],
        [flat[6], flat[7], flat[8]],
    ];
    let det: f64 = (0..3)
        .map(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            e[0][i] * (e[1][j] * e[2][k] - e[1][k] * e[2][j])
        })
        .sum();
    let cubic_valid = e.iter().all(|row| {
        row.iter().enumerate().all(|(c, &value)| {
            let product: f64 = e.iter().map(|other| dot(row, other) * other[c]).sum();
            (2.0 * product - value).abs() <= TOLERANCE
        })
    });
    (det.abs() <= TOLERANCE && cubic_valid).then_some(flat)
}
