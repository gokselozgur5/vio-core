use vio_math::{Matrix, Scalar, VioError};

fn rotate<const N: usize>(a: &mut [[f64; N]; N], basis: &mut [[f64; N]; N], p: usize, q: usize) {
    let (pp, pq, qq) = (a[p][p], a[p][q], a[q][q]);
    let angle = 0.5 * Scalar::atan2(2.0 * pq, pp - qq);
    let (s, c) = Scalar::sin_cos(angle);
    let pair = |x, y| (c * x + s * y, c * y - s * x);
    for (i, vector) in basis.iter_mut().enumerate() {
        (vector[p], vector[q]) = pair(vector[p], vector[q]);
        if i != p && i != q {
            let (left, right) = pair(a[i][p], a[i][q]);
            a[i][p] = left;
            a[p][i] = left;
            a[i][q] = right;
            a[q][i] = right;
        }
    }
    a[p][p] = c * c * pp + 2.0 * c * s * pq + s * s * qq;
    a[q][q] = s * s * pp - 2.0 * c * s * pq + c * c * qq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;
}
