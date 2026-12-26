use crate::{Matrix, Scalar, Sim3, So3, Vec3, VioError};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Cyclic Jacobi sweeps: eigenvalues on the diagonal, eigenvectors in columns.
fn jacobi<T>(mut a: [[T; 4]; 4]) -> ([T; 4], [[T; 4]; 4])
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let mut v: [[T; 4]; 4] =
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { T::ONE } else { T::ZERO }));
    for _ in 0..16 {
        for (p, q) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            if a[p][q].abs() <= T::EPSILON * T::EPSILON {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (a[p][q] + a[p][q]);
            let step = T::ONE / (tau.abs() + (T::ONE + tau * tau).sqrt());
            let t = if tau < T::ZERO { T::ZERO - step } else { step };
            let c = T::ONE / (T::ONE + t * t).sqrt();
            let s = t * c;
            for row in a.iter_mut().chain(v.iter_mut()) {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            let (upper, lower) = (a[p], a[q]);
            a[p] = core::array::from_fn(|k| c * upper[k] - s * lower[k]);
            a[q] = core::array::from_fn(|k| s * upper[k] + c * lower[k]);
        }
    }
    (core::array::from_fn(|i| a[i][i]), v)
}

/// Rejects unusable input and returns the largest weight.
fn check<T: Scalar>(source: &[Vec3<T>], target: &[Vec3<T>], weights: &[T]) -> Result<T, VioError> {
    if source.len() != weights.len() || target.len() != weights.len() {
        return Err(VioError::InvalidParameter);
    }
    let points = source.iter().chain(target).flat_map(|p| p.into_rows());
    if !points
        .map(|[v]| v)
        .chain(weights.iter().copied())
        .all(T::is_finite)
    {
        return Err(VioError::NonFiniteInput);
    }
    let largest = weights
        .iter()
        .fold(T::ZERO, |m, &w| if w > m { w } else { m });
    if largest == T::ZERO || weights.iter().any(|&w| w < T::ZERO) {
        return Err(VioError::InvalidParameter);
    }
    Ok(largest)
}

/// Running sum that carries what each addition rounds away (Kahan), so the
/// error does not grow with the number of terms.
#[derive(Clone, Copy)]
struct Sum<T> {
    value: T,
    excess: T,
}

impl<T: Scalar + Add<Output = T> + Sub<Output = T>> Sum<T> {
    const ZERO: Self = Sum {
        value: T::ZERO,
        excess: T::ZERO,
    };

    fn add(&mut self, term: T) {
        let term = term - self.excess;
        let next = self.value + term;
        self.excess = next - self.value - term;
        self.value = next;
    }
}

/// Weighted centroids, source-to-target cross covariance and source variance.
struct Moments<T> {
    source: [T; 3],
    target: [T; 3],
    cross: [[T; 3]; 3],
    variance: T,
    /// Cross covariance uncertainty caused by the rounding of the input points.
    rounding: T,
}

/// Weighted mean of the points measured from `origin`.
fn mean<T>(points: &[Vec3<T>], weights: &[T], share: impl Fn(T) -> T, origin: [T; 3]) -> [T; 3]
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let mut sums = [Sum::ZERO; 3];
    for (p, &w) in points.iter().zip(weights) {
        for ((s, [v]), o) in sums.iter_mut().zip(p.into_rows()).zip(origin) {
            s.add(share(w) * (v - o));
        }
    }
    sums.map(|s| s.value)
}

fn moments<T>(source: &[Vec3<T>], target: &[Vec3<T>], weights: &[T]) -> Result<Moments<T>, VioError>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let largest = check(source, target, weights)?;
    // Dividing by the largest weight keeps the weight sum from overflowing.
    let mut total = Sum::ZERO;
    weights.iter().for_each(|&w| total.add(w / largest));
    let total = total.value;
    let share = |w: T| w / largest / total;
    let mut m = Moments {
        source: [T::ZERO; 3],
        target: [T::ZERO; 3],
        cross: [[T::ZERO; 3]; 3],
        variance: T::ZERO,
        rounding: T::ZERO,
    };
    let peak = |v: [T; 3]| {
        v.iter()
            .fold(T::ZERO, |m, x| if x.abs() > m { x.abs() } else { m })
    };
    m.source = mean(source, weights, share, [T::ZERO; 3]);
    m.target = mean(target, weights, share, [T::ZERO; 3]);
    // Those sums lose precision far from the origin, so average what they missed.
    let (near_p, near_q) = (m.source, m.target);
    let rest_p = mean(source, weights, share, near_p);
    let rest_q = mean(target, weights, share, near_q);
    m.source = core::array::from_fn(|i| near_p[i] + rest_p[i]);
    m.target = core::array::from_fn(|i| near_q[i] + rest_q[i]);
    let mut cross = [[Sum::ZERO; 3]; 3];
    let mut variance = Sum::ZERO;
    for ((p, q), &w) in source.iter().zip(target).zip(weights) {
        let (p, q) = (p.into_rows(), q.into_rows());
        let (raw_p, raw_q) = (p.map(|[v]| v), q.map(|[v]| v));
        // Two steps: the rounded centroid would shift every point by its own error.
        let p: [T; 3] = core::array::from_fn(|i| raw_p[i] - near_p[i] - rest_p[i]);
        let q: [T; 3] = core::array::from_fn(|i| raw_q[i] - near_q[i] - rest_q[i]);
        // A stored coordinate is within half a unit in the last place of the real one.
        let half_ulp = T::EPSILON / (T::ONE + T::ONE);
        let noise = |raw, other| share(w) * half_ulp * peak(raw) * peak(other);
        m.rounding = m.rounding + noise(raw_p, q) + noise(raw_q, p);
        for (row, &a) in cross.iter_mut().zip(&p) {
            row.iter_mut()
                .zip(q)
                .for_each(|(s, b)| s.add(share(w) * a * b));
        }
        variance.add(share(w) * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
    }
    m.cross = cross.map(|row| row.map(|s| s.value));
    m.variance = variance.value;
    Ok(m)
}

/// Horn's matrix: its top eigenvector is the best proper rotation as `(w, x, y, z)`.
fn horn<T>(s: [[T; 3]; 3]) -> [[T; 4]; 4]
where
    T: Scalar + Add<Output = T> + Sub<Output = T>,
{
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let (a, b, c) = (yz - zy, zx - xz, xy - yx);
    let (d, e, f) = (xy + yx, zx + xz, yz + zy);
    [
        [xx + yy + zz, a, b, c],
        [a, xx - yy - zz, d, e],
        [b, d, yy - xx - zz, f],
        [c, e, f, zz - xx - yy],
    ]
}

/// Fits `target = scale * rot * source + trans` by weighted least squares.
///
/// The rotation is always proper, including for mirrored targets. Returns
/// `SingularMatrix` when no unique rotation exists (for example collinear
/// points), `InvalidParameter` for unequal lengths, a negative weight or no
/// positive weight, and `NonFiniteInput` for non-finite input or overflow.
///
/// Supported coordinate range: a cloud only a few units in the last place of
/// its coordinates wide is reported as singular. In `f32` this means an extent
/// below roughly one millionth of the distance from the origin. Subtract a
/// common origin from such data before converting it to `f32`.
pub fn estimate_similarity<T>(
    source: &[Vec3<T>],
    target: &[Vec3<T>],
    weights: &[T],
) -> Result<Sim3<T>, VioError>
where
    T: Scalar + From<u8> + From<f32> + Neg<Output = T>,
    T: Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let m = moments(source, target, weights)?;
    if !m.cross.iter().flatten().all(|v| v.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    let mut n = horn(m.cross);
    let size = n
        .iter()
        .flatten()
        .fold(T::ZERO, |x, v| if v.abs() > x { v.abs() } else { x });
    if !size.is_finite() || !m.variance.is_finite() {
        return Err(VioError::NonFiniteInput);
    }
    if size == T::ZERO {
        return Err(VioError::SingularMatrix);
    }
    n = n.map(|row| row.map(|v| v / size));
    let (values, vectors) = jacobi(n);
    let best = (1..4).fold(0, |b, i| if values[i] > values[b] { i } else { b });
    let gap = <T as From<f32>>::from(1024.0) * T::EPSILON;
    // Eight covers both the vector norm and the doubling in Horn's matrix.
    let noise = <T as From<u8>>::from(8) * m.rounding / size;
    let floor = gap * values[best] + noise;
    if (0..4).any(|i| i != best && values[best] - values[i] <= floor) {
        return Err(VioError::SingularMatrix);
    }
    let rot = rotation(vectors.map(|row| row[best]))?;
    let scale = values[best] * size / m.variance;
    if !scale.is_finite() || scale <= T::ZERO {
        return Err(VioError::NonFiniteInput);
    }
    let mut sim = Sim3 {
        scale,
        rot,
        trans: Matrix::from_rows([[T::ZERO]; 3]),
    };
    let moved = sim
        .act(&Matrix::from_rows(m.source.map(|v| [v])))?
        .into_rows();
    let trans: [T; 3] = core::array::from_fn(|i| m.target[i] - moved[i][0]);
    if !trans.iter().all(|v| v.is_finite()) {
        return Err(VioError::NonFiniteInput);
    }
    sim.trans = Matrix::from_rows(trans.map(|v| [v]));
    Ok(sim)
}

fn rotation<T>(q: [T; 4]) -> Result<So3<T>, VioError>
where
    T: Scalar + From<u8> + From<f32> + Neg<Output = T>,
    T: Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let norm = q.iter().fold(T::ZERO, |s, &v| s + v * v).sqrt();
    let [w, x, y, z] = q.map(|v| v / norm);
    let two = <T as From<u8>>::from(2);
    So3::from_matrix(Matrix::from_rows([
        [
            T::ONE - two * (y * y + z * z),
            two * (x * y - w * z),
            two * (x * z + w * y),
        ],
        [
            two * (x * y + w * z),
            T::ONE - two * (x * x + z * z),
            two * (y * z - w * x),
        ],
        [
            two * (x * z - w * y),
            two * (y * z + w * x),
            T::ONE - two * (x * x + y * y),
        ],
    ]))
}
