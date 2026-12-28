use core::ops::{Add, Div, Mul, Neg, Sub};

use vio_math::{Matrix, Scalar, Vec3, VioError};

use crate::{BearingJacobian, CameraModel, Pinhole, ProjectionJacobian};

/// Brown-Conrady distortion of normalized camera coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadTan<T: Scalar> {
    coefficients: [T; 4],
}

impl<T: Scalar> RadTan<T> {
    /// Constructs distortion from finite coefficients in order `[k1, k2, p1, p2]`.
    ///
    /// The model omits higher radial orders, rational radial terms, thin-prism
    /// terms, and sensor tilt.
    pub fn new(coefficients: [T; 4]) -> Result<Self, VioError> {
        if !coefficients.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Self { coefficients })
    }
}

impl<T: Scalar + Add<Output = T> + Mul<Output = T>> RadTan<T> {
    /// Applies distortion to finite normalized coordinates.
    pub fn distort(&self, [x, y]: [T; 2]) -> Result<[T; 2], VioError> {
        if ![x, y].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if self.coefficients == [T::ZERO; 4] {
            return Ok([x, y]);
        }
        let [k1, k2, p1, p2] = self.coefficients;
        let two = T::ONE + T::ONE;
        let r2 = x * x + y * y;
        let radial = T::ONE + r2 * (k1 + r2 * k2);
        let distorted = [
            x * radial + two * p1 * x * y + p2 * (r2 + two * x * x),
            y * radial + p1 * (r2 + two * y * y) + two * p2 * x * y,
        ];
        if !distorted.into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(distorted)
    }

    /// Returns the derivative of distorted coordinates with respect to the
    /// undistorted normalized coordinates.
    pub fn distortion_jacobian(&self, [x, y]: [T; 2]) -> Result<Matrix<T, 2, 2>, VioError> {
        if ![x, y].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if self.coefficients == [T::ZERO; 4] {
            return Ok(Matrix::from_rows([[T::ONE, T::ZERO], [T::ZERO, T::ONE]]));
        }
        let [k1, k2, p1, p2] = self.coefficients;
        let two = T::ONE + T::ONE;
        let six = two + two + two;
        let r2 = x * x + y * y;
        let radial = T::ONE + r2 * (k1 + r2 * k2);
        let slope = two * (k1 + two * k2 * r2);
        let cross = x * y * slope + two * (p1 * x + p2 * y);
        let rows = [
            [radial + x * x * slope + two * p1 * y + six * p2 * x, cross],
            [cross, radial + y * y * slope + six * p1 * y + two * p2 * x],
        ];
        if !rows.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(Matrix::from_rows(rows))
    }
}

impl<T> RadTan<T>
where
    T: Scalar + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Projects through this distortion and the supplied pinhole calibration.
    ///
    /// Returns `InvalidProjection` at or past the radius where the radial
    /// distortion stops growing. The tangential terms are left out of that
    /// limit, so it also refuses a point unless the determinant of
    /// [`Self::distortion_jacobian`] is positive on the whole segment from the
    /// axis to it.
    pub fn project(&self, camera: &Pinhole<T>, point: &Vec3<T>) -> Result<[T; 2], VioError> {
        let [x, y] = Self::normalized_point(point)?;
        self.check_radial_limit([x, y])?;
        let [xd, yd] = self.distort([x, y])?;
        self.check_fold([x, y])?;
        camera.project(&Vec3::from_rows([[xd], [yd], [T::ONE]]))
    }

    /// Returns projection derivatives in calibration order
    /// `[fx, fy, cx, cy, k1, k2, p1, p2]`. Distortion columns vanish on axis.
    ///
    /// Returns `InvalidProjection` at or past the radius where the radial
    /// distortion stops growing, and where [`Self::project`] finds the
    /// distortion folded.
    pub fn project_with_intrinsics(
        &self,
        camera: &Pinhole<T>,
        point: &Vec3<T>,
    ) -> Result<ProjectionJacobian<T>, VioError> {
        let (pixel, point_rows, [x, y], [xd, yd]) = self.project_point(camera, point)?;
        let [fx, fy, _, _] = camera.intrinsics();
        let two = T::ONE + T::ONE;
        let r2 = x * x + y * y;
        let xy2 = two * x * y;
        let mut intrinsics = [[T::ZERO; 8]; 2];
        intrinsics[0][0] = xd;
        intrinsics[1][1] = yd;
        intrinsics[0][2] = T::ONE;
        intrinsics[1][3] = T::ONE;
        intrinsics[0][4..]
            .copy_from_slice(&[x * r2, x * r2 * r2, xy2, r2 + two * x * x].map(|v| fx * v));
        intrinsics[1][4..]
            .copy_from_slice(&[y * r2, y * r2 * r2, r2 + two * y * y, xy2].map(|v| fy * v));
        if !intrinsics.into_iter().flatten().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok(ProjectionJacobian {
            pixel,
            point: Matrix::from_rows(point_rows),
            intrinsics: Matrix::from_rows(intrinsics),
        })
    }

    /// Returns the pixel, its point derivative, and the normalized coordinates
    /// before and after distortion.
    #[allow(clippy::type_complexity)]
    fn project_point(
        &self,
        camera: &Pinhole<T>,
        point: &Vec3<T>,
    ) -> Result<([T; 2], [[T; 3]; 2], [T; 2], [T; 2]), VioError> {
        let [x, y] = Self::normalized_point(point)?;
        self.check_radial_limit([x, y])?;
        let [xd, yd] = self.distort([x, y])?;
        self.check_fold([x, y])?;
        let pixel = camera.project(&Vec3::from_rows([[xd], [yd], [T::ONE]]))?;
        let [fx, fy, _, _] = camera.intrinsics();
        let [[_], [_], [z]] = point.into_rows();
        let distortion = self.distortion_jacobian([x, y])?.into_rows();
        let rows = core::array::from_fn(|i| {
            let [a, b] = distortion[i].map(|v| [fx, fy][i] * v / z);
            [a, b, T::ZERO - (a * x + b * y)]
        });
        if !rows.iter().flatten().copied().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        Ok((pixel, rows, [x, y], [xd, yd]))
    }

    fn normalized_point(point: &Vec3<T>) -> Result<[T; 2], VioError> {
        let [[x], [y], [z]] = point.into_rows();
        if ![x, y, z].into_iter().all(Scalar::is_finite) {
            return Err(VioError::NonFiniteInput);
        }
        if z <= T::ZERO {
            return Err(VioError::InvalidProjection);
        }
        Ok([x / z, y / z])
    }

    /// Smallest positive root in `s = r^2` of `1 + 3 k1 s + 5 k2 s^2`, the
    /// derivative of the distorted radius.
    fn radial_limit(&self) -> Option<T> {
        let [k1, k2, _, _] = self.coefficients;
        // The distorted radius never stops growing.
        if k1 >= T::ZERO && k2 >= T::ZERO {
            return None;
        }
        let two = T::ONE + T::ONE;
        let three = two + T::ONE;
        let nine = three * three;
        let twenty = two * (nine + T::ONE);
        let q = nine * k1 * k1 - twenty * k2;
        if q < T::ZERO {
            return None;
        }
        let d = q.sqrt() - three * k1;
        (d > T::ZERO).then(|| two / d)
    }

    fn check_radial_limit(&self, [x, y]: [T; 2]) -> Result<(), VioError> {
        match self.radial_limit() {
            Some(limit) if x * x + y * y >= limit => Err(VioError::InvalidProjection),
            _ => Ok(()),
        }
    }

    /// Refuses a point at or past a fold of the tangential terms: the
    /// determinant of the Jacobian must be positive at the point and on the
    /// whole segment from the axis to it. A segment that cannot be decided
    /// within the subdivision depth is refused, unless the two parts of
    /// [`Self::positive_split_at_one`] decide it.
    ///
    /// A point is also refused as undecided when its coefficients overflow and
    /// the split parts overflow too or its radius is at most 1.
    fn check_fold(&self, point: [T; 2]) -> Result<(), VioError> {
        let [_, _, p1, p2] = self.coefficients;
        if p1 == T::ZERO && p2 == T::ZERO {
            return Ok(());
        }
        let rows = self.distortion_jacobian(point)?.into_rows();
        // Scale before taking the determinant to avoid overflow.
        let scale = rows
            .into_iter()
            .flatten()
            .map(Scalar::abs)
            .fold(T::ONE, |m, v| if v > m { v } else { m });
        let [[a, b], [c, d]] = rows.map(|row| row.map(|value| value / scale));
        if a * d - b * c <= T::ZERO {
            return Err(VioError::InvalidProjection);
        }
        let segment = self.segment_determinant(point);
        let decided = segment.into_iter().all(Scalar::is_finite) && positive(segment, MAX_DEPTH);
        if !decided && !self.positive_split_at_one(point) {
            return Err(VioError::InvalidProjection);
        }
        Ok(())
    }

    /// Proves the determinant positive on the segment in two parts, split at
    /// radius 1, for a point farther than that. The far part is decided in
    /// `u = 1 / s`, with `s` the radius, so its length needs no halvings.
    fn positive_split_at_one(&self, [x, y]: [T; 2]) -> bool {
        let r = (x * x + y * y).sqrt();
        if !r.is_finite() || r <= T::ONE {
            return false;
        }
        let direction = [x / r, y / r];
        let near = self.segment_determinant(direction);
        // Reversed, with `n` the degree of `D` along the direction, the
        // coefficients give `u^n D(1 / u)`, of the sign of `D`.
        let mut reversed = self.determinant_powers(direction);
        reversed.reverse();
        // A zero leading coefficient is a factor `u`, which could underflow.
        while reversed[0] == T::ZERO {
            reversed.rotate_left(1);
        }
        let mut d = bernstein(reversed);
        // One de Casteljau pass keeps the part `[1 / r, 1]`.
        let t = T::ONE / r;
        let mut far = d;
        for k in 1..=8 {
            for i in 0..=8 - k {
                d[i] = (T::ONE - t) * d[i] + t * d[i + 1];
            }
            far[8 - k] = d[8 - k];
        }
        [near, far]
            .into_iter()
            .all(|part| part.into_iter().all(Scalar::is_finite) && positive(part, MAX_DEPTH))
    }

    /// Bernstein coefficients on `t` in `[0, 1]`, times 280, of the determinant
    /// of the distortion Jacobian at `t * (x, y)`, of degree 8 in `t`.
    fn segment_determinant(&self, point: [T; 2]) -> [T; 9] {
        bernstein(self.determinant_powers(point))
    }

    /// Power coefficients in `t`, lowest degree first, of the same determinant.
    fn determinant_powers(&self, [x, y]: [T; 2]) -> [T; 9] {
        let [k1, k2, p1, p2] = self.coefficients;
        let two = T::ONE + T::ONE;
        let three = two + T::ONE;
        let four = two + two;
        let eight = four + four;
        let r2 = x * x + y * y;
        let (a, b) = (k1 * r2, k2 * r2 * r2);
        let m = p1 * y + p2 * x;
        let tangential = four * four * m * m - four * r2 * (p1 * p1 + p2 * p2);
        [
            T::ONE,
            eight * m,
            four * a + tangential,
            (eight + four) * a * m,
            three * a * a + (four + two) * b,
            four * four * b * m,
            eight * a * b,
            T::ZERO,
            (four + T::ONE) * b * b,
        ]
    }

    /// Recovers a unit camera-frame bearing on the local inverse branch.
    /// Returns `InvalidProjection` when the solve ends at a point that
    /// [`Self::project`] refuses as past the radial limit or folded.
    pub fn unproject(&self, camera: &Pinhole<T>, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        let [[xd], [yd], [_]] = camera.unproject(pixel)?.into_rows();
        let [x, y] = self.undistort([xd, yd])?;
        self.check_radial_limit([x, y])?;
        self.check_fold([x, y])?;
        let scale = if x.abs() > y.abs() { x.abs() } else { y.abs() };
        let scale = if scale > T::ONE { scale } else { T::ONE };
        let [x, y, z] = [x / scale, y / scale, T::ONE / scale];
        let norm = (x * x + y * y + z * z).sqrt();
        Ok(Vec3::from_rows([[x / norm], [y / norm], [z / norm]]))
    }

    /// Returns the unit bearing and its pixel and calibration derivatives.
    /// On axis the pixel derivative has transverse entries `1/fx` and `1/fy`.
    /// The derivative describes the local inverse branch selected by Newton iteration.
    pub fn unproject_with_jacobians(
        &self,
        camera: &Pinhole<T>,
        pixel: &[T; 2],
    ) -> Result<BearingJacobian<T>, VioError> {
        let bearing = self.unproject(camera, pixel)?;
        BearingJacobian::from_projection(bearing, self.project_with_intrinsics(camera, &bearing)?)
    }

    /// Recovers normalized coordinates using at most 20 Newton updates per solve.
    /// The solve starts at the distorted coordinates and finds a local root.
    /// A root is regular when it is inside the radial limit and not at or past
    /// a fold of the tangential terms. A first root that is not regular is
    /// retried from another start in three cases: `k1` and `k2` nonnegative and
    /// not both zero, halving the target while its radial image stays at or
    /// past the target; `k1 < 0` and `k2 > 0` without a radial limit, for every
    /// nonzero target, from the halved target when it lies beyond twice the
    /// inflection radius, else from twice that radius; `k1 > 0` and `k2 < 0`,
    /// from inside the inflection radius. If that finds no regular
    /// root, the target is approached from the axis in 16 steps, each solve
    /// starting at the previous root.
    ///
    /// When no regular root is found, the first result is returned if it is
    /// inside the radial limit, else the retry root if it is inside, else the
    /// first result, error included. A folded root is therefore not refused here.
    /// Returns `SingularMatrix` for an ill-conditioned Jacobian and
    /// `ConvergenceFailure` when the forward residual remains too large. The
    /// residual of each coordinate is measured against the larger of the target
    /// and the sum of the absolute distortion terms at the root.
    pub fn undistort(&self, target: [T; 2]) -> Result<[T; 2], VioError> {
        let inside = |root: [T; 2]| self.check_radial_limit(root).is_ok();
        let regular = |root: [T; 2]| inside(root) && self.check_fold(root).is_ok();
        let first = self.solve(target, target);
        if first.is_ok_and(regular) {
            return first;
        }
        let retry = self
            .initial_estimate(target)
            .map(|near| self.solve(target, near));
        if let Some(Ok(root)) = retry {
            if regular(root) {
                return Ok(root);
            }
        }
        if let Some(root) = self.continuation(target).filter(|&root| regular(root)) {
            return Ok(root);
        }
        match retry {
            Some(Ok(root)) if !first.is_ok_and(inside) && inside(root) => Ok(root),
            _ => first,
        }
    }

    /// Follows the root from the axis while the target grows to `target`.
    fn continuation(&self, [x, y]: [T; 2]) -> Option<[T; 2]> {
        // An infinite target would pass the relative residual test of `solve`.
        if ![x, y].into_iter().all(Scalar::is_finite) {
            return None;
        }
        let two = T::ONE + T::ONE;
        let four = two + two;
        let step = T::ONE / (four * four);
        let (mut s, mut estimate) = (T::ZERO, [T::ZERO; 2]);
        for _ in 0..16 {
            s = s + step;
            estimate = self.solve([s * x, s * y], estimate).ok()?;
        }
        Some(estimate)
    }

    /// Sums of the absolute terms of [`Self::distort`], which bound its rounding.
    fn magnitude(&self, [x, y]: [T; 2]) -> [T; 2] {
        let [k1, k2, p1, p2] = self.coefficients.map(Scalar::abs);
        let (x, y) = (x.abs(), y.abs());
        let two = T::ONE + T::ONE;
        let r2 = x * x + y * y;
        let radial = T::ONE + r2 * (k1 + r2 * k2);
        [
            x * radial + two * p1 * x * y + p2 * (r2 + two * x * x),
            y * radial + p1 * (r2 + two * y * y) + two * p2 * x * y,
        ]
    }

    fn solve(&self, target: [T; 2], start: [T; 2]) -> Result<[T; 2], VioError> {
        const MAX_UPDATES: usize = 20;
        let tolerance = (T::EPSILON + T::EPSILON) + (T::EPSILON + T::EPSILON);
        let mut estimate = start;
        for updates in 0..=MAX_UPDATES {
            let [x, y] = self.distort(estimate)?;
            let residual = [x - target[0], y - target[1]];
            let rows = self.distortion_jacobian(estimate)?.into_rows();
            // Scale before taking the determinant to avoid overflow.
            let scale =
                rows.into_iter()
                    .flatten()
                    .map(Scalar::abs)
                    .fold(
                        T::ONE,
                        |largest, value| if value > largest { value } else { largest },
                    );
            let [[a, b], [c, d]] = rows.map(|row| row.map(|value| value / scale));
            let determinant = a * d - b * c;
            if determinant.abs() <= tolerance {
                return Err(VioError::SingularMatrix);
            }
            if residual
                .into_iter()
                .zip(self.magnitude(estimate))
                .zip(target)
                .all(|((error, size), value)| {
                    let size = if size > value.abs() {
                        size
                    } else {
                        value.abs()
                    };
                    error.abs() <= tolerance * (T::ONE + size)
                })
            {
                return Ok(estimate);
            }
            if updates == MAX_UPDATES {
                break;
            }
            let [rx, ry] = residual.map(|value| value / scale);
            estimate[0] = estimate[0] - (d * rx - b * ry) / determinant;
            estimate[1] = estimate[1] - (a * ry - c * rx) / determinant;
        }
        Err(VioError::ConvergenceFailure)
    }

    fn initial_estimate(&self, [x, y]: [T; 2]) -> Option<[T; 2]> {
        let [k1, k2, _, _] = self.coefficients;
        let two = T::ONE + T::ONE;
        let three = two + T::ONE;
        let ten = three * three + T::ONE;
        let r2 = x * x + y * y;
        if k1 >= T::ZERO && k2 >= T::ZERO {
            return (k1 > T::ZERO || k2 > T::ZERO).then(|| self.halved_start([x, y]));
        }
        // Squared radius at the inflection of the distorted radius.
        let inflection = T::ZERO - three * k1 / (ten * k2);
        if k1 < T::ZERO && k2 > T::ZERO {
            let past = self.radial_limit().is_none() && r2 > T::ZERO;
            return past.then(|| {
                let start = self.halved_start([x, y]);
                if start[0] * start[0] + start[1] * start[1] > two * two * inflection {
                    return start;
                }
                let grow = (two * two * inflection / r2).sqrt();
                [x * grow, y * grow]
            });
        }
        if k1 <= T::ZERO || k2 >= T::ZERO {
            return None;
        }
        (r2 > inflection).then(|| {
            let shrink = (inflection / r2).sqrt();
            [x * shrink, y * shrink]
        })
    }

    /// Halves the target while the radial image of the half is not smaller
    /// than the target, so the result stays on the far side of the root.
    fn halved_start(&self, [x, y]: [T; 2]) -> [T; 2] {
        const MAX_HALVINGS: usize = 1024;
        let [k1, k2, _, _] = self.coefficients;
        let half_of_one = T::ONE / (T::ONE + T::ONE);
        // Scaled, so the square of a large radius does not overflow.
        let radius = |[x, y]: [T; 2]| {
            let (x, y) = (x.abs(), y.abs());
            let largest = if x > y { x } else { y };
            let largest = if largest > T::ONE { largest } else { T::ONE };
            let (x, y) = (x / largest, y / largest);
            largest * (x * x + y * y).sqrt()
        };
        let target_radius = radius([x, y]);
        let mut estimate = [x, y];
        for _ in 0..MAX_HALVINGS {
            let half = estimate.map(|value| half_of_one * value);
            let r2 = half[0] * half[0] + half[1] * half[1];
            let factor = T::ONE + r2 * (k1 + r2 * k2);
            if radius(half) * factor.abs() < target_radius {
                break;
            }
            estimate = half;
        }
        estimate
    }
}

/// Bernstein coefficients on `[0, 1]`, times 280, of the polynomial of degree 8
/// with power coefficients `d`, lowest degree first.
fn bernstein<T>(mut d: [T; 9]) -> [T; 9]
where
    T: Scalar + Add<Output = T> + Mul<Output = T>,
{
    let two = T::ONE + T::ONE;
    let four = two + two;
    let eight = four + four;
    // 280 / C(8, j): the Bernstein division as a multiplication, with all
    // values scaled by 280, which keeps every sign.
    let five = four + T::ONE;
    let ten = five + five;
    let thirty_five = ten + ten + ten + five;
    let outer = thirty_five * eight;
    let weights = [
        outer,
        thirty_five,
        ten,
        five,
        four,
        five,
        ten,
        thirty_five,
        outer,
    ];
    for (value, weight) in d.iter_mut().zip(weights) {
        *value = *value * weight;
    }
    for k in 1..=8 {
        for i in (k..=8).rev() {
            d[i] = d[i] + d[i - 1];
        }
    }
    d
}

/// Halvings of the segment before an undecided determinant is refused.
const MAX_DEPTH: u32 = 12;

/// Whether the polynomial with Bernstein coefficients `d` is positive on its
/// interval, splitting it at one half while the coefficients do not decide.
fn positive<T>(mut d: [T; 9], depth: u32) -> bool
where
    T: Scalar + Add<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    if d.iter().all(|&value| value > T::ZERO) {
        return true;
    }
    // The end coefficients are the values of the polynomial at the ends.
    if d[0] <= T::ZERO || d[8] <= T::ZERO || depth == 0 {
        return false;
    }
    let half = T::ONE / (T::ONE + T::ONE);
    let (mut left, mut right) = (d, d);
    for k in 1..=8 {
        for i in 0..=8 - k {
            d[i] = half * d[i] + half * d[i + 1];
        }
        left[k] = d[0];
        right[8 - k] = d[8 - k];
    }
    positive(left, depth - 1) && positive(right, depth - 1)
}

/// Pinhole camera with radial-tangential distortion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinholeRadTan<T: Scalar> {
    camera: Pinhole<T>,
    distortion: RadTan<T>,
}

impl<T: Scalar> PinholeRadTan<T> {
    /// Combines a pinhole calibration with its distortion.
    pub fn new(camera: Pinhole<T>, distortion: RadTan<T>) -> Self {
        Self { camera, distortion }
    }
}

impl<T> CameraModel<T> for PinholeRadTan<T>
where
    T: Scalar
        + Send
        + Sync
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>,
{
    fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError> {
        self.distortion.project(&self.camera, p_cam)
    }

    fn project_with_jacobian(
        &self,
        p_cam: &Vec3<T>,
    ) -> Result<([T; 2], Matrix<T, 2, 3>), VioError> {
        let (pixel, point, _, _) = self.distortion.project_point(&self.camera, p_cam)?;
        Ok((pixel, Matrix::from_rows(point)))
    }

    /// Returns a unit camera-frame ray.
    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError> {
        self.distortion.unproject(&self.camera, pixel)
    }
}

#[cfg(test)]
mod tests {
    use super::RadTan;

    #[test]
    fn segment_determinant_matches_the_jacobian() {
        let lens = RadTan::new([-0.42, 0.081, 0.01, -0.003]).unwrap();
        for y in [-1.0_f64, -1.2, -1.25, -1.5] {
            for x in [0.0, 0.4] {
                let d = lens.segment_determinant([x, y]);
                // Bernstein value at t = 1 and, by the binomial sum, at t = 1/2.
                let weights = [1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0];
                let middle: f64 = d.iter().zip(weights).map(|(c, w)| c * w / 256.0).sum();
                let (end, middle) = (d[8] / 280.0, middle / 280.0);
                for (t, value) in [(1.0, end), (0.5, middle)] {
                    let rows = lens.distortion_jacobian([t * x, t * y]).unwrap();
                    let [[a, b], [c, e]] = rows.into_rows();
                    assert!((value - (a * e - b * c)).abs() < 1e-12, "{x} {y} {t}");
                }
            }
        }
    }
}
