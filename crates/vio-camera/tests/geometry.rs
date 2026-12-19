#![forbid(unsafe_code)]

use vio_math::{Se3, So3, Vec3, VioError};

const TOLERANCE: f64 = 1e-6;

fn difference<const C: usize, const R: usize>(
    input: [f64; C],
    step: f64,
    evaluate: impl Fn([f64; C]) -> [f64; R],
) -> [[f64; C]; R] {
    let columns: [[f64; R]; C] = std::array::from_fn(|column| {
        let (mut plus, mut minus) = (input, input);
        plus[column] += step;
        minus[column] -= step;
        let (plus, minus) = (evaluate(plus), evaluate(minus));
        std::array::from_fn(|row| (plus[row] - minus[row]) / (2.0 * step))
    });
    std::array::from_fn(|row| std::array::from_fn(|column| columns[column][row]))
}

fn row_error<const C: usize, const R: usize>(a: [[f64; C]; R], b: [[f64; C]; R]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(a, b)| a.into_iter().zip(b).map(|(a, b)| (a - b).abs()).sum())
        .fold(0.0, |max, row: f64| {
            if row.is_finite() {
                max.max(row)
            } else {
                f64::INFINITY
            }
        })
}

fn point(xyz: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(xyz.map(|value| [value]))
}

#[test]
fn rotation_jacobian_at_identity() -> Result<(), VioError> {
    let analytic = So3::right_jacobian(&point([0.0; 3]))?.into_rows();
    let reference = difference([0.0; 3], 1e-7, |v| v);
    let error = row_error(analytic, reference);
    assert!(
        error < TOLERANCE,
        "identity right Jacobian max row error {error:e}"
    );
    Ok(())
}

fn cross([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 3] {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

fn quaternion(vector: [f64; 3]) -> (f64, [f64; 3]) {
    let half = vector.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.0;
    let (sin, cos) = half.sin_cos();
    let scale = if half == 0.0 { 0.5 } else { sin / (2.0 * half) };
    (cos, vector.map(|x| x * scale))
}

fn rotation_difference(phi: [f64; 3], right: bool) -> [[f64; 3]; 3] {
    let (w, v) = quaternion(phi);
    difference(phi, 1e-7, |perturbed| {
        let (s, u) = quaternion(perturbed);
        let cross = cross(v, u);
        let sign = if right { -1.0 } else { 1.0 };
        // Twice the vector part of the relative quaternion is a local tangent
        // coordinate to first order, including when the base angle is pi.
        std::array::from_fn(|i| 2.0 * (w * u[i] - s * v[i] + sign * cross[i]))
    })
}

#[test]
fn rotation_comparison_rejects_swapped_convention() -> Result<(), VioError> {
    let angle = std::f64::consts::PI - 1e-9;
    let phi = [angle / 3.0, 2.0 * angle / 3.0, 2.0 * angle / 3.0];
    let analytic = So3::right_jacobian(&point(phi))?.into_rows();
    let correct = row_error(analytic, rotation_difference(phi, true));
    let swapped = row_error(analytic, rotation_difference(phi, false));
    assert!(
        correct < TOLERANCE && swapped.is_finite() && swapped >= TOLERANCE,
        "rotation {phi:?}: right max row error {correct:e}, swapped max row error {swapped:e}"
    );
    Ok(())
}

const INITIAL_SEED: u64 = 0x5649_4F5F_434F_5245;
const ANGLES: [f64; 6] = [
    1e-10,
    1e-6,
    0.12,
    1.2,
    std::f64::consts::PI - 1e-9,
    std::f64::consts::PI + 1e-9,
];

fn next_state(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn seeds() -> impl Iterator<Item = u64> {
    (0..32).scan(INITIAL_SEED, |state, _| {
        let seed = *state;
        next_state(state);
        Some(seed)
    })
}

fn sample(state: &mut u64) -> f64 {
    (next_state(state) >> 11) as f64 / (1_u64 << 53) as f64
}

fn rotation_axis(state: &mut u64) -> [f64; 3] {
    let axis = std::array::from_fn(|_| 0.25 + sample(state));
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    axis.map(|x| x / norm)
}

#[test]
fn seeded_rotation_jacobians() {
    for seed in seeds() {
        let mut state = seed;
        let axis = rotation_axis(&mut state);
        for angle in ANGLES {
            let phi = axis.map(|x| x * angle);
            let vector = point(phi);
            let left = rotation_difference(phi, false);
            let right = rotation_difference(phi, true);
            for (name, analytic, reference) in [
                ("left", So3::left_jacobian(&vector), left),
                ("right", So3::right_jacobian(&vector), right),
                (
                    "left inverse",
                    So3::left_jacobian_inverse(&vector),
                    inverse(left),
                ),
                (
                    "right inverse",
                    So3::right_jacobian_inverse(&vector),
                    inverse(right),
                ),
            ] {
                let analytic = analytic.unwrap_or_else(|error| {
                    panic!("seed {seed:#018x}, rotation {phi:?}, {name}: {error:?}")
                });
                let error = row_error(analytic.into_rows(), reference);
                assert!(
                    error < TOLERANCE,
                    "seed {seed:#018x}, rotation {phi:?}, {name}: max row error {error:e}"
                );
            }
        }
    }
}

fn inverse([a, b, c]: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let columns = [cross(b, c), cross(c, a), cross(a, b)];
    let det: f64 = a.into_iter().zip(columns[0]).map(|(a, b)| a * b).sum();
    std::array::from_fn(|i| columns.map(|column| column[i] / det))
}

fn rotate((w, v): (f64, [f64; 3]), p: [f64; 3]) -> [f64; 3] {
    let vp = cross(v, p);
    let vvp = cross(v, vp);
    std::array::from_fn(|i| p[i] + 2.0 * (w * vp[i] + vvp[i]))
}

fn pose_difference(phi: [f64; 3], t: [f64; 3]) -> [[f64; 6]; 6] {
    let q = quaternion(phi);
    difference([0.0; 6], 1e-7, |[x, y, z, a, b, c]| {
        // Each sample changes one tangent coordinate, so the increment is a
        // pure translation or a pure rotation.
        let rho = rotate(q, [x, y, z]);
        let omega = rotate(q, [a, b, c]);
        let rotated_t = rotate(quaternion(omega), t);
        let [x, y, z] = std::array::from_fn(|i| t[i] + rho[i] - rotated_t[i]);
        let [a, b, c] = omega;
        [x, y, z, a, b, c]
    })
}

#[test]
fn seeded_pose_adjoint() {
    for seed in seeds() {
        let mut state = seed;
        let axis = rotation_axis(&mut state);
        let t = std::array::from_fn(|_| 4.0 * sample(&mut state) - 2.0);
        for angle in ANGLES {
            let phi = axis.map(|x| x * angle);
            let adjoint = So3::exp(&point(phi))
                .and_then(|rot| {
                    Se3 {
                        rot,
                        trans: point(t),
                    }
                    .adjoint()
                })
                .unwrap_or_else(|error| {
                    panic!("seed {seed:#018x}, rotation {phi:?}, translation {t:?}: {error:?}")
                });
            let error = row_error(adjoint.into_rows(), pose_difference(phi, t));
            assert!(
                error < TOLERANCE,
                "seed {seed:#018x}, rotation {phi:?}, translation {t:?}: adjoint max row error {error:e}"
            );
        }
    }
}

const ANGULAR: [f64; 8] = [320.0, 290.0, 280.0, 240.0, 0.02, -0.003, 0.0004, -0.00002];

fn angular_radius(theta: f64, [a, b, c, d]: [f64; 4]) -> f64 {
    theta + a * theta.powi(3) + b * theta.powi(5) + c * theta.powi(7) + d * theta.powi(9)
}

fn angular_project([x, y, z]: [f64; 3], [fx, fy, cx, cy, a, b, c, d]: [f64; 8]) -> [f64; 2] {
    let radius = x.hypot(y);
    if radius == 0.0 {
        return [cx, cy];
    }
    let distorted = angular_radius(radius.atan2(z), [a, b, c, d]);
    [
        cx + fx * x / radius * distorted,
        cy + fy * y / radius * distorted,
    ]
}

fn camera_points(seed: u64) -> [[f64; 3]; 3] {
    let mut state = seed;
    let x = 0.3 + 0.4 * sample(&mut state);
    let y = -0.2 - 0.4 * sample(&mut state);
    let z = 1.0 + sample(&mut state);
    [[0.0, 0.0, z], [x, y, z], [x, y, z / 2.0]]
}

#[test]
fn seeded_angular_camera_jacobians() {
    let [fx, fy, cx, cy, a, b, c, d] = ANGULAR;
    let model = vio_camera::KannalaBrandt::new([fx, fy, cx, cy], [a, b, c, d], 2.2).unwrap();
    for seed in seeds() {
        let [axis, front, [x, y, z]] = camera_points(seed);
        // Keep the rear ray inside the calibrated interval for every seed.
        let rear_depth = -x.hypot(y) * (0.35 + 0.1 * z);
        for xyz in [axis, front, [x, y, rear_depth]] {
            let result = model
                .project_with_intrinsics(&point(xyz))
                .unwrap_or_else(|error| {
                    panic!("seed {seed:#018x}, angular point {xyz:?}: {error:?}")
                });
            let spatial = difference(xyz, 2e-6, |p| angular_project(p, ANGULAR));
            let intrinsics = difference(ANGULAR, 1e-5, |k| angular_project(xyz, k));
            let spatial = row_error(result.point.into_rows(), spatial);
            let intrinsics = row_error(result.intrinsics.into_rows(), intrinsics);
            assert!(
                spatial < TOLERANCE && intrinsics < TOLERANCE,
                "seed {seed:#018x}, angular point {xyz:?}: point max row error {spatial:e}, intrinsics max row error {intrinsics:e}"
            );
            let pixel = angular_project(xyz, ANGULAR);
            let bearing = model
                .unproject_with_jacobians(&pixel)
                .unwrap_or_else(|error| {
                    panic!("seed {seed:#018x}, angular point {xyz:?}, pixel {pixel:?}: {error:?}")
                });
            let pixel_error = row_error(
                bearing.pixel.into_rows(),
                difference(pixel, 1e-5, |uv| angular_bearing(uv, ANGULAR)),
            );
            // Rear rays amplify the leading central-difference truncation error
            // in the higher-order distortion terms. Richardson extrapolation
            // cancels the quadratic step-size term using the same inverse.
            let h = 1e-7;
            let evaluate = |k| angular_bearing(pixel, k);
            let coarse = difference(ANGULAR, h, evaluate);
            let fine = difference(ANGULAR, h / 2.0, evaluate);
            let calibration = std::array::from_fn(|row| {
                std::array::from_fn(|column| (4.0 * fine[row][column] - coarse[row][column]) / 3.0)
            });
            let calibration_error = row_error(bearing.intrinsics.into_rows(), calibration);
            assert!(
                pixel_error < TOLERANCE && calibration_error < TOLERANCE,
                "seed {seed:#018x}, angular point {xyz:?}, pixel {pixel:?}: bearing pixel max row error {pixel_error:e}, intrinsics max row error {calibration_error:e}"
            );
        }
    }
}

fn angular_bearing([u, v]: [f64; 2], [fx, fy, cx, cy, a, b, c, d]: [f64; 8]) -> [f64; 3] {
    let (x, y) = ((u - cx) / fx, (v - cy) / fy);
    let radius = x.hypot(y);
    if radius == 0.0 {
        return [0.0, 0.0, 1.0];
    }

    // Bisect the increasing radial polynomial on the calibrated interval.
    let (mut low, mut high) = (0.0, 2.2);
    for _ in 0..54 {
        let mid = (low + high) / 2.0;
        if angular_radius(mid, [a, b, c, d]) < radius {
            low = mid;
        } else {
            high = mid;
        }
    }
    let (sin, cos) = ((low + high) / 2.0).sin_cos();
    [x / radius * sin, y / radius * sin, cos]
}

const BROWN: [f64; 8] = [320.0, 290.0, 280.0, 240.0, -0.04, 0.005, 0.004, -0.007];

fn brown_distort([x, y]: [f64; 2], [a, b, c, d]: [f64; 4]) -> [f64; 2] {
    let r2 = x * x + y * y;
    let gain = 1.0 + a * r2 + b * r2 * r2;
    [
        gain * x + 2.0 * c * x * y + d * (3.0 * x * x + y * y),
        gain * y + 2.0 * d * x * y + c * (x * x + 3.0 * y * y),
    ]
}

fn brown_project([x, y, z]: [f64; 3], [fx, fy, cx, cy, a, b, c, d]: [f64; 8]) -> [f64; 2] {
    let [u, v] = brown_distort([x / z, y / z], [a, b, c, d]);
    [cx + fx * u, cy + fy * v]
}

#[test]
fn seeded_radtan_camera_jacobians() {
    let [fx, fy, cx, cy, a, b, c, d] = BROWN;
    let model = vio_camera::Pinhole::new(fx, fy, cx, cy).unwrap();
    let lens = vio_camera::RadTan::new([a, b, c, d]).unwrap();
    for seed in seeds() {
        for xyz in camera_points(seed) {
            let result = lens
                .project_with_intrinsics(&model, &point(xyz))
                .unwrap_or_else(|error| {
                    panic!("seed {seed:#018x}, radial-tangential point {xyz:?}: {error:?}")
                });
            let spatial = row_error(
                result.point.into_rows(),
                difference(xyz, 2e-6, |p| brown_project(p, BROWN)),
            );
            let intrinsics = row_error(
                result.intrinsics.into_rows(),
                difference(BROWN, 1e-5, |k| brown_project(xyz, k)),
            );
            assert!(
                spatial < TOLERANCE && intrinsics < TOLERANCE,
                "seed {seed:#018x}, radial-tangential point {xyz:?}: point max row error {spatial:e}, intrinsics max row error {intrinsics:e}"
            );
            let pixel = brown_project(xyz, BROWN);
            let bearing = lens.unproject_with_jacobians(&model, &pixel).unwrap_or_else(|error| {
                panic!("seed {seed:#018x}, radial-tangential point {xyz:?}, pixel {pixel:?}: {error:?}")
            });
            let pixel_error = row_error(
                bearing.pixel.into_rows(),
                difference(pixel, 1e-5, |uv| brown_bearing(uv, BROWN)),
            );
            let calibration_error = row_error(
                bearing.intrinsics.into_rows(),
                difference(BROWN, 1e-7, |k| brown_bearing(pixel, k)),
            );
            assert!(
                pixel_error < TOLERANCE && calibration_error < TOLERANCE,
                "seed {seed:#018x}, radial-tangential point {xyz:?}, pixel {pixel:?}: bearing pixel max row error {pixel_error:e}, intrinsics max row error {calibration_error:e}"
            );
        }
    }
}

fn brown_bearing([u, v]: [f64; 2], [fx, fy, cx, cy, a, b, c, d]: [f64; 8]) -> [f64; 3] {
    let target = [(u - cx) / fx, (v - cy) / fy];
    let mut estimate = target;
    // Residual iteration converges for the mild distortion in this corpus.
    for _ in 0..32 {
        let distorted = brown_distort(estimate, [a, b, c, d]);
        estimate = std::array::from_fn(|i| estimate[i] + (target[i] - distorted[i]));
    }
    let [x, y] = estimate;
    let norm = x.hypot(y).hypot(1.0);
    [x / norm, y / norm, 1.0 / norm]
}
