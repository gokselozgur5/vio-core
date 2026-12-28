use vio_frontend::triangulate::{RayPair, Triangulation};
use vio_math::{Matrix, So3, Vec3, VioError};

fn vector(coordinates: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(coordinates.map(|coordinate| [coordinate]))
}

// Camera 2 looks along the negative x axis of camera 1.
fn turned() -> So3<f64> {
    let rows = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    So3::from_matrix(Matrix::from_rows(rows)).unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn reconstructs_points_in_the_first_frame_from_a_turned_pair() {
    // Target, ray in camera 2, depth along the second ray.
    for (target, second, depth) in [
        ([0.0, 0.0, 2.0], [0.0, 0.0, 1.0], 2.0),
        ([0.5, 0.0, 2.0], [0.0, 0.0, 1.5], 1.5),
    ] {
        let pair = RayPair {
            first: vector(target),
            second: vector(second),
        };
        let centre = vector([2.0, 0.0, 2.0]);
        let found = pair.triangulate(&turned(), &centre, 0.1).unwrap();
        for ([actual], expected) in found.point.into_rows().into_iter().zip(target) {
            close(actual, expected);
        }
        close(found.first_depth, vector(target).checked_norm().unwrap());
        close(found.second_depth, depth);
    }
}

fn solve(
    rotation: &So3<f64>,
    centre: [f64; 3],
    second: [f64; 3],
    max_gap: f64,
) -> Result<Triangulation<f64>, VioError> {
    let pair = RayPair {
        first: vector([0.0, 0.0, 1.0]),
        second: vector(second),
    };
    pair.triangulate(rotation, &vector(centre), max_gap)
}

#[test]
fn rejects_parallel_rays_and_accepts_skew_rays_only_within_the_gap_limit() {
    let z = [0.0, 0.0, 1.0];
    let parallel = solve(&So3::identity(), [1.0, 0.0, 0.0], z, 10.0);
    assert_eq!(parallel, Err(VioError::SingularMatrix));

    let skew = [2.0, 0.5, 2.0];
    let far = solve(&turned(), skew, z, 0.1);
    assert_eq!(far, Err(VioError::InvalidProjection));
    let near = solve(&turned(), skew, z, 1.0).unwrap();
    for ([actual], expected) in near.point.into_rows().into_iter().zip([0.0, 0.25, 2.0]) {
        close(actual, expected);
    }
}

#[test]
fn rejects_points_behind_either_camera_and_invalid_gap_limits() {
    let z = [0.0, 0.0, 1.0];
    // Behind camera 2, behind camera 1, then at the first centre.
    for (centre, second) in [
        ([2.0, 0.0, 2.0], [0.0, 0.0, -1.0]),
        ([2.0, 0.0, -2.0], z),
        ([2.0, 0.0, 0.0], z),
    ] {
        let behind = solve(&turned(), centre, second, 0.1);
        assert_eq!(behind, Err(VioError::InvalidProjection));
    }
    for (max_gap, error) in [
        (-1.0, VioError::InvalidParameter),
        (f64::NAN, VioError::NonFiniteInput),
    ] {
        assert_eq!(solve(&turned(), [2.0, 0.0, 2.0], z, max_gap), Err(error));
    }
}

#[test]
fn applies_the_documented_near_parallel_threshold() {
    let identity = So3::identity();
    let centre = [1.0, 0.0, 0.0];
    let below = solve(&identity, centre, [-1e-8, 0.0, 1.0], 1.0);
    assert_eq!(below, Err(VioError::SingularMatrix));
    let above = solve(&identity, centre, [-2e-8, 0.0, 1.0], 1.0).unwrap();
    let error = (above.first_depth - 5e7).abs() / 5e7;
    assert!(error < 1e-9, "{}", above.first_depth);
}

fn single(coordinates: [f32; 3]) -> Vec3<f32> {
    Vec3::from_rows(coordinates.map(|coordinate| [coordinate]))
}

#[test]
fn reconstructs_points_in_single_precision() {
    let rows = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let turned = So3::<f32>::from_matrix(Matrix::from_rows(rows)).unwrap();
    let pair = RayPair {
        first: single([0.5, 0.0, 2.0]),
        second: single([0.0, 0.0, 1.0]),
    };
    let found = pair
        .triangulate(&turned, &single([2.0, 0.0, 2.0]), 0.1)
        .unwrap();
    for ([actual], expected) in found.point.into_rows().into_iter().zip([0.5, 0.0, 2.0]) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
    assert!((found.second_depth - 1.5).abs() < 1e-5);

    let narrow = RayPair {
        first: single([0.0, 0.0, 1.0]),
        second: single([-3e-4, 0.0, 1.0]),
    };
    let rejected = narrow.triangulate(&So3::identity(), &single([1.0, 0.0, 0.0]), 1.0);
    assert_eq!(rejected, Err(VioError::SingularMatrix));
}

#[test]
fn ignores_the_length_of_a_huge_ray() {
    let pair = RayPair {
        first: vector([1.5e308, 0.0, 1.5e308]),
        second: vector([0.0, 0.0, 1.5e308]),
    };
    let centre = vector([1.0, 0.0, 0.0]);
    let found = pair.triangulate(&So3::identity(), &centre, 1e-9).unwrap();
    for ([actual], expected) in found.point.into_rows().into_iter().zip([1.0, 0.0, 1.0]) {
        close(actual, expected);
    }
    close(found.first_depth, core::f64::consts::SQRT_2);
    close(found.second_depth, 1.0);
}
