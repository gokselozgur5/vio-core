use vio_frontend::triangulate::RayPair;
use vio_math::{Matrix, So3, Vec3};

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
