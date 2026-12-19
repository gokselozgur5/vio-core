use vio_frontend::{fivepoint::essential_candidates, twopoint::BearingMatch};
use vio_math::Vec3;

type Match = BearingMatch<f64>;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross([x, y, z]: [f64; 3], [a, b, c]: [f64; 3]) -> [f64; 3] {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

fn scene(rotation: [[f64; 3]; 3], t: [f64; 3], points: [[f64; 3]; 5]) -> [Match; 5] {
    points.map(|point| Match {
        source: Vec3::from_rows(point.map(|v| [v])),
        destination: Vec3::from_rows(core::array::from_fn(|i| [dot(rotation[i], point) + t[i]])),
    })
}

const POINTS: [[f64; 3]; 5] = [
    [0.3, -0.4, 2.0],
    [-0.7, 0.2, 3.3],
    [0.2, 1.0, 4.0],
    [0.8, 0.9, 2.4],
    [-1.0, -0.8, 5.1],
];

const ROTATION: [[f64; 3]; 3] = [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
const TRANSLATION: [f64; 3] = [0.3, -0.2, 0.6];

#[test]
fn recovers_the_source_to_destination_essential_matrix() {
    let candidates = essential_candidates(&scene(ROTATION, TRANSLATION, POINTS)).unwrap();
    let expected: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| cross(TRANSLATION, ROTATION.map(|row| row[j]))[i])
    });
    let norm = (2.0 * dot(TRANSLATION, TRANSLATION)).sqrt();
    assert!(candidates.as_slice().iter().any(|matrix| {
        let inner: f64 = matrix
            .into_rows()
            .into_iter()
            .zip(expected)
            .map(|(a, b)| dot(a, b))
            .sum();
        (inner.abs() / norm - 1.0).abs() < 1e-10
    }));
}
