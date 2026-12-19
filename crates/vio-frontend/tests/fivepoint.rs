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

#[test]
fn every_candidate_satisfies_the_geometry_in_a_second_scene() {
    let rotation = [
        [12.0 / 13.0, 0.0, 5.0 / 13.0],
        [0.0, 1.0, 0.0],
        [-5.0 / 13.0, 0.0, 12.0 / 13.0],
    ];
    let points = [
        [-0.9, 0.5, 1.8],
        [0.5, -0.6, 2.1],
        [1.1, 0.9, 2.8],
        [-0.4, -1.1, 3.2],
        [0.6, 0.3, 5.7],
    ];
    let matches = scene(rotation, [-0.4, 0.5, 0.1], points);
    let candidates = essential_candidates(&matches).unwrap();
    assert_eq!(candidates, essential_candidates(&matches).unwrap());

    for (i, candidate) in candidates.as_slice().iter().enumerate() {
        let e = candidate.into_rows();
        for pair in matches {
            let source = pair.source.into_rows().map(|[v]| v);
            let destination = pair.destination.into_rows().map(|[v]| v);
            let residual = dot(destination, e.map(|row| dot(row, source)));
            assert!(
                residual.abs()
                    <= 1e-7 * (dot(source, source) * dot(destination, destination)).sqrt()
            );
        }
        let determinant = dot(e[0], cross(e[1], e[2]));
        let trace: f64 = e.iter().map(|&row| dot(row, row)).sum();
        let gram_squared: f64 = e.iter().flat_map(|&a| e.map(|b| dot(a, b).powi(2))).sum();
        assert!((trace - 1.0).abs() < 1e-12);
        assert!(determinant.abs() < 1e-7);
        assert!((gram_squared - 0.5).abs() < 1e-7);
        for other in &candidates.as_slice()[..i] {
            let inner: f64 = e
                .into_iter()
                .zip(other.into_rows())
                .map(|(a, b)| dot(a, b))
                .sum();
            assert!(inner.abs() < 1.0 - 1e-12);
        }
    }
}

#[test]
fn rejects_repeated_or_unresolvable_matches() {
    use vio_math::VioError;

    let mut matches = scene(ROTATION, TRANSLATION, POINTS);
    matches[4] = matches[0];
    assert_eq!(
        essential_candidates(&matches),
        Err(VioError::SingularMatrix)
    );

    let mut almost_repeated = POINTS;
    almost_repeated[4] = POINTS[0].map(|v| v * 1.000_000_000_001);
    assert_eq!(
        essential_candidates(&scene(ROTATION, TRANSLATION, almost_repeated)),
        Err(VioError::SingularMatrix)
    );
}

#[test]
fn rejects_invalid_rays_with_typed_errors() {
    use vio_math::VioError;

    let mut matches = scene(ROTATION, TRANSLATION, POINTS);
    matches[2].source = Vec3::from_rows([[0.0]; 3]);
    assert_eq!(
        essential_candidates(&matches),
        Err(VioError::InvalidParameter)
    );

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut matches = scene(ROTATION, TRANSLATION, POINTS);
        matches[0].destination = Vec3::from_rows([[invalid], [1.0], [1.0]]);
        assert_eq!(
            essential_candidates(&matches),
            Err(VioError::NonFiniteInput)
        );
    }
}

#[test]
fn ray_magnitude_and_sign_preserve_the_candidate_set() {
    let matches = scene(ROTATION, TRANSLATION, POINTS);
    let scaled = matches.map(|pair| Match {
        source: Vec3::from_rows(pair.source.into_rows().map(|[v]| [-v * 1e150])),
        destination: Vec3::from_rows(pair.destination.into_rows().map(|[v]| [v * 1e-150])),
    });
    let original = essential_candidates(&matches).unwrap();
    let rescaled = essential_candidates(&scaled).unwrap();
    assert_eq!(original.as_slice().len(), rescaled.as_slice().len());
    for matrix in original.as_slice() {
        let a = matrix.into_rows();
        assert!(rescaled.as_slice().iter().any(|other| {
            let b = other.into_rows();
            let inner: f64 = a.into_iter().zip(b).map(|(x, y)| dot(x, y)).sum();
            (inner.abs() - 1.0).abs() < 1e-10
        }));
    }
}
