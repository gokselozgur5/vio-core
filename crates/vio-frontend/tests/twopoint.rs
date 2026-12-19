use vio_frontend::twopoint::BearingMatch;
use vio_math::{Matrix, So3, Vec3};

fn ray<T>(coordinates: [T; 3]) -> Vec3<T> {
    Vec3::from_rows(coordinates.map(|coordinate| [coordinate]))
}

fn bearing_match<T>(source: [T; 3], destination: [T; 3]) -> BearingMatch<T> {
    BearingMatch {
        source: ray(source),
        destination: ray(destination),
    }
}

#[test]
fn recovers_destination_frame_translation_and_scores_held_out_rays() {
    // A quarter turn about z followed by translation along destination x.
    let rotation = So3::<f64>::from_matrix(Matrix::from_rows([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    let first = bearing_match::<f64>([0.0, 0.0, 2.0], [1.0, 0.0, 2.0]);
    let second = bearing_match::<f64>([1.0, 0.0, 3.0], [1.0, 1.0, 3.0]);
    let direction = first.translation_direction(&second, &rotation).unwrap();
    let [[x], [y], [z]] = direction.into_rows();
    assert!((x.abs() - 1.0).abs() < 1e-12 && y.abs() < 1e-12 && z.abs() < 1e-12);

    let matched = bearing_match::<f64>([2.0, 3.0, 4.0], [-2.0, 2.0, 4.0]);
    let mismatched = bearing_match::<f64>([2.0, 3.0, 4.0], [-2.0, 3.0, 4.0]);
    assert!(
        matched
            .epipolar_residual(&rotation, &direction)
            .unwrap()
            .abs()
            < 1e-12
    );
    // The rotated source is [-3, 2, 4]. Both mismatched rays have length sqrt(29).
    let expected = x.signum() * (2.0 * 4.0 - 4.0 * 3.0) / 29.0;
    let actual = mismatched.epipolar_residual(&rotation, &direction).unwrap();
    assert!((actual - expected).abs() < 1e-12);
}

#[test]
fn recovers_translation_with_extreme_f32_bearing_scales() {
    let rotation = So3::<f32>::identity();
    let large = f32::MAX;
    let small = f32::from_bits(1);
    let first = bearing_match::<f32>([0.0, 0.0, large], [large, 0.0, large]);
    let second = bearing_match([0.0, small, small], [small, small, small]);
    let [[x], [y], [z]] = first
        .translation_direction(&second, &rotation)
        .unwrap()
        .into_rows();
    assert!((x.abs() - 1.0).abs() < 1e-6 && y.abs() < 1e-6 && z.abs() < 1e-6);
}
