use std::f64::consts::{PI, SQRT_2};
use vio_math::{Matrix, So3};

type Rotation = Matrix<f64, 3, 3>;

fn oriented_rotation(angle: f64) -> Rotation {
    // Rodrigues' formula specialized to the unit axis (-2, 3, -6) / 7.
    let (s, c) = angle.sin_cos();
    let (s, t) = (s / 7.0, (1.0 - c) / 49.0);
    Matrix::from_rows([
        [c + 4.0 * t, -6.0 * t + 6.0 * s, 12.0 * t + 3.0 * s],
        [-6.0 * t - 6.0 * s, c + 9.0 * t, -18.0 * t + 2.0 * s],
        [12.0 * t - 3.0 * s, -18.0 * t - 2.0 * s, c + 36.0 * t],
    ])
}

fn reconstruct(input: Rotation) -> Rotation {
    let principal = So3::from_matrix(input).unwrap().log();
    let norm = principal
        .into_rows()
        .iter()
        .flatten()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    assert!(norm <= PI + 1e-12);
    So3::exp(&principal).unwrap().matrix()
}

fn chord_distance(a: Rotation, b: Rotation) -> f64 {
    a.into_rows()
        .into_iter()
        .flatten()
        .zip(b.into_rows().into_iter().flatten())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn reconstructs_the_oriented_path_on_both_sides_of_pi() {
    for offset in [-0.04, -0.0001, 0.0001, 0.04] {
        let input = oriented_rotation(PI + offset);
        assert!(
            chord_distance(input, reconstruct(input)) < 1e-12,
            "offset {offset}"
        );
    }
}

#[test]
fn distance_across_cut_distinguishes_axis_reflection() {
    let step: f64 = 0.0001;
    let before = reconstruct(oriented_rotation(PI - step));
    let after = reconstruct(oriented_rotation(PI + 3.0 * step));
    // The relative rotation is 4 * step; its Frobenius chord is 2 sqrt(2) sin(2 * step).
    let expected = 2.0 * SQRT_2 * (2.0 * step).sin();
    assert!((chord_distance(before, after) - expected).abs() < 1e-12);
    let reflected = oriented_rotation(-(PI + 3.0 * step));
    assert!((chord_distance(before, reflected) - expected).abs() > step);
}
