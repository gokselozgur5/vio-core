use vio_backend::{KeyframeWindow, NavigationState, WindowError};
use vio_math::{Matrix, Se3, So3, Vec3};

fn fixture() -> NavigationState {
    NavigationState {
        pose: Se3 {
            rot: So3::from_matrix(Matrix::from_rows([
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]))
            .unwrap(),
            trans: Vec3::from_rows([[1.0], [2.0], [3.0]]),
        },
        velocity: Vec3::from_rows([[4.0], [5.0], [6.0]]),
        gyro_bias: Vec3::from_rows([[7.0], [8.0], [9.0]]),
        accel_bias: Vec3::from_rows([[10.0], [11.0], [12.0]]),
    }
}

#[test]
fn overflow_and_stale_handles_preserve_residents() {
    let state = fixture();
    let mut window = KeyframeWindow::<2>::new();
    let first = window.insert(state).unwrap();
    let second = window.insert(state).unwrap();
    assert_eq!(window.insert(state), Err(WindowError::Full));
    assert_eq!(window.get(first), Ok(&state));
    assert_eq!(window.remove(first), Ok(state));
    assert_eq!(window.get(first), Err(WindowError::StaleHandle));
    let mut replacement = state;
    replacement.velocity = Vec3::zeros();
    let reused = window.insert(replacement).unwrap();
    assert_ne!(first, reused);
    assert_eq!(window.remove(first), Err(WindowError::StaleHandle));
    assert_eq!(
        window.apply_increment(first, &[1.0; 15]),
        Err(WindowError::StaleHandle)
    );
    assert_eq!(window.get(reused), Ok(&replacement));
    assert_eq!(window.get(second), Ok(&state));
    assert_eq!(
        KeyframeWindow::<0>::new().insert(state),
        Err(WindowError::Full)
    );
}

#[test]
fn each_tangent_coordinate_updates_only_its_expected_components() {
    for coordinate in 0..15 {
        let baseline = fixture();
        let mut window = KeyframeWindow::<1>::new();
        let frame = window.insert(baseline).unwrap();
        let mut delta = [0.0; 15];
        delta[coordinate] = if (3..6).contains(&coordinate) {
            core::f64::consts::FRAC_PI_2
        } else {
            0.5
        };
        window.apply_increment(frame, &delta).unwrap();
        let updated = window.get(frame).unwrap();

        let mut translation = baseline.pose.trans.into_rows();
        if coordinate < 3 {
            translation[(coordinate + 1) % 3][0] += 0.5;
        }
        assert_eq!(updated.pose.trans, Matrix::from_rows(translation));

        let rotate_row = |[x, y, z]: [f64; 3]| match coordinate {
            3 => [x, z, -y],
            4 => [-z, y, x],
            5 => [y, -x, z],
            _ => [x, y, z],
        };
        let expected = baseline.pose.rot.matrix().into_rows().map(rotate_row);
        let actual = updated.pose.rot.matrix().into_rows();
        for (actual, expected) in actual
            .into_iter()
            .flatten()
            .zip(expected.into_iter().flatten())
        {
            assert!((actual - expected).abs() < 1e-12, "coordinate {coordinate}");
        }

        let mut additive =
            [baseline.velocity, baseline.gyro_bias, baseline.accel_bias].map(Vec3::into_rows);
        if coordinate >= 6 {
            additive[(coordinate - 6) / 3][coordinate % 3][0] += 0.5;
        }
        assert_eq!(
            [updated.velocity, updated.gyro_bias, updated.accel_bias],
            additive.map(Vec3::from_rows),
        );
    }
}

#[test]
fn numerical_failures_preserve_window_state() {
    let mut state = fixture();
    state.accel_bias = Vec3::from_rows([[f64::MAX], [0.0], [0.0]]);
    let mut window = KeyframeWindow::<2>::new();
    let frame = window.insert(state).unwrap();
    let nonfinite = WindowError::Numerical(vio_math::VioError::NonFiniteInput);

    for coordinate in 0..15 {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut delta = [0.0; 15];
            delta[coordinate] = invalid;
            assert_eq!(window.apply_increment(frame, &delta), Err(nonfinite));
            assert_eq!(window.get(frame), Ok(&state));
        }
    }

    let mut delta = [0.0; 15];
    delta[0] = 1.0;
    delta[12] = f64::MAX;
    assert_eq!(window.apply_increment(frame, &delta), Err(nonfinite));
    assert_eq!(window.get(frame), Ok(&state));

    let mut invalid = state;
    invalid.pose.trans = Vec3::from_rows([[f64::NAN], [0.0], [0.0]]);
    assert_eq!(window.insert(invalid), Err(nonfinite));
    assert!(window.insert(fixture()).is_ok());
    assert_eq!(window.get(frame), Ok(&state));
}
