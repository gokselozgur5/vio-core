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
