use vio_backend::{NavigationState, KEYFRAME_STATE_DIM};
use vio_math::{Se3, Vec3};

#[test]
fn last_increment_entry_moves_only_accel_bias_z() {
    assert_eq!(KEYFRAME_STATE_DIM, 15);
    let mut state: NavigationState = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::from_rows([[1.0], [2.0], [3.0]]),
        gyro_bias: Vec3::from_rows([[0.125], [0.25], [0.5]]),
        accel_bias: Vec3::from_rows([[0.5], [1.0], [2.0]]),
    };
    let mut expected = state;
    expected.accel_bias = Vec3::from_rows([[0.5], [1.0], [2.25]]);

    let mut delta = [0.0; KEYFRAME_STATE_DIM];
    delta[KEYFRAME_STATE_DIM - 1] = 0.25;
    state.apply_increment(&delta).unwrap();

    assert_eq!(state, expected);
}
