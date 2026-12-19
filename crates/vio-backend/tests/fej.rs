use vio_backend::{
    FrameHandle, FrozenReprojection, InverseDepthLandmark, KeyframeWindow, NavigationState,
    WindowError,
};
use vio_camera::Pinhole;
use vio_math::{Se3, Vec3};

fn fixture() -> (KeyframeWindow<2>, [FrameHandle; 2]) {
    let mut window = KeyframeWindow::new();
    let mut state = NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    };
    let host = window.insert(state).unwrap();
    let mut delta = [0.0; 15];
    delta[0] = 0.4;
    delta[4] = 0.15;
    state.apply_increment(&delta).unwrap();
    let target = window.insert(state).unwrap();
    (window, [host, target])
}

fn camera() -> Pinhole<f64> {
    Pinhole::new(400.0, 370.0, 320.0, 240.0).unwrap()
}

#[test]
fn removed_and_reused_slots_cannot_redirect_frozen_factors() {
    for endpoint in 0..2 {
        let (mut window, frames) = fixture();
        let landmark = InverseDepthLandmark::new([0.1, -0.2], 0.25).unwrap();
        let factor =
            FrozenReprojection::new(&window, frames, camera(), landmark, [0.0; 2]).unwrap();
        let anchors = factor.anchors();
        let retired = frames[endpoint];
        let state = window.remove(retired).unwrap();
        assert_eq!(factor.linearize(&window), Err(WindowError::StaleHandle));

        let replacement = window.insert(state).unwrap();
        assert_eq!(window.first_estimate(replacement), Ok(&state));
        assert_eq!(
            window.first_estimate(retired),
            Err(WindowError::StaleHandle)
        );
        assert_eq!(factor.linearize(&window), Err(WindowError::StaleHandle));
        assert_eq!(factor.anchors(), anchors);
    }
}
