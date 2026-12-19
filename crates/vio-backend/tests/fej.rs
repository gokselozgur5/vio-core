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

#[test]
fn either_live_endpoint_changes_only_the_residual() {
    let (mut window, frames) = fixture();
    let camera = camera();
    let landmark = InverseDepthLandmark::new([0.1, -0.2], 0.25).unwrap();
    let observed = [350.0, 180.0];
    let [host, target] = frames.map(|frame| *window.get(frame).unwrap());
    let initial = landmark
        .linearize(&camera, &host.pose, &target.pose, observed)
        .unwrap();
    let factor = FrozenReprojection::new(&window, frames, camera, landmark, observed).unwrap();
    assert_eq!(factor.linearize(&window).unwrap(), initial);

    let mut previous = initial.residual;
    for frame in frames {
        let mut delta = [0.0; 15];
        delta[0] = 0.2;
        delta[5] = 0.1;
        window.apply_increment(frame, &delta).unwrap();
        let [host, target] = frames.map(|frame| window.get(frame).unwrap().pose);
        let actual = factor.linearize(&window).unwrap();
        assert_eq!(
            actual.residual,
            landmark
                .residual(&camera, &host, &target, observed)
                .unwrap()
        );
        assert_ne!(actual.residual, previous);
        assert_eq!(actual.host, initial.host);
        assert_eq!(actual.target, initial.target);
        assert_eq!(actual.inverse_depth, initial.inverse_depth);
        previous = actual.residual;
    }
    assert_eq!(window.first_estimate(frames[0]), Ok(&host));
    assert_eq!(window.first_estimate(frames[1]), Ok(&target));
    let late_factor = FrozenReprojection::new(&window, frames, camera, landmark, observed).unwrap();
    assert_eq!(late_factor.initial_linearization(), initial);
    assert_eq!(late_factor.linearize(&window), factor.linearize(&window));
}

#[test]
fn frozen_jacobians_match_first_estimate_central_differences() {
    let (window, frames) = fixture();
    let camera = camera();
    let ray = [0.1, -0.2];
    let depth = 0.25;
    let observed = [350.0, 180.0];
    let landmark = InverseDepthLandmark::new(ray, depth).unwrap();
    let factor = FrozenReprojection::new(&window, frames, camera, landmark, observed).unwrap();
    let sample = factor.initial_linearization();
    let states = frames.map(|frame| *window.get(frame).unwrap());
    let step = 1e-7;
    for (endpoint, jacobian) in [sample.host, sample.target].into_iter().enumerate() {
        for column in 0..6 {
            let residual = |signed_step| {
                let mut states = states;
                let mut delta = [0.0; 15];
                delta[column] = signed_step;
                states[endpoint].apply_increment(&delta).unwrap();
                landmark
                    .residual(&camera, &states[0].pose, &states[1].pose, observed)
                    .unwrap()
            };
            let plus = residual(step);
            let minus = residual(-step);
            for (row, derivatives) in jacobian.into_rows().into_iter().enumerate() {
                let finite_difference = (plus[row] - minus[row]) / (2.0 * step);
                assert!((derivatives[column] - finite_difference).abs() < 1e-6);
            }
        }
    }

    let residual_at_depth = |depth| {
        InverseDepthLandmark::new(ray, depth)
            .unwrap()
            .residual(&camera, &states[0].pose, &states[1].pose, observed)
            .unwrap()
    };
    let plus = residual_at_depth(depth + step);
    let minus = residual_at_depth(depth - step);
    for (row, [derivative]) in sample.inverse_depth.into_rows().into_iter().enumerate() {
        assert!((derivative - (plus[row] - minus[row]) / (2.0 * step)).abs() < 1e-6);
    }
}

#[test]
fn invalid_measurements_and_live_projections_return_typed_errors() {
    use vio_math::VioError;

    let (mut window, frames) = fixture();
    let landmark = InverseDepthLandmark::new([0.1, -0.2], 0.25).unwrap();
    let invalid = FrozenReprojection::new(&window, frames, camera(), landmark, [f64::NAN, 0.0]);
    assert_eq!(
        invalid.unwrap_err(),
        WindowError::Numerical(VioError::NonFiniteInput)
    );

    let factor = FrozenReprojection::new(&window, frames, camera(), landmark, [0.0; 2]).unwrap();
    let mut delta = [0.0; 15];
    delta[2] = -10.0;
    window.apply_increment(frames[0], &delta).unwrap();
    assert_eq!(
        factor.linearize(&window),
        Err(WindowError::Numerical(VioError::InvalidProjection))
    );
}
