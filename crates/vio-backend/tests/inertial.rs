use vio_backend::{InertialFactor, NavigationState};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, So3, Vec3, VioError};

const SPAN: [i64; 2] = [0, 1_000_000_000];

fn vector(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::from_rows([[x], [y], [z]])
}

fn samples() -> [MotionSample; 3] {
    [SPAN[0], 500_000_000, SPAN[1]].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: vector(0.0, 0.0, 0.4),
        acceleration: vector(0.0, 0.0, 2.0),
    })
}

fn factor() -> InertialFactor {
    let noise = ImuNoise::<f64>::diagonal([1.0; 6]).unwrap();
    InertialFactor::<f64>::from_samples(
        &samples(),
        Vec3::zeros(),
        Vec3::zeros(),
        noise,
        Matrix::identity(),
    )
    .unwrap()
}

fn states() -> [NavigationState; 2] {
    [0.0, 1.0].map(|t| NavigationState {
        pose: Se3 {
            rot: So3::exp(&vector(0.0, 0.0, 0.7 + 0.4 * t)).unwrap(),
            trans: vector(1.0 + 3.0 * t, 2.0, 4.0 - 4.0 * t * t),
        },
        velocity: vector(3.0, 0.0, -8.0 * t),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    })
}

#[test]
fn exact_two_keyframe_motion() {
    let [start, end] = states();
    let residual = factor()
        .residual(&start, &end, SPAN, vector(0.0, 0.0, -10.0))
        .unwrap();
    assert!(residual.iter().all(|x| x.abs() < 1e-10), "{residual:?}");
}

#[test]
fn right_updates_match_independent_whitening_on_the_spin_axis() {
    let [start, end] = states();
    let factor = factor();
    let evaluate = |start: &NavigationState, end: &NavigationState| {
        factor
            .residual(start, end, SPAN, vector(0.0, 0.0, -10.0))
            .unwrap()
    };
    let h = 0.001;
    // Axial velocity and position have covariance [[3/8, 3/16], [3/16, 13/128]].
    let cases = [
        (2, [(8, h / 0.0078125_f64.sqrt()), (0, 0.0)]),
        (5, [(2, h / 0.375_f64.sqrt()), (0, 0.0)]),
        (
            8,
            [
                (5, h / 0.375_f64.sqrt()),
                (8, -0.5 * h / 0.0078125_f64.sqrt()),
            ],
        ),
        (11, [(11, h), (0, 0.0)]),
        (14, [(14, h), (0, 0.0)]),
    ];
    for (axis, entries) in cases {
        let mut update = [0.0; 15];
        update[axis] = h;
        let mut changed = end;
        changed.apply_increment(&update).unwrap();
        let mut expected = [0.0; 15];
        for (i, value) in entries {
            expected[i] = value;
        }
        for (actual, expected) in evaluate(&start, &changed).into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-10,
                "axis {axis}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn starting_bias_changes_correct_the_measured_motion() {
    let [mut start, mut end] = states();
    let h = 0.001;
    start.gyro_bias = vector(0.0, 0.0, h);
    end.gyro_bias = start.gyro_bias;
    start.accel_bias = vector(0.0, 0.0, h);
    end.accel_bias = start.accel_bias;
    let residual = factor()
        .residual(&start, &end, SPAN, vector(0.0, 0.0, -10.0))
        .unwrap();
    for (i, value) in residual.into_iter().enumerate() {
        let expected = if i == 2 || i == 5 {
            h / 0.375_f64.sqrt()
        } else {
            0.0
        };
        assert!((value - expected).abs() < 1e-10, "row {i}: {value}");
    }
}

#[test]
fn rejects_mismatched_endpoint_timestamps() {
    let [start, end] = states();
    let factor = factor();
    for span in [
        [1, SPAN[1]],
        [SPAN[0], SPAN[1] - 1],
        [1, SPAN[1] + 1],
        [SPAN[1], SPAN[0]],
    ] {
        assert_eq!(
            factor.residual(&start, &end, span, Vec3::zeros()),
            Err(VioError::InvalidParameter)
        );
    }
}

#[test]
fn rejects_singular_motion_and_bias_covariances() {
    let build = |samples: &[MotionSample], variance, bias_covariance| {
        InertialFactor::<f64>::from_samples(
            samples,
            Vec3::zeros(),
            Vec3::zeros(),
            ImuNoise::<f64>::diagonal([variance; 6]).unwrap(),
            bias_covariance,
        )
        .unwrap_err()
    };
    assert_eq!(
        build(&samples(), 0.0, Matrix::identity()),
        VioError::SingularMatrix
    );
    assert_eq!(
        build(&samples(), 1.0, Matrix::zeros()),
        VioError::SingularMatrix
    );
    assert_eq!(
        build(&samples()[..2], 1.0, Matrix::identity()),
        VioError::SingularMatrix
    );
}

#[test]
fn rejects_nonfinite_terminal_measurement() {
    let mut samples = samples();
    samples[2].acceleration = vector(f64::NAN, 0.0, 0.0);
    assert_eq!(
        InertialFactor::<f64>::from_samples(
            &samples,
            Vec3::zeros(),
            Vec3::zeros(),
            ImuNoise::<f64>::diagonal([1.0; 6]).unwrap(),
            Matrix::identity(),
        )
        .unwrap_err(),
        VioError::NonFiniteInput
    );
}

#[test]
fn rejects_nonfinite_state_or_gravity() {
    let [start, mut end] = states();
    let factor = factor();
    assert_eq!(
        factor.residual(&start, &end, SPAN, vector(0.0, f64::INFINITY, 0.0)),
        Err(VioError::NonFiniteInput)
    );
    end.gyro_bias = vector(f64::NAN, 0.0, 0.0);
    assert_eq!(
        factor.residual(&start, &end, SPAN, Vec3::zeros()),
        Err(VioError::NonFiniteInput)
    );
}

#[test]
fn reconstructs_constant_acceleration_in_single_precision() {
    let samples = [0, 500_000_000, 1_000_000_000].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::<f32>::zeros(),
        acceleration: Vec3::from_rows([[0.0], [0.0], [2.0]]),
    });
    let zero = Vec3::zeros();
    let factor = InertialFactor::<f32>::from_samples(
        &samples,
        zero,
        zero,
        ImuNoise::<f32>::diagonal([1.0; 6]).unwrap(),
        Matrix::identity(),
    )
    .unwrap();
    let start = NavigationState {
        pose: Se3::identity(),
        velocity: zero,
        gyro_bias: zero,
        accel_bias: zero,
    };
    let mut end = start;
    end.pose.trans = Vec3::from_rows([[0.0], [0.0], [-4.0]]);
    end.velocity = Vec3::from_rows([[0.0], [0.0], [-8.0]]);
    let gravity = Vec3::from_rows([[0.0], [0.0], [-10.0]]);
    let residual = factor.residual(&start, &end, SPAN, gravity).unwrap();
    assert!(residual.iter().all(|x| x.abs() < 1e-5), "{residual:?}");
}
