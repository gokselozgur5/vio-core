#![forbid(unsafe_code)]

use vio_backend::NavigationState;
use vio_math::{Se3, Vec3};

const ACCELERATION: [[f64; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0],
    [-1.0, -2.0, 0.0],
    [1.0, 1.0, 0.0],
];

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn truth() -> [NavigationState; 5] {
    let mut position = [0.0; 3];
    let mut velocity = [0.0; 3];
    std::array::from_fn(|frame| {
        if frame > 0 {
            for (axis, acceleration) in ACCELERATION[frame - 1].into_iter().enumerate() {
                position[axis] += velocity[axis] + 0.5 * acceleration;
                velocity[axis] += acceleration;
            }
        }
        NavigationState {
            pose: Se3 {
                trans: vector(position),
                ..Se3::identity()
            },
            velocity: vector(velocity),
            gyro_bias: vector([0.0, 0.0, 0.01]),
            accel_bias: Vec3::zeros(),
        }
    })
}

#[test]
fn reference_trajectory_returns_to_rest_at_the_origin() {
    let states = truth();
    assert_ne!(states[2].pose.trans, states[0].pose.trans);
    assert_eq!(states[4], states[0]);
}

use vio_backend::InertialFactor;
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, VioError};

const GRAVITY: f64 = 9.81;
const SECOND_NS: i64 = 1_000_000_000;

fn samples(interval: i64, [x, y, z]: [f64; 3]) -> [MotionSample<f64>; 3] {
    [0, SECOND_NS / 2, SECOND_NS].map(|offset| MotionSample {
        timestamp_ns: interval * SECOND_NS + offset,
        angular_velocity: truth()[0].gyro_bias,
        acceleration: vector([x, y, z + GRAVITY]),
    })
}

fn span(samples: &[MotionSample<f64>; 3]) -> [i64; 2] {
    [samples[0].timestamp_ns, samples[2].timestamp_ns]
}

fn inertial(samples: &[MotionSample<f64>; 3]) -> Result<InertialFactor, VioError> {
    InertialFactor::<f64>::from_samples(
        samples,
        truth()[0].gyro_bias,
        Vec3::zeros(),
        ImuNoise::<f64>::diagonal([1.0; 6])?,
        Matrix::identity(),
    )
}

#[test]
fn inertial_observations_match_the_reference_trajectory() -> Result<(), VioError> {
    let states = truth();
    for (i, acceleration) in ACCELERATION.into_iter().enumerate() {
        let imu = samples(i as i64, acceleration);
        let gravity = vector([0.0, 0.0, -GRAVITY]);
        let residual = inertial(&imu)?.residual(&states[i], &states[i + 1], span(&imu), gravity)?;
        for (row, value) in residual.into_iter().enumerate() {
            assert!(
                value.abs() < 1e-10,
                "interval {i}, inertial row {row}: {value}"
            );
        }
    }
    Ok(())
}
