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
