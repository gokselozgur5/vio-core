use vio_backend::{initialize_dynamic, DynamicError, DynamicInterval};
use vio_imu::MotionDelta;
use vio_math::{So3, Vec3};

fn vec3(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

#[test]
fn pure_rotation_is_unobservable() {
    let rotation = So3::exp(&vec3([0.1, -0.2, 0.3])).unwrap();
    let position = vec3([1.0, 2.0, 3.0]);
    let force = [-2.0, 3.0, 9.1];
    let mut attitude = rotation;
    let intervals = core::array::from_fn::<_, 3, _>(|i| {
        let delta = motion_delta(attitude, rotation, force, 1.0);
        attitude = attitude.compose(&rotation).unwrap();
        DynamicInterval {
            span_ns: [i as i64 * 1_000_000_000, (i as i64 + 1) * 1_000_000_000],
            delta,
        }
    });
    let mut velocities = [position; 4];
    assert_eq!(
        initialize_dynamic(&[position; 4], &intervals, rotation, &mut velocities),
        Err(DynamicError::Unobservable)
    );
    assert_eq!(velocities, [position; 4]);
}

fn motion_delta(attitude: So3<f64>, step: So3<f64>, force: [f64; 3], dt: f64) -> MotionDelta<f64> {
    let inverse = attitude.inverse();
    MotionDelta {
        rotation: step,
        velocity: inverse.act(&vec3(force.map(|x| x * dt))).unwrap(),
        position: inverse
            .act(&vec3(force.map(|x| 0.5 * x * dt * dt)))
            .unwrap(),
    }
}
