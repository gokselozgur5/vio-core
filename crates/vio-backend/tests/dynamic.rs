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
    let gravity = vec3([2.0, -3.0, -9.1]);
    let mut attitude = rotation;
    let intervals = core::array::from_fn::<_, 3, _>(|i| {
        let specific_force = attitude.inverse().act(&gravity).unwrap().into_rows();
        attitude = attitude.compose(&rotation).unwrap();
        DynamicInterval {
            span_ns: [i as i64 * 1_000_000_000, (i as i64 + 1) * 1_000_000_000],
            delta: MotionDelta {
                rotation,
                velocity: Vec3::from_rows(specific_force.map(|[x]| [-x])),
                position: Vec3::from_rows(specific_force.map(|[x]| [-0.5 * x])),
            },
        }
    });
    let mut velocities = [position; 4];
    assert_eq!(
        initialize_dynamic(&[position; 4], &intervals, rotation, &mut velocities),
        Err(DynamicError::Unobservable)
    );
    assert_eq!(velocities, [position; 4]);
}
