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

const SCALE: f64 = 2.7;
const GRAVITY: [f64; 3] = [2.3, -4.1, -8.6];

struct Trajectory {
    positions: [Vec3<f64>; 5],
    velocities: [Vec3<f64>; 5],
    intervals: [DynamicInterval; 4],
    rotation: So3<f64>,
}

fn excited_trajectory() -> Trajectory {
    let mut position = [1.2, -2.0, 3.4];
    let mut velocity = [0.2, -0.7, 0.3];
    let mut positions = [vec3(position.map(|x| x / SCALE)); 5];
    let mut velocities = [vec3(velocity); 5];
    let rotation = So3::exp(&vec3([0.3, -0.5, 0.2])).unwrap();
    let mut attitude = rotation;
    let times = [0, 200_000_000, 650_000_000, 950_000_000, 1_600_000_000];
    let acceleration = [
        [1.0, 2.0, 0.4],
        [-2.0, 0.3, 1.0],
        [0.7, -1.1, 3.0],
        [3.2, 0.2, -2.1],
    ];
    let intervals = core::array::from_fn(|i| {
        let dt = (times[i + 1] - times[i]) as f64 * 1e-9;
        let a = acceleration[i];
        for j in 0..3 {
            position[j] += dt * (velocity[j] + 0.5 * dt * a[j]);
            velocity[j] += dt * a[j];
        }
        positions[i + 1] = vec3(position.map(|x| x / SCALE));
        velocities[i + 1] = vec3(velocity);
        let force = core::array::from_fn(|j| a[j] - GRAVITY[j]);
        let step = So3::exp(&vec3([0.15, 0.1 * (i as f64 + 1.0), -0.25])).unwrap();
        let delta = motion_delta(attitude, step, force, dt);
        attitude = attitude.compose(&step).unwrap();
        DynamicInterval {
            span_ns: [times[i], times[i + 1]],
            delta,
        }
    });
    Trajectory {
        positions,
        velocities,
        intervals,
        rotation,
    }
}

#[test]
fn recovers_metric_alignment_with_irregular_spans() {
    let mut trajectory = excited_trajectory();
    for perturbation in [0.0, 1e-5] {
        let p = &mut trajectory.intervals[1].delta.position;
        let mut rows = p.into_rows();
        rows[2][0] += perturbation;
        *p = Vec3::from_rows(rows);
        let mut velocities = [vec3([0.0; 3]); 5];
        let estimate = initialize_dynamic(
            &trajectory.positions,
            &trajectory.intervals,
            trajectory.rotation,
            &mut velocities,
        )
        .unwrap();
        let tolerance = 1e-10 + 10.0 * perturbation;
        assert!((estimate.scale - SCALE).abs() < tolerance);
        assert_vector_near(estimate.gravity, vec3(GRAVITY), tolerance);
        for (actual, expected) in velocities.into_iter().zip(trajectory.velocities) {
            assert_vector_near(actual, expected, tolerance);
        }
    }
}

fn assert_vector_near(actual: Vec3<f64>, expected: Vec3<f64>, tolerance: f64) {
    for ([actual], [expected]) in actual.into_rows().into_iter().zip(expected.into_rows()) {
        assert!(
            (actual - expected).abs() < tolerance,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn rejects_nearly_constant_acceleration() {
    let mut trajectory = excited_trajectory();
    trajectory.positions[0] = vec3([0.0; 3]);
    for (index, position) in trajectory.positions.iter_mut().enumerate().skip(1) {
        let t = trajectory.intervals[index - 1].span_ns[1] as f64 * 1e-9;
        *position = vec3([t * t + 1e-9 * t * t * t, -0.2 * t * t, 0.4 * t * t]);
    }
    assert_eq!(trajectory_error(&trajectory), DynamicError::Unobservable);
}

#[test]
fn rejects_negative_scale_and_invalid_measurements() {
    let mut trajectory = excited_trajectory();
    for position in &mut trajectory.positions {
        *position = Vec3::from_rows(position.into_rows().map(|[x]| [-x]));
    }
    assert_eq!(
        trajectory_error(&trajectory),
        DynamicError::NonPositiveScale
    );
    trajectory.intervals[0].delta.velocity = vec3([f64::NAN, 0.0, 0.0]);
    assert_eq!(
        trajectory_error(&trajectory),
        DynamicError::NonFiniteMeasurement
    );
    trajectory.intervals[1].span_ns[0] += 1;
    assert_eq!(trajectory_error(&trajectory), DynamicError::InvalidSpan);
}

fn trajectory_error(trajectory: &Trajectory) -> DynamicError {
    let mut output = [vec3([42.0; 3]); 5];
    let error = initialize_dynamic(
        &trajectory.positions,
        &trajectory.intervals,
        trajectory.rotation,
        &mut output,
    )
    .unwrap_err();
    assert_eq!(output, [vec3([42.0; 3]); 5]);
    error
}

#[test]
fn rejects_position_roundoff_as_excitation() {
    let mut trajectory = excited_trajectory();
    for (i, position) in trajectory.positions.iter_mut().enumerate() {
        let jitter = if i == 2 { f64::EPSILON } else { 0.0 };
        *position = vec3([1.0 + jitter, -1.0, 1.0]);
    }
    assert_eq!(trajectory_error(&trajectory), DynamicError::Unobservable);
}
