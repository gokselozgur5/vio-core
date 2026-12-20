use vio_backend::{
    DynamicInterval, HandoverError, InitializationEvent, InitializationHandover, StationaryError,
    StationaryThresholds,
};
use vio_imu::{MotionDelta, MotionSample};
use vio_math::{So3, Vec3};

const LIMITS: StationaryThresholds = StationaryThresholds {
    min_samples: 3,
    min_duration_ns: 20_000_000,
    max_gap_ns: 10_000_000,
    gravity_magnitude: 9.75,
    gravity_tolerance: 0.02,
    max_accel_deviation: 0.02,
    max_gyro_deviation: 0.002,
    max_angular_speed: 0.1,
};

fn vec3(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

fn sample(index: i64, force: [f64; 3], rate: [f64; 3]) -> MotionSample {
    MotionSample {
        timestamp_ns: index * 10_000_000,
        acceleration: vec3(force),
        angular_velocity: vec3(rate),
    }
}

fn still<const N: usize>() -> [MotionSample; N] {
    core::array::from_fn(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0; 3]))
}

fn spinning<const N: usize>() -> [MotionSample; N] {
    core::array::from_fn(|i| sample(i as i64, [0.0, 0.0, 9.75], [0.0, 0.0, 0.2]))
}

fn rest_interval(index: i64) -> DynamicInterval {
    DynamicInterval {
        span_ns: [index * 1_000_000_000, (index + 1) * 1_000_000_000],
        delta: MotionDelta {
            rotation: So3::identity(),
            velocity: vec3([0.0, 0.0, 9.75]),
            position: vec3([0.0, 0.0, 4.875]),
        },
    }
}

fn short_dynamic() -> ([Vec3<f64>; 3], [DynamicInterval; 2]) {
    ([vec3([0.0; 3]); 3], [rest_interval(0), rest_interval(1)])
}

fn excited_dynamic() -> ([Vec3<f64>; 4], [DynamicInterval; 3]) {
    let gravity = [0.0, 0.0, -9.75];
    let accel = [[1.0, 0.2, 0.0], [-0.4, 1.1, 0.3], [0.5, -0.8, 1.2]];
    let mut position = [0.0; 3];
    let mut velocity = [0.1, -0.2, 0.0];
    let mut positions = [vec3(position); 4];
    let intervals = core::array::from_fn(|i| {
        let a = accel[i];
        for j in 0..3 {
            position[j] += velocity[j] + 0.5 * a[j];
            velocity[j] += a[j];
        }
        positions[i + 1] = vec3(position);
        let force = core::array::from_fn(|j| a[j] - gravity[j]);
        DynamicInterval {
            span_ns: [i as i64 * 1_000_000_000, (i as i64 + 1) * 1_000_000_000],
            delta: MotionDelta {
                rotation: So3::identity(),
                velocity: vec3(force),
                position: vec3(force.map(|x| 0.5 * x)),
            },
        }
    });
    (positions, intervals)
}

#[test]
fn short_history_then_stationary_selects_stationary_mode() {
    let (positions, intervals) = short_dynamic();
    let mut velocities = [vec3([0.0; 3]); 3];
    let mut handover = InitializationHandover::new();
    assert_eq!(
        handover
            .observe(
                &still::<2>(),
                &LIMITS,
                &positions,
                &intervals,
                So3::identity(),
                &mut velocities,
            )
            .unwrap(),
        None
    );
    assert_eq!(handover.event(), None);
    let event = handover
        .observe(
            &still::<3>(),
            &LIMITS,
            &positions,
            &intervals,
            So3::identity(),
            &mut velocities,
        )
        .unwrap();
    assert!(matches!(event, Some(InitializationEvent::Stationary(_))));
}

#[test]
fn short_history_then_excited_selects_dynamic_mode() {
    let (short_positions, short_intervals) = short_dynamic();
    let mut short_velocities = [vec3([0.0; 3]); 3];
    let mut handover = InitializationHandover::new();
    assert_eq!(
        handover
            .observe(
                &spinning::<2>(),
                &LIMITS,
                &short_positions,
                &short_intervals,
                So3::identity(),
                &mut short_velocities,
            )
            .unwrap(),
        None
    );
    let (positions, intervals) = excited_dynamic();
    let mut velocities = [vec3([0.0; 3]); 4];
    let event = handover
        .observe(
            &spinning::<3>(),
            &LIMITS,
            &positions,
            &intervals,
            So3::identity(),
            &mut velocities,
        )
        .unwrap();
    assert!(matches!(event, Some(InitializationEvent::Dynamic(_))));
}

#[test]
fn one_event_leaves_stationary_state_while_unobservable() {
    let (positions, intervals) = short_dynamic();
    let mut velocities = [vec3([7.0; 3]); 3];
    let mut handover = InitializationHandover::new();
    let first = handover
        .observe(
            &still::<3>(),
            &LIMITS,
            &positions,
            &intervals,
            So3::identity(),
            &mut velocities,
        )
        .unwrap()
        .unwrap();
    assert_eq!(handover.event(), Some(first));
    assert_eq!(
        handover
            .observe(
                &spinning::<2>(),
                &LIMITS,
                &positions,
                &intervals,
                So3::identity(),
                &mut velocities,
            )
            .unwrap(),
        None
    );
    assert_eq!(handover.event(), Some(first));
    assert_eq!(velocities, [vec3([7.0; 3]); 3]);
}

#[test]
fn one_event_leaves_dynamic_state_while_unobservable() {
    let (positions, intervals) = excited_dynamic();
    let mut velocities = [vec3([0.0; 3]); 4];
    let mut handover = InitializationHandover::new();
    let first = handover
        .observe(
            &spinning::<3>(),
            &LIMITS,
            &positions,
            &intervals,
            So3::identity(),
            &mut velocities,
        )
        .unwrap()
        .unwrap();
    let held_velocities = velocities;
    let (short_positions, short_intervals) = short_dynamic();
    let mut short_velocities = [vec3([3.0; 3]); 3];
    assert_eq!(
        handover
            .observe(
                &spinning::<2>(),
                &LIMITS,
                &short_positions,
                &short_intervals,
                So3::identity(),
                &mut short_velocities,
            )
            .unwrap(),
        None
    );
    assert_eq!(handover.event(), Some(first));
    assert_eq!(velocities, held_velocities);
    assert_eq!(short_velocities, [vec3([3.0; 3]); 3]);
}

fn assert_nonfinite_blocks_dynamic(samples: &[MotionSample]) {
    let (positions, intervals) = excited_dynamic();
    let mut velocities = [vec3([0.0; 3]); 4];
    let mut handover = InitializationHandover::new();
    assert_eq!(
        handover.observe(
            samples,
            &LIMITS,
            &positions,
            &intervals,
            So3::identity(),
            &mut velocities,
        ),
        Err(HandoverError::Stationary(
            StationaryError::NonFiniteMeasurement
        ))
    );
    assert_eq!(handover.event(), None);
    assert_eq!(velocities, [vec3([0.0; 3]); 4]);
}

#[test]
fn short_history_with_nan_does_not_select_dynamic() {
    let mut samples = still::<2>();
    samples[1].acceleration = vec3([f64::NAN, 0.0, 9.75]);
    assert_nonfinite_blocks_dynamic(&samples);
}

#[test]
fn gapped_history_with_nan_does_not_select_dynamic() {
    let mut samples = still::<3>();
    samples[2].timestamp_ns = 30_000_000;
    samples[2].acceleration = vec3([f64::NAN, 0.0, 9.75]);
    assert_nonfinite_blocks_dynamic(&samples);
}

#[test]
fn spinning_history_with_nan_or_inf_does_not_select_dynamic() {
    let mut nan_accel = spinning::<3>();
    nan_accel[1].acceleration = vec3([f64::NAN, 0.0, 9.75]);
    assert_nonfinite_blocks_dynamic(&nan_accel);

    let mut nan_gyro = spinning::<3>();
    nan_gyro[2].angular_velocity = vec3([0.0, 0.0, f64::NAN]);
    assert_nonfinite_blocks_dynamic(&nan_gyro);

    let mut inf_accel = spinning::<3>();
    inf_accel[2].acceleration = vec3([f64::INFINITY, 0.0, 9.75]);
    assert_nonfinite_blocks_dynamic(&inf_accel);
}
