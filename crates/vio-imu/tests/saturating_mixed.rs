use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::{Vec3, VioError};

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

// The readings at 35.1 rad/s are saturated raw, but not after the bias.
fn samples() -> [MotionSample; 5] {
    core::array::from_fn(|i| MotionSample {
        timestamp_ns: i as i64 * 5_000_000,
        angular_velocity: vector([if i % 2 == 1 { 35.1 } else { 1.0 }, 0.0, 0.0]),
        acceleration: vector([0.0, 0.0, 9.81]),
    })
}

fn integrator() -> MotionIntegrator<f64> {
    MotionIntegrator::new(vector([0.2, 0.0, 0.0]), vector([0.0; 3])).unwrap()
}

#[test]
fn boundary_accepted_by_a_strict_call_is_counted() {
    let s = samples();
    let mut motion = integrator();
    assert_eq!(motion.integrate(&s[..2]), Ok(()));
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(1));
}

#[test]
fn boundary_counted_by_a_saturating_call_is_not_counted_again() {
    let s = samples();
    let mut motion = integrator();
    assert_eq!(motion.integrate_saturating(&s[..2], 4.0), Ok(1));
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(0));
}

#[test]
fn reset_forgets_the_counted_boundary() {
    let s = samples();
    let mut motion = integrator();
    assert_eq!(motion.integrate_saturating(&s[..2], 4.0), Ok(1));
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(0));
    motion.reset();
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(1));
}

#[test]
fn strict_call_in_between_forgets_the_counted_boundary() {
    let s = samples();
    let mut motion = integrator();
    assert_eq!(motion.integrate_saturating(&s[..2], 4.0), Ok(1));
    assert_eq!(motion.integrate(&s[1..4]), Ok(()));
    assert_eq!(motion.integrate_saturating(&s[3..], 4.0), Ok(1));
}

#[test]
fn failed_strict_call_keeps_the_counted_boundary() {
    let s = samples();
    let mut bad = [s[1], s[2]];
    bad[1].angular_velocity = vector([f64::NAN, 0.0, 0.0]);
    let mut motion = integrator();
    assert_eq!(motion.integrate_saturating(&s[..2], 4.0), Ok(1));
    assert_eq!(motion.integrate(&bad), Err(VioError::NonFiniteInput));
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(0));
}

#[test]
fn failed_saturating_call_keeps_the_uncounted_boundary() {
    let s = samples();
    let mut bad = [s[1], s[2]];
    bad[1].angular_velocity = vector([f64::NAN, 0.0, 0.0]);
    let mut motion = integrator();
    assert_eq!(motion.integrate(&s[..2]), Ok(()));
    assert_eq!(
        motion.integrate_saturating(&bad, 4.0),
        Err(VioError::NonFiniteInput)
    );
    assert_eq!(motion.integrate_saturating(&s[1..3], 4.0), Ok(1));
}
