use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}

/// Samples from time zero at the given rate, from functions of time in seconds.
fn sampled(
    hz: i64,
    count: i64,
    rate: impl Fn(f64) -> f64,
    force: impl Fn(f64) -> f64,
) -> Vec<MotionSample> {
    (0..=count)
        .map(|index| {
            let timestamp_ns = index * (1_000_000_000 / hz);
            let t = timestamp_ns as f64 * 1e-9;
            MotionSample {
                timestamp_ns,
                angular_velocity: vector([0.0, 0.0, rate(t)]),
                acceleration: vector([force(t), 0.0, 0.0]),
            }
        })
        .collect()
}

fn integrated(samples: &[MotionSample]) -> MotionIntegrator {
    let mut motion = MotionIntegrator::new(vector([0.0; 3]), vector([0.0; 3])).unwrap();
    motion.integrate(samples).unwrap();
    motion
}

#[test]
fn linear_inputs_match_the_exact_increments() {
    let turn = integrated(&sampled(200, 20, |t| 10.0 * t, |_| 0.0)).delta();
    let [_, _, [angle]] = turn.rotation.log().into_rows();
    assert!((angle - 0.05).abs() < 1e-12, "angle {angle}");

    let push = integrated(&sampled(200, 20, |_| 0.0, |t| 10.0 * t)).delta();
    let [[velocity], _, _] = push.velocity.into_rows();
    let [[position], _, _] = push.position.into_rows();
    assert!((velocity - 0.05).abs() < 1e-12, "velocity {velocity}");
    assert!((position - 0.01 / 6.0).abs() < 3e-6, "position {position}");
}

#[test]
fn angle_error_falls_at_second_order() {
    let error = |hz| {
        let samples = sampled(hz, hz, |t| (4.0 * t).cos(), |_| 0.0);
        let [_, _, [angle]] = integrated(&samples).delta().rotation.log().into_rows();
        (angle - 4.0_f64.sin() / 4.0).abs()
    };
    let (coarse, fine) = (error(200), error(400));
    assert!(fine <= 0.3 * coarse, "{fine} against {coarse}");
}
