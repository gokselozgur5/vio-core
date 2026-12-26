use vio_imu::{ImageSpan, ImuNoise, MotionIntegrator, MotionSample};
use vio_math::{Vec3, VioError};

fn sample(timestamp_ns: i64, rate: f64) -> MotionSample {
    MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows([[0.0], [0.0], [rate]]),
        acceleration: Vec3::from_rows([[rate], [0.0], [0.0]]),
    }
}

fn trace() -> [MotionSample; 3] {
    [
        sample(0, 1.0),
        sample(10_000_000, 2.0),
        sample(25_000_000, 4.0),
    ]
}

#[test]
fn covers_the_trace_from_first_to_last_sample() {
    let samples = trace();
    let span = ImageSpan::new(&samples).unwrap();
    assert_eq!(span.duration_ns(), 25_000_000);
    assert_eq!(span.samples().count(), 3);
}

#[test]
fn an_image_on_a_sample_adds_no_duplicate() {
    let samples = trace();
    let span = ImageSpan::new(&samples).unwrap();
    for (image_ns, counts) in [(0, [1, 3]), (10_000_000, [2, 2]), (25_000_000, [3, 1])] {
        let (before, after) = span.split_at(image_ns).unwrap();
        assert_eq!([before.samples().count(), after.samples().count()], counts);
        assert_eq!(before.duration_ns() + after.duration_ns(), 25_000_000);
    }
}

#[test]
fn rejects_an_image_outside_the_span() {
    let samples = trace();
    let span = ImageSpan::new(&samples).unwrap();
    for image_ns in [i64::MIN, -1, 25_000_001, i64::MAX] {
        let error = span.split_at(image_ns).unwrap_err();
        assert_eq!(error, VioError::InvalidParameter);
    }
}

#[test]
fn interpolates_one_boundary_sample_shared_by_both_spans() {
    let samples = trace();
    let span = ImageSpan::new(&samples).unwrap();
    let (before, after) = span.split_at(15_000_000).unwrap();
    let boundary = before.samples().last().unwrap();
    let shared = after.samples().next().unwrap();
    for point in [boundary, shared] {
        assert_eq!(point.timestamp_ns, 15_000_000);
        assert!((point.angular_velocity.into_rows()[2][0] - 8.0 / 3.0).abs() < 1e-12);
        assert!((point.acceleration.into_rows()[0][0] - 8.0 / 3.0).abs() < 1e-12);
    }
    assert_eq!(before.duration_ns(), 15_000_000);
    assert_eq!(after.duration_ns(), 10_000_000);
}

#[test]
fn integrates_each_span_up_to_the_image() {
    let samples = trace();
    let noise = ImuNoise::diagonal([1e-4; 6]).unwrap();
    let zero = Vec3::from_rows([[0.0]; 3]);
    let start = MotionIntegrator::with_noise(zero, zero, noise).unwrap();
    let span = ImageSpan::new(&samples).unwrap();
    let (before, after) = span.split_at(15_000_000).unwrap();
    let angle = |m: &MotionIntegrator| m.delta().rotation.matrix().into_rows()[1][0].asin();
    for (part, expected) in [(before, 2.0 / 75.0), (after, 1.0 / 30.0), (span, 0.06)] {
        let mut integrator = start.clone();
        part.integrate(&mut integrator).unwrap();
        assert!((angle(&integrator) - expected).abs() < 1e-12);
    }
    let mut joined = start.clone();
    before.integrate(&mut joined).unwrap();
    after.integrate(&mut joined).unwrap();
    assert!((angle(&joined) - 0.06).abs() < 1e-12);
}

#[test]
fn a_split_stays_close_to_the_unsplit_trace_under_changing_axes() {
    // Rate and force turn from x to y to z, so the rotations do not commute.
    let turning = |timestamp_ns, rate, force| MotionSample::<f64> {
        timestamp_ns,
        angular_velocity: Vec3::from_rows(rate),
        acceleration: Vec3::from_rows(force),
    };
    let samples = [
        turning(0, [[1.0], [0.0], [0.0]], [[2.0], [0.0], [0.0]]),
        turning(10_000_000, [[0.0], [2.0], [0.0]], [[0.0], [4.0], [0.0]]),
        turning(25_000_000, [[0.0], [0.0], [4.0]], [[0.0], [0.0], [8.0]]),
    ];
    let zero = Vec3::from_rows([[0.0]; 3]);
    let start = MotionIntegrator::new(zero, zero).unwrap();
    let span = ImageSpan::new(&samples).unwrap();
    let (before, after) = span.split_at(15_000_000).unwrap();
    let (mut whole, mut joined) = (start.clone(), start);
    span.integrate(&mut whole).unwrap();
    before.integrate(&mut joined).unwrap();
    after.integrate(&mut joined).unwrap();
    let (whole, joined) = (whole.delta(), joined.delta());
    let rotation = (whole.rotation.matrix().into_rows().into_iter().flatten())
        .zip(joined.rotation.matrix().into_rows().into_iter().flatten());
    let velocity = (whole.velocity.into_rows().into_iter().flatten())
        .zip(joined.velocity.into_rows().into_iter().flatten());
    let position = (whole.position.into_rows().into_iter().flatten())
        .zip(joined.position.into_rows().into_iter().flatten());
    fn largest(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    }
    let measured = [largest(rotation), largest(velocity), largest(position)];
    // Largest entry differences of rotation, velocity (m/s) and position (m).
    // Measured 1.0e-4, 2.0e-4 and 1.0e-4. The image splits the 15 ms interval
    // that turns from y to z: two rotations in turn differ from their mean by
    // half their cross product, the rotated force at the image is off the line
    // between the ends (velocity), and holding one mean force over the whole
    // interval moves the position by about change * duration^2 / 12.
    const BOUNDS: [f64; 3] = [3e-4, 6e-4, 3e-4];
    for (difference, bound) in measured.into_iter().zip(BOUNDS) {
        // The lower limit keeps the comparison from passing on equal results.
        assert!((bound / 10.0..bound).contains(&difference), "{measured:?}");
    }
}

#[test]
fn a_rejected_span_leaves_the_integrator_unchanged() {
    let mut samples = trace();
    samples[2] = sample(25_000_000, 40.0);
    let zero = Vec3::from_rows([[0.0]; 3]);
    let mut integrator = MotionIntegrator::new(zero, zero).unwrap();
    let span = ImageSpan::new(&samples).unwrap();
    let error = span.integrate(&mut integrator).unwrap_err();
    assert_eq!(error, VioError::InvalidImuSample);
    assert_eq!(
        integrator.delta(),
        MotionIntegrator::new(zero, zero).unwrap().delta()
    );
}

// Covers 20 ms with the image a quarter of the way in, so that swapped
// interpolation weights give different values.
fn quarter_trace() -> [MotionSample<f32>; 2] {
    let sample = |timestamp_ns, rate, force| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::from_rows([[0.0], [0.0], [rate]]),
        acceleration: Vec3::from_rows(force),
    };
    [
        sample(100_000_000, 1.0, [[2.0], [-4.0], [8.0]]),
        sample(120_000_000, 3.0, [[6.0], [4.0], [-8.0]]),
    ]
}

#[test]
fn interpolates_the_boundary_at_a_quarter_in_single_precision() {
    const TOLERANCE: f32 = 1e-6;
    let samples = quarter_trace();
    let span = ImageSpan::new(&samples).unwrap();
    let (before, after) = span.split_at(105_000_000).unwrap();
    let boundary = before.samples().last().unwrap();
    let shared = after.samples().next().unwrap();
    for point in [boundary, shared] {
        assert_eq!(point.timestamp_ns, 105_000_000);
        let rate = point.angular_velocity.into_rows();
        let force = point.acceleration.into_rows();
        for (axis, expected) in [0.0, 0.0, 1.5].into_iter().enumerate() {
            assert!((rate[axis][0] - expected).abs() < TOLERANCE);
        }
        for (axis, expected) in [3.0, -2.0, 4.0].into_iter().enumerate() {
            assert!((force[axis][0] - expected).abs() < TOLERANCE);
        }
    }
    assert_eq!(before.duration_ns(), 5_000_000);
    assert_eq!(after.duration_ns(), 15_000_000);
    assert_eq!(
        before.duration_ns() + after.duration_ns(),
        span.duration_ns()
    );
}

#[test]
fn integrates_both_parts_of_a_quarter_split_in_single_precision() {
    const TOLERANCE: f32 = 1e-7;
    let samples = quarter_trace();
    let span = ImageSpan::new(&samples).unwrap();
    let (before, after) = span.split_at(105_000_000).unwrap();
    let zero = Vec3::from_rows([[0.0_f32]; 3]);
    let start = MotionIntegrator::new(zero, zero).unwrap();
    let angle = |m: &MotionIntegrator<f32>| {
        let rotation = m.delta().rotation.matrix().into_rows();
        rotation[1][0].atan2(rotation[0][0])
    };
    // Mean rate times duration: 1.25 * 0.005, 2.25 * 0.015 and 2.0 * 0.02.
    for (part, expected) in [(before, 0.00625), (after, 0.03375), (span, 0.04)] {
        let mut integrator = start.clone();
        part.integrate(&mut integrator).unwrap();
        assert!((angle(&integrator) - expected).abs() < TOLERANCE);
    }
    let mut joined = start.clone();
    before.integrate(&mut joined).unwrap();
    after.integrate(&mut joined).unwrap();
    assert!((angle(&joined) - 0.04).abs() < TOLERANCE);
}

// Holds one reading along z for 5 ms and splits it at the image.
macro_rules! assert_split_keeps {
    ($scalar:ty, $rate:expr, $force:expr, $image_ns:expr) => {{
        let held = |timestamp_ns| MotionSample::<$scalar> {
            timestamp_ns,
            angular_velocity: Vec3::from_rows([[0.0], [0.0], [$rate]]),
            acceleration: Vec3::from_rows([[0.0], [0.0], [$force]]),
        };
        let samples = [held(0), held(5_000_000)];
        let span = ImageSpan::new(&samples).unwrap();
        let (before, after) = span.split_at($image_ns).unwrap();
        let boundary = before.samples().last().unwrap();
        assert_eq!(boundary.timestamp_ns, $image_ns);
        let rate = boundary.angular_velocity.into_rows();
        assert_eq!(rate, [[0.0], [0.0], [$rate]]);
        let force = boundary.acceleration.into_rows();
        assert_eq!(force, [[0.0], [0.0], [$force]]);
        let zero = Vec3::from_rows([[0.0]; 3]);
        let mut integrator = MotionIntegrator::<$scalar>::new(zero, zero).unwrap();
        assert_eq!(before.integrate(&mut integrator), Ok(()));
        assert_eq!(after.integrate(&mut integrator), Ok(()));
    }};
}

#[test]
fn a_reading_held_at_the_limit_survives_the_split() {
    assert_split_keeps!(f64, 35.0, 0.0, 2_000);
    assert_split_keeps!(f64, 0.0, 160.0, 1_000);
    assert_split_keeps!(f32, 35.0, 0.0, 64_000);
    assert_split_keeps!(f32, 0.0, 160.0, 10_000);
}

// Splits 5 ms of readings along z and returns the integration result and boundary.
macro_rules! split_z {
    ($scalar:ty, $first:expr, $second:expr, $image_ns:expr) => {{
        let at = |timestamp_ns, [rate, force]: [$scalar; 2]| MotionSample::<$scalar> {
            timestamp_ns,
            angular_velocity: Vec3::from_rows([[0.0], [0.0], [rate]]),
            acceleration: Vec3::from_rows([[0.0], [0.0], [force]]),
        };
        let samples = [at(0, $first), at(5_000_000, $second)];
        let span = ImageSpan::new(&samples).unwrap();
        let (before, after) = span.split_at($image_ns).unwrap();
        let boundary = before.samples().last().unwrap();
        let zero = Vec3::from_rows([[0.0]; 3]);
        let mut integrator = MotionIntegrator::<$scalar>::new(zero, zero).unwrap();
        let result = before
            .integrate(&mut integrator)
            .and_then(|()| after.integrate(&mut integrator));
        let rate = boundary.angular_velocity.into_rows()[2][0];
        let force = boundary.acceleration.into_rows()[2][0];
        (result, [rate, force])
    }};
}

#[test]
fn nearly_equal_readings_at_the_limit_survive_the_split() {
    macro_rules! check {
        ($scalar:ty, $rate:expr, $force:expr, $image_ns:expr) => {{
            let first: [$scalar; 2] = [$rate, $force];
            let second = first.map(|v| if v == 0.0 { v } else { v.next_down() });
            // Both directions, so either reading can be the lower one.
            for (a, b) in [(first, second), (second, first)] {
                let (result, boundary) = split_z!($scalar, a, b, $image_ns);
                for i in 0..2 {
                    assert!(
                        (second[i]..=first[i]).contains(&boundary[i]),
                        "{boundary:?}"
                    );
                }
                assert_eq!(result, Ok(()));
            }
        }};
    }
    check!(f64, 35.0, 0.0, 2_000);
    check!(f64, 0.0, 160.0, 1_000);
    check!(f32, 35.0, 0.0, 66_000);
    check!(f32, 0.0, 160.0, 10_000);
}

#[test]
fn a_nan_reading_on_one_side_is_still_rejected_after_the_split() {
    macro_rules! check {
        ($scalar:ty) => {{
            let nan = [<$scalar>::NAN; 2];
            let finite = [1.0; 2];
            for (a, b) in [(nan, finite), (finite, nan)] {
                let (result, boundary) = split_z!($scalar, a, b, 2_000);
                assert!(boundary.iter().all(|v| v.is_nan()), "{boundary:?}");
                assert_eq!(result, Err(VioError::NonFiniteInput));
            }
        }};
    }
    check!(f64);
    check!(f32);
}

#[test]
fn readings_at_the_norm_limit_on_two_axes_survive_the_split() {
    macro_rules! check {
        ($scalar:ty, $rate:expr, $force:expr, $image_ns:expr) => {{
            let at =
                |timestamp_ns, rate: [$scalar; 2], force: [$scalar; 2]| MotionSample::<$scalar> {
                    timestamp_ns,
                    angular_velocity: Vec3::from_rows([[rate[0]], [rate[1]], [0.0]]),
                    acceleration: Vec3::from_rows([[force[0]], [force[1]], [0.0]]),
                };
            let next = |[x, y]: [$scalar; 2]| {
                if x == 0.0 {
                    [x, y]
                } else {
                    [x.next_up(), y.next_down()]
                }
            };
            let samples = [
                at(0, $rate, $force),
                at(5_000_000, next($rate), next($force)),
            ];
            let span = ImageSpan::new(&samples).unwrap();
            let (before, after) = span.split_at($image_ns).unwrap();
            let zero = Vec3::from_rows([[0.0]; 3]);
            let mut integrator = MotionIntegrator::<$scalar>::new(zero, zero).unwrap();
            assert_eq!(before.integrate(&mut integrator), Ok(()));
            assert_eq!(after.integrate(&mut integrator), Ok(()));
        }};
    }
    check!(f64, [21.0, 28.0], [0.0, 0.0], 2_000);
    check!(f32, [21.0, 28.0], [0.0, 0.0], 52_000);
    check!(f64, [0.0, 0.0], [96.0, 128.0], 11_000);
    check!(f32, [0.0, 0.0], [96.0, 128.0], 1_000);
}

#[test]
fn readings_clearly_above_a_limit_are_still_rejected() {
    macro_rules! check {
        ($scalar:ty) => {{
            for (rate, force) in [(35.001, 0.0), (0.0, 160.001)] {
                let (result, _) = split_z!($scalar, [rate, force], [rate, force], 2_000);
                assert_eq!(result, Err(VioError::InvalidImuSample));
            }
        }};
    }
    check!(f64);
    check!(f32);
}
