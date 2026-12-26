use vio_imu::{ImageSpan, MotionSample};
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
