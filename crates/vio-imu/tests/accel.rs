use vio_imu::{MotionIntegrator, MotionSample};
use vio_math::Vec3;

fn vector<T: vio_math::Scalar>(values: [T; 3]) -> Vec3<T> {
    Vec3::from_rows(values.map(|value| [value]))
}

#[test]
fn constant_orientation_matches_closed_form_across_calls() {
    let rate = vector([0.25_f32, -0.5, 0.75]);
    let bias = vector([0.25, -0.5, 0.75]);
    let mut motion = MotionIntegrator::<f32>::new(rate, bias).unwrap();
    let sample = |timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: rate,
        acceleration: vector([1.25, 1.5, 3.75]),
    };
    let samples = [sample(0), sample(250_000_000), sample(1_500_000_000)];
    motion.integrate(&samples[..2]).unwrap();
    motion.integrate(&samples[1..]).unwrap();

    let diagonal = |value| {
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { value } else { 0.0 }))
    };
    assert_eq!(
        motion.velocity_accel_bias_jacobian().into_rows(),
        diagonal(-1.5)
    );
    assert_eq!(
        motion.position_accel_bias_jacobian().into_rows(),
        diagonal(-1.125)
    );
    assert_eq!(motion.delta().velocity, vector([1.5, 3.0, 4.5]));
    assert_eq!(motion.delta().position, vector([1.125, 2.25, 3.375]));
}

macro_rules! check_changing_orientation {
    ($name:ident, $scalar:ty, $step:expr, $tolerance:expr) => {
        #[test]
        fn $name() {
            let sample = |timestamp_ns, rate, acceleration| MotionSample {
                timestamp_ns,
                angular_velocity: vector(rate),
                acceleration: vector(acceleration),
            };
            let samples = [
                sample(0, [1.2, 0.0, 0.0], [1.0, 2.0, 3.0]),
                sample(140_000_000, [0.0, -1.8, 0.0], [-2.0, 3.0, 1.0]),
                sample(510_000_000, [0.0, 0.0, 1.5], [4.0, -1.0, 2.0]),
                sample(740_000_000, [<$scalar>::NAN; 3], [<$scalar>::NAN; 3]),
            ];
            let integrate = |bias| {
                let zero = vector([0.0 as $scalar; 3]);
                let mut motion = MotionIntegrator::<$scalar>::new(zero, vector(bias)).unwrap();
                motion.integrate(&samples).unwrap();
                motion
            };
            let bias = [0.2, -0.3, 0.4];
            let nominal = integrate(bias);
            let velocity = nominal.velocity_accel_bias_jacobian();
            let position = nominal.position_accel_bias_jacobian();
            for column in 0..3 {
                let [plus, minus] = [$step, -$step].map(|offset| {
                    let mut perturbed = bias;
                    perturbed[column] += offset;
                    integrate(perturbed).delta()
                });
                let rotation = nominal.delta().rotation;
                assert_eq!([plus.rotation, minus.rotation], [rotation; 2]);
                let velocity_case = (velocity, plus.velocity, minus.velocity);
                let position_case = (position, plus.position, minus.position);
                for (jacobian, plus, minus) in [velocity_case, position_case] {
                    for (axis, row) in jacobian.into_rows().iter().enumerate() {
                        let expected = (plus.into_rows()[axis][0] - minus.into_rows()[axis][0])
                            / (2.0 * $step);
                        assert!((row[column] - expected).abs() < $tolerance);
                    }
                }
            }
        }
    };
}

check_changing_orientation!(changing_orientation_f32, f32, 0.002, 0.0002);
check_changing_orientation!(changing_orientation_f64, f64, 1e-6, 1e-8);

#[test]
fn rejected_window_preserves_derivatives_and_reset_clears_them() {
    let bias = vector([0.125_f64, -0.25, 0.5]);
    let mut motion = MotionIntegrator::<f64>::new(Vec3::zeros(), bias).unwrap();
    let sample = |timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: vector([1.0, 0.0, 0.0]),
        acceleration: bias,
    };
    let start = sample(0);
    let boundary = sample(250_000_000);
    motion.integrate(&[start, boundary]).unwrap();
    let derivatives = |motion: &MotionIntegrator<f64>| {
        [
            motion.velocity_accel_bias_jacobian().into_rows(),
            motion.position_accel_bias_jacobian().into_rows(),
        ]
    };
    let expected = derivatives(&motion);
    let nominal = motion.delta();
    let middle = sample(500_000_000);
    let invalid = MotionSample {
        acceleration: vector([f64::NAN; 3]),
        ..middle
    };
    let end = sample(750_000_000);
    assert_eq!(
        motion.integrate(&[boundary, invalid, end]),
        Err(vio_math::VioError::NonFiniteInput)
    );
    assert_eq!(derivatives(&motion), expected);
    assert_eq!(motion.delta(), nominal);

    let mut reference = motion.clone();
    reference.reset();
    reference
        .integrate(&[start, boundary, middle, end])
        .unwrap();
    motion.integrate(&[boundary, middle, end]).unwrap();
    assert_eq!(derivatives(&motion), derivatives(&reference));
    assert_eq!(motion.delta(), reference.delta());

    motion.reset();
    assert_eq!(derivatives(&motion), [[[0.0; 3]; 3]; 2]);
    assert_eq!(motion.biases(), (Vec3::zeros(), bias));
}
