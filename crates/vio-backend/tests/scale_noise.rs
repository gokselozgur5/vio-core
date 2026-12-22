use vio_backend::{initialize_dynamic, DynamicError, DynamicInterval};
use vio_imu::MotionDelta;
use vio_math::{So3, Vec3};

const SCALE: f64 = 2.0;
const DT: f64 = 0.1;
fn vec3(values: [f64; 3]) -> Vec3<f64> {
    Vec3::from_rows(values.map(|value| [value]))
}
fn trajectory(t: f64) -> ([f64; 3], [f64; 3]) {
    let (sin_xy, cos_xy) = (2.2 * t).sin_cos();
    let (sin_z, cos_z) = (3.1 * t).sin_cos();
    (
        [0.5 * cos_xy, 0.5 * sin_xy, 0.15 * sin_z],
        [-1.1 * sin_xy, 1.1 * cos_xy, 0.465 * cos_z],
    )
}
fn intervals() -> [DynamicInterval; 20] {
    core::array::from_fn(|index| {
        let t = index as f64 * DT;
        let start_ns = index as i64 * 100_000_000;
        let (p0, v0) = trajectory(t);
        let (p1, v1) = trajectory(t + DT);
        let gravity = [0.0, 0.0, -9.81];
        // Integrate acceleration minus gravity in the nonrotating body frame.
        DynamicInterval {
            span_ns: [start_ns, start_ns + 100_000_000],
            delta: MotionDelta {
                rotation: So3::identity(),
                velocity: vec3(core::array::from_fn(|i| v1[i] - v0[i] - gravity[i] * DT)),
                position: vec3(core::array::from_fn(|i| {
                    p1[i] - p0[i] - v0[i] * DT - 0.5 * gravity[i] * DT * DT
                })),
            },
        }
    })
}

#[test]
fn preserves_exact_and_unexcited_alignment() {
    let intervals = intervals();
    let exact: [_; 21] =
        core::array::from_fn(|i| vec3(trajectory(i as f64 * DT).0.map(|x| x / SCALE)));
    let mut output = [vec3([0.0; 3]); 21];
    let mut fit = |positions: &[_; 21]| {
        initialize_dynamic(positions, &intervals, So3::identity(), &mut output)
    };
    assert!((fit(&exact).unwrap().scale - SCALE).abs() < 1e-10);
    assert_eq!(fit(&[exact[0]; 21]), Err(DynamicError::Unobservable));
}
