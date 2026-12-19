use vio_backend::{KeyframeWindow, NavigationState, NormalEquations};
use vio_math::{Se3, Vec3};

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

#[test]
fn conditioning_clamps_the_spectrum_and_is_exactly_symmetric() {
    let mut window = KeyframeWindow::<2>::new();
    let evicted = window.insert(state()).unwrap();
    let retained = window.insert(state()).unwrap();
    let mut batch = NormalEquations::<30>::default();
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = if i < 15 { 1.0 } else { 0.0 };
    }
    batch.hessian[15][16] = 3.0;
    batch.hessian[16][15] = 1.0;
    let prior = window
        .marginalize_frame::<30, 15, 1>(&[evicted, retained], evicted, &batch)
        .unwrap();
    let h = &prior.quadratic().hessian;
    for (i, row) in h.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            assert_eq!(x.to_bits(), h[j][i].to_bits());
            if i >= 2 || j >= 2 {
                assert_eq!(x, 0.0);
            }
        }
    }
    let trace = h[0][0] + h[1][1];
    let spread = (h[0][0] - h[1][1]).hypot(2.0 * h[0][1]);
    assert!(trace >= spread);
    assert!((trace - spread) < 1e-14);
    assert!((0.5 * (trace + spread) - 2.0).abs() < 1e-14);
}
