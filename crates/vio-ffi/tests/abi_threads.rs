use vio_ffi::{
    vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize, VioEstimator,
    VioInitOptions, VioStatus,
};

fn options(position: [f64; 3]) -> VioInitOptions {
    VioInitOptions {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        position,
        velocity: [0.; 3],
        gyro_bias: [0.; 3],
        accel_bias: [0.; 3],
    }
}

fn create_handle() -> *mut VioEstimator {
    let mut handle = std::ptr::null_mut();
    // SAFETY: The output is a live exclusive pointer slot.
    let status = unsafe { vio_estimator_create(&mut handle) };
    assert_eq!(status, VioStatus::Ok);
    handle
}

#[test]
fn serial_handles_initialize_independently() {
    let first = create_handle();
    let second = create_handle();
    let left = options([1., 2., 3.]);
    let right = options([4., 5., 6.]);
    // SAFETY: Each handle is live and exclusively owned until its destroy call.
    unsafe {
        assert_eq!(vio_estimator_initialize(first, &left), VioStatus::Ok);
        assert_eq!(vio_estimator_initialize(second, &right), VioStatus::Ok);
        assert_eq!(vio_estimator_destroy(first), VioStatus::Ok);
        assert_eq!(vio_estimator_destroy(second), VioStatus::Ok);
    }
}
