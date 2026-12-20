use vio_ffi::{
    arm_injected_panic, vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize,
    vio_estimator_reset, InjectSite, VioInitOptions, VioStatus,
};

#[test]
fn unwind_host_injects_failures_and_returns_stable_status() {
    let options = VioInitOptions {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        position: [1., 2., 3.],
        velocity: [0.; 3],
        gyro_bias: [0.; 3],
        accel_bias: [0.; 3],
    };
    let mut handle = std::ptr::null_mut();
    // SAFETY: Pointers refer to live, aligned, exclusive host storage.
    unsafe {
        arm_injected_panic(InjectSite::Create);
        assert_eq!(vio_estimator_create(&mut handle), VioStatus::Panic);
        assert_eq!(vio_estimator_create(&mut handle), VioStatus::Ok);
        arm_injected_panic(InjectSite::Initialize);
        assert_eq!(vio_estimator_initialize(handle, &options), VioStatus::Panic);
        arm_injected_panic(InjectSite::Reset);
        assert_eq!(vio_estimator_reset(handle), VioStatus::Panic);
        arm_injected_panic(InjectSite::Destroy);
        assert_eq!(vio_estimator_destroy(handle), VioStatus::Panic);
    }
}
