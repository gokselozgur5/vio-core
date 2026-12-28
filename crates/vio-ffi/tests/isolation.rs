use vio_ffi::{
    arm_injected_panic, vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize,
    vio_estimator_reset, vio_gray_image_read, vio_imu_read, InjectSite, VioGrayImageView,
    VioImuSample, VioImuView, VioInitOptions, VioStatus,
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
    let pixels = [7u8];
    let view = VioGrayImageView {
        data: pixels.as_ptr(),
        len_bytes: 1,
        width: 1,
        height: 1,
        row_stride_bytes: 1,
    };
    let sample = VioImuSample {
        timestamp_ns: 1_000_000_000,
        gyro_rad_per_sec: [0.; 3],
        accel_m_per_sec2: [0.; 3],
    };
    let stride = std::mem::size_of::<VioImuSample>();
    let imu = VioImuView {
        data: &sample,
        len_bytes: stride,
        count: 1,
        sample_stride_bytes: stride,
    };
    let mut handle = std::ptr::null_mut();
    let (mut pixel, mut out) = (0u8, sample);
    // SAFETY: Pointers refer to live, aligned, exclusive host storage.
    unsafe {
        arm_injected_panic(InjectSite::Create);
        assert_eq!(vio_estimator_create(&mut handle), VioStatus::Panic);
        assert_eq!(vio_estimator_create(&mut handle), VioStatus::Ok);
        arm_injected_panic(InjectSite::Initialize);
        assert_eq!(vio_estimator_initialize(handle, &options), VioStatus::Panic);
        arm_injected_panic(InjectSite::Reset);
        assert_eq!(vio_estimator_reset(handle), VioStatus::Panic);
        arm_injected_panic(InjectSite::GrayImageRead);
        assert_eq!(
            vio_gray_image_read(&view, 0, 0, &mut pixel),
            VioStatus::Panic
        );
        arm_injected_panic(InjectSite::ImuRead);
        assert_eq!(vio_imu_read(&imu, 0, &mut out), VioStatus::Panic);
        arm_injected_panic(InjectSite::Destroy);
        assert_eq!(vio_estimator_destroy(handle), VioStatus::Panic);
    }
}

#[test]
fn injected_panics_do_not_unwind_across_the_abi() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let header = include_str!("../src/vio.h");
    assert!(header.contains("panic=abort"));
    assert!(header.contains("no unwind crosses the ABI"));
    assert_eq!(VioStatus::Panic as i32, 5);

    let mut handle = std::ptr::null_mut();
    // SAFETY: The output and returned handle stay live and exclusive.
    unsafe {
        assert_eq!(vio_estimator_create(&mut handle), VioStatus::Ok);
        arm_injected_panic(InjectSite::Reset);
        let caught = catch_unwind(AssertUnwindSafe(|| vio_estimator_reset(handle)));
        assert_eq!(caught.expect("unwind crossed the ABI"), VioStatus::Panic);
        assert_eq!(vio_estimator_reset(handle), VioStatus::Ok);
        assert_eq!(vio_estimator_destroy(handle), VioStatus::Ok);
    }
}
