use vio_ffi::{
    vio_estimator_create, vio_estimator_destroy, vio_estimator_initialize, vio_estimator_reset,
    vio_gray_image_read, vio_imu_read, VioEstimator, VioGrayImageView, VioImuSample, VioImuView,
    VioInitOptions, VioStatus,
};

const ZERO_SAMPLE: VioImuSample = VioImuSample {
    timestamp_ns: 0,
    gyro_rad_per_sec: [0.; 3],
    accel_m_per_sec2: [0.; 3],
};

#[derive(Debug, PartialEq)]
struct Trace {
    statuses: [VioStatus; 10],
    samples: [VioImuSample; 2],
    pixels: [u8; 4],
}

#[derive(Clone, Copy)]
struct Recording {
    options: VioInitOptions,
    samples: [VioImuSample; 2],
    pixels: [u8; 4],
}

const LEFT: Recording = Recording {
    options: VioInitOptions {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        position: [1., 2., 3.],
        velocity: [0.; 3],
        gyro_bias: [0.; 3],
        accel_bias: [0.; 3],
    },
    samples: [
        VioImuSample {
            timestamp_ns: 1_000_000_000,
            gyro_rad_per_sec: [0.1, 0.2, 0.3],
            accel_m_per_sec2: [0.4, 0.5, 9.81],
        },
        VioImuSample {
            timestamp_ns: 2_000_000_000,
            gyro_rad_per_sec: [0.0, 0.1, 0.0],
            accel_m_per_sec2: [0.0, 0.0, 9.81],
        },
    ],
    pixels: [10, 20, 30, 40],
};

const RIGHT: Recording = Recording {
    options: VioInitOptions {
        rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        position: [4., 5., 6.],
        velocity: [0.; 3],
        gyro_bias: [0.; 3],
        accel_bias: [0.; 3],
    },
    samples: [
        VioImuSample {
            timestamp_ns: 3_000_000_000,
            gyro_rad_per_sec: [1.0, 0.0, 0.0],
            accel_m_per_sec2: [0.0, 1.0, 9.81],
        },
        VioImuSample {
            timestamp_ns: 4_500_000_000,
            gyro_rad_per_sec: [0.0, 0.0, 1.0],
            accel_m_per_sec2: [1.0, 0.0, 9.81],
        },
    ],
    pixels: [50, 60, 70, 80],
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

fn process(recording: &Recording) -> Trace {
    let mut handle = std::ptr::null_mut();
    let mut samples = [ZERO_SAMPLE; 2];
    let mut pixels = [0; 4];
    let imu = VioImuView {
        data: recording.samples.as_ptr(),
        len_bytes: std::mem::size_of_val(&recording.samples),
        count: 2,
        sample_stride_bytes: std::mem::size_of::<VioImuSample>(),
    };
    let image = VioGrayImageView {
        data: recording.pixels.as_ptr(),
        len_bytes: 4,
        width: 2,
        height: 2,
        row_stride_bytes: 2,
    };
    // SAFETY: Handle slot, views, and outputs are live and exclusive.
    let statuses = unsafe {
        let created = vio_estimator_create(&mut handle);
        [
            created,
            vio_estimator_initialize(handle, &recording.options),
            vio_imu_read(&imu, 0, &mut samples[0]),
            vio_imu_read(&imu, 1, &mut samples[1]),
            vio_gray_image_read(&image, 0, 0, &mut pixels[0]),
            vio_gray_image_read(&image, 1, 0, &mut pixels[1]),
            vio_gray_image_read(&image, 0, 1, &mut pixels[2]),
            vio_gray_image_read(&image, 1, 1, &mut pixels[3]),
            vio_estimator_reset(handle),
            vio_estimator_destroy(handle),
        ]
    };
    Trace {
        statuses,
        samples,
        pixels,
    }
}

fn expected(recording: &Recording) -> Trace {
    Trace {
        statuses: [VioStatus::Ok; 10],
        samples: recording.samples,
        pixels: recording.pixels,
    }
}

fn first_mismatch(got: &Trace, expected: &Trace) -> Option<String> {
    if let Some(index) = got
        .statuses
        .iter()
        .zip(expected.statuses)
        .position(|(left, right)| *left != right)
    {
        return Some(format!("status[{index}]"));
    }
    if let Some(index) = got
        .samples
        .iter()
        .zip(expected.samples)
        .position(|(left, right)| left != &right)
    {
        return Some(format!("sample[{index}]"));
    }
    got.pixels
        .iter()
        .zip(expected.pixels)
        .position(|(left, right)| left != &right)
        .map(|index| format!("pixel[{index}]"))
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
    assert_eq!(LEFT.options.position, left.position);
    assert_eq!(LEFT.samples[0].timestamp_ns, 1_000_000_000);
    assert_eq!(LEFT.pixels, [10, 20, 30, 40]);
    assert_eq!(RIGHT.options.position, right.position);
    assert_eq!(RIGHT.samples[1].timestamp_ns, 4_500_000_000);
    assert_eq!(RIGHT.pixels, [50, 60, 70, 80]);
    let left_trace = process(&LEFT);
    assert_eq!(first_mismatch(&left_trace, &expected(&LEFT)), None);
    assert_eq!(left_trace, expected(&LEFT));
    // SAFETY: Each handle is live and exclusively owned until its destroy call.
    unsafe {
        assert_eq!(vio_estimator_initialize(first, &left), VioStatus::Ok);
        assert_eq!(vio_estimator_initialize(second, &right), VioStatus::Ok);
        assert_eq!(vio_estimator_destroy(first), VioStatus::Ok);
        assert_eq!(vio_estimator_destroy(second), VioStatus::Ok);
    }
}

#[test]
fn serial_recordings_match_independent_expected() {
    let left = process(&LEFT);
    let right = process(&RIGHT);
    let left_expected = Trace {
        statuses: [VioStatus::Ok; 10],
        samples: [
            VioImuSample {
                timestamp_ns: 1_000_000_000,
                gyro_rad_per_sec: [0.1, 0.2, 0.3],
                accel_m_per_sec2: [0.4, 0.5, 9.81],
            },
            VioImuSample {
                timestamp_ns: 2_000_000_000,
                gyro_rad_per_sec: [0.0, 0.1, 0.0],
                accel_m_per_sec2: [0.0, 0.0, 9.81],
            },
        ],
        pixels: [10, 20, 30, 40],
    };
    if let Some(item) = first_mismatch(&left, &left_expected) {
        panic!("left {item}");
    }
    let right_expected = Trace {
        statuses: [VioStatus::Ok; 10],
        samples: [
            VioImuSample {
                timestamp_ns: 3_000_000_000,
                gyro_rad_per_sec: [1.0, 0.0, 0.0],
                accel_m_per_sec2: [0.0, 1.0, 9.81],
            },
            VioImuSample {
                timestamp_ns: 4_500_000_000,
                gyro_rad_per_sec: [0.0, 0.0, 1.0],
                accel_m_per_sec2: [1.0, 0.0, 9.81],
            },
        ],
        pixels: [50, 60, 70, 80],
    };
    if let Some(item) = first_mismatch(&right, &right_expected) {
        panic!("right {item}");
    }
}

#[test]
fn concurrent_recordings_match_serial_execution() {
    let serial_left = process(&LEFT);
    let serial_right = process(&RIGHT);
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let left_barrier = std::sync::Arc::clone(&barrier);
    let left = std::thread::spawn(move || {
        left_barrier.wait();
        process(&LEFT)
    });
    let right = std::thread::spawn(move || {
        barrier.wait();
        process(&RIGHT)
    });
    let concurrent_left = left.join().expect("left worker");
    let concurrent_right = right.join().expect("right worker");
    if let Some(item) = first_mismatch(&concurrent_left, &serial_left) {
        panic!("left {item}");
    }
    if let Some(item) = first_mismatch(&concurrent_right, &serial_right) {
        panic!("right {item}");
    }
}

#[test]
fn thread_local_errors_stay_isolated() {
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let left_barrier = std::sync::Arc::clone(&barrier);
    let left = std::thread::spawn(move || {
        let handle = create_handle();
        let mut bad = LEFT.options;
        bad.gyro_bias[0] = f64::NAN;
        left_barrier.wait();
        // SAFETY: This worker owns the handle and live options exclusively.
        let failed = unsafe { vio_estimator_initialize(handle, &bad) };
        let recovered = unsafe { vio_estimator_initialize(handle, &LEFT.options) };
        let destroyed = unsafe { vio_estimator_destroy(handle) };
        (failed, recovered, destroyed)
    });
    let right = std::thread::spawn(move || {
        let mut sample = ZERO_SAMPLE;
        barrier.wait();
        // SAFETY: A null view is rejected before payload access. Output is live.
        let failed = unsafe { vio_imu_read(std::ptr::null(), 0, &mut sample) };
        let handle = create_handle();
        let initialized = unsafe { vio_estimator_initialize(handle, &RIGHT.options) };
        let destroyed = unsafe { vio_estimator_destroy(handle) };
        (failed, sample, initialized, destroyed)
    });
    let (left_failed, left_recovered, left_destroyed) = left.join().expect("left worker");
    let (right_failed, right_sample, right_initialized, right_destroyed) =
        right.join().expect("right worker");
    assert_eq!(left_failed, VioStatus::NonFiniteInput);
    assert_eq!(right_failed, VioStatus::NullPointer);
    assert_eq!(right_sample, ZERO_SAMPLE);
    assert_eq!(left_recovered, VioStatus::Ok);
    assert_eq!(right_initialized, VioStatus::Ok);
    assert_eq!(left_destroyed, VioStatus::Ok);
    assert_eq!(right_destroyed, VioStatus::Ok);
}
