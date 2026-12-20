use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use vio_backend::{InertialFactor, NavigationState};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, Vec3};

struct CountingAlloc;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[test]
fn counter_detects_a_heap_allocation() {
    let _guard = LOCK.lock().unwrap();
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    let boxed = Box::new(1_u32);
    assert!(ALLOCATIONS.load(Ordering::SeqCst) > before);
    drop(boxed);
}

const SPAN: [i64; 2] = [0, 1_000_000_000];

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

fn samples() -> [MotionSample; 3] {
    [SPAN[0], 500_000_000, SPAN[1]].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::from_rows([[0.0], [0.0], [-9.81]]),
    })
}

fn integrate() -> InertialFactor {
    InertialFactor::<f64>::from_samples(
        &samples(),
        Vec3::zeros(),
        Vec3::zeros(),
        ImuNoise::<f64>::diagonal([1.0; 6]).unwrap(),
        Matrix::identity(),
    )
    .unwrap()
}

#[test]
fn inertial_integration_produces_a_finite_residual() {
    let factor = integrate();
    let residual = factor
        .residual(&state(), &state(), SPAN, Vec3::zeros())
        .unwrap();
    assert!(residual.iter().all(|value| value.is_finite()));
}
