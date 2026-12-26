use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Barrier, Mutex};
use std::thread;

use vio_backend::{
    InverseDepthLandmark, KeyframeWindow, LandmarkError, LandmarkWindow, NavigationState,
    WindowError,
};
use vio_math::{Se3, Vec3};

struct CountingAlloc;
thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
static LOCK: Mutex<()> = Mutex::new(());

fn count_allocation() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_allocation();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

fn frame() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

fn landmark() -> InverseDepthLandmark {
    InverseDepthLandmark::new([0.1, -0.2], 0.25).unwrap()
}

#[test]
fn full_slots_refuse_insertion_without_heap_growth() {
    let _guard = LOCK.lock().unwrap();
    let (state, feature) = (frame(), landmark());
    let mut frames = KeyframeWindow::<2>::new();
    let mut landmarks = LandmarkWindow::<2>::new();
    let first_frame = frames.insert(state).unwrap();
    let second_frame = frames.insert(state).unwrap();
    let first_landmark = landmarks.insert(feature).unwrap();
    let second_landmark = landmarks.insert(feature).unwrap();

    let before = ALLOCATIONS.with(Cell::get);
    assert_eq!(frames.insert(state), Err(WindowError::Full));
    assert_eq!(landmarks.insert(feature), Err(LandmarkError::Full));
    assert_eq!(ALLOCATIONS.with(Cell::get), before);
    assert_eq!(frames.get(first_frame), Ok(&state));
    assert_eq!(frames.get(second_frame), Ok(&state));
    assert_eq!(landmarks.get(first_landmark), Ok(&feature));
    assert_eq!(landmarks.get(second_landmark), Ok(&feature));
}

#[test]
fn eviction_restores_keyframe_and_landmark_capacity() {
    let _guard = LOCK.lock().unwrap();
    let (state, feature) = (frame(), landmark());
    let mut frames = KeyframeWindow::<2>::new();
    let mut landmarks = LandmarkWindow::<2>::new();
    let first_frame = frames.insert(state).unwrap();
    frames.insert(state).unwrap();
    let first_landmark = landmarks.insert(feature).unwrap();
    landmarks.insert(feature).unwrap();

    assert_eq!(frames.remove(first_frame), Ok(state));
    assert_eq!(landmarks.remove(first_landmark), Ok(feature));
    let reused_frame = frames.insert(state).unwrap();
    let reused_landmark = landmarks.insert(feature).unwrap();
    assert_ne!(first_frame, reused_frame);
    assert_ne!(first_landmark, reused_landmark);
    assert_eq!(frames.get(reused_frame), Ok(&state));
    assert_eq!(landmarks.get(reused_landmark), Ok(&feature));
    assert_eq!(frames.get(first_frame), Err(WindowError::StaleHandle));
    assert_eq!(
        landmarks.get(first_landmark),
        Err(LandmarkError::StaleHandle)
    );
}

#[test]
fn another_threads_allocation_is_not_counted() {
    let _guard = LOCK.lock().unwrap();
    let gate = Barrier::new(2);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            gate.wait();
            gate.wait();
            black_box(Vec::<u8>::with_capacity(64));
            done.store(true, Ordering::SeqCst);
        });
        gate.wait();
        let before = ALLOCATIONS.with(Cell::get);
        gate.wait();
        while !done.load(Ordering::SeqCst) {
            thread::yield_now();
        }
        assert_eq!(ALLOCATIONS.with(Cell::get), before);
    });
}

#[test]
fn own_thread_allocation_is_counted() {
    let _guard = LOCK.lock().unwrap();
    let before = ALLOCATIONS.with(Cell::get);
    black_box(Vec::<u8>::with_capacity(64));
    assert!(ALLOCATIONS.with(Cell::get) > before);
}
