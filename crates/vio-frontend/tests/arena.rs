use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

use vio_frontend::klt::track;
use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage, PyramidError};

// Target: aarch64-apple-darwin. Compiler recorded at measurement time.
// Workload: 752x480 grayscale, three pyramid levels, one KLT track.
// Warm-up: 4 frames. Samples: 16 frames.
const MAX_WIDTH: usize = 752;
const MAX_HEIGHT: usize = 480;
const MAX_SIZE: (usize, usize) = (MAX_WIDTH, MAX_HEIGHT);
const LEVELS: usize = 3;
const WARMUP: usize = 4;
const SAMPLES: usize = 16;
const SHIFT: (f64, f64) = (1.35, -0.65);

fn texture(x: f64, y: f64) -> f64 {
    115.0 + 28.0 * (0.24 * x).sin() + 31.0 * (0.19 * y).cos() + 19.0 * (0.14 * (x + y)).sin()
}

fn paint(pixels: &mut [u8], size: (usize, usize), shift: (f64, f64)) {
    let (width, height) = size;
    for y in 0..height {
        for x in 0..width {
            let intensity = texture(x as f64 - shift.0, y as f64 - shift.1);
            pixels[y * width + x] = intensity.round() as u8;
        }
    }
}

fn pack_levels<'a>(image: GrayImage<'_>, storage: &'a mut [u8]) -> [GrayImage<'a>; LEVELS] {
    let mut built = build_pyramid(image, LEVELS, storage).unwrap();
    let first = built.next().unwrap();
    let mut levels = [first; LEVELS];
    for slot in levels.iter_mut().skip(1) {
        *slot = built.next().unwrap();
    }
    levels
}

fn track_pair(
    reference: &[u8],
    target: &[u8],
    reference_storage: &mut [u8],
    target_storage: &mut [u8],
) {
    let reference = GrayImage::new(reference, MAX_SIZE, MAX_WIDTH).unwrap();
    let target = GrayImage::new(target, MAX_SIZE, MAX_WIDTH).unwrap();
    let reference_levels = pack_levels(reference, reference_storage);
    let target_levels = pack_levels(target, target_storage);
    let feature = (MAX_WIDTH as f64 * 0.5, MAX_HEIGHT as f64 * 0.5);
    track(&reference_levels, &target_levels, feature, feature).unwrap();
}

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

#[test]
fn counting_allocator_observes_setup_heap_growth() {
    let _guard = LOCK.lock().unwrap();
    let before = ALLOCATIONS.with(Cell::get);
    let len = 64;
    let workspace = vec![0u8; len];
    assert!(ALLOCATIONS.with(Cell::get) > before);
    assert_eq!(workspace.len(), len);
}

#[test]
fn maximum_frame_pyramid_fits_in_preallocated_storage() {
    let _guard = LOCK.lock().unwrap();
    let bytes = pyramid_len(MAX_SIZE, LEVELS).unwrap();
    let pixels = vec![7u8; MAX_WIDTH * MAX_HEIGHT];
    let mut storage = vec![0u8; bytes];
    let image = GrayImage::new(&pixels, MAX_SIZE, MAX_WIDTH).unwrap();
    let mut levels = build_pyramid(image, LEVELS, &mut storage).unwrap();
    assert_eq!(levels.next().unwrap().size(), MAX_SIZE);
}

#[test]
fn reused_storage_rebuilds_reference_and_target_pyramids() {
    let _guard = LOCK.lock().unwrap();
    let bytes = pyramid_len(MAX_SIZE, LEVELS).unwrap();
    let mut reference = vec![0u8; MAX_WIDTH * MAX_HEIGHT];
    let mut target = vec![0u8; MAX_WIDTH * MAX_HEIGHT];
    let mut reference_storage = vec![0u8; bytes];
    let mut target_storage = vec![0u8; bytes];
    paint(&mut reference, MAX_SIZE, (0.0, 0.0));
    paint(&mut target, MAX_SIZE, SHIFT);
    let reference_image = GrayImage::new(&reference, MAX_SIZE, MAX_WIDTH).unwrap();
    let target_image = GrayImage::new(&target, MAX_SIZE, MAX_WIDTH).unwrap();
    let first_row = {
        let first = pack_levels(reference_image, &mut reference_storage);
        assert_eq!(first[0].size(), MAX_SIZE);
        first[0].row(0).unwrap().to_vec()
    };
    let second = pack_levels(target_image, &mut target_storage);
    assert_eq!(second[LEVELS - 1].size(), (188, 120));
    let again = pack_levels(reference_image, &mut reference_storage);
    assert_eq!(again[0].row(0), Some(first_row.as_slice()));
}

#[test]
fn steady_state_pyramid_and_optical_flow_allocate_nothing_after_warmup() {
    let _guard = LOCK.lock().unwrap();
    let bytes = pyramid_len(MAX_SIZE, LEVELS).unwrap();
    let mut reference = vec![0u8; MAX_WIDTH * MAX_HEIGHT];
    let mut target = vec![0u8; MAX_WIDTH * MAX_HEIGHT];
    let mut reference_storage = vec![0u8; bytes];
    let mut target_storage = vec![0u8; bytes];
    paint(&mut reference, MAX_SIZE, (0.0, 0.0));
    paint(&mut target, MAX_SIZE, SHIFT);
    for _ in 0..WARMUP {
        track_pair(
            &reference,
            &target,
            &mut reference_storage,
            &mut target_storage,
        );
    }
    let before = ALLOCATIONS.with(Cell::get);
    for _ in 0..SAMPLES {
        track_pair(
            &reference,
            &target,
            &mut reference_storage,
            &mut target_storage,
        );
    }
    assert_eq!(ALLOCATIONS.with(Cell::get), before);
}

#[test]
fn larger_than_maximum_frame_is_rejected_without_workspace_growth() {
    let _guard = LOCK.lock().unwrap();
    let bytes = pyramid_len(MAX_SIZE, LEVELS).unwrap();
    let mut storage = vec![239u8; bytes];
    let max_pixels = vec![7u8; MAX_WIDTH * MAX_HEIGHT];
    let max_image = GrayImage::new(&max_pixels, MAX_SIZE, MAX_WIDTH).unwrap();
    {
        let mut built = build_pyramid(max_image, LEVELS, &mut storage).unwrap();
        assert_eq!(built.next().unwrap().size(), MAX_SIZE);
    }

    for size in [(MAX_WIDTH + 1, MAX_HEIGHT), (MAX_WIDTH, MAX_HEIGHT + 1)] {
        let pixels = vec![7u8; size.0 * size.1];
        let image = GrayImage::new(&pixels, size, size.0).unwrap();
        let capacity = storage.capacity();
        let before_bytes = storage.clone();
        let before = ALLOCATIONS.with(Cell::get);
        assert_eq!(
            build_pyramid(image, LEVELS, &mut storage).err(),
            Some(PyramidError::OutputTooShort)
        );
        assert_eq!(ALLOCATIONS.with(Cell::get), before);
        assert_eq!(storage.capacity(), capacity);
        assert_eq!(storage.len(), bytes);
        assert_eq!(storage, before_bytes);
    }
}
