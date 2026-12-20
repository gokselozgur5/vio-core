use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use vio_frontend::pyramid::{build_pyramid, pyramid_len, GrayImage};

// Target: aarch64-apple-darwin. Compiler recorded at measurement time.
// Workload: 752x480 grayscale, three pyramid levels, one KLT track.
// Warm-up: 4 frames. Samples: 16 frames.
const MAX_WIDTH: usize = 752;
const MAX_HEIGHT: usize = 480;
const MAX_SIZE: (usize, usize) = (MAX_WIDTH, MAX_HEIGHT);
const LEVELS: usize = 3;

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
fn counting_allocator_observes_setup_heap_growth() {
    let _guard = LOCK.lock().unwrap();
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    let workspace = vec![0u8; 64];
    assert!(ALLOCATIONS.load(Ordering::SeqCst) > before);
    assert_eq!(workspace.len(), 64);
}

#[test]
fn maximum_frame_pyramid_fits_in_preallocated_storage() {
    let bytes = pyramid_len(MAX_SIZE, LEVELS).unwrap();
    let pixels = vec![7u8; MAX_WIDTH * MAX_HEIGHT];
    let mut storage = vec![0u8; bytes];
    let image = GrayImage::new(&pixels, MAX_SIZE, MAX_WIDTH).unwrap();
    let mut levels = build_pyramid(image, LEVELS, &mut storage).unwrap();
    assert_eq!(levels.next().unwrap().size(), MAX_SIZE);
}
