use vio_ffi::{vio_gray_image_read, VioGrayImageView, VioStatus};

const WIDTH: usize = 2;
const HEIGHT: usize = 2;
const FRAME_A: [u8; 4] = [10, 20, 30, 40];
const FRAME_B: [u8; 4] = [50, 60, 70, 80];

fn view(pixels: &[u8]) -> VioGrayImageView {
    VioGrayImageView {
        data: pixels.as_ptr(),
        len_bytes: pixels.len(),
        width: WIDTH,
        height: HEIGHT,
        row_stride_bytes: WIDTH,
    }
}

fn read_pixels(pixels: &[u8]) -> [u8; 4] {
    let image = view(pixels);
    let mut out = [0; 4];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            // SAFETY: The view and output are live, aligned, and disjoint.
            let status = unsafe { vio_gray_image_read(&image, x, y, &mut out[y * WIDTH + x]) };
            assert_eq!(status, VioStatus::Ok);
        }
    }
    out
}

#[test]
fn reused_caller_buffer_matches_owned_frames() {
    let owned_a = FRAME_A;
    let owned_b = FRAME_B;
    let mut caller = FRAME_A;
    let reused_a = read_pixels(&caller);
    caller.copy_from_slice(&FRAME_B);
    let reused_b = read_pixels(&caller);
    assert_eq!(reused_a, read_pixels(&owned_a));
    assert_eq!(reused_b, read_pixels(&owned_b));
    assert_eq!(reused_a, FRAME_A);
    assert_eq!(reused_b, FRAME_B);
}

#[test]
fn published_outputs_survive_caller_overwrite() {
    let mut caller = FRAME_A;
    let image = view(&caller);
    let mut published = 0;
    // SAFETY: The view and output are live, aligned, and disjoint.
    let status = unsafe { vio_gray_image_read(&image, 0, 0, &mut published) };
    assert_eq!(status, VioStatus::Ok);
    caller.fill(0);
    assert_eq!(published, FRAME_A[0]);
    assert_ne!(published, caller[0]);
}
