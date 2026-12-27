use crate::abi::{check_pointer, guard};
use crate::buffers::fits_span;
#[cfg(feature = "panic-injection")]
use crate::inject::{fire_if_armed, InjectSite};
use crate::{VioGrayImageView, VioStatus};

/// Reads one grayscale pixel at zero-based coordinates.
///
/// # Safety
/// Aligned, non-null descriptors must be readable and initialized. For valid
/// metadata, the required extent must lie in one live allocation and the
/// selected pixel must be initialized. Inputs must remain immutable during the
/// call. An aligned, non-null output must be writable, exclusive, and disjoint
/// from all input storage.
#[no_mangle]
pub unsafe extern "C" fn vio_gray_image_read(
    view: *const VioGrayImageView,
    x: usize,
    y: usize,
    out: *mut u8,
) -> VioStatus {
    guard(|| {
        if let Err(status) = check_pointer(view).and_then(|()| check_pointer(out)) {
            return status;
        }
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::GrayImageRead);
        // SAFETY: The checked descriptor is initialized and readable by contract.
        let view = unsafe { view.read() };
        if let Err(status) = check_pointer(view.data) {
            return status;
        }
        if x >= view.width || y >= view.height || view.row_stride_bytes < view.width {
            return VioStatus::InvalidParameter;
        }
        if !fits_span(
            view.data,
            view.len_bytes,
            view.height - 1,
            view.row_stride_bytes,
            view.width,
        ) {
            return VioStatus::InvalidParameter;
        }
        // SAFETY: The checked extent bounds the offset, the selected pixel is
        // initialized, and the caller grants exclusive access to the output.
        unsafe { out.write(view.data.add(y * view.row_stride_bytes + x).read()) };
        VioStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;

    #[test]
    fn reads_last_row_without_touching_padding() {
        let pixels = [
            MaybeUninit::new(10u8),
            MaybeUninit::new(20),
            MaybeUninit::uninit(),
            MaybeUninit::new(30),
            MaybeUninit::new(40),
        ];
        let mut view = VioGrayImageView {
            data: pixels.as_ptr().cast(),
            len_bytes: pixels.len(),
            width: 2,
            height: 2,
            row_stride_bytes: 3,
        };
        let mut out = 0;
        // SAFETY: Metadata and output are live and disjoint. The selected
        // pixel is initialized, and invalid lengths are rejected before access.
        unsafe {
            assert_eq!(vio_gray_image_read(&view, 1, 1, &mut out), VioStatus::Ok);
            assert_eq!(out, 40);
            view.len_bytes -= 1;
            assert_eq!(
                vio_gray_image_read(&view, 0, 0, &mut out),
                VioStatus::InvalidParameter
            );
            assert_eq!(out, 40);
        }
    }

    #[test]
    fn rejects_invalid_geometry_before_reading_pixels() {
        let storage = MaybeUninit::<u8>::uninit();
        let mut view = VioGrayImageView {
            data: storage.as_ptr(),
            len_bytes: usize::MAX,
            width: 2,
            height: 2,
            row_stride_bytes: usize::MAX,
        };
        let mut out = 99;
        // SAFETY: The descriptors and output are live. Each call rejects its
        // metadata before accessing the uninitialized byte.
        unsafe {
            for stride in [usize::MAX, isize::MAX as usize, 1] {
                view.row_stride_bytes = stride;
                assert_eq!(
                    vio_gray_image_read(&view, 0, 0, &mut out),
                    VioStatus::InvalidParameter
                );
            }
            view.row_stride_bytes = 2;
            assert_eq!(
                vio_gray_image_read(&view, 2, 0, &mut out),
                VioStatus::InvalidParameter
            );
            view.data = std::ptr::null();
            assert_eq!(
                vio_gray_image_read(&view, 0, 0, &mut out),
                VioStatus::NullPointer
            );
        }
        assert_eq!(out, 99);
    }
}
