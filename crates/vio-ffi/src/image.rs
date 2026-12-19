use crate::abi::{check_pointer, guard};
use crate::buffers::fits_span;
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
