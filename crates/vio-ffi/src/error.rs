use crate::{abi, VioStatus};

/// Copies the description under the buffer contract in vio.h.
///
/// # Safety
/// Valid output pointers must grant exclusive writes to disjoint declared extents.
#[no_mangle]
pub unsafe extern "C" fn vio_error_description(
    status: i32,
    out: *mut std::ffi::c_char,
    capacity: usize,
    required: *mut usize,
) -> VioStatus {
    abi::guard(|| {
        let messages = [
            c"Success",
            c"Null pointer",
            c"Misaligned pointer",
            c"Non-finite input",
            c"Invalid parameter",
            c"Internal panic",
        ];
        let Some(message) = messages.get(status as usize) else {
            return VioStatus::InvalidParameter;
        };
        if let Err(status) = abi::check_pointer(required) {
            return status;
        }
        if capacity != 0 && out.is_null() {
            return VioStatus::NullPointer;
        }
        let length = message.to_bytes_with_nul().len();
        // SAFETY: The checked length pointer is writable and exclusive.
        unsafe { required.write(length) };
        match capacity {
            0 => VioStatus::Ok,
            capacity if capacity < length => VioStatus::InvalidParameter,
            _ => {
                // SAFETY: The caller provides exclusive output for at least length bytes.
                unsafe { message.as_ptr().copy_to_nonoverlapping(out, length) };
                VioStatus::Ok
            }
        }
    })
}
