use crate::VioStatus;

const ABI_VERSION: u32 = 1;

/// Returns the supported ABI revision without creating an estimator.
/// A caught unwind returns zero, which is never a supported revision.
#[no_mangle]
pub extern "C" fn vio_abi_version() -> u32 {
    std::panic::catch_unwind(|| ABI_VERSION).unwrap_or(0)
}

/// Returns [`VioStatus::Ok`] for an exact match, or
/// [`VioStatus::InvalidParameter`] for an unsupported caller revision.
#[no_mangle]
pub extern "C" fn vio_abi_check_version(caller_revision: u32) -> VioStatus {
    crate::abi::guard(|| {
        if caller_revision == ABI_VERSION {
            VioStatus::Ok
        } else {
            VioStatus::InvalidParameter
        }
    })
}
