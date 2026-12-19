use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::{VioEstimator, VioStatus};

fn guard(call: impl FnOnce() -> VioStatus) -> VioStatus {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|payload| {
        // Dropping a custom panic payload could itself panic.
        std::mem::forget(payload);
        VioStatus::Panic
    })
}

/// Allocates an empty estimator and writes its owning pointer on success.
///
/// # Safety
/// A non-null, aligned output must be writable for one pointer and exclusively
/// accessible for the call. The caller must release the returned estimator.
#[no_mangle]
pub unsafe extern "C" fn vio_estimator_create(out: *mut *mut VioEstimator) -> VioStatus {
    guard(|| {
        if out.is_null() {
            return VioStatus::NullPointer;
        }
        if !out.is_aligned() {
            return VioStatus::MisalignedPointer;
        }
        let handle = Box::into_raw(Box::<VioEstimator>::default());
        // SAFETY: The output passed the pointer checks and the caller grants exclusive writes.
        unsafe { out.write(handle) };
        VioStatus::Ok
    })
}
