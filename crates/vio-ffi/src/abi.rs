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
        if let Err(status) = check_pointer(out) {
            return status;
        }
        let handle = Box::into_raw(Box::<VioEstimator>::default());
        // SAFETY: The output passed the pointer checks and the caller grants exclusive writes.
        unsafe { out.write(handle) };
        VioStatus::Ok
    })
}

fn check_pointer<T>(pointer: *const T) -> Result<(), VioStatus> {
    if pointer.is_null() {
        Err(VioStatus::NullPointer)
    } else if !pointer.is_aligned() {
        Err(VioStatus::MisalignedPointer)
    } else {
        Ok(())
    }
}

/// Releases the estimator. The pointer is consumed even if destruction panics.
///
/// # Safety
/// A non-null, aligned handle must be a live pointer returned by creation.
/// The caller must own it exclusively and never use it after this call.
#[no_mangle]
pub unsafe extern "C" fn vio_estimator_destroy(handle: *mut VioEstimator) -> VioStatus {
    guard(|| {
        if let Err(status) = check_pointer(handle) {
            return status;
        }
        // SAFETY: The caller transfers exclusive ownership of the original Box allocation.
        unsafe { drop(Box::from_raw(handle)) };
        VioStatus::Ok
    })
}
