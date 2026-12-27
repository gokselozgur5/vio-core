use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "panic-injection")]
use crate::inject::{fire_if_armed, InjectSite};
use crate::{VioEstimator, VioStatus};

/// Catches an unwinding panic and returns [`VioStatus::Panic`].
///
/// Unwinding must not cross the C ABI. On targets built with `panic=abort`,
/// unwinding is disabled and a panic terminates the process instead of
/// returning `VioStatus::Panic` to the caller.
pub(crate) fn guard(call: impl FnOnce() -> VioStatus) -> VioStatus {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|payload| {
        if let Err(drop_panic) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            // A second payload may also panic on drop. Keep it from unwinding across C.
            std::mem::forget(drop_panic);
        }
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
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::Create);
        let handle = Box::into_raw(Box::<VioEstimator>::default());
        // SAFETY: The output passed the pointer checks and the caller grants exclusive writes.
        unsafe { out.write(handle) };
        VioStatus::Ok
    })
}

pub(crate) fn check_pointer<T>(pointer: *const T) -> Result<(), VioStatus> {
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
        let estimator = unsafe { Box::from_raw(handle) };
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::Destroy);
        drop(estimator);
        VioStatus::Ok
    })
}

/// Replaces the initial frame on success. A failed call preserves the current state.
///
/// # Safety
/// A non-null, aligned handle must be live and exclusively accessible for the call.
/// Non-null, aligned options must be initialized, readable, immutable for the call,
/// and disjoint from the estimator allocation.
#[no_mangle]
pub unsafe extern "C" fn vio_estimator_initialize(
    handle: *mut VioEstimator,
    options: *const crate::VioInitOptions,
) -> VioStatus {
    use vio_backend::{NavigationState, WindowError};
    use vio_math::VioError;

    guard(|| {
        if let Err(status) = check_pointer(handle).and_then(|()| check_pointer(options)) {
            return status;
        }
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::Initialize);
        // SAFETY: The checked input points to initialized, immutable caller storage.
        let state = NavigationState::try_from(unsafe { &*options });
        let result = state.map_err(WindowError::Numerical).and_then(|state| {
            // SAFETY: The checked handle is live and exclusively accessible by contract.
            unsafe { &mut *handle }.initialize(state)
        });
        match result {
            Ok(()) => VioStatus::Ok,
            Err(WindowError::Numerical(VioError::NonFiniteInput)) => VioStatus::NonFiniteInput,
            Err(_) => VioStatus::InvalidParameter,
        }
    })
}

/// Clears the initial frame. Reset is valid on an empty estimator.
///
/// # Safety
/// A non-null, aligned handle must be live and exclusively accessible for the call.
#[no_mangle]
pub unsafe extern "C" fn vio_estimator_reset(handle: *mut VioEstimator) -> VioStatus {
    guard(|| {
        if let Err(status) = check_pointer(handle) {
            return status;
        }
        #[cfg(feature = "panic-injection")]
        fire_if_armed(InjectSite::Reset);
        // SAFETY: The checked handle is live and exclusively accessible by contract.
        unsafe { &mut *handle }.reset();
        VioStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VioInitOptions;
    use std::ptr::{null, null_mut};

    fn options() -> VioInitOptions {
        VioInitOptions {
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            position: [1., 2., 3.],
            velocity: [0.; 3],
            gyro_bias: [0.; 3],
            accel_bias: [0.; 3],
        }
    }

    #[test]
    fn raw_handle_lifecycle() {
        let mut handle = null_mut();
        // SAFETY: Output and options are live stack objects. The returned handle
        // is used sequentially and consumed once at the end.
        unsafe {
            assert_eq!(vio_estimator_create(&mut handle), VioStatus::Ok);
            assert!(!handle.is_null());
            assert_eq!(vio_estimator_initialize(handle, &options()), VioStatus::Ok);
            assert_eq!(vio_estimator_reset(handle), VioStatus::Ok);
            assert_eq!(vio_estimator_reset(handle), VioStatus::Ok);
            assert_eq!(vio_estimator_initialize(handle, &options()), VioStatus::Ok);
            assert_eq!(vio_estimator_destroy(handle), VioStatus::Ok);
        }
    }

    #[test]
    fn null_pointers_return_stable_status() {
        // SAFETY: These calls present only checked null input pointers or live options.
        unsafe {
            assert_eq!(vio_estimator_create(null_mut()), VioStatus::NullPointer);
            assert_eq!(vio_estimator_reset(null_mut()), VioStatus::NullPointer);
            assert_eq!(vio_estimator_destroy(null_mut()), VioStatus::NullPointer);
            assert_eq!(
                vio_estimator_initialize(null_mut(), null()),
                VioStatus::NullPointer
            );
        }
    }

    #[test]
    fn rejects_invalid_options_on_a_live_handle() {
        let mut handle = null_mut();
        let mut input = options();
        let unaligned = (&raw const input).cast::<u8>().wrapping_add(1);
        // SAFETY: The handle is exclusively owned until destruction. Options are
        // live, null, or deliberately misaligned within the live options allocation.
        unsafe {
            assert_eq!(vio_estimator_create(&mut handle), VioStatus::Ok);
            assert_eq!(
                vio_estimator_initialize(handle, null()),
                VioStatus::NullPointer
            );
            assert_eq!(
                vio_estimator_initialize(handle, unaligned.cast::<VioInitOptions>()),
                VioStatus::MisalignedPointer
            );
            input.rotation[0][0] = -1.;
            assert_eq!(
                vio_estimator_initialize(handle, &input),
                VioStatus::InvalidParameter
            );
            input = options();
            input.velocity[0] = f64::INFINITY;
            assert_eq!(
                vio_estimator_initialize(handle, &input),
                VioStatus::NonFiniteInput
            );
            assert_eq!(vio_estimator_destroy(handle), VioStatus::Ok);
        }
    }

    #[test]
    fn catches_unwinding_panics() {
        assert_eq!(guard(|| panic!("test panic")), VioStatus::Panic);
    }

    #[test]
    fn drops_caught_panic_payload() {
        use std::panic::panic_any;
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct DropSentinel(Arc<AtomicBool>);

        impl Drop for DropSentinel {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let payload = DropSentinel(Arc::clone(&dropped));
        assert_eq!(guard(|| panic_any(payload)), VioStatus::Panic);
        assert!(dropped.load(Ordering::Relaxed));
    }
}
