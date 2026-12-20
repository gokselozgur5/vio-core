use std::cell::Cell;

/// Estimator entry that a host fixture can arm for a one-shot panic.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectSite {
    Create = 1,
    Initialize = 2,
    Reset = 3,
    Destroy = 4,
    GrayImageRead = 5,
    ImuRead = 6,
}

thread_local! {
    static ARMED: Cell<u8> = const { Cell::new(0) };
}

/// Arms a one-shot panic on the current thread at `site`.
///
/// This hook is for unwind-enabled host fixtures. It is not part of the C ABI.
#[doc(hidden)]
pub fn arm_injected_panic(site: InjectSite) {
    ARMED.with(|armed| armed.set(site as u8));
}

pub(crate) fn fire_if_armed(site: InjectSite) {
    ARMED.with(|armed| {
        if armed.get() == site as u8 {
            armed.set(0);
            panic!("injected panic at estimator entry");
        }
    });
}
