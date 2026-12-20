/// Stable status codes returned by the C interface.
///
/// `Panic` is returned only when the library is built with unwinding enabled.
/// A `panic=abort` build terminates the process instead of returning `Panic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum VioStatus {
    Ok = 0,
    NullPointer = 1,
    MisalignedPointer = 2,
    NonFiniteInput = 3,
    InvalidParameter = 4,
    Panic = 5,
}
