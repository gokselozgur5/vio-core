use std::ptr::null_mut;
use vio_ffi::{vio_error_description, VioStatus};

#[test]
fn probes_then_copies_the_parameter_error() {
    let code = VioStatus::InvalidParameter as i32;
    let expected = b"Invalid parameter\0";
    let mut required = 0;
    let mut out = [b'!'; 24];
    // SAFETY: Both outputs are disjoint live objects. A probe permits null.
    unsafe {
        assert_eq!(
            vio_error_description(code, null_mut(), 0, &mut required),
            VioStatus::Ok
        );
        assert_eq!(required, expected.len());
        assert_eq!(
            vio_error_description(code, out.as_mut_ptr().cast(), out.len(), &mut required),
            VioStatus::Ok
        );
    }
    assert_eq!(&out[..required], expected);
    assert_eq!(&out[required..], &[b'!'; 6]);
}

#[test]
fn preserves_the_buffer_and_guards_when_capacity_is_insufficient() {
    let mut required = 0;
    let mut guarded = [b'!'; 19];
    let code = VioStatus::InvalidParameter as i32;
    // SAFETY: The region between the guards is writable and disjoint from required.
    let status = unsafe {
        vio_error_description(code, guarded[1..18].as_mut_ptr().cast(), 17, &mut required)
    };
    assert_eq!(status, VioStatus::InvalidParameter);
    assert_eq!(required, 18);
    assert_eq!(guarded, [b'!'; 19]);
}
