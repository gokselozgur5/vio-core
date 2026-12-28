use vio_ffi::{vio_abi_check_version, vio_abi_version, VioStatus};

#[test]
fn reads_the_revision_without_a_handle() {
    let revision = vio_abi_version();
    assert_eq!(revision, 2);
    assert_eq!(vio_abi_check_version(revision), VioStatus::Ok);
}

#[test]
fn rejects_unsupported_revisions_with_a_stable_status() {
    for revision in [0, 1, 3, u32::MAX] {
        let status = vio_abi_check_version(revision);
        assert_eq!(status, VioStatus::InvalidParameter);
        assert_eq!(status as i32, 4);
    }
}
