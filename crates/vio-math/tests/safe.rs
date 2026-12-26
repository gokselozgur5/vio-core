//! Safe Rust boundary of the estimation crates.

use std::{fs, path::Path};

const CRATES: [&str; 6] = [
    "vio-math",
    "vio-camera",
    "vio-imu",
    "vio-frontend",
    "vio-backend",
    "vio-loop",
];

fn read(name: &str, file: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    fs::read_to_string(root.join(name).join(file)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn forbids_unsafe(source: &str) -> bool {
    source.contains("forbid(unsafe_code)")
}

#[test]
fn estimation_crates_forbid_unsafe_code() {
    assert!(forbids_unsafe("#![no_std]\n#![forbid(unsafe_code)]"));
    assert!(!forbids_unsafe("// #![forbid(unsafe_code)]"));
    let gated = "#![cfg_attr(feature = \"std\", forbid(unsafe_code))]";
    assert!(!forbids_unsafe(gated));
    assert!(!forbids_unsafe("#![deny(unsafe_code)]"));
    assert!(!forbids_unsafe("/* #![forbid(unsafe_code)] */"));
    assert!(!forbids_unsafe("mod a {\n    #![forbid(unsafe_code)]\n}"));
    for name in CRATES {
        let source = read(name, "src/lib.rs");
        assert!(forbids_unsafe(&source), "{name}: unsafe code not forbidden");
    }
}
